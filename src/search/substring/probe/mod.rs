// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! [`ContainsScan`]: substring search by scanning for a cover of the pattern.
//!
//! # Alignment graph
//!
//! The encoder tokenizes greedily: each token is the longest dictionary entry that
//! prefixes the remaining bytes. An occurrence of an `n`-byte pattern may begin
//! inside a token, but from its first token boundary on, each token either ends
//! inside the pattern, and is then the longest token prefixing the rest of the
//! pattern, or reaches past its end, and then starts with the rest of the pattern.
//!
//! Every encoding of an occurrence is therefore a path from `0` to `sink` in a small
//! DAG over the pattern's byte positions (including intermediate UTF-8 bytes when
//! case folding is active), the *alignment graph*:
//!
//! * *alignment edges* `0 -> k`: the tokens an occurrence begins inside, which end
//!   with a pattern prefix, and `0 -> sink`: the tokens that contain it whole;
//! * *greedy edges*: the longest tokens that prefix a suffix of the pattern and
//!   end before `sink`;
//! * *range edges* `i -> sink`: the tokens that start with the rest of the
//!   pattern, a contiguous ID range in the sorted dictionary.
//!
//! # Cover
//!
//! A *cut* is a set of edges that every source-to-sink path crosses. The tokens on
//! its edges form the *cover* ([`ProbeCover`]): every occurrence is encoded with at
//! least one of them. Any cut is correct, so the choice only affects speed: each
//! covered code in the stream is a *hit* to locate and verify, and each point or
//! range adds matcher work on every code. `plan` prices both with a cost model per
//! instruction set, solves a minimum cut for a few edge weightings, and keeps the
//! cheapest cover with its matcher. Alignment edges with too many tokens to list
//! are never cut.
//!
//! # Scan
//!
//! The scan reads the codes in blocks of 4096. A matcher sets one mask bit per hit:
//! `Table` looks codes up in a 64 KiB table, `EqOr` compares every point, and
//! `Nibble` tests eight points at once with shuffle tables. The vector matchers
//! also check ranges, and run on NEON, AVX2 or AVX-512, chosen at runtime. The
//! resolver maps each hit to its row, and the verifier walks the row's codes
//! forward and backward from the hit along the alignment graph, for each cut edge
//! the hit token is on, until both walks spell the pattern for one of them: every
//! occurrence crosses the cut at a hit. A row is appended on its first verified
//! hit; its later hits are skipped.
//!
//! The cover and the walks both rely on greedy tokenization. Patterns made of one
//! repeated byte are the slow case on data rich in that byte: every token of their
//! cover is a run of it, so a scan verifies many hits.
//!
//! # Modules
//!
//! * `alignment`: the alignment graph and its minimum cut.
//! * `cover`: the cover of a cut, a `ProbeCover`.
//! * `plan`: the cost model that chooses the cover, its matcher and the mask packing.
//! * `scan`: the block loop, the matchers and row resolution.
//! * `verify`: the hit verifier.

mod alignment;
mod cover;
mod plan;
mod scan;
mod verify;

pub use cover::ProbeCover;

use std::collections::HashSet;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use alignment::Graph;
use scan::{Isa, Matcher, MatcherKind, ScanInput};
use verify::HitVerifier;

use crate::core::dictionary::{CompactDictionaryView, DictionaryView};
use crate::core::offset::Offset;
use crate::core::types::Token;
use crate::core::validate::{InvalidColumn, panic_malformed};
use crate::search::CaseFolding;
use crate::search::index::{TokenFrequencyIndex, TokenFrequencyIndexView};
use crate::search::substring::ContainsError;

/// Finds the rows of a code stream that contain a pattern, without decoding them.
///
/// Among the tokens that encode an occurrence of the pattern in a greedily tokenized
/// row, at least one belongs to a small set, the pattern's [cover](ProbeCover).
/// Preparation chooses a cover whose tokens are rare in a
/// [`TokenFrequencyIndexView`] and cheap to search for. [`scan`](Self::scan) finds
/// the cover's codes in the stream and confirms each of these *hits* by matching the
/// codes around it against the pattern, so the rows it returns are exact. It uses
/// SIMD where the CPU has it (NEON, AVX2 or AVX-512), detected at runtime, so no
/// build flags are needed; other CPUs use a portable fallback.
///
/// Prepare once per pattern and dictionary, then scan any number of chunks encoded
/// with that dictionary, concurrently if needed. Clones share the prepared search,
/// so cloning is cheap. The empty pattern matches every row, without a scan.
///
/// # Performance
///
/// Preparation scans the whole dictionary once (or once per distinct first-byte
/// class for multi-pattern queries), so reuse a prepared scan across chunks. A
/// scan makes one pass over the codes to find the hits, then verifies
/// each hit. The second part grows with the hit density, the fraction of codes
/// that are hits, which [`expected_hits`](Self::expected_hits) estimates before
/// scanning. Verifying a hit costs roughly as much as matching a hundred codes, so
/// from a hit density of about 1% on, verification takes most of the time. Patterns
/// made of one repeated byte, such as `aaaa`, are the slow case on data rich in that
/// byte: every token they can be found by is a run of it, so hits are many.
///
/// # Examples
///
/// ```
/// use onpair::search::ContainsScan;
/// use onpair::search::index::TokenFrequencyIndex;
/// use onpair::{Column, DEFAULT_CONFIG, DictionaryView};
///
/// let bytes = b"catdogbirdcatfish";
/// let offsets = [0u32, 3, 6, 10, 13, 17];
/// let column = Column::compress(bytes, &offsets, DEFAULT_CONFIG)?;
/// let view = column.view();
/// let frequencies = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens())?;
///
/// // Prepare once per pattern, then scan any slice of rows.
/// let scan = ContainsScan::new(b"cat", view.dict, frequencies.as_view())?;
/// let mut rows = Vec::new();
/// scan.scan(view.codes, view.row_offsets, &mut rows);
/// assert_eq!(rows, [0, 3]);
///
/// // Row indices count from the first offset passed in.
/// rows.clear();
/// scan.scan(view.codes, &view.row_offsets[2..], &mut rows);
/// assert_eq!(rows, [1]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct ContainsScan<'d> {
    dict: CompactDictionaryView<'d>,
    query: Query,
}

/// What a scan does for its pattern(s).
#[derive(Clone)]
enum Query {
    /// The empty pattern, which every row contains.
    Everything,
    /// Empty pattern list, which no row matches.
    Nothing,
    /// Search for the cover's codes and verify each hit. Clones share it.
    Scan(Arc<Prepared>),
}

/// The search and verification prepared for a nonempty pattern.
struct Prepared {
    probe_cover: ProbeCover,
    isa: Isa,
    kind: MatcherKind,
    /// The `kind` matcher of `isa`, built for `probe_cover`.
    matcher: Box<dyn Matcher>,
    verifier: HitVerifier,
    hit_density: f64,
}

impl<'d> ContainsScan<'d> {
    /// Longest supported pattern, in bytes, counting the longest possible spelling
    /// of each character under the selected folding rules. Offsets are stored as `u16`.
    pub const MAX_PATTERN_LEN: usize = u16::MAX as usize;

    /// Prepares a scan for `pattern`.
    ///
    /// `frequencies` counts how often each token occurs in a representative code
    /// stream. It only guides the choice of the cover: inaccurate counts can make scans
    /// slower, never incorrect.
    ///
    /// # Errors
    /// Returns [`ContainsError::PatternTooLong`] if `pattern` is longer than
    /// [`Self::MAX_PATTERN_LEN`], [`ContainsError::FrequencyIndexMismatch`] if
    /// `frequencies` counts a different number of tokens than `dict` has, and
    /// [`ContainsError::MissingByteToken`] if no single-byte token is found for a byte
    /// of `pattern`, as on an incomplete or unsorted `dict`.
    ///
    /// # Precondition
    /// `dict` is conformant (sorted, unique and complete), as guaranteed by
    /// [`Parser::train`](crate::Parser::train) and
    /// [`CompactDictionary::validate`](crate::CompactDictionary::validate).
    /// Otherwise the rows its scans return are unspecified.
    pub fn new(
        pattern: &[u8],
        dict: CompactDictionaryView<'d>,
        frequencies: TokenFrequencyIndexView<'_>,
    ) -> Result<Self, ContainsError> {
        Self::new_with_case_folding(pattern, CaseFolding::Exact, dict, frequencies)
    }

    /// Prepares a scan for `pattern` under `case_folding`.
    ///
    /// # Errors
    /// As [`new`](Self::new), plus [`ContainsError::NonAsciiPattern`] for
    /// non-ASCII patterns when `case_folding` is not [`CaseFolding::Exact`].
    /// The length limit counts the longest spelling of each byte.
    ///
    /// # Precondition
    /// As [`new`](Self::new).
    pub fn new_with_case_folding(
        pattern: &[u8],
        case_folding: CaseFolding,
        dict: CompactDictionaryView<'d>,
        frequencies: TokenFrequencyIndexView<'_>,
    ) -> Result<Self, ContainsError> {
        validate_single_pattern(pattern, case_folding)?;
        check_frequencies(dict, frequencies)?;
        if pattern.is_empty() {
            return Ok(Self {
                dict,
                query: Query::Everything,
            });
        }
        let graph = Graph::new(dict, pattern, case_folding)?;
        Ok(Self::from_graph(graph, dict, frequencies))
    }

    fn from_graph(
        graph: Graph<'_>,
        dict: CompactDictionaryView<'d>,
        frequencies: TokenFrequencyIndexView<'_>,
    ) -> Self {
        let isa = scan::detect_isa();
        // Planning and edge indexing share one list of edges, then `graph` is
        // moved into `HitVerifier` without cloning its walk tables.
        let (plan, token_edges) = {
            let edges = graph.edges();
            let plan = plan::select(&edges, graph.sink(), frequencies, isa);
            debug_assert!(!plan.cover.is_empty());
            let token_edges = HitVerifier::index_edges(&graph, &edges, &plan.cut);
            (plan, token_edges)
        };
        Self {
            dict,
            query: Query::Scan(Arc::new(Prepared {
                matcher: scan::prepare(isa, plan.matcher, &plan.cover),
                probe_cover: plan.cover,
                isa,
                kind: plan.matcher,
                verifier: HitVerifier::from_edges(graph, token_edges),
                hit_density: fraction(plan.hits, frequencies.total_frequency()),
            })),
        }
    }

    /// Prepares a scan for `pattern`, as [`new`](Self::new) does, with the token
    /// counts of a sample of `codes`, typically the codes it will scan, for streams
    /// without a stored [`TokenFrequencyIndex`]. Codes outside `dict` are not
    /// counted.
    ///
    /// The sample grows with the square root of the stream. That suffices because
    /// planning mostly needs to avoid frequent tokens, and being frequent, they show
    /// up in a small sample. Ranking rare tokens, to find the best cover, would take
    /// a far larger one, since halving a count's error takes four times the codes,
    /// but whichever rare tokens are chosen add few hits.
    ///
    /// # Errors
    /// As [`new`](Self::new), except [`ContainsError::FrequencyIndexMismatch`].
    ///
    /// # Precondition
    /// As [`new`](Self::new).
    pub fn new_sampled(
        pattern: &[u8],
        dict: CompactDictionaryView<'d>,
        codes: &[Token],
    ) -> Result<Self, ContainsError> {
        Self::new_sampled_with_case_folding(pattern, CaseFolding::Exact, dict, codes)
    }

    /// Prepares a scan for `pattern` under `case_folding`, sampling token
    /// frequencies from `codes` as [`new_sampled`](Self::new_sampled) does.
    ///
    /// # Errors
    /// As [`new_with_case_folding`](Self::new_with_case_folding), except
    /// [`ContainsError::FrequencyIndexMismatch`].
    ///
    /// # Precondition
    /// As [`new`](Self::new).
    pub fn new_sampled_with_case_folding(
        pattern: &[u8],
        case_folding: CaseFolding,
        dict: CompactDictionaryView<'d>,
        codes: &[Token],
    ) -> Result<Self, ContainsError> {
        validate_single_pattern(pattern, case_folding)?;
        if pattern.is_empty() {
            return Ok(Self {
                dict,
                query: Query::Everything,
            });
        }
        let graph = Graph::new(dict, pattern, case_folding)?;
        let frequencies = sample_frequencies(codes, dict);
        Ok(Self::from_graph(graph, dict, frequencies.as_view()))
    }

    /// Prepares a single scan that matches every row containing **any** pattern
    /// in `patterns` under `case_folding`.
    ///
    /// All patterns share one alignment DAG, one [`ProbeCover`], and one scan
    /// of the codes. A pattern that starts with another pattern under
    /// `case_folding` adds no matches and is dropped. An empty iterator matches
    /// no rows. An iterator containing an empty pattern matches every row.
    ///
    /// # Errors
    /// Returns [`ContainsError::FrequencyIndexMismatch`] if `frequencies` does
    /// not match `dict`, [`ContainsError::NonAsciiPattern`] if any input pattern
    /// is non-ASCII when `case_folding` is not [`CaseFolding::Exact`],
    /// [`ContainsError::PatternTooLong`] if any input pattern's expanded width
    /// exceeds [`Self::MAX_PATTERN_LEN`] or if the surviving alternatives'
    /// combined graph exceeds [`Self::MAX_PATTERN_LEN`] positions excluding the
    /// shared source, and [`ContainsError::MissingByteToken`] if the dictionary
    /// cannot encode a pattern position.
    ///
    /// # Precondition
    /// As [`new`](Self::new).
    pub fn new_any<'p>(
        patterns: impl IntoIterator<Item = &'p [u8]>,
        case_folding: CaseFolding,
        dict: CompactDictionaryView<'d>,
        frequencies: TokenFrequencyIndexView<'_>,
    ) -> Result<Self, ContainsError> {
        check_frequencies(dict, frequencies)?;
        let patterns = match prepare_any_patterns(patterns, case_folding)? {
            PreparedPatterns::Nothing => {
                return Ok(Self {
                    dict,
                    query: Query::Nothing,
                });
            }
            PreparedPatterns::Everything => {
                return Ok(Self {
                    dict,
                    query: Query::Everything,
                });
            }
            PreparedPatterns::Patterns(patterns) => patterns,
        };
        let graph = Graph::new_any(dict, patterns, case_folding)?;
        Ok(Self::from_graph(graph, dict, frequencies))
    }

    /// Prepares a multi-pattern scan as [`new_any`](Self::new_any) does,
    /// sampling token frequencies from `codes`.
    ///
    /// # Errors
    /// As [`new_any`](Self::new_any), except
    /// [`ContainsError::FrequencyIndexMismatch`].
    ///
    /// # Precondition
    /// As [`new`](Self::new).
    pub fn new_any_sampled<'p>(
        patterns: impl IntoIterator<Item = &'p [u8]>,
        case_folding: CaseFolding,
        dict: CompactDictionaryView<'d>,
        codes: &[Token],
    ) -> Result<Self, ContainsError> {
        let patterns = match prepare_any_patterns(patterns, case_folding)? {
            PreparedPatterns::Nothing => {
                return Ok(Self {
                    dict,
                    query: Query::Nothing,
                });
            }
            PreparedPatterns::Everything => {
                return Ok(Self {
                    dict,
                    query: Query::Everything,
                });
            }
            PreparedPatterns::Patterns(patterns) => patterns,
        };
        let graph = Graph::new_any(dict, patterns, case_folding)?;
        let frequencies = sample_frequencies(codes, dict);
        Ok(Self::from_graph(graph, dict, frequencies.as_view()))
    }

    /// Appends to `out` the index of every row that contains the pattern, in
    /// ascending order.
    ///
    /// Row `i` is `codes[row_offsets[i]..row_offsets[i + 1]]`. Codes outside
    /// `row_offsets[0]..row_offsets[last]` belong to no row, and with non-decreasing
    /// offsets they are never read, so a view sliced from a larger column can pass
    /// its whole code buffer.
    ///
    /// # Panics
    /// Panics with [`InvalidColumn::BadRowOffsets`] if the first offset exceeds the
    /// last, or the last exceeds `codes.len()`.
    ///
    /// # Precondition
    /// `row_offsets` is non-decreasing, and the rows were greedily tokenized with the
    /// dictionary this scan was prepared with, as by
    /// [`Column::compress`](crate::Column::compress). Validating the buffers does not
    /// establish greedy tokenization. Otherwise the rows returned are unspecified,
    /// and decreasing offsets may panic with [`InvalidColumn::BadRowOffsets`]. A code
    /// outside the dictionary never matches.
    pub fn scan<O: Offset>(&self, codes: &[Token], row_offsets: &[O], out: &mut Vec<usize>) {
        if matches!(self.query, Query::Everything) {
            let (Some(first), Some(last)) = (row_offsets.first(), row_offsets.last()) else {
                return;
            };
            let (first, last) = (first.to_usize(), last.to_usize());
            if first > last || last > codes.len() {
                panic_malformed(InvalidColumn::BadRowOffsets);
            }
            out.extend(0..row_offsets.len() - 1);
            return;
        }
        self.scan_if(codes, row_offsets, |_| true, out);
    }

    /// Like [`scan`](Self::scan), but skips any row `i` for which
    /// `include_row(i)` returns `false` before verifying hits in that row.
    ///
    /// The predicate runs at most once per candidate row, in ascending order.
    /// Useful when combining multiple columns in a disjunction (`OR`) to avoid
    /// verifying rows already matched by an earlier column or known to be null.
    ///
    /// # Panics
    /// As [`scan`](Self::scan).
    ///
    /// # Precondition
    /// As [`scan`](Self::scan).
    pub fn scan_if<O: Offset>(
        &self,
        codes: &[Token],
        row_offsets: &[O],
        mut include_row: impl FnMut(usize) -> bool,
        out: &mut Vec<usize>,
    ) {
        let (Some(first), Some(last)) = (row_offsets.first(), row_offsets.last()) else {
            return;
        };
        let (first, last) = (first.to_usize(), last.to_usize());
        if first > last || last > codes.len() {
            panic_malformed(InvalidColumn::BadRowOffsets);
        }
        let prepared = match &self.query {
            Query::Everything => {
                // Every included row contains the empty pattern, even a row without codes.
                for row in 0..row_offsets.len() - 1 {
                    if include_row(row) {
                        out.push(row);
                    }
                }
                return;
            }
            Query::Nothing => return,
            Query::Scan(prepared) => prepared,
        };
        // Without codes, no row can contain the pattern.
        if first == last {
            return;
        }
        scan::run_if(
            &*prepared.matcher,
            plan::skip_empty_packing(prepared.hit_density, last - first),
            ScanInput {
                codes: &codes[..last],
                row_offsets,
                dict: self.dict,
                verifier: &prepared.verifier,
            },
            include_row,
            out,
        );
    }

    /// The tokens this scan searches for, never empty, or `None` for the empty
    /// pattern or empty pattern set, which need no search.
    pub fn probe_cover(&self) -> Option<&ProbeCover> {
        match &self.query {
            Query::Everything | Query::Nothing => None,
            Query::Scan(prepared) => Some(&prepared.probe_cover),
        }
    }

    /// How many codes of the stream counted by `frequencies` this scan would check
    /// as hits: the occurrences of the cover's tokens, zero for the empty pattern.
    /// Divided by [`total_frequency`](TokenFrequencyIndexView::total_frequency), it
    /// is the expected hit density.
    ///
    /// # Errors
    /// Returns [`ContainsError::FrequencyIndexMismatch`] if `frequencies` counts a
    /// different number of tokens than this scan's dictionary has.
    pub fn expected_hits(
        &self,
        frequencies: TokenFrequencyIndexView<'_>,
    ) -> Result<u32, ContainsError> {
        check_frequencies(self.dict, frequencies)?;
        Ok(self
            .probe_cover()
            .map_or(0, |cover| cover.frequency(frequencies)))
    }
}

/// Shows the plan: the size of the cover, the instruction set, the matcher and the
/// hit density it was planned for, or nothing for the empty pattern. The cover
/// itself is in [`probe_cover`](Self::probe_cover), since it can run to thousands of
/// characters. The dictionary and the verifier's tables are left out.
impl fmt::Debug for ContainsScan<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("ContainsScan");
        if let Query::Scan(prepared) = &self.query {
            debug
                .field("cover_points", &prepared.probe_cover.points().len())
                .field("cover_ranges", &prepared.probe_cover.ranges().len())
                .field("isa", &prepared.isa)
                .field("matcher", &prepared.kind)
                .field("hit_density", &prepared.hit_density);
        }
        debug.finish_non_exhaustive()
    }
}

/// Validates a single pattern against `case_folding` and [`ContainsScan::MAX_PATTERN_LEN`].
fn validate_single_pattern(pattern: &[u8], case_folding: CaseFolding) -> Result<(), ContainsError> {
    case_folding.validate_pattern(pattern)?;
    let expanded = case_folding.expanded_len(pattern);
    if expanded > ContainsScan::MAX_PATTERN_LEN {
        return Err(ContainsError::PatternTooLong {
            length: expanded,
            max: ContainsScan::MAX_PATTERN_LEN,
        });
    }
    Ok(())
}

enum PreparedPatterns<'p> {
    Nothing,
    Everything,
    Patterns(Vec<&'p [u8]>),
}

/// Pattern reference compared and hashed by folded bytes for streaming
/// deduplication in [`prepare_any_patterns`].
#[derive(Clone, Copy)]
struct FoldedRef<'p> {
    bytes: &'p [u8],
    folding: CaseFolding,
}

impl PartialEq for FoldedRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.bytes.len() == other.bytes.len()
            && self
                .bytes
                .iter()
                .zip(other.bytes)
                .all(|(&a, &b)| self.folding.class(a).key == self.folding.class(b).key)
    }
}

impl Eq for FoldedRef<'_> {}

impl Hash for FoldedRef<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.bytes.len().hash(state);
        for &b in self.bytes {
            self.folding.class(b).key.hash(state);
        }
    }
}

/// Validates and incrementally deduplicates an arbitrary iterator of patterns
/// without trusting `size_hint` or retaining redundant entries after an empty
/// pattern is seen.
fn prepare_any_patterns<'p>(
    patterns: impl IntoIterator<Item = &'p [u8]>,
    case_folding: CaseFolding,
) -> Result<PreparedPatterns<'p>, ContainsError> {
    let mut seen_any = false;
    let mut has_empty = false;
    let mut seen: HashSet<FoldedRef<'p>> = HashSet::new();
    let mut unique: Vec<&'p [u8]> = Vec::new();
    let key = |&byte: &u8| case_folding.class(byte).key;

    for pat in patterns {
        seen_any = true;
        validate_single_pattern(pat, case_folding)?;
        if pat.is_empty() {
            has_empty = true;
            unique.clear();
            seen.clear();
            continue;
        }
        if has_empty {
            continue;
        }
        if seen.insert(FoldedRef {
            bytes: pat,
            folding: case_folding,
        }) {
            unique.push(pat);
            if unique.len() >= 2 * ContainsScan::MAX_PATTERN_LEN {
                unique.sort_unstable_by(|a, b| a.iter().map(key).cmp(b.iter().map(key)));
                unique.dedup_by(|p, prefix| {
                    p.get(..prefix.len())
                        .is_some_and(|start| start.iter().map(key).eq(prefix.iter().map(key)))
                });
                seen.clear();
                for &p in &unique {
                    seen.insert(FoldedRef {
                        bytes: p,
                        folding: case_folding,
                    });
                }
            }
        }
    }

    if !seen_any {
        Ok(PreparedPatterns::Nothing)
    } else if has_empty {
        Ok(PreparedPatterns::Everything)
    } else {
        Ok(PreparedPatterns::Patterns(unique))
    }
}

/// Samples token frequencies from `codes` for planning a [`ContainsScan`].
fn sample_frequencies(codes: &[Token], dict: CompactDictionaryView<'_>) -> TokenFrequencyIndex {
    let sample_len = (4 * codes.len().isqrt()).min(codes.len());
    TokenFrequencyIndex::sample_any(codes, dict.num_tokens(), sample_len)
}

/// Rejects a frequency index that counts a different number of tokens than `dict`
/// has.
fn check_frequencies(
    dict: CompactDictionaryView<'_>,
    frequencies: TokenFrequencyIndexView<'_>,
) -> Result<(), ContainsError> {
    let (index_tokens, dict_tokens) = (frequencies.num_tokens(), dict.num_tokens());
    if index_tokens == dict_tokens {
        Ok(())
    } else {
        Err(ContainsError::FrequencyIndexMismatch {
            index_tokens,
            dict_tokens,
        })
    }
}

/// `covered / total`, or `0.0` for an empty stream.
fn fraction(covered: u32, total: u32) -> f64 {
    if total == 0 {
        0.0
    } else {
        f64::from(covered) / f64::from(total)
    }
}

#[cfg(test)]
mod tests;
