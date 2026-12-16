// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Alignment DAG for exact and case-folded substring search.
//!
//! Every encoding of an occurrence in a greedily tokenized row is a path from
//! source `0` to `sink`. Positions represent byte offsets along the pattern's
//! possible spellings under [`CaseFolding`] (including intermediate UTF-8 bytes
//! for `ſ` and `K`), ordered topologically.
//!
//! Because all modes produce the same [`Edge`] representation,
//! [`plan::select`](super::super::plan::select),
//! [`ProbeCover`](super::super::ProbeCover), and every SIMD matcher work
//! unchanged.

use crate::core::dictionary::{CompactDictionaryView, DictionaryView};
use crate::core::types::{MAX_TOKEN_SIZE, Token, TokenRange};
use crate::search::CaseFolding;
use crate::search::lookup::{narrow, prefix_range};
use crate::search::substring::ContainsError;

/// Most tokens an overlap edge lists. An overlap shared by more tokens is
/// unenumerated: its edge is never cut, and the verifier walks bytes instead.
pub(crate) const MAX_ENUMERATED_TOKENS: usize = 512;

/// Most tokens a one-byte overlap lists. Every token ending with the pattern's
/// first byte has one, so these overlaps are large.
const MAX_SINGLE_BYTE_TOKENS: usize = 16;

/// One edge of the alignment graph, as listed by [`AlignmentGraph::edges`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Edge<'g> {
    /// Position before this token.
    pub(crate) from: u16,
    /// Position reached after this token.
    pub(crate) to: u16,
    pub(crate) kind: EdgeKind<'g>,
}

/// The tokens an edge accepts.
#[derive(Clone, Copy, Debug)]
pub(crate) enum EdgeKind<'g> {
    /// One token: a greedy edge.
    Single(Token),
    /// A contiguous range of tokens: a range edge.
    Range(TokenRange),
    /// An explicit list of tokens: an alignment edge.
    Set(&'g [Token]),
    /// An alignment edge with too many tokens to list.
    UnenumeratedSet,
}

impl Edge<'_> {
    /// Whether the edge's tokens are listed, and so can be in a cover.
    pub(crate) fn cuttable(&self) -> bool {
        !matches!(self.kind, EdgeKind::UnenumeratedSet)
    }
}

/// Owned form of [`EdgeKind`] stored inside [`AlignmentGraph`].
enum OwnedEdgeKind {
    Single(Token),
    Range(TokenRange),
    Set(usize),
    UnenumeratedSet,
}

struct OwnedEdge {
    from: u16,
    to: u16,
    kind: OwnedEdgeKind,
}

/// One byte transition, in either direction. Case variants go to the same
/// node. A Unicode alternative instead enters a chain of UTF-8 bytes.
#[derive(Clone, Copy, Debug, Default)]
struct Step {
    byte: u8,
    other: u8,
    next: u16,
    // Only a non-ASCII byte can start an alternative, so zero means absent.
    alternative: u8,
    via: u16,
}

impl Step {
    fn literal(byte: u8, next: u16) -> Self {
        Self {
            byte,
            other: byte,
            next,
            ..Self::default()
        }
    }

    #[inline]
    fn advance(self, byte: u8) -> Option<u16> {
        if byte == self.byte || byte == self.other {
            Some(self.next)
        } else if self.alternative != 0 && byte == self.alternative {
            Some(self.via)
        } else {
            None
        }
    }

    fn spellings(self) -> impl Iterator<Item = (u8, u16)> {
        std::iter::once((self.byte, self.next))
            .chain((self.other != self.byte).then_some((self.other, self.next)))
            .chain((self.alternative != 0).then_some((self.alternative, self.via)))
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Position {
    forward: Step,
    backward: Step,
}

/// Byte transitions shared by dictionary traversal and hit verification.
/// Internal nodes are in topological order, including partial UTF-8 sequences.
#[derive(Debug)]
pub(crate) struct Spelling {
    nodes: Vec<Position>,
    pub(crate) sink: u16,
}

impl Spelling {
    fn new(pattern: &[u8], case_folding: CaseFolding) -> Result<Self, ContainsError> {
        let length = pattern
            .iter()
            .map(|&b| case_folding.class(b).width())
            .sum::<usize>();
        let sink = u16::try_from(length).map_err(|_| ContainsError::PatternTooLong {
            length,
            max: usize::from(u16::MAX),
        })?;
        let mut nodes = vec![Position::default(); length + 1];
        let mut from = 0u16;
        for &byte in pattern {
            let class = case_folding.class(byte);
            let alt = class.alias;
            let to = from + class.width() as u16;
            let mut forward = Step::literal(class.key, to);
            forward.other = class.other;
            let mut backward = Step {
                next: from,
                ..forward
            };
            if !alt.is_empty() {
                forward.alternative = alt[0];
                forward.via = from + 1;
                backward.alternative = alt[alt.len() - 1];
                backward.via = to - 1;
                for (i, pair) in alt.windows(2).enumerate() {
                    let mid = from + 1 + i as u16;
                    nodes[usize::from(mid)] = Position {
                        forward: Step::literal(pair[1], mid + 1),
                        backward: Step::literal(pair[0], mid - 1),
                    };
                }
            }
            nodes[usize::from(from)].forward = forward;
            nodes[usize::from(to)].backward = backward;
            from = to;
        }
        Ok(Self { nodes, sink })
    }

    #[cfg(test)]
    pub(crate) fn empty_with_sink(sink: u16) -> Self {
        Self {
            nodes: Vec::new(),
            sink,
        }
    }

    /// Visit token suffixes starting with any spelling of the first byte.
    /// When `exact_two` is `Some([a, b])`, the pattern begins with two exact
    /// bytes, so 1-byte tails stop past the single-byte overlap cap and longer
    /// tails use a 2-byte SIMD search.
    fn for_each_start(
        &self,
        dict: CompactDictionaryView<'_>,
        exact_two: Option<[u8; 2]>,
        mut visit: impl FnMut(Token, &[u8]),
    ) {
        let (payload, offsets) = dict.token_payload();
        if let Some([first, second]) = exact_two {
            let mut single_hits = 0usize;
            for (tok_id, bounds) in offsets.windows(2).enumerate() {
                let (start, end) = (bounds[0] as usize, bounds[1] as usize);
                if end - start > 1 && payload[end - 1] == first {
                    visit(tok_id as Token, &payload[end - 1..end]);
                    single_hits += 1;
                    if single_hits > MAX_SINGLE_BYTE_TOKENS {
                        break;
                    }
                }
            }
            let pair = [first, second];
            let finder = memchr::memmem::Finder::new(&pair);
            let mut cursor = 0usize;
            let mut tok_id = 0usize;
            while let Some(rel) = finder.find(&payload[cursor..]) {
                let hit = cursor + rel;
                cursor = hit + 1;
                tok_id = token_at(offsets, tok_id, hit);
                let (start, end) = (offsets[tok_id] as usize, offsets[tok_id + 1] as usize);
                if hit > start && end - hit >= 2 {
                    visit(tok_id as Token, &payload[hit..end]);
                }
            }
            return;
        }
        let mut tok_id = 0usize;
        let mut process_hit = |hit: usize| {
            tok_id = token_at(offsets, tok_id, hit);
            if hit == offsets[tok_id] as usize {
                return;
            }
            let tail = &payload[hit..offsets[tok_id + 1] as usize];
            visit(tok_id as Token, tail);
        };
        let first = self.nodes[0].forward;
        if first.alternative != 0 {
            memchr::memchr3_iter(first.byte, first.other, first.alternative, payload)
                .for_each(&mut process_hit);
        } else if first.byte != first.other {
            memchr::memchr2_iter(first.byte, first.other, payload).for_each(&mut process_hit);
        } else {
            memchr::memchr_iter(first.byte, payload).for_each(&mut process_hit);
        }
    }

    /// Returns `[a, b]` if the first two steps of the current pattern match
    /// exact single bytes with no case variants or Unicode aliases.
    fn exact_two(&self) -> Option<[u8; 2]> {
        let first = self.nodes[0].forward;
        if first.byte != first.other || first.alternative != 0 || first.next == self.sink {
            return None;
        }
        let second = self.nodes[usize::from(first.next)].forward;
        if second.byte != second.other || second.alternative != 0 {
            return None;
        }
        Some([first.byte, second.byte])
    }

    #[inline]
    pub(crate) fn advance<const FORWARD: bool>(&self, node: u16, byte: u8) -> Option<u16> {
        let pos = &self.nodes[usize::from(node)];
        if FORWARD { pos.forward } else { pos.backward }.advance(byte)
    }
}

/// Token edges for planning. Only the byte transitions survive preparation.
pub(crate) struct AlignmentGraph {
    edges: Vec<OwnedEdge>,
    token_sets: Vec<Box<[Token]>>,
}

impl AlignmentGraph {
    /// Builds an alignment DAG for a nonempty pattern.
    pub(crate) fn new(
        dict: CompactDictionaryView<'_>,
        pattern: &[u8],
        case_folding: CaseFolding,
    ) -> Result<(Self, Spelling), ContainsError> {
        let spelling = Spelling::new(pattern, case_folding)?;
        let mut checked = [false; 256];
        for &byte in pattern {
            if !checked[usize::from(byte)] {
                let range = prefix_range(dict, &[byte]);
                if range.is_empty() || dict.token_len(range.begin) != 1 {
                    return Err(ContainsError::MissingByteToken { byte });
                }
                checked[usize::from(byte)] = true;
            }
        }
        let mut graph = Self {
            edges: Vec::new(),
            token_sets: Vec::new(),
        };
        let mut reachable = vec![false; spelling.nodes.len()];
        graph.collect_starts(dict, &spelling, &mut reachable);
        let full = TokenRange::new(0, (dict.num_tokens() - 1) as Token);
        reachable[0] = true;
        for from in 0..spelling.sink {
            if reachable[usize::from(from)] {
                DfsCtx {
                    dict,
                    spelling: &spelling,
                    from,
                    edges: &mut graph.edges,
                    reachable: &mut reachable,
                }
                .run(full, 0, from);
            }
        }
        Ok((graph, spelling))
    }

    /// All edges in fixed order, compatible with [`plan::select`](super::super::plan::select).
    pub(crate) fn edges(&self) -> impl Iterator<Item = Edge<'_>> {
        self.edges.iter().map(|edge| {
            let kind = match edge.kind {
                OwnedEdgeKind::Single(tok) => EdgeKind::Single(tok),
                OwnedEdgeKind::Range(range) => EdgeKind::Range(range),
                OwnedEdgeKind::Set(idx) => EdgeKind::Set(&self.token_sets[idx]),
                OwnedEdgeKind::UnenumeratedSet => EdgeKind::UnenumeratedSet,
            };
            Edge {
                from: edge.from,
                to: edge.to,
                kind,
            }
        })
    }

    /// Matches beginning inside dictionary tokens either finish in that token
    /// or leave a partial match at its end, possibly partway through UTF-8.
    fn collect_starts(
        &mut self,
        dict: CompactDictionaryView<'_>,
        spelling: &Spelling,
        reachable: &mut [bool],
    ) {
        let mut overlaps: Vec<(u16, Option<Vec<Token>>)> = Vec::new();
        let mut contained = Vec::new();
        spelling.for_each_start(dict, spelling.exact_two(), |token, tail| {
            let mut node = 0;
            for &byte in tail {
                let Some(next) = spelling.advance::<true>(node, byte) else {
                    return;
                };
                node = next;
                if node == spelling.sink {
                    if contained.last() != Some(&token) {
                        contained.push(token);
                    }
                    return;
                }
            }
            let limit = if tail.len() == 1 {
                MAX_SINGLE_BYTE_TOKENS
            } else {
                MAX_ENUMERATED_TOKENS
            };
            if let Some((_, tokens)) = overlaps.iter_mut().find(|e| e.0 == node) {
                if let Some(list) = tokens
                    && list.last() != Some(&token)
                {
                    if list.len() < limit {
                        list.push(token);
                    } else {
                        *tokens = None;
                    }
                }
            } else {
                overlaps.push((node, Some(vec![token])));
            }
        });
        for (to, tokens) in overlaps {
            reachable[usize::from(to)] = true;
            self.add_start(to, tokens);
        }
        if !contained.is_empty() {
            self.add_start(spelling.sink, Some(contained));
        }
    }

    fn add_start(&mut self, to: u16, tokens: Option<Vec<Token>>) {
        let kind = match tokens {
            Some(tokens) => {
                let index = self.token_sets.len();
                self.token_sets.push(tokens.into_boxed_slice());
                OwnedEdgeKind::Set(index)
            }
            None => OwnedEdgeKind::UnenumeratedSet,
        };
        self.edges.push(OwnedEdge { from: 0, to, kind });
    }
}

struct DfsCtx<'a, 'd> {
    dict: CompactDictionaryView<'d>,
    spelling: &'a Spelling,
    from: u16,
    edges: &'a mut Vec<OwnedEdge>,
    reachable: &'a mut [bool],
}

impl DfsCtx<'_, '_> {
    /// Returns whether every spelling has a token of at least this depth.
    /// Recursion is bounded by MAX_TOKEN_SIZE, independent of pattern length.
    fn run(&mut self, range: TokenRange, depth: usize, node: u16) -> bool {
        let exact = self.dict.token_len(range.begin) == depth;
        if node == self.spelling.sink {
            self.edges.push(OwnedEdge {
                from: self.from,
                to: node,
                kind: OwnedEdgeKind::Range(range),
            });
            // Longer tokens require more row bytes. Only an exact token
            // rules out a shorter greedy encoding if the row ends here.
            return exact;
        }

        let mut covered = depth < MAX_TOKEN_SIZE;
        if covered {
            let step = self.spelling.nodes[usize::from(node)].forward;
            for (byte, next) in step.spellings() {
                let sub = narrow(self.dict, range, depth, byte);
                if sub.is_empty() || !self.run(sub, depth + 1, next) {
                    covered = false;
                }
            }
        }
        if exact && !covered {
            self.reachable[usize::from(node)] = true;
            self.edges.push(OwnedEdge {
                from: self.from,
                to: node,
                kind: OwnedEdgeKind::Single(range.begin),
            });
        }
        exact || covered
    }
}

/// The token holding payload byte `at`, searched forward from token `from`, which
/// starts at or before it.
fn token_at(offsets: &[u32], from: usize, at: usize) -> usize {
    let ends = &offsets[from + 1..];
    let mut bound = 1;
    while bound < ends.len() && ends[bound - 1] as usize <= at {
        bound *= 2;
    }
    let passed = bound / 2;
    from + passed + ends[passed..bound.min(ends.len())].partition_point(|&end| end as usize <= at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::dictionary::{Dictionary, pad_raw};
    use crate::test_corpus::{complete_dictionary, dictionary, make_raw};

    #[test]
    fn missing_byte_token_is_an_error() {
        let dict = dictionary(&[b"applepie"]);
        assert_eq!(
            AlignmentGraph::new(dict.as_view(), b"apple", CaseFolding::Exact).err(),
            Some(ContainsError::MissingByteToken { byte: b'a' })
        );
    }

    #[test]
    fn enumeration_limits_preserve_overlap_presence() {
        for (suffix, limit) in [
            (b"a".as_slice(), MAX_SINGLE_BYTE_TOKENS),
            (b"ab".as_slice(), MAX_ENUMERATED_TOKENS),
        ] {
            for count in [0, limit - 1, limit, limit + 1, limit * 3] {
                let mut tokens: Vec<Vec<u8>> = (0..count)
                    .map(|i| [vec![128 + (i / 256) as u8, i as u8], suffix.to_vec()].concat())
                    .collect();
                tokens.extend([b"a".to_vec(), b"b".to_vec(), b"c".to_vec()]);
                let dict = dictionary(&tokens);
                let (graph, _) =
                    AlignmentGraph::new(dict.as_view(), b"abc", CaseFolding::Exact).unwrap();
                let edge = graph.edges().find(|e| {
                    e.from == 0
                        && e.to == suffix.len() as u16
                        && matches!(e.kind, EdgeKind::Set(_) | EdgeKind::UnenumeratedSet)
                });
                if count == 0 {
                    assert!(edge.is_none());
                } else if count > limit {
                    assert!(matches!(edge.unwrap().kind, EdgeKind::UnenumeratedSet));
                } else {
                    let EdgeKind::Set(set) = edge.unwrap().kind else {
                        panic!("expected enumerated set");
                    };
                    assert_eq!(set.len(), count);
                }
            }
        }
    }

    #[test]
    fn contained_matches_are_uncapped_and_unique() {
        let mut tokens: Vec<Vec<u8>> = (0..=MAX_ENUMERATED_TOKENS)
            .map(|i| [vec![128 + (i / 256) as u8, i as u8], b"ababa".to_vec()].concat())
            .collect();
        // A token starting with the pattern without an interior occurrence is
        // covered by the range edge, not the contained set.
        tokens.push(b"abax".to_vec());
        let extra: Vec<&[u8]> = tokens.iter().map(Vec::as_slice).collect();
        let dict = complete_dictionary(&extra);
        let (graph, spelling) =
            AlignmentGraph::new(dict.as_view(), b"aba", CaseFolding::Exact).unwrap();
        let contained = graph
            .edges()
            .find_map(|e| match e.kind {
                EdgeKind::Set(set) if e.from == 0 && e.to == spelling.sink => Some(set),
                _ => None,
            })
            .unwrap();
        assert_eq!(contained.len(), MAX_ENUMERATED_TOKENS + 1);
    }

    #[test]
    fn payload_boundary_hit_does_not_skip_an_overlapping_match() {
        let mut raw = make_raw(&[b"a".as_slice(), b"b", b"baba"]);
        pad_raw(&mut raw.data, &raw.offsets);
        let dict = CompactDictionaryView::validate_safety(&raw.data, &raw.offsets).unwrap();
        let (graph, spelling) = AlignmentGraph::new(dict, b"aba", CaseFolding::Exact).unwrap();
        let contained = graph
            .edges()
            .find_map(|e| match e.kind {
                EdgeKind::Set(set) if e.from == 0 && e.to == spelling.sink => Some(set),
                _ => None,
            })
            .unwrap();
        assert_eq!(contained, [2]);
    }
}
