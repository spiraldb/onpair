// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! General alignment DAG for case-folded substring search.
//!
//! Extends [`AlignmentGraph`](super::graph::AlignmentGraph) to patterns whose
//! positions can branch across multiple byte spellings (ASCII case folding and
//! Unicode simple case folding `ſ` / `K`).
//!
//! Because it produces the same [`Edge`] representation,
//! [`plan::select`](super::super::plan::select),
//! [`ProbeCover`](super::super::ProbeCover), and every SIMD matcher work
//! unchanged.

use std::collections::VecDeque;

use super::graph::{Edge, EdgeKind};
use super::starts::{MAX_ENUMERATED_TOKENS, token_at};
use crate::core::dictionary::{CompactDictionaryView, DictionaryView};
use crate::core::types::{MAX_TOKEN_SIZE, Token, TokenRange};
use crate::search::CaseFolding;
use crate::search::lookup::{narrow, prefix_range};
use crate::search::substring::ContainsError;

/// Cap for single-byte alignment overlaps, matching `starts.rs`.
const MAX_SINGLE_BYTE_TOKENS: usize = 16;

/// Sub-character UTF-8 state within a pattern position under
/// [`CaseFolding::UnicodeSimple`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Utf8Step {
    /// At the start of pattern character `pos`.
    Normal,
    /// Matched `0xC5` of U+017F (`ſ`); expects `0xBF` to finish `'s'`.
    ExpectBf,
    /// Matched `0xE2` of U+212A (`K`); expects `0x84` then `0xAA` to finish `'k'`.
    Expect84,
    /// Matched `0xE2 0x84` of U+212A (`K`); expects `0xAA` to finish `'k'`.
    ExpectAa,
}

/// Owned form of [`EdgeKind`] stored inside [`GeneralGraph`].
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

/// Node-ID layout of one pattern inside a [`GeneralGraph`].
struct PatternLayout {
    /// Normalized pattern bytes (lowercased when ASCII/Unicode-folding).
    bytes: Vec<u8>,
    /// Node ID for each main position `0..=bytes.len()`.
    main: Vec<u16>,
    /// Optional `0xC5` mid-node for `'s'` positions under `UnicodeSimple`.
    c5: Vec<Option<u16>>,
    /// Optional `0xE2` mid-node for `'k'` positions under `UnicodeSimple`.
    e2: Vec<Option<u16>>,
    /// Optional `0xE2 0x84` mid-node for `'k'` positions under `UnicodeSimple`.
    e2_84: Vec<Option<u16>>,
}

impl PatternLayout {
    #[inline]
    fn node_id(&self, pos: usize, step: Utf8Step) -> u16 {
        match step {
            Utf8Step::Normal => self.main[pos],
            Utf8Step::ExpectBf => self.c5[pos].expect("c5 node allocated for 's'"),
            Utf8Step::Expect84 => self.e2[pos].expect("e2 node allocated for 'k'"),
            Utf8Step::ExpectAa => self.e2_84[pos].expect("e2_84 node allocated for 'k'"),
        }
    }
}

/// Alignment DAG covering a single pattern under a [`CaseFolding`] mode.
pub(crate) struct GeneralGraph {
    sink: u16,
    edges: Vec<OwnedEdge>,
    token_sets: Vec<Box<[Token]>>,
}

impl GeneralGraph {
    /// Builds an alignment DAG for non-empty `pattern` under `case_folding`.
    ///
    /// # Errors
    /// Returns [`ContainsError::NonAsciiPattern`] if `case_folding` is
    /// [`CaseFolding::UnicodeSimple`] and `pattern` is non-ASCII,
    /// [`ContainsError::PatternTooLong`] if the expanded node count exceeds
    /// `u16::MAX`, or [`ContainsError::MissingByteToken`] if the dictionary
    /// lacks tokens for a pattern position.
    pub(crate) fn new(
        dict: CompactDictionaryView<'_>,
        pattern: &[u8],
        case_folding: CaseFolding,
    ) -> Result<Self, ContainsError> {
        if case_folding == CaseFolding::UnicodeSimple && !pattern.is_ascii() {
            return Err(ContainsError::NonAsciiPattern);
        }

        for &b in pattern {
            if !has_any_token_for_byte(dict, b, case_folding) {
                return Err(ContainsError::MissingByteToken { byte: b });
            }
        }

        let bytes: Vec<u8> = match case_folding {
            CaseFolding::Exact => pattern.to_vec(),
            CaseFolding::Ascii | CaseFolding::UnicodeSimple => {
                pattern.iter().map(u8::to_ascii_lowercase).collect()
            }
        };
        let n = bytes.len();
        let mut next_node = 1usize;
        let mut main = vec![0u16; n + 1];
        let mut c5 = vec![None; n];
        let mut e2 = vec![None; n];
        let mut e2_84 = vec![None; n];

        for pos in 1..n {
            if next_node >= usize::from(u16::MAX) {
                return Err(ContainsError::PatternTooLong {
                    length: next_node,
                    max: usize::from(u16::MAX),
                });
            }
            main[pos] = next_node as u16;
            next_node += 1;
        }

        if case_folding == CaseFolding::UnicodeSimple {
            for (pos, &b) in bytes.iter().enumerate() {
                if b == b's' {
                    if next_node >= usize::from(u16::MAX) {
                        return Err(ContainsError::PatternTooLong {
                            length: next_node,
                            max: usize::from(u16::MAX),
                        });
                    }
                    c5[pos] = Some(next_node as u16);
                    next_node += 1;
                } else if b == b'k' {
                    if next_node + 1 >= usize::from(u16::MAX) {
                        return Err(ContainsError::PatternTooLong {
                            length: next_node + 1,
                            max: usize::from(u16::MAX),
                        });
                    }
                    e2[pos] = Some(next_node as u16);
                    e2_84[pos] = Some((next_node + 1) as u16);
                    next_node += 2;
                }
            }
        }

        let sink = next_node as u16;
        main[n] = sink;
        let layout = PatternLayout {
            bytes,
            main,
            c5,
            e2,
            e2_84,
        };

        let mut graph = Self {
            sink,
            edges: Vec::new(),
            token_sets: Vec::new(),
        };

        let full = TokenRange::new(0, (dict.num_tokens() - 1) as Token);
        let mut visited = vec![false; usize::from(sink) + 1];
        let mut worklist: VecDeque<(usize, Utf8Step)> = VecDeque::new();

        // 1. Alignment overlaps (`0 -> v`) and interior whole matches (`0 -> sink`).
        graph.collect_starts(dict, &layout, case_folding, &mut visited, &mut worklist);

        // 2. Internal and finishing edges via sorted-dictionary DFS from source
        //    and every reachable internal node.
        if !visited[0] {
            visited[0] = true;
            worklist.push_back((0, Utf8Step::Normal));
        }
        while let Some((start_pos, start_step)) = worklist.pop_front() {
            let start_node = layout.node_id(start_pos, start_step);
            let mut ctx = DfsCtx {
                dict,
                layout: &layout,
                case_folding,
                start_node,
                sink,
                edges: &mut graph.edges,
                visited: &mut visited,
                worklist: &mut worklist,
            };
            ctx.run(full, 0, start_pos, start_step);
        }

        Ok(graph)
    }

    /// The sink node ID.
    pub(crate) fn sink(&self) -> u16 {
        self.sink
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

    /// Sweeps `dict.token_payload()` once with `memchr`/`memchr2`/`memchr3` for
    /// `layout`'s possible first bytes, collecting interior whole-pattern
    /// matches (`0 -> sink`) and suffix alignment overlaps (`0 -> v`).
    fn collect_starts(
        &mut self,
        dict: CompactDictionaryView<'_>,
        layout: &PatternLayout,
        case_folding: CaseFolding,
        visited: &mut [bool],
        worklist: &mut VecDeque<(usize, Utf8Step)>,
    ) {
        let (payload, offsets) = dict.token_payload();
        let first_bytes = start_bytes_for(layout.bytes[0], case_folding);

        let mut overlap_nodes: Vec<(u16, usize, Utf8Step, Option<Vec<Token>>)> = Vec::new();
        let mut contained: Vec<Token> = Vec::new();
        let mut tok_id = 0usize;

        let mut process_hit = |hit: usize| {
            tok_id = token_at(offsets, tok_id, hit);
            let tok_start = offsets[tok_id] as usize;
            if hit == tok_start {
                return;
            }
            let tok_end = offsets[tok_id + 1] as usize;
            let tail = &payload[hit..tok_end];
            let tid = tok_id as Token;

            match trace_prefix(tail, &layout.bytes, case_folding) {
                TraceResult::Mismatch => {}
                TraceResult::Complete => {
                    if contained.last() != Some(&tid) {
                        contained.push(tid);
                    }
                }
                TraceResult::Partial(pos, step) => {
                    let target = layout.node_id(pos, step);
                    let limit = if tail.len() == 1 {
                        MAX_SINGLE_BYTE_TOKENS
                    } else {
                        MAX_ENUMERATED_TOKENS
                    };
                    if let Some(entry) = overlap_nodes.iter_mut().find(|e| e.0 == target) {
                        if let Some(list) = &mut entry.3
                            && list.last() != Some(&tid)
                        {
                            if list.len() < limit {
                                list.push(tid);
                            } else {
                                entry.3 = None;
                            }
                        }
                    } else {
                        overlap_nodes.push((target, pos, step, Some(vec![tid])));
                    }
                }
            }
        };

        match first_bytes.as_slice() {
            [b0] => {
                for hit in memchr::memchr_iter(*b0, payload) {
                    process_hit(hit);
                }
            }
            [b0, b1] => {
                for hit in memchr::memchr2_iter(*b0, *b1, payload) {
                    process_hit(hit);
                }
            }
            [b0, b1, b2] => {
                for hit in memchr::memchr3_iter(*b0, *b1, *b2, payload) {
                    process_hit(hit);
                }
            }
            _ => unreachable!("at most 3 start bytes"),
        }

        for (target, pos, step, tokens) in overlap_nodes {
            if !visited[usize::from(target)] {
                visited[usize::from(target)] = true;
                worklist.push_back((pos, step));
            }
            let kind = match tokens {
                Some(mut list) => {
                    list.sort_unstable();
                    list.dedup();
                    let idx = self.token_sets.len();
                    self.token_sets.push(list.into_boxed_slice());
                    OwnedEdgeKind::Set(idx)
                }
                None => OwnedEdgeKind::UnenumeratedSet,
            };
            self.edges.push(OwnedEdge {
                from: 0,
                to: target,
                kind,
            });
        }

        if !contained.is_empty() {
            let idx = self.token_sets.len();
            self.token_sets.push(contained.into_boxed_slice());
            self.edges.push(OwnedEdge {
                from: 0,
                to: self.sink,
                kind: OwnedEdgeKind::Set(idx),
            });
        }
    }
}

struct DfsCtx<'a, 'd> {
    dict: CompactDictionaryView<'d>,
    layout: &'a PatternLayout,
    case_folding: CaseFolding,
    start_node: u16,
    sink: u16,
    edges: &'a mut Vec<OwnedEdge>,
    visited: &'a mut [bool],
    worklist: &'a mut VecDeque<(usize, Utf8Step)>,
}

impl DfsCtx<'_, '_> {
    /// Narrows `range` along every valid spelling of `layout` from `(pos, step)`.
    /// Returns `true` iff every continuation from `(pos, step)` is matched by a
    /// token strictly longer than `depth - 1` (used for sound greedy pruning).
    fn run(&mut self, range: TokenRange, depth: usize, pos: usize, step: Utf8Step) -> bool {
        if pos == self.layout.bytes.len() {
            self.edges.push(OwnedEdge {
                from: self.start_node,
                to: self.sink,
                kind: OwnedEdgeKind::Range(range),
            });
            return true;
        }

        let exact = (depth > 0 && self.dict.token_len(range.begin) == depth).then_some(range.begin);
        if depth == MAX_TOKEN_SIZE {
            if let Some(tok) = exact {
                self.emit_internal(tok, pos, step);
            }
            return exact.is_some();
        }

        let mut transitions = [(0u8, 0usize, Utf8Step::Normal); 3];
        let count = next_transitions(
            self.layout.bytes[pos],
            pos,
            step,
            self.case_folding,
            &mut transitions,
        );

        let mut all_covered = true;
        for &(byte, next_pos, next_step) in &transitions[..count] {
            let sub = narrow(self.dict, range, depth, byte);
            if sub.is_empty() || !self.run(sub, depth + 1, next_pos, next_step) {
                all_covered = false;
            }
        }

        if let Some(tok) = exact {
            if !all_covered {
                self.emit_internal(tok, pos, step);
            }
            return true;
        }
        all_covered
    }

    fn emit_internal(&mut self, tok: Token, pos: usize, step: Utf8Step) {
        let to = self.layout.node_id(pos, step);
        if !self.visited[usize::from(to)] {
            self.visited[usize::from(to)] = true;
            self.worklist.push_back((pos, step));
        }
        self.edges.push(OwnedEdge {
            from: self.start_node,
            to,
            kind: OwnedEdgeKind::Single(tok),
        });
    }
}

/// Fills `out` with the 1..=3 valid `(byte, next_pos, next_step)` transitions
/// from `(pos, step)` when `expected` is the normalized pattern byte at `pos`.
#[inline]
fn next_transitions(
    expected: u8,
    pos: usize,
    step: Utf8Step,
    case_folding: CaseFolding,
    out: &mut [(u8, usize, Utf8Step); 3],
) -> usize {
    match step {
        Utf8Step::ExpectBf => {
            out[0] = (0xBF, pos + 1, Utf8Step::Normal);
            1
        }
        Utf8Step::Expect84 => {
            out[0] = (0x84, pos, Utf8Step::ExpectAa);
            1
        }
        Utf8Step::ExpectAa => {
            out[0] = (0xAA, pos + 1, Utf8Step::Normal);
            1
        }
        Utf8Step::Normal => match case_folding {
            CaseFolding::Exact => {
                out[0] = (expected, pos + 1, Utf8Step::Normal);
                1
            }
            CaseFolding::Ascii => {
                out[0] = (expected, pos + 1, Utf8Step::Normal);
                let upper = expected.to_ascii_uppercase();
                if upper != expected {
                    out[1] = (upper, pos + 1, Utf8Step::Normal);
                    2
                } else {
                    1
                }
            }
            CaseFolding::UnicodeSimple => {
                out[0] = (expected, pos + 1, Utf8Step::Normal);
                let mut n = 1;
                let upper = expected.to_ascii_uppercase();
                if upper != expected {
                    out[n] = (upper, pos + 1, Utf8Step::Normal);
                    n += 1;
                }
                if expected == b's' {
                    out[n] = (0xC5, pos, Utf8Step::ExpectBf);
                    n += 1;
                } else if expected == b'k' {
                    out[n] = (0xE2, pos, Utf8Step::Expect84);
                    n += 1;
                }
                n
            }
        },
    }
}

/// Possible first bytes of a match starting with normalized byte `first`.
fn start_bytes_for(first: u8, case_folding: CaseFolding) -> Vec<u8> {
    let mut out = Vec::with_capacity(3);
    out.push(first);
    if case_folding != CaseFolding::Exact {
        let upper = first.to_ascii_uppercase();
        if upper != first {
            out.push(upper);
        }
    }
    if case_folding == CaseFolding::UnicodeSimple {
        if first == b's' {
            out.push(0xC5);
        } else if first == b'k' {
            out.push(0xE2);
        }
    }
    out
}

/// Checks whether `dict` contains at least one token starting with a valid
/// spelling of `byte` under `case_folding`.
fn has_any_token_for_byte(
    dict: CompactDictionaryView<'_>,
    byte: u8,
    case_folding: CaseFolding,
) -> bool {
    let normalized = match case_folding {
        CaseFolding::Exact => byte,
        CaseFolding::Ascii | CaseFolding::UnicodeSimple => byte.to_ascii_lowercase(),
    };
    start_bytes_for(normalized, case_folding)
        .into_iter()
        .any(|b| !prefix_range(dict, &[b]).is_empty())
}

enum TraceResult {
    Mismatch,
    Complete,
    Partial(usize, Utf8Step),
}

/// Traces `tail` (non-empty) against normalized `pattern` starting at `(0, Normal)`.
fn trace_prefix(tail: &[u8], pattern: &[u8], case_folding: CaseFolding) -> TraceResult {
    let mut pos = 0usize;
    let mut step = Utf8Step::Normal;
    for &b in tail {
        match step {
            Utf8Step::Normal => {
                let expected = pattern[pos];
                let matched_ascii = match case_folding {
                    CaseFolding::Exact => b == expected,
                    CaseFolding::Ascii | CaseFolding::UnicodeSimple => {
                        b.to_ascii_lowercase() == expected
                    }
                };
                if matched_ascii {
                    pos += 1;
                    if pos == pattern.len() {
                        return TraceResult::Complete;
                    }
                } else if case_folding == CaseFolding::UnicodeSimple
                    && expected == b's'
                    && b == 0xC5
                {
                    step = Utf8Step::ExpectBf;
                } else if case_folding == CaseFolding::UnicodeSimple
                    && expected == b'k'
                    && b == 0xE2
                {
                    step = Utf8Step::Expect84;
                } else {
                    return TraceResult::Mismatch;
                }
            }
            Utf8Step::ExpectBf => {
                if b != 0xBF {
                    return TraceResult::Mismatch;
                }
                step = Utf8Step::Normal;
                pos += 1;
                if pos == pattern.len() {
                    return TraceResult::Complete;
                }
            }
            Utf8Step::Expect84 => {
                if b != 0x84 {
                    return TraceResult::Mismatch;
                }
                step = Utf8Step::ExpectAa;
            }
            Utf8Step::ExpectAa => {
                if b != 0xAA {
                    return TraceResult::Mismatch;
                }
                step = Utf8Step::Normal;
                pos += 1;
                if pos == pattern.len() {
                    return TraceResult::Complete;
                }
            }
        }
    }
    TraceResult::Partial(pos, step)
}
