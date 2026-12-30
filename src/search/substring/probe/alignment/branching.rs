// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A branching alignment graph. Token edges are needed only for planning.
//! Byte transitions let the verifier walk across token boundaries in either
//! direction, even when a token ends partway through a UTF-8 alias.

use super::graph::{Edge, EdgeKind};
use super::starts::{MAX_ENUMERATED_TOKENS, MAX_SINGLE_BYTE_TOKENS, token_at};
use crate::core::dictionary::{CompactDictionaryView, DictionaryView};
use crate::core::types::{MAX_TOKEN_SIZE, Token, TokenRange};
use crate::search::CaseFolding;
use crate::search::lookup::{narrow, prefix_range};
use crate::search::substring::ContainsError;

/// Maximum dictionary-narrowing steps spent on one pattern position when the
/// sink is unreachable from the current DFS branch. Past this bound, remaining
/// internal destinations are recorded as `UnenumeratedSet`, which stays sound
/// because every edge entering the sink remains cuttable.
const MAX_DFS_STEPS_PER_NODE: usize = 2048;

/// Maximum total tokens stored across enumerated internal (`to != sink`) set
/// edges in one graph. Past this budget, additional multi-token internal edges
/// fall back to `UnenumeratedSet`.
const MAX_INTERNAL_SET_TOKENS: usize = 262_144;

/// Owned form of [`EdgeKind`] stored inside [`BranchingGraph`].
#[derive(Clone, Copy)]
enum OwnedEdgeKind {
    Single(Token),
    Range(TokenRange),
    Ranges(u32, u32),
    Set(u32, u32),
    UnenumeratedSet,
}

#[derive(Clone, Copy)]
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
#[derive(Clone, Debug)]
pub(crate) struct ByteWalk {
    nodes: Vec<Position>,
    pub(crate) sink: u16,
}

impl ByteWalk {
    fn new(pattern: &[u8], case_folding: CaseFolding) -> Result<Self, ContainsError> {
        let length = case_folding.expanded_len(pattern);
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

    /// Shortest forward byte distance from each node to `sink`, capped at
    /// `MAX_TOKEN_SIZE + 1`.
    fn min_steps_to_sink(&self) -> Vec<u8> {
        let cap = (MAX_TOKEN_SIZE + 1) as u8;
        let mut dist = vec![cap; self.nodes.len()];
        dist[usize::from(self.sink)] = 0;
        for u in (0..usize::from(self.sink)).rev() {
            let step = self.nodes[u].forward;
            let mut best = dist[usize::from(step.next)].saturating_add(1);
            if step.alternative != 0 {
                best = best.min(dist[usize::from(step.via)].saturating_add(1));
            }
            dist[u] = best.min(cap);
        }
        dist
    }

    #[inline]
    pub(crate) fn walk<const FORWARD: bool>(
        &self,
        dict: CompactDictionaryView<'_>,
        codes: &[Token],
        mut node: u16,
    ) -> bool {
        let end = if FORWARD { self.sink } else { 0 };
        for i in 0..codes.len() {
            let code = codes[if FORWARD { i } else { codes.len() - 1 - i }];
            if usize::from(code) >= dict.num_tokens() {
                return false;
            }
            let token = dict.token(code);
            for j in 0..token.len() {
                let byte = token[if FORWARD { j } else { token.len() - 1 - j }];
                let Some(next) = self.advance::<FORWARD>(node, byte) else {
                    return false;
                };
                node = next;
                if node == end {
                    return true;
                }
            }
        }
        false
    }

    /// Visit token suffixes starting with any spelling of the first byte.
    fn for_each_start(&self, dict: CompactDictionaryView<'_>, mut visit: impl FnMut(Token, &[u8])) {
        let (payload, offsets) = dict.token_payload();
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

    #[inline]
    fn advance<const FORWARD: bool>(&self, node: u16, byte: u8) -> Option<u16> {
        let pos = &self.nodes[usize::from(node)];
        if FORWARD { pos.forward } else { pos.backward }.advance(byte)
    }
}

/// Token edges for planning. Only the byte transitions survive preparation.
pub(crate) struct BranchingGraph {
    pub(crate) walk: ByteWalk,
    edges: Vec<OwnedEdge>,
    sets_pool: Vec<Token>,
    ranges_pool: Vec<TokenRange>,
}

impl BranchingGraph {
    /// Builds an alignment DAG for a nonempty pattern.
    pub(super) fn new(
        dict: CompactDictionaryView<'_>,
        pattern: &[u8],
        case_folding: CaseFolding,
    ) -> Result<Self, ContainsError> {
        let spelling = ByteWalk::new(pattern, case_folding)?;
        let mut initial = [None; 256];
        for &byte in pattern {
            if initial[usize::from(byte)].is_none() {
                let range = prefix_range(dict, &[byte]);
                if range.is_empty() || dict.token_len(range.begin) != 1 {
                    return Err(ContainsError::MissingByteToken { byte });
                }
                initial[usize::from(byte)] = Some(range);
            }
        }
        let min_steps_to_sink = spelling.min_steps_to_sink();
        let mut edges = Vec::new();
        let mut sets_pool = Vec::new();
        let mut ranges_pool = Vec::new();
        let mut reachable = vec![false; spelling.nodes.len()];
        Self::collect_starts(&mut edges, &mut sets_pool, dict, &spelling, &mut reachable);
        reachable[0] = true;
        let mut internal_set_budget = MAX_INTERNAL_SET_TOKENS;
        for from in 0..spelling.sink {
            if reachable[usize::from(from)] {
                DfsCtx {
                    dict,
                    initial: &mut initial,
                    spelling: &spelling,
                    min_steps_to_sink: &min_steps_to_sink,
                    from,
                    edges: &mut edges,
                    sets_pool: &mut sets_pool,
                    ranges_pool: &mut ranges_pool,
                    reachable: &mut reachable,
                    internal_set_budget: &mut internal_set_budget,
                    internal: Vec::new(),
                    sink_ranges: Vec::new(),
                    steps: 0,
                }
                .run_from(from);
            }
        }
        Ok(Self {
            edges,
            sets_pool,
            ranges_pool,
            walk: spelling,
        })
    }

    /// All edges in fixed order, compatible with [`plan::select`](super::super::plan::select).
    pub(super) fn edges(&self) -> impl Iterator<Item = Edge<'_>> {
        self.edges.iter().map(|edge| {
            let kind = match edge.kind {
                OwnedEdgeKind::Single(tok) => EdgeKind::Single(tok),
                OwnedEdgeKind::Range(range) => EdgeKind::Range(range),
                OwnedEdgeKind::Ranges(start, len) => {
                    let start = start as usize;
                    EdgeKind::Ranges(&self.ranges_pool[start..start + len as usize])
                }
                OwnedEdgeKind::Set(start, len) => {
                    let start = start as usize;
                    EdgeKind::Set(&self.sets_pool[start..start + len as usize])
                }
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
        edges: &mut Vec<OwnedEdge>,
        sets_pool: &mut Vec<Token>,
        dict: CompactDictionaryView<'_>,
        spelling: &ByteWalk,
        reachable: &mut [bool],
    ) {
        let mut overlaps: Vec<(u16, Option<Vec<Token>>)> = Vec::new();
        let mut contained = Vec::new();
        spelling.for_each_start(dict, |token, tail| {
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
            Self::add_start(edges, sets_pool, to, tokens);
        }
        if !contained.is_empty() {
            Self::add_start(edges, sets_pool, spelling.sink, Some(contained));
        }
    }

    fn add_start(
        edges: &mut Vec<OwnedEdge>,
        sets_pool: &mut Vec<Token>,
        to: u16,
        tokens: Option<Vec<Token>>,
    ) {
        let kind = match tokens {
            Some(tokens) => push_set(sets_pool, &tokens),
            None => OwnedEdgeKind::UnenumeratedSet,
        };
        edges.push(OwnedEdge { from: 0, to, kind });
    }
}

fn push_set(sets_pool: &mut Vec<Token>, tokens: &[Token]) -> OwnedEdgeKind {
    if let [tok] = tokens {
        return OwnedEdgeKind::Single(*tok);
    }
    let start = sets_pool.len() as u32;
    sets_pool.extend_from_slice(tokens);
    OwnedEdgeKind::Set(start, tokens.len() as u32)
}

struct DfsCtx<'a, 'd> {
    dict: CompactDictionaryView<'d>,
    initial: &'a mut [Option<TokenRange>; 256],
    spelling: &'a ByteWalk,
    min_steps_to_sink: &'a [u8],
    from: u16,
    edges: &'a mut Vec<OwnedEdge>,
    sets_pool: &'a mut Vec<Token>,
    ranges_pool: &'a mut Vec<TokenRange>,
    reachable: &'a mut [bool],
    internal_set_budget: &'a mut usize,
    internal: Vec<(u16, Option<Vec<Token>>)>,
    sink_ranges: Vec<TokenRange>,
    steps: usize,
}

impl DfsCtx<'_, '_> {
    fn run_from(&mut self, node: u16) {
        let step = self.spelling.nodes[usize::from(node)].forward;
        for (byte, next) in step.spellings() {
            self.steps += 1;
            let sub = *self.initial[usize::from(byte)]
                .get_or_insert_with(|| prefix_range(self.dict, &[byte]));
            if !sub.is_empty() {
                self.run(sub, 1, next);
            }
        }
        self.flush();
    }

    fn flush(&mut self) {
        for (to, tokens) in self.internal.drain(..) {
            self.reachable[usize::from(to)] = true;
            let kind = match tokens {
                Some(mut list) => {
                    if list.len() > 1 {
                        list.sort_unstable();
                        list.dedup();
                    }
                    if list.len() == 1 {
                        OwnedEdgeKind::Single(list[0])
                    } else if list.len() <= MAX_ENUMERATED_TOKENS
                        && list.len() <= *self.internal_set_budget
                    {
                        *self.internal_set_budget -= list.len();
                        push_set(self.sets_pool, &list)
                    } else {
                        OwnedEdgeKind::UnenumeratedSet
                    }
                }
                None => OwnedEdgeKind::UnenumeratedSet,
            };
            self.edges.push(OwnedEdge {
                from: self.from,
                to,
                kind,
            });
        }
        if !self.sink_ranges.is_empty() {
            if self.sink_ranges.len() > 1 {
                self.sink_ranges.sort_unstable_by_key(|r| (r.begin, r.last));
                self.sink_ranges.dedup();
            }
            let kind = if self.sink_ranges.len() == 1 {
                OwnedEdgeKind::Range(self.sink_ranges[0])
            } else {
                let start = self.ranges_pool.len() as u32;
                let len = self.sink_ranges.len() as u32;
                self.ranges_pool.extend_from_slice(&self.sink_ranges);
                OwnedEdgeKind::Ranges(start, len)
            };
            self.edges.push(OwnedEdge {
                from: self.from,
                to: self.spelling.sink,
                kind,
            });
            self.sink_ranges.clear();
        }
    }

    fn record_internal(&mut self, to: u16, token: Token) {
        if let Some((_, tokens)) = self.internal.iter_mut().find(|e| e.0 == to) {
            if let Some(list) = tokens {
                if list.len() < MAX_ENUMERATED_TOKENS {
                    list.push(token);
                } else {
                    *tokens = None;
                }
            }
        } else {
            self.internal.push((to, Some(vec![token])));
        }
    }

    /// Marks every internal node reachable from `start` within `remaining`
    /// forward byte steps as `UnenumeratedSet` from `self.from`.
    fn mark_tail_unenumerated(&mut self, start: u16, remaining: usize) {
        let mut queue = Vec::new();
        let mut seen: Vec<(u16, usize)> = Vec::new();
        queue.push((start, remaining));
        while let Some((cur, left)) = queue.pop() {
            if left == 0 {
                continue;
            }
            let step = self.spelling.nodes[usize::from(cur)].forward;
            for next in [Some(step.next), (step.alternative != 0).then_some(step.via)]
                .into_iter()
                .flatten()
            {
                debug_assert_ne!(next, self.spelling.sink);
                if let Some((_, tokens)) = self.internal.iter_mut().find(|e| e.0 == next) {
                    *tokens = None;
                } else {
                    self.internal.push((next, None));
                }
                let next_left = left - 1;
                if next_left > 0 {
                    match seen.iter_mut().find(|e| e.0 == next) {
                        Some((_, prev)) if *prev >= next_left => {}
                        Some((_, prev)) => {
                            *prev = next_left;
                            queue.push((next, next_left));
                        }
                        None => {
                            seen.push((next, next_left));
                            queue.push((next, next_left));
                        }
                    }
                }
            }
        }
    }

    /// Returns whether every spelling has a token of at least this depth.
    /// Recursion is bounded by MAX_TOKEN_SIZE, independent of pattern length.
    fn run(&mut self, range: TokenRange, depth: usize, node: u16) -> bool {
        let exact = self.dict.token_len(range.begin) == depth;
        if node == self.spelling.sink {
            self.sink_ranges.push(range);
            // Longer tokens require more row bytes. Only an exact token
            // rules out a shorter greedy encoding if the row ends here.
            return exact;
        }

        let mut covered = depth < MAX_TOKEN_SIZE;
        if covered {
            let sink_unreachable =
                depth + usize::from(self.min_steps_to_sink[usize::from(node)]) > MAX_TOKEN_SIZE;
            if sink_unreachable && self.steps >= MAX_DFS_STEPS_PER_NODE {
                self.mark_tail_unenumerated(node, MAX_TOKEN_SIZE - depth);
                covered = false;
            } else {
                let step = self.spelling.nodes[usize::from(node)].forward;
                for (byte, next) in step.spellings() {
                    self.steps += 1;
                    let sub = narrow(self.dict, range, depth, byte);
                    if sub.is_empty() || !self.run(sub, depth + 1, next) {
                        covered = false;
                    }
                }
            }
        }
        if exact && !covered {
            self.record_internal(node, range.begin);
        }
        exact || covered
    }
}
