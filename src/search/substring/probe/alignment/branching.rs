// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A branching alignment graph. Token edges are needed only for planning.
//! Byte transitions let the verifier walk across token boundaries in either
//! direction, even when a token ends partway through a UTF-8 alias.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hash, Hasher, RandomState};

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
pub(crate) struct Step {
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

    pub(crate) fn spellings(self) -> impl Iterator<Item = (u8, u16)> {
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
    fn new(patterns: &[&[u8]], case_folding: CaseFolding) -> Result<Self, ContainsError> {
        // An n-byte spelling adds n - 1 internal nodes. Both endpoints are shared.
        let mut length = 1usize;
        for &pattern in patterns {
            let width = case_folding.expanded_len(pattern);
            length += width - 1;
            if length > usize::from(u16::MAX) {
                return Err(ContainsError::PatternTooLong {
                    length,
                    max: usize::from(u16::MAX),
                });
            }
        }
        Ok(Self {
            nodes: vec![Position::default(); length + 1],
            sink: length as u16,
        })
    }

    /// Every internal position belongs to one pattern. Source.forward and
    /// sink.backward can be reused: verification only ever walks *toward*
    /// these endpoints. Return the next unused internal ID.
    fn add(&mut self, pattern: &[u8], case_folding: CaseFolding, mut next: u16) -> u16 {
        let mut from = 0u16;
        for (index, &byte) in pattern.iter().enumerate() {
            let class = case_folding.class(byte);
            let alt = class.alias;
            let first_mid = next;
            next += alt.len().saturating_sub(1) as u16;
            let to = if index + 1 == pattern.len() {
                self.sink
            } else {
                next += 1;
                next - 1
            };
            let mut forward = Step::literal(class.key, to);
            forward.other = class.other;
            let mut backward = Step {
                next: from,
                ..forward
            };
            if !alt.is_empty() {
                forward.alternative = alt[0];
                forward.via = first_mid;
                backward.alternative = alt[alt.len() - 1];
                backward.via = first_mid + (alt.len() - 2) as u16;
                for (i, pair) in alt.windows(2).enumerate() {
                    let mid = first_mid + i as u16;
                    self.nodes[usize::from(mid)] = Position {
                        forward: Step::literal(
                            pair[1],
                            if mid == backward.via { to } else { mid + 1 },
                        ),
                        backward: Step::literal(
                            pair[0],
                            if mid == first_mid { from } else { mid - 1 },
                        ),
                    };
                }
            }
            self.nodes[usize::from(from)].forward = forward;
            self.nodes[usize::from(to)].backward = backward;
            from = to;
        }
        next
    }

    /// Updates shortest forward byte distance to `sink` for internal nodes in
    /// `first..next` and for source node `0` (whose `forward` step must reflect
    /// the current pattern).
    fn compute_min_steps_to_sink(&self, first: u16, next: u16, dist: &mut [u8]) {
        let cap = (MAX_TOKEN_SIZE + 1) as u8;
        for u in (usize::from(first)..usize::from(next)).rev() {
            let step = self.nodes[u].forward;
            let mut best = dist[usize::from(step.next)].saturating_add(1);
            if step.alternative != 0 {
                best = best.min(dist[usize::from(step.via)].saturating_add(1));
            }
            dist[u] = best.min(cap);
        }
        let step0 = self.nodes[0].forward;
        let mut best0 = dist[usize::from(step0.next)].saturating_add(1);
        if step0.alternative != 0 {
            best0 = best0.min(dist[usize::from(step0.via)].saturating_add(1));
        }
        dist[0] = best0.min(cap);
    }

    #[inline]
    pub(crate) fn forward_step(&self, node: u16) -> Step {
        self.nodes[usize::from(node)].forward
    }

    #[inline]
    pub(crate) fn backward_step(&self, node: u16) -> Step {
        self.nodes[usize::from(node)].backward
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

/// A raw-byte prefix trie over alternatives sharing a first-byte class.
/// Walking each dictionary tail once through the trie avoids replaying
/// surviving tails across every alternative in the group.
struct StartTrie {
    nodes: Vec<TrieNode>,
}

#[derive(Default)]
struct TrieNode {
    /// Outgoing `(byte, child_id)` edges, sorted by `byte`.
    children: Vec<(u8, u32)>,
    /// True iff a complete pattern in the prefix-free group ends here.
    is_terminal: bool,
    /// `ByteWalk` internal node IDs corresponding to this trie prefix.
    walk_nodes: Vec<u16>,
}

impl StartTrie {
    fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
        }
    }

    #[inline]
    fn child(&self, node: u32, byte: u8) -> Option<u32> {
        let children = &self.nodes[node as usize].children;
        if children.len() <= 8 {
            children.iter().find(|&&(b, _)| b == byte).map(|&(_, c)| c)
        } else {
            children
                .binary_search_by_key(&byte, |&(b, _)| b)
                .ok()
                .map(|idx| children[idx].1)
        }
    }

    fn link(&mut self, parent: u32, byte: u8, child: u32) {
        let children = &mut self.nodes[parent as usize].children;
        match children.binary_search_by_key(&byte, |&(b, _)| b) {
            Ok(_) => {}
            Err(pos) => children.insert(pos, (byte, child)),
        }
    }

    /// Inserts `pattern`'s byte transitions (whose `ByteWalk` internal nodes
    /// begin at `first`) into the trie.
    fn insert(&mut self, pattern: &[u8], case_folding: CaseFolding, mut next: u16) {
        let mut cur = 0u32;
        for (index, &byte) in pattern.iter().enumerate() {
            let class = case_folding.class(byte);
            let alt = class.alias;
            let first_mid = next;
            next += alt.len().saturating_sub(1) as u16;
            let is_last = index + 1 == pattern.len();
            let walk_to = if is_last {
                0
            } else {
                next += 1;
                next - 1
            };

            let target = if let Some(existing) = self.child(cur, class.key) {
                existing
            } else {
                let id = self.nodes.len() as u32;
                self.nodes.push(TrieNode::default());
                self.link(cur, class.key, id);
                if class.other != class.key {
                    self.link(cur, class.other, id);
                }
                id
            };

            if !alt.is_empty() {
                let mut prev = cur;
                for (i, &b) in alt[..alt.len() - 1].iter().enumerate() {
                    let mid_trie = if let Some(existing) = self.child(prev, b) {
                        existing
                    } else {
                        let id = self.nodes.len() as u32;
                        self.nodes.push(TrieNode::default());
                        self.link(prev, b, id);
                        id
                    };
                    self.nodes[mid_trie as usize]
                        .walk_nodes
                        .push(first_mid + i as u16);
                    prev = mid_trie;
                }
                self.link(prev, alt[alt.len() - 1], target);
            }

            if is_last {
                self.nodes[target as usize].is_terminal = true;
            } else {
                self.nodes[target as usize].walk_nodes.push(walk_to);
            }
            cur = target;
        }
    }
}

/// Deduplicates identical `TokenRange` slices stored in `ranges_pool` so
/// alternatives sharing a suffix reuse the same pool slice.
struct RangeInterner {
    hasher: RandomState,
    buckets: HashMap<u64, Vec<(u32, u32)>>,
}

impl RangeInterner {
    fn new() -> Self {
        Self {
            hasher: RandomState::new(),
            buckets: HashMap::new(),
        }
    }

    fn intern(&mut self, pool: &mut Vec<TokenRange>, ranges: &[TokenRange]) -> (u32, u32) {
        let mut h = self.hasher.build_hasher();
        ranges.len().hash(&mut h);
        for r in ranges {
            r.begin.hash(&mut h);
            r.last.hash(&mut h);
        }
        let hash = h.finish();
        let entry = self.buckets.entry(hash).or_default();
        for &(start, len) in entry.iter() {
            if len as usize == ranges.len()
                && &pool[start as usize..start as usize + len as usize] == ranges
            {
                return (start, len);
            }
        }
        let start = pool.len() as u32;
        let len = ranges.len() as u32;
        pool.extend_from_slice(ranges);
        entry.push((start, len));
        (start, len)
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
    /// Builds an alignment DAG for nonempty patterns with disjoint internal nodes.
    pub(super) fn new(
        dict: CompactDictionaryView<'_>,
        patterns: &[&[u8]],
        case_folding: CaseFolding,
    ) -> Result<Self, ContainsError> {
        let mut spelling = ByteWalk::new(patterns, case_folding)?;
        // Every reachable position starts a token lookup. Reuse the first
        // byte ranges already needed for dictionary validation.
        let mut initial = [None; 256];
        for &byte in patterns.iter().copied().flatten() {
            if initial[usize::from(byte)].is_none() {
                let range = prefix_range(dict, &[byte]);
                if range.is_empty() || dict.token_len(range.begin) != 1 {
                    return Err(ContainsError::MissingByteToken { byte });
                }
                initial[usize::from(byte)] = Some(range);
            }
        }
        let mut edges = Vec::new();
        let mut sets_pool = Vec::new();
        let mut ranges_pool = Vec::new();
        let mut range_interner = RangeInterner::new();
        let mut reachable = vec![false; spelling.nodes.len()];
        reachable[0] = true;
        let mut min_steps_to_sink = vec![(MAX_TOKEN_SIZE + 1) as u8; spelling.nodes.len()];
        min_steps_to_sink[usize::from(spelling.sink)] = 0;
        let mut internal_set_budget = MAX_INTERNAL_SET_TOKENS;
        let mut first = 1u16;

        // Alternatives are sorted by folded byte. Search the dictionary payload
        // once per first-byte class through a prefix trie so each token tail is
        // walked once regardless of how many alternatives share the first byte.
        let same = |a, b| case_folding.class(a).key == case_folding.class(b).key;
        for group in patterns.chunk_by(|a, b| same(a[0], b[0])) {
            if group.len() == 1 {
                let pattern = group[0];
                let next = spelling.add(pattern, case_folding, first);
                spelling.compute_min_steps_to_sink(first, next, &mut min_steps_to_sink);
                Self::collect_starts_single(
                    &mut edges,
                    &mut sets_pool,
                    dict,
                    &spelling,
                    &mut reachable,
                );
                for from in std::iter::once(0).chain(first..next) {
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
                            range_interner: &mut range_interner,
                            reachable: &mut reachable,
                            internal_set_budget: &mut internal_set_budget,
                            internal: Vec::new(),
                            sink_ranges: Vec::new(),
                            steps: 0,
                        }
                        .run_from(from);
                    }
                }
                first = next;
                continue;
            }

            let mut trie = StartTrie::new();
            let mut spans = Vec::with_capacity(group.len());
            for &pattern in group {
                let next = spelling.add(pattern, case_folding, first);
                let step0 = spelling.nodes[0].forward;
                trie.insert(pattern, case_folding, first);
                spans.push((step0, first, next));
                first = next;
            }
            Self::collect_starts_group(
                &mut edges,
                &mut sets_pool,
                dict,
                &spelling,
                &trie,
                &mut reachable,
            );
            for (step0, pat_first, pat_next) in spans {
                spelling.nodes[0].forward = step0;
                spelling.compute_min_steps_to_sink(pat_first, pat_next, &mut min_steps_to_sink);
                for from in std::iter::once(0).chain(pat_first..pat_next) {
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
                            range_interner: &mut range_interner,
                            reachable: &mut reachable,
                            internal_set_budget: &mut internal_set_budget,
                            internal: Vec::new(),
                            sink_ranges: Vec::new(),
                            steps: 0,
                        }
                        .run_from(from);
                    }
                }
            }
        }
        debug_assert_eq!(first, spelling.sink);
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

    /// Single-pattern start scan: avoids trie construction when a first-byte
    /// group has one alternative.
    fn collect_starts_single(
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
            let kind = match tokens {
                Some(tokens) => push_set(sets_pool, &tokens),
                None => OwnedEdgeKind::UnenumeratedSet,
            };
            edges.push(OwnedEdge { from: 0, to, kind });
        }
        if !contained.is_empty() {
            edges.push(OwnedEdge {
                from: 0,
                to: spelling.sink,
                kind: push_set(sets_pool, &contained),
            });
        }
    }

    /// Multi-pattern start scan: walks each matching dictionary tail once
    /// through the group's prefix trie and shares overlap sets across
    /// alternatives that share that prefix.
    fn collect_starts_group(
        edges: &mut Vec<OwnedEdge>,
        sets_pool: &mut Vec<Token>,
        dict: CompactDictionaryView<'_>,
        spelling: &ByteWalk,
        trie: &StartTrie,
        reachable: &mut [bool],
    ) {
        enum OverlapBucket {
            Empty,
            Tokens(Vec<Token>),
            Unenumerated,
        }
        let mut overlaps: Vec<OverlapBucket> = (0..trie.nodes.len())
            .map(|_| OverlapBucket::Empty)
            .collect();
        let mut touched = Vec::new();
        let mut contained = Vec::new();

        spelling.for_each_start(dict, |token, tail| {
            let mut u = 0u32;
            for &byte in tail {
                let Some(next) = trie.child(u, byte) else {
                    return;
                };
                u = next;
                if trie.nodes[u as usize].is_terminal {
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
            match &mut overlaps[u as usize] {
                bucket @ OverlapBucket::Empty => {
                    *bucket = OverlapBucket::Tokens(vec![token]);
                    touched.push(u);
                }
                bucket @ OverlapBucket::Tokens(_) => {
                    if let OverlapBucket::Tokens(list) = bucket
                        && list.last() != Some(&token)
                    {
                        if list.len() < limit {
                            list.push(token);
                        } else {
                            *bucket = OverlapBucket::Unenumerated;
                        }
                    }
                }
                OverlapBucket::Unenumerated => {}
            }
        });

        for u in touched {
            let kind = match std::mem::replace(&mut overlaps[u as usize], OverlapBucket::Empty) {
                OverlapBucket::Tokens(tokens) => push_set(sets_pool, &tokens),
                OverlapBucket::Unenumerated => OwnedEdgeKind::UnenumeratedSet,
                OverlapBucket::Empty => continue,
            };
            for &to in &trie.nodes[u as usize].walk_nodes {
                reachable[usize::from(to)] = true;
                edges.push(OwnedEdge { from: 0, to, kind });
            }
        }
        if !contained.is_empty() {
            edges.push(OwnedEdge {
                from: 0,
                to: spelling.sink,
                kind: push_set(sets_pool, &contained),
            });
        }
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
    range_interner: &'a mut RangeInterner,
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
                let (start, len) = self
                    .range_interner
                    .intern(self.ranges_pool, &self.sink_ranges);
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
