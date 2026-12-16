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

/// Owned form of [`EdgeKind`] stored inside [`BranchingGraph`].
enum OwnedEdgeKind {
    Single(Token),
    Range(TokenRange),
    Set(Box<[Token]>),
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
            let width = pattern
                .iter()
                .map(|&b| case_folding.class(b).width())
                .sum::<usize>();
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
        let mut reachable = vec![false; spelling.nodes.len()];
        reachable[0] = true;
        let mut first = 1;
        // Alternatives are sorted by folded byte. Search the dictionary payload
        // once per first-byte class, keeping only tails compatible with the
        // group's common prefix. Each alternative still has its own nodes.
        let same = |a, b| case_folding.class(a).key == case_folding.class(b).key;
        let mut starts = Vec::new();
        for group in patterns.chunk_by(|a, b| same(a[0], b[0])) {
            starts.clear();
            for (i, &pattern) in group.iter().enumerate() {
                let next = spelling.add(pattern, case_folding, first);
                if group.len() > 1 && i == 0 {
                    let common = pattern
                        .iter()
                        .zip(group[group.len() - 1])
                        .take_while(|&(&a, &b)| same(a, b))
                        .count();
                    spelling.for_each_start(dict, |token, tail| {
                        let mut node = 0;
                        for &byte in tail.iter().take(common) {
                            let Some(next) = spelling.advance::<true>(node, byte) else {
                                return;
                            };
                            node = next;
                        }
                        starts.push((token, tail.len() as u8));
                    });
                }
                let cache = (group.len() > 1).then_some(starts.as_slice());
                Self::collect_starts(&mut edges, dict, &spelling, &mut reachable, cache);
                for from in std::iter::once(0).chain(first..next) {
                    if reachable[usize::from(from)] {
                        DfsCtx {
                            dict,
                            initial: &mut initial,
                            spelling: &spelling,
                            from,
                            edges: &mut edges,
                            reachable: &mut reachable,
                        }
                        .run_from(from);
                    }
                }
                first = next;
            }
        }
        debug_assert_eq!(first, spelling.sink);
        Ok(Self {
            edges,
            walk: spelling,
        })
    }

    /// All edges in fixed order, compatible with [`plan::select`](super::super::plan::select).
    pub(super) fn edges(&self) -> impl Iterator<Item = Edge<'_>> {
        self.edges.iter().map(|edge| {
            let kind = match edge.kind {
                OwnedEdgeKind::Single(tok) => EdgeKind::Single(tok),
                OwnedEdgeKind::Range(range) => EdgeKind::Range(range),
                OwnedEdgeKind::Set(ref tokens) => EdgeKind::Set(tokens),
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
        dict: CompactDictionaryView<'_>,
        spelling: &ByteWalk,
        reachable: &mut [bool],
        cache: Option<&[(Token, u8)]>,
    ) {
        let mut overlaps: Vec<(u16, Option<Vec<Token>>)> = Vec::new();
        let mut contained = Vec::new();
        let mut process = |token: Token, tail: &[u8]| {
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
        };
        if let Some(starts) = cache {
            for &(token, len) in starts {
                let bytes = dict.token(token);
                process(token, &bytes[bytes.len() - usize::from(len)..]);
            }
        } else {
            spelling.for_each_start(dict, process);
        }
        for (to, tokens) in overlaps {
            reachable[usize::from(to)] = true;
            Self::add_start(edges, to, tokens);
        }
        if !contained.is_empty() {
            Self::add_start(edges, spelling.sink, Some(contained));
        }
    }

    fn add_start(edges: &mut Vec<OwnedEdge>, to: u16, tokens: Option<Vec<Token>>) {
        let kind = match tokens {
            Some(tokens) => OwnedEdgeKind::Set(tokens.into_boxed_slice()),
            None => OwnedEdgeKind::UnenumeratedSet,
        };
        edges.push(OwnedEdge { from: 0, to, kind });
    }
}

struct DfsCtx<'a, 'd> {
    dict: CompactDictionaryView<'d>,
    initial: &'a mut [Option<TokenRange>; 256],
    spelling: &'a ByteWalk,
    from: u16,
    edges: &'a mut Vec<OwnedEdge>,
    reachable: &'a mut [bool],
}

impl DfsCtx<'_, '_> {
    fn run_from(&mut self, node: u16) {
        let step = self.spelling.nodes[usize::from(node)].forward;
        for (byte, next) in step.spellings() {
            let sub = *self.initial[usize::from(byte)]
                .get_or_insert_with(|| prefix_range(self.dict, &[byte]));
            if !sub.is_empty() {
                self.run(sub, 1, next);
            }
        }
    }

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
