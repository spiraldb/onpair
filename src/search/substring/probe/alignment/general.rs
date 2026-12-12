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

use super::graph::{Edge, EdgeKind};
use super::starts::{MAX_ENUMERATED_TOKENS, MAX_SINGLE_BYTE_TOKENS, token_at};
use crate::core::dictionary::{CompactDictionaryView, DictionaryView};
use crate::core::types::{MAX_TOKEN_SIZE, Token, TokenRange};
use crate::search::CaseFolding;
use crate::search::lookup::{narrow, prefix_range};
use crate::search::substring::ContainsError;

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

/// One byte transition, in either direction. Case variants go to the same
/// node. A Unicode alternative instead enters a chain of UTF-8 bytes.
#[derive(Clone, Copy, Debug, Default)]
struct Step {
    byte: u8,
    upper: u8,
    next: u16,
    // Only a non-ASCII byte can start an alternative, so zero means absent.
    alternative: u8,
    via: u16,
}

impl Step {
    fn literal(byte: u8, next: u16) -> Self {
        Self {
            byte,
            upper: byte,
            next,
            ..Self::default()
        }
    }

    #[inline]
    fn advance(self, byte: u8) -> Option<u16> {
        if byte == self.byte || byte == self.upper {
            Some(self.next)
        } else if self.alternative != 0 && byte == self.alternative {
            Some(self.via)
        } else {
            None
        }
    }

    fn spellings(self) -> impl Iterator<Item = (u8, u16)> {
        std::iter::once((self.byte, self.next))
            .chain((self.upper != self.byte).then_some((self.upper, self.next)))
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

fn unicode_alternative(byte: u8, mode: CaseFolding) -> &'static [u8] {
    match (mode, byte.to_ascii_lowercase()) {
        (CaseFolding::UnicodeSimple, b's') => "ſ".as_bytes(),
        (CaseFolding::UnicodeSimple, b'k') => "K".as_bytes(),
        _ => &[],
    }
}

impl Spelling {
    fn new(pattern: &[u8], mode: CaseFolding) -> Result<Self, ContainsError> {
        let length = pattern
            .iter()
            .map(|&b| unicode_alternative(b, mode).len().max(1))
            .sum::<usize>();
        let sink = u16::try_from(length).map_err(|_| ContainsError::PatternTooLong {
            length,
            max: usize::from(u16::MAX),
        })?;
        let mut nodes = vec![Position::default(); length + 1];
        let mut from = 0u16;
        for &byte in pattern {
            let alt = unicode_alternative(byte, mode);
            let to = from + alt.len().max(1) as u16;
            let mut forward = Step::literal(byte, to);
            if mode != CaseFolding::Exact {
                forward.byte = byte.to_ascii_lowercase();
                forward.upper = byte.to_ascii_uppercase();
            }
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

    #[inline]
    pub(crate) fn advance<const FORWARD: bool>(&self, node: u16, byte: u8) -> Option<u16> {
        let pos = &self.nodes[usize::from(node)];
        if FORWARD { pos.forward } else { pos.backward }.advance(byte)
    }
}

/// Token edges for planning. Only the byte transitions survive preparation.
pub(crate) struct GeneralGraph {
    edges: Vec<OwnedEdge>,
    token_sets: Vec<Box<[Token]>>,
}

impl GeneralGraph {
    /// Builds an alignment DAG for a nonempty pattern.
    pub(crate) fn new(
        dict: CompactDictionaryView<'_>,
        pattern: &[u8],
        mode: CaseFolding,
    ) -> Result<(Self, Spelling), ContainsError> {
        let spelling = Spelling::new(pattern, mode)?;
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
        let (payload, offsets) = dict.token_payload();
        let mut overlaps: Vec<(u16, Option<Vec<Token>>)> = Vec::new();
        let mut contained = Vec::new();
        let mut tok_id = 0usize;
        let mut process_hit = |hit: usize| {
            tok_id = token_at(offsets, tok_id, hit);
            if hit == offsets[tok_id] as usize {
                return;
            }
            let tail = &payload[hit..offsets[tok_id + 1] as usize];
            let token = tok_id as Token;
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
        let first = spelling.nodes[0].forward;
        if first.alternative != 0 {
            memchr::memchr3_iter(first.byte, first.upper, first.alternative, payload)
                .for_each(&mut process_hit);
        } else if first.byte != first.upper {
            memchr::memchr2_iter(first.byte, first.upper, payload).for_each(&mut process_hit);
        } else {
            memchr::memchr_iter(first.byte, payload).for_each(&mut process_hit);
        }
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
