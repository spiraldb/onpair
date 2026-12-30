// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Hit verification: does a full occurrence of the pattern pass through this code?
//!
//! A hit token can be on several edges of the alignment graph, but only the edges
//! of the planner's cut need trying: every occurrence crosses the cut, and its code
//! there is a hit on a cut edge. For each cut edge `from -> to` the hit token is on,
//! the verifier walks the row in both directions. Branching graphs follow byte
//! transitions through neighboring tokens. Exact single patterns follow token edges:
//!
//! * forward from `to`, matching each next code against the node's greedy edge,
//!   until a code on the node's range edge completes the pattern;
//! * backward from `from`, matching each previous code against the edge entering
//!   the node, until it reaches the source or a token whose suffix starts the pattern.
//!
//! Greedy tokenization leaves each walk a single path, and walks stop at the row
//! boundaries. The hit is confirmed as soon as both walks succeed for one edge.
//! A token that contains the whole pattern is accepted without walking.
//!
//! In a highly repetitive pattern, a token such as a run of one byte can be on an
//! edge at almost every offset, but a hit is tried only on its cut edges, usually
//! few.

use super::alignment::{ByteWalk, Graph};
use crate::core::dictionary::{CompactDictionaryView, DictionaryView};
use crate::core::types::Token;
use crate::search::substring::probe::alignment::graph::{
    AlignmentGraph, Edge as GraphEdge, EdgeKind, Node, Overlap,
};

/// Pattern offset before any bytes have matched.
const SOURCE: u16 = 0;

/// A pattern prefix of at most 16 bytes, packed to compare with a token suffix in
/// one 128-bit operation.
#[derive(Debug, Clone, Copy)]
struct PatternPrefix {
    len: usize,
    bytes: u128,
    mask: u128,
}

impl PatternPrefix {
    /// Packs a nonempty prefix of at most 16 bytes into a masked integer.
    fn new(prefix: &[u8]) -> Self {
        let mut bytes = [0u8; 16];
        bytes[..prefix.len()].copy_from_slice(prefix);
        Self {
            len: prefix.len(),
            bytes: u128::from_le_bytes(bytes),
            mask: u128::MAX >> (8 * (16 - prefix.len())),
        }
    }

    /// Whether `token` ends with this prefix. A code outside the dictionary does
    /// not: walks read row codes, which may be malformed.
    #[inline]
    fn is_tail_of(&self, dict: CompactDictionaryView<'_>, token: Token) -> bool {
        if usize::from(token) >= dict.num_tokens() {
            return false;
        }
        let token_len = dict.token_len(token);
        if token_len < self.len {
            return false;
        }
        // SAFETY: `token` is a valid token ID, checked above. The dictionary
        // guarantees MAX_TOKEN_SIZE readable bytes at every valid token's pointer.
        let window = unsafe { dict.token_ptr(token).cast::<u128>().read_unaligned() };
        (u128::from_le(window) >> (8 * (token_len - self.len))) & self.mask == self.bytes
    }
}

/// The endpoints of an alignment-graph edge that lists a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Edge {
    from: u16,
    to: u16,
}

/// The edges each token is on, looked up by token.
///
/// A dense array holds, per token, one edge or a sentinel. The cut
/// edges of a `LISTED` token are in a separate list sorted by token: a hit is tried
/// only on those, while backward walks need only the dense array. Real edges have
/// `from < to`, so the sentinels cannot be mistaken for them.
#[derive(Debug, Default)]
pub(super) struct TokenEdges {
    /// The token at index zero of the dense arrays.
    first_token: Token,
    /// One edge or sentinel per token from `first_token` to the last token on an edge.
    single: Vec<Edge>,
    /// The cut edges of `LISTED` tokens, sorted by token.
    listed: Vec<(Token, Edge)>,
}

/// Sentinel for a token on no edge.
const NONE: Edge = Edge { from: 0, to: 0 };

/// A direct source-to-sink edge belongs to every cut. It wins over all
/// other edges of the same token, so we never need to list them.
const COMPLETE: Edge = Edge {
    from: u16::MAX,
    to: 0,
};

/// Sentinel for a token whose edges are in `listed`.
const LISTED: Edge = Edge {
    from: u16::MAX,
    to: u16::MAX,
};

impl TokenEdges {
    /// Indexes the tokens of `edges`, and lists for `LISTED` tokens the edges that
    /// `cut` indexes. `sink` identifies complete matches. Tokens go straight into the
    /// dense arrays, so only the cut edges of `LISTED` tokens are sorted.
    fn new(edges: &[GraphEdge<'_>], cut: &[u32], sink: u16) -> Self {
        Self::index(edges.iter(), edges, cut, sink)
    }

    // The exact verifier needs every edge for backward walks. Byte walks
    // only need the cut edges to anchor each hit.
    fn index<'a>(
        indexed: impl Iterator<Item = &'a GraphEdge<'a>> + Clone,
        edges: &[GraphEdge<'_>],
        cut: &[u32],
        sink: u16,
    ) -> Self {
        let complete = Edge {
            from: SOURCE,
            to: sink,
        };
        let Some((first_token, last_token)) = indexed
            .clone()
            .filter_map(token_bounds)
            .reduce(|(lo, hi), (first, last)| (lo.min(first), hi.max(last)))
        else {
            return Self::default();
        };
        let span = usize::from(last_token - first_token) + 1;
        let mut index = Self {
            first_token,
            single: vec![NONE; span],
            listed: Vec::new(),
        };
        for graph_edge in indexed {
            let edge = endpoints(graph_edge);
            for_each_token(graph_edge, |token| {
                let at = usize::from(token - first_token);
                let slot = &mut index.single[at];
                *slot = match *slot {
                    COMPLETE => COMPLETE,
                    _ if edge == complete => COMPLETE,
                    NONE => edge,
                    held if held == edge => held,
                    _ => LISTED,
                };
            });
        }
        for &at in cut {
            let graph_edge = &edges[at as usize];
            let edge = endpoints(graph_edge);
            for_each_token(graph_edge, |token| {
                if index.single[usize::from(token - first_token)] == LISTED {
                    index.listed.push((token, edge));
                }
            });
        }
        index.listed.sort_unstable();
        index.listed.dedup();
        index
    }

    /// The only edge of `token`, or a sentinel.
    #[inline]
    fn single(&self, token: Token) -> Edge {
        let at = usize::from(token.wrapping_sub(self.first_token));
        self.single.get(at).copied().unwrap_or(NONE)
    }

    /// Keep the search for multiple candidate edges off the single-edge path.
    #[inline(never)]
    fn check_listed(&self, token: Token, passes: impl Fn(Edge) -> bool) -> bool {
        let first = self.listed.partition_point(|&(t, _)| t < token);
        self.listed[first..]
            .iter()
            .take_while(move |&&(t, _)| t == token)
            .any(|&(_, edge)| passes(edge))
    }

    #[inline(always)]
    fn check(&self, token: Token, passes: impl Fn(Edge) -> bool) -> bool {
        match self.single(token) {
            NONE => false,
            COMPLETE => true,
            LISTED => self.check_listed(token, passes),
            edge => passes(edge),
        }
    }
}

/// The endpoints of `edge`.
fn endpoints(edge: &GraphEdge<'_>) -> Edge {
    Edge {
        from: edge.from,
        to: edge.to,
    }
}

/// The lowest and the highest token `edge` lists, or `None` if it lists none.
fn token_bounds(edge: &GraphEdge<'_>) -> Option<(Token, Token)> {
    match edge.kind {
        EdgeKind::Single(token) => Some((token, token)),
        EdgeKind::Range(range) => Some((range.begin, range.last)),
        EdgeKind::Ranges(ranges) => Some((ranges.first()?.begin, ranges.last()?.last)),
        EdgeKind::Set(tokens) => Some((*tokens.iter().min()?, *tokens.iter().max()?)),
        EdgeKind::UnenumeratedSet => None,
    }
}

/// Calls `f` on each token `edge` lists. An unenumerated set lists none: its tokens
/// are recognized by their suffix, through `overlaps`.
#[inline]
fn for_each_token(edge: &GraphEdge<'_>, mut f: impl FnMut(Token)) {
    match edge.kind {
        EdgeKind::Single(token) => f(token),
        EdgeKind::Range(range) => (range.begin..=range.last).for_each(f),
        EdgeKind::Ranges(ranges) => {
            for range in ranges {
                (range.begin..=range.last).for_each(&mut f);
            }
        }
        EdgeKind::Set(tokens) => tokens.iter().for_each(|&token| f(token)),
        EdgeKind::UnenumeratedSet => {}
    }
}

/// An alignment edge `0 -> k` with `k` below 16, as backward walks check it.
#[derive(Debug, Clone, Copy)]
struct OverlapEdge {
    /// `pattern[..k]`, which its tokens end with.
    prefix: PatternPrefix,
    /// Whether its tokens are listed, and so on the edge `0 -> k` in `edges`.
    listed: bool,
}

/// Prepared graph walk and the token index for the chosen cut.
#[derive(Debug)]
pub(super) struct HitVerifier {
    edges: TokenEdges,
    walk: Walk,
}

#[derive(Debug)]
enum Walk {
    Tokens(TokenWalk),
    Bytes(ByteWalk),
}

impl HitVerifier {
    #[cfg(test)]
    pub(super) fn new(graph: Graph<'_>, cut: &[u32]) -> Self {
        let token_edges = {
            let edges = graph.edges();
            match &graph {
                Graph::Exact(g, _) => TokenEdges::new(&edges, cut, g.sink()),
                Graph::Branching(g) => {
                    let indexed = cut.iter().map(|&at| &edges[at as usize]);
                    TokenEdges::index(indexed, &edges, cut, g.walk.sink)
                }
            }
        };
        let walk = match graph {
            Graph::Exact(g, pattern) => Walk::Tokens(TokenWalk::new(g, pattern)),
            Graph::Branching(g) => Walk::Bytes(g.walk),
        };
        Self {
            edges: token_edges,
            walk,
        }
    }

    pub(super) fn from_edges(graph: Graph<'_>, token_edges: TokenEdges) -> Self {
        let walk = match graph {
            Graph::Exact(g, pattern) => Walk::Tokens(TokenWalk::new(g, pattern)),
            Graph::Branching(g) => Walk::Bytes(g.walk),
        };
        Self {
            edges: token_edges,
            walk,
        }
    }

    pub(super) fn index_edges(
        graph: &Graph<'_>,
        edges: &[GraphEdge<'_>],
        cut: &[u32],
    ) -> TokenEdges {
        match graph {
            Graph::Exact(g, _) => TokenEdges::new(edges, cut, g.sink()),
            Graph::Branching(g) => {
                let indexed = cut.iter().map(|&at| &edges[at as usize]);
                TokenEdges::index(indexed, edges, cut, g.walk.sink)
            }
        }
    }

    /// Try only the cut edges that contain this token. Every occurrence
    /// crosses the cut, and direct source-to-sink edges need no walk.
    #[inline(always)]
    pub(super) fn check(
        &self,
        dict: CompactDictionaryView<'_>,
        codes: &[Token],
        row_start: usize,
        row_end: usize,
        hit: usize,
    ) -> bool {
        let token = codes[hit];
        match &self.walk {
            Walk::Tokens(walk) => self.edges.check(token, |Edge { from, to }| {
                (to == walk.sink() || walk.forward(to, hit + 1, codes, row_end))
                    && (from == SOURCE
                        || walk.backward(from, hit, codes, row_start, dict, &self.edges))
            }),
            Walk::Bytes(walk) => self.edges.check(token, |Edge { from, to }| {
                (to == walk.sink || walk.walk::<true>(dict, &codes[hit + 1..row_end], to))
                    && (from == SOURCE || walk.walk::<false>(dict, &codes[row_start..hit], from))
            }),
        }
    }
}

#[derive(Debug)]
struct TokenWalk {
    nodes: Vec<Node>,
    overlaps: Vec<Option<OverlapEdge>>,
}

impl TokenWalk {
    fn new(graph: AlignmentGraph, pattern: &[u8]) -> Self {
        let overlaps = graph
            .overlaps
            .iter()
            .enumerate()
            .map(|(length, overlap)| {
                overlap.as_ref().map(|overlap| OverlapEdge {
                    prefix: PatternPrefix::new(&pattern[..length]),
                    listed: matches!(overlap, Overlap::Set(_)),
                })
            })
            .collect();
        Self {
            nodes: graph.nodes,
            overlaps,
        }
    }

    /// The offset after the whole pattern.
    fn sink(&self) -> u16 {
        // At most `ContainsScan::MAX_PATTERN_LEN`, which fits `u16`.
        self.nodes.len() as u16
    }

    /// Walks forward from `node`, starting at `code_index`, until a range-edge token
    /// finishes the pattern. Fails on a mismatch or at `row_end`.
    #[inline(always)]
    fn forward(
        &self,
        mut node: u16,
        mut code_index: usize,
        codes: &[Token],
        row_end: usize,
    ) -> bool {
        while code_index < row_end {
            let code = codes[code_index];
            let at = &self.nodes[node as usize];
            if at.range.is_some_and(|range| range.contains(code)) {
                return true;
            }
            match at.greedy {
                Some((step_token, next_node)) if step_token == code => {
                    node = next_node;
                    code_index += 1;
                }
                _ => return false,
            }
        }
        false
    }

    /// Walks backward from `node` over the codes before `code_end`, until the source
    /// or a token that ends with the pattern prefix. Fails on a mismatch or at
    /// `row_start`.
    #[inline(always)]
    fn backward(
        &self,
        mut node: u16,
        mut code_end: usize,
        codes: &[Token],
        row_start: usize,
        dict: CompactDictionaryView<'_>,
        edges: &TokenEdges,
    ) -> bool {
        // For a given token and internal offset, there is at most one incoming
        // edge: a greedy edge starts at the offset minus the token length, while an
        // alignment edge requires a token longer than the offset. Range edges
        // enter the sink, where backward walks never start.
        while node != SOURCE {
            if code_end <= row_start {
                return false;
            }
            let code = codes[code_end - 1];
            let edge = edges.single(code);
            // Internal positions are strictly between 0 and the sink, so a
            // sentinel can never equal the requested target.
            if edge.to == node {
                node = edge.from;
            } else if edge.from == u16::MAX {
                // LISTED and COMPLETE may both have multiple predecessors.
                let length = dict.token_len(code) as u16;
                if length > node {
                    // The match starts inside this token, so check its suffix.
                    return self
                        .overlap(node)
                        .is_some_and(|overlap| overlap.prefix.is_tail_of(dict, code));
                }
                // Length fixes the predecessor; token identity confirms the step.
                let from = node - length;
                match self.nodes[from as usize].greedy {
                    Some((expected, _)) if expected == code => node = from,
                    _ => return false,
                }
            } else {
                // No listed edge of this token enters `node`, but an unenumerated
                // alignment edge may: its tokens are not listed.
                return self.overlap(node).is_some_and(|overlap| {
                    !overlap.listed && overlap.prefix.is_tail_of(dict, code)
                });
            }
            code_end -= 1;
        }
        true
    }

    /// The alignment edge into `node`, if `node` is an overlap length that has one.
    #[inline]
    fn overlap(&self, node: u16) -> Option<&OverlapEdge> {
        self.overlaps.get(node as usize)?.as_ref()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::core::dictionary::{CompactDictionary, Dictionary};
    use crate::search::index::TokenFrequencyIndex;
    use crate::search::substring::probe::alignment::graph::AlignmentGraph;
    use crate::search::substring::probe::plan;
    use crate::search::substring::probe::scan::Isa;
    use crate::search::tokenize;
    use crate::test_corpus::complete_dictionary;

    /// A hit verifier that accepts every hit: each token's only edge spans the whole
    /// pattern, so scan tests can exercise matching and row lookup on their own.
    pub(crate) fn accepting_verifier() -> HitVerifier {
        let whole = Edge {
            from: SOURCE,
            to: 1,
        };
        HitVerifier {
            walk: Walk::Tokens(TokenWalk {
                nodes: vec![Node::default(); 1],
                overlaps: Vec::new(),
            }),
            edges: TokenEdges {
                first_token: 0,
                single: vec![whole; 1 << 16],
                listed: Vec::new(),
            },
        }
    }

    #[test]
    fn pattern_prefix_matches_token_suffixes() {
        for token_len in 1..=16 {
            for alignment in 0..16 {
                for last in [false, true] {
                    let token: Vec<u8> = (0..token_len).map(|i| (i * 67) as u8).collect();
                    let mut bytes = vec![0xff; alignment];
                    let mut offsets = vec![0u32];
                    if alignment != 0 {
                        offsets.push(alignment as u32);
                    }
                    let id = (offsets.len() - 1) as Token;
                    bytes.extend_from_slice(&token);
                    offsets.push(bytes.len() as u32);
                    if !last {
                        bytes.extend_from_slice(&[0xa5; 16]);
                        offsets.push(bytes.len() as u32);
                    }
                    // Minimum readable padding, with nonzero bytes to ensure
                    // neither neighboring tokens nor padding affect the match.
                    let last_start = offsets[offsets.len() - 2] as usize;
                    bytes.resize(last_start + 16, 0xa5);
                    let dict = CompactDictionaryView::validate_safety(&bytes, &offsets).unwrap();
                    for prefix_len in 1..=16 {
                        let mut prefix = if prefix_len <= token_len {
                            token[token_len - prefix_len..].to_vec()
                        } else {
                            vec![0; prefix_len]
                        };
                        assert_eq!(
                            PatternPrefix::new(&prefix).is_tail_of(dict, id),
                            token.ends_with(&prefix),
                        );
                        for i in 0..prefix_len {
                            prefix[i] ^= 0x80;
                            assert_eq!(
                                PatternPrefix::new(&prefix).is_tail_of(dict, id),
                                token.ends_with(&prefix),
                            );
                            prefix[i] ^= 0x80;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn pattern_prefix_rejects_invalid_token_id() {
        let bytes = [b'a'; 16];
        let offsets = [0, 1];
        let dict = CompactDictionaryView::validate_safety(&bytes, &offsets).unwrap();
        assert!(!PatternPrefix::new(b"a").is_tail_of(dict, 1));
    }

    /// Builds a complete dictionary and greedily encodes the fixture rows.
    fn column(extra: &[&[u8]], rows: &[&[u8]]) -> (CompactDictionary, Vec<Token>, Vec<u32>) {
        let dict = complete_dictionary(extra);
        let mut codes = Vec::new();
        let mut row_offsets = vec![0u32];
        for row in rows {
            codes.extend(tokenize(row, dict.as_view()));
            row_offsets.push(codes.len() as u32);
        }
        (dict, codes, row_offsets)
    }

    /// Every edge of `edges`, as a cut: each hit is tried on all its edges.
    fn every_edge(edges: &[GraphEdge<'_>]) -> Vec<u32> {
        (0..edges.len() as u32).collect()
    }

    /// Tries every row code as a hit and compares the result with byte containment,
    /// with hits tried on every edge, then on each instruction set's planned cut.
    fn assert_verifier_decides(extra: &[&[u8]], rows: &[&[u8]], pattern: &[u8]) {
        let (dict, codes, row_offsets) = column(extra, rows);
        let dict = dict.as_view();
        let index = TokenFrequencyIndex::build(&codes, dict.num_tokens()).unwrap();
        let planned = {
            let graph = Graph::Exact(AlignmentGraph::new(dict, pattern).unwrap(), pattern);
            let edges = graph.edges();
            [Isa::Scalar, Isa::Neon, Isa::Avx2, Isa::Avx512Bw]
                .map(|isa| plan::select(&edges, graph.sink(), index.as_view(), isa).cut)
        };
        let all_edges = {
            let graph = Graph::Exact(AlignmentGraph::new(dict, pattern).unwrap(), pattern);
            let edges = graph.edges();
            every_edge(&edges)
        };
        for cut in [all_edges].into_iter().chain(planned) {
            let graph = Graph::Exact(AlignmentGraph::new(dict, pattern).unwrap(), pattern);
            let verifier = HitVerifier::new(graph, &cut);
            for (row, text) in rows.iter().enumerate() {
                let (start, end) = (row_offsets[row] as usize, row_offsets[row + 1] as usize);
                let verified =
                    (start..end).any(|hit| verifier.check(dict, &codes, start, end, hit));
                let contains = text.windows(pattern.len()).any(|window| window == pattern);
                assert_eq!(
                    verified,
                    contains,
                    "row {row} {:?}, cut {cut:?}",
                    String::from_utf8_lossy(text)
                );
            }
        }
    }

    /// These fixtures can match only at the last token. Anchoring there forces
    /// verification of every preceding token instead of succeeding at an early hit.
    fn assert_last_hit_decides(extra: &[&[u8]], rows: &[&[u8]], pattern: &[u8]) {
        let (dict, codes, row_offsets) = column(extra, rows);
        let dict = dict.as_view();
        let graph = Graph::Exact(AlignmentGraph::new(dict, pattern).unwrap(), pattern);
        let cut = every_edge(&graph.edges());
        let verifier = HitVerifier::new(graph, &cut);
        for (row, text) in rows.iter().enumerate() {
            let (start, end) = (row_offsets[row] as usize, row_offsets[row + 1] as usize);
            let verified = start < end && verifier.check(dict, &codes, start, end, end - 1);
            let contains = text.windows(pattern.len()).any(|window| window == pattern);
            assert_eq!(verified, contains, "row {row}: {text:?}");
        }
    }

    /// Every-edge and planned-cut verifier oracle for branching folded graphs,
    /// covering unenumerated overlaps and matches beginning/ending inside tokens.
    #[test]
    fn branching_verifier_agrees_with_oracle_on_every_edge() {
        use crate::search::CaseFolding;

        let tails: Vec<Vec<u8>> = (b'a'..=b'z').map(|b| vec![b, b'g']).collect();
        let mut extra: Vec<&[u8]> = tails.iter().map(Vec::as_slice).collect();
        extra.extend_from_slice(&[b"GOO", b"gl", b"es", b"agoo", b"xGOOglex"]);
        let rows: &[&[u8]] = &[
            b"google",
            b"GOOGLE",
            b"zGOOgle",
            b"zgoogle",
            b"xagoogles",
            b"xGOOglex",
            b"gooxgle",
            b"zg oogle",
            b"",
        ];
        let (dict, codes, row_offsets) = column(&extra, rows);
        let dict = dict.as_view();
        let index = TokenFrequencyIndex::build(&codes, dict.num_tokens()).unwrap();
        let pattern = b"google";

        for folding in [CaseFolding::UnicodeSimple, CaseFolding::UnicodeSimpleLower] {
            let (all_edges, planned) = {
                let graph = Graph::new(dict, pattern, folding).unwrap();
                let edges = graph.edges();
                let planned = [Isa::Scalar, Isa::Neon, Isa::Avx2, Isa::Avx512Bw]
                    .map(|isa| plan::select(&edges, graph.sink(), index.as_view(), isa).cut);
                (every_edge(&edges), planned)
            };
            for cut in [all_edges].into_iter().chain(planned) {
                let graph = Graph::new(dict, pattern, folding).unwrap();
                let verifier = HitVerifier::new(graph, &cut);
                for (row, text) in rows.iter().enumerate() {
                    let (start, end) = (row_offsets[row] as usize, row_offsets[row + 1] as usize);
                    let verified =
                        (start..end).any(|hit| verifier.check(dict, &codes, start, end, hit));
                    let contains = text
                        .windows(pattern.len())
                        .any(|w| w.eq_ignore_ascii_case(pattern));
                    assert_eq!(verified, contains, "{folding:?} row {row}");
                }
            }
        }
    }

    /// `ab` is on several edges. Its length locates the predecessor, but it
    /// must still fail at the offset that expects the equally long token `xy`.
    #[test]
    fn backward_checks_token_identity() {
        assert_last_hit_decides(
            &[b"ab", b"xy"],
            &[b"abxyabz", b"abababz", b"xyxyabz", b"abz", b""],
            b"abxyabz",
        );
    }

    /// `aba` is both a greedy edge and an enumerated alignment edge.
    /// In `ababaqabaz`, its final `a` starts the occurrence at pattern offset 1.
    #[test]
    fn backward_checks_multi_edge_initial_overlap() {
        assert_last_hit_decides(
            &[b"aba"],
            &[b"ababaqabaz", b"abaqabaz", b"ababaqabz", b"abaz"],
            b"abaqabaz",
        );
    }

    /// The final `b` anchors a long walk back through `a` tokens, which are on an
    /// edge at almost every offset.
    #[test]
    fn backward_handles_long_repeated_prefix() {
        let mut pattern = vec![b'a'; 1024];
        pattern.push(b'b');
        let mut longer = vec![b'a'; 1040];
        longer.push(b'b');
        assert_last_hit_decides(&[], &[&pattern, &longer, &pattern[1..], b"b"], &pattern);
    }

    /// `goo|gl|e` is the alignment-0 parse; `agoo` enters at node 3 with the
    /// pattern's head as its tail; `es` ends it inside a longer token; `gooxgle`
    /// and `gogle` hit the same tokens and must fail.
    #[test]
    fn interior_entry_and_exit_layouts() {
        assert_verifier_decides(
            &[b"goo", b"gl", b"es", b"agoo", b"oo"],
            &[
                b"google",
                b"xagoogle",
                b"googles",
                b"gooxgle",
                b"gogle",
                b"agoo gl e",
                b"",
            ],
            b"google",
        );
    }

    /// The pattern further inside one token, and a token the pattern is a
    /// prefix of, are both a single step from source to sink.
    #[test]
    fn whole_pattern_inside_one_token() {
        assert_verifier_decides(
            &[b"xgooglex", b"googlez", b"goo", b"gl"],
            &[b"xgooglex", b"googlez", b"xgoogle", b"goog"],
            b"google",
        );
    }

    /// `ab` is the greedy edge out of the source and on the range edge out of
    /// node 2, so each hit tries both edges; only one of them confirms.
    #[test]
    fn a_token_on_two_edges() {
        assert_verifier_decides(
            &[b"ab"],
            &[b"abab", b"xabab", b"ababx", b"abxab", b"ab", b"aabb"],
            b"abab",
        );
    }

    /// An occurrence cannot cross a row boundary: `goo` ending one row and
    /// `gle` starting the next is no match, and the walk stops at the row.
    #[test]
    fn walk_stops_at_the_row() {
        assert_verifier_decides(&[b"goo", b"gl"], &[b"goo", b"gle", b"google"], b"google");
    }

    /// A failed trial at one hit must not cost the occurrence starting inside
    /// it: `appappapple` holds `appapple` from its second `app` on, and the
    /// first `app` fails on the edge of the pattern's first `app` before the third
    /// `app` confirms on the edge of its second. A streaming matcher needs a KMP
    /// back-edge here; the anchored walk tries every hit on every edge instead. Three
    /// dictionaries parse the row three ways.
    #[test]
    fn overlapping_occurrence_needs_no_back_edge() {
        let rows: &[&[u8]] = &[
            b"appappapple",
            b"appapple",
            b"appappappapple",
            b"xappappapplex",
            b"appappaple",
            b"appapp",
            b"apple",
        ];
        assert_verifier_decides(&[b"app", b"le"], rows, b"appapple");
        assert_verifier_decides(&[b"app", b"apple", b"le"], rows, b"appapple");
        assert_verifier_decides(&[b"appa", b"pp", b"pple", b"le"], rows, b"appapple");
        assert_verifier_decides(
            &[b"aa", b"aab", b"aabaaabaa"],
            &[b"aabaaabaa", b"aabaab", b"aaa", b"baaab"],
            b"aaa",
        );
    }

    /// More than 16 tokens end with `g`, so the one-byte overlap is unenumerated
    /// and the hit verifier checks the token suffix directly.
    #[test]
    fn entry_through_a_set() {
        let tails: Vec<Vec<u8>> = (b'a'..=b'z').map(|b| vec![b, b'g']).collect();
        let mut extra: Vec<&[u8]> = tails.iter().map(Vec::as_slice).collect();
        extra.extend_from_slice(&[b"oo", b"gl"]);
        assert_verifier_decides(
            &extra,
            &[b"zgoogle", b"zgoogl", b"google", b"zg oogle"],
            b"google",
        );
    }

    /// More than 512 tokens end with `go`, so this overlap of two bytes is unenumerated
    /// as well, and the walk reaches the source through the token's suffix.
    #[test]
    fn entry_through_a_two_byte_set() {
        let tails: Vec<Vec<u8>> = (b'a'..=b'z')
            .flat_map(|first| (b'a'..=b'z').map(move |second| vec![first, second, b'g', b'o']))
            .collect();
        let mut extra: Vec<&[u8]> = tails.iter().map(Vec::as_slice).collect();
        extra.extend_from_slice(&[b"og", b"le"]);
        let (dict, _, _) = column(&extra, &[]);
        let graph = AlignmentGraph::new(dict.as_view(), b"google").unwrap();
        assert!(matches!(graph.overlaps[2], Some(Overlap::UnenumeratedSet)));
        assert_verifier_decides(
            &extra,
            &[b"zzgoogle", b"zzgoogl", b"google", b"zzgo ogle"],
            b"google",
        );
    }
}
