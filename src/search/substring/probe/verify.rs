// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Hit verification: does a full occurrence of the pattern pass through this code?
//!
//! A hit token can be on several edges of the alignment graph, but only the edges
//! of the planner's cut need trying: every occurrence crosses the cut, and its code
//! there is a hit on a cut edge. For each cut edge `from -> to` the hit token is on,
//! the verifier walks neighboring tokens forward from `to` and backward from `from`
//! along the pattern's [`Spelling`] byte transitions until reaching the sink and
//! source, stopping at the first mismatch or row boundary.

use crate::core::dictionary::{CompactDictionaryView, DictionaryView};
use crate::core::types::Token;
use crate::search::substring::probe::alignment::graph::{Edge as GraphEdge, EdgeKind, Spelling};

/// Pattern offset before any bytes have matched.
const SOURCE: u16 = 0;

/// The endpoints of an alignment-graph edge that lists a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Edge {
    from: u16,
    to: u16,
}

/// The cut edges each token is on, looked up by token.
///
/// A dense array holds, per token, its only cut edge, `NONE`, or `LISTED`. The cut
/// edges of a `LISTED` token are in a separate list sorted by token. Real edges have
/// `from < to`, so the sentinels cannot be mistaken for them.
#[derive(Debug, Default)]
struct TokenEdges {
    /// The token at index zero of the dense arrays.
    first_token: Token,
    /// One edge or sentinel per token from `first_token` to the last token on a cut edge.
    single: Vec<Edge>,
    /// Whether each token contains the whole pattern; empty if none does. Only
    /// `LISTED` tokens consult it: a single edge from the source to the sink already
    /// passes both walks.
    complete: Vec<bool>,
    /// The cut edges of `LISTED` tokens, sorted by token.
    listed: Vec<(Token, Edge)>,
}

/// Sentinel for a token on no cut edge.
const NONE: Edge = Edge { from: 0, to: 0 };

/// Sentinel for a token whose cut edges are in `listed`.
const LISTED: Edge = Edge {
    from: u16::MAX,
    to: u16::MAX,
};

impl TokenEdges {
    /// Indexes the tokens of the cut edges `cut` selects from `edges`.
    /// `sink` identifies complete matches.
    fn new(edges: &[GraphEdge<'_>], cut: &[u32], sink: u16) -> Self {
        let complete = Edge {
            from: SOURCE,
            to: sink,
        };
        let indexed = cut.iter().map(|&at| &edges[at as usize]);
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
            complete: Vec::new(),
            listed: Vec::new(),
        };
        for graph_edge in indexed {
            let edge = endpoints(graph_edge);
            for_each_token(graph_edge, |token| {
                let at = usize::from(token - first_token);
                if edge == complete {
                    if index.complete.is_empty() {
                        index.complete.resize(span, false);
                    }
                    index.complete[at] = true;
                }
                let slot = &mut index.single[at];
                *slot = match *slot {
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

    /// Whether `token` contains the whole pattern, which needs no walk to confirm.
    #[inline]
    fn contains_whole_pattern(&self, token: Token) -> bool {
        let at = usize::from(token.wrapping_sub(self.first_token));
        self.complete.get(at).copied().unwrap_or(false)
    }

    /// The only cut edge of `token`, `NONE`, or `LISTED`.
    #[inline]
    fn single(&self, token: Token) -> Edge {
        let at = usize::from(token.wrapping_sub(self.first_token));
        self.single.get(at).copied().unwrap_or(NONE)
    }

    /// The cut edges of a `LISTED` token, lazily.
    fn listed(&self, token: Token) -> impl Iterator<Item = Edge> + '_ {
        let first = self.listed.partition_point(|&(t, _)| t < token);
        self.listed[first..]
            .iter()
            .take_while(move |&&(t, _)| t == token)
            .map(|&(_, edge)| edge)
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
        EdgeKind::Set(tokens) => Some((*tokens.iter().min()?, *tokens.iter().max()?)),
        EdgeKind::UnenumeratedSet => None,
    }
}

/// Calls `f` on each token `edge` lists.
#[inline]
fn for_each_token(edge: &GraphEdge<'_>, mut f: impl FnMut(Token)) {
    match edge.kind {
        EdgeKind::Single(token) => f(token),
        EdgeKind::Range(range) => (range.begin..=range.last).for_each(f),
        EdgeKind::Set(tokens) => tokens.iter().for_each(|&token| f(token)),
        EdgeKind::UnenumeratedSet => {}
    }
}

/// Hit verifier for a [`ContainsScan`](crate::search::ContainsScan).
///
/// The hit itself is known to match. Follow its outgoing and incoming
/// byte positions through neighboring tokens, stopping at the first mismatch.
/// This requires neither a decoded window nor a search for the match start.
#[derive(Debug)]
pub(super) struct HitVerifier {
    edges: TokenEdges,
    spelling: Spelling,
}

impl HitVerifier {
    /// Compiles cut edges and byte transitions for hit verification.
    pub(super) fn new(spelling: Spelling, edges: &[GraphEdge<'_>], cut: &[u32]) -> Self {
        Self {
            edges: TokenEdges::new(edges, cut, spelling.sink),
            spelling,
        }
    }

    /// Whether an occurrence of a compiled pattern within `codes[row_start..row_end]`
    /// covers the code at `hit`.
    #[inline]
    pub(super) fn check(
        &self,
        dict: CompactDictionaryView<'_>,
        codes: &[Token],
        row_start: usize,
        row_end: usize,
        hit: usize,
    ) -> bool {
        let token = codes[hit];
        let passes = |Edge { from, to }| {
            (to == self.spelling.sink || self.walk::<true>(dict, &codes[hit + 1..row_end], to))
                && (from == SOURCE || self.walk::<false>(dict, &codes[row_start..hit], from))
        };
        match self.edges.single(token) {
            NONE => false,
            LISTED => {
                self.edges.contains_whole_pattern(token) || self.edges.listed(token).any(passes)
            }
            edge => passes(edge),
        }
    }

    #[inline]
    fn walk<const FORWARD: bool>(
        &self,
        dict: CompactDictionaryView<'_>,
        codes: &[Token],
        mut node: u16,
    ) -> bool {
        let end = if FORWARD { self.spelling.sink } else { SOURCE };
        for i in 0..codes.len() {
            let code = codes[if FORWARD { i } else { codes.len() - 1 - i }];
            if usize::from(code) >= dict.num_tokens() {
                return false;
            }
            let token = dict.token(code);
            for j in 0..token.len() {
                let byte = token[if FORWARD { j } else { token.len() - 1 - j }];
                let Some(next) = self.spelling.advance::<FORWARD>(node, byte) else {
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
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::core::dictionary::{CompactDictionary, Dictionary};
    use crate::search::CaseFolding;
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
            edges: TokenEdges {
                first_token: 0,
                single: vec![whole; 1 << 16],
                complete: Vec::new(),
                listed: Vec::new(),
            },
            spelling: Spelling::empty_with_sink(1),
        }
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
        let (graph, spelling) = AlignmentGraph::new(dict, pattern, CaseFolding::Exact).unwrap();
        let edges: Vec<_> = graph.edges().collect();
        let planned = [Isa::Scalar, Isa::Neon, Isa::Avx2, Isa::Avx512Bw]
            .map(|isa| plan::select(&edges, spelling.sink, index.as_view(), isa).cut);
        for cut in [every_edge(&edges)].into_iter().chain(planned) {
            let (_, spelling) = AlignmentGraph::new(dict, pattern, CaseFolding::Exact).unwrap();
            let verifier = HitVerifier::new(spelling, &edges, &cut);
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
        let (graph, spelling) = AlignmentGraph::new(dict, pattern, CaseFolding::Exact).unwrap();
        let edges: Vec<_> = graph.edges().collect();
        let verifier = HitVerifier::new(spelling, &edges, &every_edge(&edges));
        for (row, text) in rows.iter().enumerate() {
            let (start, end) = (row_offsets[row] as usize, row_offsets[row + 1] as usize);
            let verified = start < end && verifier.check(dict, &codes, start, end, end - 1);
            let contains = text.windows(pattern.len()).any(|window| window == pattern);
            assert_eq!(verified, contains, "row {row}: {text:?}");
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
    /// it: `appappapple` holds `appapple` from its second `app` on.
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
    /// and the hit verifier walks bytes directly.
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
        let (graph, _) =
            AlignmentGraph::new(dict.as_view(), b"google", CaseFolding::Exact).unwrap();
        assert!(
            graph
                .edges()
                .any(|e| e.from == 0 && e.to == 2 && matches!(e.kind, EdgeKind::UnenumeratedSet))
        );
        assert_verifier_decides(
            &extra,
            &[b"zzgoogle", b"zzgoogl", b"google", b"zzgo ogle"],
            b"google",
        );
    }
}
