// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! End-to-end tests of substring search against byte-level containment, plus graph
//! and planning invariants. Matchers, the resolver, the hit verifier and the cut
//! solver have their own unit tests.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use super::alignment::graph::{AlignmentGraph, Edge};
use super::alignment::mincut::MinCut;
use super::alignment::starts::tests::check_starts;
use super::plan::{self, CostModel};
use super::scan::{MatcherKind, detect_isa};
use super::{ContainsScan, ProbeCover, Query};
use crate::ColumnView;
use crate::core::dictionary::{CompactDictionaryView, Dictionary, DictionaryView};
use crate::core::types::{MAX_TOKEN_SIZE, Token, TokenRange};
use crate::search::index::{TokenFrequencyIndex, TokenFrequencyIndexView};
use crate::search::substring::{ContainsDfa, ContainsError, row_contains};
use crate::search::tokenize;
use crate::test_corpus::{byte_contains, compress_rows, dictionary};

fn sink_reachable_avoiding<'g>(
    graph: &'g AlignmentGraph,
    blocked: impl Fn(&Edge<'g>) -> bool,
) -> bool {
    let node_count = usize::from(graph.sink()) + 1;
    let mut adjacency = vec![Vec::new(); node_count];
    for edge in graph.edges() {
        adjacency[edge.from as usize].push(edge);
    }
    let mut seen = vec![false; node_count];
    let mut stack = vec![0];
    seen[0] = true;
    while let Some(node) = stack.pop() {
        if node == graph.sink() as usize {
            return true;
        }
        for edge in &adjacency[node] {
            let next = edge.to as usize;
            if !seen[next] && !blocked(edge) {
                seen[next] = true;
                stack.push(next);
            }
        }
    }
    false
}

/// Builder guarantees relied on by the infallible cut solver and hit verifier, and
/// the edge frequencies the planner weighs cuts with.
fn check_graph(
    view: ColumnView<'_, u32>,
    frequencies: TokenFrequencyIndexView<'_>,
    pattern: &[u8],
) {
    let graph = AlignmentGraph::new(view.dict, pattern).unwrap();
    assert_eq!(usize::from(graph.sink()), pattern.len());
    assert!(graph.edges().all(|edge| edge.from < edge.to));
    assert!(
        !sink_reachable_avoiding(&graph, Edge::cuttable),
        "a path has no probe: {pattern:?}"
    );
    for edge in graph.edges().filter(Edge::cuttable) {
        let cover = ProbeCover::from_edge_cut(std::iter::once(edge));
        let matched = view
            .codes
            .iter()
            .filter(|&&code| cover.contains(code))
            .count();
        assert_eq!(
            plan::edge_frequency(&edge, frequencies) as usize,
            matched,
            "{edge:?}: {pattern:?}"
        );
    }
}

/// Original bytes are the oracle; repeat execution to check reuse and appending.
fn check(view: ColumnView<'_, u32>, rows: &[&[u8]], patterns: &[&[u8]]) {
    let index = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
    let frequencies = index.as_view();
    for &pattern in patterns {
        let expected: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(row, bytes)| byte_contains(bytes, pattern).then_some(row))
            .collect();
        if !pattern.is_empty() {
            check_starts(view.dict, pattern);
            check_graph(view, frequencies, pattern);
        }
        check_scan(view, frequencies, pattern, &expected);
        assert_eq!(
            view.rows_containing_with_scan(pattern, frequencies)
                .unwrap(),
            expected,
            "column scan: {pattern:?}"
        );
        let sampled = ContainsScan::new_sampled(pattern, view.dict, view.codes).unwrap();
        let mut rows = Vec::new();
        sampled.scan(view.codes, view.row_offsets, &mut rows);
        assert_eq!(rows, expected, "sampled scan: {pattern:?}");
        if pattern.len() <= ContainsDfa::MAX_PATTERN_LEN {
            assert_eq!(
                view.rows_containing(pattern).unwrap(),
                expected,
                "DFA: {pattern:?}"
            );
        }
    }
}

/// Checks a prepared scan's expected hits and hit density, and its rows over two
/// runs to check reuse and appending.
fn check_scan(
    view: ColumnView<'_, u32>,
    frequencies: TokenFrequencyIndexView<'_>,
    pattern: &[u8],
    expected: &[usize],
) {
    let scan = ContainsScan::new(pattern, view.dict, frequencies).unwrap();
    let covered = view
        .codes
        .iter()
        .filter(|&&code| scan.probe_cover().is_some_and(|cover| cover.contains(code)))
        .count();
    assert_eq!(
        scan.expected_hits(frequencies).unwrap() as usize,
        covered,
        "{pattern:?}"
    );
    // Packing uses the planning stream's density, which this index describes.
    if let Query::Scan(prepared) = &scan.query {
        let density = if view.codes.is_empty() {
            0.0
        } else {
            covered as f64 / view.codes.len() as f64
        };
        assert_eq!(prepared.hit_density, density, "{pattern:?}");
    }
    let mut actual = vec![usize::MAX];
    let mut appended = actual.clone();
    for _ in 0..2 {
        scan.scan(view.codes, view.row_offsets, &mut actual);
        appended.extend_from_slice(expected);
        assert_eq!(actual, appended, "scan: {pattern:?}");
    }
}

#[test]
fn pattern_limits_are_independent() {
    let long_row = vec![b'a'; 300];
    let rows: &[&[u8]] = &[&long_row, b"abc", b"aaaaaaaaaa"];
    let column = compress_rows(rows);
    let view = column.view();
    let frequencies = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
    check(view, rows, &[&long_row[..255], &long_row[..256]]);
    assert_eq!(
        view.rows_containing(&long_row[..256]),
        Err(ContainsError::PatternTooLong {
            length: 256,
            max: ContainsDfa::MAX_PATTERN_LEN,
        })
    );
    let oversized = vec![b'a'; ContainsScan::MAX_PATTERN_LEN + 1];
    let too_long = ContainsError::PatternTooLong {
        length: oversized.len(),
        max: ContainsScan::MAX_PATTERN_LEN,
    };
    assert_eq!(
        view.rows_containing_with_scan(&oversized, frequencies.as_view()),
        Err(too_long)
    );
    assert_eq!(
        ContainsScan::new_sampled(&oversized, view.dict, view.codes).unwrap_err(),
        too_long
    );
}

/// The longest accepted pattern places the sink at `u16::MAX`, the largest
/// pattern offset that graph edges and the hit verifier can store.
#[test]
fn longest_pattern_reaches_the_largest_offset() {
    let mut rng = StdRng::seed_from_u64(7);
    let pattern: Vec<u8> = (0..ContainsScan::MAX_PATTERN_LEN)
        .map(|_| rng.random_range(b'a'..=b'z'))
        .collect();
    let mut wrong_first = pattern.clone();
    wrong_first[0] = b'0';
    let mut wrong_last = pattern.clone();
    wrong_last[pattern.len() - 1] = b'0';
    let padded = [b"xx".as_slice(), &pattern, b"yy"].concat();
    let rows: &[&[u8]] = &[&padded, &wrong_first, &pattern[1..], &pattern, &wrong_last];
    let column = compress_rows(rows);
    let view = column.view();
    let frequencies = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
    let graph = AlignmentGraph::new(view.dict, &pattern).unwrap();
    assert_eq!(graph.sink(), u16::MAX);
    assert_eq!(
        view.rows_containing_with_scan(&pattern, frequencies.as_view()),
        Ok(vec![0, 3])
    );
}

/// Malformed row offsets panic with `BadRowOffsets`: the outer ones always, inner
/// ones once the scan reads their row.
#[test]
fn scan_rejects_malformed_row_offsets() {
    let column = compress_rows(&[b"alpha", b"beta"]);
    let view = column.view();
    let frequencies = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
    let len = view.codes.len() as u32;
    let scan = ContainsScan::new(b"alpha", view.dict, frequencies.as_view()).unwrap();
    let everything = ContainsScan::new(b"", view.dict, frequencies.as_view()).unwrap();
    let cases: [&[u32]; 4] = [
        // The first offset after the last, and the last past the code stream.
        &[2, 1],
        &[0, len + 1],
        // An inner offset past the last: the end of the first row, read when the
        // scan starts, and of a row holding a hit.
        &[0, len, len - 1],
        &[0, 0, len, len - 1],
    ];
    let assert_rejects = |scan: &ContainsScan<'_>, offsets: &[u32]| {
        let panic = catch_unwind(AssertUnwindSafe(|| {
            scan.scan(view.codes, offsets, &mut Vec::new());
        }))
        .expect_err("malformed offsets must panic");
        let message = panic.downcast_ref::<String>().unwrap();
        assert!(
            message.contains("row offsets must be non-decreasing"),
            "{offsets:?}: {message}"
        );
    };
    for offsets in cases {
        assert_rejects(&scan, offsets);
    }
    // The empty pattern reads no inner offsets, but checks the outer ones.
    for offsets in &cases[..2] {
        assert_rejects(&everything, offsets);
    }
}

/// Both engines treat a code outside the dictionary as matching nothing, so an
/// occurrence cannot span it.
#[test]
fn codes_outside_the_dictionary_never_match() {
    let column = compress_rows(&[b"alpha"]);
    let view = column.view();
    let frequencies = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
    let scan = ContainsScan::new(b"alpha", view.dict, frequencies.as_view()).unwrap();
    let dfa = ContainsDfa::new(b"alpha", view.dict).unwrap();
    let alpha = view.codes;
    for outside in [view.dict.num_tokens() as Token, Token::MAX] {
        for (codes, contains) in [
            (vec![outside], false),
            ([&[outside], alpha, &[outside]].concat(), true),
            ([&alpha[..2], &[outside], &alpha[2..]].concat(), false),
        ] {
            let mut rows = Vec::new();
            scan.scan(&codes, &[0, codes.len() as u32], &mut rows);
            assert_eq!(rows == [0], contains, "scan: {codes:?}");
            assert_eq!(row_contains(&codes, &dfa), contains, "DFA: {codes:?}");
            // Sampling skips such codes rather than failing.
            let sampled = ContainsScan::new_sampled(b"alpha", view.dict, &codes).unwrap();
            let mut rows = Vec::new();
            sampled.scan(&codes, &[0, codes.len() as u32], &mut rows);
            assert_eq!(rows == [0], contains, "sampled scan: {codes:?}");
        }
    }
}

/// A frequency index without one entry per dictionary token is rejected when
/// preparing a scan and when counting its expected hits.
#[test]
fn mismatched_frequency_index_is_an_error() {
    let column = compress_rows(&[b"abc"]);
    let view = column.view();
    let frequencies = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
    let scan = ContainsScan::new(b"a", view.dict, frequencies.as_view()).unwrap();
    let dict_tokens = view.dict.num_tokens();
    for index_tokens in [dict_tokens - 1, dict_tokens + 1] {
        let mismatched = TokenFrequencyIndex::build(&[], index_tokens).unwrap();
        let mismatched = mismatched.as_view();
        let error = ContainsError::FrequencyIndexMismatch {
            index_tokens,
            dict_tokens,
        };
        assert_eq!(view.rows_containing_with_scan(b"a", mismatched), Err(error));
        assert_eq!(scan.expected_hits(mismatched), Err(error));
    }
}

#[test]
fn missing_alphabet_does_not_produce_a_partial_cover() {
    // Missing `b` is encountered after the graph has already emitted an edge.
    let mut bytes = vec![b'a'];
    bytes.resize(1 + MAX_TOKEN_SIZE, 0);
    let dict = CompactDictionaryView::validate_safety(&bytes, &[0u32, 1]).unwrap();
    let frequencies = TokenFrequencyIndex::build(&[0u16], 1).unwrap();
    assert_eq!(
        ContainsScan::new(b"ab", dict, frequencies.as_view()).unwrap_err(),
        ContainsError::MissingByteToken { byte: b'b' }
    );
}

/// Every row contains the empty pattern, including rows without codes. A
/// mismatched frequency index is still an error, as for any pattern.
#[test]
fn empty_pattern_matches_every_row() {
    let cases: &[&[&[u8]]] = &[&[b"", b"alpha", b"", b"beta", b""], &[b"", b""], &[]];
    for &rows in cases {
        let column = compress_rows(rows);
        let view = column.view();
        check(view, rows, &[b"", b"absent"]);
        let frequencies = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
        let scan = ContainsScan::new(b"", view.dict, frequencies.as_view()).unwrap();
        assert!(scan.probe_cover().is_none());
        let sampled = ContainsScan::new_sampled(b"", view.dict, view.codes).unwrap();
        assert!(sampled.probe_cover().is_none());
        let unrelated = TokenFrequencyIndex::build(&[], 1).unwrap();
        assert_eq!(
            view.rows_containing_with_scan(b"", unrelated.as_view()),
            Err(ContainsError::FrequencyIndexMismatch {
                index_tokens: 1,
                dict_tokens: view.dict.num_tokens(),
            })
        );
    }
}

/// `Debug` shows the plan, not the cover's tokens, the dictionary or the verifier's
/// tables.
#[test]
fn debug_shows_the_plan() {
    let column = compress_rows(&[b"alpha beta", b"gamma"]);
    let view = column.view();
    let index = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
    let empty = ContainsScan::new(b"", view.dict, index.as_view()).unwrap();
    assert_eq!(format!("{empty:?}"), "ContainsScan { .. }");
    let scan = ContainsScan::new(b"alpha", view.dict, index.as_view()).unwrap();
    let debug = format!("{scan:?}");
    assert!(
        debug.starts_with("ContainsScan { cover_points: ")
            && debug.contains(", cover_ranges: ")
            && debug.contains(", matcher: ")
            && debug.ends_with(", .. }")
            && !debug.contains("ProbeCover")
            && !debug.contains("bytes"),
        "{debug}"
    );
}

#[test]
fn prepared_scan_handles_empty_and_partial_inputs() {
    let rows: &[&[u8]] = &[b"", b"alpha", b"alphabet", b"beta", b""];
    let column = compress_rows(rows);
    let view = column.view();
    let frequencies = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
    for pattern in [b"".as_slice(), b"alpha", b"absent"] {
        let scan = ContainsScan::new(pattern, view.dict, frequencies.as_view()).unwrap();
        for start in 0..=rows.len() {
            for end in start..=rows.len() {
                let first = view.row_offsets[start];
                let last = view.row_offsets[end];
                let offsets: Vec<u32> = view.row_offsets[start..=end]
                    .iter()
                    .map(|&offset| offset - first)
                    .collect();
                let mut out = vec![usize::MAX];
                scan.scan(
                    &view.codes[first as usize..last as usize],
                    &offsets,
                    &mut out,
                );
                let mut expected = vec![usize::MAX];
                expected.extend(
                    rows[start..end]
                        .iter()
                        .enumerate()
                        .filter_map(|(row, bytes)| byte_contains(bytes, pattern).then_some(row)),
                );
                assert_eq!(out, expected, "{pattern:?}: rows {start}..{end}");
                // A slice that keeps the whole code stream and narrows only the
                // offsets, as Vortex slices, selects the same rows.
                let mut out = vec![usize::MAX];
                scan.scan(view.codes, &view.row_offsets[start..=end], &mut out);
                assert_eq!(out, expected, "{pattern:?}: unrebased rows {start}..{end}");
            }
        }
    }
}

#[test]
fn scan_matches_bytes_on_boundaries_and_overlaps() {
    let rows: &[&[u8]] = &[
        b"",
        b"hello world",
        b"world peace",
        b"xabcabcy",
        b"aaaaab",
        b"aabaaabaa",
        b"appappapple",
        b"appapple pie",
        b"an appappappapple",
        b"appappaple",
        b"apple",
        b"abababab",
        b"ababx abab",
    ];
    let column = compress_rows(rows);
    check(
        column.view(),
        rows,
        &[
            b"hello",
            b"world",
            b"o w",
            b"bcabca",
            b"aa",
            b"aab",
            b"aabaa",
            b"appapple",
            b"aaa",
            b"abab",
            b"ababab",
            b"apple",
            b"papp",
            b"absent",
        ],
    );
}

#[test]
fn scan_matches_bytes_on_repetitive_corpus() {
    let corpus = crate::test_corpus::user_strings(200);
    let rows: Vec<&[u8]> = corpus.iter().map(|row| row.as_bytes()).collect();
    let column = compress_rows(&rows);
    check(
        column.view(),
        &rows,
        &[
            b"example",
            b"https",
            b"://",
            b".com",
            b"/page",
            b"user",
            b"ftp",
            b"zzz",
            b"w",
            b"https://www.example.com/",
        ],
    );
}

#[test]
fn scan_matches_bytes_on_binary_corpus() {
    let corpus = crate::test_corpus::binary_strings(40, 24, 11);
    let rows: Vec<&[u8]> = corpus.iter().map(Vec::as_slice).collect();
    let column = compress_rows(&rows);
    check(
        column.view(),
        &rows,
        &[b"", b"\x00", b"\xff", b"\x00\x01", &[7], &[200, 201]],
    );
}

/// A dictionary of exactly 2^16 tokens, with the patterns' tokens at the top of the
/// `u16` range, so IDs reach the last entry of every per-token table. Indexes counting
/// nothing, or every token once, give the scans another cover or hit density.
#[test]
fn scan_matches_bytes_at_the_top_of_the_token_range() {
    let mut tokens: Vec<Vec<u8>> = (0..=255).map(|byte| vec![byte]).collect();
    tokens.extend((0..(1u32 << 16) - 256).map(|n| vec![0xFF, (n >> 8) as u8, n as u8]));
    tokens.sort();
    assert_eq!(tokens[usize::from(Token::MAX)], [0xFF, 0xFE, 0xFF]);
    let dict = dictionary(&tokens);

    let last = [0xFF, 0xFE, 0xFF];
    let before_last = [0xFF, 0xFE, 0xFE];
    let both = [last, before_last].concat();
    let rows: &[&[u8]] = &[
        &both,
        &[b"x", both.as_slice(), b"y"].concat(),
        &[last, last, before_last].concat(),
        &[before_last, last].concat(),
        &last,
        &before_last,
        b"",
    ];
    let (mut codes, mut row_offsets) = (Vec::new(), vec![0u32]);
    for row in rows {
        codes.extend(tokenize(row, dict.as_view()));
        row_offsets.push(codes.len() as u32);
    }
    assert!(codes.contains(&Token::MAX));
    let view = ColumnView {
        dict: dict.as_view(),
        codes: &codes,
        row_offsets: &row_offsets,
    };
    let patterns: &[&[u8]] = &[&[0xFF], &last, &both];
    check(view, rows, patterns);
    let tokens = view.dict.num_tokens() as u32;
    for cumulative in [vec![0; tokens as usize + 1], (0..=tokens).collect()] {
        let frequencies = TokenFrequencyIndexView::new(&cumulative).unwrap();
        for &pattern in patterns {
            let expected: Vec<_> = (0..rows.len())
                .filter(|&row| byte_contains(rows[row], pattern))
                .collect();
            let mut found = Vec::new();
            ContainsScan::new(pattern, view.dict, frequencies)
                .unwrap()
                .scan(view.codes, view.row_offsets, &mut found);
            assert_eq!(found, expected, "{pattern:?}");
        }
    }
}

#[test]
fn boundary_match_with_a_maximal_first_token_is_covered() {
    let corpus: Vec<_> = (0..40)
        .map(|i| format!("{}{:03}", "abcdefghijklmnop".repeat(4), i).into_bytes())
        .collect();
    let rows: Vec<&[u8]> = corpus.iter().map(Vec::as_slice).collect();
    let column = compress_rows(&rows);
    let dict = column.view().dict;
    let pattern = b"klmnopabcdefghijklmnop";
    // Internal entry alignments stop at 15 bytes; this needs the source path.
    assert!((0..dict.num_tokens()).any(|id| dict.token(id as Token) == &pattern[..MAX_TOKEN_SIZE]));
    check(column.view(), &rows, &[pattern]);
}

#[test]
fn cover_merges_overlapping_and_adjacent_runs() {
    let run = TokenRange::new;
    let cover = ProbeCover::from_runs(vec![
        run(7, 8),
        run(0, 0),
        run(3, 3),
        run(6, 7),
        run(1, 1),
        run(8, 8),
    ]);
    assert_eq!(cover.points(), &[3]);
    assert_eq!(cover.ranges(), &[run(0, 1), run(6, 8)]);
    for code in 0..=9 {
        assert_eq!(cover.contains(code), [0, 1, 3, 6, 7, 8].contains(&code));
    }
    assert!(ProbeCover::from_runs(Vec::new()).is_empty());
}

#[test]
fn false_zero_frequencies_cannot_hide_a_true_match() {
    let column = compress_rows(&[b"alpha beta", b"gamma", b"alphabet soup", b"delta"]);
    let view = column.view();
    assert!(view.codes.iter().all(|&code| code != 0));
    // Attribute every occurrence to unused token 0. All real tokens have weight 0.
    let mut cumulative = vec![view.codes.len() as u32; view.dict.num_tokens() + 1];
    cumulative[0] = 0;
    let frequencies = TokenFrequencyIndexView::new(&cumulative).unwrap();
    let scan = ContainsScan::new(b"alpha", view.dict, frequencies).unwrap();
    assert!(scan.probe_cover().is_some_and(|cover| !cover.is_empty()));
    assert_eq!(scan.expected_hits(frequencies), Ok(0));
    let mut rows = Vec::new();
    scan.scan(view.codes, view.row_offsets, &mut rows);
    assert_eq!(rows, [0, 2]);
}

#[test]
fn planned_cost_does_not_exceed_the_frequency_cut() {
    let corpus = crate::test_corpus::user_strings(200);
    let rows: Vec<&[u8]> = corpus.iter().map(|row| row.as_bytes()).collect();
    let column = compress_rows(&rows);
    let view = column.view();
    let frequencies = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
    let freq = frequencies.as_view();
    let code_count = freq.total_frequency();
    let isa = detect_isa();
    for pattern in [
        b"e".as_slice(),
        b"://",
        b".com/page",
        b"https://www.example.com",
    ] {
        let graph = AlignmentGraph::new(view.dict, pattern).unwrap();
        let edges: Vec<_> = graph.edges().collect();
        let mut solver = MinCut::new(&edges, graph.sink());
        let baseline = ProbeCover::from_edge_cut(
            solver
                .solve(|at| u64::from(plan::edge_frequency(&edges[at], freq)))
                .iter()
                .map(|&at| edges[at as usize]),
        );
        let plan = plan::select(&edges, graph.sink(), freq, isa);
        assert_eq!(plan.hits, plan.cover.frequency(freq));
        let Some(model) = CostModel::of(isa) else {
            assert_eq!(plan.matcher, MatcherKind::Table);
            continue;
        };
        let (_, baseline_cost) = model.cheapest(&baseline, baseline.frequency(freq), code_count);
        let (matcher, cost) = model.cheapest(&plan.cover, plan.hits, code_count);
        assert_eq!(plan.matcher, matcher);
        assert!(
            cost <= baseline_cost,
            "{pattern:?}: planned {cost} against {baseline_cost}"
        );
    }
}

/// Reference Unicode case-folded substring check for ASCII patterns.
fn unicode_folded_contains(
    haystack: &[u8],
    ascii_pattern: &[u8],
    mode: crate::search::CaseFolding,
) -> bool {
    use crate::search::CaseFolding;
    if mode == CaseFolding::Exact {
        return byte_contains(haystack, ascii_pattern);
    }
    let mut folded = Vec::with_capacity(haystack.len());
    let mut i = 0;
    while i < haystack.len() {
        if mode == CaseFolding::UnicodeSimple
            && i + 1 < haystack.len()
            && haystack[i] == 0xC5
            && haystack[i + 1] == 0xBF
        {
            folded.push(b's');
            i += 2;
        } else if mode == CaseFolding::UnicodeSimpleLower
            && i + 1 < haystack.len()
            && haystack[i] == 0xC4
            && haystack[i + 1] == 0xB0
        {
            folded.push(b'i');
            i += 2;
        } else if i + 2 < haystack.len()
            && haystack[i] == 0xE2
            && haystack[i + 1] == 0x84
            && haystack[i + 2] == 0xAA
        {
            folded.push(b'k');
            i += 3;
        } else {
            folded.push(haystack[i].to_ascii_lowercase());
            i += 1;
        }
    }
    byte_contains(&folded, &ascii_pattern.to_ascii_lowercase())
}

#[test]
fn case_folded_scan_matches_oracle_including_alternating_case_and_unicode() {
    use crate::search::CaseFolding;

    let rows: Vec<&[u8]> = vec![
        b"all systems nominal",
        b"upstream TIMEOUT awaiting headers",
        b"alternating TiMeOuT and eRrOr and ErRoR",
        b"Retry budget depleted on node 7",
        b"unexpected ERROR code 503",
        "rollbac\u{212A} complete".as_bytes(),
        "my \u{017F}tatu\u{017F} report".as_bytes(),
        "\u{017F}\u{212A}\u{0130}p this".as_bytes(),
        "dotted \u{0130}ndex ready".as_bytes(),
        "UTF-8 dash \u{2014} and \u{0161} and \u{2122}".as_bytes(),
        b"",
    ];
    let column = compress_rows(&rows);
    let view = column.view();
    let freqs = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();

    for &pattern in &[
        b"".as_slice(),
        b"timeout",
        b"ERROR",
        b"rollback",
        b"status",
        b"skip",
        b"index",
        b"s",
        b"k",
        b"i",
        b"missing",
    ] {
        for folding in [
            CaseFolding::Exact,
            CaseFolding::UnicodeSimple,
            CaseFolding::UnicodeSimpleLower,
        ] {
            let expected: Vec<usize> = rows
                .iter()
                .enumerate()
                .filter_map(|(i, row)| unicode_folded_contains(row, pattern, folding).then_some(i))
                .collect();

            let scan =
                ContainsScan::new_with_case_folding(pattern, folding, view.dict, freqs.as_view())
                    .unwrap();
            let mut got = Vec::new();
            scan.scan(view.codes, view.row_offsets, &mut got);
            assert_eq!(got, expected, "{folding:?} pattern {pattern:?}");

            let sampled = ContainsScan::new_sampled_with_case_folding(
                pattern, folding, view.dict, view.codes,
            )
            .unwrap();
            let mut got_sampled = Vec::new();
            sampled.scan(view.codes, view.row_offsets, &mut got_sampled);
            assert_eq!(got_sampled, expected, "sampled {folding:?} {pattern:?}");
        }
    }
}

#[test]
fn unicode_scan_handles_split_utf8_tokens() {
    use crate::search::CaseFolding;
    use crate::test_corpus::complete_dictionary;

    // Force `C5 | BF`, `C4 | B0`, and `E2 | 84 | AA` across token boundaries by
    // including partial prefixes without the complete multi-byte codepoints.
    let dict = complete_dictionary(&[b"rollbac", b"statu", b"a\xC5", b"a\xC4", b"\xE2\x84"]);
    let view = dict.as_view();
    let rows: &[&[u8]] = &[
        "rollbac\u{212A}".as_bytes(),
        "statu\u{017F}".as_bytes(),
        "a\u{017F}s".as_bytes(),
        "a\u{0130}i".as_bytes(),
        "\u{017F}\u{212A}\u{0130}".as_bytes(),
        "statu\u{0161}".as_bytes(),
        "rollbac\u{2122}".as_bytes(),
        b"normal",
    ];
    let mut codes = Vec::new();
    let mut row_offsets = vec![0u32];
    for &row in rows {
        codes.extend(tokenize(row, view));
        row_offsets.push(codes.len() as u32);
    }
    let freqs = TokenFrequencyIndex::build(&codes, view.num_tokens()).unwrap();

    for mode in [CaseFolding::UnicodeSimple, CaseFolding::UnicodeSimpleLower] {
        for &pat in &[
            b"rollback".as_slice(),
            b"status",
            b"ass",
            b"aii",
            b"ski",
            b"ki",
            b"s",
            b"k",
            b"i",
        ] {
            let expected: Vec<usize> = rows
                .iter()
                .enumerate()
                .filter_map(|(i, r)| unicode_folded_contains(r, pat, mode).then_some(i))
                .collect();
            let scan =
                ContainsScan::new_with_case_folding(pat, mode, view, freqs.as_view()).unwrap();
            let mut got = Vec::new();
            scan.scan(&codes, &row_offsets, &mut got);
            assert_eq!(got, expected, "split utf8 {mode:?} pattern {pat:?}");
        }
    }
}

#[test]
fn unicode_scan_rejects_non_ascii() {
    use crate::search::CaseFolding;

    let column = compress_rows(&["café".as_bytes()]);
    let view = column.view();
    for mode in [CaseFolding::UnicodeSimple, CaseFolding::UnicodeSimpleLower] {
        let err = ContainsScan::new_sampled_with_case_folding(
            "café".as_bytes(),
            mode,
            view.dict,
            view.codes,
        )
        .unwrap_err();
        assert_eq!(err, ContainsError::NonAsciiPattern);
    }
}

#[test]
fn longer_token_does_not_hide_a_shorter_greedy_match() {
    use crate::search::CaseFolding;
    let dict = crate::test_corpus::complete_dictionary(&[b"a1x"]);
    let view = dict.as_view();
    let codes = tokenize(b"a1", view);
    for mode in [
        CaseFolding::Exact,
        CaseFolding::UnicodeSimple,
        CaseFolding::UnicodeSimpleLower,
    ] {
        for patterns in [&[b"a1".as_slice()][..], &[b"a1".as_slice(), b"q"]] {
            let scan = ContainsScan::new_any_sampled(patterns.iter().copied(), mode, view, &codes)
                .unwrap();
            let mut rows = Vec::new();
            scan.scan(&codes, &[0u32, 2], &mut rows);
            assert_eq!(rows, [0], "{mode:?}");
        }
    }
}

#[test]
fn deep_branching_graph_accepts_maximum_pattern() {
    use crate::search::CaseFolding;
    let dict = crate::test_corpus::complete_dictionary(&[]);
    let view = dict.as_view();
    let mut pattern = vec![b'b'; ContainsScan::MAX_PATTERN_LEN - 1];
    pattern[1] = b's';
    let codes = tokenize(b"bSs", view);
    let scan = ContainsScan::new_sampled_with_case_folding(
        &pattern,
        CaseFolding::UnicodeSimple,
        view,
        &codes,
    )
    .unwrap();
    assert!(scan.probe_cover().is_some());
}

#[test]
fn unicode_intermediate_nodes_preserve_the_minimum_frequency_cut() {
    use crate::search::CaseFolding;
    let dict = crate::test_corpus::complete_dictionary(&[]);
    let view = dict.as_view();
    let mut codes = tokenize("K".as_bytes(), view).repeat(100);
    codes.extend(tokenize(b"1", view).repeat(50));
    codes.extend(tokenize(b"2", view));
    let freqs = TokenFrequencyIndex::build(&codes, view.num_tokens()).unwrap();
    let scan = ContainsScan::new_with_case_folding(
        b"k12",
        CaseFolding::UnicodeSimple,
        view,
        freqs.as_view(),
    )
    .unwrap();
    assert_eq!(scan.expected_hits(freqs.as_view()).unwrap(), 1);
}

/// Vary the cut by changing the frequency index. Every position of a split
/// UTF-8 spelling must work as an anchor, in either direction.
#[test]
fn unicode_cut_inside_a_character_matches_in_both_directions() {
    use crate::search::CaseFolding;
    let dict = crate::test_corpus::complete_dictionary(&[]);
    let view = dict.as_view();
    let rows = [
        "xſK!", "xSK!", "Xſk!", "xxsk!!", "xšK!", "xſ™!", "ſK!", "xſK", "xſ", "K!",
    ];
    let mut codes = Vec::new();
    let mut offsets = vec![0u32];
    for row in rows {
        codes.extend(tokenize(row.as_bytes(), view));
        offsets.push(codes.len() as u32);
    }
    for &rare in "xſK!".as_bytes() {
        let excluded = |b: u8| {
            b == rare
                || (rare.is_ascii_alphabetic() && b.eq_ignore_ascii_case(&rare))
                || ("ſ".as_bytes().contains(&rare) && matches!(b, b'S' | b's'))
                || ("K".as_bytes().contains(&rare) && matches!(b, b'K' | b'k'))
        };
        let sample: Vec<_> = (0u16..256)
            .filter(|&id| !excluded(id as u8))
            .collect::<Vec<_>>()
            .repeat(10);
        let index = TokenFrequencyIndex::build(&sample, view.num_tokens()).unwrap();
        let scan = ContainsScan::new_with_case_folding(
            b"XSK!",
            CaseFolding::UnicodeSimple,
            view,
            index.as_view(),
        )
        .unwrap();
        assert!(
            scan.probe_cover().unwrap().contains(u16::from(rare)),
            "expected rare byte {rare:#04x} in probe cover {:?}",
            scan.probe_cover()
        );
        let mut got = Vec::new();
        scan.scan(&codes, &offsets, &mut got);
        assert_eq!(got, [0, 1, 2, 3], "rare byte {rare}");
    }
}

#[test]
fn unicode_simple_lower_cut_inside_aliases_selects_intended_probe() {
    use crate::search::CaseFolding;
    let dict = crate::test_corpus::complete_dictionary(&[]);
    let view = dict.as_view();
    let rows = [
        "xİK!", "xIK!", "Xİk!", "xxik!!", "xıK!", "xİ™!", "İK!", "xİK", "xİ", "K!",
    ];
    let mut codes = Vec::new();
    let mut offsets = vec![0u32];
    for row in rows {
        codes.extend(tokenize(row.as_bytes(), view));
        offsets.push(codes.len() as u32);
    }
    for &rare in "xİK!".as_bytes() {
        let excluded = |b: u8| {
            b == rare
                || (rare.is_ascii_alphabetic() && b.eq_ignore_ascii_case(&rare))
                || ("İ".as_bytes().contains(&rare) && matches!(b, b'I' | b'i'))
                || ("K".as_bytes().contains(&rare) && matches!(b, b'K' | b'k'))
        };
        let sample: Vec<_> = (0u16..256)
            .filter(|&id| !excluded(id as u8))
            .collect::<Vec<_>>()
            .repeat(10);
        let index = TokenFrequencyIndex::build(&sample, view.num_tokens()).unwrap();
        let scan = ContainsScan::new_with_case_folding(
            b"XIK!",
            CaseFolding::UnicodeSimpleLower,
            view,
            index.as_view(),
        )
        .unwrap();
        assert!(
            scan.probe_cover().unwrap().contains(u16::from(rare)),
            "expected rare byte {rare:#04x} in probe cover {:?}",
            scan.probe_cover()
        );
        let mut got = Vec::new();
        scan.scan(&codes, &offsets, &mut got);
        assert_eq!(got, [0, 1, 2, 3], "rare byte {rare}");
    }
}

#[test]
fn expanded_width_boundary_for_unicode_aliases() {
    use crate::search::CaseFolding;
    let dict = crate::test_corpus::complete_dictionary(&[]);
    let view = dict.as_view();
    let freqs = TokenFrequencyIndex::build(&[], view.num_tokens()).unwrap();

    // (mode, alias byte, alias width)
    let cases = [
        (CaseFolding::UnicodeSimple, b's', 2usize),
        (CaseFolding::UnicodeSimple, b'k', 3usize),
        (CaseFolding::UnicodeSimpleLower, b'i', 2usize),
        (CaseFolding::UnicodeSimpleLower, b'k', 3usize),
    ];
    for (mode, byte, width) in cases {
        let count = ContainsScan::MAX_PATTERN_LEN / width;
        let rem = ContainsScan::MAX_PATTERN_LEN % width;
        let mut exact_max = vec![byte; count];
        exact_max.resize(count + rem, b'b');
        assert!(
            ContainsScan::new_with_case_folding(&exact_max, mode, view, freqs.as_view()).is_ok(),
            "{mode:?} byte {byte} exact max"
        );
        let mut over = exact_max;
        over.push(b'b');
        assert_eq!(
            ContainsScan::new_with_case_folding(&over, mode, view, freqs.as_view()).unwrap_err(),
            ContainsError::PatternTooLong {
                length: ContainsScan::MAX_PATTERN_LEN + 1,
                max: ContainsScan::MAX_PATTERN_LEN,
            },
            "{mode:?} byte {byte} over max"
        );
    }
}

/// Regression test for exponential edge blowup on dense case-variant
/// dictionaries (32,768 length-16 spellings of `a[aA]{15}` with a long folded
/// run of `a`s). Must stay bounded in time and memory and match the oracle.
#[test]
fn dense_case_variant_dictionary_stays_bounded_and_exact() {
    use crate::search::CaseFolding;

    let mut variants: Vec<[u8; 16]> = Vec::with_capacity(1 << 15);
    for mask in 0u16..(1 << 15) {
        let mut tok = [b'a'; 16];
        for bit in 0..15 {
            if (mask >> bit) & 1 != 0 {
                tok[bit + 1] = b'A';
            }
        }
        variants.push(tok);
    }
    let extra: Vec<&[u8]> = variants.iter().map(|t| t.as_slice()).collect();
    let dict = crate::test_corpus::complete_dictionary(&extra);
    let view = dict.as_view();

    let pattern = vec![b'a'; 4096];
    let matching_row: Vec<u8> = (0..4096)
        .map(|i| if i % 3 == 0 { b'A' } else { b'a' })
        .collect();
    let short_row = vec![b'a'; 4095];
    let broken_row = {
        let mut r = matching_row.clone();
        r[2048] = b'b';
        r
    };
    let rows: [&[u8]; 3] = [&matching_row, &short_row, &broken_row];
    let mut codes = Vec::new();
    let mut offsets = vec![0u32];
    for row in rows {
        codes.extend(tokenize(row, view));
        offsets.push(codes.len() as u32);
    }
    let scan = ContainsScan::new_sampled_with_case_folding(
        &pattern,
        CaseFolding::UnicodeSimple,
        view,
        &codes,
    )
    .unwrap();
    let mut got = Vec::new();
    scan.scan(&codes, &offsets, &mut got);
    assert_eq!(got, [0]);
}

#[test]
fn multi_pattern_scan_and_scan_if_match_oracle() {
    use crate::search::CaseFolding;

    let rows: Vec<&[u8]> = vec![
        b"all systems nominal",
        b"upstream TIMEOUT awaiting headers",
        b"Retry budget depleted on node 7",
        b"unexpected ERROR code 503",
        "rollbac\u{212A} triggered".as_bytes(),
        "my \u{017F}tatus ok".as_bytes(),
        "dotted \u{0130}ndex ok".as_bytes(),
        b"eRrOr mixed case",
        b"",
    ];
    let column = compress_rows(&rows);
    let view = column.view();
    let freqs = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();

    let sets: &[&[&[u8]]] = &[
        &[],
        &[b""],
        &[b"error", b""],
        &[b"error", b"timeout", b"retry"],
        &[b"rollback", b"status", b"index", b"timeout", b"error"],
        &[b"err", b"error"],
        &[b"absent1", b"absent2"],
    ];

    for &patterns in sets {
        for folding in [
            CaseFolding::Exact,
            CaseFolding::UnicodeSimple,
            CaseFolding::UnicodeSimpleLower,
        ] {
            let expected: Vec<usize> = rows
                .iter()
                .enumerate()
                .filter_map(|(i, row)| {
                    patterns
                        .iter()
                        .any(|&p| unicode_folded_contains(row, p, folding))
                        .then_some(i)
                })
                .collect();

            let scan = ContainsScan::new_any(
                patterns.iter().copied(),
                folding,
                view.dict,
                freqs.as_view(),
            )
            .unwrap();
            let mut got = Vec::new();
            scan.scan(view.codes, view.row_offsets, &mut got);
            assert_eq!(got, expected, "{folding:?} {patterns:?}");

            // `scan_if` skips excluded rows cleanly.
            let mut odd_only = Vec::new();
            scan.scan_if(
                view.codes,
                view.row_offsets,
                |row| row % 2 == 1,
                &mut odd_only,
            );
            let expected_odd: Vec<usize> =
                expected.iter().copied().filter(|&r| r % 2 == 1).collect();
            assert_eq!(odd_only, expected_odd, "scan_if {folding:?} {patterns:?}");
        }
    }
}

#[test]
fn multi_pattern_matches_oracle_on_random_dictionaries() {
    use crate::search::CaseFolding;
    use crate::test_corpus::complete_dictionary;

    let mut rng = StdRng::seed_from_u64(0x5EED_CAFE);
    let alphabet = [
        "k", "K", "s", "S", "i", "I", "a", "A", "!", "\0", "ſ", "K", "İ", "š", "™",
    ];
    let rows: Vec<Vec<u8>> = (0..120)
        .map(|_| {
            (0..rng.random_range(0..30))
                .map(|_| alphabet[rng.random_range(0..alphabet.len())])
                .collect::<String>()
                .into_bytes()
        })
        .collect();
    for _ in 0..16 {
        let mut extra = Vec::new();
        for row in rows.iter().filter(|r| r.len() >= 2) {
            let start = rng.random_range(0..row.len() - 1);
            let len = rng.random_range(2..=(row.len() - start).min(MAX_TOKEN_SIZE));
            extra.push(&row[start..start + len]);
        }
        let dict = complete_dictionary(&extra);
        let view = dict.as_view();
        let mut codes = Vec::new();
        let mut offsets = vec![0u32];
        for row in &rows {
            codes.extend(tokenize(row, view));
            offsets.push(codes.len() as u32);
        }
        let patterns: &[&[u8]] = &[b"kSi", b"ksI!", b"KS!", b"ksi", b"Si!", b"skk", b"!\0K"];
        for mode in [
            CaseFolding::Exact,
            CaseFolding::UnicodeSimple,
            CaseFolding::UnicodeSimpleLower,
        ] {
            let expected: Vec<_> = rows
                .iter()
                .enumerate()
                .filter_map(|(i, row)| {
                    patterns
                        .iter()
                        .any(|pat| unicode_folded_contains(row, pat, mode))
                        .then_some(i)
                })
                .collect();
            for sample in [codes.as_slice(), &[]] {
                let scan =
                    ContainsScan::new_any_sampled(patterns.iter().copied(), mode, view, sample)
                        .unwrap();
                let mut got = Vec::new();
                scan.scan(&codes, &offsets, &mut got);
                assert_eq!(got, expected, "{mode:?}");
            }
        }
    }
}

#[test]
fn scan_if_consults_each_candidate_row_once_across_blocks() {
    use crate::search::CaseFolding;
    let dict = crate::test_corpus::complete_dictionary(&[]);
    let view = dict.as_view();
    let mut codes = tokenize(&vec![b'a'; 9000], view);
    codes.extend(tokenize(b"baab", view));
    // The frequency sample makes 'a' the probe. Its first 8,999 hits fail.
    let scan = ContainsScan::new_sampled_with_case_folding(
        b"ab",
        CaseFolding::UnicodeSimple,
        view,
        &tokenize(b"b", view),
    )
    .unwrap();
    let mut calls = Vec::new();
    let mut got = Vec::new();
    scan.scan_if(
        &codes,
        &[0u32, 9001, 9004],
        |i| {
            calls.push(i);
            i == 0
        },
        &mut got,
    );
    assert_eq!(got, [0]);
    assert_eq!(calls, [0, 1]);
}

#[test]
fn multi_pattern_validates_before_shortcutting() {
    use crate::search::CaseFolding;
    let col = compress_rows(&[b"hello"]);
    let view = col.view();
    let over_expanded = vec![b'k'; 21_846]; // 21_846 * 3 = 65_538 > 65_535
    for mode in [CaseFolding::UnicodeSimple, CaseFolding::UnicodeSimpleLower] {
        for patterns in [
            [b"".as_slice(), "café".as_bytes()],
            [b"c".as_slice(), "café".as_bytes()],
        ] {
            assert_eq!(
                ContainsScan::new_any_sampled(patterns, mode, view.dict, view.codes).unwrap_err(),
                ContainsError::NonAsciiPattern
            );
        }
        for patterns in [
            [b"".as_slice(), over_expanded.as_slice()],
            [b"k".as_slice(), over_expanded.as_slice()],
        ] {
            assert_eq!(
                ContainsScan::new_any_sampled(patterns, mode, view.dict, view.codes).unwrap_err(),
                ContainsError::PatternTooLong {
                    length: 65_538,
                    max: ContainsScan::MAX_PATTERN_LEN,
                }
            );
        }
    }
}

/// Regression test: many alternatives sharing a huge `0xff` prefix range must
/// intern the range in `HitVerifier` rather than expanding `patterns * range`
/// token-edge pairs.
#[test]
fn multi_pattern_shared_large_range_stays_compact_and_exact() {
    use crate::search::CaseFolding;

    let mut extra_storage: Vec<[u8; 3]> = Vec::with_capacity(8192);
    for i in 0u16..8192 {
        extra_storage.push([0xff, 0x80 | ((i >> 7) as u8), 0x80 | ((i & 0x7f) as u8)]);
    }
    let extra: Vec<&[u8]> = extra_storage.iter().map(|t| t.as_slice()).collect();
    let dict = crate::test_corpus::complete_dictionary(&extra);
    let view = dict.as_view();

    let mut pat_storage: Vec<[u8; 3]> = Vec::with_capacity(2048);
    for x in 0u8..32 {
        for y in 0u8..64 {
            pat_storage.push([x, y, 0xff]);
        }
    }
    // Prefix bytes frequent, 0xff range zero frequency -> cut lands on 0xff range.
    let sample: Vec<Token> = (0u8..64).map(u16::from).collect::<Vec<_>>().repeat(10);
    let freqs = TokenFrequencyIndex::build(&sample, view.num_tokens()).unwrap();

    let scan = ContainsScan::new_any(
        pat_storage.iter().map(|p| p.as_slice()),
        CaseFolding::Exact,
        view,
        freqs.as_view(),
    )
    .unwrap();

    let hit_row = [17u8, 42, 0xff, 0x81, 0x82];
    let miss_row = [100u8, 100, 0xff, 0x81, 0x82];
    let mut codes = Vec::new();
    let mut offsets = vec![0u32];
    for row in [&hit_row[..], &miss_row[..]] {
        codes.extend(tokenize(row, view));
        offsets.push(codes.len() as u32);
    }
    let mut got = Vec::new();
    scan.scan(&codes, &offsets, &mut got);
    assert_eq!(got, [0]);
}

/// Regression test: many alternatives sharing a frequent first byte against a
/// dictionary of tokens ending in repeated copies of that byte must use the
/// start trie and neighbor-byte dispatch without quadratic blowup.
#[test]
fn multi_pattern_shared_first_byte_and_dense_nonmatching_row_stays_fast() {
    use crate::search::CaseFolding;

    let mut extra_storage: Vec<[u8; 16]> = Vec::with_capacity(2048);
    for i in 0u16..2048 {
        let mut tok = [b'a'; 16];
        tok[0] = b'0' + (i % 10) as u8;
        tok[1] = b'b' + ((i / 10) % 25) as u8;
        tok[2] = b'b' + ((i / 250) % 25) as u8;
        extra_storage.push(tok);
    }
    let extra: Vec<&[u8]> = extra_storage.iter().map(|t| t.as_slice()).collect();
    let dict = crate::test_corpus::complete_dictionary(&extra);
    let view = dict.as_view();

    let mut pat_storage: Vec<[u8; 3]> = Vec::with_capacity(2500);
    for x in b'b'..=b'z' {
        for y in b'b'..=b'z' {
            pat_storage.push([b'a', x, y]);
        }
    }
    // Empty sample selects earliest cut on shared `a`.
    let scan = ContainsScan::new_any_sampled(
        pat_storage.iter().map(|p| p.as_slice()),
        CaseFolding::Exact,
        view,
        &[],
    )
    .unwrap();

    let miss_row = vec![b'a'; 4096];
    let hit_row = b"aaaaabzaaaa".to_vec();
    let mut codes = Vec::new();
    let mut offsets = vec![0u32];
    for row in [&miss_row, &hit_row] {
        codes.extend(tokenize(row, view));
        offsets.push(codes.len() as u32);
    }
    let mut got = Vec::new();
    scan.scan(&codes, &offsets, &mut got);
    assert_eq!(got, [1]);
}

/// Streaming deduplication avoids allocating for huge duplicate iterators or
/// bogus size hints.
#[test]
fn multi_pattern_streams_duplicates_and_ignores_size_hint() {
    use crate::search::CaseFolding;

    struct BogusHintIter {
        rem: usize,
    }
    impl Iterator for BogusHintIter {
        type Item = &'static [u8];
        fn next(&mut self) -> Option<Self::Item> {
            if self.rem == 0 {
                None
            } else {
                self.rem -= 1;
                Some(b"abc")
            }
        }
        fn size_hint(&self) -> (usize, Option<usize>) {
            (usize::MAX, Some(usize::MAX))
        }
    }

    let col = compress_rows(&[b"zzabczz", b"nope"]);
    let view = col.view();
    let scan = ContainsScan::new_any_sampled(
        BogusHintIter { rem: 100_000 },
        CaseFolding::UnicodeSimple,
        view.dict,
        view.codes,
    )
    .unwrap();
    let mut got = Vec::new();
    scan.scan(view.codes, view.row_offsets, &mut got);
    assert_eq!(got, [0]);
}

#[test]
fn multi_pattern_edge_cases_all_bytes_suffixes_limits_and_token_max() {
    use crate::search::CaseFolding;
    use crate::test_corpus::complete_dictionary;

    // All 256 one-byte alternatives match every non-empty row.
    let single_bytes: Vec<[u8; 1]> = (0u8..=255).map(|b| [b]).collect();
    let col = compress_rows(&[b"", b"\x00", b"\xff", b"hello"]);
    let view = col.view();
    let scan = ContainsScan::new_any_sampled(
        single_bytes.iter().map(|b| b.as_slice()),
        CaseFolding::Exact,
        view.dict,
        view.codes,
    )
    .unwrap();
    let mut got = Vec::new();
    scan.scan(view.codes, view.row_offsets, &mut got);
    assert_eq!(got, [1, 2, 3]);

    // Combined graph limit applies after case-folded deduplication.
    let p_lower = vec![b'b'; 40_000];
    let p_upper = vec![b'B'; 40_000];
    assert!(
        ContainsScan::new_any_sampled(
            [p_lower.as_slice(), p_upper.as_slice()],
            CaseFolding::UnicodeSimple,
            view.dict,
            view.codes,
        )
        .is_ok()
    );
    let p_other = vec![b'c'; 30_000];
    assert_eq!(
        ContainsScan::new_any_sampled(
            [p_lower.as_slice(), p_other.as_slice()],
            CaseFolding::UnicodeSimple,
            view.dict,
            view.codes,
        )
        .unwrap_err(),
        ContainsError::PatternTooLong {
            length: 69_999,
            max: ContainsScan::MAX_PATTERN_LEN,
        }
    );

    // Large common suffixes + Token::MAX in multi-pattern mode.
    let mut extra_bufs: Vec<Vec<u8>> = Vec::new();
    for i in 0u16..(u16::MAX as usize - 255) as u16 {
        extra_bufs.push(vec![0xff, (i >> 8) as u8, (i & 0xff) as u8]);
    }
    let extra: Vec<&[u8]> = extra_bufs.iter().map(Vec::as_slice).collect();
    let full_dict = complete_dictionary(&extra);
    let full_view = full_dict.as_view();
    assert_eq!(full_view.num_tokens(), usize::from(Token::MAX) + 1);
    let last_token_bytes = full_view.token(Token::MAX).to_vec();
    let suffix = b"common_suffix_tail";
    let mut p1 = vec![b'1'];
    p1.extend_from_slice(suffix);
    let mut p2 = vec![b'2'];
    p2.extend_from_slice(suffix);
    let rows: [&[u8]; 3] = [&last_token_bytes, &p1, b"no match"];
    let mut codes = Vec::new();
    let mut offsets = vec![0u32];
    for row in rows {
        codes.extend(tokenize(row, full_view));
        offsets.push(codes.len() as u32);
    }
    let scan = ContainsScan::new_any_sampled(
        [last_token_bytes.as_slice(), p1.as_slice(), p2.as_slice()],
        CaseFolding::Exact,
        full_view,
        &codes,
    )
    .unwrap();
    got.clear();
    scan.scan(&codes, &offsets, &mut got);
    assert_eq!(got, [0, 1]);
}

#[test]
fn scan_if_rejects_multi_block_row_with_slices_empty_rows_and_u64_offsets() {
    use crate::search::CaseFolding;

    let dict = crate::test_corpus::complete_dictionary(&[]);
    let view = dict.as_view();
    // Prefix row skipped via nonzero sliced offsets, then:
    // row 0: >2 complete 4096-code blocks of `a` ending in `b` (rejected by predicate)
    // row 1: empty row
    // row 2: no candidate hits ("ccc")
    // row 3: empty row
    // row 4: matching row ("ab") accepted by predicate
    let mut codes = tokenize(b"ab_prefix", view);
    let prefix_len = codes.len() as u64;
    let mut offsets: Vec<u64> = vec![0, prefix_len];

    codes.extend(tokenize(&vec![b'a'; 9000], view));
    codes.extend(tokenize(b"b", view));
    offsets.push(codes.len() as u64); // row 0 (after slicing off prefix)
    offsets.push(codes.len() as u64); // row 1 (empty)
    codes.extend(tokenize(b"ccc", view));
    offsets.push(codes.len() as u64); // row 2 (no hits)
    offsets.push(codes.len() as u64); // row 3 (empty)
    codes.extend(tokenize(b"ab", view));
    offsets.push(codes.len() as u64); // row 4 (accepted match)

    // Probe 'a' so row 0 generates 9,000 hits across 3 blocks.
    let scan = ContainsScan::new_sampled_with_case_folding(
        b"ab",
        CaseFolding::UnicodeSimple,
        view,
        &tokenize(b"b", view),
    )
    .unwrap();

    let mut calls = Vec::new();
    let mut out = vec![99usize]; // prepopulated output must be preserved
    scan.scan_if(
        &codes,
        &offsets[1..],
        |row| {
            calls.push(row);
            row == 4
        },
        &mut out,
    );
    assert_eq!(out, [99, 4]);
    // Predicate consulted once for rejected multi-block row 0, skipped for
    // empty/no-candidate rows 1..=3, and consulted once for row 4.
    assert_eq!(calls, [0, 4]);
}

#[test]
fn scan_if_predicate_invocation_counts_on_trivial_and_excluded_queries() {
    use crate::search::CaseFolding;

    let col = compress_rows(&[b"alpha", b"beta", b"gamma", b"alpha"]);
    let view = col.view();

    // Everything: consults predicate once per row in ascending order.
    let everything =
        ContainsScan::new_sampled_with_case_folding(b"", CaseFolding::Exact, view.dict, view.codes)
            .unwrap();
    let mut calls = Vec::new();
    let mut out = Vec::new();
    everything.scan_if(
        view.codes,
        view.row_offsets,
        |r| {
            calls.push(r);
            r % 2 == 0
        },
        &mut out,
    );
    assert_eq!(calls, [0, 1, 2, 3]);
    assert_eq!(out, [0, 2]);

    // Nothing: never invokes predicate.
    let nothing = ContainsScan::new_any_sampled(
        std::iter::empty::<&[u8]>(),
        CaseFolding::Exact,
        view.dict,
        view.codes,
    )
    .unwrap();
    calls.clear();
    out.clear();
    nothing.scan_if(
        view.codes,
        view.row_offsets,
        |r| {
            calls.push(r);
            true
        },
        &mut out,
    );
    assert!(calls.is_empty());
    assert!(out.is_empty());

    // All-excluded rows and rows without candidate hits.
    let alpha = ContainsScan::new_sampled_with_case_folding(
        b"alpha",
        CaseFolding::Exact,
        view.dict,
        view.codes,
    )
    .unwrap();
    calls.clear();
    out.clear();
    alpha.scan_if(
        view.codes,
        view.row_offsets,
        |r| {
            calls.push(r);
            false
        },
        &mut out,
    );
    assert!(out.is_empty());
    // Rows with no candidate hits (or at most candidate rows) are strictly
    // ascending and deduplicated.
    assert!(calls.windows(2).all(|w| w[0] < w[1]));

    let missing = ContainsScan::new_sampled_with_case_folding(
        b"zzzzz",
        CaseFolding::Exact,
        view.dict,
        view.codes,
    )
    .unwrap();
    calls.clear();
    out.clear();
    missing.scan_if(
        view.codes,
        view.row_offsets,
        |r| {
            calls.push(r);
            true
        },
        &mut out,
    );
    assert!(calls.is_empty());
    assert!(out.is_empty());
}
