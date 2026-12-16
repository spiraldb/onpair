// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Preparation and repeated substring scans on deterministic, mixed-case log lines.

use std::sync::OnceLock;

use divan::Bencher;
use onpair::search::index::TokenFrequencyIndex;
use onpair::search::{CaseFolding, ContainsScan};
use onpair::{Column, DEFAULT_CONFIG, DictionaryView};

const ROWS: u32 = 32_768;
const COUNTS: &[usize] = &[1, 4, 16, 64];

struct Logs {
    column: Column<u32>,
    frequencies: TokenFrequencyIndex,
    patterns: Vec<String>,
}

fn logs() -> &'static Logs {
    static LOGS: OnceLock<Logs> = OnceLock::new();
    LOGS.get_or_init(|| {
        let mut bytes = Vec::new();
        let mut offsets = vec![0u32];
        // Shared prefixes and numeric suffixes give many near misses, with
        // one of every 256 rows matching each case-insensitive pattern.
        for i in 0..ROWS {
            let service = ["Api", "WEB", "db", "Queue"][(i / 256 % 4) as usize];
            let event = if i % 3 == 0 { "Timeout" } else { "TIMEOUT" };
            let id = i.wrapping_mul(2_654_435_761);
            let line = format!(
                "request={id:08x} service={service} event={event}-{:03} host=node-{:04}",
                id % 256,
                id % 10000
            );
            bytes.extend_from_slice(line.as_bytes());
            offsets.push(bytes.len() as u32);
        }
        let column = Column::compress(&bytes, &offsets, DEFAULT_CONFIG).unwrap();
        let view = column.view();
        let frequencies = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
        let patterns = (0..64).map(|i| format!("TIMEOUT-{i:03}")).collect();
        Logs {
            column,
            frequencies,
            patterns,
        }
    })
}

fn prepare(logs: &Logs, n: usize, mode: CaseFolding) -> ContainsScan<'_> {
    ContainsScan::new_any(
        logs.patterns[..n].iter().map(String::as_bytes),
        mode,
        logs.column.view().dict,
        logs.frequencies.as_view(),
    )
    .unwrap()
}

#[divan::bench(args = COUNTS)]
fn prepare_exact(bencher: Bencher, n: usize) {
    let logs = logs();
    bencher.bench(|| prepare(logs, n, CaseFolding::Exact));
}

#[divan::bench(args = COUNTS)]
fn prepare_folded(bencher: Bencher, n: usize) {
    let logs = logs();
    bencher.bench(|| prepare(logs, n, CaseFolding::UnicodeSimple));
}

fn scan(bencher: Bencher, n: usize, mode: CaseFolding) {
    let logs = logs();
    let view = logs.column.view();
    let scan = prepare(logs, n, mode);
    let mut rows = Vec::with_capacity(view.num_rows());
    // Check the result outside the timed loop so a missed match cannot make
    // a scan appear faster.
    scan.scan(view.codes, view.row_offsets, &mut rows);
    let expected = (0..ROWS).filter(|&i| {
        (i.wrapping_mul(2_654_435_761) % 256) < n as u32
            && (mode != CaseFolding::Exact || i % 3 != 0)
    });
    assert!(rows.iter().copied().eq(expected.map(|i| i as usize)));
    bencher.bench_local(|| {
        rows.clear();
        scan.scan(view.codes, view.row_offsets, &mut rows);
        divan::black_box(&rows);
    });
}

#[divan::bench(args = COUNTS)]
fn scan_folded(bencher: Bencher, n: usize) {
    scan(bencher, n, CaseFolding::UnicodeSimple);
}

#[divan::bench(args = COUNTS)]
fn scan_exact(bencher: Bencher, n: usize) {
    scan(bencher, n, CaseFolding::Exact);
}

/// A frequent hit exercises backward verification across token boundaries.
#[divan::bench]
fn scan_frequent_exact(bencher: Bencher) {
    let logs = logs();
    let view = logs.column.view();
    let scan = ContainsScan::new(b"event=TIMEOUT-", view.dict, logs.frequencies.as_view()).unwrap();
    let mut rows = Vec::with_capacity(view.num_rows());
    scan.scan(view.codes, view.row_offsets, &mut rows);
    assert!(
        rows.iter()
            .copied()
            .eq((0..ROWS as usize).filter(|i| i % 3 != 0))
    );
    bencher.bench_local(|| {
        rows.clear();
        scan.scan(view.codes, view.row_offsets, &mut rows);
        divan::black_box(&rows);
    });
}

/// Long exact pattern exercises alignment-graph and Dinic CSR preparation.
#[divan::bench]
fn prepare_long_exact(bencher: Bencher) {
    let logs = logs();
    let view = logs.column.view();
    let pattern: Vec<u8> =
        b"request=00000000 service=Api event=TIMEOUT-000 host=node-0000 ".repeat(64);
    bencher.bench(|| ContainsScan::new(&pattern, view.dict, logs.frequencies.as_view()).unwrap());
}

fn main() {
    divan::main();
}
