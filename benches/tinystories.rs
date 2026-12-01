// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
//! End-to-end OnPair benchmark over a slice of the TinyStories story text.
#![allow(
    clippy::cast_possible_truncation,
    clippy::expect_used,
    clippy::missing_panics_doc,
    clippy::unwrap_used
)]
//
// Short stories with a small vocabulary. The corpus is the `text` column of the
// first 33,121 rows of the TinyStories train split (about 28 MiB), the size of
// one file that the NeMo Curator text IO benchmark writes. The Vortex
// `string-bench` uses the same slice.
//
// Data source resolution, in order:
//   1. env var `ONPAIR_TINYSTORIES_PARQUET` — path to the parquet file.
//   2. `target/bench-data/tinystories-train-0000.parquet`. If this file is
//      missing, the bench downloads it (249 MB) with `curl` from a pinned
//      Hugging Face commit. The download is outside the bench timing.
//
// Run with: cargo bench --bench tinystories

use std::env;
use std::fs;
use std::fs::File;
use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use arrow_array::Array;
use arrow_array::cast::AsArray;
use arrow_schema::DataType;
use divan::Bencher;
use onpair::Column;
use onpair::Config;
use onpair::MaxDictBits;
use onpair::Parser;
use onpair::Threshold;
use onpair::compress;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

const BITS_CONFIGS: &[u8] = &[12, 16];

const URL: &str = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/37346026e81060382814d5a773f3c34799e118e7/default/train/0000.parquet";

const COLUMN: &str = "text";

const MAX_ROWS: usize = 33_121;

// ─────────────────────────────────────────────────────────────────────────────
// Corpus loading.
// ─────────────────────────────────────────────────────────────────────────────

struct Corpus {
    bytes: Vec<u8>,
    offsets: Vec<u64>,
}

fn corpus() -> &'static Corpus {
    static CORPUS: OnceLock<Corpus> = OnceLock::new();
    CORPUS.get_or_init(|| {
        let path = parquet_path();
        let corpus = read_corpus(&path);

        eprintln!(
            "[onpair bench] corpus: {} ({} rows, {:.2} MiB)",
            path.display(),
            corpus.offsets.len() - 1,
            corpus.bytes.len() as f64 / (1024.0 * 1024.0)
        );

        corpus
    })
}

/// Find the parquet file. Download it first when it is not in the cache.
fn parquet_path() -> PathBuf {
    if let Ok(path) = env::var("ONPAIR_TINYSTORIES_PARQUET") {
        return PathBuf::from(path);
    }

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/bench-data");
    let path = dir.join("tinystories-train-0000.parquet");
    if path.exists() {
        return path;
    }

    fs::create_dir_all(&dir).unwrap();

    // Download to a temporary name, then rename, so that an interrupted
    // download does not leave a partial file in the cache.
    let tmp = dir.join("tinystories-train-0000.parquet.tmp");
    eprintln!("[onpair bench] downloading {URL}");
    let status = Command::new("curl")
        .args([
            "--silent",
            "--show-error",
            "--fail",
            "--location",
            "--output",
        ])
        .arg(&tmp)
        .arg(URL)
        .status()
        .expect("curl is necessary to download the TinyStories corpus");
    assert!(status.success(), "TinyStories download failed: {status}");

    fs::rename(&tmp, &path).unwrap();
    path
}

/// Read the first `MAX_ROWS` rows of the `text` column into `(bytes, offsets)`.
fn read_corpus(path: &PathBuf) -> Corpus {
    let file = File::open(path).unwrap();
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
    let picked = builder.schema().index_of(COLUMN).unwrap();
    let reader = builder.with_limit(MAX_ROWS).build().unwrap();

    let mut bytes = Vec::new();
    let mut offsets = vec![0u64];
    let mut push = |s: Option<&str>| {
        bytes.extend_from_slice(s.unwrap_or("").as_bytes());
        offsets.push(bytes.len() as u64);
    };

    for batch in reader {
        let batch = batch.unwrap();
        let arr = batch.column(picked);

        match arr.data_type() {
            DataType::Utf8 => arr.as_string::<i32>().iter().for_each(&mut push),
            DataType::LargeUtf8 => arr.as_string::<i64>().iter().for_each(&mut push),
            DataType::Utf8View => arr.as_string_view().iter().for_each(&mut push),
            other => panic!("column `{COLUMN}` has type {other}, expected a string type"),
        }
    }

    assert_eq!(offsets.len() - 1, MAX_ROWS, "the corpus has too few rows");
    Corpus { bytes, offsets }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers shared by the bench groups.
// ─────────────────────────────────────────────────────────────────────────────

fn bench_config(bits: u8) -> Config {
    Config {
        max_dict_bits: MaxDictBits::new(bits).unwrap(),
        threshold: Threshold::new(0.5).unwrap(),
        seed: Some(42),
    }
}

fn compress_column(bits: u8) -> Column<u64> {
    let c = corpus();
    compress(&c.bytes, &c.offsets, bench_config(bits)).unwrap()
}

// ─────────────────────────────────────────────────────────────────────────────
// Benches.
// ─────────────────────────────────────────────────────────────────────────────

#[divan::bench(args = BITS_CONFIGS)]
fn train_and_compress(bencher: Bencher, bits: u8) {
    let c = corpus();
    bencher
        .counter(divan::counter::BytesCount::new(c.bytes.len()))
        .bench(|| {
            compress(
                divan::black_box(&c.bytes),
                divan::black_box(&c.offsets),
                bench_config(bits),
            )
            .unwrap()
        });
}

#[divan::bench(args = BITS_CONFIGS)]
fn parse(bencher: Bencher, bits: u8) {
    let c = corpus();
    let parser = Parser::train(&c.bytes, &c.offsets, bench_config(bits)).unwrap();
    bencher
        .counter(divan::counter::BytesCount::new(c.bytes.len()))
        .bench(|| {
            parser
                .parse(divan::black_box(&c.bytes), divan::black_box(&c.offsets))
                .unwrap()
        });
}

#[divan::bench(args = BITS_CONFIGS)]
fn decompress_all(bencher: Bencher, bits: u8) {
    let c = corpus();
    let col = compress_column(bits);

    // Outside the closure: a fresh allocation in it would time the page faults too.
    let mut buf = vec![MaybeUninit::uninit(); c.bytes.len()];
    bencher
        .counter(divan::counter::BytesCount::new(c.bytes.len()))
        .bench_local(|| {
            let out = col.view().decompress_into(&mut buf).unwrap();
            divan::black_box(out);
        });
}

fn main() {
    // Load the corpus so the source line prints before divan begins.
    let _ = corpus();
    divan::main();
}
