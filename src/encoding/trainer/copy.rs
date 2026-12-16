// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The chunked copy: sampled rows reach the scan through a reusable buffer.

use std::ops::ControlFlow;

/// Bytes of sampled rows copied per chunk; see [`chunked`].
pub(super) const COPY_CHUNK: usize = 64 * 1024;

/// Pass `rows` to `scan`, in order, through a reusable buffer of `chunk` bytes:
/// copy rows while they fit, scan them, then copy the next ones. The scan reads
/// sequential memory, as with a copy of the whole sample, but the buffer never
/// grows past `chunk`, and nothing is copied once `scan` breaks. Rows are never
/// split, as a pair never spans two rows: a row that does not fit starts the
/// next chunk, and a row of `chunk` bytes or more is scanned where it is, being
/// sequential already.
pub(super) fn chunked<'a, B>(
    rows: impl Iterator<Item = &'a [u8]>,
    chunk: usize,
    mut scan: impl FnMut(&[u8]) -> ControlFlow<B>,
) -> ControlFlow<B> {
    debug_assert!(u32::try_from(chunk).is_ok());
    let mut bytes: Vec<u8> = Vec::with_capacity(chunk);
    let mut ends: Vec<u32> = Vec::new();
    for row in rows {
        if !ends.is_empty() && row.len() > chunk.saturating_sub(bytes.len()) {
            flush(&mut bytes, &mut ends, &mut scan)?;
        }
        if row.len() >= chunk {
            scan(row)?;
            continue;
        }
        bytes.extend_from_slice(row);
        ends.push(bytes.len() as u32);
    }
    flush(&mut bytes, &mut ends, &mut scan)
}

/// Scan the rows held in `bytes` (row `i` ends at `ends[i]`), then empty the
/// buffer.
#[inline]
fn flush<B>(
    bytes: &mut Vec<u8>,
    ends: &mut Vec<u32>,
    scan: &mut impl FnMut(&[u8]) -> ControlFlow<B>,
) -> ControlFlow<B> {
    let mut start = 0;
    for &end in ends.iter() {
        let end = end as usize;
        scan(&bytes[start..end])?;
        start = end;
    }
    bytes.clear();
    ends.clear();
    ControlFlow::Continue(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::rows::{ArrowRows, Rows};
    use crate::encoding::trainer::builder::DictionaryBuilder;
    use crate::encoding::trainer::plan::Plan;
    use crate::encoding::trainer::sample::{selected_rows, training_order};
    use crate::encoding::trainer::tests::capped_config;
    use crate::test_corpus::{
        binary_strings as make_binary_strings, make_raw,
        mixed_length_strings as make_mixed_length_strings,
        random_ascii_strings as make_random_strings, user_strings as make_user_strings,
    };

    fn source_corpora() -> Vec<Vec<Vec<u8>>> {
        vec![
            make_user_strings(400)
                .into_iter()
                .map(String::into_bytes)
                .collect(),
            make_random_strings(400, 60, 7),
            make_binary_strings(300, 40, 99),
            make_mixed_length_strings(400, 120, 5),
            // Every third row empty.
            make_mixed_length_strings(400, 120, 11)
                .into_iter()
                .enumerate()
                .map(|(i, row)| if i % 3 == 0 { Vec::new() } else { row })
                .collect(),
        ]
    }

    #[test]
    fn chunked_scans_every_row_in_order() {
        for corpus in &source_corpora() {
            // Empty rows are skipped before the copy, by `selected_rows`.
            let expected: Vec<&[u8]> = corpus.iter().map(Vec::as_slice).collect();
            // In place, chunks smaller than every row, smaller than some rows
            // (scanned in place between copied ones), a few rows, and all.
            for chunk in [0, 1, 64, 256, 1 << 20] {
                let mut got: Vec<Vec<u8>> = Vec::new();
                let _ = chunked(expected.iter().copied(), chunk, |row| {
                    if row.len() >= chunk {
                        assert!(
                            std::ptr::eq(row, expected[got.len()]),
                            "chunk {chunk}: copied"
                        );
                    }
                    got.push(row.to_vec());
                    ControlFlow::<()>::Continue(())
                });
                assert_eq!(got, expected, "chunk {chunk}");

                // Nothing is scanned once `scan` breaks.
                let stop = expected.len() / 2;
                let mut seen = 0;
                let flow = chunked(expected.iter().copied(), chunk, |_| {
                    seen += 1;
                    if seen == stop {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                });
                assert_eq!(
                    (flow, seen),
                    (ControlFlow::Break(()), stop),
                    "chunk {chunk}"
                );
            }
        }
    }

    #[test]
    fn chunked_and_in_place_scans_agree() {
        for corpus in &source_corpora() {
            let raw = make_raw(corpus);
            let rows = ArrowRows::new(&raw.data, &raw.offsets);
            let total_bytes = rows.total_bytes();

            for bits in [9u8, 12, 16] {
                for fraction in [0.15, 0.5, 1.0] {
                    let cfg = capped_config(bits, fraction, Some(4096));
                    let plan = Plan::resolve(&cfg, total_bytes);
                    let order = training_order(&rows, plan.budget, total_bytes, 42);
                    let budget = plan.budget;

                    // Every sampled row, where it is, empty rows included.
                    let mut builder = DictionaryBuilder::new(&plan);
                    let _ = order
                        .iter()
                        .try_for_each(|&i| builder.scan(rows.row(i as usize)));
                    let in_place = builder.finish();

                    for chunk in [0, 1, 64, 256, budget + 1] {
                        let mut builder = DictionaryBuilder::new(&plan);
                        let sample = selected_rows(&rows, &order, budget);
                        let _ = chunked(sample, chunk, |row| builder.scan(row));
                        let copied = builder.finish();
                        assert_eq!(in_place.bytes(), copied.bytes());
                        assert_eq!(in_place.offsets(), copied.offsets());
                    }
                }
            }
        }
    }
}
