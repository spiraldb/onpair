// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Which rows training reads, and in what order.

use crate::encoding::rows::Rows;

/// SplitMix64 (Steele, Lea and Flood, 2014): a small, fast, non-cryptographic
/// generator. Sampling needs evenly spread picks, not unpredictable ones, and a
/// generator defined here gives the same sample for a seed in every build and on
/// every platform.
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value in `0..bound` (multiply-shift: the bias is below `bound / 2^64`).
    #[inline]
    fn below(&mut self, bound: usize) -> usize {
        ((u128::from(self.next_u64()) * bound as u128) >> 64) as usize
    }
}

/// Fisher–Yates shuffle.
fn shuffle(ids: &mut [u32], rng: &mut SplitMix64) {
    for i in (1..ids.len()).rev() {
        ids.swap(i, rng.below(i + 1));
    }
}

/// A seed for unseeded training, from the OS-seeded keys of std's `RandomState`.
pub(super) fn random_seed() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(())
}

/// The rows the training scan reads, in scan order.
///
/// The sample is stratified: the rows are split into `k` equal slices and one
/// random row is taken from each, with `k` sized for about 10 % more bytes than
/// the scan budget. The picks are then shuffled, so a scan that stops early
/// still sees rows from the whole column. This takes O(k) time and memory, not
/// O(rows). If skewed row lengths leave the picks short of the budget, `k`
/// doubles and the sample is drawn again. `k` reaches the row count only when
/// the sample needs about every row, as for a budget of the whole input (a
/// fixed threshold): the order then holds every row id, shuffled.
pub(super) fn training_order<R: Rows + ?Sized>(
    rows: &R,
    budget: usize,
    total_bytes: usize,
    seed: u64,
) -> Vec<u32> {
    let n = rows.num_rows();
    assert!(u32::try_from(n).is_ok(), "more than u32::MAX rows");
    if n == 0 || total_bytes == 0 || budget == 0 {
        return Vec::new();
    }
    let expected_rows = budget as f64 * 1.1 * n as f64 / total_bytes as f64;
    let mut k = (expected_rows.ceil() as usize).saturating_add(64).min(n);
    loop {
        let mut rng = SplitMix64(seed);
        if k == n {
            let mut order: Vec<u32> = (0..n as u32).collect();
            shuffle(&mut order, &mut rng);
            return order;
        }
        // Slice `j` is rows `j * n / k .. (j + 1) * n / k`, never empty as `k < n`.
        let slice_start = |j: usize| (j as u64 * n as u64 / k as u64) as usize;
        let mut order = Vec::with_capacity(k);
        let mut sampled_bytes = 0usize;
        for j in 0..k {
            let start = slice_start(j);
            let idx = start + rng.below(slice_start(j + 1) - start);
            sampled_bytes += rows.row(idx).len();
            order.push(idx as u32);
        }
        if sampled_bytes > budget {
            shuffle(&mut order, &mut rng);
            return order;
        }
        k = k.saturating_mul(2).min(n);
    }
}

/// The sampled rows in scan order, without empty rows, which hold no pairs. They
/// end with the first row that takes the sample past `budget` bytes: the scan
/// stops within that row, so later rows would be delivered but never read.
pub(super) fn selected_rows<'a, R: Rows + ?Sized>(
    rows: &'a R,
    order: &'a [u32],
    budget: usize,
) -> impl Iterator<Item = &'a [u8]> + 'a {
    let mut taken = 0;
    order
        .iter()
        .map(move |&idx| rows.row(idx as usize))
        .filter(|row| !row.is_empty())
        .take_while(move |row| {
            let more = taken <= budget;
            taken += row.len();
            more
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::rows::ArrowRows;
    use crate::test_corpus::{fixed_length_strings as make_fixed_length_strings, make_raw};

    #[test]
    fn training_order_stratifies_and_is_deterministic() {
        let corpus = make_fixed_length_strings(2000, 32);
        let raw = make_raw(&corpus);
        let rows = ArrowRows::new(&raw.data, &raw.offsets);
        let total_bytes = rows.total_bytes();
        let budget = total_bytes / 10;

        let order1 = training_order(&rows, budget, total_bytes, 42);
        let order2 = training_order(&rows, budget, total_bytes, 42);
        assert_eq!(order1, order2);

        let k = order1.len();
        assert!(k < rows.num_rows());
        let mut sorted = order1.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), k, "sampled row ids must be distinct");

        // Every equal slice contains exactly one sampled row.
        let n = rows.num_rows();
        let slice_start = |j: usize| (j as u64 * n as u64 / k as u64) as usize;
        for (j, &id) in sorted.iter().enumerate() {
            let id = id as usize;
            assert!(
                id >= slice_start(j) && id < slice_start(j + 1),
                "row {id} outside slice {j}"
            );
        }
    }

    #[test]
    fn training_order_retries_on_skewed_rows_and_skips_empty_inputs() {
        // All-empty column short-circuits without sampling any rows.
        let empty: Vec<&[u8]> = vec![b""; 10_000];
        let raw_empty = make_raw(&empty);
        let empty_rows = ArrowRows::new(&raw_empty.data, &raw_empty.offsets);
        assert!(training_order(&empty_rows, 0, 0, 42).is_empty());

        // Heavily skewed column: 99% empty rows, 1% non-empty rows at the end.
        let mut skewed: Vec<Vec<u8>> = vec![Vec::new(); 2000];
        for row in skewed.iter_mut().skip(1980) {
            *row = vec![b'x'; 200];
        }
        let raw_skewed = make_raw(&skewed);
        let skewed_rows = ArrowRows::new(&raw_skewed.data, &raw_skewed.offsets);
        let total = skewed_rows.total_bytes();
        let budget = total / 2;
        let order = training_order(&skewed_rows, budget, total, 42);
        let sampled_bytes: usize = order
            .iter()
            .map(|&i| skewed_rows.row(i as usize).len())
            .sum();
        assert!(sampled_bytes > budget || order.len() == skewed_rows.num_rows());
    }
}
