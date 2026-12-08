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
    let expected_rows = budget as f64 * 1.1 * n as f64 / total_bytes.max(1) as f64;
    let mut k = (expected_rows.ceil() as usize + 64).min(n);
    loop {
        let mut rng = SplitMix64(seed);
        let mut order: Vec<u32> = if k == n {
            (0..n as u32).collect()
        } else {
            // Slice `j` is rows `j * n / k .. (j + 1) * n / k`, never empty as `k < n`.
            let slice_start = |j: usize| (j as u64 * n as u64 / k as u64) as usize;
            (0..k)
                .map(|j| {
                    let start = slice_start(j);
                    (start + rng.below(slice_start(j + 1) - start)) as u32
                })
                .collect()
        };
        shuffle(&mut order, &mut rng);

        if k == n {
            return order;
        }
        let sampled_bytes: usize = order.iter().map(|&i| rows.row(i as usize).len()).sum();
        if sampled_bytes > budget {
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
