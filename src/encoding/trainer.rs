// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CompactDictionary training: discover merge tokens by a frequency-threshold scan,
//! then sort the dictionary lexicographically.
//!
//! The first 256 tokens are always the single-byte values `0x00..=0xFF`
//! (completeness); subsequent tokens are pair merges discovered during the
//! scan. The result is sorted by token byte sequence with ids reassigned to
//! match — see the [dictionary invariants](crate::CompactDictionary).

use std::ops::ControlFlow;

use hashbrown::HashTable;
use hashbrown::hash_table::Entry;

use crate::core::dictionary::{CompactDictionary, Dictionary, pad_raw};
use crate::core::types::MAX_TOKEN_SIZE;
use crate::encoding::config::{ThresholdSpec, TrainingConfig};
use crate::encoding::dictionary_matcher::DictionaryMatcher;
use crate::encoding::lpm::LongestPrefixMatcher;
use crate::encoding::rows::Rows;

#[inline(always)]
fn hash_pair(key: u32) -> u64 {
    let hash = u64::from(key).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    hash ^ (hash >> 32)
}

/// Saturating occurrence counts of token pairs, keyed by the two token ids.
struct PairFrequencies {
    table: HashTable<(u32, u8)>,
}

impl PairFrequencies {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            table: HashTable::with_capacity(capacity),
        }
    }

    #[inline(always)]
    fn increment(&mut self, key: u32) -> u8 {
        let hash = hash_pair(key);
        match self.table.entry(
            hash,
            |(candidate, _)| *candidate == key,
            |(candidate, _)| hash_pair(*candidate),
        ) {
            Entry::Occupied(entry) => {
                let frequency = &mut entry.into_mut().1;
                *frequency = frequency.saturating_add(1);
                *frequency
            }
            Entry::Vacant(entry) => {
                entry.insert((key, 1));
                1
            }
        }
    }

    #[inline]
    fn remove(&mut self, key: u32) {
        if let Ok(entry) = self
            .table
            .find_entry(hash_pair(key), |(candidate, _)| *candidate == key)
        {
            entry.remove();
        }
    }
}

/// Result of [`train`]: a sorted dictionary and a matching matcher whose token
/// ids correspond to the dictionary's sorted order. The dictionary is **not**
/// yet read-padded — the parser pads it when it builds a column.
#[derive(Debug, Clone)]
pub(crate) struct TrainResult {
    pub(crate) dict: CompactDictionary,
    pub(crate) lpm: DictionaryMatcher,
}

/// Largest dictionary size for a training budget: `2^max_dict_bits`.
///
/// `max_dict_bits` is validated as `9..=16` at the public boundary by
/// [`crate::MaxDictBits`].
#[inline]
const fn max_dict_size(max_dict_bits: u8) -> usize {
    1usize << max_dict_bits
}

// ─────────────────────────────────────────────────────────────────────────────
// DynamicThresholdController — adaptive merge threshold.
// ─────────────────────────────────────────────────────────────────────────────

struct DynamicThresholdController {
    capacity: usize,
    scan_budget: usize,
    check_interval: usize,
    threshold: u8,
    entries_created: usize,
    bytes_scanned: usize,
    entries_at_check: usize,
    bytes_at_check: usize,
    next_checkpoint: usize,
}

impl DynamicThresholdController {
    fn new(capacity: usize, scan_budget: usize) -> Self {
        let check_interval = (capacity / 128).max(64);
        Self {
            capacity,
            scan_budget,
            check_interval,
            threshold: 2,
            entries_created: 0,
            bytes_scanned: 0,
            entries_at_check: 0,
            bytes_at_check: 0,
            next_checkpoint: check_interval,
        }
    }

    #[inline]
    fn get(&self) -> u8 {
        self.threshold
    }

    #[inline]
    fn budget_exhausted(&self) -> bool {
        self.bytes_scanned > self.scan_budget
    }

    #[inline]
    fn on_bytes_scanned(&mut self, n: usize) {
        self.bytes_scanned += n;
    }

    fn on_entry_created(&mut self) {
        self.entries_created += 1;
        if self.entries_created >= self.next_checkpoint {
            self.rebalance();
        }
    }

    fn rebalance(&mut self) {
        let delta_e = self.entries_created - self.entries_at_check;
        let delta_b = self.bytes_scanned - self.bytes_at_check;

        let recent_rate = if delta_b > 0 {
            delta_e as f64 / delta_b as f64
        } else {
            1e9
        };

        let e_rem = if self.capacity > self.entries_created {
            self.capacity - self.entries_created
        } else {
            1
        };
        let b_rem = if self.scan_budget > self.bytes_scanned {
            self.scan_budget - self.bytes_scanned
        } else {
            1
        };

        let target_rate = e_rem as f64 / b_rem as f64;
        let ratio = if target_rate > 0.0 {
            recent_rate / target_rate
        } else {
            1e9
        };

        if ratio > 2.0 && self.threshold < 255 {
            self.threshold += 1;
        } else if ratio < 0.5 && self.threshold > 2 {
            self.threshold -= 1;
        }

        self.entries_at_check = self.entries_created;
        self.bytes_at_check = self.bytes_scanned;
        self.next_checkpoint = self.entries_created + self.check_interval;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// train()
// ─────────────────────────────────────────────────────────────────────────────

/// The byte budget for a dynamic-threshold scan: `fraction * total_bytes`,
/// capped at `sample_cap * dict_capacity` when a per-token cap is set. Fixed
/// thresholds scan every row and return `None`.
fn scan_budget(
    threshold: ThresholdSpec,
    total_bytes: usize,
    dict_capacity: usize,
) -> Option<usize> {
    match threshold {
        ThresholdSpec::Dynamic(dt) => {
            let raw = (total_bytes as f64 * dt.sample_fraction) as usize;
            let budget = match dt.sample_cap {
                Some(cap) => raw.min(cap.saturating_mul(dict_capacity)),
                None => raw,
            };
            Some(budget)
        }
        ThresholdSpec::Fixed(_) => None,
    }
}

/// Build the 256 single-byte base dictionary (`0x00..=0xFF`), already sorted
/// and read-padded.
fn base_dictionary() -> CompactDictionary {
    let mut bytes: Vec<u8> = (0u8..=255).collect();
    let offsets: Vec<u32> = (0u32..=256).collect();
    pad_raw(&mut bytes, &offsets);
    CompactDictionary::from_raw(bytes, offsets)
}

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
fn random_seed() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(())
}

/// The rows the training scan reads, in scan order.
///
/// A dynamic threshold draws a stratified sample: the rows are split into `k`
/// equal slices and one random row is taken from each, with `k` sized for about
/// 10 % more bytes than the scan budget. The picks are then shuffled, so a scan
/// that stops early still sees rows from the whole column. This takes O(k) time
/// and memory, not O(rows). If skewed row lengths leave the picks short of the
/// budget, `k` doubles and the sample is drawn again. `k` reaches the row count
/// only when the sample needs about every row.
///
/// A fixed threshold scans every row, so its order holds every row id, shuffled.
fn training_order<R: Rows + ?Sized>(
    rows: &R,
    scan_budget: Option<usize>,
    total_bytes: usize,
    seed: u64,
) -> Vec<u32> {
    let n = rows.num_rows();
    assert!(u32::try_from(n).is_ok(), "more than u32::MAX rows");
    if n == 0 || total_bytes == 0 || scan_budget == Some(0) {
        return Vec::new();
    }
    let Some(budget) = scan_budget else {
        let mut order: Vec<u32> = (0..n as u32).collect();
        shuffle(&mut order, &mut SplitMix64(seed));
        return order;
    };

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
fn selected_rows<'a, R: Rows + ?Sized>(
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

/// Bytes of sampled rows copied per chunk; see [`chunked`].
const COPY_CHUNK: usize = 64 * 1024;

/// Discover merge tokens via frequency-threshold scanning, then sort the
/// dictionary lexicographically. The caller guarantees `cfg.max_dict_bits` is in
/// `9..=16`.
pub(crate) fn train<R: Rows + ?Sized>(rows: &R, cfg: &TrainingConfig) -> TrainResult {
    let total_bytes = rows.total_bytes();
    let dict_capacity = max_dict_size(cfg.max_dict_bits);
    let budget = scan_budget(cfg.threshold, total_bytes, dict_capacity);
    if total_bytes == 0 || budget == Some(0) {
        let dict = base_dictionary();
        let lpm = DictionaryMatcher::from_dictionary(dict.as_view());
        return TrainResult { dict, lpm };
    }
    let seed = cfg.seed.unwrap_or_else(random_seed);
    let order = training_order(rows, budget, total_bytes, seed);

    let mut builder = DictionaryBuilder::new(cfg, total_bytes);
    let effective_budget = budget.unwrap_or(total_bytes);
    let sample = selected_rows(rows, &order, effective_budget);
    let _ = chunked(sample, COPY_CHUNK.min(effective_budget), |row| {
        builder.scan(row)
    });
    builder.finish()
}

/// Pass `rows` to `scan`, in order, through a reusable buffer of `chunk` bytes:
/// copy rows while they fit, scan them, then copy the next ones. The scan reads
/// sequential memory, as with a copy of the whole sample, but the buffer never
/// grows past `chunk`, and nothing is copied once `scan` breaks. Rows are never
/// split, as a pair never spans two rows: a row that does not fit starts the
/// next chunk, and a row of `chunk` bytes or more is scanned where it is, being
/// sequential already.
fn chunked<'a, B>(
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

/// Why the training scan stopped before the rows ran out.
enum Stop {
    BudgetSpent,
    DictionaryFull,
}

/// Builds the dictionary: scans rows one at a time, adding a frequent pair of
/// tokens as a new token, then `finish` sorts and seals it.
struct DictionaryBuilder {
    dict_capacity: usize,
    // Accumulate into local buffers, then seal once into a trusted dictionary at
    // the end — a move, no copy. The dictionary is never viewed mid-build (the
    // matcher, not the dictionary, drives matching).
    dict_bytes: Vec<u8>,
    dict_offsets: Vec<u32>,
    lpm: LongestPrefixMatcher,
    threshold: u8,
    dyn_ctrl: Option<DynamicThresholdController>,
    freq: PairFrequencies,
}

impl DictionaryBuilder {
    fn new(cfg: &TrainingConfig, total_bytes: usize) -> Self {
        let dict_capacity = max_dict_size(cfg.max_dict_bits);
        let budget = scan_budget(cfg.threshold, total_bytes, dict_capacity);

        let mut dict_bytes: Vec<u8> = Vec::with_capacity(dict_capacity * MAX_TOKEN_SIZE);
        let mut dict_offsets: Vec<u32> = Vec::with_capacity(dict_capacity + 1);
        dict_offsets.push(0);
        for i in 0u16..=255 {
            dict_bytes.push(i as u8);
            dict_offsets.push(dict_bytes.len() as u32);
        }
        let mut lpm = LongestPrefixMatcher::new();
        lpm.reserve(dict_capacity);

        let (threshold, dyn_ctrl) = match cfg.threshold {
            ThresholdSpec::Fixed(ft) => (ft.value, None),
            ThresholdSpec::Dynamic(_) => {
                let capacity = dict_capacity - 256;
                let ctrl = DynamicThresholdController::new(capacity, budget.unwrap_or(total_bytes));
                (ctrl.get(), Some(ctrl))
            }
        };

        // Pair frequency map. Key packs two Token values into a u32. Text gives
        // about one live pair per 20 scanned bytes, bounded by `dict_capacity * 6`
        // so small dictionary budgets stay inside L2 instead of allocating a
        // megabyte-scale table.
        let scanned = budget.unwrap_or(total_bytes);
        let pair_capacity = (scanned / 20).min(dict_capacity * 6).clamp(1024, 1 << 20);

        Self {
            dict_capacity,
            dict_bytes,
            dict_offsets,
            lpm,
            threshold,
            dyn_ctrl,
            freq: PairFrequencies::with_capacity(pair_capacity),
        }
    }

    /// Scan one row. Breaks once the scan budget is spent or the dictionary is
    /// full: training stops there.
    #[inline]
    fn scan(&mut self, row: &[u8]) -> ControlFlow<Stop> {
        let Self {
            dict_capacity,
            dict_bytes,
            dict_offsets,
            lpm,
            threshold,
            dyn_ctrl,
            freq,
        } = self;

        if row.is_empty() {
            return ControlFlow::Continue(());
        }

        let (mut prev_id, mut prev_len) = lpm.find_longest_match(row);
        let mut pos = prev_len;

        if let Some(dyn_) = dyn_ctrl {
            dyn_.on_bytes_scanned(prev_len);
            if dyn_.budget_exhausted() {
                return ControlFlow::Break(Stop::BudgetSpent);
            }
        }

        while pos < row.len() {
            let (curr_id, curr_len) = lpm.find_longest_match(&row[pos..]);

            if let Some(dyn_) = dyn_ctrl {
                dyn_.on_bytes_scanned(curr_len);
                if dyn_.budget_exhausted() {
                    return ControlFlow::Break(Stop::BudgetSpent);
                }
            }

            let pair_len = prev_len + curr_len;

            if pair_len <= MAX_TOKEN_SIZE {
                let key = ((prev_id as u32) << 16) | (curr_id as u32);
                if freq.increment(key) >= *threshold {
                    let pair = &row[pos - prev_len..pos + curr_len];
                    let new_id = lpm.insert(pair);
                    dict_bytes.extend_from_slice(pair);
                    dict_offsets.push(dict_bytes.len() as u32);

                    if lpm.size() == *dict_capacity {
                        return ControlFlow::Break(Stop::DictionaryFull);
                    }

                    if let Some(dyn_) = dyn_ctrl {
                        dyn_.on_entry_created();
                        *threshold = dyn_.get();
                    }

                    freq.remove(key);
                    prev_id = new_id;
                    prev_len = pair_len;
                    pos += curr_len;
                    continue;
                }
            }

            prev_id = curr_id;
            prev_len = curr_len;
            pos += curr_len;
        }
        ControlFlow::Continue(())
    }

    fn finish(self) -> TrainResult {
        // Sort the tokens into final order, pad, and seal exactly once: the only
        // `CompactDictionary` that exists is sorted and read-padded by construction.
        // The merge-loop matcher used unsorted ids, so rebuild it from the sealed dict.
        let (mut bytes, offsets) = sort_tokens(&self.dict_bytes, &self.dict_offsets);
        pad_raw(&mut bytes, &offsets);
        let dict = CompactDictionary::from_raw(bytes, offsets);
        let lpm = DictionaryMatcher::from_dictionary(dict.as_view());
        TrainResult { dict, lpm }
    }
}

/// Sort the tokens into ascending bytewise-lexicographic order, returning fresh
/// `(bytes, offsets)` with ids reassigned to sorted position. The result is
/// unpadded — the caller pads before sealing.
///
/// Each token sorts as an integer key (`token_key`). Keys tie only between a
/// token and its zero extensions (`"a"`, `"a\0"`), which must sort after it.
/// A token shorter than 16 bytes leaves the low byte of its key zero, so `pack`
/// stores its length there to break such ties, and these tokens sort as plain
/// `u128`s. A full-width (16-byte) token has no spare byte; such tokens are
/// rare, so they sort on their own and `merge` interleaves them.
fn sort_tokens(bytes: &[u8], offsets: &[u32]) -> (Vec<u8>, Vec<u32>) {
    let count = offsets.len() - 1;
    let mut short = Vec::with_capacity(count);
    let mut full = Vec::new();
    for ends in offsets.windows(2) {
        let (start, len) = (ends[0] as usize, (ends[1] - ends[0]) as usize);
        let key = token_key(bytes, start, len);
        if len < MAX_TOKEN_SIZE {
            short.push(pack(key, len));
        } else {
            full.push(key);
        }
    }
    short.sort_unstable();
    full.sort_unstable();
    let total = (offsets[count] - offsets[0]) as usize;
    write_tokens(merge(&short, &full), count, total)
}

/// The `len`-byte token at `bytes[start..]` as a big-endian `u128`, zero-padded
/// past its length, so that integer order is byte order.
#[inline]
fn token_key(bytes: &[u8], start: usize, len: usize) -> u128 {
    const { assert!(MAX_TOKEN_SIZE == 16) };
    match bytes.get(start..start + MAX_TOKEN_SIZE) {
        // One 16-byte load, keeping only the token's own bytes.
        Some(window) => u128::from_be_bytes(window.try_into().unwrap()) & high_bytes(len),
        // Too close to the end of the buffer for a full load.
        None => {
            let mut padded = [0u8; MAX_TOKEN_SIZE];
            padded[..len].copy_from_slice(&bytes[start..start + len]);
            u128::from_be_bytes(padded)
        }
    }
}

/// A mask of the top `len` bytes of a `u128`.
#[inline]
fn high_bytes(len: usize) -> u128 {
    !u128::MAX.checked_shr(8 * len as u32).unwrap_or(0)
}

/// The key of a token shorter than 16 bytes, with its length in the low byte.
#[inline]
fn pack(key: u128, len: usize) -> u128 {
    debug_assert!(len < MAX_TOKEN_SIZE && (key & 0xFF) == 0);
    key | len as u128
}

/// The key and length that `pack` combined.
#[inline]
fn unpack(packed: u128) -> (u128, usize) {
    (packed & !0xFF, (packed & 0xFF) as usize)
}

/// Merge sorted packed short tokens and sorted full-width keys into one sorted
/// sequence of `(key, len)`.
fn merge<'a>(short: &'a [u128], full: &'a [u128]) -> impl Iterator<Item = (u128, usize)> + 'a {
    let mut short = short.iter().map(|&packed| unpack(packed)).peekable();
    let mut full = full.iter().map(|&key| (key, MAX_TOKEN_SIZE)).peekable();
    std::iter::from_fn(move || {
        let short_first = match (short.peek(), full.peek()) {
            // A short token sorts first if it is at most the full-width token's
            // first `len` bytes; equal means it is a prefix of that token.
            (Some(&(s, len)), Some(&(f, _))) => s <= (f & high_bytes(len)),
            (Some(_), None) => true,
            (None, _) => false,
        };
        if short_first {
            short.next()
        } else {
            full.next()
        }
    })
}

/// Lay out `count` tokens, given in order as `(key, len)`, as `(bytes, offsets)`.
fn write_tokens(
    tokens: impl Iterator<Item = (u128, usize)>,
    count: usize,
    total: usize,
) -> (Vec<u8>, Vec<u32>) {
    // Each token writes all 16 key bytes, then the end advances by its length:
    // the next token overwrites the excess, and 16 bytes of slack hold the last.
    let mut bytes = vec![0u8; total + MAX_TOKEN_SIZE];
    let mut offsets = Vec::with_capacity(count + 1);
    offsets.push(0);
    let mut end = 0;
    for (key, len) in tokens {
        bytes[end..end + MAX_TOKEN_SIZE].copy_from_slice(&key.to_be_bytes());
        end += len;
        offsets.push(end as u32);
    }
    bytes.truncate(end);
    (bytes, offsets)
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests — adapted from `tests/encoding/test_trainer.cpp`.
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use crate::core::dictionary::{CompactDictionaryView, DictionaryView};
    use crate::core::types::Token;
    use crate::encoding::config::{DynamicThreshold, FixedThreshold};
    use crate::encoding::rows::ArrowRows;
    use crate::test_corpus::{
        alternating_strings as make_alternating_strings, binary_strings as make_binary_strings,
        fixed_length_strings as make_fixed_length_strings,
        homogeneous_strings as make_homogeneous_strings, make_raw,
        mixed_length_strings as make_mixed_length_strings,
        random_ascii_strings as make_random_strings, user_strings as make_user_strings,
    };

    fn train_strings<S: AsRef<[u8]>>(strings: &[S], cfg: &TrainingConfig) -> TrainResult {
        let raw = make_raw(strings);
        train(&ArrowRows::new(&raw.data, &raw.offsets), cfg)
    }

    fn check_base_tokens(d: CompactDictionaryView<'_>) {
        assert!(d.num_tokens() >= 256);
        let mut found = [false; 256];
        for i in 0..d.num_tokens() {
            let t = d.token(i as Token);
            if t.len() == 1 {
                found[t[0] as usize] = true;
            }
        }
        for (i, &f) in found.iter().enumerate() {
            assert!(f, "base token for byte {i} not found in dictionary");
        }
    }

    fn is_lex_sorted(d: CompactDictionaryView<'_>) -> bool {
        (1..d.num_tokens()).all(|i| d.token((i - 1) as Token) <= d.token(i as Token))
    }

    #[test]
    fn base_tokens_always_single_bytes() {
        let result = train_strings(&make_user_strings(50), &TrainingConfig::default());
        check_base_tokens(result.dict.as_view());
    }

    #[test]
    fn base_tokens_on_empty_input() {
        let result = train(&ArrowRows::new(&[], &[0u32]), &TrainingConfig::default());
        check_base_tokens(result.dict.as_view());
        assert_eq!(result.dict.num_tokens(), 256);
    }

    #[test]
    fn base_tokens_on_single_empty_string() {
        let result = train(&ArrowRows::new(&[], &[0u32, 0]), &TrainingConfig::default());
        check_base_tokens(result.dict.as_view());
        assert_eq!(result.dict.num_tokens(), 256);
    }

    #[test]
    fn dictionary_size_does_not_exceed_capacity() {
        let cfg = TrainingConfig {
            max_dict_bits: 12,
            threshold: ThresholdSpec::Fixed(FixedThreshold { value: 2 }),
            seed: Some(42),
        };
        let result = train_strings(&make_user_strings(500), &cfg);
        assert!(result.dict.num_tokens() <= max_dict_size(cfg.max_dict_bits));
    }

    #[test]
    fn threshold_gates_merges() {
        let corpus: Vec<&str> = (0..100).map(|_| "ab").collect();

        let cfg_low = TrainingConfig {
            threshold: ThresholdSpec::Fixed(FixedThreshold { value: 2 }),
            seed: Some(42),
            ..Default::default()
        };
        assert!(train_strings(&corpus, &cfg_low).dict.num_tokens() > 256);

        let cfg_high = TrainingConfig {
            threshold: ThresholdSpec::Fixed(FixedThreshold { value: 101 }),
            seed: Some(42),
            ..Default::default()
        };
        assert_eq!(train_strings(&corpus, &cfg_high).dict.num_tokens(), 256);
    }

    #[test]
    fn merged_token_content_is_correct() {
        let corpus: Vec<&str> = (0..50).map(|_| "ab").collect();
        let cfg = TrainingConfig {
            threshold: ThresholdSpec::Fixed(FixedThreshold { value: 2 }),
            seed: Some(42),
            ..Default::default()
        };
        let result = train_strings(&corpus, &cfg);
        let view = result.dict.as_view();
        let found = (0..view.num_tokens()).any(|i| view.token(i as Token) == b"ab");
        assert!(found, "merged token \"ab\" not found in dictionary");
    }

    #[test]
    fn same_seed_produces_identical_dictionaries() {
        let corpus = make_random_strings(100, 40, 12345);
        let cfg = TrainingConfig {
            seed: Some(42),
            ..Default::default()
        };
        let r1 = train_strings(&corpus, &cfg);
        let r2 = train_strings(&corpus, &cfg);
        assert_eq!(r1.dict.bytes(), r2.dict.bytes());
        assert_eq!(r1.dict.offsets(), r2.dict.offsets());
    }

    /// `sort_tokens` against a plain slice sort of the same tokens, given in
    /// the order listed.
    fn check_sort_tokens(tokens: &[Vec<u8>]) {
        let mut bytes = Vec::new();
        let mut offsets = vec![0u32];
        for t in tokens {
            bytes.extend_from_slice(t);
            offsets.push(bytes.len() as u32);
        }
        let (out_bytes, out_offsets) = sort_tokens(&bytes, &offsets);
        let mut expected = tokens.to_vec();
        expected.sort();
        let got: Vec<&[u8]> = out_offsets
            .windows(2)
            .map(|w| &out_bytes[w[0] as usize..w[1] as usize])
            .collect();
        assert_eq!(got, expected.iter().map(Vec::as_slice).collect::<Vec<_>>());
        assert_eq!(out_bytes.len(), bytes.len());
    }

    #[test]
    fn sort_tokens_orders_zero_extensions_and_full_width_tokens() {
        let mut tokens: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
        for byte in [0x00, 0x7F, 0xFF] {
            // A run of one byte and every zero extension of it, up to full
            // width: all of them share one padded key. Runs of zeros tie at
            // every length.
            for run in 1..MAX_TOKEN_SIZE {
                for len in run..=MAX_TOKEN_SIZE {
                    let mut token = vec![byte; run];
                    token.resize(len, 0);
                    tokens.push(token);
                }
            }
            // Full-width tokens that differ only in their last byte. A low last
            // byte would tie with a short token's packed length.
            for last in [0x00, 0x01, 0x0F, 0xFF] {
                let mut token = vec![byte; MAX_TOKEN_SIZE];
                token[MAX_TOKEN_SIZE - 1] = last;
                tokens.push(token);
            }
        }
        tokens.sort();
        tokens.dedup();
        // Descending input, so every token has to move.
        tokens.reverse();
        check_sort_tokens(&tokens);
    }

    #[test]
    fn sort_tokens_matches_slice_order_on_random_dictionaries() {
        use rand::seq::SliceRandom;
        use rand::{RngExt, SeedableRng};
        // Few distinct bytes, so prefixes, zero runs and ties are common.
        const ALPHABET: [u8; 5] = [0x00, 0x01, 0x7F, 0xFE, 0xFF];
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for _ in 0..200 {
            let mut set: std::collections::BTreeSet<Vec<u8>> =
                (0u8..=255).map(|b| vec![b]).collect();
            for _ in 0..rng.random_range(0..800) {
                let token: Vec<u8> = if rng.random_bool(0.3) {
                    // A run of one byte, then up to three zeros.
                    let run = rng.random_range(1..MAX_TOKEN_SIZE);
                    let mut token = vec![ALPHABET[rng.random_range(0..5)]; run];
                    token.resize((run + rng.random_range(0..4)).min(MAX_TOKEN_SIZE), 0);
                    token
                } else {
                    let len = rng.random_range(2..=MAX_TOKEN_SIZE);
                    (0..len).map(|_| ALPHABET[rng.random_range(0..5)]).collect()
                };
                set.insert(token);
            }
            // Single bytes first, the rest shuffled, as training inserts them.
            let mut tokens: Vec<Vec<u8>> = set.into_iter().collect();
            tokens[256..].shuffle(&mut rng);
            check_sort_tokens(&tokens);
        }
    }

    #[test]
    fn dictionary_is_always_sorted() {
        let result = train_strings(&make_user_strings(100), &TrainingConfig::default());
        assert!(is_lex_sorted(result.dict.as_view()));
    }

    #[test]
    fn lpm_remaps_correctly() {
        let result = train_strings(&make_user_strings(30), &TrainingConfig::default());
        let view = result.dict.as_view();
        let n = view.num_tokens();
        for id in 0..n {
            let bytes = view.token(id as Token);
            let (tok, len) = result.lpm.find_longest_match(bytes);
            assert_eq!(tok, id as Token, "id mismatch for token {id}");
            assert_eq!(len, bytes.len(), "length mismatch for token {id}");
        }
    }

    #[test]
    fn no_token_exceeds_max_token_size() {
        let result = train_strings(
            &make_random_strings(100, 50, 99),
            &TrainingConfig::default(),
        );
        let view = result.dict.as_view();
        for i in 0..view.num_tokens() {
            assert!(
                view.token(i as Token).len() <= MAX_TOKEN_SIZE,
                "token {i} too large"
            );
        }
    }

    #[test]
    fn no_token_has_zero_length() {
        let cfg = TrainingConfig {
            threshold: ThresholdSpec::Fixed(FixedThreshold { value: 2 }),
            seed: Some(42),
            ..Default::default()
        };
        let corpora: Vec<(&str, Vec<Vec<u8>>)> = vec![
            ("random", make_random_strings(100, 50, 77)),
            (
                "user",
                make_user_strings(50)
                    .into_iter()
                    .map(String::into_bytes)
                    .collect(),
            ),
            ("binary", make_binary_strings(50, 30, 13)),
            ("fixed_len", make_fixed_length_strings(20, MAX_TOKEN_SIZE)),
        ];
        for (name, c) in &corpora {
            let result = train_strings(c, &cfg);
            let view = result.dict.as_view();
            for i in 0..view.num_tokens() {
                assert!(
                    !view.token(i as Token).is_empty(),
                    "corpus={name} token {i} empty"
                );
            }
        }
    }

    #[test]
    fn dynamic_threshold_produces_merged_tokens() {
        let cfg = TrainingConfig {
            threshold: ThresholdSpec::Dynamic(DynamicThreshold {
                sample_fraction: 0.5,
                ..Default::default()
            }),
            seed: Some(42),
            ..Default::default()
        };
        assert!(
            train_strings(&make_user_strings(200), &cfg)
                .dict
                .num_tokens()
                > 256
        );
    }

    #[test]
    fn dynamic_threshold_does_not_exceed_capacity() {
        let cfg = TrainingConfig {
            max_dict_bits: 12,
            threshold: ThresholdSpec::Dynamic(DynamicThreshold {
                sample_fraction: 1.0,
                ..Default::default()
            }),
            seed: Some(42),
        };
        let result = train_strings(&make_user_strings(500), &cfg);
        assert!(result.dict.num_tokens() <= max_dict_size(cfg.max_dict_bits));
    }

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
                    let cfg = TrainingConfig {
                        max_dict_bits: bits,
                        threshold: ThresholdSpec::Dynamic(DynamicThreshold {
                            sample_fraction: fraction,
                            ..Default::default()
                        }),
                        seed: Some(42),
                    };
                    let dict_capacity = max_dict_size(bits);
                    let budget = scan_budget(cfg.threshold, total_bytes, dict_capacity).unwrap();
                    let order = training_order(&rows, Some(budget), total_bytes, 42);

                    // Every sampled row, where it is, empty rows included.
                    let mut builder = DictionaryBuilder::new(&cfg, total_bytes);
                    let _ = order
                        .iter()
                        .try_for_each(|&i| builder.scan(rows.row(i as usize)));
                    let in_place = builder.finish();

                    for chunk in [0, 1, 64, 256, budget + 1] {
                        let mut builder = DictionaryBuilder::new(&cfg, total_bytes);
                        let sample = selected_rows(&rows, &order, budget);
                        let _ = chunked(sample, chunk, |row| builder.scan(row));
                        let copied = builder.finish();
                        assert_eq!(in_place.dict.bytes(), copied.dict.bytes());
                        assert_eq!(in_place.dict.offsets(), copied.dict.offsets());
                    }
                }
            }
        }
    }

    #[test]
    fn contiguous_and_separate_rows_train_identically() {
        let corpus: Vec<Vec<u8>> = make_user_strings(300)
            .into_iter()
            .map(String::into_bytes)
            .collect();
        let raw = make_raw(&corpus);
        let slices: Vec<&[u8]> = corpus.iter().map(Vec::as_slice).collect();
        let cfg = TrainingConfig {
            seed: Some(42),
            ..Default::default()
        };

        let contiguous = train(&ArrowRows::new(&raw.data, &raw.offsets), &cfg);
        let by_rows = train(slices.as_slice(), &cfg);
        assert_eq!(contiguous.dict.bytes(), by_rows.dict.bytes());
        assert_eq!(contiguous.dict.offsets(), by_rows.dict.offsets());
    }

    #[test]
    fn dynamic_threshold_dictionary_is_sorted() {
        let cfg = TrainingConfig {
            threshold: ThresholdSpec::Dynamic(DynamicThreshold {
                sample_fraction: 0.3,
                ..Default::default()
            }),
            seed: Some(42),
            ..Default::default()
        };
        assert!(is_lex_sorted(
            train_strings(&make_user_strings(100), &cfg).dict.as_view()
        ));
    }

    fn capped_config(
        max_dict_bits: u8,
        sample_fraction: f64,
        sample_cap: Option<usize>,
    ) -> TrainingConfig {
        TrainingConfig {
            max_dict_bits,
            threshold: ThresholdSpec::Dynamic(DynamicThreshold {
                sample_fraction,
                sample_cap,
            }),
            seed: Some(42),
        }
    }

    #[test]
    fn sample_cap_binds_only_above_the_cap() {
        const MIB: usize = 1 << 20;
        // 4 KiB per token caps 12-bit samples at 16 MiB and 16-bit samples at
        // 256 MiB; a 15 % sample stays uncapped below those.
        for (bits, total_mib, sample_mib) in [
            (12, 100, 15.0),
            (12, 1024, 16.0),
            (16, 1024, 153.6),
            (16, 2048, 256.0),
        ] {
            let total = total_mib * MIB;
            let cfg = capped_config(bits, 0.15, Some(4096));
            let scanned =
                scan_budget(cfg.threshold, total, max_dict_size(bits)).unwrap() as f64 / MIB as f64;
            assert!(
                (scanned - sample_mib).abs() < 1e-5,
                "bits={bits} total={total_mib} MiB scanned={scanned} MiB"
            );
        }
        // A binding cap hits the exact byte limit without float round-trip error.
        let cfg = capped_config(12, 0.15, Some(4096));
        assert_eq!(
            scan_budget(cfg.threshold, 111_848_110, max_dict_size(12)),
            Some(16 * MIB)
        );
        // `None` disables the cap.
        let uncapped = capped_config(12, 0.15, None);
        assert_eq!(
            scan_budget(uncapped.threshold, 1024 * MIB, max_dict_size(12)),
            Some((1024.0 * MIB as f64 * 0.15) as usize)
        );
        // Fixed thresholds have no sample to cap.
        let fixed = TrainingConfig {
            threshold: ThresholdSpec::Fixed(FixedThreshold { value: 2 }),
            ..Default::default()
        };
        assert_eq!(
            scan_budget(fixed.threshold, usize::MAX, max_dict_size(16)),
            None
        );
    }

    #[test]
    fn binding_sample_cap_equals_the_equivalent_fraction() {
        // A binding cap trains identically to an uncapped run with the same
        // byte budget.
        let strings = make_user_strings(2000);
        let total: usize = strings.iter().map(|s| s.len()).sum();
        let (bits, cap) = (9, 32);
        let cap_bytes = cap * max_dict_size(bits);
        let fraction = cap_bytes as f64 / total as f64;
        assert!(fraction < 1.0, "the cap must bind: fraction={fraction}");
        let capped_cfg = capped_config(bits, 1.0, Some(cap));
        let equiv_cfg = capped_config(bits, fraction, None);
        // Ensure the float fraction reproduces the exact integer cap budget.
        assert_eq!(
            scan_budget(capped_cfg.threshold, total, max_dict_size(bits)),
            scan_budget(equiv_cfg.threshold, total, max_dict_size(bits)),
        );
        let capped = train_strings(&strings, &capped_cfg);
        let equivalent = train_strings(&strings, &equiv_cfg);
        assert_eq!(capped.dict.bytes(), equivalent.dict.bytes());
        assert_eq!(capped.dict.offsets(), equivalent.dict.offsets());
    }

    #[test]
    fn zero_sample_cap_returns_base_dictionary() {
        let strings = make_user_strings(200);
        let result = train_strings(&strings, &capped_config(12, 0.15, Some(0)));
        check_base_tokens(result.dict.as_view());
        assert_eq!(result.dict.num_tokens(), 256);
    }

    #[test]
    fn training_order_stratifies_and_is_deterministic() {
        let corpus = make_fixed_length_strings(2000, 32);
        let raw = make_raw(&corpus);
        let rows = ArrowRows::new(&raw.data, &raw.offsets);
        let total_bytes = rows.total_bytes();
        let budget = total_bytes / 10;

        let order1 = training_order(&rows, Some(budget), total_bytes, 42);
        let order2 = training_order(&rows, Some(budget), total_bytes, 42);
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
        assert!(training_order(&empty_rows, Some(0), 0, 42).is_empty());
        assert!(training_order(&empty_rows, None, 0, 42).is_empty());

        // Heavily skewed column: 99% empty rows, 1% non-empty rows at the end.
        let mut skewed: Vec<Vec<u8>> = vec![Vec::new(); 2000];
        for row in skewed.iter_mut().skip(1980) {
            *row = vec![b'x'; 200];
        }
        let raw_skewed = make_raw(&skewed);
        let skewed_rows = ArrowRows::new(&raw_skewed.data, &raw_skewed.offsets);
        let total = skewed_rows.total_bytes();
        let budget = total / 2;
        let order = training_order(&skewed_rows, Some(budget), total, 42);
        let sampled_bytes: usize = order
            .iter()
            .map(|&i| skewed_rows.row(i as usize).len())
            .sum();
        assert!(sampled_bytes > budget || order.len() == skewed_rows.num_rows());
    }

    #[test]
    fn no_duplicate_tokens_in_dictionary() {
        let result = train_strings(&make_user_strings(100), &TrainingConfig::default());
        let view = result.dict.as_view();
        let n = view.num_tokens();
        for i in 1..n {
            assert!(
                view.token((i - 1) as Token) != view.token(i as Token),
                "duplicate token at {} and {}",
                i - 1,
                i
            );
        }
    }

    #[test]
    fn homogeneous_corpus_produces_merges() {
        let cfg = TrainingConfig {
            threshold: ThresholdSpec::Fixed(FixedThreshold { value: 2 }),
            seed: Some(42),
            ..Default::default()
        };
        let result = train_strings(&make_homogeneous_strings(50, 16, b'a'), &cfg);
        assert!(result.dict.num_tokens() > 256);
        check_base_tokens(result.dict.as_view());
    }

    #[test]
    fn alternating_corpus_produces_merges() {
        let cfg = TrainingConfig {
            threshold: ThresholdSpec::Fixed(FixedThreshold { value: 2 }),
            seed: Some(42),
            ..Default::default()
        };
        let result = train_strings(&make_alternating_strings(50, 16), &cfg);
        assert!(result.dict.num_tokens() > 256);
        check_base_tokens(result.dict.as_view());
    }

    #[test]
    fn mixed_length_corpus_produces_valid_dictionary() {
        let cfg = TrainingConfig {
            threshold: ThresholdSpec::Fixed(FixedThreshold { value: 2 }),
            seed: Some(42),
            ..Default::default()
        };
        let result = train_strings(&make_mixed_length_strings(200, 64, 7), &cfg);
        check_base_tokens(result.dict.as_view());
        assert!(is_lex_sorted(result.dict.as_view()));
        assert!(result.dict.num_tokens() <= max_dict_size(cfg.max_dict_bits));
    }

    #[test]
    fn all_bit_widths_produce_valid_dictionary() {
        let corpus = make_user_strings(50);
        for b in 9u8..=16 {
            let cfg = TrainingConfig {
                max_dict_bits: b,
                seed: Some(42),
                ..Default::default()
            };
            let result = train_strings(&corpus, &cfg);
            check_base_tokens(result.dict.as_view());
            assert!(
                is_lex_sorted(result.dict.as_view()),
                "not sorted for bits={b}"
            );
            assert!(
                result.dict.num_tokens() <= max_dict_size(b),
                "overflow for bits={b}"
            );
        }
    }
}
