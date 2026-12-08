// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The merge loop: scans rows one at a time, adds frequent pairs as tokens,
//! then sorts and seals the dictionary.

use std::ops::ControlFlow;

use hashbrown::HashTable;
use hashbrown::hash_table::Entry;

use super::TrainResult;
use super::plan::{Plan, ThresholdPolicy};
use super::sort::sort_tokens;
use crate::core::dictionary::{CompactDictionary, Dictionary, pad_raw};
use crate::core::types::MAX_TOKEN_SIZE;
use crate::encoding::dictionary_matcher::DictionaryMatcher;
use crate::encoding::lpm::LongestPrefixMatcher;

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

// ─────────────────────────────────────────────────────────────────────────────
// Meter and AdaptiveThreshold — when the scan stops, how the threshold adapts.
// ─────────────────────────────────────────────────────────────────────────────

/// Bytes the scan has read, against its budget. The scan stops once it has read
/// more than the budget, within the token that crosses it.
struct Meter {
    read: usize,
    budget: usize,
}

impl Meter {
    /// Count `n` more bytes read. Breaks once more than the budget is read.
    #[inline]
    fn add(&mut self, n: usize) -> ControlFlow<Stop> {
        self.read += n;
        if self.read > self.budget {
            ControlFlow::Break(Stop::BudgetSpent)
        } else {
            ControlFlow::Continue(())
        }
    }
}

/// The adaptive merge threshold. Every `check_interval` new tokens, it compares
/// the recent rate of new tokens per byte read with the rate that would fill the
/// dictionary just as the budget runs out. It raises the threshold when tokens
/// come more than twice that fast, and lowers it when they come at less than
/// half.
struct AdaptiveThreshold {
    /// Tokens to add: the dictionary capacity less the 256 single bytes.
    capacity: usize,
    check_interval: usize,
    threshold: u8,
    entries_created: usize,
    entries_at_check: usize,
    bytes_at_check: usize,
    next_checkpoint: usize,
}

impl AdaptiveThreshold {
    fn new(capacity: usize) -> Self {
        let check_interval = (capacity / 128).max(64);
        Self {
            capacity,
            check_interval,
            threshold: 2,
            entries_created: 0,
            entries_at_check: 0,
            bytes_at_check: 0,
            next_checkpoint: check_interval,
        }
    }

    /// Count a new token, added once `meter` has read its bytes. Returns the
    /// threshold for the rest of the scan.
    fn on_entry(&mut self, meter: &Meter) -> u8 {
        self.entries_created += 1;
        if self.entries_created >= self.next_checkpoint {
            self.rebalance(meter);
        }
        self.threshold
    }

    fn rebalance(&mut self, meter: &Meter) {
        let delta_e = self.entries_created - self.entries_at_check;
        let delta_b = meter.read - self.bytes_at_check;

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
        let b_rem = if meter.budget > meter.read {
            meter.budget - meter.read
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
        self.bytes_at_check = meter.read;
        self.next_checkpoint = self.entries_created + self.check_interval;
    }
}

/// Why the training scan stopped before the rows ran out.
pub(super) enum Stop {
    BudgetSpent,
    DictionaryFull,
}

/// Builds the dictionary: scans rows one at a time, adding a frequent pair of
/// tokens as a new token, then `finish` sorts and seals it.
pub(super) struct DictionaryBuilder {
    dict_capacity: usize,
    // Accumulate into local buffers, then seal once into a trusted dictionary at
    // the end — a move, no copy. The dictionary is never viewed mid-build (the
    // matcher, not the dictionary, drives matching).
    dict_bytes: Vec<u8>,
    dict_offsets: Vec<u32>,
    lpm: LongestPrefixMatcher,
    threshold: u8,
    adaptive: Option<AdaptiveThreshold>,
    meter: Meter,
    freq: PairFrequencies,
}

impl DictionaryBuilder {
    pub(super) fn new(plan: &Plan) -> Self {
        let dict_capacity = plan.capacity;

        let mut dict_bytes: Vec<u8> = Vec::with_capacity(dict_capacity * MAX_TOKEN_SIZE);
        let mut dict_offsets: Vec<u32> = Vec::with_capacity(dict_capacity + 1);
        dict_offsets.push(0);
        for i in 0u16..=255 {
            dict_bytes.push(i as u8);
            dict_offsets.push(dict_bytes.len() as u32);
        }
        let mut lpm = LongestPrefixMatcher::new();
        lpm.reserve(dict_capacity);

        let (threshold, adaptive) = match plan.threshold {
            ThresholdPolicy::Fixed(value) => (value, None),
            ThresholdPolicy::Adaptive => {
                let adaptive = AdaptiveThreshold::new(dict_capacity - 256);
                (adaptive.threshold, Some(adaptive))
            }
        };

        // Pair frequency map. Key packs two Token values into a u32. Text gives
        // about one live pair per 20 scanned bytes, bounded by `dict_capacity * 6`
        // so small dictionary budgets stay inside L2 instead of allocating a
        // megabyte-scale table.
        let pair_capacity = (plan.budget / 20)
            .min(dict_capacity * 6)
            .clamp(1024, 1 << 20);

        Self {
            dict_capacity,
            dict_bytes,
            dict_offsets,
            lpm,
            threshold,
            adaptive,
            meter: Meter {
                read: 0,
                budget: plan.budget,
            },
            freq: PairFrequencies::with_capacity(pair_capacity),
        }
    }

    /// Scan one row. Breaks once the scan budget is spent or the dictionary is
    /// full: training stops there.
    #[inline]
    pub(super) fn scan(&mut self, row: &[u8]) -> ControlFlow<Stop> {
        let Self {
            dict_capacity,
            dict_bytes,
            dict_offsets,
            lpm,
            threshold,
            adaptive,
            meter,
            freq,
        } = self;

        if row.is_empty() {
            return ControlFlow::Continue(());
        }

        let (mut prev_id, mut prev_len) = lpm.find_longest_match(row);
        let mut pos = prev_len;
        meter.add(prev_len)?;

        while pos < row.len() {
            let (curr_id, curr_len) = lpm.find_longest_match(&row[pos..]);
            meter.add(curr_len)?;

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

                    if let Some(adaptive) = adaptive {
                        *threshold = adaptive.on_entry(meter);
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

    pub(super) fn finish(self) -> TrainResult {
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
