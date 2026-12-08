// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! What training is asked to do, and what that means for one input: the
//! internal [`TrainingConfig`], and the [`Plan`] resolved from it once for the
//! input size (dictionary capacity, scan budget and threshold policy).

use crate::encoding::config::{Config, Threshold};

#[derive(Copy, Clone, Debug)]
pub(crate) enum ThresholdSpec {
    /// Merge a pair once it occurs this many times, scanning every row.
    #[cfg_attr(not(test), expect(dead_code, reason = "only tests construct it"))]
    Fixed(u8),
    /// Sample the input and adapt the threshold to the sample.
    Dynamic(Threshold),
}

/// The config training runs with: the public [`Config`], plus a fixed threshold
/// that unit tests use to make merges predictable.
#[derive(Clone, Debug)]
pub(crate) struct TrainingConfig {
    pub(crate) max_dict_bits: u8,
    pub(crate) threshold: ThresholdSpec,
    pub(crate) seed: Option<u64>,
}

/// 16 bits, [`DEFAULT_CONFIG`](crate::DEFAULT_CONFIG)'s sample, unseeded.
#[cfg(test)]
impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            max_dict_bits: 16,
            threshold: ThresholdSpec::Dynamic(crate::DEFAULT_CONFIG.threshold),
            seed: None,
        }
    }
}

#[cfg(test)]
impl TrainingConfig {
    /// 16 bits, a fixed `threshold`, seed 42: merges every test can predict.
    pub(crate) fn fixed(threshold: u8) -> Self {
        Self {
            max_dict_bits: 16,
            threshold: ThresholdSpec::Fixed(threshold),
            seed: Some(42),
        }
    }
}

impl From<Config> for TrainingConfig {
    fn from(c: Config) -> Self {
        Self {
            max_dict_bits: c.max_dict_bits.value(),
            threshold: ThresholdSpec::Dynamic(c.threshold),
            seed: c.seed,
        }
    }
}

/// Largest dictionary size for a training budget: `2^max_dict_bits`.
///
/// `max_dict_bits` is validated as `9..=16` at the public boundary by
/// [`crate::MaxDictBits`].
#[inline]
pub(super) const fn max_dict_size(max_dict_bits: u8) -> usize {
    1usize << max_dict_bits
}

/// How the merge threshold is set.
#[derive(Copy, Clone, Debug)]
pub(super) enum ThresholdPolicy {
    /// Merge a pair once it occurs this many times.
    Fixed(u8),
    /// Start at 2 and adapt as the scan goes, so the dictionary fills about
    /// when the budget runs out.
    Adaptive,
}

/// What training needs from the config and the input size, resolved once.
#[derive(Copy, Clone, Debug)]
pub(super) struct Plan {
    /// Dictionary capacity in tokens, the 256 single bytes included.
    pub(super) capacity: usize,
    /// The bytes the scan reads: the sample for a dynamic threshold, the whole
    /// input for a fixed one. The scan stops within the token that crosses it,
    /// so it can read up to `MAX_TOKEN_SIZE - 1` bytes more.
    pub(super) budget: usize,
    pub(super) threshold: ThresholdPolicy,
}

impl Plan {
    /// A dynamic budget is the sample fraction of the input, capped at
    /// `sample_cap` bytes per token: the sample a dictionary needs grows with
    /// the tokens it holds, not with the input. A binding cap lowers the
    /// fraction to `cap / total` before the budget is taken as `total *
    /// fraction`, so the budget can round one byte below the cap.
    pub(super) fn resolve(cfg: &TrainingConfig, total_bytes: usize) -> Self {
        let capacity = max_dict_size(cfg.max_dict_bits);
        let (budget, threshold) = match cfg.threshold {
            ThresholdSpec::Fixed(value) => (total_bytes, ThresholdPolicy::Fixed(value)),
            ThresholdSpec::Dynamic(dt) => {
                let total = total_bytes as f64;
                let cap = f64::from(dt.sample_cap()) * capacity as f64;
                let fraction = if total * dt.value() > cap {
                    cap / total
                } else {
                    dt.value()
                };
                ((total * fraction) as usize, ThresholdPolicy::Adaptive)
            }
        };
        Self {
            capacity,
            budget,
            threshold,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::trainer::tests::capped_config;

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
            let plan = Plan::resolve(&capped_config(bits, 0.15, 4096), total);
            let scanned = plan.budget as f64 / MIB as f64;
            assert!(
                (scanned - sample_mib).abs() < 1e-5,
                "bits={bits} total={total_mib} MiB scanned={scanned} MiB"
            );
        }
        // A binding cap lowers the fraction first, so the budget can fall one
        // byte short of the cap: 16 MiB is 16,777,216 bytes.
        let plan = Plan::resolve(&capped_config(12, 0.15, 4096), 111_848_110);
        assert_eq!(plan.budget, 16_777_215);
        // Fixed thresholds have no sample to cap: the scan may read every byte.
        let fixed = TrainingConfig::fixed(2);
        assert_eq!(Plan::resolve(&fixed, 1024 * MIB).budget, 1024 * MIB);
    }
}
