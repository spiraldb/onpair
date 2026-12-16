// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Public training configuration and the crate-internal form it lowers to.

// ─────────────────────────────────────────────────────────────────────────────
// Public config.
// ─────────────────────────────────────────────────────────────────────────────

/// Training-time upper bound on the dictionary: at most `2^bits` tokens.
///
/// This is a compression budget, not stored column metadata. After compression,
/// consumers that bit-pack codes should derive the runtime code width from the
/// dictionary with [`CompactDictionary::code_bits`](crate::CompactDictionary::code_bits).
/// Validated to `9..=16` at construction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MaxDictBits(u8);

impl MaxDictBits {
    /// Construct a [`MaxDictBits`], returning [`Error::InvalidArg`] unless
    /// `value` is in `9..=16`.
    pub const fn new(value: u8) -> Result<Self, Error> {
        if 9 <= value && value <= 16 {
            Ok(Self(value))
        } else {
            Err(Error::InvalidArg)
        }
    }

    /// The validated dictionary-budget width, in `9..=16`.
    pub const fn value(self) -> u8 {
        self.0
    }
}

impl TryFrom<u8> for MaxDictBits {
    type Error = Error;
    fn try_from(value: u8) -> Result<Self, Error> {
        Self::new(value)
    }
}

/// Dynamic-threshold training sample: a fraction of the input, optionally
/// capped per dictionary token. The fraction is validated to `(0.0, 1.0]` at
/// construction.
///
/// Training samples `min(fraction * input_bytes, sample_cap * 2^max_dict_bits)`
/// bytes. The sample a dictionary needs grows with the number of tokens it
/// holds, not with the input, so the cap only binds on large inputs; see
/// [`Threshold::with_sample_cap`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Threshold {
    fraction: f64,
    sample_cap: Option<u32>,
}

impl Threshold {
    /// Default per-token sample cap used by [`DEFAULT_CONFIG`]: 4 KiB per
    /// dictionary token (16 MiB at 12 bits, 256 MiB at 16 bits).
    pub const DEFAULT_SAMPLE_CAP: u32 = 4096;

    /// Construct a [`Threshold`] that samples `value` of the input, with no
    /// cap, returning [`Error::InvalidArg`] unless `value` is in `(0.0, 1.0]`.
    pub const fn new(value: f64) -> Result<Self, Error> {
        if value > 0.0 && value <= 1.0 {
            Ok(Self {
                fraction: value,
                sample_cap: None,
            })
        } else {
            Err(Error::InvalidArg)
        }
    }

    /// Cap the sample at `bytes_per_token` bytes per dictionary token.
    /// [`Threshold::DEFAULT_SAMPLE_CAP`] (4 KiB: 16 MiB at 12 bits, 256 MiB at
    /// 16 bits) keeps about the ratio of the uncapped sample and trains faster
    /// on large inputs; lower values train faster still and give up some ratio.
    /// `0` samples nothing (producing a single-byte-only dictionary). On inputs
    /// where the fraction is already below the cap, every value trains the same
    /// dictionary.
    pub const fn with_sample_cap(self, bytes_per_token: u32) -> Self {
        Self {
            sample_cap: Some(bytes_per_token),
            ..self
        }
    }

    /// Remove any per-token sample cap, sampling the full fraction of the input.
    pub const fn without_sample_cap(self) -> Self {
        Self {
            sample_cap: None,
            ..self
        }
    }

    /// The validated sample fraction, in `(0.0, 1.0]`.
    pub const fn value(self) -> f64 {
        self.fraction
    }

    /// The sample cap, in bytes per dictionary token; `None` means no cap.
    pub const fn sample_cap(self) -> Option<u32> {
        self.sample_cap
    }
}

impl TryFrom<f64> for Threshold {
    type Error = Error;
    fn try_from(value: f64) -> Result<Self, Error> {
        Self::new(value)
    }
}

/// Training configuration. See [`DEFAULT_CONFIG`] for a reasonable starting
/// point.
#[derive(Copy, Clone, Debug)]
pub struct Config {
    /// Dictionary-size budget; see [`MaxDictBits`].
    pub max_dict_bits: MaxDictBits,
    /// Dynamic-threshold sample: fraction of the input and per-token cap; see
    /// [`Threshold`].
    pub threshold: Threshold,
    /// RNG seed for sampling; `None` means non-deterministic.
    pub seed: Option<u64>,
}

/// Reasonable starting point: dictionary capped at 4 096 tokens, dynamic
/// threshold sampling 15 % of the input up to 4 KiB per dictionary token, and
/// deterministic sampling with a fixed seed.
pub const DEFAULT_CONFIG: Config = Config {
    max_dict_bits: match MaxDictBits::new(12) {
        Ok(b) => b,
        Err(_) => unreachable!(),
    },
    threshold: match Threshold::new(0.15) {
        Ok(t) => t.with_sample_cap(Threshold::DEFAULT_SAMPLE_CAP),
        Err(_) => unreachable!(),
    },
    seed: Some(42),
};

impl Default for Config {
    fn default() -> Self {
        DEFAULT_CONFIG
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Error — single-variant.
// ─────────────────────────────────────────────────────────────────────────────

/// Error returned by the public training and encoding API.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// A configuration value or input buffer was out of range or malformed.
    InvalidArg,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidArg => f.write_str("onpair: invalid argument"),
        }
    }
}

impl std::error::Error for Error {}

// ─────────────────────────────────────────────────────────────────────────────
// Internal training config — crate-private. Kept richer than the public Config
// so unit tests can still drive fixed-threshold training.
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct FixedThreshold {
    pub(crate) value: u8,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct DynamicThreshold {
    pub(crate) sample_fraction: f64,
    /// At most this many sampled bytes per dictionary token; `None` means no cap.
    pub(crate) sample_cap: Option<usize>,
}

impl Default for DynamicThreshold {
    fn default() -> Self {
        Self {
            sample_fraction: 0.15,
            sample_cap: Some(Threshold::DEFAULT_SAMPLE_CAP as usize),
        }
    }
}

#[derive(Copy, Clone, Debug)]
#[allow(dead_code)] // `Fixed` is used only in tests
pub(crate) enum ThresholdSpec {
    Fixed(FixedThreshold),
    Dynamic(DynamicThreshold),
}

impl Default for ThresholdSpec {
    fn default() -> Self {
        Self::Dynamic(DynamicThreshold::default())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TrainingConfig {
    pub(crate) max_dict_bits: u8,
    pub(crate) threshold: ThresholdSpec,
    pub(crate) seed: Option<u64>,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            max_dict_bits: 16,
            threshold: ThresholdSpec::default(),
            seed: None,
        }
    }
}

impl From<Config> for TrainingConfig {
    fn from(c: Config) -> Self {
        Self {
            max_dict_bits: c.max_dict_bits.value(),
            threshold: ThresholdSpec::Dynamic(DynamicThreshold {
                sample_fraction: c.threshold.value(),
                sample_cap: c.threshold.sample_cap().map(|cap| cap as usize),
            }),
            seed: c.seed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_uses_a_deterministic_seed() {
        assert!(DEFAULT_CONFIG.seed.is_some());
        assert!(Config::default().seed.is_some());
    }

    #[test]
    fn threshold_sample_cap_reaches_training() {
        assert_eq!(
            DEFAULT_CONFIG.threshold.sample_cap(),
            Some(Threshold::DEFAULT_SAMPLE_CAP)
        );
        let threshold = Threshold::new(0.15).unwrap();
        assert_eq!(threshold.sample_cap(), None);
        let threshold = threshold.with_sample_cap(2048);
        assert_eq!(
            (threshold.value(), threshold.sample_cap()),
            (0.15, Some(2048))
        );
        assert_eq!(threshold.without_sample_cap().sample_cap(), None);
        let cfg = Config {
            threshold,
            ..DEFAULT_CONFIG
        };
        let ThresholdSpec::Dynamic(dt) = TrainingConfig::from(cfg).threshold else {
            panic!("the public config always trains with a dynamic threshold");
        };
        assert_eq!((dt.sample_fraction, dt.sample_cap), (0.15, Some(2048)));
    }
}
