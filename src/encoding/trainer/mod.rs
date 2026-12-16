// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Training: rows and a config in, a sorted, read-padded [`CompactDictionary`]
//! out. Merge tokens are discovered by a frequency-threshold scan, then sorted
//! lexicographically.
//!
//! The first 256 tokens are always the single-byte values `0x00..=0xFF`
//! (completeness); subsequent tokens are pair merges discovered during the
//! scan. The result is sorted by token byte sequence with ids reassigned to
//! match — see the [dictionary invariants](crate::CompactDictionary).
//!
//! [`train`] wires four steps, each in its own module:
//! 1. [`plan`]: the dictionary capacity, the scan budget and the threshold
//!    policy, resolved once from the config and the input size;
//! 2. [`sample`]: which rows the scan reads, and in what order;
//! 3. [`copy`]: how their bytes reach the scan, through a 64 KiB buffer;
//! 4. [`builder`]: the merge loop, which adds frequent pairs as tokens, then
//!    sorts them ([`sort`]) and seals the dictionary.

use crate::core::dictionary::{CompactDictionary, pad_raw};
use crate::encoding::rows::Rows;

mod builder;
mod copy;
mod plan;
mod sample;
mod sort;

use builder::DictionaryBuilder;
use copy::{COPY_CHUNK, chunked};
use plan::Plan;
#[cfg(test)]
pub(crate) use plan::ThresholdSpec;
pub(crate) use plan::TrainingConfig;
use sample::{random_seed, selected_rows, training_order};

/// Build the 256 single-byte base dictionary (`0x00..=0xFF`), already sorted
/// and read-padded.
fn base_dictionary() -> CompactDictionary {
    let mut bytes: Vec<u8> = (0u8..=255).collect();
    let offsets: Vec<u32> = (0u32..=256).collect();
    pad_raw(&mut bytes, &offsets);
    CompactDictionary::from_raw(bytes, offsets)
}

/// Train a dictionary on `rows`. It is sorted, complete (every single byte is a
/// token) and read-padded, as
/// [`DictionaryMatcher::from_dictionary`](crate::encoding::dictionary_matcher::DictionaryMatcher::from_dictionary)
/// requires. The caller guarantees `cfg.max_dict_bits` is in `9..=16`.
pub(crate) fn train<R: Rows + ?Sized>(rows: &R, cfg: &TrainingConfig) -> CompactDictionary {
    let total_bytes = rows.total_bytes();
    let plan = Plan::resolve(cfg, total_bytes);
    if total_bytes == 0 || plan.budget == 0 {
        return base_dictionary();
    }
    let seed = cfg.seed.unwrap_or_else(random_seed);
    let order = training_order(rows, plan.budget, total_bytes, seed);

    let mut builder = DictionaryBuilder::new(&plan);
    let sample = selected_rows(rows, &order, plan.budget);
    let _ = chunked(sample, COPY_CHUNK.min(plan.budget), |row| builder.scan(row));
    builder.finish()
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests — adapted from `tests/encoding/test_trainer.cpp`.
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    use crate::core::dictionary::{CompactDictionaryView, Dictionary, DictionaryView};
    use crate::core::types::{MAX_TOKEN_SIZE, Token};
    use crate::encoding::config::Threshold;
    use crate::encoding::rows::ArrowRows;
    use crate::encoding::trainer::plan::max_dict_size;
    use crate::test_corpus::{
        alternating_strings as make_alternating_strings, binary_strings as make_binary_strings,
        fixed_length_strings as make_fixed_length_strings,
        homogeneous_strings as make_homogeneous_strings, make_raw,
        mixed_length_strings as make_mixed_length_strings,
        random_ascii_strings as make_random_strings, user_strings as make_user_strings,
    };

    fn train_strings<S: AsRef<[u8]>>(strings: &[S], cfg: &TrainingConfig) -> CompactDictionary {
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
        let dict = train_strings(&make_user_strings(50), &TrainingConfig::default());
        check_base_tokens(dict.as_view());
    }

    #[test]
    fn base_tokens_on_empty_input() {
        let dict = train(&ArrowRows::new(&[], &[0u32]), &TrainingConfig::default());
        check_base_tokens(dict.as_view());
        assert_eq!(dict.num_tokens(), 256);
    }

    #[test]
    fn base_tokens_on_single_empty_string() {
        let dict = train(&ArrowRows::new(&[], &[0u32, 0]), &TrainingConfig::default());
        check_base_tokens(dict.as_view());
        assert_eq!(dict.num_tokens(), 256);
    }

    #[test]
    fn dictionary_size_does_not_exceed_capacity() {
        let cfg = TrainingConfig {
            max_dict_bits: 12,
            ..TrainingConfig::fixed(2)
        };
        let dict = train_strings(&make_user_strings(500), &cfg);
        assert!(dict.num_tokens() <= max_dict_size(cfg.max_dict_bits));
    }

    #[test]
    fn threshold_gates_merges() {
        let corpus: Vec<&str> = (0..100).map(|_| "ab").collect();

        let cfg_low = TrainingConfig::fixed(2);
        assert!(train_strings(&corpus, &cfg_low).num_tokens() > 256);

        let cfg_high = TrainingConfig::fixed(101);
        assert_eq!(train_strings(&corpus, &cfg_high).num_tokens(), 256);
    }

    #[test]
    fn merged_token_content_is_correct() {
        let corpus: Vec<&str> = (0..50).map(|_| "ab").collect();
        let cfg = TrainingConfig::fixed(2);
        let dict = train_strings(&corpus, &cfg);
        let view = dict.as_view();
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
        assert_eq!(r1.bytes(), r2.bytes());
        assert_eq!(r1.offsets(), r2.offsets());
    }

    #[test]
    fn dictionary_is_always_sorted() {
        let dict = train_strings(&make_user_strings(100), &TrainingConfig::default());
        assert!(is_lex_sorted(dict.as_view()));
    }

    #[test]
    fn no_token_exceeds_max_token_size() {
        let dict = train_strings(
            &make_random_strings(100, 50, 99),
            &TrainingConfig::default(),
        );
        let view = dict.as_view();
        for i in 0..view.num_tokens() {
            assert!(
                view.token(i as Token).len() <= MAX_TOKEN_SIZE,
                "token {i} too large"
            );
        }
    }

    #[test]
    fn no_token_has_zero_length() {
        let cfg = TrainingConfig::fixed(2);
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
            let dict = train_strings(c, &cfg);
            let view = dict.as_view();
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
        let cfg = capped_config(16, 0.5, Some(4096));
        assert!(train_strings(&make_user_strings(200), &cfg).num_tokens() > 256);
    }

    #[test]
    fn dynamic_threshold_does_not_exceed_capacity() {
        let cfg = capped_config(12, 1.0, Some(4096));
        let dict = train_strings(&make_user_strings(500), &cfg);
        assert!(dict.num_tokens() <= max_dict_size(cfg.max_dict_bits));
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
        assert_eq!(contiguous.bytes(), by_rows.bytes());
        assert_eq!(contiguous.offsets(), by_rows.offsets());
    }

    #[test]
    fn dynamic_threshold_dictionary_is_sorted() {
        let cfg = capped_config(16, 0.3, Some(4096));
        assert!(is_lex_sorted(
            train_strings(&make_user_strings(100), &cfg).as_view()
        ));
    }

    pub(super) fn capped_config(
        max_dict_bits: u8,
        sample_fraction: f64,
        sample_cap: Option<u32>,
    ) -> TrainingConfig {
        let mut threshold = Threshold::new(sample_fraction).unwrap();
        if let Some(cap) = sample_cap {
            threshold = threshold.with_sample_cap(cap);
        }
        TrainingConfig {
            max_dict_bits,
            threshold: ThresholdSpec::Dynamic(threshold),
            seed: Some(42),
        }
    }

    #[test]
    fn binding_sample_cap_equals_the_equivalent_fraction() {
        // A binding cap trains identically to an uncapped run with the same
        // byte budget.
        let strings = make_user_strings(2000);
        let total: usize = strings.iter().map(|s| s.len()).sum();
        let (bits, cap) = (9, 32);
        let fraction = (cap as usize * max_dict_size(bits)) as f64 / total as f64;
        assert!(fraction < 1.0, "the cap must bind: fraction={fraction}");
        let capped_cfg = capped_config(bits, 1.0, Some(cap));
        let equiv_cfg = capped_config(bits, fraction, None);
        assert_eq!(
            Plan::resolve(&capped_cfg, total).budget,
            Plan::resolve(&equiv_cfg, total).budget,
        );
        let capped = train_strings(&strings, &capped_cfg);
        let equivalent = train_strings(&strings, &equiv_cfg);
        assert_eq!(capped.bytes(), equivalent.bytes());
        assert_eq!(capped.offsets(), equivalent.offsets());
    }

    #[test]
    fn zero_sample_cap_returns_base_dictionary() {
        let strings = make_user_strings(200);
        let dict = train_strings(&strings, &capped_config(12, 0.15, Some(0)));
        check_base_tokens(dict.as_view());
        assert_eq!(dict.num_tokens(), 256);
    }

    #[test]
    fn no_duplicate_tokens_in_dictionary() {
        let dict = train_strings(&make_user_strings(100), &TrainingConfig::default());
        let view = dict.as_view();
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
        let cfg = TrainingConfig::fixed(2);
        let dict = train_strings(&make_homogeneous_strings(50, 16, b'a'), &cfg);
        assert!(dict.num_tokens() > 256);
        check_base_tokens(dict.as_view());
    }

    #[test]
    fn alternating_corpus_produces_merges() {
        let cfg = TrainingConfig::fixed(2);
        let dict = train_strings(&make_alternating_strings(50, 16), &cfg);
        assert!(dict.num_tokens() > 256);
        check_base_tokens(dict.as_view());
    }

    #[test]
    fn mixed_length_corpus_produces_valid_dictionary() {
        let cfg = TrainingConfig::fixed(2);
        let dict = train_strings(&make_mixed_length_strings(200, 64, 7), &cfg);
        check_base_tokens(dict.as_view());
        assert!(is_lex_sorted(dict.as_view()));
        assert!(dict.num_tokens() <= max_dict_size(cfg.max_dict_bits));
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
            let dict = train_strings(&corpus, &cfg);
            check_base_tokens(dict.as_view());
            assert!(is_lex_sorted(dict.as_view()), "not sorted for bits={b}");
            assert!(
                dict.num_tokens() <= max_dict_size(b),
                "overflow for bits={b}"
            );
        }
    }
}
