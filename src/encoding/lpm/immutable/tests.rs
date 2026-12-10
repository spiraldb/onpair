// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use hegel::TestCase;
use hegel::generators as gs;

use super::*;
use crate::core::dictionary::{CompactDictionary, Dictionary};
use crate::encoding::lpm::mutable_lpm;
use crate::test_corpus::{PROPERTY_ALPHABET, complete_dictionary as make_test_dictionary};

fn id_of(dict: &CompactDictionary, token: &[u8]) -> Token {
    let view = dict.as_view();
    (0..view.num_tokens())
        .find(|&i| view.token(i as Token) == token)
        .expect("token not in dictionary") as Token
}

/// Longest dictionary token that is a prefix of `data`, by linear scan.
fn brute_force_match(dict: &CompactDictionary, data: &[u8]) -> (Token, usize) {
    let view = dict.as_view();
    (0..view.num_tokens())
        .map(|i| (i as Token, view.token(i as Token)))
        .filter(|(_, t)| data.starts_with(t))
        .map(|(i, t)| (i, t.len()))
        .max_by_key(|&(_, len)| len)
        .expect("dictionary is complete")
}

fn check_paths<const K: usize>(
    dict: &CompactDictionary,
    matcher: &ImmutableLpm,
    bytes: &[u8],
    at: &[usize; K],
    win: &[usize; K],
) {
    let scalar = matcher.find_all(bytes, at, win);
    for j in 0..K {
        assert_eq!(
            scalar[j],
            brute_force_match(dict, &bytes[at[j]..at[j] + win[j]]),
            "lane {j}, at {at:?}, win {win:?}"
        );
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(avx512) = fearless_simd::Level::new().as_avx512() {
        let simd = matcher.find_all_rank(avx512, bytes, at, win);
        assert_eq!(simd, scalar);
    }

    #[cfg(target_arch = "x86_64")]
    if let Some(avx2) = fearless_simd::Level::new().as_avx2() {
        let simd = matcher.find_all_rank_avx2(avx2, bytes, at, win);
        assert_eq!(simd, scalar);
    }
}

#[hegel::test(test_cases = 300)]
fn scalar_and_simd_agree(tc: TestCase) {
    let bytes = || gs::vecs(gs::sampled_from(&PROPERTY_ALPHABET[..]));
    let mut extra: Vec<Vec<u8>> =
        tc.draw(gs::vecs(bytes().min_size(2).max_size(MAX_TOKEN_SIZE)).max_size(2000));
    // Concentrate tokens under one prefix to exercise long sample searches.
    if tc.draw(gs::booleans()) {
        for token in &mut extra {
            token[..2].copy_from_slice(b"ab");
        }
    }
    extra.extend([
        b"a\0".to_vec(),
        b"a\0\0".to_vec(),
        vec![0; MAX_TOKEN_SIZE],
        vec![0xFF; MAX_TOKEN_SIZE],
    ]);
    let extra: Vec<&[u8]> = extra.iter().map(Vec::as_slice).collect();
    let dict = make_test_dictionary(&extra);
    let matcher = ImmutableLpm::from_dictionary(dict.as_view());

    let mut data: Vec<u8> = tc.draw(bytes().min_size(1).max_size(80));
    data.extend_from_slice(b"a\0\0");
    data.extend_from_slice(&[0xFF; MAX_TOKEN_SIZE + 1]);
    let random_at = tc.draw(gs::integers::<usize>().max_value(data.len() - 1));
    let at = [
        0,
        random_at,
        data.len() - 17,
        data.len() - 16,
        data.len() - 2,
        data.len() - 1,
    ];
    let win = std::array::from_fn(|j| (data.len() - at[j]).min(MAX_TOKEN_SIZE));
    check_paths(&dict, &matcher, &data, &at, &win);

    // Every token, including tied zero-padded keys and 16-byte tokens,
    // must be found with both full and shorter length bounds.
    let view = dict.as_view();
    let id = tc.draw(gs::integers::<usize>().max_value(view.num_tokens() - 1)) as Token;
    let token = view.token(id);
    let bound = tc.draw(gs::integers::<usize>().min_value(1).max_value(token.len()));
    check_paths(&dict, &matcher, token, &[0, 0], &[token.len(), bound]);
}

#[test]
fn scalar_and_simd_match_tied_keys_and_ff_pads() {
    // Cover every final-block occupancy, including an entirely padded block.
    for extra_len in 0..BLOCK_KEYS * 2 {
        let mut extra: Vec<Vec<u8>> = (2..=MAX_TOKEN_SIZE).map(|len| vec![0xFF; len]).collect();
        extra.extend((0..extra_len).map(|i| vec![b'a', i as u8]));
        let extra: Vec<&[u8]> = extra.iter().map(Vec::as_slice).collect();
        let dict = make_test_dictionary(&extra);
        let matcher = ImmutableLpm::from_dictionary(dict.as_view());
        let data = [0xFF; MAX_TOKEN_SIZE + 4];
        let at = std::array::from_fn::<_, { MAX_TOKEN_SIZE + 4 }, _>(|i| i);
        let win = std::array::from_fn(|i| (data.len() - i).min(MAX_TOKEN_SIZE));
        check_paths(&dict, &matcher, &data, &at, &win);
        check_paths(&dict, &matcher, b"a\0\0", &[0, 0, 0], &[1, 2, 3]);
    }
}

#[test]
fn sample_padding_preserves_short_ff_chain() {
    for extra_len in 0..BLOCK_KEYS {
        let mut extra = vec![vec![0xFF; 2], vec![0xFF, 0xFF, 0xFF, b'a']];
        extra.extend((0..extra_len).map(|i| vec![b'a', i as u8]));
        let extra: Vec<&[u8]> = extra.iter().map(Vec::as_slice).collect();
        let dict = make_test_dictionary(&extra);
        let matcher = ImmutableLpm::from_dictionary(dict.as_view());
        let data = [0xFF; MAX_TOKEN_SIZE];
        check_paths(&dict, &matcher, &data, &[0, 0, 0], &[1, 2, MAX_TOKEN_SIZE]);

        #[cfg(target_arch = "x86_64")]
        if let Some(avx512) = fearless_simd::Level::new().as_avx512() {
            // Seven samples follow `last`, and every key is <= u128::MAX.
            let last = matcher.blocks.len() - BLOCK_KEYS;
            let rank = rank8(
                avx512,
                &matcher.samples_hi[last..last + BLOCK_KEYS],
                &matcher.samples_lo[last..last + BLOCK_KEYS],
                u128::MAX,
            );
            assert_eq!(rank, BLOCK_KEYS - 1);
        }
    }
}

#[test]
fn sample_rank_handles_full_dictionary_and_large_prefix_range() {
    let extra: Vec<Vec<u8>> = (0..65_280u16)
        .map(|i| vec![b'a', b'b', (i >> 8) as u8, i as u8])
        .collect();
    let extra: Vec<&[u8]> = extra.iter().map(Vec::as_slice).collect();
    let dict = make_test_dictionary(&extra);
    assert_eq!(dict.num_tokens(), 1 << 16);
    let matcher = ImmutableLpm::from_dictionary(dict.as_view());
    assert_eq!(std::mem::size_of::<KeyBlock>(), 128);
    assert_eq!(std::mem::align_of::<KeyBlock>(), 128);

    for suffix in [
        0, 1, 7, 8, 9, 63, 64, 65, 255, 256, 32_767, 65_279, 65_535u16,
    ] {
        let data = [b'a', b'b', (suffix >> 8) as u8, suffix as u8];
        check_paths(&dict, &matcher, &data, &[0, 0, 1, 2, 3], &[4, 2, 3, 2, 1]);
    }
    check_paths(
        &dict,
        &matcher,
        &[0xFF; MAX_TOKEN_SIZE],
        &[0],
        &[MAX_TOKEN_SIZE],
    );
}

// ── Construction ─────────────────────────────────────────────────────────

#[test]
fn immutable_lpm_holds_every_token() {
    let d = make_test_dictionary(&[b"ab", b"abcde"]);
    let m = ImmutableLpm::from_dictionary(d.as_view());
    let view = d.as_view();
    assert_eq!(view.num_tokens(), 258);
    for i in 0..view.num_tokens() {
        let token = view.token(i as Token);
        assert_eq!(m.find_longest_match(token), (i as Token, token.len()));
    }
}

#[test]
fn immutable_lpm_single_bytes() {
    let d = make_test_dictionary(&[b"ab", b"a\0"]);
    let m = ImmutableLpm::from_dictionary(d.as_view());
    for i in 0u16..=255 {
        let b = [i as u8];
        assert_eq!(m.find_longest_match(&b), (id_of(&d, &b), 1), "byte {i}");
    }
}

#[test]
fn immutable_lpm_multi_byte_token() {
    let d = make_test_dictionary(&[b"ab", b"abcde"]);
    let m = ImmutableLpm::from_dictionary(d.as_view());
    assert_eq!(m.find_longest_match(b"abcde"), (id_of(&d, b"abcde"), 5));
    assert_eq!(m.find_longest_match(b"abc"), (id_of(&d, b"ab"), 2));
    assert_eq!(m.find_longest_match(b"abcdX"), (id_of(&d, b"ab"), 2));
    assert_eq!(m.find_longest_match(b"az"), (id_of(&d, b"a"), 1));
}

#[test]
fn immutable_lpm_long_token() {
    let d = make_test_dictionary(&[b"ABCDEFGHI", b"ABCDEFGHIJKLMNOP"]);
    let m = ImmutableLpm::from_dictionary(d.as_view());
    assert_eq!(
        m.find_longest_match(b"ABCDEFGHIX"),
        (id_of(&d, b"ABCDEFGHI"), 9)
    );
    assert_eq!(
        m.find_longest_match(b"ABCDEFGHIJKLMNOPQ"),
        (id_of(&d, b"ABCDEFGHIJKLMNOP"), 16)
    );
}

#[test]
fn immutable_lpm_trailing_zero_bytes() {
    // Zero-padded keys tie for these tokens; the length bound must
    // separate them.
    let d = make_test_dictionary(&[b"ab", b"ab\0", b"ab\0\0x"]);
    let m = ImmutableLpm::from_dictionary(d.as_view());
    assert_eq!(m.find_longest_match(b"ab"), (id_of(&d, b"ab"), 2));
    assert_eq!(m.find_longest_match(b"ab\0"), (id_of(&d, b"ab\0"), 3));
    assert_eq!(m.find_longest_match(b"ab\0\0"), (id_of(&d, b"ab\0"), 3));
    assert_eq!(m.find_longest_match(b"ab\0\0x"), (id_of(&d, b"ab\0\0x"), 5));
    assert_eq!(m.find_longest_match(b"a\0"), (id_of(&d, b"a"), 1));
}

#[test]
fn immutable_lpm_all_ff_window() {
    // A window of 16 `0xFF` bytes has the same key as the pads after the
    // last token. The token counts leave the last block part empty.
    for extra in [
        &[b"ab".as_slice()][..],
        &[b"ab", b"\xFF\xFF", b"\xFF\xFF\xFFa"],
    ] {
        let d = make_test_dictionary(extra);
        assert_ne!(d.num_tokens() % BLOCK_KEYS, 0);
        let m = ImmutableLpm::from_dictionary(d.as_view());
        for len in 1..=MAX_TOKEN_SIZE + 4 {
            let data = vec![0xFF; len];
            assert_eq!(
                m.find_longest_match(&data),
                brute_force_match(&d, &data),
                "{len} bytes"
            );
        }
    }
}

#[test]
fn immutable_lpm_ignores_bytes_past_window() {
    // The key holds the bytes after a short window too. They extend
    // tokens that are longer than the window, and that must not change
    // the match.
    let d = make_test_dictionary(&[b"ab", b"abc", b"abcd", b"b\xFF", b"\xFF\xFF"]);
    let m = ImmutableLpm::from_dictionary(d.as_view());
    for (data, win) in [
        (&b"abcd"[..], 1),
        (b"abcd", 2),
        (b"abcd", 3),
        (b"abcdx", 4),
        (b"b\xFF\xFF", 1),
        (b"\xFF\xFF\xFF", 1),
    ] {
        let window = &data[..win];
        assert_eq!(
            m.find_all(data, &[0], &[win])[0],
            brute_force_match(&d, window),
            "{window:?}"
        );
    }
}

#[hegel::test(test_cases = 500)]
fn immutable_lpm_agrees_with_mutable_lpm(tc: TestCase) {
    let bytes = || gs::vecs(gs::sampled_from(&PROPERTY_ALPHABET[..]));
    let extra: Vec<Vec<u8>> =
        tc.draw(gs::vecs(bytes().min_size(2).max_size(MAX_TOKEN_SIZE)).max_size(300));
    // Runs of one byte reach the pad key: 16 bytes of `0xFF`.
    let data: Vec<u8> = if tc.draw(gs::booleans()) {
        let byte = tc.draw(gs::sampled_from(&PROPERTY_ALPHABET[..]));
        let len = tc.draw(
            gs::integers::<usize>()
                .min_value(1)
                .max_value(MAX_TOKEN_SIZE + 4),
        );
        vec![byte; len]
    } else {
        tc.draw(bytes().min_size(1).max_size(MAX_TOKEN_SIZE + 4))
    };
    let win = tc.draw(
        gs::integers::<usize>()
            .min_value(1)
            .max_value(data.len().min(MAX_TOKEN_SIZE)),
    );

    let extra: Vec<&[u8]> = extra.iter().map(Vec::as_slice).collect();
    let d = make_test_dictionary(&extra);
    let view = d.as_view();
    let m = ImmutableLpm::from_dictionary(view);
    let (trainer, trainer_tokens) = mutable_lpm(view);

    // The window is the first `win` bytes; the bytes after it are in
    // `data` too, so the key holds them.
    let window = &data[..win];
    let (token, len) = m.find_all(&data, &[0], &[win])[0];
    assert_eq!((token, len), brute_force_match(&d, window));

    let (expected, expected_len) = trainer.find_longest_match(window);
    assert_eq!(len, expected_len);
    assert_eq!(view.token(token), trainer_tokens[usize::from(expected)]);
}

#[test]
fn immutable_lpm_agrees_with_brute_force() {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    // A small alphabet makes shared prefixes and nested tokens common.
    let mut rng = StdRng::seed_from_u64(7);
    let alphabet = [b'a', b'b', b'c', 0u8, 0xFF];
    let random_bytes = |rng: &mut StdRng, len: usize| -> Vec<u8> {
        (0..len)
            .map(|_| alphabet[rng.random_range(0..alphabet.len())])
            .collect()
    };

    let extra: Vec<Vec<u8>> = (0..2000)
        .map(|_| {
            let len = rng.random_range(2..=MAX_TOKEN_SIZE);
            random_bytes(&mut rng, len)
        })
        .collect();
    let extra: Vec<&[u8]> = extra.iter().map(Vec::as_slice).collect();
    let d = make_test_dictionary(&extra);
    let m = ImmutableLpm::from_dictionary(d.as_view());

    for _ in 0..20_000 {
        let len = rng.random_range(1..=MAX_TOKEN_SIZE + 4);
        let data = random_bytes(&mut rng, len);
        assert_eq!(
            m.find_longest_match(&data),
            brute_force_match(&d, &data),
            "input {data:?}"
        );
    }
}

/// [`check_paths`] for a matcher built from `dict`.
fn check<const K: usize>(
    dict: &CompactDictionary,
    bytes: &[u8],
    at: &[usize; K],
    win: &[usize; K],
) {
    check_paths(
        dict,
        &ImmutableLpm::from_dictionary(dict.as_view()),
        bytes,
        at,
        win,
    );
}

#[hegel::test(test_cases = 400)]
fn rank_paths_agree_with_scalar_and_brute_force(tc: TestCase) {
    let bytes = || gs::vecs(gs::sampled_from(&PROPERTY_ALPHABET[..]));
    let mut extra: Vec<Vec<u8>> =
        tc.draw(gs::vecs(bytes().min_size(2).max_size(16)).max_size(2000));
    extra.extend([
        b"a\0".to_vec(),
        b"a\0\0".to_vec(),
        vec![0; 16],
        vec![0xFF; 16],
    ]);
    for id in 0..64u16 {
        let mut token = b"abcdef".to_vec();
        token.extend_from_slice(&id.to_be_bytes());
        token.resize(16, 0xA5);
        extra.push(token);
    }
    let refs: Vec<&[u8]> = extra.iter().map(Vec::as_slice).collect();
    let dict = make_test_dictionary(&refs);
    let mut data: Vec<u8> = tc.draw(bytes().min_size(1).max_size(80));
    data.extend_from_slice(b"abcdef\0\x20\xA4\0\0\0\0\0\0\0");
    data.extend_from_slice(&[0xFF; 17]);
    let middle = tc.draw(gs::integers::<usize>().max_value(data.len() - 1));
    let at = [
        0,
        middle,
        data.len() - 33,
        data.len() - 17,
        data.len() - 2,
        data.len() - 1,
    ];
    let win = std::array::from_fn(|j| {
        tc.draw(
            gs::integers::<usize>()
                .min_value(1)
                .max_value((data.len() - at[j]).min(16)),
        )
    });
    check(&dict, &data, &at, &win);
}

#[test]
fn range_level_boundaries_and_long_equal_prefix_runs() {
    for n in [0usize, 1, 16, 17, 272, 273, 4624, 4625, 65_280] {
        for tied in [false, true] {
            let extra: Vec<Vec<u8>> = (0..n)
                .map(|i| {
                    let mut token = if tied {
                        b"abcdef".to_vec()
                    } else {
                        b"ab".to_vec()
                    };
                    token.extend_from_slice(&(i as u32).to_be_bytes());
                    token.resize(16, 0xA5);
                    token
                })
                .collect();
            let refs: Vec<&[u8]> = extra.iter().map(Vec::as_slice).collect();
            let dict = make_test_dictionary(&refs);
            for id in [0, n / 2, n.saturating_sub(1), n] {
                let mut data = if tied {
                    b"abcdef".to_vec()
                } else {
                    b"ab".to_vec()
                };
                data.extend_from_slice(&(id as u32).to_be_bytes());
                data.resize(16, 0xA5);
                check(&dict, &data, &[0, 0, 0, 15], &[16, 6, 1, 1]);
            }
        }
    }
}

#[test]
fn empty_last_ranges_zero_keys_and_ff_windows() {
    for extra in [
        vec![],
        vec![
            b"a\0".to_vec(),
            vec![0; 16],
            vec![0xFF; 2],
            vec![0xFF, 0xFF, 0xFF, b'a'],
        ],
        vec![vec![0xFF; 16]],
    ] {
        let refs: Vec<&[u8]> = extra.iter().map(Vec::as_slice).collect();
        let dict = make_test_dictionary(&refs);
        for byte in [0, 0xFF] {
            let data = [byte; 20];
            let at = std::array::from_fn::<_, 20, _>(|i| i);
            let win = std::array::from_fn(|i| (20 - i).min(16));
            check(&dict, &data, &at, &win);
        }
    }
}

#[hegel::test(test_cases = 500)]
fn prefix_rich_discriminators(tc: TestCase) {
    let mut bases = Vec::new();
    for _ in 0..4 {
        let mut b: Vec<u8> = tc.draw(
            gs::vecs(gs::sampled_from(&PROPERTY_ALPHABET[..]))
                .min_size(16)
                .max_size(16),
        );
        if tc.draw(gs::booleans()) {
            b[..6].copy_from_slice(b"abcdef");
        }
        bases.push(b);
    }
    let mut extra = Vec::new();
    for b in &bases {
        for n in 2..=16 {
            extra.push(b[..n].to_vec());
        }
    }
    extra.extend([
        vec![0; 16],
        vec![255; 16],
        b"a\0".to_vec(),
        b"a\0\0".to_vec(),
    ]);
    let refs: Vec<&[u8]> = extra.iter().map(Vec::as_slice).collect();
    let dict = make_test_dictionary(&refs);
    let keep = tc.draw(gs::integers::<usize>().min_value(1).max_value(15));
    let mut mutated = bases[0].clone();
    mutated[keep] ^= 128;
    let mut data = bases[0].clone();
    data.extend(&mutated);
    data.extend(&bases[1]);
    data.extend([0; 16]);
    data.extend([255; 16]);
    check(
        &dict,
        &data,
        &[0, 16, 32, 48, 64, 79],
        &[16, 16, keep, 16, 16, 1],
    );
}
