// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sorting the trained tokens into the dictionary's lexicographic order.

use crate::core::types::MAX_TOKEN_SIZE;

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
pub(super) fn sort_tokens(bytes: &[u8], offsets: &[u32]) -> (Vec<u8>, Vec<u32>) {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
