// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Longest-prefix matcher: maps byte sequences (`1..=MAX_TOKEN_SIZE` bytes) to
//! token ids and answers "what is the longest dictionary token that is a prefix
//! of this input?".
//!
//! Two-tier storage:
//!   * **short map** — tokens of length `2..=8` in an open-addressing table
//!     keyed by their bytes packed into a `u64` plus the length.
//!   * **long map** — tokens of length `9..=16` in a flat hash table keyed by
//!     their 8-byte prefix, suffix `u64`, and length.
//!
//! A table on the first two bytes records which token lengths start with those
//! bytes, a 4-byte filter refines candidate lengths `4..=16` in one probe, and
//! a compact L1-resident 8-byte filter refines surviving `9..=16` candidates.
//! Matching loads up to 16 bytes once, filters the candidate length mask, and
//! probes only the remaining lengths from longest to shortest. Single bytes
//! need no probe: their token id is the byte.
//!
//! [`LongestPrefixMatcher`] accepts inserts and drives training. Encoding uses
//! [`DictionaryMatcher`](crate::encoding::dictionary_matcher::DictionaryMatcher),
//! a frozen form built from the final, sorted dictionary.

use hashbrown::HashTable;

use crate::core::types::{MAX_TOKEN_SIZE, Token};

/// Tokens of this length or shorter live in the short map; longer tokens live
/// in the long map.
const BUCKET_PREFIX_LEN: usize = 8;

/// Number of distinct 2-byte prefixes.
const PREFIX_SLOTS: usize = 1 << 16;

/// Mask of the token lengths, as bits `len - 1`, that the 4-byte filter covers
/// (`4..=16`).
const QUAD_LENS: u32 = !0x0007;

/// Mask of the token lengths, as bits `len - 1`, that the long map and 8-byte
/// filter cover (`9..=16`).
const LONG_LENS: u32 = !0x00FF;

/// Bits of the 4-byte filter index (`128 KiB`).
const QUAD_BITS: u32 = 16;

/// Bits of the 8-byte long-token filter index (`32 KiB`, fits in L1D).
const OCTO_BITS: u32 = 15;

/// Odd multiplier for the multiplicative hashes.
const HASH_MUL: u64 = 0x9e37_79b9_7f4a_7c15;

/// Filter slot of the first four bytes of a window.
#[inline(always)]
fn quad_slot(lo64: u64) -> usize {
    ((lo64 as u32 as u64).wrapping_mul(HASH_MUL) >> (64 - QUAD_BITS)) as usize
}

/// Filter slot of the first eight bytes of a window.
#[inline(always)]
fn octo_slot(lo64: u64) -> usize {
    (lo64.wrapping_mul(HASH_MUL) >> (64 - OCTO_BITS)) as usize
}

/// Hash of a long token's `(lo, hi, len)` triple.
#[inline(always)]
fn hash_long(lo: u64, hi: u64, len: u8) -> u64 {
    let h = (lo.wrapping_mul(HASH_MUL) ^ hi ^ (u64::from(len) << 56)).wrapping_mul(HASH_MUL);
    h ^ (h >> 32)
}

/// One slot of [`ShortTable`]. A length of zero marks an empty slot.
#[derive(Copy, Clone, Debug, Default)]
#[repr(align(16))]
struct ShortSlot {
    /// Little-endian bytes of the token, zero-padded to eight bytes.
    key: u64,
    /// Token byte length (`2..=8`), or `0` when empty.
    len: u8,
    /// Assigned token id.
    token: Token,
}

/// Open-addressing table of the tokens of `2..=BUCKET_PREFIX_LEN` bytes, keyed by
/// their bytes as a little-endian `u64` and their length. Linear probing, at most
/// half full. Tokens are never removed.
#[derive(Clone, Debug)]
struct ShortTable {
    /// Backing power-of-two slot array.
    slots: Vec<ShortSlot>,
    /// Right shift mapping a 64-bit hash into `0..slots.len()`.
    shift: u32,
    /// Number of occupied slots.
    len: usize,
}

impl ShortTable {
    /// Create a small initial table.
    fn new() -> Self {
        Self::with_slots(64)
    }

    /// Create an empty table with `slots` power-of-two capacity.
    fn with_slots(slots: usize) -> Self {
        debug_assert!(slots.is_power_of_two());
        Self {
            slots: vec![ShortSlot::default(); slots],
            shift: 64 - slots.trailing_zeros(),
            len: 0,
        }
    }

    /// Initial probe index for `(key, len)`.
    #[inline(always)]
    fn home(&self, key: u64, len: usize) -> usize {
        ((key ^ ((len as u64) << 60)).wrapping_mul(HASH_MUL) >> self.shift) as usize
    }

    /// Make room for `additional` more tokens without growing.
    fn reserve(&mut self, additional: usize) {
        let need = ((self.len + additional) * 2).next_power_of_two();
        if need > self.slots.len() {
            self.grow(need);
        }
    }

    /// Rehash all occupied entries into a table of `slots` capacity.
    fn grow(&mut self, slots: usize) {
        let old = std::mem::replace(self, Self::with_slots(slots));
        for slot in old.slots.into_iter().filter(|s| s.len != 0) {
            self.insert(slot.key, slot.len as usize, slot.token);
        }
    }

    /// Insert or update `(key, len)` with `token`.
    fn insert(&mut self, key: u64, len: usize, token: Token) {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow(self.slots.len() * 2);
        }

        let mask = self.slots.len() - 1;
        let mut i = self.home(key, len);
        loop {
            let slot = &mut self.slots[i];
            if slot.len == 0 {
                *slot = ShortSlot {
                    key,
                    len: len as u8,
                    token,
                };
                self.len += 1;
                return;
            }
            if slot.key == key && slot.len as usize == len {
                slot.token = token;
                return;
            }
            i = (i + 1) & mask;
        }
    }

    /// Look up the token id of `(key, len)`.
    #[inline(always)]
    fn get(&self, key: u64, len: usize) -> Option<Token> {
        let mask = self.slots.len() - 1;
        let mut i = self.home(key, len);
        loop {
            let slot = &self.slots[i];
            if slot.key == key && slot.len as usize == len {
                return Some(slot.token);
            }
            if slot.len == 0 {
                return None;
            }
            i = (i + 1) & mask;
        }
    }
}

/// Load up to 16 bytes of `data` into two little-endian `u64` words.
#[inline]
fn load_window(data: &[u8]) -> (u64, u64) {
    let n = data.len();
    if n >= MAX_TOKEN_SIZE {
        return (
            u64::from_le_bytes(data[..8].try_into().unwrap()),
            u64::from_le_bytes(data[8..16].try_into().unwrap()),
        );
    }
    if n >= 8 {
        let lo = u64::from_le_bytes(data[..8].try_into().unwrap());
        let hi = if n > 8 {
            u64::from_le_bytes(data[n - 8..].try_into().unwrap()) >> ((MAX_TOKEN_SIZE - n) * 8)
        } else {
            0
        };
        return (lo, hi);
    }
    let lo = if n >= 4 {
        u32::from_le_bytes(data[..4].try_into().unwrap()) as u64
            | (u32::from_le_bytes(data[n - 4..].try_into().unwrap()) as u64) << ((n - 4) * 8)
    } else if n >= 2 {
        u16::from_le_bytes(data[..2].try_into().unwrap()) as u64
            | (u16::from_le_bytes(data[n - 2..].try_into().unwrap()) as u64) << ((n - 2) * 8)
    } else {
        data[0] as u64
    };
    (lo, 0)
}

/// Pack the low `min(len, data.len(), 8)` bytes of `data` into a little-endian
/// `u64`; higher bytes read as zero. The full-8-byte case is a single load.
#[inline]
fn load_le_u64(data: &[u8], len: usize) -> u64 {
    if len >= BUCKET_PREFIX_LEN && data.len() >= BUCKET_PREFIX_LEN {
        return u64::from_le_bytes(data[..BUCKET_PREFIX_LEN].try_into().unwrap());
    }
    let mut buf = [0u8; 8];
    let n = len.min(data.len());
    buf[..n].copy_from_slice(&data[..n]);
    u64::from_le_bytes(buf)
}

/// Mask of the low `len * 8` bits in a `u64`, for `1 <= len <= 8`. A shift
/// instead of a branch: the length is not predictable.
#[inline]
fn mask_u64(len: usize) -> u64 {
    debug_assert!((1..=8).contains(&len));
    u64::MAX >> (64 - 8 * len)
}

/// Maps byte sequences (`1..=MAX_TOKEN_SIZE` bytes) to [`Token`] ids. Always
/// holds the 256 single-byte tokens after construction, so
/// [`find_longest_match`](Self::find_longest_match) is total.
#[derive(Debug, Clone)]
pub(crate) struct LongestPrefixMatcher {
    /// Length `2..=8` tokens keyed by `(low-len-byte u64, length)`. The id of a
    /// single-byte token is its byte, so the table does not hold them.
    short_map: ShortTable,
    /// Length `9..=16` tokens keyed by `(8-byte prefix, suffix u64, length)`.
    long_map: HashTable<(u64, u64, u8, Token)>,
    /// Per 2-byte prefix, as a little-endian `u16`: bit `len - 1` is set when a
    /// token of length `len >= 2` starts with that prefix.
    prefix_lens: Box<[u16]>,
    /// Candidate lengths `4..=16` (bits `3..=15`) indexed by [`quad_slot`] of
    /// the first 4 bytes, so one probe filters both short and long lengths.
    quad_lens: Box<[u16]>,
    /// Candidate lengths `9..=16` (bits `0..=7`) indexed by [`octo_slot`] of
    /// the first 8 bytes, consulted only when [`quad_lens`](Self::quad_lens)
    /// leaves a long candidate.
    octo_lens: Box<[u8]>,
    /// Next id to assign. `u32` so the full 16-bit token space (65 536 entries)
    /// is representable without overflow.
    next_id: u32,
}

impl LongestPrefixMatcher {
    /// Holds the 256 single-byte tokens with ids `0..=255`.
    pub(crate) fn new() -> Self {
        Self {
            short_map: ShortTable::new(),
            long_map: HashTable::new(),
            prefix_lens: vec![0u16; PREFIX_SLOTS].into_boxed_slice(),
            quad_lens: vec![0u16; 1 << QUAD_BITS].into_boxed_slice(),
            octo_lens: vec![0u8; 1 << OCTO_BITS].into_boxed_slice(),
            next_id: 256,
        }
    }

    /// Reserve training-time maps for the configured dictionary budget.
    pub(crate) fn reserve(&mut self, token_capacity: usize) {
        self.short_map
            .reserve(token_capacity.saturating_sub(256 + self.short_map.len));
        let long_capacity = (token_capacity / 4).max(16);
        self.long_map.reserve(
            long_capacity.saturating_sub(self.long_map.len()),
            |&(lo, hi, len, _)| hash_long(lo, hi, len),
        );
    }

    /// Insert `data` and assign it the next available token id.
    ///
    /// Precondition: `2 <= data.len() <= MAX_TOKEN_SIZE`, `data` is not in the
    /// matcher yet, and `size() < 65_536`.
    pub(crate) fn insert(&mut self, data: &[u8]) -> Token {
        let id = self.next_id as Token;
        self.next_id += 1;
        self.insert_internal(data, id);
        id
    }

    /// Record `data` in the length filters and insert `id` into the appropriate
    /// short or long table.
    #[inline]
    fn insert_internal(&mut self, data: &[u8], id: Token) {
        debug_assert!(data.len() >= 2 && data.len() <= MAX_TOKEN_SIZE);
        let len = data.len();
        let prefix = u16::from_le_bytes([data[0], data[1]]);
        self.prefix_lens[prefix as usize] |= 1 << (len - 1);
        if len >= 4 {
            let quad = u32::from_le_bytes(data[..4].try_into().unwrap());
            self.quad_lens[quad_slot(u64::from(quad))] |= 1 << (len - 1);
        }

        if len <= BUCKET_PREFIX_LEN {
            let key = load_le_u64(data, len);
            self.short_map.insert(key, len, id);
            return;
        }

        let lo = load_le_u64(data, BUCKET_PREFIX_LEN);
        self.octo_lens[octo_slot(lo)] |= 1 << (len - 1 - BUCKET_PREFIX_LEN);
        let hi = load_le_u64(&data[BUCKET_PREFIX_LEN..], len - BUCKET_PREFIX_LEN);
        let len_u8 = len as u8;
        self.long_map.insert_unique(
            hash_long(lo, hi, len_u8),
            (lo, hi, len_u8, id),
            |&(klo, khi, l, _)| hash_long(klo, khi, l),
        );
    }

    /// Longest token whose bytes are a prefix of `data`, with that prefix's
    /// length.
    ///
    /// Precondition: `!data.is_empty()` and the matcher contains every
    /// single-byte token (always true after [`new`](Self::new)).
    #[inline]
    pub(crate) fn find_longest_match(&self, data: &[u8]) -> (Token, usize) {
        let (lo64, hi64) = load_window(data);
        let win = data.len().min(MAX_TOKEN_SIZE);
        let single = (data[0] as Token, 1);

        // Token lengths that start with the first two bytes and fit the window.
        // A window of one byte keeps no bit, since the table has no bit 0.
        let prefix = lo64 as u16 as usize;
        let mut lens = u32::from(self.prefix_lens[prefix]) & ((1u32 << win) - 1);
        if lens == 0 {
            return single;
        }

        if lens & QUAD_LENS != 0 {
            lens &= u32::from(self.quad_lens[quad_slot(lo64)]) | !QUAD_LENS;
        }

        if lens & LONG_LENS != 0 {
            let octo = u32::from(self.octo_lens[octo_slot(lo64)]) << BUCKET_PREFIX_LEN;
            let mut long = lens & octo;
            while long != 0 {
                let len = (u32::BITS - long.leading_zeros()) as usize;
                long &= !(1 << (len - 1));
                let hi = hi64 & mask_u64(len - BUCKET_PREFIX_LEN);
                let len_u8 = len as u8;
                if let Some(&(_, _, _, t)) = self
                    .long_map
                    .find(hash_long(lo64, hi, len_u8), |&(klo, khi, l, _)| {
                        klo == lo64 && khi == hi && l == len_u8
                    })
                {
                    return (t, len);
                }
            }
            lens &= !LONG_LENS;
        }

        while lens != 0 {
            let len = (u32::BITS - lens.leading_zeros()) as usize;
            lens &= !(1 << (len - 1));
            if let Some(t) = self.short_map.get(lo64 & mask_u64(len), len) {
                return (t, len);
            }
        }
        single
    }

    /// Number of tokens currently in the matcher.
    #[inline]
    pub(crate) fn size(&self) -> usize {
        self.next_id as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn insert_str(lpm: &mut LongestPrefixMatcher, s: &str) -> Token {
        lpm.insert(s.as_bytes())
    }

    fn find_str(lpm: &LongestPrefixMatcher, s: &str) -> (Token, usize) {
        lpm.find_longest_match(s.as_bytes())
    }

    #[test]
    fn default_constructor_size_is_256() {
        assert_eq!(LongestPrefixMatcher::new().size(), 256);
    }

    #[test]
    fn all_single_bytes_found_after_construction() {
        let lpm = LongestPrefixMatcher::new();
        for i in 0u16..=255 {
            let b = [i as u8];
            let (tok, len) = lpm.find_longest_match(&b);
            assert_eq!(tok, i, "wrong token for byte {i}");
            assert_eq!(len, 1, "wrong length for byte {i}");
        }
    }

    // ── Insert ───────────────────────────────────────────────────────────────

    #[test]
    fn first_insert_returns_id_256() {
        let mut lpm = LongestPrefixMatcher::new();
        assert_eq!(insert_str(&mut lpm, "ab"), 256);
    }

    #[test]
    fn subsequent_inserts_increment_id() {
        let mut lpm = LongestPrefixMatcher::new();
        assert_eq!(insert_str(&mut lpm, "ab"), 256);
        assert_eq!(insert_str(&mut lpm, "cd"), 257);
        assert_eq!(insert_str(&mut lpm, "ef"), 258);
    }

    #[test]
    fn exactly_eight_bytes_short_store() {
        let mut lpm = LongestPrefixMatcher::new();
        let id = insert_str(&mut lpm, "12345678");
        let (tok, len) = find_str(&lpm, "12345678");
        assert_eq!((tok, len), (id, 8));
    }

    #[test]
    fn exactly_nine_bytes_long_store() {
        let mut lpm = LongestPrefixMatcher::new();
        let id = insert_str(&mut lpm, "123456789");
        let (tok, len) = find_str(&lpm, "123456789X");
        assert_eq!((tok, len), (id, 9));
    }

    #[test]
    fn max_token_size_insert_and_find() {
        let mut lpm = LongestPrefixMatcher::new();
        let pat = "0123456789abcdef";
        assert_eq!(pat.len(), MAX_TOKEN_SIZE);
        let id = lpm.insert(pat.as_bytes());
        let (tok, len) = lpm.find_longest_match(pat.as_bytes());
        assert_eq!((tok, len), (id, MAX_TOKEN_SIZE));
    }

    // ── find_longest_match ───────────────────────────────────────────────────

    #[test]
    fn longest_match_wins_over_shorter() {
        let mut lpm = LongestPrefixMatcher::new();
        insert_str(&mut lpm, "abc");
        let long_id = insert_str(&mut lpm, "abcdefghi");
        let (tok, len) = find_str(&lpm, "abcdefghi");
        assert_eq!((tok, len), (long_id, 9));
    }

    #[test]
    fn falls_back_to_shorter_if_long_not_present() {
        let mut lpm = LongestPrefixMatcher::new();
        let short_id = insert_str(&mut lpm, "abc");
        let (tok, len) = find_str(&lpm, "abcdef");
        assert_eq!((tok, len), (short_id, 3));
    }

    #[test]
    fn falls_back_to_single_byte() {
        let mut lpm = LongestPrefixMatcher::new();
        insert_str(&mut lpm, "XY");
        let (tok, len) = find_str(&lpm, "XZ");
        assert_eq!((tok, len), (b'X' as Token, 1));
    }

    #[test]
    fn nine_byte_beats_eight_byte() {
        let mut lpm = LongestPrefixMatcher::new();
        insert_str(&mut lpm, "ABCDEFGH");
        let id9 = insert_str(&mut lpm, "ABCDEFGHI");
        let (tok, len) = find_str(&lpm, "ABCDEFGHIJ");
        assert_eq!((tok, len), (id9, 9));
    }

    #[test]
    fn multiple_tokens_same_long_prefix() {
        let mut lpm = LongestPrefixMatcher::new();
        let id1 = insert_str(&mut lpm, "ABCDEFGHX");
        let id2 = insert_str(&mut lpm, "ABCDEFGHYZ");
        assert_eq!(find_str(&lpm, "ABCDEFGHX__"), (id1, 9));
        assert_eq!(find_str(&lpm, "ABCDEFGHYZ_"), (id2, 10));
    }

    #[test]
    fn binary_all_zeros_long_sequence() {
        let mut lpm = LongestPrefixMatcher::new();
        let data = [0u8; 10];
        let id = lpm.insert(&data);
        assert_eq!(lpm.find_longest_match(&data), (id, 10));
    }

    // ── Many long tokens sharing an 8-byte prefix ────────────────────────────

    #[test]
    fn all_tokens_findable_with_shared_long_prefix() {
        let mut lpm = LongestPrefixMatcher::new();
        let prefix = vec![b'X'; 8];
        let mut inserted = Vec::with_capacity(130);
        for i in 0..130u32 {
            let mut buf = prefix.clone();
            buf.push(i as u8);
            inserted.push(lpm.insert(&buf));
        }
        for i in 0..130u32 {
            let mut buf = prefix.clone();
            buf.push(i as u8);
            buf.push(0xFF);
            let (tok, len) = lpm.find_longest_match(&buf);
            assert_eq!((tok, len), (inserted[i as usize], 9), "token index {i}");
        }
    }

    #[test]
    fn deep_trie_multi_level_suffix() {
        let mut lpm = LongestPrefixMatcher::new();
        let prefix = vec![b'Z'; 8];
        let mut inserted = Vec::with_capacity(130);
        for i in 0..130u32 {
            let mut buf = prefix.clone();
            buf.push(0x00);
            buf.push(i as u8);
            inserted.push(lpm.insert(&buf));
        }
        for i in 0..130u32 {
            let mut buf = prefix.clone();
            buf.push(0x00);
            buf.push(i as u8);
            buf.push(0xFF);
            let (tok, len) = lpm.find_longest_match(&buf);
            assert_eq!((tok, len), (inserted[i as usize], 10), "token index {i}");
        }
    }
}
