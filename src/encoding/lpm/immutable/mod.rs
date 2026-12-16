// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Frozen longest-prefix matcher for parsing. [`ImmutableLpm`] is built once from
//! the final, sorted dictionary, so a token's id is its index, and runs several
//! independent searches in step so their memory loads overlap. On x86-64,
//! `FlatMatcher` lends its tables to the parser's vector lanes.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _MM_HINT_T0, _mm_prefetch, _mm256_andnot_si256, _mm256_castsi256_pd, _mm256_cmpeq_epi64,
    _mm256_cmpgt_epi64, _mm256_movemask_pd, _mm256_or_si256, _mm256_set1_epi64x, _mm256_xor_si256,
    _mm512_cmpeq_epu64_mask, _mm512_cmple_epu64_mask, _mm512_cmplt_epu64_mask, _mm512_set1_epi64,
};
use std::hint::select_unpredictable;

#[cfg(target_arch = "x86_64")]
use fearless_simd::{
    SimdBase, u64x4, u64x8,
    x86::{Avx2, Avx512},
};

use crate::core::dictionary::{CompactDictionaryView, DictionaryView};
use crate::core::types::{MAX_TOKEN_SIZE, Token};

/// Number of distinct 2-byte prefixes.
const PREFIX_SLOTS: usize = 1 << 16;

/// Frozen longest-prefix matcher over a sorted, complete dictionary. Token ids
/// are dictionary indices. Independent inputs overlap their searches in the CPU.
///
/// Each token is held as a 16-byte big-endian key, zero-padded past its length.
/// Lexicographic token order is then also key order. For input `w`, let `q` be
/// the last token with `key(q) <= key(w)`. Every token that is a prefix of `w`
/// sorts between that token and `w`, so it is also a prefix of `q`. Thus the
/// longest match is `q` or the longest prefix of `q` that is not longer than
/// the common prefix of `q` and `w`. Each token stores its prefix lengths and a shared path of proper prefix
/// tokens, so the last step is a mask, a rank, and a path lookup. The single-byte token
/// of `w[0]` sorts at or before `q`, so `q` always exists and shares the first
/// byte of `w`.
///
/// Keys are stored in 128-byte blocks of [`BLOCK_KEYS`], and the
/// first key of every block is copied into a small sample array that stays in
/// cache. A direct table on the first two bytes gives the range of tokens to
/// search for `q`. A binary search over the samples of that range finds the
/// block of `q`. AVX-512 and AVX2 finish the sample search and search that
/// block with eight-wide rank counts; the scalar path uses branch-free binary
/// comparisons throughout (see [`advance_if_le`]). A search reads one block
/// that may miss the cache.
#[derive(Debug, Clone)]
pub(crate) struct ImmutableLpm {
    /// Token keys in dictionary order, then `u128::MAX` up to a whole block.
    blocks: Vec<KeyBlock>,
    /// First key of each block, in columns, including seven trailing pad blocks.
    #[cfg(target_arch = "x86_64")]
    samples_hi: Vec<u64>,
    #[cfg(target_arch = "x86_64")]
    samples_lo: Vec<u64>,
    /// First key of each block as whole keys, so a scalar binary search step
    /// reads one cache line without allocating a second sample copy on x86-64.
    #[cfg(not(target_arch = "x86_64"))]
    samples: Vec<u128>,
    /// Per 2-byte prefix `p`: the block of the last token before the tokens
    /// whose keys start with `p` (block 0 if there is none). The block of the
    /// last token with prefix `p` is then `first_blocks[p + 1]`.
    first_blocks: Box<[u16; PREFIX_SLOTS + 1]>,
    /// Prefix metadata of each token block, aligned to one 64-byte cache line.
    chains: Vec<ChainBlock>,
    /// Proper prefix paths, shared by tokens with the same parent.
    prefix_ids: Vec<Token>,
    single_byte_only: bool,
    /// Token keys in dictionary order, in columns, for the vector parser.
    #[cfg(target_arch = "x86_64")]
    keys_hi: Vec<u64>,
    #[cfg(target_arch = "x86_64")]
    keys_lo: Vec<u64>,
    /// Per 2-byte prefix `p`: the last token before the tokens whose keys
    /// start with `p` (token 0 if there is none). Entry `p + 1` is then the
    /// last token with prefix `p` or smaller. Three zero pads follow, so a
    /// 64-bit load at any prefix stays in bounds.
    #[cfg(target_arch = "x86_64")]
    token_bounds: Vec<u16>,
}

/// Raw views of the matcher for the vector parser.
#[cfg(target_arch = "x86_64")]
pub(crate) struct FlatMatcher {
    /// High 64 bits of each token key, in dictionary order.
    pub(crate) keys_hi: *const i64,
    /// Low 64 bits of each token key, in dictionary order.
    pub(crate) keys_lo: *const i64,
    /// See [`ImmutableLpm::token_bounds`].
    pub(crate) token_bounds: *const i64,
    /// Prefix chain of each token: base in bits 0..32, prefix lengths in bits
    /// 32..48, and the token id in bits 48..64.
    pub(crate) chains: *const i64,
    /// Proper prefix paths. A 32-bit load at any path entry stays in bounds.
    pub(crate) prefix_ids: *const i32,
}

/// Keys per 128-byte block.
const BLOCK_KEYS: usize = 8;

/// One aligned block of key columns.
#[cfg(target_arch = "x86_64")]
#[derive(Copy, Clone, Debug)]
#[repr(align(128))]
struct KeyBlock {
    hi: [u64; BLOCK_KEYS],
    lo: [u64; BLOCK_KEYS],
}

#[cfg(target_arch = "x86_64")]
impl KeyBlock {
    #[inline(always)]
    fn key(&self, slot: usize) -> u128 {
        (u128::from(self.hi[slot]) << 64) | u128::from(self.lo[slot])
    }
}

/// One aligned block of whole keys on non-x86_64 targets, so each scalar
/// binary-search step loads one `u128` from a single cache line.
#[cfg(not(target_arch = "x86_64"))]
#[derive(Copy, Clone, Debug)]
#[repr(align(128))]
struct KeyBlock([u128; BLOCK_KEYS]);

#[cfg(not(target_arch = "x86_64"))]
impl KeyBlock {
    #[inline(always)]
    fn key(&self, slot: usize) -> u128 {
        self.0[slot]
    }
}

/// A token's prefix lengths and its shared path of proper prefix tokens.
/// Siblings share the path indexed by `base`; `id` holds the token itself.
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
struct PrefixChain {
    base: u32,
    lens: u16,
    id: Token,
}

// The vector parser loads a chain as one little-endian 64-bit word.
const _: () = assert!(std::mem::size_of::<PrefixChain>() == 8);

/// One block's eight [`PrefixChain`] entries in a single 64-byte cache line.
#[derive(Copy, Clone, Debug)]
#[repr(align(64))]
struct ChainBlock([PrefixChain; BLOCK_KEYS]);

const _: () = assert!(std::mem::size_of::<ChainBlock>() == 64);
struct PrefixPool {
    bases: Vec<u32>,
    ids: Vec<Token>,
}
impl PrefixChain {
    fn new(dict: CompactDictionaryView<'_>, chain: &[Token], pool: &mut PrefixPool) -> Self {
        let parent = chain[chain.len().saturating_sub(2)];
        let base = &mut pool.bases[parent as usize];
        if *base == u32::MAX {
            // A dictionary has at most 2^16 tokens, each with at most 16
            // ancestors, so the path offset fits in u32.
            *base = pool.ids.len() as u32;
            let count = chain.len().saturating_sub(1).max(1);
            pool.ids.extend_from_slice(&chain[..count]);
            // The full-fit rank reads this spare entry before selecting `id`.
            // Singles also share their one-entry path with their children.
            pool.ids.push(0);
        }
        let lens = chain
            .iter()
            .fold(0u16, |mask, &id| mask | (1 << (dict.token_len(id) - 1)));
        Self {
            base: *base,
            lens,
            id: *chain.last().unwrap(),
        }
    }
    #[inline(always)]
    fn code(&self, pool: &[Token], fits: u32) -> Token {
        let rank = fits.count_ones() as usize - 1;
        let proper = pool[self.base as usize + rank];
        select_unpredictable(fits == self.lens as u32, self.id, proper)
    }
}

impl ImmutableLpm {
    /// Build a matcher from a dictionary: token at index `i` receives id `i`.
    ///
    /// Precondition: the dictionary is strictly sorted and contains every
    /// single-byte token.
    pub(crate) fn from_dictionary(dict: CompactDictionaryView<'_>) -> Self {
        let n = dict.num_tokens();
        let mut prefix_pool = PrefixPool {
            bases: vec![u32::MAX; n],
            ids: Vec::new(),
        };
        let mut keys = Vec::with_capacity(n + 1);
        let mut chains = Vec::with_capacity(n);

        // Prefix tokens of the current token, shortest first. A token that is a
        // prefix of a later token stays on the stack while every token between
        // them extends it.
        let mut chain: Vec<Token> = Vec::with_capacity(MAX_TOKEN_SIZE);

        for i in 0..n {
            let id = i as Token;
            let token = dict.token(id);
            debug_assert!(!token.is_empty() && token.len() <= MAX_TOKEN_SIZE);
            debug_assert!(
                i == 0 || dict.token(id - 1) < token,
                "dictionary is not sorted"
            );

            let mut buf = [0u8; MAX_TOKEN_SIZE];
            buf[..token.len()].copy_from_slice(token);
            keys.push(u128::from_be_bytes(buf));

            while let Some(&top) = chain.last() {
                if token.starts_with(dict.token(top)) {
                    break;
                }
                chain.pop();
            }
            chain.push(id);
            debug_assert_eq!(dict.token_len(chain[0]), 1, "dictionary is incomplete");

            chains.push(PrefixChain::new(dict, &chain, &mut prefix_pool));
        }

        // `keys[..n]` is sorted, so 2-byte prefixes are non-decreasing.
        // At most 2^16 tokens, so at most 2^13 blocks: a block fits a `u16`.
        let mut first_blocks = vec![0u16; PREFIX_SLOTS + 1];
        #[cfg(target_arch = "x86_64")]
        let mut token_bounds = vec![0u16; PREFIX_SLOTS + 4];
        let mut prev_prefix = 0usize;
        for (i, &key) in keys[..n].iter().enumerate() {
            let prefix = (key >> 112) as usize;
            if prefix > prev_prefix {
                let last_before = i.saturating_sub(1);
                first_blocks[prev_prefix + 1..=prefix].fill((last_before / BLOCK_KEYS) as u16);
                #[cfg(target_arch = "x86_64")]
                token_bounds[prev_prefix + 1..=prefix].fill(last_before as u16);
                prev_prefix = prefix;
            }
        }
        let last = n.saturating_sub(1);
        first_blocks[prev_prefix + 1..=PREFIX_SLOTS].fill((last / BLOCK_KEYS) as u16);
        #[cfg(target_arch = "x86_64")]
        token_bounds[prev_prefix + 1..=PREFIX_SLOTS].fill(last as u16);

        #[cfg(target_arch = "x86_64")]
        let (keys_hi, keys_lo) = (
            keys[..n].iter().map(|&key| (key >> 64) as u64).collect(),
            keys[..n].iter().map(|&key| key as u64).collect(),
        );

        // At least one `u128::MAX` pads the last block, so a search past the
        // last token stops there.
        keys.resize((n / BLOCK_KEYS + 1) * BLOCK_KEYS, u128::MAX);

        // A window of 16 `0xFF` bytes has the key `u128::MAX` too, so the
        // search can stop on a pad. Its prefix tokens are the runs of `0xFF`.
        // The last token starts with `0xFF`, so the stack holds all of them.
        chain.retain(|&id| dict.token(id).iter().all(|&b| b == 0xFF));
        chains.resize(keys.len(), PrefixChain::new(dict, &chain, &mut prefix_pool));

        // An eight-wide sample load can include seven entries after the last
        // candidate. For key == u128::MAX those entries compare <= too: there
        // is no larger sentinel. Back them with real pad blocks and the same
        // 0xFF prefix chain, so any rank still selects a valid predecessor.
        keys.resize(keys.len() + (BLOCK_KEYS - 1) * BLOCK_KEYS, u128::MAX);
        chains.resize(keys.len(), PrefixChain::new(dict, &chain, &mut prefix_pool));

        #[cfg(target_arch = "x86_64")]
        let blocks: Vec<KeyBlock> = keys
            .as_chunks::<BLOCK_KEYS>()
            .0
            .iter()
            .map(|chunk| KeyBlock {
                hi: std::array::from_fn(|i| (chunk[i] >> 64) as u64),
                lo: std::array::from_fn(|i| chunk[i] as u64),
            })
            .collect();
        #[cfg(not(target_arch = "x86_64"))]
        let blocks: Vec<KeyBlock> = keys
            .as_chunks::<BLOCK_KEYS>()
            .0
            .iter()
            .copied()
            .map(KeyBlock)
            .collect();
        let chain_blocks: Vec<ChainBlock> = chains
            .as_chunks::<BLOCK_KEYS>()
            .0
            .iter()
            .copied()
            .map(ChainBlock)
            .collect();
        #[cfg(target_arch = "x86_64")]
        let samples_hi = blocks.iter().map(|block| block.hi[0]).collect();
        #[cfg(target_arch = "x86_64")]
        let samples_lo = blocks.iter().map(|block| block.lo[0]).collect();
        #[cfg(not(target_arch = "x86_64"))]
        let samples = blocks.iter().map(|block| block.key(0)).collect();

        Self {
            blocks,
            #[cfg(target_arch = "x86_64")]
            samples_hi,
            #[cfg(target_arch = "x86_64")]
            samples_lo,
            #[cfg(not(target_arch = "x86_64"))]
            samples,
            first_blocks: first_blocks.into_boxed_slice().try_into().unwrap(),
            chains: chain_blocks,
            prefix_ids: {
                // A spare entry keeps a 32-bit load at the last entry in bounds.
                let mut ids = prefix_pool.ids;
                ids.push(0);
                ids
            },
            single_byte_only: n == 256,
            #[cfg(target_arch = "x86_64")]
            keys_hi,
            #[cfg(target_arch = "x86_64")]
            keys_lo,
            #[cfg(target_arch = "x86_64")]
            token_bounds,
        }
    }

    /// Raw views for the vector parser. They stay valid while `self` lives.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn flat(&self) -> FlatMatcher {
        FlatMatcher {
            keys_hi: self.keys_hi.as_ptr().cast(),
            keys_lo: self.keys_lo.as_ptr().cast(),
            token_bounds: self.token_bounds.as_ptr().cast(),
            chains: self.chains.as_ptr().cast(),
            prefix_ids: self.prefix_ids.as_ptr().cast(),
        }
    }

    /// A complete dictionary with exactly 256 tokens assigns each byte its value.
    pub(crate) fn is_single_byte_only(&self) -> bool {
        self.single_byte_only
    }

    /// Longest token whose bytes are a prefix of `data`, with that prefix's
    /// length.
    ///
    /// Precondition: `!data.is_empty()`.
    #[cfg(test)]
    pub(crate) fn find_longest_match(&self, data: &[u8]) -> (Token, usize) {
        self.find_all(data, &[0], &[data.len().min(MAX_TOKEN_SIZE)])[0]
    }

    /// For each `j`, the longest token that is a prefix of the `win[j]` bytes at
    /// `bytes[at[j]..]`, with its length.
    ///
    /// Precondition: `1 <= win[j] <= MAX_TOKEN_SIZE`. Bytes past the end of
    /// `bytes` read as zero, so a window that runs past the end gives a result
    /// that is meaningful only up to the end.
    #[inline(always)]
    pub(crate) fn find_all<const K: usize>(
        &self,
        bytes: &[u8],
        at: &[usize; K],
        win: &[usize; K],
    ) -> [(Token, usize); K] {
        self.find_all_with(Search::Scalar, bytes, at, win)
    }

    /// [`Self::find_all`] with the flat AVX-512 sample rank. The token proves
    /// that the CPU supports AVX-512.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn find_all_rank<const K: usize>(
        &self,
        avx512: Avx512,
        bytes: &[u8],
        at: &[usize; K],
        win: &[usize; K],
    ) -> [(Token, usize); K] {
        self.find_all_with(Search::Rank(avx512), bytes, at, win)
    }

    /// [`Self::find_all`] with the flat AVX2 sample rank. The token proves
    /// that the CPU supports AVX2.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn find_all_rank_avx2<const K: usize>(
        &self,
        avx2: Avx2,
        bytes: &[u8],
        at: &[usize; K],
        win: &[usize; K],
    ) -> [(Token, usize); K] {
        self.find_all_with(Search::RankAvx2(avx2), bytes, at, win)
    }

    #[inline(always)]
    fn find_all_with<const K: usize>(
        &self,
        search: Search,
        bytes: &[u8],
        at: &[usize; K],
        win: &[usize; K],
    ) -> [(Token, usize); K] {
        // The key holds all 16 bytes at `at`, also past the window. Every token
        // that is a prefix of the window is a prefix of the whole key, so it is
        // also a prefix of `q`; the length bound below drops the longer ones.
        // Keep the fills in the SIMD caller: outlined array closures lose its
        // POPCNT feature context when several parser loops use this matcher.
        let mut key = [0u128; K];
        for j in 0..K {
            key[j] = window_key(bytes, at[j]);
        }

        // Candidate blocks: from the block of the last token before the
        // input's 2-byte prefix to the block of the last token with that
        // prefix. Every key before the prefix is smaller than the input key, so
        // the first candidate block starts with a key `<=` it. With no token
        // before the prefix, the first block is block 0, which starts with the
        // byte 0, whose key `0` is `<=` every input key.
        let mut base = [0usize; K];
        let mut size = [0usize; K];
        for j in 0..K {
            let prefix = (key[j] >> 112) as usize;
            base[j] = self.first_blocks[prefix] as usize;
            size[j] = self.first_blocks[prefix + 1] as usize + 1 - base[j];
        }

        // Find the last candidate block whose first key is `<=` the input key.
        // The searches advance one step at a time across all inputs, so their
        // loads sit next to each other and overlap.
        // Only the highest set bit of the largest span matters. OR combines
        // those bits without a chain of dependent maximum selections.
        let span = size.iter().fold(0, |bits, &n| bits | (n - 1));
        let mut steps = usize::BITS - span.leading_zeros();
        if !matches!(search, Search::Scalar) {
            steps = steps.saturating_sub(3);
        }
        for _ in 0..steps {
            for j in 0..K {
                let half = size[j] / 2;
                let mid = base[j] + half;
                // Keep one 128 KiB sample representation hot in L2 per target:
                // x86-64 rank modes reuse `samples_hi`/`samples_lo` below, so
                // loading from them avoids pulling a second 128 KiB array into L2.
                #[cfg(target_arch = "x86_64")]
                let sample =
                    (u128::from(self.samples_hi[mid]) << 64) | u128::from(self.samples_lo[mid]);
                #[cfg(not(target_arch = "x86_64"))]
                let sample = self.samples[mid];
                base[j] = advance_if_le(sample, key[j], base[j], half);
                size[j] -= half;
            }
        }

        // Outside the remaining range, samples are greater than the key:
        // either an earlier comparison excluded them, or their two-byte prefix
        // is larger. MAX pads are valid blocks too. Seven trailing samples make
        // eight samples readable.
        #[cfg(target_arch = "x86_64")]
        match search {
            Search::Scalar => {}

            Search::Rank(avx512) => {
                for j in 0..K {
                    base[j] += rank8(
                        avx512,
                        &self.samples_hi[base[j]..base[j] + BLOCK_KEYS],
                        &self.samples_lo[base[j]..base[j] + BLOCK_KEYS],
                        key[j],
                    );
                }
            }

            Search::RankAvx2(avx2) => {
                for j in 0..K {
                    base[j] += rank8_avx2(
                        avx2,
                        &self.samples_hi[base[j]..base[j] + BLOCK_KEYS],
                        &self.samples_lo[base[j]..base[j] + BLOCK_KEYS],
                        key[j],
                    );
                }
            }
        }

        // The eight prefix chains of the block occupy one 64-byte cache line.
        // Start its load now, so that it overlaps the search in the block.
        #[cfg(target_arch = "aarch64")]
        for j in 0..K {
            let line = self.chains[base[j]].0.as_ptr();
            // SAFETY: a prefetch only hints the cache; the address is in bounds.
            unsafe {
                std::arch::asm!(
                    "prfm pldl1keep, [{line}]",
                    line = in(reg) line,
                    options(nostack, preserves_flags, readonly),
                );
            }
        }
        #[cfg(target_arch = "x86_64")]
        if matches!(search, Search::RankAvx2(_)) && self.chains.len() > 512 {
            for j in 0..K {
                let line = self.chains[base[j]].0.as_ptr();
                // SAFETY: a prefetch only hints the cache; the address is in bounds.
                unsafe {
                    _mm_prefetch(line.cast(), _MM_HINT_T0);
                }
            }
        }

        // Keys are sorted, the block starts with a key `<=` the input key, and
        // the next block starts with a larger one. So `q` is the last key of
        // the block that is `<=` the input key. Only MAX padding blocks can
        // follow it with equal keys; they carry the same prefix chain.
        let mut slot = [0usize; K];
        match search {
            Search::Scalar => {
                let mut half = BLOCK_KEYS / 2;
                while half > 0 {
                    for j in 0..K {
                        let block = &self.blocks[base[j]];
                        slot[j] = advance_if_le(block.key(slot[j] + half), key[j], slot[j], half);
                    }
                    half /= 2;
                }
            }

            #[cfg(target_arch = "x86_64")]
            Search::Rank(avx512) => {
                for j in 0..K {
                    let block = &self.blocks[base[j]];
                    slot[j] = rank8(avx512, &block.hi, &block.lo, key[j]);
                }
            }

            #[cfg(target_arch = "x86_64")]
            Search::RankAvx2(avx2) => {
                for j in 0..K {
                    let block = &self.blocks[base[j]];
                    slot[j] = rank8_avx2(avx2, &block.hi, &block.lo, key[j]);
                }
            }
        }

        let mut fits_out = [0u32; K];
        let mut len = [0usize; K];
        for j in 0..K {
            let found = self.blocks[base[j]].key(slot[j]);

            let common = ((found ^ key[j]).leading_zeros() / 8) as usize;
            let max_len = common.min(win[j]);

            // `max_len >= 1` and bit 0 is always set, so `fits` is never zero.
            let fits = u32::from(self.chains[base[j]].0[slot[j]].lens) & ((1u32 << max_len) - 1);
            fits_out[j] = fits;
            len[j] = (u32::BITS - fits.leading_zeros()) as usize;
        }

        // The prefix token of length `len`; a length of one byte is the
        // single-byte token of the first input byte. The token loads come after
        // all lengths: the next positions then do not wait behind them, which
        // is measurably faster on Intel and costs little elsewhere.
        let mut found = [(0, 0); K];
        for j in 0..K {
            found[j] = (
                self.chains[base[j]].0[slot[j]].code(&self.prefix_ids, fits_out[j]),
                len[j],
            );
        }
        found
    }
}

/// How [`ImmutableLpm::find_all_with`] searches.
#[derive(Clone, Copy)]
enum Search {
    /// Binary search to the end.
    Scalar,

    /// Rank the last eight samples and the block keys with AVX-512.
    #[cfg(target_arch = "x86_64")]
    Rank(Avx512),

    /// Rank the last eight samples and the block keys with AVX2.
    #[cfg(target_arch = "x86_64")]
    RankAvx2(Avx2),
}

#[cfg(target_arch = "x86_64")]
fearless_simd::kernel!(
    /// Last of eight sorted keys <= `key`, from their high and low halves.
    /// Each slice must hold eight values, and the first key must be <= `key`.
    #[inline(always)]
    fn rank8(avx512: Avx512, hi: &[u64], lo: &[u64], key: u128) -> usize {
        let hi = u64x8::from_slice(avx512, hi).into();
        let lo = u64x8::from_slice(avx512, lo).into();
        let key_hi = _mm512_set1_epi64((key >> 64) as i64);
        let key_lo = _mm512_set1_epi64(key as i64);

        let le = _mm512_cmplt_epu64_mask(hi, key_hi)
            | (_mm512_cmpeq_epu64_mask(hi, key_hi) & _mm512_cmple_epu64_mask(lo, key_lo));
        le.count_ones() as usize - 1
    }
);

#[cfg(target_arch = "x86_64")]
fearless_simd::kernel!(
    /// [`rank8`] with AVX2. AVX2 compares 64-bit lanes only as signed numbers,
    /// so both sides flip their sign bit first to compare as unsigned.
    #[inline(always)]
    fn rank8_avx2(avx2: Avx2, hi: &[u64], lo: &[u64], key: u128) -> usize {
        let hi0 = u64x4::from_slice(avx2, &hi[..4]).into();
        let hi1 = u64x4::from_slice(avx2, &hi[4..8]).into();
        let lo0 = u64x4::from_slice(avx2, &lo[..4]).into();
        let lo1 = u64x4::from_slice(avx2, &lo[4..8]).into();

        let sign = _mm256_set1_epi64x(i64::MIN);
        let key_hi = _mm256_set1_epi64x((key >> 64) as i64);
        let key_hi_signed = _mm256_set1_epi64x(((key >> 64) as i64) ^ i64::MIN);
        let key_lo_signed = _mm256_set1_epi64x((key as i64) ^ i64::MIN);

        // A key is <= the query when its high half is smaller, or equal with a
        // low half that is not greater.
        let le = |hi, lo| {
            let hi_lt = _mm256_cmpgt_epi64(key_hi_signed, _mm256_xor_si256(hi, sign));
            let hi_eq = _mm256_cmpeq_epi64(hi, key_hi);
            let lo_gt = _mm256_cmpgt_epi64(_mm256_xor_si256(lo, sign), key_lo_signed);
            _mm256_or_si256(hi_lt, _mm256_andnot_si256(lo_gt, hi_eq))
        };

        let low = _mm256_movemask_pd(_mm256_castsi256_pd(le(hi0, lo0))) as u32;
        let high = _mm256_movemask_pd(_mm256_castsi256_pd(le(hi1, lo1))) as u32;
        (low | (high << 4)).count_ones() as usize - 1
    }
);

/// `at + step` if `a <= b`, else `at`, without a branch: one step of a binary
/// search whose outcome is unpredictable.
#[inline(always)]
fn advance_if_le(a: u128, b: u128, at: usize, step: usize) -> usize {
    // On x86-64 and on generic aarch64 (Graviton), LLVM turns a select on this
    // comparison into a branch, even through `select_unpredictable`, and the
    // same arithmetic without a select costs about ten instructions. The
    // assembly is the compare that the select would be: a 128-bit subtraction
    // whose borrow picks the result.
    #[cfg(target_arch = "x86_64")]
    {
        let mut next = at + step;
        // SAFETY: only register arithmetic and flags.
        unsafe {
            std::arch::asm!(
                "cmp {b_lo}, {a_lo}",
                "sbb {b_hi}, {a_hi}",
                "cmovb {next}, {at}",
                b_lo = in(reg) b as u64,
                a_lo = in(reg) a as u64,
                b_hi = inout(reg) (b >> 64) as u64 => _,
                a_hi = in(reg) (a >> 64) as u64,
                at = in(reg) at,
                next = inout(reg) next,
                options(pure, nomem, nostack),
            );
        }
        next
    }

    #[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
    {
        let mut next = at + step;
        // SAFETY: only register arithmetic and flags.
        unsafe {
            std::arch::asm!(
                "cmp {b_lo}, {a_lo}",
                "sbcs xzr, {b_hi}, {a_hi}",
                "csel {next}, {next}, {at}, hs",
                b_lo = in(reg) b as u64,
                a_lo = in(reg) a as u64,
                b_hi = in(reg) (b >> 64) as u64,
                a_hi = in(reg) (a >> 64) as u64,
                at = in(reg) at,
                next = inout(reg) next,
                options(pure, nomem, nostack),
            );
        }
        next
    }

    // On Apple Silicon the select becomes a conditional select already.
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    {
        select_unpredictable(a <= b, at + step, at)
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        select_unpredictable(a <= b, at + step, at)
    }
}

/// Big-endian key of the 16 bytes at `bytes[at..]`, zero past the end of
/// `bytes`.
#[inline(always)]
fn window_key(bytes: &[u8], at: usize) -> u128 {
    if at + MAX_TOKEN_SIZE <= bytes.len() {
        u128::from_be_bytes(bytes[at..at + MAX_TOKEN_SIZE].try_into().unwrap())
    } else {
        let mut buf = [0u8; MAX_TOKEN_SIZE];
        let tail = &bytes[at.min(bytes.len())..];
        let n = tail.len().min(MAX_TOKEN_SIZE);
        buf[..n].copy_from_slice(&tail[..n]);
        u128::from_be_bytes(buf)
    }
}

#[cfg(test)]
mod tests;
