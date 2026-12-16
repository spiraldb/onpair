// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Longest-prefix matching: at a position in the input, the longest
//! dictionary token that starts there. Both phases of encoding run it at every
//! step, in two forms named for whether they take new tokens:
//! - [`MutableLpm`] takes new tokens while training scans. It keeps tokens in
//!   hash tables keyed by their bytes; ids follow insertion order.
//! - [`ImmutableLpm`] is built once from the sorted dictionary for parsing, so
//!   a token's id is its index. It keeps sorted 16-byte keys and prefix
//!   chains, and runs several independent searches in step so their memory
//!   loads overlap.
//!
//! The two share no code, so each checks the other: the immutable lpm's tests
//! compare it with a mutable lpm holding the same tokens (`mutable_lpm`).
//! Search keeps a third, `search::lookup::longest_prefix`, which narrows the
//! sorted dictionary one byte at a time for the short patterns it tokenizes.

mod immutable;
mod mutable;

#[cfg(target_arch = "x86_64")]
pub(crate) use immutable::FlatMatcher;
pub(crate) use immutable::ImmutableLpm;
pub(crate) use mutable::MutableLpm;

#[cfg(test)]
use crate::core::dictionary::{CompactDictionaryView, DictionaryView};
#[cfg(test)]
use crate::core::types::Token;

/// A mutable lpm holding the tokens of `dict`, and the bytes of each of its
/// token ids: an independent reference for the immutable lpm, whose ids are the
/// dictionary's.
#[cfg(test)]
pub(crate) fn mutable_lpm(dict: CompactDictionaryView<'_>) -> (MutableLpm, Vec<Vec<u8>>) {
    let mut matcher = MutableLpm::new();
    let mut tokens: Vec<Vec<u8>> = (0u16..=255).map(|b| vec![b as u8]).collect();
    for id in 0..dict.num_tokens() {
        let token = dict.token(id as Token);
        if token.len() > 1 {
            let new_id = matcher.insert(token);
            debug_assert_eq!(usize::from(new_id), tokens.len());
            tokens.push(token.to_vec());
        }
    }
    (matcher, tokens)
}
