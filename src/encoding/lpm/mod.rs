// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Longest-prefix matching: given a position in the input, the longest
//! dictionary token that starts there. Training uses [`LongestPrefixMatcher`]
//! (`dynamic.rs`), which takes new tokens as it scans; parsing uses
//! [`DictionaryMatcher`] (`static/`), built once from the sorted dictionary.

mod dynamic;
mod r#static;

pub(crate) use dynamic::LongestPrefixMatcher;
pub(crate) use r#static::DictionaryMatcher;
#[cfg(target_arch = "x86_64")]
pub(crate) use r#static::FlatMatcher;
