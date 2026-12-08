// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Longest-prefix matching: given a position in the input, the longest
//! dictionary token that starts there. Training uses [`DynamicLpm`]
//! (`dynamic.rs`), which takes new tokens as it scans; parsing uses
//! [`StaticLpm`] (`static/`), built once from the sorted dictionary.

mod dynamic;
mod r#static;

pub(crate) use dynamic::DynamicLpm;
#[cfg(target_arch = "x86_64")]
pub(crate) use r#static::FlatMatcher;
pub(crate) use r#static::StaticLpm;
