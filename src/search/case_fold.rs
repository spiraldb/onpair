// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Supported spellings of each byte in a substring pattern.

use super::substring::ContainsError;

/// How to match literal bytes during substring search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaseFolding {
    /// Exact byte-for-byte matching.
    #[default]
    Exact,
    /// Match ASCII letters in either case. Other bytes match literally.
    Ascii,
    /// Unicode simple folding for ASCII patterns against UTF-8 rows. In
    /// addition to ASCII case pairs, `ſ` matches `s` and `K` matches `k`.
    /// Non-ASCII patterns return [`ContainsError::NonAsciiPattern`].
    UnicodeSimple,
}

/// All row spellings of one pattern byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ByteClass {
    /// Canonical byte (lowercased for ASCII letters when folding).
    pub(super) key: u8,
    /// Paired case variant, or equal to `key` if none.
    pub(super) other: u8,
    /// Optional non-ASCII UTF-8 alias (`ſ` for `'s'`, `K` for `'k'`).
    pub(super) alias: &'static [u8],
}

impl ByteClass {
    #[inline]
    pub(super) fn width(self) -> usize {
        self.alias.len().max(1)
    }
}

impl CaseFolding {
    /// Checks whether `pattern` is supported under this folding mode.
    ///
    /// # Errors
    /// Returns [`ContainsError::NonAsciiPattern`] for non-ASCII patterns under
    /// [`CaseFolding::UnicodeSimple`].
    pub(super) fn validate_pattern(self, pattern: &[u8]) -> Result<(), ContainsError> {
        if self == Self::UnicodeSimple && !pattern.is_ascii() {
            return Err(ContainsError::NonAsciiPattern);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn class(self, byte: u8) -> ByteClass {
        if self == Self::Exact || !byte.is_ascii_alphabetic() {
            return ByteClass {
                key: byte,
                other: byte,
                alias: &[],
            };
        }
        let key = byte.to_ascii_lowercase();
        let other = byte.to_ascii_uppercase();
        let alias: &'static [u8] = if self == Self::UnicodeSimple {
            match key {
                b's' => "\u{017F}".as_bytes(),
                b'k' => "\u{212A}".as_bytes(),
                _ => &[],
            }
        } else {
            &[]
        };
        ByteClass { key, other, alias }
    }
}
