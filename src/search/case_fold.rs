// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Supported spellings of each byte in a substring pattern.

use super::substring::ContainsError;

/// How to match literal bytes during compressed search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaseFolding {
    /// Exact byte-for-byte matching.
    #[default]
    Exact,
    /// Unicode simple case folding (`CaseFolding.txt` statuses `C + S`) for
    /// ASCII patterns against UTF-8 rows. In addition to ASCII case pairs, `ſ`
    /// (U+017F) matches `s` and `K` (U+212A) matches `k`. Non-ASCII patterns
    /// return [`ContainsError::NonAsciiPattern`].
    UnicodeSimple,
    /// Unicode 1-to-1 simple lowercasing (`UnicodeData.txt`
    /// `Simple_Lowercase_Mapping`) for ASCII patterns against UTF-8 rows. In
    /// addition to ASCII case pairs, `İ` (U+0130) matches `i` and `K` (U+212A)
    /// matches `k`, while `ſ` does not match `s`. Non-ASCII patterns return
    /// [`ContainsError::NonAsciiPattern`].
    UnicodeSimpleLower,
}

/// All row spellings of one pattern byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ByteClass {
    /// Canonical byte (lowercased for ASCII letters when folding).
    pub(super) key: u8,
    /// Paired case variant, or equal to `key` if none.
    pub(super) other: u8,
    /// Optional non-ASCII UTF-8 alias (`ſ`, `İ`, or `K`).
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
    /// Returns [`ContainsError::NonAsciiPattern`] for non-ASCII patterns when
    /// case folding is enabled.
    pub(super) fn validate_pattern(self, pattern: &[u8]) -> Result<(), ContainsError> {
        if self != Self::Exact && !pattern.is_ascii() {
            return Err(ContainsError::NonAsciiPattern);
        }
        Ok(())
    }

    /// Expanded graph width of `pattern`, counting each byte's longest spelling.
    pub(super) fn expanded_len(self, pattern: &[u8]) -> usize {
        if self == Self::Exact {
            return pattern.len();
        }
        pattern.iter().map(|&b| self.class(b).width()).sum()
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
        let alias: &'static [u8] = match (self, key) {
            (Self::UnicodeSimple, b's') => "\u{017F}".as_bytes(),
            (Self::UnicodeSimple | Self::UnicodeSimpleLower, b'k') => "\u{212A}".as_bytes(),
            (Self::UnicodeSimpleLower, b'i') => "\u{0130}".as_bytes(),
            _ => &[],
        };
        ByteClass { key, other, alias }
    }
}
