// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Matching semantics shared by row queries and substring preparation.

use std::fmt;
use std::sync::LazyLock;

use super::ContainsError;

/// Built-in matching rules. Every API accepting these presets also accepts
/// a reference to caller-defined [`FoldingRules`].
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

impl AsRef<FoldingRules> for CaseFolding {
    fn as_ref(&self) -> &FoldingRules {
        static EXACT: LazyLock<FoldingRules> = LazyLock::new(|| FoldingRules::new([], []).unwrap());
        static ASCII: LazyLock<FoldingRules> =
            LazyLock::new(|| FoldingRules::new(ascii_pairs(), []).unwrap());
        static UNICODE: LazyLock<FoldingRules> =
            LazyLock::new(|| FoldingRules::new(ascii_pairs(), [(b's', 'ſ'), (b'k', 'K')]).unwrap());
        match self {
            Self::Exact => &EXACT,
            Self::Ascii => &ASCII,
            Self::UnicodeSimple => &UNICODE,
        }
    }
}

fn ascii_pairs() -> impl Iterator<Item = (u8, u8)> {
    (b'a'..=b'z').map(|b| (b, b.to_ascii_uppercase()))
}

/// A conflict or unsupported combination in [`FoldingRules::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InvalidFoldingRules {
    /// A pair repeats a byte, or one byte belongs to multiple pairs.
    OverlappingPair,
    /// UTF-8 aliases require ASCII byte classes and non-ASCII alias characters.
    InvalidAlias,
    /// A class has multiple aliases or a character aliases multiple classes.
    OverlappingAlias,
}

impl fmt::Display for InvalidFoldingRules {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::OverlappingPair => "folding pairs must contain distinct, disjoint bytes",
            Self::InvalidAlias => {
                "UTF-8 aliases require ASCII byte classes and non-ASCII characters"
            }
            Self::OverlappingAlias => {
                "each byte class and Unicode character can participate in only one alias"
            }
        })
    }
}

impl std::error::Error for InvalidFoldingRules {}

/// All row spellings of one pattern byte. Both members of a pair have the
/// same class, so the first byte also serves as a canonical comparison key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ByteClass {
    pub(super) key: u8,
    pub(super) other: u8,
    utf8: [u8; 4],
    len: u8,
}

impl ByteClass {
    pub(super) fn alias(&self) -> &[u8] {
        &self.utf8[..usize::from(self.len)]
    }

    pub(super) fn width(&self) -> usize {
        usize::from(self.len).max(1)
    }
}

/// Caller-defined matching rules for literal equality, prefix and substring
/// search. Pass `&rules` wherever a [`CaseFolding`] preset is accepted.
/// Prepared searches own the information they need and do not borrow the rules.
///
/// Each pattern byte matches itself, optionally a paired byte and optionally
/// one UTF-8 character. A rule set with UTF-8 aliases requires ASCII patterns.
/// For other semantics, such as context-sensitive casing or multi-character
/// expansions, use the calling engine's matcher.
///
/// # Examples
///
/// Match dotted and dotless I separately while retaining the other ASCII pairs.
///
/// ```
/// use onpair::{Column, DEFAULT_CONFIG};
/// use onpair::search::FoldingRules;
///
/// let pairs = (b'a'..=b'z').filter(|&b| b != b'i').map(|b| (b, b.to_ascii_uppercase()));
/// let rules = FoldingRules::new(pairs, [(b'I', 'ı'), (b'i', 'İ')])?;
/// let column = Column::compress("Iiıİ".as_bytes(), &[0u32, 1, 2, 4, 6], DEFAULT_CONFIG)?;
/// assert_eq!(column.view().rows_equal_to_folded(b"I", &rules)?, [0, 2]);
/// assert_eq!(column.view().rows_equal_to_folded(b"i", &rules)?, [1, 3]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct FoldingRules {
    classes: [ByteClass; 256],
    ascii_only: bool,
    exact: bool,
}

impl AsRef<FoldingRules> for FoldingRules {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl FoldingRules {
    /// Builds disjoint byte pairs and optional UTF-8 aliases. An alias applies
    /// to both members of a pair. Unlisted bytes match literally.
    ///
    /// # Errors
    /// Returns [`InvalidFoldingRules`] for overlapping pairs or aliases. When
    /// using aliases, all paired bytes and alias keys must be ASCII and the
    /// alias characters must be non-ASCII.
    pub fn new(
        pairs: impl IntoIterator<Item = (u8, u8)>,
        aliases: impl IntoIterator<Item = (u8, char)>,
    ) -> Result<Self, InvalidFoldingRules> {
        let mut classes = std::array::from_fn(|i| ByteClass {
            key: i as u8,
            other: i as u8,
            utf8: [0; 4],
            len: 0,
        });
        let mut exact = true;
        let mut binary_pairs = false;
        for (a, b) in pairs {
            let class = classes[usize::from(a)];
            let second = classes[usize::from(b)];
            if a == b || class.key != class.other || second.key != second.other {
                return Err(InvalidFoldingRules::OverlappingPair);
            }
            let pair = ByteClass { other: b, ..class };
            classes[usize::from(a)] = pair;
            classes[usize::from(b)] = pair;
            binary_pairs |= !a.is_ascii() || !b.is_ascii();
            exact = false;
        }
        let mut ascii_only = false;
        for (byte, alias) in aliases {
            if binary_pairs || !byte.is_ascii() || alias.is_ascii() {
                return Err(InvalidFoldingRules::InvalidAlias);
            }
            let mut class = classes[usize::from(byte)];
            let encoded = alias.encode_utf8(&mut class.utf8).as_bytes();
            if class.len != 0 || classes.iter().any(|c| c.alias() == encoded) {
                return Err(InvalidFoldingRules::OverlappingAlias);
            }
            class.len = encoded.len() as u8;
            classes[usize::from(class.key)] = class;
            classes[usize::from(class.other)] = class;
            ascii_only = true;
            exact = false;
        }
        Ok(Self {
            classes,
            ascii_only,
            exact,
        })
    }

    /// Checks whether this pattern can be represented under these rules.
    ///
    /// # Errors
    /// Returns [`ContainsError::NonAsciiPattern`] for non-ASCII patterns when
    /// any UTF-8 aliases are enabled. Pattern length limits depend on the scan.
    pub fn validate_pattern(&self, pattern: &[u8]) -> Result<(), ContainsError> {
        if self.ascii_only && !pattern.is_ascii() {
            return Err(ContainsError::NonAsciiPattern);
        }
        Ok(())
    }

    pub(super) fn class(&self, byte: u8) -> &ByteClass {
        &self.classes[usize::from(byte)]
    }

    pub(super) fn is_exact(&self) -> bool {
        self.exact
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dictionary;
    use crate::DictionaryView;
    use crate::search::index::TokenFrequencyIndex;
    use crate::search::{ContainsScan, FoldedQuery, equals_folded, starts_with_folded, tokenize};
    use crate::test_corpus::{complete_dictionary, compress_rows};

    #[test]
    fn reject_conflicting_spellings() {
        use InvalidFoldingRules::*;
        assert_eq!(
            FoldingRules::new([(1, 1)], []).unwrap_err(),
            OverlappingPair
        );
        assert_eq!(
            FoldingRules::new([(1, 2), (2, 3)], []).unwrap_err(),
            OverlappingPair
        );
        assert_eq!(FoldingRules::new([], [(0, 'a')]).unwrap_err(), InvalidAlias);
        assert_eq!(
            FoldingRules::new([], [(255, 'ƀ')]).unwrap_err(),
            InvalidAlias
        );
        assert_eq!(
            FoldingRules::new([(128, 129)], [(1, 'ƀ')]).unwrap_err(),
            InvalidAlias
        );
        assert_eq!(
            FoldingRules::new([(1, 2)], [(1, 'ƀ'), (2, 'Ɓ')]).unwrap_err(),
            OverlappingAlias
        );
        assert_eq!(
            FoldingRules::new([], [(1, 'ƀ'), (2, 'ƀ')]).unwrap_err(),
            OverlappingAlias
        );
    }

    #[test]
    fn custom_folding_applies_to_all_column_queries() {
        // No implicit ASCII folding: uppercase I does not match lowercase i.
        let rules = FoldingRules::new([(b'x', b'X')], [(b'I', 'ı'), (b'i', 'İ')]).unwrap();
        let rows = ["IX", "ix", "ıx", "İX", "ıX!", "!Ix", "ı", ""];
        let col = compress_rows(&rows.map(str::as_bytes));
        let view = col.view();
        let index = TokenFrequencyIndex::build(view.codes, view.dict.num_tokens()).unwrap();
        assert_eq!(view.rows_equal_to_folded(b"Ix", &rules).unwrap(), [0, 2]);
        assert_eq!(
            view.rows_starting_with_folded(b"Ix", &rules).unwrap(),
            [0, 2, 4]
        );
        assert_eq!(
            view.rows_containing_with_scan_folded(b"Ix", &rules, index.as_view())
                .unwrap(),
            [0, 2, 4, 5]
        );
        assert_eq!(view.rows_equal_to_folded(b"iX", &rules).unwrap(), [1, 3]);
        assert_eq!(
            view.rows_equal_to_folded(b"iX", CaseFolding::Ascii)
                .unwrap(),
            [0, 1]
        );

        let unsupported = "İ".as_bytes();
        assert_eq!(
            rules.validate_pattern(unsupported),
            Err(ContainsError::NonAsciiPattern)
        );
        assert_eq!(
            view.rows_equal_to_folded(unsupported, &rules),
            Err(ContainsError::NonAsciiPattern)
        );
        assert_eq!(
            view.rows_containing_with_scan_folded(unsupported, &rules, index.as_view()),
            Err(ContainsError::NonAsciiPattern)
        );
    }

    #[test]
    fn four_byte_alias_survives_token_boundaries_and_rule_drop() {
        let dict = complete_dictionary(&[]);
        let view = dict.as_view();
        let wide = view.to_wide();
        let rows = ["x𝔸!", "Xa!", "xA!", "x𝔹!", "𝔸!", "x𝔸!!", "!x𝔸!"];
        let mut codes = Vec::new();
        let mut offsets = vec![0u32];
        for row in rows {
            codes.extend(tokenize(row.as_bytes(), view));
            offsets.push(codes.len() as u32);
        }
        let (query, scan) = {
            let rules = FoldingRules::new([(b'A', b'a')], [(b'a', '𝔸')]).unwrap();
            let query = FoldedQuery::new(b"xA!", &rules, view).unwrap();
            let scan =
                ContainsScan::new_sampled_with_case_folding(b"xa!", &rules, view, &codes).unwrap();
            (query, scan)
        };
        for (i, bounds) in offsets.windows(2).enumerate() {
            let row = &codes[bounds[0] as usize..bounds[1] as usize];
            assert_eq!(equals_folded(row, &query, view), matches!(i, 0 | 2));
            assert_eq!(
                starts_with_folded(row, &query, wide.as_view()),
                matches!(i, 0 | 2 | 5)
            );
        }
        let mut found = Vec::new();
        scan.scan(&codes, &offsets, &mut found);
        assert_eq!(found, [0, 2, 5, 6]);
    }

    #[test]
    fn custom_byte_pairs_accept_binary_needles_and_zero() {
        let rules = FoldingRules::new([(0xff, 0), (b'-', b'_')], []).unwrap();
        let col = compress_rows(&[b"\xff-", b"\0_", b"_", b"\0-!", b"xx\xff_"]);
        let view = col.view();
        assert_eq!(view.rows_equal_to_folded(b"\xff_", &rules).unwrap(), [0, 1]);
        assert_eq!(
            view.rows_starting_with_folded(b"\0-", &rules).unwrap(),
            [0, 1, 3]
        );
        let scan =
            ContainsScan::new_sampled_with_case_folding(b"\xff-", &rules, view.dict, view.codes)
                .unwrap();
        let mut found = Vec::new();
        scan.scan(view.codes, view.row_offsets, &mut found);
        assert_eq!(found, [0, 1, 3, 4]);
    }
}
