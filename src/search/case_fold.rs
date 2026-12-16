// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Case-folding semantics and equality/prefix matching over compressed codes.
//!
//! Filter the first token by dictionary range, then stream the row's bytes
//! through the prepared byte classes.

use std::panic::{RefUnwindSafe, UnwindSafe};

use super::lookup::prefix_range;
use super::substring::ContainsError;
use crate::core::dictionary::DictionaryView;
use crate::core::types::{Token, TokenRange};

/// Case-folding semantics for literal equality, prefix, and substring search.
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

/// A needle prepared for [`equals_folded`] or [`starts_with_folded`].
/// Built once per needle and dictionary, then shared across rows and threads.
#[derive(Debug, Clone)]
pub struct FoldedQuery {
    classes: Vec<ByteClass>,
    first_ranges: [TokenRange; 3],
    num_first_ranges: usize,
}

const _: () = {
    const fn shareable<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
    shareable::<FoldedQuery>();
};

impl FoldedQuery {
    /// Prepares `needle` under `case_folding`.
    ///
    /// # Errors
    /// Returns [`ContainsError::NonAsciiPattern`] for non-ASCII needles under
    /// [`CaseFolding::UnicodeSimple`].
    ///
    /// # Precondition
    /// `dict` is conformant (sorted, unique and complete), as guaranteed by
    /// [`Parser::train`](crate::Parser::train) and
    /// [`CompactDictionary::validate`](crate::CompactDictionary::validate).
    pub fn new<V: DictionaryView>(
        needle: &[u8],
        case_folding: CaseFolding,
        dict: V,
    ) -> Result<Self, ContainsError> {
        case_folding.validate_pattern(needle)?;
        let mut first_ranges = [TokenRange::EMPTY; 3];
        let mut num_first_ranges = 0;
        if let Some(&byte) = needle.first() {
            let first = case_folding.class(byte);
            let mut push = |byte| {
                let range = prefix_range(dict, &[byte]);
                if !range.is_empty() {
                    first_ranges[num_first_ranges] = range;
                    num_first_ranges += 1;
                }
            };
            push(first.key);
            if first.other != first.key {
                push(first.other);
            }
            if let Some(&lead) = first.alias.first() {
                push(lead);
            }
        }
        let classes = needle.iter().map(|&b| case_folding.class(b)).collect();
        Ok(Self {
            classes,
            first_ranges,
            num_first_ranges,
        })
    }

    fn matches<const PREFIX: bool, V: DictionaryView>(&self, codes: &[Token], dict: V) -> bool {
        if self.classes.is_empty() {
            return PREFIX || codes.is_empty();
        }
        let Some(&first) = codes.first() else {
            return false;
        };
        if !self.first_ranges[..self.num_first_ranges]
            .iter()
            .any(|range| range.contains(first))
        {
            return false;
        }
        match_classes::<PREFIX, _>(codes, &self.classes, dict)
    }
}

/// Whether the row encoded by `codes` equals the prepared needle.
/// A code outside `dict` never matches.
#[inline]
pub fn equals_folded<V: DictionaryView>(codes: &[Token], query: &FoldedQuery, dict: V) -> bool {
    query.matches::<false, _>(codes, dict)
}

/// Whether the row encoded by `codes` starts with the prepared needle.
/// A code outside `dict` never matches.
#[inline]
pub fn starts_with_folded<V: DictionaryView>(
    codes: &[Token],
    query: &FoldedQuery,
    dict: V,
) -> bool {
    query.matches::<true, _>(codes, dict)
}

/// A UTF-8 alias may span several tokens. Its remaining bytes must match
/// literally, even if a byte is itself a member of some other class.
fn match_classes<const PREFIX: bool, V: DictionaryView>(
    codes: &[Token],
    mut classes: &[ByteClass],
    dict: V,
) -> bool {
    let mut pending: &[u8] = &[];
    for &code in codes {
        if usize::from(code) >= dict.num_tokens() {
            return false;
        }
        for &byte in dict.token(code) {
            if pending.is_empty() {
                let Some((class, rest)) = classes.split_first() else {
                    return false;
                };
                classes = rest;
                if byte != class.key && byte != class.other {
                    pending = class.alias;
                    if pending.is_empty() {
                        return false;
                    }
                }
            }
            if let Some((&expected, rest)) = pending.split_first() {
                if byte != expected {
                    return false;
                }
                pending = rest;
            }
            if PREFIX && classes.is_empty() && pending.is_empty() {
                return true;
            }
        }
    }
    classes.is_empty() && pending.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::dictionary::Dictionary;
    use crate::test_corpus::{complete_dictionary, compress_rows, decode_row};

    /// Reference Unicode simple case folding for ASCII needles against UTF-8 haystacks:
    /// maps U+017F (`ſ`) to `'s'` and U+212A (`K`) to `'k'`, and ASCII letters to lowercase.
    fn fold_unicode_simple(bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            if i + 1 < bytes.len() && bytes[i] == 0xC5 && bytes[i + 1] == 0xBF {
                out.push(b's');
                i += 2;
            } else if i + 2 < bytes.len()
                && bytes[i] == 0xE2
                && bytes[i + 1] == 0x84
                && bytes[i + 2] == 0xAA
            {
                out.push(b'k');
                i += 3;
            } else {
                out.push(bytes[i].to_ascii_lowercase());
                i += 1;
            }
        }
        out
    }

    #[test]
    fn ascii_equals_and_starts_with_match_oracle() {
        let rows: &[&[u8]] = &[
            b"https://www.EXAMPLE.com/Users/1",
            b"HTTP://example.org",
            b"Example",
            b"EXAMPLE",
            b"exAmPlE!",
            b"",
            b"caf\xC3\xA9",
        ];
        let col = compress_rows(rows);
        let view = col.view();
        let wide = view.dict.to_wide();

        for &needle in &[
            b"".as_slice(),
            b"example",
            b"EXAMPLE",
            b"https://www.example.com/",
            b"http://",
            b"h",
            b"missing",
            b"caf\xC3\xA9",
        ] {
            let want_eq: Vec<usize> = (0..view.num_rows())
                .filter(|&k| decode_row(view, k).eq_ignore_ascii_case(needle))
                .collect();
            let want_pre: Vec<usize> = (0..view.num_rows())
                .filter(|&k| {
                    let row = decode_row(view, k);
                    row.len() >= needle.len() && row[..needle.len()].eq_ignore_ascii_case(needle)
                })
                .collect();

            let q_compact = FoldedQuery::new(needle, CaseFolding::Ascii, view.dict).unwrap();
            let q_wide = FoldedQuery::new(needle, CaseFolding::Ascii, wide.as_view()).unwrap();

            let got_eq_compact: Vec<usize> = (0..view.num_rows())
                .filter(|&k| equals_folded(view.row_codes(k), &q_compact, view.dict))
                .collect();
            let got_eq_wide: Vec<usize> = (0..view.num_rows())
                .filter(|&k| equals_folded(view.row_codes(k), &q_wide, wide.as_view()))
                .collect();
            assert_eq!(got_eq_compact, want_eq, "equals compact {needle:?}");
            assert_eq!(got_eq_wide, want_eq, "equals wide {needle:?}");

            let got_pre_compact: Vec<usize> = (0..view.num_rows())
                .filter(|&k| starts_with_folded(view.row_codes(k), &q_compact, view.dict))
                .collect();
            let got_pre_wide: Vec<usize> = (0..view.num_rows())
                .filter(|&k| starts_with_folded(view.row_codes(k), &q_wide, wide.as_view()))
                .collect();
            assert_eq!(got_pre_compact, want_pre, "starts_with compact {needle:?}");
            assert_eq!(got_pre_wide, want_pre, "starts_with wide {needle:?}");
        }
    }

    #[test]
    fn unicode_simple_handles_long_s_and_kelvin_across_token_boundaries() {
        // Complete dictionary with multi-byte tokens that do NOT contain the full
        // UTF-8 sequences, forcing `C5 | BF` and `E2 | 84 | AA` across token boundaries.
        let dict = complete_dictionary(&[b"rollbac", b"statu", b"extra"]);
        let view = dict.as_view();

        let rows: Vec<&[u8]> = vec![
            "rollbac\u{212A}".as_bytes(),
            "rollbac\u{212A}ed".as_bytes(),
            "\u{212A}elvin".as_bytes(),
            "\u{017F}tatus".as_bytes(),
            "statu\u{017F}".as_bytes(),
            "statu\u{017F}!".as_bytes(),
            "\u{017F}\u{212A}".as_bytes(),
            "normal".as_bytes(),
            // Non-folding UTF-8 sequences sharing leading bytes 0xC5 / 0xE2 0x84.
            "statu\u{0161}".as_bytes(),
            "rollbac\u{2122}".as_bytes(),
        ];

        // Force single-byte splits so UTF-8 codepoints straddle token boundaries.
        let byte_codes: Vec<Vec<Token>> = rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&b| {
                        let range = prefix_range(view, &[b]);
                        range.begin
                    })
                    .collect()
            })
            .collect();

        for &needle in &[
            b"rollback".as_slice(),
            b"kelvin",
            b"status",
            b"sk",
            b"s",
            b"k",
        ] {
            let folded_needle = needle.to_ascii_lowercase();
            let q = FoldedQuery::new(needle, CaseFolding::UnicodeSimple, view).unwrap();

            for (i, (row, codes)) in rows.iter().zip(&byte_codes).enumerate() {
                let folded_row = fold_unicode_simple(row);
                assert_eq!(
                    equals_folded(codes, &q, view),
                    folded_row == folded_needle,
                    "equals row {i} needle {needle:?}"
                );
                assert_eq!(
                    starts_with_folded(codes, &q, view),
                    folded_row.starts_with(&folded_needle),
                    "starts_with row {i} needle {needle:?}"
                );
            }
        }
    }

    #[test]
    fn unicode_simple_rejects_non_ascii_needle() {
        let col = compress_rows(&[b"caf\xC3\xA9"]);
        let err = FoldedQuery::new(
            "café".as_bytes(),
            CaseFolding::UnicodeSimple,
            col.view().dict,
        )
        .unwrap_err();
        assert_eq!(err, ContainsError::NonAsciiPattern);
    }

    #[test]
    fn out_of_range_code_never_matches_or_panics() {
        let col = compress_rows(&[b"alpha"]);
        let view = col.view();
        let q = FoldedQuery::new(b"alpha", CaseFolding::UnicodeSimple, view.dict).unwrap();
        let bad_first = [Token::MAX];
        assert!(!equals_folded(&bad_first, &q, view.dict));
        assert!(!starts_with_folded(&bad_first, &q, view.dict));
        let a_tok = prefix_range(view.dict, b"a").begin;
        let bad_second = [a_tok, Token::MAX];
        assert!(!equals_folded(&bad_second, &q, view.dict));
        assert!(!starts_with_folded(&bad_second, &q, view.dict));
    }
}
