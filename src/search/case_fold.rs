// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Case-folding semantics and equality/prefix matching over compressed codes.
//!
//! Filter the first token by dictionary range, then stream the row's bytes
//! through the prepared byte classes.

use std::panic::{RefUnwindSafe, UnwindSafe};
use std::sync::Arc;

use super::lookup::prefix_range;
use super::substring::ContainsError;
use crate::core::dictionary::DictionaryView;
use crate::core::types::{Token, TokenRange};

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

/// A needle prepared for [`equals_folded`] or [`starts_with_folded`].
/// Built once per needle and dictionary, then shared across rows and threads.
/// Clones share the prepared needle bytes, so cloning is cheap.
#[derive(Debug, Clone)]
pub struct FoldedQuery {
    needle: Arc<[u8]>,
    case_folding: CaseFolding,
    first_ranges: [TokenRange; 3],
    num_first_ranges: usize,
}

const _: () = {
    const fn shareable<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
    shareable::<FoldedQuery>();
};

impl FoldedQuery {
    /// Prepares `needle` under `case_folding` against `dict`.
    ///
    /// Pass the same dictionary (or an identical dictionary view, such as its
    /// wide counterpart) to [`equals_folded`] and [`starts_with_folded`]:
    /// `FoldedQuery` caches first-token ID ranges from `dict`.
    ///
    /// # Errors
    /// Returns [`ContainsError::NonAsciiPattern`] for non-ASCII needles when
    /// `case_folding` is not [`CaseFolding::Exact`].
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
        let needle: Arc<[u8]> = if case_folding == CaseFolding::Exact {
            Arc::from(needle)
        } else {
            needle.iter().map(|&b| b.to_ascii_lowercase()).collect()
        };
        Ok(Self {
            needle,
            case_folding,
            first_ranges,
            num_first_ranges,
        })
    }

    fn matches<const PREFIX: bool, V: DictionaryView>(&self, codes: &[Token], dict: V) -> bool {
        if self.needle.is_empty() {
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
        match_bytes::<PREFIX, _>(codes, &self.needle, self.case_folding, dict)
    }
}

/// Whether the row encoded by `codes` equals the prepared needle.
///
/// A code outside `dict` never matches.
///
/// # Precondition
/// `dict` has the same token mapping as the dictionary used to construct
/// `query`.
#[inline]
pub fn equals_folded<V: DictionaryView>(codes: &[Token], query: &FoldedQuery, dict: V) -> bool {
    query.matches::<false, _>(codes, dict)
}

/// Whether the row encoded by `codes` starts with the prepared needle.
///
/// A code outside `dict` encountered while matching the prefix returns `false`;
/// once the prefix is satisfied, trailing codes are not inspected.
///
/// # Precondition
/// `dict` has the same token mapping as the dictionary used to construct
/// `query`.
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
fn match_bytes<const PREFIX: bool, V: DictionaryView>(
    codes: &[Token],
    mut needle: &[u8],
    case_folding: CaseFolding,
    dict: V,
) -> bool {
    let mut pending: &[u8] = &[];
    for &code in codes {
        if usize::from(code) >= dict.num_tokens() {
            return false;
        }
        for &byte in dict.token(code) {
            if pending.is_empty() {
                let Some((&expected, rest)) = needle.split_first() else {
                    return false;
                };
                needle = rest;
                let class = case_folding.class(expected);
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
            if PREFIX && needle.is_empty() && pending.is_empty() {
                return true;
            }
        }
    }
    needle.is_empty() && pending.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::dictionary::Dictionary;
    use crate::test_corpus::{complete_dictionary, compress_rows, decode_row};

    fn fold_unicode(bytes: &[u8], mode: CaseFolding) -> Vec<u8> {
        if mode == CaseFolding::Exact {
            return bytes.to_vec();
        }
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            if mode == CaseFolding::UnicodeSimple
                && i + 1 < bytes.len()
                && bytes[i] == 0xC5
                && bytes[i + 1] == 0xBF
            {
                out.push(b's');
                i += 2;
            } else if mode == CaseFolding::UnicodeSimpleLower
                && i + 1 < bytes.len()
                && bytes[i] == 0xC4
                && bytes[i + 1] == 0xB0
            {
                out.push(b'i');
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
    fn ascii_rows_equals_and_starts_with_match_oracle() {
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

        for mode in [
            CaseFolding::Exact,
            CaseFolding::UnicodeSimple,
            CaseFolding::UnicodeSimpleLower,
        ] {
            for &needle in &[
                b"".as_slice(),
                b"example",
                b"EXAMPLE",
                b"https://www.example.com/",
                b"http://",
                b"h",
                b"missing",
            ] {
                let want_eq: Vec<usize> = (0..view.num_rows())
                    .filter(|&k| {
                        let row = decode_row(view, k);
                        if mode == CaseFolding::Exact {
                            row == needle
                        } else {
                            row.eq_ignore_ascii_case(needle)
                        }
                    })
                    .collect();
                let want_pre: Vec<usize> = (0..view.num_rows())
                    .filter(|&k| {
                        let row = decode_row(view, k);
                        row.len() >= needle.len()
                            && if mode == CaseFolding::Exact {
                                &row[..needle.len()] == needle
                            } else {
                                row[..needle.len()].eq_ignore_ascii_case(needle)
                            }
                    })
                    .collect();

                let q_compact = FoldedQuery::new(needle, mode, view.dict).unwrap();
                let q_wide = FoldedQuery::new(needle, mode, wide.as_view()).unwrap();

                let got_eq_compact: Vec<usize> = (0..view.num_rows())
                    .filter(|&k| equals_folded(view.row_codes(k), &q_compact, view.dict))
                    .collect();
                let got_eq_wide: Vec<usize> = (0..view.num_rows())
                    .filter(|&k| equals_folded(view.row_codes(k), &q_wide, wide.as_view()))
                    .collect();
                assert_eq!(
                    got_eq_compact, want_eq,
                    "equals compact {mode:?} {needle:?}"
                );
                assert_eq!(got_eq_wide, want_eq, "equals wide {mode:?} {needle:?}");

                let got_pre_compact: Vec<usize> = (0..view.num_rows())
                    .filter(|&k| starts_with_folded(view.row_codes(k), &q_compact, view.dict))
                    .collect();
                let got_pre_wide: Vec<usize> = (0..view.num_rows())
                    .filter(|&k| starts_with_folded(view.row_codes(k), &q_wide, wide.as_view()))
                    .collect();
                assert_eq!(
                    got_pre_compact, want_pre,
                    "starts_with compact {mode:?} {needle:?}"
                );
                assert_eq!(
                    got_pre_wide, want_pre,
                    "starts_with wide {mode:?} {needle:?}"
                );
            }
        }
    }

    #[test]
    fn unicode_modes_handle_aliases_across_token_boundaries() {
        let dict = complete_dictionary(&[
            b"rollbac\xE2",
            b"\x84\xAAed",
            b"statu\xC5",
            b"\xBF!",
            b"\xC4",
            b"\xB0nd",
            b"sk\xC4",
            b"rollbac",
            b"statu",
            b"extra",
        ]);
        let view = dict.as_view();
        let wide = view.to_wide();

        let rows: Vec<&[u8]> = vec![
            "rollbac\u{212A}".as_bytes(),
            "rollbac\u{212A}ed".as_bytes(),
            "\u{212A}elvin".as_bytes(),
            "\u{017F}tatus".as_bytes(),
            "statu\u{017F}".as_bytes(),
            "statu\u{017F}!".as_bytes(),
            "\u{0130}ndex".as_bytes(),
            "sk\u{0130}".as_bytes(),
            "\u{017F}\u{212A}\u{0130}".as_bytes(),
            "normal".as_bytes(),
            // Non-folding UTF-8 sequences sharing leading bytes 0xC4 / 0xC5 / 0xE2 0x84.
            "statu\u{0161}".as_bytes(),
            "rollbac\u{2122}".as_bytes(),
            "\u{0131}ndex".as_bytes(),
            // Truncated UTF-8 alias prefixes.
            b"statu\xC5",
            b"rollbac\xE2",
            b"rollbac\xE2\x84",
            b"\xC4",
            b"sk\xC4",
        ];

        // Test both single-byte splits and greedy multi-byte splits that cut inside aliases.
        let byte_codes: Vec<Vec<Token>> = rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&b| prefix_range(view, &[b]).begin)
                    .collect()
            })
            .collect();
        let greedy_codes: Vec<Vec<Token>> = rows
            .iter()
            .map(|row| crate::search::tokenize(row, view))
            .collect();

        for mode in [CaseFolding::UnicodeSimple, CaseFolding::UnicodeSimpleLower] {
            for &needle in &[
                b"rollback".as_slice(),
                b"kelvin",
                b"status",
                b"index",
                b"ski",
                b"s",
                b"k",
                b"i",
            ] {
                let folded_needle = needle.to_ascii_lowercase();
                let q_compact = FoldedQuery::new(needle, mode, view).unwrap();
                let q_wide = FoldedQuery::new(needle, mode, wide.as_view()).unwrap();

                for (encoding, encoded_rows) in [("byte", &byte_codes), ("greedy", &greedy_codes)] {
                    for (i, (row, codes)) in rows.iter().zip(encoded_rows).enumerate() {
                        let folded_row = fold_unicode(row, mode);
                        let want_eq = folded_row == folded_needle;
                        let want_pre = folded_row.starts_with(&folded_needle);
                        assert_eq!(
                            equals_folded(codes, &q_compact, view),
                            want_eq,
                            "equals compact {encoding} {mode:?} row {i} needle {needle:?}"
                        );
                        assert_eq!(
                            equals_folded(codes, &q_wide, wide.as_view()),
                            want_eq,
                            "equals wide {encoding} {mode:?} row {i} needle {needle:?}"
                        );
                        assert_eq!(
                            starts_with_folded(codes, &q_compact, view),
                            want_pre,
                            "starts_with compact {encoding} {mode:?} row {i} needle {needle:?}"
                        );
                        assert_eq!(
                            starts_with_folded(codes, &q_wide, wide.as_view()),
                            want_pre,
                            "starts_with wide {encoding} {mode:?} row {i} needle {needle:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn unicode_modes_reject_non_ascii_needle() {
        let col = compress_rows(&[b"caf\xC3\xA9"]);
        for mode in [CaseFolding::UnicodeSimple, CaseFolding::UnicodeSimpleLower] {
            let err = FoldedQuery::new("café".as_bytes(), mode, col.view().dict).unwrap_err();
            assert_eq!(err, ContainsError::NonAsciiPattern);
        }
        assert!(FoldedQuery::new("café".as_bytes(), CaseFolding::Exact, col.view().dict).is_ok());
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

        // A completed prefix returns immediately without inspecting trailing codes.
        let short_q = FoldedQuery::new(b"a", CaseFolding::UnicodeSimple, view.dict).unwrap();
        assert!(!equals_folded(&bad_second, &short_q, view.dict));
        assert!(starts_with_folded(&bad_second, &short_q, view.dict));
    }
}
