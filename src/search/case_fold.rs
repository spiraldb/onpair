// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Case-folding modes and compressed-domain case-insensitive equality and prefix
//! search.
//!
//! Unlike case-sensitive equality and prefix queries, an ASCII case-insensitive
//! needle can have up to `2^n` distinct capitalizations and therefore no single
//! canonical tokenization. Instead, [`FoldedQuery`] precomputes the at most three
//! contiguous [`TokenRange`]s of dictionary tokens that can start a matching row
//! (the lowercase byte, the uppercase byte, and — under
//! [`CaseFolding::UnicodeSimple`] — the leading UTF-8 byte of `ſ` or `K`),
//! rejecting most non-matching rows in a couple of integer comparisons without
//! reading the dictionary. Rows that pass that filter are verified lazily token
//! by token without allocating or decoding into a scratch buffer, including when
//! `ſ` (`C5 BF`) or `K` (`E2 84 AA`) spans a token boundary.

use std::panic::{RefUnwindSafe, UnwindSafe};

use super::lookup::prefix_range;
use super::substring::ContainsError;
use crate::core::dictionary::DictionaryView;
use crate::core::types::{Token, TokenRange};

/// How pattern bytes are matched against row bytes during compressed search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaseFolding {
    /// Exact byte-for-byte matching.
    #[default]
    Exact,
    /// ASCII case-insensitive matching (`'A'..='Z'` matches `'a'..='z'`).
    /// Non-ASCII bytes are matched literally.
    Ascii,
    /// Unicode simple case-folding for ASCII patterns: ASCII case-insensitive
    /// matching plus U+017F (`ſ`, UTF-8 `C5 BF`) matching `'s'`/`'S'` and
    /// U+212A (`K`, UTF-8 `E2 84 AA`) matching `'k'`/`'K'`.
    ///
    /// For ASCII patterns over valid UTF-8 rows, this matches the exact
    /// semantics of Unicode simple case-insensitive regular expressions and
    /// SQL `ILIKE`. Patterns containing non-ASCII bytes are rejected with
    /// [`ContainsError::NonAsciiPattern`].
    UnicodeSimple,
}

/// Internal matching mode after normalizing [`CaseFolding`] against the needle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FoldMode {
    Exact,
    Ascii,
    UnicodeSimple,
}

/// A needle prepared for case-folded equality ([`equals_folded`]) or prefix
/// ([`starts_with_folded`]) search against a sorted dictionary.
///
/// Built once per needle and dictionary, then shared across rows and threads.
#[derive(Debug, Clone)]
pub struct FoldedQuery {
    /// Needle bytes (lowercased when `mode` is not [`FoldMode::Exact`]).
    needle: Vec<u8>,
    mode: FoldMode,
    /// Contiguous dictionary token ranges that can begin a matching row.
    first_ranges: [TokenRange; 3],
    num_first_ranges: u8,
}

const _: () = {
    const fn shareable<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
    shareable::<FoldedQuery>();
};

impl FoldedQuery {
    /// Prepares `needle` for equality or prefix matching under `case_folding`
    /// against the sorted dictionary `dict`.
    ///
    /// # Errors
    /// Returns [`ContainsError::NonAsciiPattern`] if `case_folding` is
    /// [`CaseFolding::UnicodeSimple`] and `needle` contains any non-ASCII byte.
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
        if case_folding == CaseFolding::UnicodeSimple && !needle.is_ascii() {
            return Err(ContainsError::NonAsciiPattern);
        }

        let (normalized, mode) = match case_folding {
            CaseFolding::Exact => (needle.to_vec(), FoldMode::Exact),
            CaseFolding::Ascii => (
                needle.iter().map(u8::to_ascii_lowercase).collect(),
                FoldMode::Ascii,
            ),
            CaseFolding::UnicodeSimple => {
                let lower: Vec<u8> = needle.iter().map(u8::to_ascii_lowercase).collect();
                let needs_unicode = lower.iter().any(|&b| b == b's' || b == b'k');
                let mode = if needs_unicode {
                    FoldMode::UnicodeSimple
                } else {
                    FoldMode::Ascii
                };
                (lower, mode)
            }
        };

        let mut first_ranges = [TokenRange::EMPTY; 3];
        let mut num_first_ranges = 0u8;

        if let Some(&first) = normalized.first() {
            let mut push_byte = |byte: u8| {
                let range = prefix_range(dict, &[byte]);
                if !range.is_empty() {
                    first_ranges[num_first_ranges as usize] = range;
                    num_first_ranges += 1;
                }
            };
            match mode {
                FoldMode::Exact => push_byte(first),
                FoldMode::Ascii => {
                    push_byte(first);
                    let upper = first.to_ascii_uppercase();
                    if upper != first {
                        push_byte(upper);
                    }
                }
                FoldMode::UnicodeSimple => {
                    push_byte(first);
                    let upper = first.to_ascii_uppercase();
                    if upper != first {
                        push_byte(upper);
                    }
                    if first == b's' {
                        push_byte(0xC5);
                    } else if first == b'k' {
                        push_byte(0xE2);
                    }
                }
            }
        }

        Ok(Self {
            needle: normalized,
            mode,
            first_ranges,
            num_first_ranges,
        })
    }

    #[inline]
    fn matches_first(&self, code: Token) -> bool {
        let ranges = &self.first_ranges[..usize::from(self.num_first_ranges)];
        ranges.iter().any(|range| range.contains(code))
    }
}

/// Whether the row encoded by `codes` equals `query` under its [`CaseFolding`].
///
/// A code outside `dict` never matches.
#[inline]
pub fn equals_folded<V: DictionaryView>(codes: &[Token], query: &FoldedQuery, dict: V) -> bool {
    if query.needle.is_empty() {
        return codes.is_empty();
    }
    let Some(&first) = codes.first() else {
        return false;
    };
    if !query.matches_first(first) {
        return false;
    }
    match_row::<false, V>(codes, query, dict)
}

/// Whether the row encoded by `codes` starts with `query` under its
/// [`CaseFolding`].
///
/// A code outside `dict` never matches.
#[inline]
pub fn starts_with_folded<V: DictionaryView>(
    codes: &[Token],
    query: &FoldedQuery,
    dict: V,
) -> bool {
    if query.needle.is_empty() {
        return true;
    }
    let Some(&first) = codes.first() else {
        return false;
    };
    if !query.matches_first(first) {
        return false;
    }
    match_row::<true, V>(codes, query, dict)
}

/// Streams `codes` against `query.needle`, matching either the whole row
/// (`IS_PREFIX == false`) or a prefix of it (`IS_PREFIX == true`).
fn match_row<const IS_PREFIX: bool, V: DictionaryView>(
    codes: &[Token],
    query: &FoldedQuery,
    dict: V,
) -> bool {
    let needle = query.needle.as_slice();
    let num_tokens = dict.num_tokens();

    match query.mode {
        FoldMode::Exact => {
            let mut pos = 0usize;
            for &code in codes {
                if usize::from(code) >= num_tokens {
                    return false;
                }
                let tok = dict.token(code);
                if IS_PREFIX {
                    let cmp = tok.len().min(needle.len() - pos);
                    if tok[..cmp] != needle[pos..pos + cmp] {
                        return false;
                    }
                    pos += cmp;
                    if pos == needle.len() {
                        return true;
                    }
                } else {
                    let end = pos + tok.len();
                    if end > needle.len() || tok != &needle[pos..end] {
                        return false;
                    }
                    pos = end;
                }
            }
            pos == needle.len()
        }
        FoldMode::Ascii => {
            let mut pos = 0usize;
            for &code in codes {
                if usize::from(code) >= num_tokens {
                    return false;
                }
                let tok = dict.token(code);
                if IS_PREFIX {
                    let cmp = tok.len().min(needle.len() - pos);
                    if !tok[..cmp].eq_ignore_ascii_case(&needle[pos..pos + cmp]) {
                        return false;
                    }
                    pos += cmp;
                    if pos == needle.len() {
                        return true;
                    }
                } else {
                    let end = pos + tok.len();
                    if end > needle.len() || !tok.eq_ignore_ascii_case(&needle[pos..end]) {
                        return false;
                    }
                    pos = end;
                }
            }
            pos == needle.len()
        }
        FoldMode::UnicodeSimple => {
            #[derive(Clone, Copy, PartialEq, Eq)]
            enum Pending {
                None,
                ExpectBf,
                Expect84,
                ExpectAa,
            }

            let mut pos = 0usize;
            let mut pending = Pending::None;
            for &code in codes {
                if usize::from(code) >= num_tokens {
                    return false;
                }
                let tok = dict.token(code);
                for &b in tok {
                    match pending {
                        Pending::None => {
                            if pos == needle.len() {
                                // Only reachable when `IS_PREFIX == false`.
                                return false;
                            }
                            let expected = needle[pos];
                            if b.to_ascii_lowercase() == expected {
                                pos += 1;
                                if IS_PREFIX && pos == needle.len() {
                                    return true;
                                }
                            } else if b == 0xC5 && expected == b's' {
                                pending = Pending::ExpectBf;
                            } else if b == 0xE2 && expected == b'k' {
                                pending = Pending::Expect84;
                            } else {
                                return false;
                            }
                        }
                        Pending::ExpectBf => {
                            if b != 0xBF {
                                return false;
                            }
                            pending = Pending::None;
                            pos += 1;
                            if IS_PREFIX && pos == needle.len() {
                                return true;
                            }
                        }
                        Pending::Expect84 => {
                            if b != 0x84 {
                                return false;
                            }
                            pending = Pending::ExpectAa;
                        }
                        Pending::ExpectAa => {
                            if b != 0xAA {
                                return false;
                            }
                            pending = Pending::None;
                            pos += 1;
                            if IS_PREFIX && pos == needle.len() {
                                return true;
                            }
                        }
                    }
                }
            }
            pending == Pending::None && pos == needle.len()
        }
    }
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
