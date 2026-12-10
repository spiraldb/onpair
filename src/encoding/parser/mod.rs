// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Parsing: a trained dictionary and rows in, a [`Column`] of codes out.
//!
//! [`Parser`] holds the dictionary and a [`ImmutableLpm`] built from it;
//! [`Parser::train`] runs the trainer first. Each row is encoded greedily:
//! every code is the longest token that prefixes the rest of the row. The work
//! is done by:
//! - [`lanes`]: cuts the input into batches, and each batch into lanes of rows
//!   that advance together, on the fastest path the CPU has;
//! - `vector` (x86-64 only): the lanes in AVX-512 or AVX2 registers, on Intel
//!   CPUs whose gathers are fast.

use crate::column::Column;
use crate::core::dictionary::{CompactDictionary, Dictionary};
use crate::core::offset::Offset;
use crate::core::types::Token;
use crate::encoding::config::{Config, Error};
use crate::encoding::lpm::ImmutableLpm;
use crate::encoding::rows::{ArrowRows, Rows, validate_offsets};
use crate::encoding::trainer::{TrainingConfig, train};

mod lanes;
#[cfg(target_arch = "x86_64")]
mod vector;

use lanes::LaneBuffers;

/// Encodes rows with a trained dictionary.
///
/// [`Parser::train`] learns the dictionary from rows, and [`Parser::parse`]
/// encodes rows with it into a [`Column`].
///
/// Each row is encoded greedily and on its own: every code is the longest
/// dictionary token that prefixes the rest of its row. Equality, prefix and
/// substring search over the codes rely on this, see [`search`](crate::search).
#[derive(Debug, Clone)]
pub struct Parser {
    /// The trained dictionary: sorted and read-padded. Columns get a copy of
    /// it, but their codes come from a matcher built from it at training:
    /// replacing it makes the codes refer to the wrong tokens.
    pub dict: CompactDictionary,
    /// Finds the longest token at each position of a row; built from `dict`.
    pub(crate) lpm: ImmutableLpm,
}

impl Parser {
    /// Learn a dictionary from the rows of an Arrow `(bytes, offsets)` pair:
    /// row `i` is `bytes[offsets[i]..offsets[i + 1]]`.
    ///
    /// # Errors
    /// [`Error::InvalidArg`] if `offsets` is empty or its last entry exceeds
    /// `bytes.len()`.
    pub fn train<O: Offset>(bytes: &[u8], offsets: &[O], cfg: Config) -> Result<Self, Error> {
        validate_offsets(bytes, offsets)?;
        Ok(Self::train_unchecked(bytes, offsets, cfg))
    }

    /// Like [`Parser::train`] but skips offset validation. The caller guarantees
    /// `(bytes, offsets)` is a valid Arrow pair (non-empty, monotonic
    /// non-decreasing offsets, last `<= bytes.len()`).
    pub(crate) fn train_unchecked<O: Offset>(bytes: &[u8], offsets: &[O], cfg: Config) -> Self {
        Self::train_rows(&ArrowRows::new(bytes, offsets), cfg)
    }

    /// Like [`Parser::train`], for rows in any [`Rows`] form, such as a slice
    /// of byte strings, rather than one Arrow `(bytes, offsets)` pair.
    pub fn train_rows<R: Rows + ?Sized>(rows: &R, cfg: Config) -> Self {
        let internal_cfg: TrainingConfig = cfg.into();
        Self::new(train(rows, &internal_cfg))
    }

    /// Pair a trained dictionary (sorted, complete and read-padded, as
    /// [`train`] returns it) with the matcher built from it.
    fn new(dict: CompactDictionary) -> Self {
        let lpm = ImmutableLpm::from_dictionary(dict.as_view());
        Self { dict, lpm }
    }

    /// Encode the rows of an Arrow `(bytes, offsets)` pair, which need not be
    /// the rows the parser was trained on. The returned [`Column`] holds a copy
    /// of the dictionary.
    ///
    /// # Errors
    /// [`Error::InvalidArg`] if `offsets` is empty or its last entry exceeds
    /// `bytes.len()`.
    pub fn parse<O: Offset>(&self, bytes: &[u8], offsets: &[O]) -> Result<Column<O>, Error> {
        validate_offsets(bytes, offsets)?;
        Ok(self.parse_unchecked(bytes, offsets))
    }

    /// Like [`Parser::parse`] but skips offset validation; same caller
    /// guarantees as [`Parser::train_unchecked`].
    pub(crate) fn parse_unchecked<O: Offset>(&self, bytes: &[u8], offsets: &[O]) -> Column<O> {
        let mut codes = Vec::new();
        let mut row_offsets = Vec::with_capacity(offsets.len());
        row_offsets.push(O::from_usize(0));
        lanes::parse_arrow(
            &self.lpm,
            bytes,
            offsets,
            &mut LaneBuffers::default(),
            &mut codes,
            &mut row_offsets,
        );
        // `self.dict` is already read-padded, so the cloned column dictionary is
        // too.
        Column {
            dict: self.dict.clone(),
            codes,
            row_offsets,
        }
    }

    /// Clear and encode rows into reusable code and offset buffers.
    /// `O` must be wide enough to address the resulting code stream.
    pub fn parse_rows_into<R: Rows + ?Sized, O: Offset>(
        &self,
        rows: &R,
        codes: &mut Vec<Token>,
        row_offsets: &mut Vec<O>,
    ) {
        let n = rows.num_rows();
        codes.clear();
        row_offsets.clear();
        row_offsets.reserve(n + 1);
        row_offsets.push(O::from_usize(0));

        lanes::parse_rows(
            &self.lpm,
            rows,
            &mut LaneBuffers::default(),
            codes,
            row_offsets,
        );
    }

    /// Encode any [`Rows`] input into a self-contained [`Column`].
    pub fn parse_rows<R: Rows + ?Sized, O: Offset>(&self, rows: &R) -> Column<O> {
        let mut codes = Vec::new();
        let mut row_offsets = Vec::new();
        self.parse_rows_into(rows, &mut codes, &mut row_offsets);
        Column {
            dict: self.dict.clone(),
            codes,
            row_offsets,
        }
    }
}

/// Row offsets of a batch: the caller's Arrow offsets, or `usize` offsets
/// into a batch copy.
pub(crate) trait OffsetLike: Copy {
    fn to_usize(self) -> usize;
}

impl<T: Offset> OffsetLike for T {
    #[inline]
    fn to_usize(self) -> usize {
        Offset::to_usize(self)
    }
}

impl OffsetLike for usize {
    #[inline]
    fn to_usize(self) -> usize {
        self
    }
}

// A trained `Parser` can be shared between threads and parse in parallel. Its
// fields are plain data; this stops compiling if a type moved into it ever
// holds a raw pointer or other non-thread-safe state.
const _: () = {
    const fn shareable<T: Send + Sync>() {}
    shareable::<Parser>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::dictionary::{CompactDictionaryView, Dictionary, DictionaryView};
    use crate::encoding::trainer::{TrainingConfig, train};
    use crate::{DEFAULT_CONFIG, MaxDictBits};

    use crate::test_corpus::{
        Raw, alternating_strings as make_alternating_strings,
        binary_strings as make_binary_strings, homogeneous_strings as make_homogeneous_strings,
        make_raw, mixed_length_strings as make_mixed_length_strings,
        random_ascii_strings as make_random_strings, user_strings as make_user_strings,
    };

    /// A parser trained on `raw` with a fixed threshold of 2.
    fn trained_parser(raw: &Raw, max_dict_bits: u8) -> Parser {
        let cfg = TrainingConfig {
            max_dict_bits,
            ..TrainingConfig::fixed(2)
        };
        Parser::new(train(&ArrowRows::new(&raw.data, &raw.offsets), &cfg))
    }

    /// A parser holding only the 256 single-byte tokens: trained on no rows.
    fn base_parser() -> Parser {
        trained_parser(&make_raw::<&[u8]>(&[]), 16)
    }

    /// Decode the whole flat code stream against `dict`.
    fn decode_all(codes: &[Token], dict: CompactDictionaryView<'_>) -> Vec<u8> {
        let mut out = Vec::new();
        for &c in codes {
            out.extend_from_slice(dict.token(c));
        }
        out
    }

    /// Decode the codes for row `idx` against `dict`.
    fn decode_row(
        codes: &[Token],
        row_offsets: &[u32],
        dict: CompactDictionaryView<'_>,
        idx: usize,
    ) -> Vec<u8> {
        let begin = row_offsets[idx] as usize;
        let end = row_offsets[idx + 1] as usize;
        let mut out = Vec::new();
        for &c in &codes[begin..end] {
            out.extend_from_slice(dict.token(c));
        }
        out
    }

    fn roundtrip_all<S: AsRef<[u8]>>(strings: &[S], max_dict_bits: u8) -> bool {
        if strings.is_empty() {
            return true;
        }
        let raw = make_raw(strings);
        let column = trained_parser(&raw, max_dict_bits)
            .parse(&raw.data, &raw.offsets)
            .unwrap();
        decode_all(&column.codes, column.dict.as_view()) == raw.data
    }

    const WIDTHS: &[u8] = &[9, 10, 11, 12, 13, 14, 15, 16];

    #[test]
    fn zero_strings_produces_no_codes() {
        let column: Column<u32> = base_parser().parse(&[], &[0]).unwrap();
        assert!(column.codes.is_empty());
        assert_eq!(column.row_offsets, vec![0u32]);
    }

    #[test]
    fn single_empty_string_produces_no_codes() {
        let column: Column<u32> = base_parser().parse(&[], &[0, 0]).unwrap();
        assert!(column.codes.is_empty());
        assert_eq!(column.row_offsets, vec![0u32, 0]);
    }

    #[test]
    fn row_offsets_delimit_each_row() {
        let strings: &[&[u8]] = &[b"alpha", b"", b"beta beta", b"gamma"];
        let raw = make_raw(strings);
        let column = base_parser().parse(&raw.data, &raw.offsets).unwrap();
        let (codes, row_offsets) = (&column.codes, &column.row_offsets);

        assert_eq!(row_offsets.len(), strings.len() + 1);
        assert_eq!(row_offsets[0], 0);
        assert_eq!(*row_offsets.last().unwrap() as usize, codes.len());
        for w in row_offsets.windows(2) {
            assert!(w[1] >= w[0], "row_offsets must be monotonic");
        }
        for (i, s) in strings.iter().enumerate() {
            assert_eq!(decode_row(codes, row_offsets, column.dict.as_view(), i), *s);
        }
    }

    #[test]
    fn base_tokens_single_known_string() {
        let raw = make_raw(&["Hello, World!"]);
        let column = base_parser().parse(&raw.data, &raw.offsets).unwrap();
        assert_eq!(
            decode_all(&column.codes, column.dict.as_view()),
            b"Hello, World!"
        );
    }

    #[test]
    fn trained_parser_uses_multi_byte_tokens() {
        let raw = make_raw(&make_homogeneous_strings(50, 40, b'a'));
        let column = trained_parser(&raw, 16)
            .parse(&raw.data, &raw.offsets)
            .unwrap();
        assert!(
            column.codes.len() < raw.data.len(),
            "parser did not use multi-byte tokens"
        );
    }

    #[test]
    fn rows_and_contiguous_input_agree() {
        let corpus: Vec<Vec<u8>> = make_user_strings(200)
            .into_iter()
            .map(String::into_bytes)
            .collect();
        let raw = make_raw(&corpus);
        let rows: Vec<&[u8]> = corpus.iter().map(Vec::as_slice).collect();

        for bits in WIDTHS {
            let cfg = Config {
                max_dict_bits: MaxDictBits::new(*bits).unwrap(),
                ..DEFAULT_CONFIG
            };
            let flat = Parser::train(&raw.data, &raw.offsets, cfg).unwrap();
            let by_rows = Parser::train_rows(rows.as_slice(), cfg);
            assert_eq!(flat.dict.bytes(), by_rows.dict.bytes(), "bits={bits}");

            let a: Column<u32> = flat.parse(&raw.data, &raw.offsets).unwrap();
            let b: Column<u32> = by_rows.parse_rows(rows.as_slice());
            assert_eq!(a.codes, b.codes, "bits={bits}");
            assert_eq!(a.row_offsets, b.row_offsets, "bits={bits}");
        }
    }

    #[test]
    fn nonzero_start_offset_roundtrips() {
        let bytes = b"skipalphabetaunused";
        let offsets = [4u32, 9, 13];
        let column = crate::compress(bytes, &offsets, DEFAULT_CONFIG).unwrap();
        let dict = column.dict.as_view();

        assert_eq!(
            decode_row(&column.codes, &column.row_offsets, dict, 0),
            b"alpha"
        );
        assert_eq!(
            decode_row(&column.codes, &column.row_offsets, dict, 1),
            b"beta"
        );
    }

    #[test]
    fn roundtrip_user_strings() {
        for &bits in WIDTHS {
            assert!(roundtrip_all(&make_user_strings(50), bits));
        }
    }

    #[test]
    fn roundtrip_random_ascii_strings() {
        for &bits in WIDTHS {
            assert!(roundtrip_all(&make_random_strings(60, 50, 1337), bits));
        }
    }

    #[test]
    fn roundtrip_binary_strings_with_nul_bytes() {
        for &bits in WIDTHS {
            assert!(roundtrip_all(&make_binary_strings(40, 30, 777), bits));
        }
    }

    #[test]
    fn roundtrip_homogeneous_strings() {
        for &bits in WIDTHS {
            assert!(roundtrip_all(&make_homogeneous_strings(30, 40, b'a'), bits));
        }
    }

    #[test]
    fn roundtrip_alternating_strings() {
        for &bits in WIDTHS {
            assert!(roundtrip_all(&make_alternating_strings(30, 40), bits));
        }
    }

    #[test]
    fn roundtrip_mixed_length_strings() {
        for &bits in WIDTHS {
            assert!(roundtrip_all(
                &make_mixed_length_strings(80, 100, 31415),
                bits
            ));
        }
    }
}
