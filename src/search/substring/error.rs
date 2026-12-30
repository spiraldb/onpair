// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt;

/// Error returned when a search query cannot be prepared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContainsError {
    /// The pattern or combined alignment graph exceeds the supported limit.
    PatternTooLong {
        /// Expanded pattern length or combined graph positions.
        length: usize,
        /// Maximum supported length or position count.
        max: usize,
    },
    /// The frequency index counts a different number of tokens than the dictionary
    /// has.
    FrequencyIndexMismatch {
        /// Tokens counted by the frequency index.
        index_tokens: usize,
        /// Tokens in the dictionary.
        dict_tokens: usize,
    },
    /// The dictionary cannot tokenize the pattern: no single-byte token was found
    /// for `byte`, a byte of the pattern. Conformant dictionaries, such as trained
    /// ones, have all 256, so the dictionary is incomplete or unsorted.
    MissingByteToken {
        /// The pattern byte without a token.
        byte: u8,
    },
    /// Case-folded modes require ASCII patterns, but a pattern contained
    /// non-ASCII bytes.
    NonAsciiPattern,
}

impl fmt::Display for ContainsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PatternTooLong { length, max } => {
                write!(
                    f,
                    "pattern graph requires {length} positions; this implementation supports at most {max}"
                )
            }
            Self::FrequencyIndexMismatch {
                index_tokens,
                dict_tokens,
            } => write!(
                f,
                "frequency index counts {index_tokens} tokens; the dictionary has {dict_tokens}"
            ),
            Self::MissingByteToken { byte } => {
                write!(
                    f,
                    "found no single-byte token for {byte:#04x}; the dictionary is incomplete or unsorted"
                )
            }
            Self::NonAsciiPattern => {
                write!(f, "Unicode case folding requires ASCII patterns")
            }
        }
    }
}

impl std::error::Error for ContainsError {}
