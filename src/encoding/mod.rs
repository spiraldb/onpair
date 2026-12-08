// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compression of a column of byte strings, the rows. Encoding learns a
//! dictionary of frequent substrings, the tokens, then writes each row as the
//! sequence of token ids, the codes, that spells it.
//!
//! [`Parser`](parser::Parser) is the entry point: `Parser::train` learns the
//! dictionary and `Parser::parse` encodes rows with it.
//!
//! - [`trainer`] decides which tokens the dictionary holds. Starting from the
//!   256 single bytes, it scans a sample of the rows and adds each adjacent
//!   pair of tokens that occurs often enough as a new token, up to the
//!   capacity the config sets. It returns the tokens sorted, so a token's id
//!   is its rank, and knows nothing of parsing.
//! - [`parser`] turns rows into codes with a fixed dictionary. Each code is
//!   the longest token that prefixes the rest of the row, so a row's codes
//!   always spell it. It decides how rows are batched and which CPU path runs
//!   them; the codes do not depend on that choice.
//! - [`lpm`] answers the question both phases ask at every step: which is the
//!   longest token that starts here? Training needs a matcher it can add
//!   tokens to, parsing one that is fast on a fixed dictionary, so there are
//!   two.
//! - [`config`] holds the public settings and errors, [`rows`] the input rows
//!   and their checks.

pub(crate) mod config;
mod lpm;
pub(crate) mod parser;
pub(crate) mod rows;
mod trainer;
