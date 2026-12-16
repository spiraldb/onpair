// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! The alignment graph of a pattern, and its minimum cut.
//!
//! `graph` builds the alignment DAG over the pattern's byte spellings.
//! `mincut` finds the cheapest cut for given edge weights, whose edges become
//! the cover, a `ProbeCover`.

pub(super) mod graph;
pub(super) mod mincut;
