// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Token edges for planning and the corresponding walks for hit verification.

mod branching;
pub(super) mod graph;
pub(super) mod mincut;
pub(super) mod starts;

use crate::core::dictionary::CompactDictionaryView;
use crate::search::CaseFolding;
use crate::search::substring::ContainsError;
use branching::BranchingGraph;
pub(super) use branching::ByteWalk;
use graph::{AlignmentGraph, Edge};

/// Exact patterns have a single greedy continuation at each offset. Other
/// spellings can change token boundaries, but expose the same planning edges.
pub(super) enum Graph<'a> {
    Exact(AlignmentGraph, &'a [u8]),
    Branching(BranchingGraph),
}

impl<'a> Graph<'a> {
    pub(super) fn new(
        dict: CompactDictionaryView<'_>,
        pattern: &'a [u8],
        folding: CaseFolding,
    ) -> Result<Self, ContainsError> {
        if folding == CaseFolding::Exact {
            Ok(Self::Exact(AlignmentGraph::new(dict, pattern)?, pattern))
        } else {
            Ok(Self::Branching(BranchingGraph::new(
                dict,
                &[pattern],
                folding,
            )?))
        }
    }

    /// Sort by folded bytes so a prefix precedes all the alternatives it covers.
    pub(super) fn new_any(
        dict: CompactDictionaryView<'_>,
        mut patterns: Vec<&'a [u8]>,
        folding: CaseFolding,
    ) -> Result<Self, ContainsError> {
        let key = |&byte: &u8| folding.class(byte).key;
        patterns.sort_unstable_by(|a, b| a.iter().map(key).cmp(b.iter().map(key)));
        patterns.dedup_by(|pat, prefix| {
            pat.get(..prefix.len())
                .is_some_and(|start| start.iter().map(key).eq(prefix.iter().map(key)))
        });
        if let [pattern] = patterns.as_slice() {
            return Self::new(dict, pattern, folding);
        }
        Ok(Self::Branching(BranchingGraph::new(
            dict, &patterns, folding,
        )?))
    }

    pub(super) fn sink(&self) -> u16 {
        match self {
            Self::Exact(g, _) => g.sink(),
            Self::Branching(g) => g.walk.sink,
        }
    }

    pub(super) fn edges(&self) -> Vec<Edge<'_>> {
        match self {
            Self::Exact(g, _) => g.edges().collect(),
            Self::Branching(g) => g.edges().collect(),
        }
    }
}
