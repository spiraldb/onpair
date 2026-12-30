// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Minimum-weight cut of an alignment graph.
//!
//! A cut puts every node on the source side or the sink side and selects the edges
//! that cross from the first to the second. Dinic's max-flow / min-cut algorithm
//! finds the inclusion-minimal source side of a minimum cut for any alignment DAG.
//!
//! Unenumerated alignment edges, whose tokens cannot be in a cover, are assigned
//! infinite capacity so they are never cut.

use std::collections::VecDeque;

use super::graph::Edge;

/// Capacity assigned to uncuttable (`UnenumeratedSet`) edges in the flow solver.
/// Strictly larger than any valid finite cut weight.
pub(crate) const INF_CAP: i64 = i64::MAX / 4;

/// One directed residual arc in [`MinCut`].
#[derive(Clone, Copy, Default)]
struct Arc {
    to: u32,
    rev: u32,
    cap: i64,
}

/// A cut solver for one graph, reusable with different edge weights.
pub(crate) struct MinCut<'a> {
    edges: &'a [Edge<'a>],
    sink: usize,
    /// Flat CSR adjacency: arcs leaving node `u` live in
    /// `arcs[adj_offsets[u]..adj_offsets[u + 1]]`.
    adj_offsets: Vec<u32>,
    arcs: Vec<Arc>,
    /// Flat index into `arcs` of each input edge's forward arc.
    edge_arcs: Vec<u32>,
    level: Vec<i32>,
    iter: Vec<u32>,
    queue: VecDeque<usize>,
    /// Reusable DFS path stack across augmentations and solves.
    path: Vec<(usize, i64)>,
    /// Reusable edge-weight scratch buffer for overflow checks.
    weights: Vec<u64>,
    /// Cut edge indices from the latest solve, in edge order.
    cut: Vec<u32>,
}

impl<'a> MinCut<'a> {
    /// Records the topology of an alignment graph's `edges`, whose sink is `sink`,
    /// and allocates the solve buffers.
    pub(crate) fn new(edges: &'a [Edge<'a>], sink: u16) -> Self {
        let node_count = usize::from(sink) + 1;
        let total_arcs = edges
            .len()
            .checked_mul(2)
            .and_then(|n| u32::try_from(n).ok())
            .expect("alignment graph arc count exceeds u32::MAX");
        let mut deg = vec![0u32; node_count];
        for edge in edges {
            deg[usize::from(edge.from)] += 1;
            deg[usize::from(edge.to)] += 1;
        }
        let mut adj_offsets = Vec::with_capacity(node_count + 1);
        let mut offset = 0u32;
        for d in deg {
            adj_offsets.push(offset);
            offset += d;
        }
        adj_offsets.push(offset);
        debug_assert_eq!(offset, total_arcs);

        let mut cursor = adj_offsets[..node_count].to_vec();
        let mut arcs = vec![Arc::default(); total_arcs as usize];
        let mut edge_arcs = Vec::with_capacity(edges.len());
        for edge in edges {
            let u = usize::from(edge.from);
            let v = usize::from(edge.to);
            let fwd = cursor[u];
            cursor[u] += 1;
            let rev = cursor[v];
            cursor[v] += 1;
            arcs[fwd as usize] = Arc {
                to: v as u32,
                rev,
                cap: 0,
            };
            arcs[rev as usize] = Arc {
                to: u as u32,
                rev: fwd,
                cap: 0,
            };
            edge_arcs.push(fwd);
        }

        Self {
            edges,
            sink: usize::from(sink),
            adj_offsets,
            arcs,
            edge_arcs,
            level: vec![-1; node_count],
            iter: vec![0; node_count],
            queue: VecDeque::with_capacity(node_count),
            path: Vec::new(),
            weights: vec![0; edges.len()],
            cut: Vec::new(),
        }
    }

    /// Returns the cheapest cut as ascending indices into the edges.
    ///
    /// `weight(i)` weighs the edge at index `i`, and is only called for cuttable
    /// edges. If the sum of finite weights would reach [`INF_CAP`], all finite
    /// weights are scaled down uniformly so forbidden edges remain strictly
    /// heavier than any finite cut.
    pub(crate) fn solve(&mut self, weight: impl Fn(usize) -> u64) -> &[u32] {
        let mut total_finite = 0u128;
        let mut cuttable_count = 0u128;
        for (at, edge) in self.edges.iter().enumerate() {
            if edge.cuttable() {
                let w = weight(at);
                self.weights[at] = w;
                total_finite += u128::from(w);
                cuttable_count += 1;
            }
        }
        let mut shift = 0u32;
        while shift < 64 && (total_finite >> shift) + cuttable_count >= INF_CAP as u128 {
            shift += 1;
        }

        // Reset residual capacities for the new weights.
        for (at, edge) in self.edges.iter().enumerate() {
            let fwd = self.edge_arcs[at] as usize;
            let cap = if edge.cuttable() {
                let w = self.weights[at];
                if shift == 0 || w == 0 {
                    w as i64
                } else {
                    ((w >> shift).max(1)) as i64
                }
            } else {
                INF_CAP
            };
            let rev = self.arcs[fwd].rev as usize;
            self.arcs[fwd].cap = cap;
            self.arcs[rev].cap = 0;
        }

        let node_count = self.sink + 1;
        loop {
            self.level.fill(-1);
            self.level[0] = 0;
            self.queue.clear();
            self.queue.push_back(0);
            while let Some(u) = self.queue.pop_front() {
                let next_level = self.level[u] + 1;
                let start = self.adj_offsets[u] as usize;
                let end = self.adj_offsets[u + 1] as usize;
                for arc in &self.arcs[start..end] {
                    let v = arc.to as usize;
                    if arc.cap > 0 && self.level[v] < 0 {
                        self.level[v] = next_level;
                        self.queue.push_back(v);
                    }
                }
            }
            if self.level[self.sink] < 0 {
                break;
            }
            self.iter.copy_from_slice(&self.adj_offsets[..node_count]);
            while self.dfs(0, INF_CAP) > 0 {}
        }

        // Nodes reachable from source in the final residual graph (level >= 0)
        // form the inclusion-minimal source side of the minimum cut.
        self.cut.clear();
        self.cut
            .extend(self.edges.iter().enumerate().filter_map(|(index, edge)| {
                (edge.cuttable()
                    && self.level[usize::from(edge.from)] >= 0
                    && self.level[usize::from(edge.to)] < 0)
                    .then_some(index as u32)
            }));
        &self.cut
    }

    // A path can span the entire pattern. Store each parent and the flow
    // available at that parent on the heap. Its current arc stays in iter.
    fn dfs(&mut self, mut u: usize, mut pushed: i64) -> i64 {
        self.path.clear();
        loop {
            if u == self.sink {
                for &(from, _) in &self.path {
                    let idx = self.iter[from] as usize;
                    let rev = self.arcs[idx].rev as usize;
                    self.arcs[idx].cap -= pushed;
                    self.arcs[rev].cap += pushed;
                }
                return pushed;
            }
            let idx = self.iter[u] as usize;
            if idx == self.adj_offsets[u + 1] as usize {
                let Some((parent, prev)) = self.path.pop() else {
                    return 0;
                };
                u = parent;
                pushed = prev;
                self.iter[u] += 1;
                continue;
            }
            let arc = self.arcs[idx];
            let v = arc.to as usize;
            if arc.cap > 0 && self.level[u] + 1 == self.level[v] {
                self.path.push((u, pushed));
                pushed = pushed.min(arc.cap);
                u = v;
            } else {
                self.iter[u] += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::Token;
    use crate::search::substring::probe::alignment::graph::EdgeKind;

    /// A test edge; `None` makes it unenumerated, and a weight is stored as the token.
    fn edge(from: u16, to: u16, weight: Option<Token>) -> Edge<'static> {
        Edge {
            from,
            to,
            kind: weight.map_or(EdgeKind::UnenumeratedSet, EdgeKind::Single),
        }
    }

    /// The weight `edge` stores.
    fn weight(edge: &Edge<'_>) -> u64 {
        match edge.kind {
            EdgeKind::Single(weight) => u64::from(weight),
            _ => panic!("no weight: {edge:?}"),
        }
    }

    /// Returns cut endpoints in edge order for readable test expectations.
    fn cut_steps(edges: &[Edge<'_>], sink: u16) -> Vec<(u16, u16)> {
        MinCut::new(edges, sink)
            .solve(|at| weight(&edges[at]))
            .iter()
            .map(|&at| (edges[at as usize].from, edges[at as usize].to))
            .collect()
    }

    /// Enumerates all partitions and intersects the optimal source sides.
    /// This checks both optimality and tie-breaking independently of the DP.
    fn exhaustive_cut(
        edges: &[Edge<'_>],
        sink: u16,
        weight: impl Fn(&Edge<'_>) -> u64,
    ) -> Vec<u32> {
        let mut best = u64::MAX;
        let mut common = u64::MAX;
        'partitions: for interior in 0..1u64 << (sink - 1) {
            let side = 1 | (interior << 1);
            let mut cost = 0;
            for edge in edges {
                if side & (1 << edge.from) != 0 && side & (1 << edge.to) == 0 {
                    if !edge.cuttable() {
                        continue 'partitions;
                    }
                    cost += weight(edge);
                }
            }
            if cost < best {
                best = cost;
                common = side;
            } else if cost == best {
                common &= side;
            }
        }
        edges
            .iter()
            .enumerate()
            .filter_map(|(at, edge)| {
                (common & (1 << edge.from) != 0 && common & (1 << edge.to) == 0)
                    .then_some(at as u32)
            })
            .collect()
    }

    /// Four-node alignment forests with absent, forbidden, zero and weighted
    /// edges. Reuse each solver with changing weights, including above u32::MAX.
    #[test]
    fn cuts_agree_with_exhaustive_partitions() {
        const ARCS: [(u16, u16); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        'graphs: for configuration in 0..5usize.pow(ARCS.len() as u32) {
            let mut choices = configuration;
            let mut edges = Vec::new();
            for (from, to) in ARCS {
                let choice = choices % 5;
                choices /= 5;
                if choice == 1 && (from != 0 || to == 3) {
                    continue 'graphs;
                }
                if choice != 0 {
                    edges.push(edge(
                        from,
                        to,
                        [None, Some(0), Some(1), Some(3)][choice - 1],
                    ));
                }
            }
            let mut solver = MinCut::new(&edges, 3);
            for large in [false, true, false] {
                let weight = |edge: &Edge<'_>| {
                    if large {
                        (1u64 << 32) + (u64::from(u32::MAX) - weight(edge))
                    } else {
                        weight(edge)
                    }
                };
                assert_eq!(
                    solver.solve(|at| weight(&edges[at])),
                    exhaustive_cut(&edges, 3, weight),
                    "graph={configuration}, large={large}"
                );
            }
        }
    }

    /// Cuts a shared suffix once for 6 instead of two separate branches for 4 + 4.
    #[test]
    fn shared_suffix_beats_two_local_choices() {
        let edges = [
            edge(0, 1, None),
            edge(0, 2, None),
            edge(1, 3, Some(4)),
            edge(2, 3, Some(4)),
            edge(3, 4, Some(6)),
        ];
        assert_eq!(cut_steps(&edges, 4), vec![(3, 4)]);
    }

    /// Separate paths both need a cut, including a path with a zero-weight edge.
    #[test]
    fn disjoint_paths_are_cut_separately() {
        let edges = [
            edge(0, 1, None),
            edge(1, 4, Some(5)),
            edge(0, 2, None),
            edge(2, 3, Some(9)),
            edge(3, 4, Some(0)),
        ];
        assert_eq!(cut_steps(&edges, 4), vec![(1, 4), (3, 4)]);
    }

    /// Cutting the greedy edge out of a node leaves its range edge to cut as well.
    /// Direct source-to-sink edges are mandatory; unused offsets are harmless.
    #[test]
    fn range_edges_are_charged_alongside_internal_edges() {
        let edges = [
            edge(0, 1, None),
            edge(1, 2, Some(2)),
            edge(1, 4, Some(5)),
            edge(2, 4, Some(3)),
            edge(0, 4, Some(7)),
        ];
        assert_eq!(cut_steps(&edges, 4), vec![(1, 2), (1, 4), (0, 4)]);
    }

    #[test]
    fn parallel_edges_share_a_parent_and_sum_their_weights() {
        let edges = [
            edge(0, 1, Some(5)),
            edge(1, 2, Some(3)),
            edge(1, 2, Some(3)),
            edge(2, 3, Some(8)),
        ];
        let mut solver = MinCut::new(&edges, 3);
        for multiplier in [1, 2, 1] {
            let cost = |e: &Edge<'_>| weight(e) * if e.from == 0 { multiplier } else { 1 };
            assert_eq!(
                solver.solve(|at| cost(&edges[at])),
                exhaustive_cut(&edges, 3, cost)
            );
        }
    }

    /// A long path exercises the iterative solver without growing the call stack.
    #[test]
    fn deep_path_does_not_exhaust_the_stack() {
        // The longest pattern: its sink is the largest `u16` offset.
        let cheapest = u16::MAX / 2;
        let edges: Vec<_> = (0..u16::MAX)
            .map(|v| edge(v, v + 1, Some(if v == cheapest { 3 } else { 7 })))
            .collect();
        assert_eq!(cut_steps(&edges, u16::MAX), vec![(cheapest, cheapest + 1)]);
    }

    /// General DAGs where internal nodes branch (out-degree > 1) use the Dinic
    /// solver and must agree with exhaustive partition search.
    #[test]
    fn general_dag_cuts_agree_with_exhaustive_partitions() {
        let edges = [
            edge(0, 1, None),
            edge(1, 2, Some(2)),
            edge(1, 3, Some(3)),
            edge(2, 3, Some(4)),
            edge(2, 4, Some(5)),
            edge(3, 4, Some(1)),
            edge(0, 4, Some(7)),
        ];
        let mut solver = MinCut::new(&edges, 4);
        let got = solver.solve(|at| weight(&edges[at])).to_vec();
        let want = exhaustive_cut(&edges, 4, weight);
        assert_eq!(got, want);

        // Reuse the same solver with different weights (including zero weights).
        let alt = |edge: &Edge<'_>| match (edge.from, edge.to) {
            (1, 2) => 0,
            (1, 3) => 0,
            _ => weight(edge),
        };
        let got = solver.solve(|at| alt(&edges[at])).to_vec();
        let want = exhaustive_cut(&edges, 4, alt);
        assert_eq!(got, want);
    }

    /// Huge finite weights that sum past `INF_CAP` are scaled down so
    /// unenumerated edges never become cheaper to cut than a finite path.
    #[test]
    fn huge_finite_weights_never_cut_forbidden_edges() {
        let mut edges = vec![edge(0, 1, None)];
        for _ in 0..8 {
            edges.push(edge(1, 2, Some(1)));
        }
        let mut solver = MinCut::new(&edges, 2);
        let cut = solver.solve(|_| (INF_CAP as u64) / 2);
        assert_eq!(cut, &[1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
