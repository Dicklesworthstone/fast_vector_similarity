//! Threshold graph components without retaining the complete corpus or graph.

use super::{allocation, PairwiseFileEdges};
use std::collections::HashMap;
use std::io;
use std::path::Path;

const EDGE_CHUNK_SIZE: usize = 4096;

struct Node {
    parent: usize,
    size: usize,
    minimum: usize,
}

#[derive(Default)]
struct Components {
    positions: HashMap<usize, usize>,
    nodes: Vec<Node>,
    count: usize,
}

fn root(nodes: &mut [Node], mut node: usize) -> usize {
    let mut found = node;
    while nodes[found].parent != found {
        found = nodes[found].parent;
    }
    while node != found {
        let parent = nodes[node].parent;
        nodes[node].parent = found;
        node = parent;
    }
    found
}

impl Components {
    fn node(&mut self, row: usize) -> io::Result<usize> {
        if let Some(&node) = self.positions.get(&row) { return Ok(node); }
        // Original row IDs are keys, never capacity hints. Only endpoints of
        // successfully decoded finite edges create union-find storage.
        self.positions.try_reserve(1).map_err(allocation)?;
        self.nodes.try_reserve(1).map_err(allocation)?;
        let node = self.nodes.len();
        self.nodes.push(Node { parent: node, size: 1, minimum: row });
        self.positions.insert(row, node);
        self.count += 1;
        Ok(node)
    }

    fn connect(&mut self, row: usize, column: usize) -> io::Result<()> {
        let row = self.node(row)?;
        let column = self.node(column)?;
        let mut left = root(&mut self.nodes, row);
        let mut right = root(&mut self.nodes, column);
        if left == right { return Ok(()); }
        // Keep tree balancing independent of the externally visible label.
        // Always attaching the larger original row ID to the smaller one
        // would allow long chains under an adversarial edge order.
        if self.nodes[left].size < self.nodes[right].size {
            std::mem::swap(&mut left, &mut right);
        }
        let size = self.nodes[left].size + self.nodes[right].size;
        let minimum = self.nodes[left].minimum.min(self.nodes[right].minimum);
        self.nodes[right].parent = left;
        self.nodes[left].size = size;
        self.nodes[left].minimum = minimum;
        self.count -= 1;
        Ok(())
    }

    fn contains_every_row(&self, rows: usize) -> bool {
        self.count == 1 && self.nodes.len() == rows
    }

    fn labels(mut self, rows: usize) -> io::Result<Vec<usize>> {
        // Called only after complete snapshot validation. Isolated rows were
        // deliberately absent from the sparse union-find, and label themselves.
        let mut labels = Vec::new();
        labels.try_reserve_exact(rows).map_err(allocation)?;
        labels.extend(0..rows);
        for (&row, &node) in &self.positions {
            let representative = root(&mut self.nodes, node);
            labels[row] = self.nodes[representative].minimum;
        }
        Ok(labels)
    }
}

/// Label connected components of a saved index's similarity-threshold graph.
///
/// Two distinct rows share an edge when their finite pairwise similarity is
/// at least `min_score`. Each returned label is the smallest original row ID
/// reachable through such edges. Labels follow snapshot row order and need
/// not be consecutive. Isolated rows, including rows whose similarities are
/// all undefined, label themselves. An empty snapshot returns an empty vector.
///
/// Connectivity is transitive (single linkage): A can share a label with C
/// through B even if A's similarity to C is below the threshold. This is not
/// a requirement that every pair within a component meets the threshold.
/// With the same explicit seed, all nine measures match components of the
/// complete [`crate::SimilarityIndex::pairwise_similarity`] matrix regardless
/// of block size, including sampled statistics and legacy snapshots.
///
/// Uses [`PairwiseFileEdges`] with bounded internal edge chunks. For `n` rows,
/// `d` coordinates and block size `b`, resident storage is
/// O(n + b * d + b²), plus metric working storage; neither the complete corpus
/// nor the graph is retained. Pair scoring is quadratic in the general case.
/// Once every row belongs to one component, remaining edges cannot change
/// the labels, so remaining input is validated without further pair scoring.
///
/// Non-finite thresholds and zero/overflowing block sizes are rejected before
/// opening the path. Union-find storage grows fallibly from decoded edges,
/// never from a header's total row count. The final per-row label allocation
/// occurs only after checksum, exact EOF and cross-pass snapshot consistency
/// validation. Corruption yields an error, with no partial labels returned.
/// The source remains pinned across scans and must stay unchanged in place.
pub fn connected_components_file(
    path: impl AsRef<Path>,
    min_score: f64,
    seed: Option<u64>,
    block_rows: usize,
) -> io::Result<Vec<usize>> {
    let mut edges = PairwiseFileEdges::open(path, min_score, seed, block_rows, EDGE_CHUNK_SIZE)?;
    let rows = edges.total_rows();
    let mut components = Components::default();
    while let Some(chunk) = edges.next() {
        for edge in chunk? {
            components.connect(edge.row, edge.column)?;
        }
        if components.contains_every_row(rows) { break; }
    }
    edges.finish()?;
    components.labels(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_roots_preserve_the_smallest_original_row_label() {
        let mut groups = Components::default();
        for (row, column) in [(8, 9), (8, 10), (0, 1), (8, 0)] {
            groups.connect(row, column).unwrap();
        }
        assert!(!groups.contains_every_row(11));
        assert_eq!(groups.labels(11).unwrap(), [0, 0, 2, 3, 4, 5, 6, 7, 0, 0, 0]);
    }

    #[test]
    fn sparse_original_ids_do_not_reserve_space_for_missing_vertices() {
        let mut groups = Components::default();
        groups.connect(usize::MAX - 1, usize::MAX).unwrap();
        assert_eq!(groups.nodes.len(), 2);
        assert_eq!(groups.positions.len(), 2);
        let node = groups.positions[&usize::MAX];
        let representative = root(&mut groups.nodes, node);
        assert_eq!(groups.nodes[representative].minimum, usize::MAX - 1);
        assert_eq!(groups.nodes[representative].size, 2);
    }
}
