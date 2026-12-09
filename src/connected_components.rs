//! Threshold graph components without retaining the complete corpus or graph.

use super::{allocation, PairwiseFileEdges, SimilarityEdge};
use ndarray::Array2;
use std::collections::HashMap;
use std::io;
use std::path::Path;

const EDGE_CHUNK_SIZE: usize = 4096;

struct Node {
    parent: usize,
    size: usize,
    label: usize,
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
        self.nodes.push(Node { parent: node, size: 1, label: row });
        self.positions.insert(row, node);
        self.count += 1;
        Ok(node)
    }

    fn connect(&mut self, row: usize, column: usize) -> io::Result<bool> {
        Ok(self.merge(row, column, usize::min)?.is_some())
    }

    // Flat cuts retain the smallest leaf ID. A hierarchy gives each new
    // component its own ID and records the two labels consumed by the merge.
    fn merge(
        &mut self, row: usize, column: usize, label: impl FnOnce(usize, usize) -> usize,
    ) -> io::Result<Option<(usize, usize, usize)>> {
        let row = self.node(row)?;
        let column = self.node(column)?;
        let mut left = root(&mut self.nodes, row);
        let mut right = root(&mut self.nodes, column);
        if left == right { return Ok(None); }
        // Keep tree balancing independent of the externally visible label.
        // Always attaching the larger original row ID to the smaller one
        // would allow long chains under an adversarial edge order.
        if self.nodes[left].size < self.nodes[right].size {
            std::mem::swap(&mut left, &mut right);
        }
        let size = self.nodes[left].size + self.nodes[right].size;
        let children = (self.nodes[left].label, self.nodes[right].label);
        self.nodes[right].parent = left;
        self.nodes[left].size = size;
        self.nodes[left].label = label(children.0, children.1);
        self.count -= 1;
        Ok(Some((children.0, children.1, size)))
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
            labels[row] = self.nodes[representative].label;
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

/// Exact single-linkage clusters at every similarity cutoff in a saved corpus.
/// The forest contains at most n-1 original pairs, ordered by decreasing
/// similarity, then increasing (row, column). Undefined pairs are omitted.
pub struct SingleLinkageForest {
    rows: usize,
    seed: u64,
    edges: Vec<SimilarityEdge>,
}

impl SingleLinkageForest {
    /// Number of original rows, including isolated rows.
    pub fn total_rows(&self) -> usize { self.rows }

    /// Seed used to score all pairs; an omitted seed is chosen once.
    pub fn seed(&self) -> u64 { self.seed }

    /// Fewest clusters reachable using finite pair scores. An empty forest has zero.
    pub fn minimum_clusters(&self) -> usize { self.rows - self.edges.len() }

    /// Canonical maximum spanning forest edges, strongest first.
    pub fn edges(&self) -> &[SimilarityEdge] { &self.edges }

    /// Label each row by the smallest ID in its inclusive threshold component.
    /// This takes O(n) space and uses only the stored forest. Isolates label themselves.
    pub fn cut(&self, min_score: f64) -> io::Result<Vec<usize>> {
        if !min_score.is_finite() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "min_score must be finite"));
        }
        let merges = self.edges.partition_point(|edge| edge.score >= min_score);
        self.labels_after(merges)
    }

    /// Return exactly `clusters` components, each labeled by its smallest original
    /// row ID. Accepts counts from minimum_clusters() through total_rows().
    /// Equal-score merges follow the canonical endpoint order, so this can cut
    /// a tied level that no single similarity threshold can separate.
    pub fn cut_count(&self, clusters: usize) -> io::Result<Vec<usize>> {
        if clusters < self.minimum_clusters() || clusters > self.rows {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!(
                "clusters must be between {} and {} for this forest", self.minimum_clusters(), self.rows
            )));
        }
        self.labels_after(self.rows - clusters)
    }

    fn labels_after(&self, merges: usize) -> io::Result<Vec<usize>> {
        let mut components = Components::default();
        for edge in &self.edges[..merges] {
            components.connect(edge.row, edge.column)?;
        }
        components.labels(self.rows)
    }

    /// Return the SciPy single-linkage matrix for a connected finite-score graph.
    /// Each row i records two ascending child IDs, max(0, 1 - similarity), and
    /// the number of original leaves in the merged cluster. Leaf IDs are the
    /// original row IDs; the new cluster ID is total_rows() + i.
    ///
    /// For zero or one row the matrix has shape (0, 4). A disconnected forest
    /// has no complete dendrogram and yields InvalidInput. Ties use the same
    /// canonical merge order as cut_count(). No pair scores are recomputed.
    pub fn linkage_matrix(&self) -> io::Result<Array2<f64>> {
        if self.minimum_clusters() > 1 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!(
                "linkage matrix requires a connected forest; found {} components", self.minimum_clusters()
            )));
        }
        // Every leaf ID, internal ID and count must survive float64 conversion.
        if self.rows.saturating_sub(1) as u128 > (1u128 << 52) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "cluster IDs exceed float64 precision"));
        }
        let cells = self.edges.len().checked_mul(4)
            .ok_or_else(|| allocation("linkage matrix exceeds addressable memory"))?;
        let mut values = Vec::new();
        values.try_reserve_exact(cells).map_err(allocation)?;
        let mut components = Components::default();
        for (step, edge) in self.edges.iter().enumerate() {
            let (left, right, size) = components.merge(edge.row, edge.column, |_, _| self.rows + step)?
                .expect("each forest edge merges distinct components");
            values.extend_from_slice(&[
                left.min(right) as f64, left.max(right) as f64,
                (1.0 - edge.score).max(0.0), size as f64,
            ]);
        }
        Array2::from_shape_vec((self.edges.len(), 4), values).map_err(allocation)
    }
}

// Discard cycle edges according to one total Kruskal order. Every rejected
// edge already has a path of earlier edges between its endpoints. Adding
// future edges cannot make that rejected edge necessary in this order.
fn reduce_forest(edges: &mut Vec<SimilarityEdge>) -> io::Result<()> {
    edges.sort_unstable_by(|a, b| {
        // All input scores are finite. Numeric comparison treats signed zeros
        // as equal, consistent with the inclusive threshold used by cut().
        b.score.partial_cmp(&a.score).expect("finite edge scores")
            .then_with(|| (a.row, a.column).cmp(&(b.row, b.column)))
    });
    let mut components = Components::default();
    let mut retained = 0;
    for position in 0..edges.len() {
        let edge = edges[position];
        if components.connect(edge.row, edge.column)? {
            edges[retained] = edge;
            retained += 1;
        }
    }
    edges.truncate(retained);
    Ok(())
}

/// Build the maximum spanning forest of the finite pairwise similarities.
///
/// This scores the canonical upper triangle using the same pair seeds as
/// pairwise_similarity. Each time another batch of O(n) edges arrives,
/// Kruskal reduction combines it with the retained forest. The final forest
/// matches Kruskal over the full sorted graph, including deterministic ties,
/// independent of tile sizes. Disconnected finite-score components remain
/// separate at every cutoff. The saved file is pinned and validated before
/// any result is returned; no file handle or candidate data is retained.
///
/// Pair scoring visits O(n²) cells. For E finite edges, sorting and filtering
/// cost O(E log(n+1)) time, with O(n) auxiliary graph storage in addition to
/// the bounded input blocks, score tile, and metric scratch.
pub fn single_linkage_file(
    path: impl AsRef<Path>,
    seed: Option<u64>,
    block_rows: usize,
) -> io::Result<SingleLinkageForest> {
    let mut scan = PairwiseFileEdges::open(path, f64::MIN, seed, block_rows, EDGE_CHUNK_SIZE)?;
    let rows = scan.total_rows();
    let seed = scan.seed();
    let mut forest = Vec::new();
    let mut added = 0usize;
    for chunk in &mut scan {
        let chunk = chunk?;
        // Grow only from validated edge records, never allocate using a
        // provisional row count from the snapshot header.
        forest.try_reserve(chunk.len()).map_err(allocation)?;
        added += chunk.len();
        forest.extend(chunk);
        if added >= rows {
            reduce_forest(&mut forest)?;
            added = 0;
        }
    }
    scan.finish()?;
    if added != 0 { reduce_forest(&mut forest)?; }
    Ok(SingleLinkageForest { rows, seed, edges: forest })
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
        assert_eq!(groups.nodes[representative].label, usize::MAX - 1);
        assert_eq!(groups.nodes[representative].size, 2);
    }
}
