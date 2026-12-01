//! Exact DBSCAN on the finite, thresholded similarities of one saved index.

use super::{file_tiles::validate_block_rows, pinned::PinnedSnapshot, PairwiseFileTiles};
use std::{io, path::Path};

fn filled<T: Clone>(n: usize, value: T) -> io::Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(super::allocation)?;
    values.resize(n, value);
    Ok(values)
}

struct Components {
    parents: Vec<usize>,
    ranks: Vec<u8>,
}

impl Components {
    fn new(n: usize) -> io::Result<Self> {
        let mut parents = Vec::new();
        parents.try_reserve_exact(n).map_err(super::allocation)?;
        parents.extend(0..n);
        Ok(Self { parents, ranks: filled(n, 0)? })
    }

    fn root(&mut self, mut node: usize) -> usize {
        while self.parents[node] != node {
            self.parents[node] = self.parents[self.parents[node]];
            node = self.parents[node];
        }
        node
    }

    fn join(&mut self, left: usize, right: usize) {
        let (mut a, mut b) = (self.root(left), self.root(right));
        if a == b { return; }
        if self.ranks[a] < self.ranks[b] { std::mem::swap(&mut a, &mut b); }
        self.parents[b] = a;
        if self.ranks[a] == self.ranks[b] { self.ranks[a] += 1; }
    }
}

struct ThresholdGraph {
    source: PinnedSnapshot,
    min_score: f64,
    seed: u64,
    block_rows: usize,
}

impl ThresholdGraph {
    fn visit(&self, mut edge: impl FnMut(usize, usize)) -> io::Result<()> {
        let tiles = PairwiseFileTiles::replay_similarities(&self.source, self.seed, self.block_rows)?;
        for tile in tiles {
            let (row, col, values) = tile?;
            for ((i, j), &score) in values.indexed_iter() {
                if row + i < col + j && score.is_finite() && score >= self.min_score {
                    edge(row + i, col + j);
                }
            }
        }
        Ok(())
    }
}

/// Return exact density-cluster labels in original row order. Noise is -1;
/// cluster IDs start at zero in order of each component's smallest core row.
/// A row counts itself once, even when its metric is undefined. Each additional
/// neighbor needs a finite pairwise score at least `min_score`. A noncore row
/// touching several core components joins the one with the smallest cluster ID.
///
/// `min_samples = 1` returns connected components, including isolated rows.
/// Uses O(rows) clustering state plus bounded pairwise tiles and metric scratch.
/// Up to three upper-triangle scoring passes count neighbors, connect cores and
/// resolve ambiguous borders. Every pass uses the same pinned snapshot, hash,
/// and seed; the complete snapshot validates even when no pair needs scoring.
pub fn dbscan_file(
    path: impl AsRef<Path>, min_score: f64, min_samples: usize, seed: Option<u64>, block_rows: usize,
) -> io::Result<Vec<isize>> {
    if !min_score.is_finite() || min_samples == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            "min_score must be finite and min_samples must be positive"));
    }
    validate_block_rows(block_rows)?;
    if min_samples == 1 {
        // Every row is a core row. The specialized threshold-component scan
        // keeps sparse state, can finish as soon as all rows are connected,
        // and validates before returning labels. Preserve DBSCAN's compact
        // cluster IDs by remapping canonical representatives in row order.
        let labels = super::connected_components_file(path, min_score, seed, block_rows)?;
        let mut compact = Vec::new();
        compact.try_reserve_exact(labels.len()).map_err(super::allocation)?;
        let mut next = 0;
        for (row, representative) in labels.into_iter().enumerate() {
            let label = if representative == row {
                let label = next;
                next += 1;
                label
            } else {
                compact[representative]
            };
            compact.push(label);
        }
        return Ok(compact);
    }
    let (mut source, reader) = PinnedSnapshot::open(path)?;
    // Validate the schema, all rows, checksum and EOF before allocating by
    // row count. The cloned source in each tile pass carries this hash.
    source.drain_pass(reader, block_rows)?;
    let graph = ThresholdGraph { source, min_score, seed: seed.unwrap_or_else(rand::random), block_rows };
    cluster(&graph, min_samples)
}

fn cluster(graph: &ThresholdGraph, min_samples: usize) -> io::Result<Vec<isize>> {
    let n = graph.source.len();
    let mut labels = filled(n, -1_isize)?;
    if min_samples > n || graph.source.dimensions() == 0 || n < 2 {
        if min_samples == 1 {
            for (row, label) in labels.iter_mut().enumerate() { *label = row as isize; }
        }
        return Ok(labels);
    }
    let mut core = filled(n, min_samples == 1)?;
    if min_samples > 1 {
        let mut counts = filled(n, 1_usize)?;
        graph.visit(|a, b| { counts[a] += 1; counts[b] += 1; })?;
        for (is_core, count) in core.iter_mut().zip(counts) { *is_core = count >= min_samples; }
        if !core.iter().any(|&yes| yes) { return Ok(labels); }
    }

    let mut components = Components::new(n)?;
    let mut revisit_borders = false;
    graph.visit(|a, b| match (core[a], core[b]) {
        (true, true) => components.join(a, b),
        (false, false) => {}
        _ => {
            let (border, neighbor) = if core[a] { (b, a) } else { (a, b) };
            if labels[border] < 0 {
                labels[border] = neighbor as isize;
            } else if !revisit_borders {
                revisit_borders = components.root(labels[border] as usize) != components.root(neighbor);
            }
        }
    })?;

    // Assign component IDs by first core row, independent of the union tree
    // or tile order. Border entries still hold a neighboring core's row ID.
    let mut clusters = 0;
    for (row, &is_core) in core.iter().enumerate() {
        if is_core {
            let root = components.root(row);
            if labels[root] < 0 {
                labels[root] = clusters;
                clusters += 1;
            }
            labels[row] = labels[root];
        }
    }
    for (row, &is_core) in core.iter().enumerate() {
        if !is_core && labels[row] >= 0 { labels[row] = labels[labels[row] as usize]; }
    }
    // The smallest neighboring core ID need not belong to the smallest
    // component. Once all unions are final, compare component IDs directly.
    if revisit_borders && clusters > 1 {
        graph.visit(|a, b| {
            if core[a] != core[b] {
                let (border, neighbor) = if core[a] { (b, a) } else { (a, b) };
                labels[border] = labels[border].min(labels[neighbor]);
            }
        })?;
    }
    Ok(labels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SimilarityIndex, SimilarityMeasure};
    use ndarray::array;
    use std::fs;

    #[test]
    fn replays_pin_replaced_path_and_reject_valid_in_place_rewrites() {
        let dir = std::env::temp_dir().join(format!("fvs-dbscan-pin-{}", rand::random::<u64>()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("corpus.fvs");
        let moved = dir.join("pinned.fvs");
        let original = SimilarityIndex::new(array![[1.], [1.], [-1.]], SimilarityMeasure::CosineSimilarity);
        let changed = SimilarityIndex::new(array![[-1.], [1.], [1.]], SimilarityMeasure::CosineSimilarity);
        original.save(&path).unwrap();
        let (mut source, reader) = PinnedSnapshot::open(&path).unwrap();
        source.drain_pass(reader, 2).unwrap();
        let graph = ThresholdGraph { source, min_score: 1., seed: 1, block_rows: 2 };
        fs::rename(&path, &moved).unwrap();
        changed.save(&path).unwrap();
        assert_eq!(cluster(&graph, 2).unwrap(), [0, 0, -1]);
        assert_eq!(dbscan_file(&path, 1., 2, None, 2).unwrap(), [-1, 0, 0]);

        // A complete new snapshot with its own valid checksum on the old
        // inode must still fail the hash pinned before the first pass.
        changed.write_to(fs::File::create(&moved).unwrap()).unwrap();
        assert_eq!(cluster(&graph, 2).unwrap_err().kind(), io::ErrorKind::InvalidData);
        drop(graph);
        fs::remove_dir_all(dir).unwrap();
    }
}
