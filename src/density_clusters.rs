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
    seed: u64,
    block_rows: usize,
}

impl ThresholdGraph {
    fn visit(&self, min_score: f64, mut edge: impl FnMut(usize, usize, f64)) -> io::Result<()> {
        let tiles = PairwiseFileTiles::replay_similarities(&self.source, self.seed, self.block_rows)?;
        for tile in tiles {
            let (row, col, values) = tile?;
            for ((i, j), &score) in values.indexed_iter() {
                if row + i < col + j && score.is_finite() && score >= min_score {
                    edge(row + i, col + j, score);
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
    Ok(dbscan_file_many(path, &[min_score], min_samples, seed, block_rows)?.pop().unwrap())
}

/// Evaluate DBSCAN at several inclusive similarity cutoffs over one saved corpus.
/// Each result uses the scalar DBSCAN labeling rules. Cutoffs must be finite,
/// and at least one is required. Results follow input order, including repeats.
/// Every pass scores the same pinned snapshot with one seed shared by all cutoffs.
/// O(rows × cutoffs) clustering state is retained without storing the edge set.
pub fn dbscan_file_many(
    path: impl AsRef<Path>, min_scores: &[f64], min_samples: usize,
    seed: Option<u64>, block_rows: usize,
) -> io::Result<Vec<Vec<isize>>> {
    if min_scores.is_empty() || min_scores.iter().any(|score| !score.is_finite()) || min_samples == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            "min_scores must contain one or more finite values and min_samples must be positive"));
    }
    validate_block_rows(block_rows)?;
    if min_samples == 1 && min_scores.len() == 1 {
        // Every row is a core row. The specialized threshold-component scan
        // keeps sparse state, can finish as soon as all rows are connected,
        // and validates before returning labels. Preserve DBSCAN's compact
        // cluster IDs by remapping canonical representatives in row order.
        let labels = super::connected_components_file(path, min_scores[0], seed, block_rows)?;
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
        return Ok(vec![compact]);
    }
    let (mut source, reader) = PinnedSnapshot::open(path)?;
    // Validate the schema, all rows, checksum and EOF before allocating by
    // row count. The cloned source in each tile pass carries this hash.
    source.drain_pass(reader, block_rows)?;
    let graph = ThresholdGraph { source, seed: seed.unwrap_or_else(rand::random), block_rows };
    cluster(&graph, min_scores, min_samples)
}

struct Clustering {
    core: Vec<bool>,
    components: Components,
    // Core entries become compact component IDs. Border entries initially
    // store the ID of an adjacent core row and are resolved after the unions.
    labels: Vec<isize>,
    revisit_borders: bool,
}

impl Clustering {
    fn new(core: Vec<bool>) -> io::Result<Self> {
        let n = core.len();
        Ok(Self {
            core, components: Components::new(n)?, labels: filled(n, -1)?, revisit_borders: false,
        })
    }

    fn connect(&mut self, a: usize, b: usize) {
        match (self.core[a], self.core[b]) {
            (true, true) => self.components.join(a, b),
            (false, false) => {}
            _ => {
                let (border, neighbor) = if self.core[a] { (b, a) } else { (a, b) };
                if self.labels[border] < 0 {
                    self.labels[border] = neighbor as isize;
                } else if !self.revisit_borders {
                    self.revisit_borders = self.components.root(self.labels[border] as usize)
                        != self.components.root(neighbor);
                }
            }
        }
    }

    fn assign_labels(&mut self) {
        let mut clusters = 0;
        for (row, &is_core) in self.core.iter().enumerate() {
            if is_core {
                let root = self.components.root(row);
                if self.labels[root] < 0 {
                    self.labels[root] = clusters;
                    clusters += 1;
                }
                self.labels[row] = self.labels[root];
            }
        }
        for (row, &is_core) in self.core.iter().enumerate() {
            if !is_core && self.labels[row] >= 0 {
                self.labels[row] = self.labels[self.labels[row] as usize];
            }
        }
        self.revisit_borders &= clusters > 1;
    }

    fn resolve_border(&mut self, a: usize, b: usize) {
        if self.core[a] != self.core[b] {
            let (border, neighbor) = if self.core[a] { (b, a) } else { (a, b) };
            self.labels[border] = self.labels[border].min(self.labels[neighbor]);
        }
    }
}

// States are sorted by increasing cutoff for each shared scoring pass. A
// finite edge below the next cutoff cannot affect any of the remaining states.
fn visit_thresholds<S>(
    graph: &ThresholdGraph, states: &mut [(f64, usize, S)], mut edge: impl FnMut(&mut S, usize, usize),
) -> io::Result<()> {
    let Some(&(lowest, _, _)) = states.first() else { return Ok(()); };
    graph.visit(lowest, |a, b, score| {
        for (cutoff, _, state) in states.iter_mut() {
            if score < *cutoff { break; }
            edge(state, a, b);
        }
    })
}

fn cluster(graph: &ThresholdGraph, thresholds: &[f64], min_samples: usize) -> io::Result<Vec<Vec<isize>>> {
    let n = graph.source.len();
    if min_samples > n || graph.source.dimensions() == 0 || n < 2 {
        return thresholds.iter().map(|_| {
            let mut labels = filled(n, -1)?;
            if min_samples == 1 {
                for (row, label) in labels.iter_mut().enumerate() { *label = row as isize; }
            }
            Ok(labels)
        }).collect();
    }
    let mut ordered: Vec<_> = thresholds.iter().copied().enumerate().collect();
    ordered.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    let mut active = Vec::new();
    if min_samples == 1 {
        for (position, cutoff) in ordered {
            active.push((cutoff, position, Clustering::new(filled(n, true)?)?));
        }
    } else {
        let mut counts = ordered.into_iter().map(|(position, cutoff)| {
            Ok((cutoff, position, filled(n, 1_usize)?))
        }).collect::<io::Result<Vec<_>>>()?;
        visit_thresholds(graph, &mut counts, |counts, a, b| {
            counts[a] += 1;
            counts[b] += 1;
        })?;
        for (cutoff, position, counts) in counts {
            if counts.iter().any(|&count| count >= min_samples) {
                let mut core = filled(n, false)?;
                for (is_core, count) in core.iter_mut().zip(counts) { *is_core = count >= min_samples; }
                active.push((cutoff, position, Clustering::new(core)?));
            }
        }
    }
    visit_thresholds(graph, &mut active, Clustering::connect)?;
    for (_, _, state) in &mut active { state.assign_labels(); }

    // Only ambiguous partitions need the third pass. Compare final component
    // IDs, since the first neighboring core need not belong to the first cluster.
    let mut unresolved: Vec<_> = active.iter_mut().filter(|(_, _, state)| state.revisit_borders)
        .map(|(cutoff, position, state)| (*cutoff, *position, state)).collect();
    visit_thresholds(graph, &mut unresolved, |state, a, b| state.resolve_border(a, b))?;

    let mut output: Vec<_> = thresholds.iter().map(|_| None).collect();
    for (_, position, state) in active { output[position] = Some(state.labels); }
    output.into_iter().map(|labels| match labels {
        Some(labels) => Ok(labels),
        None => filled(n, -1),
    }).collect()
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
        let graph = ThresholdGraph { source, seed: 1, block_rows: 2 };
        fs::rename(&path, &moved).unwrap();
        changed.save(&path).unwrap();
        assert_eq!(cluster(&graph, &[1., -1.], 2).unwrap(), [vec![0, 0, -1], vec![0, 0, 0]]);
        assert_eq!(dbscan_file(&path, 1., 2, None, 2).unwrap(), [-1, 0, 0]);

        // A complete new snapshot with its own valid checksum on the old
        // inode must still fail the hash pinned before the first pass.
        changed.write_to(fs::File::create(&moved).unwrap()).unwrap();
        assert_eq!(cluster(&graph, &[1., -1.], 2).unwrap_err().kind(), io::ErrorKind::InvalidData);
        drop(graph);
        fs::remove_dir_all(dir).unwrap();
    }
}
