//! Observed representatives of labeled groups in a saved similarity index.

use super::{allocation, anchors::read_anchors, file_tiles::validate_block_rows, invalid, pinned::PinnedSnapshot};
use super::k_medoids_build::{initialize, MedoidInitialization};
use crate::{pairwise::prepare_pairwise_queries, search::QueryScorer, SimilarityIndex};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;
use std::{collections::HashMap, hash::Hash, io, path::Path};

struct Members {
    group_of: Vec<usize>,
    rows: Vec<Vec<usize>>,
}

impl Members {
    fn new<L: Eq + Hash>(labels: &[L]) -> Self {
        let mut groups = HashMap::new();
        let group_of = labels.iter().map(|label| {
            let next = groups.len();
            *groups.entry(label).or_insert(next)
        }).collect();
        Self::from_slots(group_of, groups.len())
    }

    fn from_slots(group_of: Vec<usize>, count: usize) -> Self {
        let mut rows = vec![Vec::new(); count];
        for (row, &slot) in group_of.iter().enumerate() { rows[slot].push(row); }
        Self { group_of, rows }
    }

    fn peers(&self, row: usize) -> &[usize] {
        &self.rows[self.group_of[row]]
    }
}

// Each score contributes to both endpoints. Replay the parallel results in
// original row order so each sum is independent of the tile boundaries.
fn accumulate(
    first: usize, scorers: &[QueryScorer<'_>], column: usize, candidates: &SimilarityIndex,
    members: &Members, totals: &mut [f64],
) -> io::Result<()> {
    let stop = column + candidates.len();
    let targets: Vec<_> = (first..first + scorers.len()).map(|row| {
        let peers = members.peers(row);
        let start = peers.partition_point(|&peer| peer < column || peer <= row);
        let end = peers.partition_point(|&peer| peer < stop);
        &peers[start..end]
    }).collect();
    let distances: Vec<Vec<f64>> = targets.par_iter().zip(scorers).map(|(ids, scorer)| {
        ids.iter().map(|&peer| {
            let score = candidates.score_with_row_id(scorer, peer - column, peer);
            if score.is_finite() { (1.0 - score).max(0.0) } else { f64::NAN }
        }).collect()
    }).collect();
    for (local, (peers, values)) in targets.into_iter().zip(distances).enumerate() {
        let row = first + local;
        for (&peer, distance) in peers.iter().zip(values) {
            if !distance.is_finite() {
                return Err(invalid(&format!("undefined within-cluster distance for rows {row} and {peer}")));
            }
            totals[row] += distance;
            totals[peer] += distance;
        }
    }
    Ok(())
}

/// Find the original row minimizing summed distance to its own cluster.
/// Returns one medoid ID per distinct label in first-appearance order.
/// Equal sums favor the smallest ID. An empty input yields no medoids, and
/// singleton groups represent themselves even if their scores are undefined.
///
/// Distances use the same seeded pair orientation as the dense pairwise
/// matrix. Only distinct within-cluster pairs are scored. An undefined
/// within-cluster distance is an error naming the offending original rows.
/// Working memory is O(n + b*d + b²) plus metric scratch for block size b
/// and dimension d. The candidate file may be reread for each query block.
/// All scans validate the same pinned snapshot.
pub fn cluster_medoids_file<L: Eq + Hash>(
    path: impl AsRef<Path>, labels: &[L], seed: Option<u64>, block_rows: usize,
) -> io::Result<Vec<usize>> {
    validate_block_rows(block_rows)?;
    let (mut source, reader) = PinnedSnapshot::open(path)?;
    if labels.len() != source.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "expected one cluster label per snapshot row"));
    }
    source.drain_pass(reader, block_rows)?;
    medoid_update(&mut source, &Members::new(labels), None, seed.unwrap_or_else(rand::random), block_rows)
}

// Fit and labeled representatives use the same within-cluster sums. A fit
// keeps its incumbent on an exact tie. Standalone selection favors the lowest ID.
fn medoid_update(
    source: &mut PinnedSnapshot, members: &Members, incumbent: Option<&[usize]>,
    seed: u64, block_rows: usize,
) -> io::Result<Vec<usize>> {
    if members.rows.len() == members.group_of.len() {
        return Ok(members.rows.iter().map(|group| group[0]).collect());
    }

    let mut totals = vec![0.0; members.group_of.len()];
    let mut queries = source.reader()?;
    let mut first = 0;
    while queries.remaining_rows() != 0 {
        let block = queries.read_chunk(block_rows)?;
        let end = first + block.len();
        // Rows with no higher-ID peers already received their contributions.
        let last_peer = (first..end).filter_map(|row| {
            members.peers(row).last().copied().filter(|&peer| peer > row)
        }).max();
        if let Some(last) = last_peer {
            let scorers = prepare_pairwise_queries(&block, first, seed);
            accumulate(first, &scorers, first, &block, members, &mut totals)?;
            if last >= end {
                let mut reader = source.reader()?;
                PinnedSnapshot::skip_rows(&mut reader, end, block_rows)?;
                let mut column = end;
                while column <= last {
                    let candidates = reader.read_chunk(block_rows)?;
                    accumulate(first, &scorers, column, &candidates, members, &mut totals)?;
                    column += candidates.len();
                }
                source.drain_pass(reader, block_rows)?;
            }
        }
        first = end;
    }
    source.validate_pass(queries)?;
    Ok(members.rows.iter().enumerate().map(|(slot, group)| {
        let best = *group.iter().min_by(|&&a, &&b| totals[a].total_cmp(&totals[b]).then(a.cmp(&b))).unwrap();
        match incumbent {
            Some(current) if totals[current[slot]] == totals[best] => current[slot],
            _ => best,
        }
    }).collect())
}

/// Outcome of alternating medoid updates or global PAM replacement rounds.
#[derive(Debug)]
pub struct KMedoidsResult {
    /// One original row ID per cluster, in the original cluster-slot order.
    pub medoids: Vec<usize>,
    /// Cluster slot for each original row, indexing `medoids`.
    pub labels: Vec<usize>,
    /// Sum of distances to the returned medoids, accumulated in original row order.
    pub inertia: f64,
    /// Number of update or swap rounds attempted after the initial assignment.
    pub iterations: usize,
    /// True at an alternating fixed point, or when no PAM swap improves inertia.
    pub converged: bool,
    /// Seed shared by every pair score during this fit.
    pub seed: u64,
}

pub(super) fn assign(
    source: &mut PinnedSnapshot, medoids: &[usize], seed: u64, block_rows: usize,
) -> io::Result<(Vec<usize>, f64)> {
    let mut sorted = medoids.to_vec();
    sorted.sort_unstable();
    let mut best = Vec::new();
    best.try_reserve_exact(source.len()).map_err(allocation)?;
    best.resize(source.len(), (usize::MAX, f64::INFINITY));
    for (slot, &row) in medoids.iter().enumerate() { best[row] = (slot, 0.0); }

    if medoids.len() < source.len() {
        let mut queries = source.reader()?;
        for ids in sorted.chunks(block_rows) {
            let anchors = read_anchors(&mut queries, ids, seed, block_rows)?;
            let slots: Vec<_> = ids.iter().map(|&id| best[id].0).collect();
            let last = ids[ids.len() - 1];
            let mut candidates = source.reader()?;
            let mut first = 0;
            while candidates.remaining_rows() != 0 {
                let block = candidates.read_chunk(block_rows)?;
                let scorers = (first < last).then(|| prepare_pairwise_queries(&block, first, seed));
                let end = first + block.len();
                best[first..end].par_iter_mut().enumerate().try_for_each(|(local, nearest)| {
                    let row = first + local;
                    // A medoid always owns itself, even when coordinates coincide
                    // or all its off-diagonal distances are undefined.
                    if nearest.0 != usize::MAX && medoids[nearest.0] == row { return Ok(()); }
                    for (anchor, &slot) in anchors.iter().zip(&slots) {
                        let distance = anchor.distance(&block, local, row, scorers.as_deref());
                        if !distance.is_finite() {
                            return Err(invalid(&format!("undefined assignment distance for rows {} and {}",
                                row.min(anchor.original), row.max(anchor.original))));
                        }
                        // Original medoid IDs arrive in ascending order across batches.
                        if distance < nearest.1 { *nearest = (slot, distance); }
                    }
                    Ok(())
                })?;
                first = end;
            }
            source.validate_pass(candidates)?;
        }
        source.drain_pass(queries, block_rows)?;
    }

    let mut labels = Vec::new();
    labels.try_reserve_exact(best.len()).map_err(allocation)?;
    let mut inertia = 0.0;
    for (slot, distance) in best { labels.push(slot); inertia += distance; }
    Ok((labels, inertia))
}

/// Fit k-medoids by alternating assignments and exact medoid updates within
/// each cluster. Supply distinct, valid initial row IDs in cluster-slot order.
/// Medoids own their rows; other equal assignment distances favor the lowest
/// original medoid ID. Equal-cost updates retain the current medoid, then
/// favor the lowest-ID minimizer if the incumbent is more expensive.
///
/// Non-medoid rows must have finite distances to every current medoid, and
/// within-cluster update pairs must be finite. Pairs between current medoids
/// need never be compared. max_iterations counts update rounds; zero returns
/// the initial assignment with converged=false. Labels and inertia always
/// describe the returned medoids, including when the iteration limit is hit.
///
/// The fit pins and validates one snapshot, shares its seed across all rounds,
/// and holds O(n + b*d + b²) memory plus metric scratch. Each assignment
/// compares at most n*k pairs in batches of b medoids; updates score only
/// within-cluster pairs. Alternating optimization finds a local solution.
pub fn k_medoids_file(
    path: impl AsRef<Path>, initial_medoids: &[usize], max_iterations: usize,
    seed: Option<u64>, block_rows: usize,
) -> io::Result<KMedoidsResult> {
    validate_block_rows(block_rows)?;
    let (mut source, reader) = PinnedSnapshot::open(path)?;
    let mut ids = initial_medoids.to_vec();
    ids.sort_unstable();
    if ids.is_empty() || ids.last().is_some_and(|&id| id >= source.len())
        || ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            "initial_medoids must contain distinct, in-bounds row IDs and cannot be empty"));
    }
    source.drain_pass(reader, block_rows)?;
    fit(&mut source, initial_medoids, max_iterations, seed.unwrap_or_else(rand::random), block_rows)
}

/// Fit from k original rows sampled uniformly without replacement. Sampling
/// uses its own seed stream, so passing the sampled IDs explicitly with the
/// reported seed reproduces all pair scores and the same fit.
pub fn k_medoids_file_with_k(
    path: impl AsRef<Path>, k: usize, max_iterations: usize, seed: Option<u64>, block_rows: usize,
) -> io::Result<KMedoidsResult> {
    k_medoids_file_with_init(path, k, max_iterations, seed, block_rows, MedoidInitialization::Random)
}

/// Fit from k rows chosen by uniform sampling or exact greedy BUILD.
/// BUILD repeatedly adds the original row minimizing the complete assignment
/// objective, with lowest-row-ID ties. It can improve the starting solution at
/// up to O(k*n²) initialization cost without storing a distance matrix.
/// Initialization and all alternating updates share one pinned snapshot and
/// one root metric seed. The iteration count includes only update rounds;
/// zero returns the selected initial medoids and their assignment.
pub fn k_medoids_file_with_init(
    path: impl AsRef<Path>, k: usize, max_iterations: usize, seed: Option<u64>, block_rows: usize,
    initialization: MedoidInitialization,
) -> io::Result<KMedoidsResult> {
    validate_block_rows(block_rows)?;
    let (mut source, reader) = PinnedSnapshot::open(path)?;
    if k == 0 || k > source.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "k must be between 1 and the number of rows"));
    }
    source.drain_pass(reader, block_rows)?;
    let seed = seed.unwrap_or_else(rand::random);
    let initial = initialize(&mut source, k, seed, block_rows, initialization)?;
    fit(&mut source, &initial, max_iterations, seed, block_rows)
}

// Partial Fisher–Yates on a virtual identity permutation. Keep only the
// positions whose values changed, so a huge population costs O(k) space.
// Each draw removes one uniformly chosen member of the shrinking prefix.
pub(super) fn sample_initial(rows: usize, k: usize, seed: u64) -> io::Result<Vec<usize>> {
    debug_assert!(k <= rows);
    const INITIALIZATION_STREAM: u64 = 0x4b4d_4544_494e_4954;
    let mut rng = StdRng::seed_from_u64(crate::stats::derive_seed(seed, INITIALIZATION_STREAM, 0));
    let mut sample = Vec::new();
    sample.try_reserve_exact(k).map_err(allocation)?;
    let mut swapped = HashMap::new();
    for tail in (rows - k..rows).rev() {
        let pick = rng.gen_range(0..=tail);
        sample.push(swapped.remove(&pick).unwrap_or(pick));
        if pick != tail {
            let last = swapped.remove(&tail).unwrap_or(tail);
            swapped.try_reserve(1).map_err(allocation)?;
            swapped.insert(pick, last);
        }
    }
    Ok(sample)
}

fn fit(
    source: &mut PinnedSnapshot, initial_medoids: &[usize], max_iterations: usize,
    seed: u64, block_rows: usize,
) -> io::Result<KMedoidsResult> {
    let (labels, inertia) = assign(source, initial_medoids, seed, block_rows)?;
    let mut result = KMedoidsResult {
        medoids: initial_medoids.to_vec(), labels, inertia, iterations: 0, converged: false, seed,
    };
    for _ in 0..max_iterations {
        result.iterations += 1;
        let members = Members::from_slots(std::mem::take(&mut result.labels), result.medoids.len());
        let next = medoid_update(source, &members, Some(&result.medoids), seed, block_rows)?;
        if next == result.medoids {
            result.labels = members.group_of;
            result.converged = true;
            break;
        }
        let (labels, inertia) = assign(source, &next, seed, block_rows)?;
        result.converged = labels == members.group_of;
        result.medoids = next;
        result.labels = labels;
        result.inertia = inertia;
        if result.converged { break; }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimilarityMeasure;
    use ndarray::array;
    use std::fs;

    #[test]
    fn initialization_samples_without_population_sized_storage() {
        for rows in [1, 2, 11, usize::MAX] {
            for k in 1..=rows.min(11) {
                let mut sample = sample_initial(rows, k, 53).unwrap();
                assert_eq!(sample, sample_initial(rows, k, 53).unwrap());
                assert!(sample.iter().all(|&id| id < rows));
                sample.sort_unstable();
                sample.dedup();
                assert_eq!(sample.len(), k);
            }
        }
        assert_eq!(sample_initial(usize::MAX, usize::MAX, 7).unwrap_err().kind(),
                   io::ErrorKind::OutOfMemory);
    }

    #[test]
    fn alternating_fit_uses_the_pinned_file_across_updates() {
        let dir = std::env::temp_dir().join(format!("fvs-fit-pin-{}", rand::random::<u64>()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("index.fvs");
        let moved = dir.join("original.fvs");
        let original = SimilarityIndex::new(array![[1.,0.], [1.,0.1], [1.,0.2], [0.,1.], [0.1,1.]],
                                           SimilarityMeasure::CosineSimilarity);
        let replacement = SimilarityIndex::new(array![[1.,0.], [0.,1.], [0.,1.], [1.,0.], [1.,0.]],
                                              SimilarityMeasure::CosineSimilarity);
        original.save(&path).unwrap();
        let expected = k_medoids_file(&path, &[0,1], 8, Some(9), 1).unwrap();
        let (mut source, reader) = PinnedSnapshot::open(&path).unwrap();
        source.drain_pass(reader, 2).unwrap();
        fs::rename(&path, &moved).unwrap();
        replacement.save(&path).unwrap();
        let pinned = fit(&mut source, &[0,1], 8, 9, 2).unwrap();
        assert_eq!((pinned.medoids, pinned.labels, pinned.inertia),
                   (expected.medoids, expected.labels, expected.inertia));
        replacement.write_to(fs::File::create(&moved).unwrap()).unwrap();
        assert_eq!(fit(&mut source, &[0,1], 8, 9, 2).unwrap_err().kind(), io::ErrorKind::InvalidData);
        drop(source);
        fs::remove_dir_all(dir).unwrap();
    }
}
