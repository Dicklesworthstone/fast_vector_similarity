//! Exact greedy medoid initialization over bounded scans of a saved snapshot.

use super::{
    allocation,
    anchors::read_anchors,
    cluster_medoids::{assign, sample_initial},
    file_tiles::validate_block_rows,
    invalid,
    pinned::PinnedSnapshot,
};
use crate::pairwise::prepare_pairwise_queries;
use rayon::prelude::*;
use std::{io, path::Path};

/// How a count-based medoid fit chooses its initial representatives.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MedoidInitialization {
    /// Uniform original rows without replacement, using a separate seed stream.
    #[default]
    Random,
    /// Greedily add the row minimizing the complete remaining assignment cost.
    Build,
}

/// Greedy BUILD representatives and their full-corpus initial assignment.
/// BUILD is initialization, so this result makes no convergence claim.
#[derive(Debug)]
pub struct MedoidBuildResult {
    /// Original row IDs in greedy selection order, or ascending order for k=n.
    pub medoids: Vec<usize>,
    /// Cluster slot for every original row, indexing `medoids`.
    pub labels: Vec<usize>,
    /// Sum of nearest-medoid distances in original row order.
    pub inertia: f64,
    /// Root seed used for pair scores throughout initialization and assignment.
    pub seed: u64,
}

fn undefined(a: usize, b: usize) -> io::Error {
    invalid(&format!(
        "undefined BUILD distance for rows {} and {}",
        a.min(b),
        a.max(b)
    ))
}

// Compare complete objectives, not regrouped improvement deltas: every sum
// visits original rows in exactly the same order as final assignment.
fn best_candidate(
    source: &mut PinnedSnapshot,
    selected: &[bool],
    nearest: &[f64],
    seed: u64,
    block_rows: usize,
) -> io::Result<usize> {
    let mut pending = (0..source.len()).filter(|&row| !selected[row]);
    let mut queries = source.reader()?;
    let mut best: Option<(f64, usize)> = None;
    loop {
        let ids: Vec<_> = pending.by_ref().take(block_rows).collect();
        if ids.is_empty() {
            break;
        }
        let anchors = read_anchors(&mut queries, &ids, seed, block_rows)?;
        let mut totals = vec![0.0; ids.len()];
        let last = ids[ids.len() - 1];
        let mut candidates = source.reader()?;
        let mut first = 0;
        while candidates.remaining_rows() != 0 {
            let block = candidates.read_chunk(block_rows)?;
            let scorers = (first < last).then(|| prepare_pairwise_queries(&block, first, seed));
            totals.par_iter_mut().zip(&anchors).try_for_each(|(sum, anchor)| {
                for local in 0..block.len() {
                    let row = first + local;
                    let distance = anchor.distance(&block, local, row, scorers.as_deref());
                    if !distance.is_finite() {
                        return Err(undefined(row, anchor.original));
                    }
                    *sum += nearest[row].min(distance);
                }
                Ok(())
            })?;
            first += block.len();
        }
        source.validate_pass(candidates)?;
        for (&row, cost) in ids.iter().zip(totals) {
            if best.is_none_or(|(old_cost, old_row)| {
                cost.total_cmp(&old_cost).then(row.cmp(&old_row)).is_lt()
            }) {
                best = Some((cost, row));
            }
        }
    }
    source.drain_pass(queries, block_rows)?;
    Ok(best.expect("BUILD always has an unselected candidate").1)
}

fn update_nearest(
    source: &mut PinnedSnapshot,
    nearest: &mut [f64],
    medoid: usize,
    seed: u64,
    block_rows: usize,
) -> io::Result<()> {
    let mut queries = source.reader()?;
    let anchors = read_anchors(&mut queries, &[medoid], seed, block_rows)?;
    source.drain_pass(queries, block_rows)?;
    let anchor = &anchors[0];
    let mut candidates = source.reader()?;
    let mut first = 0;
    while candidates.remaining_rows() != 0 {
        let block = candidates.read_chunk(block_rows)?;
        let scorers = (first < medoid).then(|| prepare_pairwise_queries(&block, first, seed));
        let end = first + block.len();
        nearest[first..end].par_iter_mut().enumerate().try_for_each(|(local, current)| {
            let row = first + local;
            let distance = anchor.distance(&block, local, row, scorers.as_deref());
            if !distance.is_finite() {
                return Err(undefined(row, medoid));
            }
            *current = (*current).min(distance);
            Ok(())
        })?;
        first = end;
    }
    source.validate_pass(candidates)
}

pub(super) fn build(
    source: &mut PinnedSnapshot,
    k: usize,
    seed: u64,
    block_rows: usize,
) -> io::Result<Vec<usize>> {
    debug_assert!(k > 0 && k <= source.len());
    let mut medoids = Vec::new();
    medoids.try_reserve_exact(k).map_err(allocation)?;
    // Each row can own its singleton even when all distinct distances are
    // undefined. There is no representative choice to make in this case.
    if k == source.len() {
        medoids.extend(0..source.len());
        return Ok(medoids);
    }
    let mut nearest = Vec::new();
    nearest.try_reserve_exact(source.len()).map_err(allocation)?;
    nearest.resize(source.len(), f64::INFINITY);
    let mut selected = Vec::new();
    selected.try_reserve_exact(source.len()).map_err(allocation)?;
    selected.resize(source.len(), false);
    for round in 0..k {
        let medoid = best_candidate(source, &selected, &nearest, seed, block_rows)?;
        selected[medoid] = true;
        medoids.push(medoid);
        if round + 1 < k {
            update_nearest(source, &mut nearest, medoid, seed, block_rows)?;
        }
    }
    Ok(medoids)
}

pub(super) fn initialize(
    source: &mut PinnedSnapshot,
    k: usize,
    seed: u64,
    block_rows: usize,
    initialization: MedoidInitialization,
) -> io::Result<Vec<usize>> {
    match initialization {
        MedoidInitialization::Random => sample_initial(source.len(), k, seed),
        MedoidInitialization::Build => build(source, k, seed, block_rows),
    }
}

// CLARA already retains the sample matrix. BUILD reuses those distances and
// original-ID ordering without scoring any additional metric pairs.
pub(super) fn build_sample(distances: &[f64], ids: &[usize], k: usize) -> Vec<usize> {
    let mut nearest = vec![f64::INFINITY; ids.len()];
    let mut selected = vec![false; ids.len()];
    let mut medoids = Vec::with_capacity(k);
    for _ in 0..k {
        let incoming = (0..ids.len()).filter(|&row| !selected[row]).map(|candidate| {
                let mut total = 0.0;
                for (row, &current) in nearest.iter().enumerate() {
                    total += current.min(distances[row * ids.len() + candidate]);
                }
                (total, candidate)
            }).min_by(|(a_cost, a), (b_cost, b)| {
                a_cost.total_cmp(b_cost).then(ids[*a].cmp(&ids[*b]))
            }).expect("BUILD always has an unselected sample candidate").1;
        selected[incoming] = true;
        medoids.push(ids[incoming]);
        for (row, current) in nearest.iter_mut().enumerate() {
            *current = (*current).min(distances[row * ids.len() + incoming]);
        }
    }
    medoids
}

/// Choose k initial medoids greedily using exact full-corpus objectives.
///
/// The first representative minimizes total distance to all rows. Each later
/// representative minimizes the remaining nearest-medoid distance sum. Costs
/// are accumulated in original row order; exact ties favor the lowest original
/// row ID. Pair scores retain the supplied root seed and original row identities.
/// Returned medoids are in selection order; each label indexes that order.
/// Medoids own their rows and other assignment ties favor the lowest medoid ID.
///
/// Require 1 <= k <= n and positive block_rows. Every distinct pair must have a
/// finite distance when k < n. With k == n, every row is returned in ascending
/// order without scoring pairs, allowing undefined singleton vectors. The
/// complete pinned snapshot is validated in either case.
///
/// BUILD is deterministic for a fixed seed, but is neither a converged PAM fit
/// nor a guarantee of the globally optimal k-medoids objective. It takes up to
/// O(k*n²) metric scores and additions, retaining O(n + b*d) memory plus metric
/// scratch for block size b and dimension d. No full distance matrix is kept.
/// For larger corpora, CLARA's Build option applies the same rule only to its
/// cached sample matrices. The resulting representatives can initialize either
/// alternating updates or PAM on this same snapshot.
pub fn k_medoids_build_file(
    path: impl AsRef<Path>,
    k: usize,
    seed: Option<u64>,
    block_rows: usize,
) -> io::Result<MedoidBuildResult> {
    validate_block_rows(block_rows)?;
    let (mut source, reader) = PinnedSnapshot::open(path)?;
    if k == 0 || k > source.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "k must be between 1 and the number of rows",
        ));
    }
    source.drain_pass(reader, block_rows)?;
    let seed = seed.unwrap_or_else(rand::random);
    let medoids = build(&mut source, k, seed, block_rows)?;
    let (labels, inertia) = assign(&mut source, &medoids, seed, block_rows)?;
    Ok(MedoidBuildResult { medoids, labels, inertia, seed })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SimilarityIndex, SimilarityMeasure};
    use ndarray::array;
    use std::fs;

    #[test]
    fn build_keeps_one_pinned_snapshot_and_rejects_in_place_mutation() {
        let dir = std::env::temp_dir().join(format!("fvs-build-pin-{}", rand::random::<u64>()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("index.fvs");
        let moved = dir.join("original.fvs");
        let original = SimilarityIndex::new(
            array![[1., 0.], [1., 0.1], [1., 0.2], [0., 1.], [0.1, 1.]],
            SimilarityMeasure::CosineSimilarity,
        );
        let replacement = SimilarityIndex::new(
            array![[1., 0.], [0., 1.], [0., 1.], [1., 0.], [1., 0.]],
            SimilarityMeasure::CosineSimilarity,
        );
        original.save(&path).unwrap();
        let expected = k_medoids_build_file(&path, 2, Some(9), 1).unwrap();
        let (mut source, reader) = PinnedSnapshot::open(&path).unwrap();
        source.drain_pass(reader, 2).unwrap();
        fs::rename(&path, &moved).unwrap();
        replacement.save(&path).unwrap();
        let medoids = build(&mut source, 2, 9, 2).unwrap();
        assert_eq!(medoids, expected.medoids);
        let (labels, inertia) = assign(&mut source, &medoids, 9, 2).unwrap();
        assert_eq!(labels, expected.labels);
        assert_eq!(inertia.to_bits(), expected.inertia.to_bits());
        replacement.write_to(fs::File::create(&moved).unwrap()).unwrap();
        assert_eq!(build(&mut source, 2, 9, 2).unwrap_err().kind(), io::ErrorKind::InvalidData);
        drop(source);
        fs::remove_dir_all(dir).unwrap();
    }
}
