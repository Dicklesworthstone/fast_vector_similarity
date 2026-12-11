//! Exact global medoid swaps over bounded scans of one saved snapshot.

use super::{
    allocation,
    anchors::read_anchors,
    cluster_medoids::KMedoidsResult,
    file_tiles::validate_block_rows,
    invalid,
    k_medoids_build::{initialize, MedoidInitialization},
    pinned::PinnedSnapshot,
};
use crate::pairwise::prepare_pairwise_queries;
use rayon::prelude::*;
use std::{io, path::Path};

#[derive(Clone, Copy)]
struct Nearest {
    slot: usize,
    first: f64,
    second: f64,
}

fn undefined(a: usize, b: usize) -> io::Error {
    invalid(&format!(
        "undefined PAM distance for rows {} and {}",
        a.min(b),
        a.max(b)
    ))
}

// Retaining two nearest distances makes every replacement objective available
// from one distance to the incoming row. In particular, removing a medoid
// needs its own row's distance to another medoid, so those pairs are scored too.
fn nearest_two(
    source: &mut PinnedSnapshot,
    medoids: &[usize],
    seed: u64,
    block_rows: usize,
) -> io::Result<Vec<Nearest>> {
    let mut nearest = Vec::new();
    nearest
        .try_reserve_exact(source.len())
        .map_err(allocation)?;
    nearest.resize(
        source.len(),
        Nearest {
            slot: usize::MAX,
            first: f64::INFINITY,
            second: f64::INFINITY,
        },
    );
    if medoids.len() == source.len() {
        for (slot, &row) in medoids.iter().enumerate() {
            nearest[row] = Nearest {
                slot,
                first: 0.0,
                second: f64::INFINITY,
            };
        }
        return Ok(nearest);
    }

    let mut ordered: Vec<_> = medoids
        .iter()
        .enumerate()
        .map(|(slot, &row)| (row, slot))
        .collect();
    ordered.sort_unstable();
    let mut query_reader = source.reader()?;
    for selected in ordered.chunks(block_rows) {
        let ids: Vec<_> = selected.iter().map(|&(row, _)| row).collect();
        let anchors = read_anchors(&mut query_reader, &ids, seed, block_rows)?;
        let last = ids[ids.len() - 1];
        let mut candidates = source.reader()?;
        let mut first = 0;
        while candidates.remaining_rows() != 0 {
            let block = candidates.read_chunk(block_rows)?;
            let scorers = (first < last).then(|| prepare_pairwise_queries(&block, first, seed));
            let end = first + block.len();
            nearest[first..end]
                .par_iter_mut()
                .enumerate()
                .try_for_each(|(local, best)| {
                    let row = first + local;
                    for (anchor, &(_, slot)) in anchors.iter().zip(selected) {
                        let distance = anchor.distance(&block, local, row, scorers.as_deref());
                        if !distance.is_finite() {
                            return Err(undefined(row, anchor.original));
                        }
                        // Medoids own their rows, even if another medoid has the
                        // same coordinates. Other ties favor the lowest row ID.
                        if distance < best.first || row == anchor.original {
                            best.second = best.first;
                            best.first = distance;
                            best.slot = slot;
                        } else if distance < best.second {
                            best.second = distance;
                        }
                    }
                    Ok(())
                })?;
            first = end;
        }
        source.validate_pass(candidates)?;
    }
    source.drain_pass(query_reader, block_rows)?;
    Ok(nearest)
}

#[derive(Clone, Copy)]
struct Swap {
    incoming: usize,
    slot: usize,
    inertia: f64,
}

// Accumulate complete objectives, rather than a subtraction of two nearly
// equal totals. Each slot sees rows in their original order, exactly as the
// final assignment does, independent of block boundaries and thread count.
fn best_swap(
    source: &mut PinnedSnapshot,
    medoids: &[usize],
    nearest: &[Nearest],
    inertia: f64,
    seed: u64,
    block_rows: usize,
) -> io::Result<Option<Swap>> {
    let mut sorted = medoids.to_vec();
    sorted.sort_unstable();
    let mut pending = (0..source.len()).filter(|row| sorted.binary_search(row).is_err());
    let mut queries = source.reader()?;
    let mut best: Option<Swap> = None;
    loop {
        let ids: Vec<_> = pending.by_ref().take(block_rows).collect();
        if ids.is_empty() {
            break;
        }
        let anchors = read_anchors(&mut queries, &ids, seed, block_rows)?;
        let mut totals = Vec::new();
        let count = ids
            .len()
            .checked_mul(medoids.len())
            .ok_or_else(|| allocation("PAM swap table is too large"))?;
        totals.try_reserve_exact(count).map_err(allocation)?;
        totals.resize(count, 0.0);
        let last = ids[ids.len() - 1];
        let mut candidates = source.reader()?;
        let mut first = 0;
        while candidates.remaining_rows() != 0 {
            let block = candidates.read_chunk(block_rows)?;
            let scorers = (first < last).then(|| prepare_pairwise_queries(&block, first, seed));
            totals
                .par_chunks_mut(medoids.len())
                .zip(&anchors)
                .try_for_each(|(costs, anchor)| {
                    for local in 0..block.len() {
                        let row = first + local;
                        let distance = anchor.distance(&block, local, row, scorers.as_deref());
                        if !distance.is_finite() {
                            return Err(undefined(row, anchor.original));
                        }
                        let current = nearest[row];
                        let retained = current.first.min(distance);
                        let removed = current.second.min(distance);
                        for (slot, sum) in costs.iter_mut().enumerate() {
                            *sum += if slot == current.slot {
                                removed
                            } else {
                                retained
                            };
                        }
                    }
                    Ok(())
                })?;
            first += block.len();
        }
        source.validate_pass(candidates)?;
        for (&incoming, costs) in ids.iter().zip(totals.chunks(medoids.len())) {
            for (slot, &cost) in costs.iter().enumerate() {
                if cost >= inertia {
                    continue;
                }
                let improve = best.is_none_or(|current| {
                    cost.total_cmp(&current.inertia)
                        .then(incoming.cmp(&current.incoming))
                        .then(medoids[slot].cmp(&medoids[current.slot]))
                        .is_lt()
                });
                if improve {
                    best = Some(Swap {
                        incoming,
                        slot,
                        inertia: cost,
                    });
                }
            }
        }
    }
    source.drain_pass(queries, block_rows)?;
    Ok(best)
}

fn fit(
    source: &mut PinnedSnapshot,
    initial: &[usize],
    max_iterations: usize,
    seed: u64,
    block_rows: usize,
) -> io::Result<KMedoidsResult> {
    let mut medoids = initial.to_vec();
    let mut nearest = nearest_two(source, &medoids, seed, block_rows)?;
    let mut inertia = nearest.iter().map(|row| row.first).sum();
    let mut iterations = 0;
    let mut converged = false;
    for _ in 0..max_iterations {
        iterations += 1;
        let Some(swap) = best_swap(source, &medoids, &nearest, inertia, seed, block_rows)? else {
            converged = true;
            break;
        };
        medoids[swap.slot] = swap.incoming;
        nearest = nearest_two(source, &medoids, seed, block_rows)?;
        inertia = nearest.iter().map(|row| row.first).sum();
        // Both computations add the same selected distance for every original
        // row, in the same order. A mismatch indicates a broken scoring contract.
        debug_assert_eq!(inertia, swap.inertia);
    }
    let labels = nearest.into_iter().map(|row| row.slot).collect();
    Ok(KMedoidsResult {
        medoids,
        labels,
        inertia,
        iterations,
        converged,
        seed,
    })
}

/// Fit k-medoids with exact global PAM replacement rounds on a saved index.
///
/// Each round evaluates every replacement of one current medoid by one
/// non-medoid, then performs the swap with the lowest complete objective if
/// it strictly decreases inertia. Equal objectives favor the lowest incoming
/// original row ID, then the lowest outgoing medoid ID. The incoming row
/// inherits the outgoing medoid's cluster slot. Medoids own their rows;
/// other equal assignment distances favor the lowest original medoid ID.
///
/// This can refine an alternating fit: pass that result's medoids and seed.
/// Convergence means no single replacement improves the objective, which is
/// a local optimum, not a guarantee of the globally best set of k medoids.
/// `max_iterations` counts attempted swap rounds. Zero returns only the
/// initial assignment with `converged=false`; reaching the limit likewise
/// does not claim convergence. Returned labels and inertia always describe
/// the returned medoids, including after the final permitted replacement.
///
/// Every distinct pair needed for nearest/second-nearest assignment or swap
/// evaluation must have a finite distance. For k < n this includes distances
/// between current medoids, unlike alternating updates. A completed swap
/// search checks every distinct pair. With k = n, no pair needs scoring.
/// The complete pinned snapshot is validated even when no swaps are possible.
///
/// Pair seeds and the distance convention match `pairwise_distances` using
/// original row identities. Full objectives are accumulated in original row
/// order, avoiding cancellation in swap deltas and preserving results across
/// block sizes. With n rows, k medoids, dimension d and block size b, a round
/// evaluates at most n*(n-k) pair scores, with O(n*k*(n-k)) cost additions and
/// O(n + b*k + b*d) working memory plus metric scratch. Accepted replacements
/// require a further n*k assignment scores. No all-pairs matrix is retained;
/// batches of up to b prospective medoids share each candidate-file scan.
pub fn k_medoids_pam_file(
    path: impl AsRef<Path>,
    initial_medoids: &[usize],
    max_iterations: usize,
    seed: Option<u64>,
    block_rows: usize,
) -> io::Result<KMedoidsResult> {
    validate_block_rows(block_rows)?;
    let (mut source, reader) = PinnedSnapshot::open(path)?;
    let mut ids = initial_medoids.to_vec();
    ids.sort_unstable();
    if ids.is_empty()
        || ids.last().is_some_and(|&id| id >= source.len())
        || ids.windows(2).any(|pair| pair[0] == pair[1])
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "initial_medoids must contain distinct, in-bounds row IDs and cannot be empty",
        ));
    }
    source.drain_pass(reader, block_rows)?;
    fit(
        &mut source,
        initial_medoids,
        max_iterations,
        seed.unwrap_or_else(rand::random),
        block_rows,
    )
}

/// Fit PAM from k uniformly sampled original rows without replacement.
/// Initialization uses the same independent seed stream as alternating
/// `k_medoids_file_with_k`. Passing the sampled IDs explicitly with the
/// reported seed reproduces the same pair scores and result.
pub fn k_medoids_pam_file_with_k(
    path: impl AsRef<Path>,
    k: usize,
    max_iterations: usize,
    seed: Option<u64>,
    block_rows: usize,
) -> io::Result<KMedoidsResult> {
    k_medoids_pam_file_with_init(
        path, k, max_iterations, seed, block_rows, MedoidInitialization::Random,
    )
}

/// Fit PAM from k rows chosen by uniform sampling or exact greedy BUILD.
/// BUILD adds the original row minimizing the complete remaining assignment
/// cost, with lowest-row-ID ties. Initialization can cost O(k*n²) scores and
/// additions but does not retain a full distance matrix. It shares one pinned
/// snapshot and metric seed with the PAM fit. The iteration count and convergence
/// flag describe PAM swap rounds only; zero returns the initial assignment.
pub fn k_medoids_pam_file_with_init(
    path: impl AsRef<Path>,
    k: usize,
    max_iterations: usize,
    seed: Option<u64>,
    block_rows: usize,
    initialization: MedoidInitialization,
) -> io::Result<KMedoidsResult> {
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
    let initial = initialize(&mut source, k, seed, block_rows, initialization)?;
    fit(&mut source, &initial, max_iterations, seed, block_rows)
}
