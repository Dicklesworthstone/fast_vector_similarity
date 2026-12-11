//! Sampled PAM fits selected by their full-corpus k-medoids objective.

use super::{
    allocation,
    anchors::read_anchors,
    cluster_medoids::{assign, sample_initial},
    file_tiles::validate_block_rows,
    invalid,
    k_medoids_build::{build_sample, MedoidInitialization},
    pinned::PinnedSnapshot,
};
use rayon::prelude::*;
use std::{io, path::Path};

/// Best full-corpus assignment among independently sampled PAM fits.
#[derive(Debug)]
pub struct ClaraResult {
    /// Original medoid row IDs in ascending order.
    pub medoids: Vec<usize>,
    /// Cluster slot for every original row, indexing `medoids`.
    pub labels: Vec<usize>,
    /// Full-corpus distance sum in original row order.
    pub inertia: f64,
    /// Root seed used for pair scores and independent sampling streams.
    pub seed: u64,
    /// Zero-based sampling round whose medoids won the full-corpus comparison.
    pub best_round: usize,
    /// Number of independent samples fitted and evaluated.
    pub sampling_rounds: usize,
    /// Number of distinct original rows in each sample.
    pub sample_size: usize,
    /// Distance sum over the winning sample, in original row order.
    pub sample_inertia: f64,
    /// Number of PAM swap rounds attempted on the winning sample.
    pub sample_iterations: usize,
    /// Whether the winning sample has no improving single-medoid replacement.
    /// This does not claim convergence of PAM on the complete corpus.
    pub sample_converged: bool,
}

// Keep the sampling stream separate from both metric seeds and the existing
// medoid initialization stream. The first k draws initialize this sample's fit.
fn sample(rows: usize, count: usize, seed: u64, round: usize) -> io::Result<Vec<usize>> {
    const CLARA_SAMPLING_STREAM: u64 = 0x434c_4152_4153_414d;
    sample_initial(
        rows,
        count,
        crate::stats::derive_seed(seed, CLARA_SAMPLING_STREAM, round as u64),
    )
}

// The matrix is indexed by sample positions, but no positions are ever used
// as metric seed identities. Every query and candidate retains its original ID.
fn sample_distances(
    source: &mut PinnedSnapshot,
    ids: &[usize],
    seed: u64,
    block_rows: usize,
) -> io::Result<Vec<f64>> {
    let count = ids
        .len()
        .checked_mul(ids.len())
        .filter(|&count| count <= isize::MAX as usize / std::mem::size_of::<f64>())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "sample distance matrix is too large",
            )
        })?;
    let mut distances = Vec::new();
    distances.try_reserve_exact(count).map_err(allocation)?;
    distances.resize(count, 0.0);
    let mut queries = source.reader()?;
    for (batch, query_ids) in ids.chunks(block_rows).enumerate() {
        let query_start = batch * block_rows;
        let anchors = read_anchors(&mut queries, query_ids, seed, block_rows)?;
        let mut candidates = source.reader()?;
        let mut column = query_start + 1;
        while column < ids.len() {
            let first = ids[column];
            let next = candidates.len() - candidates.remaining_rows();
            PinnedSnapshot::skip_rows(&mut candidates, first - next, block_rows)?;
            let run = ids[column..]
                .windows(2)
                .take(block_rows - 1)
                .take_while(|pair| pair[1] == pair[0] + 1)
                .count()
                + 1;
            let block = candidates.read_chunk(run)?;
            let values: Vec<Vec<f64>> = anchors
                .par_iter()
                .enumerate()
                .map(|(local, anchor)| {
                    let start = column.max(query_start + local + 1);
                    (start..column + run)
                        .map(|peer| anchor.distance(&block, peer - column, ids[peer], None))
                        .collect()
                })
                .collect();
            for (local, values) in values.into_iter().enumerate() {
                let row = query_start + local;
                let start = column.max(row + 1);
                for (peer, value) in (start..column + run).zip(values) {
                    if !value.is_finite() {
                        return Err(invalid(&format!(
                            "undefined CLARA sample distance for rows {} and {}",
                            ids[row], ids[peer]
                        )));
                    }
                    distances[row * ids.len() + peer] = value;
                    distances[peer * ids.len() + row] = value;
                }
            }
            column += run;
        }
        source.drain_pass(candidates, block_rows)?;
    }
    source.drain_pass(queries, block_rows)?;
    Ok(distances)
}

#[derive(Clone, Copy)]
struct Nearest {
    slot: usize,
    first: f64,
    second: f64,
}

fn nearest_two(distances: &[f64], rows: usize, medoids: &[usize]) -> Vec<Nearest> {
    (0..rows)
        .map(|row| {
            let mut best = Nearest {
                slot: usize::MAX,
                first: f64::INFINITY,
                second: f64::INFINITY,
            };
            for (slot, &medoid) in medoids.iter().enumerate() {
                let distance = distances[row * rows + medoid];
                if distance < best.first
                    || (distance == best.first
                        && (row == medoid
                            || (row != medoids[best.slot] && medoid < medoids[best.slot])))
                {
                    best.second = best.first;
                    best.first = distance;
                    best.slot = slot;
                } else if distance < best.second {
                    best.second = distance;
                }
            }
            best
        })
        .collect()
}

struct SampleFit {
    medoids: Vec<usize>,
    inertia: f64,
    iterations: usize,
    converged: bool,
}

fn fit_sample(distances: &[f64], ids: &[usize], initial: &[usize], limit: usize) -> SampleFit {
    let mut medoids: Vec<_> = initial
        .iter()
        .map(|id| ids.binary_search(id).unwrap())
        .collect();
    let mut nearest = nearest_two(distances, ids.len(), &medoids);
    let mut inertia = nearest.iter().map(|row| row.first).sum();
    let mut iterations = 0;
    let mut converged = false;
    for _ in 0..limit {
        iterations += 1;
        let mut best: Option<(f64, usize, usize)> = None;
        for incoming in 0..ids.len() {
            if medoids.contains(&incoming) {
                continue;
            }
            for slot in 0..medoids.len() {
                let mut cost = 0.0;
                for (row, current) in nearest.iter().enumerate() {
                    let remaining = if slot == current.slot {
                        current.second
                    } else {
                        current.first
                    };
                    cost += remaining.min(distances[row * ids.len() + incoming]);
                }
                if cost >= inertia {
                    continue;
                }
                if best.is_none_or(|(old_cost, old_incoming, old_slot)| {
                    cost.total_cmp(&old_cost)
                        .then(incoming.cmp(&old_incoming))
                        .then(medoids[slot].cmp(&medoids[old_slot]))
                        .is_lt()
                }) {
                    best = Some((cost, incoming, slot));
                }
            }
        }
        let Some((cost, incoming, slot)) = best else {
            converged = true;
            break;
        };
        medoids[slot] = incoming;
        nearest = nearest_two(distances, ids.len(), &medoids);
        inertia = nearest.iter().map(|row| row.first).sum();
        debug_assert_eq!(inertia, cost);
    }
    let mut medoids: Vec<_> = medoids.into_iter().map(|slot| ids[slot]).collect();
    medoids.sort_unstable();
    SampleFit {
        medoids,
        inertia,
        iterations,
        converged,
    }
}

/// Fit k-medoids using independently sampled PAM fits (CLARA-style search).
///
/// Each round samples `sample_size` original rows uniformly without replacement,
/// initializes its k medoids from the first k draws, and fits exact PAM on that
/// sample. It then assigns every corpus row to those medoids using bounded
/// snapshot scans. The lowest full-corpus inertia wins; ties favor the
/// lexicographically smallest sorted medoid IDs, then the earliest round.
///
/// Sampling has its own derived seed stream. Metric scores always retain the
/// root seed and original row identities, so sampled distances match entries
/// in the original corpus's dense pairwise matrix, including random metrics.
/// Sample objective sums follow sorted original row order. The result's medoids
/// are sorted and labels index that order. Medoids own their rows; other
/// assignment ties favor the lowest original medoid ID.
///
/// Require 1 <= k <= sample_size <= n and positive `sampling_rounds` and
/// `block_rows`. `max_iterations` limits attempted PAM rounds per sample;
/// zero evaluates each sample's initial k medoids. `sample_converged` describes
/// only the winning sample. Sampling does not certify a full-corpus local or
/// global optimum. Increasing the sample or number of rounds explores more
/// candidate medoid sets at additional cost.
///
/// Sampled distinct distances and full-corpus assignment distances must be
/// finite. When sample_size == k, every sampled row is already a medoid and
/// no sample pairs need scoring. When k == n, even undefined vectors can each
/// own a singleton cluster. Every scan validates the same pinned snapshot.
///
/// With sample size s, the method retains O(n + s² + b*d) memory plus metric
/// scratch, including full-corpus labels, sample distances, and bounded
/// prepared rows. Each sampling round scores at most s*(s-1)/2 sampled pairs
/// plus n*k assignment pairs. PAM rounds reuse that sample matrix without
/// rescoring; each requires O(s*k*(s-k)) objective additions. The full corpus
/// is never loaded or prepared in memory. Scattered sampled rows still require
/// decoding and validating intervening snapshot records during bounded scans.
pub fn k_medoids_clara_file(
    path: impl AsRef<Path>,
    k: usize,
    sample_size: usize,
    sampling_rounds: usize,
    max_iterations: usize,
    seed: Option<u64>,
    block_rows: usize,
) -> io::Result<ClaraResult> {
    k_medoids_clara_file_with_init(
        path, k, sample_size, sampling_rounds, max_iterations, seed, block_rows,
        MedoidInitialization::Random,
    )
}

/// CLARA with uniform-draw or greedy BUILD initialization of each sample.
/// The samples and their original-ID metric scores are identical for both
/// methods. Build selects representatives using the already cached sample
/// matrix, adding O(k*s²) objective additions per sample without extra pair
/// scoring. Sample costs are summed in original row order and ties favor the
/// lowest original row ID. Reported sample iterations and convergence describe
/// only the following PAM swap rounds; max_iterations=0 evaluates BUILD alone.
/// Increasing sampling_rounds retains the earlier candidate sequence.
pub fn k_medoids_clara_file_with_init(
    path: impl AsRef<Path>,
    k: usize,
    sample_size: usize,
    sampling_rounds: usize,
    max_iterations: usize,
    seed: Option<u64>,
    block_rows: usize,
    initialization: MedoidInitialization,
) -> io::Result<ClaraResult> {
    validate_block_rows(block_rows)?;
    if k == 0 || sample_size < k || sampling_rounds == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "require 1 <= k <= sample_size and sampling_rounds >= 1",
        ));
    }
    if sample_size > k
        && sample_size
            .checked_mul(sample_size)
            .is_none_or(|count| count > isize::MAX as usize / std::mem::size_of::<f64>())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "sample distance matrix is too large",
        ));
    }
    let (mut source, reader) = PinnedSnapshot::open(path)?;
    if sample_size > source.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "sample_size exceeds the number of rows",
        ));
    }
    source.drain_pass(reader, block_rows)?;
    let seed = seed.unwrap_or_else(rand::random);
    let mut best: Option<ClaraResult> = None;
    for round in 0..sampling_rounds {
        let mut ids = sample(source.len(), sample_size, seed, round)?;
        let mut initial = ids[..k].to_vec();
        ids.sort_unstable();
        let fit = if sample_size == k {
            SampleFit {
                medoids: ids,
                inertia: 0.0,
                iterations: usize::from(max_iterations != 0),
                converged: max_iterations != 0,
            }
        } else {
            let distances = sample_distances(&mut source, &ids, seed, block_rows)?;
            if initialization == MedoidInitialization::Build {
                initial = build_sample(&distances, &ids, k);
            }
            fit_sample(&distances, &ids, &initial, max_iterations)
        };
        let (labels, inertia) = assign(&mut source, &fit.medoids, seed, block_rows)?;
        if best.as_ref().is_none_or(|current| {
            inertia
                .total_cmp(&current.inertia)
                .then(fit.medoids.cmp(&current.medoids))
                .is_lt()
        }) {
            best = Some(ClaraResult {
                medoids: fit.medoids,
                labels,
                inertia,
                seed,
                best_round: round,
                sampling_rounds,
                sample_size,
                sample_inertia: fit.inertia,
                sample_iterations: fit.iterations,
                sample_converged: fit.converged,
            });
        }
    }
    Ok(best.expect("positive sampling_rounds always evaluates a fit"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SimilarityIndex, SimilarityMeasure};
    use ndarray::Array2;
    use std::fs;

    #[test]
    fn samples_have_distinct_original_rows_and_separate_round_streams() {
        let first = sample(usize::MAX, 31, 17, 0).unwrap();
        assert_eq!(first, sample(usize::MAX, 31, 17, 0).unwrap());
        assert_ne!(first, sample(usize::MAX, 31, 17, 1).unwrap());
        assert_ne!(first, sample(usize::MAX, 31, 18, 0).unwrap());
        let mut sorted = first.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), first.len());
        assert!(sorted.iter().all(|&row| row < usize::MAX));
    }

    fn dense_assignment(
        distances: &Array2<f64>,
        rows: &[usize],
        medoids: &[usize],
    ) -> (Vec<usize>, f64) {
        let mut inertia = 0.0;
        let labels = rows
            .iter()
            .map(|&row| {
                let slot = medoids
                    .iter()
                    .position(|&medoid| medoid == row)
                    .unwrap_or_else(|| {
                        (0..medoids.len())
                            .min_by(|&a, &b| {
                                distances[(row, medoids[a])]
                                    .total_cmp(&distances[(row, medoids[b])])
                                    .then(medoids[a].cmp(&medoids[b]))
                            })
                            .unwrap()
                    });
                inertia += distances[(row, medoids[slot])];
                slot
            })
            .collect();
        (labels, inertia)
    }

    // Recompute every trial assignment directly on the original full matrix.
    // Sampling is shared to identify the experiment; fitting and evaluation
    // deliberately do not use sample matrices, nearest caches, or fit_sample.
    fn dense_sample_fit(
        distances: &Array2<f64>,
        rows: &[usize],
        initial: &[usize],
        limit: usize,
    ) -> SampleFit {
        let mut medoids = initial.to_vec();
        let mut inertia = dense_assignment(distances, rows, &medoids).1;
        let mut iterations = 0;
        let mut converged = false;
        for _ in 0..limit {
            iterations += 1;
            let mut best: Option<(f64, usize, usize, Vec<usize>)> = None;
            for &incoming in rows {
                if medoids.contains(&incoming) {
                    continue;
                }
                for (slot, &outgoing) in medoids.iter().enumerate() {
                    let mut proposal = medoids.clone();
                    proposal[slot] = incoming;
                    let cost = dense_assignment(distances, rows, &proposal).1;
                    if cost >= inertia {
                        continue;
                    }
                    if best
                        .as_ref()
                        .is_none_or(|(old_cost, old_incoming, old_outgoing, _)| {
                            cost.total_cmp(old_cost)
                                .then(incoming.cmp(old_incoming))
                                .then(outgoing.cmp(old_outgoing))
                                .is_lt()
                        })
                    {
                        best = Some((cost, incoming, outgoing, proposal));
                    }
                }
            }
            match best {
                None => {
                    converged = true;
                    break;
                }
                Some((cost, _, _, proposal)) => {
                    medoids = proposal;
                    inertia = cost;
                }
            }
        }
        medoids.sort_unstable();
        SampleFit {
            medoids,
            inertia,
            iterations,
            converged,
        }
    }

    #[test]
    fn build_samples_keep_original_ids_and_match_dense_greedy_selection() {
        let path = std::env::temp_dir().join(format!("fvs-clara-build-{}.fvs", rand::random::<u64>()));
        let population: Vec<_> = (0..9).collect();
        for metric in SimilarityMeasure::ALL {
            let dimensions = if metric == SimilarityMeasure::ApproximateDistanceCorrelation { 1023 } else { 41 };
            let rows = Array2::from_shape_fn((9, dimensions), |(r, c)| {
                ((c * c + (r + 3) * c + r * 31 + c / (r + 1)) % 149) as f64
            });
            let index = SimilarityIndex::new(rows, metric);
            index.save(&path).unwrap();
            let seed = 461;
            let full = index.pairwise_distances(Some(seed));
            let mut expected: Option<(f64, Vec<usize>, Vec<usize>, f64, usize)> = None;
            for round in 0..2 {
                let mut sampled = sample(9, 5, seed, round).unwrap();
                sampled.sort_unstable();
                let mut initial = Vec::new();
                for _ in 0..2 {
                    let incoming = sampled.iter().copied().filter(|row| !initial.contains(row)).map(|row| {
                        let mut proposed = initial.clone();
                        proposed.push(row);
                        (dense_assignment(&full, &sampled, &proposed).1, row)
                    }).min_by(|(a_cost, a), (b_cost, b)| a_cost.total_cmp(b_cost).then(a.cmp(b))).unwrap().1;
                    initial.push(incoming);
                }
                let (mut source, reader) = PinnedSnapshot::open(&path).unwrap();
                source.drain_pass(reader, 2).unwrap();
                let cached = sample_distances(&mut source, &sampled, seed, 2).unwrap();
                assert_eq!(build_sample(&cached, &sampled, 2), initial, "{metric:?}, round {round}");
                initial.sort_unstable();
                let sample_cost = dense_assignment(&full, &sampled, &initial).1;
                let (labels, full_cost) = dense_assignment(&full, &population, &initial);
                if expected.as_ref().is_none_or(|(cost, medoids, _, _, _)| {
                    full_cost.total_cmp(cost).then(initial.cmp(medoids)).is_lt()
                }) {
                    expected = Some((full_cost, initial, labels, sample_cost, round));
                }
            }
            let (cost, medoids, labels, sample_cost, round) = expected.unwrap();
            let actual = k_medoids_clara_file_with_init(
                &path, 2, 5, 2, 0, Some(seed), 3, MedoidInitialization::Build,
            ).unwrap();
            assert_eq!(actual.medoids, medoids, "{metric:?}");
            assert_eq!(actual.labels, labels);
            assert_eq!(actual.inertia.to_bits(), cost.to_bits());
            assert_eq!(actual.sample_inertia.to_bits(), sample_cost.to_bits());
            assert_eq!(actual.best_round, round);
            assert_eq!(actual.sample_iterations, 0);
            assert!(!actual.sample_converged);
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn sampled_fits_match_original_dense_scores_and_best_full_corpus_objective() {
        let path =
            std::env::temp_dir().join(format!("fvs-clara-oracle-{}.fvs", rand::random::<u64>()));
        let population: Vec<_> = (0..9).collect();
        for metric in SimilarityMeasure::ALL {
            let dimensions = if metric == SimilarityMeasure::ApproximateDistanceCorrelation {
                1023
            } else {
                41
            };
            let rows = Array2::from_shape_fn((9, dimensions), |(r, c)| {
                ((c * c + (r + 3) * c + r * 31 + c / (r + 1)) % 149) as f64
            });
            let index = SimilarityIndex::new(rows, metric);
            index.save(&path).unwrap();
            let seed = 461;
            let full = index.pairwise_distances(Some(seed));
            let mut expected: Option<ClaraResult> = None;
            for round in 0..3 {
                let mut sampled = sample(9, 5, seed, round).unwrap();
                let initial = sampled[..2].to_vec();
                sampled.sort_unstable();
                let (mut source, reader) = PinnedSnapshot::open(&path).unwrap();
                source.drain_pass(reader, 2).unwrap();
                let extracted = sample_distances(&mut source, &sampled, seed, 2).unwrap();
                for (a, &row) in sampled.iter().enumerate() {
                    for (b, &column) in sampled.iter().enumerate() {
                        assert_eq!(
                            extracted[a * sampled.len() + b].to_bits(),
                            full[(row, column)].to_bits(),
                            "{metric:?}, sampled rows {row}, {column}"
                        );
                    }
                }
                let fit = dense_sample_fit(&full, &sampled, &initial, 20);
                let (labels, inertia) = dense_assignment(&full, &population, &fit.medoids);
                if expected.as_ref().is_none_or(|best| {
                    inertia
                        .total_cmp(&best.inertia)
                        .then(fit.medoids.cmp(&best.medoids))
                        .is_lt()
                }) {
                    expected = Some(ClaraResult {
                        medoids: fit.medoids,
                        labels,
                        inertia,
                        seed,
                        best_round: round,
                        sampling_rounds: 3,
                        sample_size: 5,
                        sample_inertia: fit.inertia,
                        sample_iterations: fit.iterations,
                        sample_converged: fit.converged,
                    });
                }
            }
            let expected = expected.unwrap();
            for block in [1, 3, 20] {
                let actual = k_medoids_clara_file(&path, 2, 5, 3, 20, Some(seed), block).unwrap();
                assert_eq!(
                    actual.medoids, expected.medoids,
                    "{metric:?}, block {block}"
                );
                assert_eq!(actual.labels, expected.labels);
                assert_eq!(actual.inertia.to_bits(), expected.inertia.to_bits());
                assert_eq!(
                    actual.sample_inertia.to_bits(),
                    expected.sample_inertia.to_bits()
                );
                assert_eq!(actual.best_round, expected.best_round);
                assert_eq!(actual.sample_iterations, expected.sample_iterations);
                assert_eq!(actual.sample_converged, expected.sample_converged);
            }
        }
        fs::remove_file(path).unwrap();
    }
}
