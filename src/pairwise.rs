//! Symmetric within-corpus similarity and dissimilarity matrices.

use crate::search::QueryScorer;
use crate::{SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use rayon::prelude::*;

// A separate row stream makes within-corpus pairs independent of the batch
// API's query grouping. QueryScorer then derives its existing candidate stream
// from the larger row index. Each unordered pair is evaluated only once.
const PAIRWISE_STREAM: u64 = 0x7061_6972_7769_7365;

/// Compute a symmetric square similarity matrix for rows of one corpus.
///
/// Entry (i, j), for i <= j, evaluates row i against row j and is copied
/// exactly to (j, i). This also guarantees symmetry for randomized statistics:
/// JSD's shuffled baseline need not otherwise agree when its inputs are
/// swapped, and independent distance-correlation subsamples need not agree.
/// The diagonal contains actual self-statistics, not a forced value of one.
/// Undefined scores, including invalid Rust rows, remain NaN.
///
/// An explicit seed assigns a reproducible stream to each unordered pair,
/// independently of worker count. Row positions determine streams, so changing
/// corpus order can change randomized values. These streams differ from
/// [`SimilarityIndex::scores_many`]; the existing batch/search APIs are unchanged.
/// Logical row and coordinate order is preserved for every ndarray layout.
///
/// Cosine, Spearman, NMI, and JSD reuse prepared corpus representations. Only
/// the upper triangle is scored. Storage is O(rows^2) for the output plus
/// O(rows * dimensions) for preparation and per-worker metric working storage.
/// No second quadratic matrix is allocated. The input is never modified.
pub fn pairwise_similarity(
    candidates: &Array2<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
) -> Array2<f64> {
    pairwise_matrix(candidates, measure, seed, false)
}

/// Compute a symmetric square dissimilarity matrix for clustering consumers.
///
/// Each off-diagonal entry is max(0, 1 - similarity), using exactly the same
/// upper-triangle statistic and seeded stream as [`pairwise_similarity`].
/// Clipping protects non-negativity when a statistic slightly exceeds one.
/// Undefined off-diagonal statistics remain NaN. Every diagonal entry is
/// explicitly +0.0, even if that row's self-statistic is undefined.
///
/// These are score complements, not universally mathematical distances: the
/// triangle inequality and separation of distinct rows are not guaranteed.
/// Signed correlations and cosine may produce dissimilarities up to two;
/// dependence statistics can identify inverse/nonlinear relationships as
/// similar. JSD and tied Hoeffding self-statistics need not equal one. Choose
/// the measure appropriate for the application, and handle NaN off-diagonal
/// entries before passing the matrix to a finite-distance consumer.
///
/// Preparation, layout, seed, and storage behavior match [`pairwise_similarity`].
pub fn pairwise_distances(
    candidates: &Array2<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
) -> Array2<f64> {
    pairwise_matrix(candidates, measure, seed, true)
}

fn pairwise_matrix(
    candidates: &Array2<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
    distances: bool,
) -> Array2<f64> {
    let rows = candidates.nrows();
    let mut output = Array2::zeros((rows, rows));
    if rows == 0 || (rows == 1 && distances) {
        return output;
    }
    let index = SimilarityIndex::new(candidates.to_owned(), measure);
    let seed = seed.unwrap_or_else(rand::random);
    let values = output.as_slice_mut().expect("new output has standard layout");
    let workers = rayon::current_num_threads().min(rows);
    let chunk_rows = rows / workers + usize::from(rows % workers != 0);
    // Bound the number of live query preparations, including when a metric
    // itself uses Rayon and suspends its caller while other tasks run.
    values
        .par_chunks_mut(chunk_rows * rows)
        .enumerate()
        .for_each(|(chunk, values)| {
            for (offset, row) in values.chunks_mut(rows).enumerate() {
                let i = chunk * chunk_rows + offset;
                let first = i + usize::from(distances);
                if first == rows {
                    continue;
                }
                let query = candidates.row(i).to_owned();
                let row_seed = crate::stats::derive_seed(seed, PAIRWISE_STREAM, i as u64);
                let scorer = QueryScorer::new(&query, measure, Some(row_seed));
                for (j, value) in row.iter_mut().enumerate().skip(first) {
                    let score = index.score(&scorer, j);
                    *value = if distances && score.is_finite() {
                        (1.0 - score).max(0.0)
                    } else {
                        score
                    };
                }
            }
        });
    // Every source entry is above the diagonal, and every destination is below
    // it. Mirror after parallel scoring without aliasing or unsafe access.
    for i in 1..rows {
        let (earlier, row_and_later) = values.split_at_mut(i * rows);
        for j in 0..i {
            row_and_later[j] = earlier[j * rows + i];
        }
    }
    output
}
