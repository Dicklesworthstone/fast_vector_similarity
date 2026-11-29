//! Parallel query-to-corpus scoring and bounded-storage exact top-k search.

use crate::cosine::PreparedCosine;
use crate::{score_similarity, SimilarityMeasure};
use ndarray::{Array1, Array2, ArrayView1};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const BATCH_STREAM: u64 = 0x4241_5443_485f_524f;

/// A finite-scoring corpus row returned by [`top_k_similarity`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityMatch {
    pub index: usize,
    pub score: f64,
}

pub(crate) struct QueryScorer<'a> {
    query: &'a Array1<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
    cosine: Option<PreparedCosine>,
    pub(crate) valid_query: bool,
}

impl<'a> QueryScorer<'a> {
    pub(crate) fn new(
        query: &'a Array1<f64>,
        measure: SimilarityMeasure,
        seed: Option<u64>,
    ) -> Self {
        let cosine = if measure == SimilarityMeasure::CosineSimilarity {
            PreparedCosine::new(query.iter().copied())
        } else {
            None
        };
        let valid_query = if measure == SimilarityMeasure::CosineSimilarity {
            cosine.is_some()
        } else {
            !query.is_empty() && query.iter().all(|value| value.is_finite())
        };
        Self {
            query,
            measure,
            seed,
            cosine,
            valid_query,
        }
    }

    pub(crate) fn score(
        &self,
        index: usize,
        candidate: ArrayView1<'_, f64>,
        cosine_norm: Option<f64>,
    ) -> f64 {
        if self.measure == SimilarityMeasure::CosineSimilarity {
            return self
                .cosine
                .as_ref()
                .map_or(f64::NAN, |query| match cosine_norm {
                    Some(norm) => query.score_prepared(candidate.iter().copied(), norm),
                    None => query.score(candidate.iter().copied()),
                });
        }
        let seed = self
            .seed
            .map(|seed| crate::stats::derive_seed(seed, BATCH_STREAM, index as u64));
        score_similarity(self.query, &candidate.to_owned(), self.measure, seed)
    }
}

/// Score each candidate row against a query, retaining original corpus order.
///
/// The number of matrix columns must equal the query length. All ndarray
/// layouts, including reversed or strided axes, are read in logical order.
/// Undefined scores remain NaN at their original indices; a non-finite query
/// makes every score NaN. Empty corpora return an empty vector.
///
/// A seed assigns a distinct deterministic stream to each original row index,
/// independent of Rayon worker scheduling. The same seed and corpus produce
/// matching scores in this function and [`top_k_similarity`]. Reordering the
/// corpus changes the random streams assigned to its rows. Cosine prepares the
/// query once and borrows each candidate without allocating a row copy.
pub fn batch_similarity(
    query: &Array1<f64>,
    candidates: &Array2<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
) -> Vec<f64> {
    assert_eq!(
        query.len(),
        candidates.ncols(),
        "Candidate dimensions must match the query"
    );
    if candidates.nrows() == 0 {
        return Vec::new();
    }
    let scorer = QueryScorer::new(query, measure, seed);
    if !scorer.valid_query {
        return vec![f64::NAN; candidates.nrows()];
    }
    (0..candidates.nrows())
        .into_par_iter()
        .map(|index| scorer.score(index, candidates.row(index), None))
        .collect()
}

// The heap head is the worst retained match: smaller scores and, for equal
// scores, larger original indices. Only finite scores enter this type.
#[derive(Clone, Copy, Debug, PartialEq)]
struct RankedMatch(SimilarityMatch);

impl Eq for RankedMatch {}

impl PartialOrd for RankedMatch {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RankedMatch {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .score
            .partial_cmp(&self.0.score)
            .expect("Only finite scores are ranked")
            .then_with(|| self.0.index.cmp(&other.0.index))
    }
}

fn retain_best(heap: &mut BinaryHeap<RankedMatch>, candidate: RankedMatch, k: usize) {
    if heap.len() < k {
        heap.push(candidate);
    } else if heap.peek().is_some_and(|worst| candidate < *worst) {
        *heap.peek_mut().expect("A full heap is nonempty") = candidate;
    }
}

/// Return at most `k` finite-scoring corpus rows, ordered by descending score.
/// Equal scores are ordered by ascending original row index. Undefined scores
/// are excluded, so an invalid query or entirely undefined corpus returns no
/// matches. A zero `k` or an empty corpus returns no matches, but dimensions must
/// still agree. All metrics use the convention that larger scores rank first.
///
/// This is an exact scan of the selected metric, including that metric's own
/// documented approximation or randomization. It does not materialize a score
/// vector or sort the entire corpus. At most one bounded heap per Rayon worker
/// is built, using O(workers * min(k, rows)) result storage and O(rows * log k)
/// selection time in addition to scoring. Query and row working storage is
/// additional. Seeds and array layout follow [`batch_similarity`].
pub fn top_k_similarity(
    query: &Array1<f64>,
    candidates: &Array2<f64>,
    k: usize,
    measure: SimilarityMeasure,
    seed: Option<u64>,
) -> Vec<SimilarityMatch> {
    assert_eq!(
        query.len(),
        candidates.ncols(),
        "Candidate dimensions must match the query"
    );
    let rows = candidates.nrows();
    let k = k.min(rows);
    if k == 0 {
        return Vec::new();
    }
    let scorer = QueryScorer::new(query, measure, seed);
    if !scorer.valid_query {
        return Vec::new();
    }
    select_top_k(rows, k, true, |index| {
        scorer.score(index, candidates.row(index), None)
    })
}

/// Shared exact selection for raw and prepared corpora. A multi-query caller
/// can scan each query serially while parallelizing a bounded number of query
/// chunks, avoiding one worker-sized collection of heaps per query.
pub(crate) fn select_top_k(
    rows: usize,
    k: usize,
    parallel: bool,
    score: impl Fn(usize) -> f64 + Sync,
) -> Vec<SimilarityMatch> {
    let k = k.min(rows);
    if k == 0 {
        return Vec::new();
    }
    let workers = if parallel {
        rayon::current_num_threads().min(rows)
    } else {
        1
    };
    let chunk = rows / workers;
    let remainder = rows % workers;
    let scan = |worker: usize| {
        // Balanced contiguous partitions avoid creating a heap per row or
        // a potentially unbounded number of Rayon split-task heaps.
        let start = worker * chunk + worker.min(remainder);
        let end = start + chunk + usize::from(worker < remainder);
        let mut heap = BinaryHeap::with_capacity(k.min(end - start));
        for index in start..end {
            let score = score(index);
            if score.is_finite() {
                retain_best(&mut heap, RankedMatch(SimilarityMatch { index, score }), k);
            }
        }
        heap
    };
    let heap = if workers == 1 {
        scan(0)
    } else {
        (0..workers)
            .into_par_iter()
            .map(scan)
            .reduce(BinaryHeap::new, |mut left, right| {
                for candidate in right {
                    retain_best(&mut left, candidate, k);
                }
                left
            })
    };
    let mut matches: Vec<_> = heap.into_iter().map(|entry| entry.0).collect();
    matches.sort_unstable_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .expect("Only finite scores are ranked")
            .then_with(|| left.index.cmp(&right.index))
    });
    matches
}
