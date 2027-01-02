//! Symmetric within-corpus similarity and dissimilarity matrices.

use crate::search::{
    prepare_distance_candidates, prepare_query_batch, retain_best, sorted_matches,
    QueryScorer, RankedMatch,
};
use std::collections::BinaryHeap;
use crate::{SearchError, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use ndarray::Array2;
use rayon::prelude::*;
use std::{error::Error, fmt, iter::FusedIterator};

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
/// Cached query and candidate representations are reused where available.
/// Only the upper triangle is scored. Storage is O(rows^2) for the output plus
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

/// Compute one similarity for every distinct unordered pair of corpus rows.
///
/// The condensed result contains n * (n - 1) / 2 entries in upper-triangle row
/// order: (0, 1), (0, 2), ..., (0, n - 1), (1, 2), ..., (n - 2, n - 1).
/// Diagonal statistics are omitted. Empty and singleton corpora return an
/// empty vector. Undefined pair scores remain NaN.
///
/// With an explicit seed, every entry is bit-identical to the corresponding
/// upper-triangle entry of [`pairwise_similarity`], including randomized
/// measures. Logical array order, corpus preparation, and pair streams have the
/// same meaning. Output is still quadratic, but stores each pair only once:
/// no square matrix, diagonal, or mirrored triangle is ever allocated.
/// Parallel work is balanced by pair count, with at most one live query per
/// worker chunk plus the shared prepared corpus and metric working storage.
pub fn pairwise_similarity_condensed(
    candidates: &Array2<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
) -> Vec<f64> {
    pairwise_condensed(candidates, measure, seed, false)
}

/// Compute score-complement dissimilarities in condensed upper-triangle order.
///
/// The order matches SciPy's pdist/squareform convention, allowing consumers
/// such as hierarchical clustering to use the vector directly. Off-diagonal
/// values equal [`pairwise_distances`]: max(0, 1 - similarity), with NaN for
/// undefined scores. No diagonal entries are included. These score complements
/// retain the mathematical limitations documented by [`pairwise_distances`].
///
/// Preparation, seeded scores, and storage match
/// [`pairwise_similarity_condensed`]. No square intermediate is allocated.
pub fn pairwise_distances_condensed(
    candidates: &Array2<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
) -> Vec<f64> {
    pairwise_condensed(candidates, measure, seed, true)
}

/// Invalid configuration for a bounded pairwise iterator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PairwiseChunksError {
    /// Each nonempty chunk must be allowed to contain at least one pair.
    ZeroChunkSize,
    /// A requested chunk cannot be represented as one addressable f64 buffer.
    ChunkSizeOverflow,
    /// The number of distinct pairs cannot be represented by usize offsets.
    PairCountOverflow,
}

impl fmt::Display for PairwiseChunksError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::ZeroChunkSize => "chunk_size must be a positive integer",
            Self::ChunkSizeOverflow => "chunk_size exceeds addressable f64 buffer size",
            Self::PairCountOverflow => "condensed pair count exceeds usize offsets",
        })
    }
}

impl Error for PairwiseChunksError {}

/// Invalid position or span requested on a bounded pairwise traversal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PairwiseRangeError {
    /// Both endpoints must fit the triangle and start must not exceed end.
    OutOfBounds,
    /// The requested span exceeds the configured per-read output limit.
    ExceedsChunkSize,
}

impl fmt::Display for PairwiseRangeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::OutOfBounds => "expected 0 <= start <= stop <= total_pairs",
            Self::ExceedsChunkSize => "requested pair range exceeds chunk_size",
        })
    }
}

impl Error for PairwiseRangeError {}

/// An owned, bounded-output traversal of distinct unordered corpus pairs.
///
/// Each item is `(offset, values)`, where `offset` is the zero-based position
/// of the first value in the complete condensed result. Chunks are contiguous,
/// contain at most `chunk_size()` values, and omit all diagonal entries. An
/// explicit seed gives exactly the existing condensed values, independently
/// of chunk size and worker count. An omitted seed is drawn once when the
/// iterator is created, never separately for successive chunks.
///
/// Construction owns one prepared corpus. Iterators created from an index
/// share its immutable storage; no original raw corpus is retained alongside
/// cached coordinates, ranks, or histograms. Iteration allocates only the next
/// result chunk; the iterator never retains previously returned chunks or
/// allocates the complete pair output.
/// Storage is O(rows * dimensions + chunk_size), plus per-worker metric
/// working storage. Collecting the iterator or retaining all chunks naturally
/// requires quadratic output storage again. Each unordered pair is evaluated
/// once if the iterator is fully consumed, and stopping early avoids scoring
/// the remaining pairs. No work is performed after exhaustion.
///
/// Create this iterator with [`pairwise_similarity_chunks`] or
/// [`pairwise_distances_chunks`], or use the corresponding methods on an
/// existing [`SimilarityIndex`] to share its prepared storage.
pub struct PairwiseChunks {
    index: SimilarityIndex,
    seed: u64,
    distances: bool,
    chunk_size: usize,
    total: usize,
    offset: usize,
}

impl PairwiseChunks {
    fn new(
        candidates: Array2<f64>,
        measure: SimilarityMeasure,
        seed: Option<u64>,
        chunk_size: usize,
        distances: bool,
    ) -> Result<Self, PairwiseChunksError> {
        let total = Self::validate_shape(candidates.nrows(), chunk_size)?;
        let index = SimilarityIndex::new(candidates, measure);
        Ok(Self::with_index(index, seed, chunk_size, total, distances))
    }

    fn from_index(
        index: &SimilarityIndex,
        seed: Option<u64>,
        chunk_size: usize,
        distances: bool,
    ) -> Result<Self, PairwiseChunksError> {
        let total = Self::validate_shape(index.len(), chunk_size)?;
        Ok(Self::with_index(index.clone(), seed, chunk_size, total, distances))
    }

    fn validate_shape(rows: usize, chunk_size: usize) -> Result<usize, PairwiseChunksError> {
        if chunk_size == 0 {
            return Err(PairwiseChunksError::ZeroChunkSize);
        }
        if chunk_size > isize::MAX as usize / std::mem::size_of::<f64>() {
            return Err(PairwiseChunksError::ChunkSizeOverflow);
        }
        // Unlike a complete output buffer, the total needs to fit only in an
        // offset. It may exceed the addressable length of any single f64 Vec.
        pair_count(rows).ok_or(PairwiseChunksError::PairCountOverflow)
    }

    fn with_index(
        index: SimilarityIndex,
        seed: Option<u64>,
        chunk_size: usize,
        total: usize,
        distances: bool,
    ) -> Self {
        Self {
            index,
            seed: seed.unwrap_or_else(rand::random),
            distances,
            chunk_size,
            total,
            offset: 0,
        }
    }

    /// Number of distinct unordered pairs in the complete result.
    pub fn total_pairs(&self) -> usize {
        self.total
    }

    /// Condensed position of the next chunk, or total_pairs() after exhaustion.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Set the next condensed offset without evaluating the skipped pairs.
    /// Seeking to total_pairs exhausts the iterator until the next seek.
    /// Invalid positions leave the current position unchanged.
    pub fn seek(&mut self, offset: usize) -> Result<(), PairwiseRangeError> {
        if offset > self.total {
            return Err(PairwiseRangeError::OutOfBounds);
        }
        self.offset = offset;
        Ok(())
    }

    /// Score a half-open span without moving the iterator. The requested
    /// length may be at most chunk_size. Offset boundaries need not align
    /// with rows or chunks. All reads reuse the same corpus and root seed.
    pub fn read_range(&self, range: std::ops::Range<usize>) -> Result<Vec<f64>, PairwiseRangeError> {
        if range.start > range.end || range.end > self.total {
            return Err(PairwiseRangeError::OutOfBounds);
        }
        if range.len() > self.chunk_size {
            return Err(PairwiseRangeError::ExceedsChunkSize);
        }
        Ok(self.score_range(range.start, range.len()))
    }

    fn score_range(&self, start: usize, count: usize) -> Vec<f64> {
        let mut values = vec![0.0; count];
        score_condensed_range(
            &self.index, self.seed, self.distances, self.total, start, &mut values,
        );
        values
    }

    /// Maximum number of values returned by one call to next().
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }
}

impl Iterator for PairwiseChunks {
    type Item = (usize, Vec<f64>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset == self.total {
            return None;
        }
        let start = self.offset;
        let count = self.chunk_size.min(self.total - start);
        let values = self.score_range(start, count);
        self.offset += count;
        Some((start, values))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.total - self.offset;
        let chunks = remaining / self.chunk_size + usize::from(remaining % self.chunk_size != 0);
        (chunks, Some(chunks))
    }
}

impl ExactSizeIterator for PairwiseChunks {}
impl FusedIterator for PairwiseChunks {}

/// Stream similarities in bounded chunks of the condensed upper triangle.
///
/// Takes ownership of the input, retaining logical row and coordinate order.
/// Every returned `(offset, values)` is a contiguous part of
/// [`pairwise_similarity_condensed`] with the same measure and explicit seed.
/// Undefined scores remain NaN. Empty and singleton corpora yield no chunks.
/// The corpus is prepared once; no complete square or condensed result is
/// allocated. See [`PairwiseChunks`] for storage and iterator semantics.
///
/// Rejects a zero or unaddressable chunk size and a pair count that cannot fit
/// in usize, before corpus preparation. The total pair count need not fit in
/// one addressable allocation, because only individual chunks are allocated.
pub fn pairwise_similarity_chunks(
    candidates: Array2<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
    chunk_size: usize,
) -> Result<PairwiseChunks, PairwiseChunksError> {
    PairwiseChunks::new(candidates, measure, seed, chunk_size, false)
}

/// Stream score-complement dissimilarities in bounded condensed chunks.
///
/// Values are exactly those of [`pairwise_distances_condensed`] for the same
/// measure and explicit seed: max(0, 1 - similarity), retaining undefined NaNs.
/// Diagonal entries are omitted. These score complements have the mathematical
/// limitations documented by [`pairwise_distances`]. Ownership, validation,
/// chunk offsets, memory bounds, and preparation match
/// [`pairwise_similarity_chunks`].
pub fn pairwise_distances_chunks(
    candidates: Array2<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
    chunk_size: usize,
) -> Result<PairwiseChunks, PairwiseChunksError> {
    PairwiseChunks::new(candidates, measure, seed, chunk_size, true)
}

impl SimilarityIndex {
    /// Compute symmetric pairwise scores directly from this prepared corpus.
    ///
    /// Cached query and candidate representations are reused, including after
    /// loading a snapshot. No original raw corpus or extra prepared copy is
    /// needed. Scores, self-statistics, and seeded unordered-pair streams match
    /// [`crate::pairwise_similarity`] on the original rows. Output is quadratic.
    pub fn pairwise_similarity(&self, seed: Option<u64>) -> Array2<f64> {
        pairwise_index_matrix(self, seed, false)
    }

    /// Compute symmetric score-complement distances from prepared rows.
    /// Diagonals are +0.0; off-diagonal undefined values remain NaN. All metric
    /// limitations and pair streams match [`crate::pairwise_distances`].
    pub fn pairwise_distances(&self, seed: Option<u64>) -> Array2<f64> {
        pairwise_index_matrix(self, seed, true)
    }

    /// Return distinct-pair similarities in condensed upper-triangle order.
    /// Reuses saved preparation and omits a square intermediate and diagonals.
    pub fn pairwise_similarity_condensed(&self, seed: Option<u64>) -> Vec<f64> {
        pairwise_index_condensed(self, seed, false)
    }

    /// Return condensed score-complement distances from prepared rows.
    /// Values follow [`crate::pairwise_distances_condensed`] exactly.
    pub fn pairwise_distances_condensed(&self, seed: Option<u64>) -> Vec<f64> {
        pairwise_index_condensed(self, seed, true)
    }

    /// Traverse condensed similarities while sharing this immutable corpus.
    /// The iterator remains usable after this index is dropped. Cloning its
    /// index handle copies no coordinates or histograms. Output and metric
    /// scratch remain bounded as documented by [`PairwiseChunks`].
    pub fn pairwise_similarity_chunks(
        &self,
        seed: Option<u64>,
        chunk_size: usize,
    ) -> Result<PairwiseChunks, PairwiseChunksError> {
        PairwiseChunks::from_index(self, seed, chunk_size, false)
    }

    /// Traverse condensed distances while sharing this immutable corpus.
    /// Seeking, range reads, validation, and lifetime follow the similarity
    /// iterator; no raw vectors or second prepared corpus are reconstructed.
    pub fn pairwise_distances_chunks(
        &self,
        seed: Option<u64>,
        chunk_size: usize,
    ) -> Result<PairwiseChunks, PairwiseChunksError> {
        PairwiseChunks::from_index(self, seed, chunk_size, true)
    }

    /// Build an exact neighbor graph from prepared rows without a dense matrix.
    /// Each unordered pair is scored once and considered at both endpoints.
    /// Self rows are excluded and finite min_score is inclusive. Tie-breaking,
    /// undefined rows, seeding, and validation match [`crate::pairwise_top_k`].
    pub fn pairwise_top_k(
        &self,
        k: usize,
        seed: Option<u64>,
        min_score: Option<f64>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
        pairwise_index_top_k(self, k, seed, min_score)
    }
}

/// Build a directed k-nearest-neighbor graph from symmetric pairwise scores.
/// Each row lists up to `k` other rows, best score first, with lower row IDs
/// winning exact ties. Only finite scores at or above the optional inclusive
/// threshold qualify. A non-finite threshold is an error even for empty input.
///
/// Each unordered pair is evaluated at most once, then considered by both
/// endpoints. Neighbor membership can differ by direction. With an explicit
/// seed the result exactly matches ranking rows of [`pairwise_similarity`]
/// with the diagonal removed, including for randomized measures.
///
/// For n rows, ranking uses O(n * min(k, n - 1)) heap space plus the prepared
/// corpus and metric scratch. There is no dense or condensed score matrix.
/// Scoring remains quadratic in the number of rows for an unrestricted scan.
pub fn pairwise_top_k(
    candidates: &Array2<f64>,
    k: usize,
    measure: SimilarityMeasure,
    seed: Option<u64>,
    min_score: Option<f64>,
) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
    let rows = candidates.nrows();
    SearchOptions { min_score, ..Default::default() }.validate(rows)?;
    let k = k.min(rows.saturating_sub(1));
    if k == 0 || candidates.ncols() == 0 {
        return Ok(vec![Vec::new(); rows]);
    }

    let index = SimilarityIndex::new(candidates.to_owned(), measure);
    pairwise_index_top_k(&index, k, seed, min_score)
}

fn pairwise_index_top_k(
    index: &SimilarityIndex,
    k: usize,
    seed: Option<u64>,
    min_score: Option<f64>,
) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
    let rows = index.len();
    SearchOptions { min_score, ..Default::default() }.validate(rows)?;
    let k = k.min(rows.saturating_sub(1));
    if k == 0 || index.dimensions() == 0 {
        return Ok(vec![Vec::new(); rows]);
    }
    let seed = seed.unwrap_or_else(rand::random);
    let mut neighbors = vec![BinaryHeap::new(); rows];
    let workers = rayon::current_num_threads();
    for i in 0..rows - 1 {
        let scorer = pair_scorer(index, i, seed);
        if !scorer.valid_query {
            continue;
        }
        // Split at i so columns can update their own heaps without locks.
        // Only the lower-ID endpoint needs a merged result across workers.
        let (prefix, suffix) = neighbors.split_at_mut(i + 1);
        let source = &mut prefix[i];
        let scan = |source: &mut BinaryHeap<RankedMatch>,
                    first: usize,
                    columns: &mut [BinaryHeap<RankedMatch>]| {
            const BLOCK_COLS: usize = 64;
            let mut buf = [0.0_f64; BLOCK_COLS];
            let mut offset = 0;
            while offset < columns.len() {
                let len = (columns.len() - offset).min(BLOCK_COLS);
                if index.score_contiguous_range(&scorer, first + offset, &mut buf[..len]) {
                    for (k_off, &score) in buf[..len].iter().enumerate() {
                        let j = first + offset + k_off;
                        if score.is_finite() && min_score.map_or(true, |min| score >= min) {
                            retain_best(source, RankedMatch(SimilarityMatch { index: j, score }), k);
                            retain_best(
                                &mut columns[offset + k_off],
                                RankedMatch(SimilarityMatch { index: i, score }),
                                k,
                            );
                        }
                    }
                } else {
                    for (k_off, column) in columns[offset..offset + len].iter_mut().enumerate() {
                        let j = first + offset + k_off;
                        let score = index.score(&scorer, j);
                        if score.is_finite() && min_score.map_or(true, |min| score >= min) {
                            retain_best(source, RankedMatch(SimilarityMatch { index: j, score }), k);
                            retain_best(column, RankedMatch(SimilarityMatch { index: i, score }), k);
                        }
                    }
                }
                offset += len;
            }
        };
        // Keep short suffixes on one worker and bound the number of partial
        // heaps even when the underlying metric uses nested parallelism.
        let chunk_size = suffix.len().div_ceil(workers).max(32);
        if suffix.len() <= chunk_size {
            scan(source, i + 1, suffix);
        } else {
            let partials: Vec<_> = suffix.par_chunks_mut(chunk_size).enumerate()
                .map(|(chunk, columns)| {
                    let mut local = BinaryHeap::new();
                    scan(&mut local, i + 1 + chunk * chunk_size, columns);
                    local
                })
                .collect();
            for entry in partials.into_iter().flatten() {
                retain_best(source, entry, k);
            }
        }
    }
    Ok(neighbors.into_iter().map(sorted_matches).collect())
}

fn pair_scorer(
    index: &SimilarityIndex,
    i: usize,
    seed: u64,
) -> QueryScorer<'_> {
    pair_scorer_at(index, i, i, seed)
}

pub(crate) fn pair_scorer_at(
    index: &SimilarityIndex,
    i: usize,
    row_id: usize,
    seed: u64,
) -> QueryScorer<'_> {
    let row_seed = crate::stats::derive_seed(seed, PAIRWISE_STREAM, row_id as u64);
    index.query_scorer(i, Some(row_seed))
}

/// Retain expensive query preparation for one bounded source block. Every
/// scorer keeps the same global lower-endpoint stream as pair_scorer_at.
pub(crate) fn prepare_pairwise_queries(
    index: &SimilarityIndex,
    row_offset: usize,
    seed: u64,
) -> Vec<QueryScorer<'static>> {
    debug_assert!(row_offset.checked_add(index.len()).is_some());
    prepare_query_batch(index, |row| {
        Some(crate::stats::derive_seed(seed, PAIRWISE_STREAM, (row_offset + row) as u64))
    })
}

// Divide an even factor first, so an otherwise representable pair count does
// not overflow its intermediate product. This also handles zero/singleton rows.
fn pair_count(rows: usize) -> Option<usize> {
    if rows % 2 == 0 {
        (rows / 2).checked_mul(rows.saturating_sub(1))
    } else {
        rows.checked_mul((rows - 1) / 2)
    }
}

// `total` has already passed the pair-count check. Every suffix triangle
// fits inside it, so this subtraction and the suffix pair count cannot overflow.
fn row_start(row: usize, rows: usize, total: usize) -> usize {
    total - pair_count(rows - row).expect("suffix triangle fits in the result")
}

fn pairwise_condensed(
    candidates: &Array2<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
    distances: bool,
) -> Vec<f64> {
    let mut output = condensed_output(candidates.nrows());
    if output.is_empty() {
        return output;
    }
    let index = SimilarityIndex::new(candidates.to_owned(), measure);
    let seed = seed.unwrap_or_else(rand::random);
    let total = output.len();
    score_condensed_range(&index, seed, distances, total, 0, &mut output);
    output
}

fn pairwise_index_condensed(index: &SimilarityIndex, seed: Option<u64>, distances: bool) -> Vec<f64> {
    let mut output = condensed_output(index.len());
    if output.is_empty() {
        return output;
    }
    let seed = seed.unwrap_or_else(rand::random);
    let total = output.len();
    score_condensed_range(index, seed, distances, total, 0, &mut output);
    output
}

fn condensed_output(rows: usize) -> Vec<f64> {
    let total = pair_count(rows)
        .filter(|&count| count <= isize::MAX as usize / std::mem::size_of::<f64>())
        .expect("condensed pairwise output size overflows");
    vec![0.0; total]
}

// One evaluator supplies both complete condensed results and bounded chunks.
// All offsets refer to the complete triangle, so task/chunk boundaries never
// affect candidate identity, query seeds, or arithmetic order within a score.
fn score_condensed_range(
    index: &SimilarityIndex,
    seed: u64,
    distances: bool,
    total: usize,
    start: usize,
    output: &mut [f64],
) {
    if output.is_empty() {
        return;
    }
    debug_assert!(start <= total && output.len() <= total - start);
    let rows = index.len();
    let workers = rayon::current_num_threads().min(output.len());
    let chunk_pairs = output.len() / workers + usize::from(output.len() % workers != 0);
    output
        .par_chunks_mut(chunk_pairs)
        .enumerate()
        .for_each(|(chunk, values)| {
            let start = start + chunk * chunk_pairs;
            // Find the row containing this chunk's first pair using integer
            // arithmetic, avoiding rounded square-root inversion at large n.
            let (mut low, mut high) = (0, rows - 1);
            while low + 1 < high {
                let middle = low + (high - low) / 2;
                if row_start(middle, rows, total) <= start {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            let mut i = low;
            // Subtract the row's flat start before adding its column offset:
            // total may approach usize::MAX for a bounded-output traversal.
            let mut j = i + 1 + (start - row_start(i, rows, total));
            let mut written = 0;
            while written < values.len() {
                let scorer = pair_scorer(index, i, seed);
                let count = (rows - j).min(values.len() - written);
                let dest = &mut values[written..written + count];
                if index.score_contiguous_range(&scorer, j, dest) {
                    if distances {
                        for value in dest.iter_mut() {
                            *value = pair_value(*value, true);
                        }
                    }
                } else {
                    for (offset, value) in dest.iter_mut().enumerate() {
                        *value = pair_value(index.score(&scorer, j + offset), distances);
                    }
                }
                written += count;
                i += 1;
                j = i + 1;
            }
        });
}

fn pair_value(score: f64, distances: bool) -> f64 {
    if distances && score.is_finite() {
        (1.0 - score).max(0.0)
    } else {
        score
    }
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
    fill_pairwise_matrix(&index, seed, distances, &mut output);
    output
}

fn pairwise_index_matrix(index: &SimilarityIndex, seed: Option<u64>, distances: bool) -> Array2<f64> {
    let rows = index.len();
    let mut output = Array2::zeros((rows, rows));
    if rows == 0 || (rows == 1 && distances) {
        return output;
    }
    fill_pairwise_matrix(index, seed, distances, &mut output);
    output
}

fn fill_pairwise_matrix(
    index: &SimilarityIndex,
    seed: Option<u64>,
    distances: bool,
    output: &mut Array2<f64>,
) {
    let seed = seed.unwrap_or_else(rand::random);
    let mode = if distances { TileScores::Distances } else { TileScores::Similarities };
    // Complete resident matrices retain the previous per-worker preparation
    // bound. Only explicitly bounded file/graph tiles create marginal caches.
    fill_prepared_pairwise_tile(
        index, index, (0, 0), seed, mode, output, TileScorers::default(),
    );
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum TileScores {
    Similarities,
    Distances,
    // Diagonals are excluded when ranking neighbors, even for measures with
    // expensive self-statistics. Their initialized zeros are never consumed.
    Neighbors,
}

// Evaluate two bounded blocks of one saved corpus in the upper-triangle block
// grid. The caller guarantees matching schemas and disjoint off-diagonal row
// ranges. A diagonal tile passes the same block as both arguments. Global row
// IDs preserve the complete pairwise matrix's random streams across blocks.
pub(crate) fn prepared_pairwise_tile(
    queries: &SimilarityIndex,
    candidates: &SimilarityIndex,
    row_offset: usize,
    column_offset: usize,
    seed: u64,
    mode: TileScores,
) -> Array2<f64> {
    prepared_pairwise_tile_with_queries(
        queries, candidates, row_offset, column_offset, seed, mode, None,
    )
}

// File traversal can retain query scorers across its candidate blocks. The
// graph path keeps the original entry point and prepares only its current tile.
pub(crate) fn prepared_pairwise_tile_with_queries(
    queries: &SimilarityIndex,
    candidates: &SimilarityIndex,
    row_offset: usize,
    column_offset: usize,
    seed: u64,
    mode: TileScores,
    prepared_queries: Option<&[QueryScorer<'static>]>,
) -> Array2<f64> {
    let mut output = Array2::zeros((queries.len(), candidates.len()));
    if queries.is_empty() || candidates.is_empty()
        || (row_offset == column_offset && queries.len() == 1 && mode != TileScores::Similarities)
    {
        return output;
    }
    let reusable_distance = queries.measure() == SimilarityMeasure::DistanceCorrelation
        || (queries.measure() == SimilarityMeasure::ApproximateDistanceCorrelation
            && queries.dimensions() <= crate::DISTANCE_SAMPLE_CAP);
    let owned_queries = (prepared_queries.is_none()
        && reusable_distance
        && queries.len() > 1)
        .then(|| prepare_pairwise_queries(queries, row_offset, seed));
    let prepared_queries = prepared_queries.or(owned_queries.as_deref());
    let owned_candidates = if row_offset != column_offset {
        prepared_queries.and_then(|queries| prepare_distance_candidates(queries, candidates))
    } else {
        None
    };
    // A full-distance (including below-cap sampled) diagonal block already
    // owns every marginal it needs.
    // Off-diagonal blocks prepare candidates only when multiple nonconstant
    // queries can reuse that work. Single-query/constant-only tiles keep the
    // old raw-candidate path without allocating another candidate cache.
    let prepared_candidates = if row_offset == column_offset && reusable_distance {
        prepared_queries
    } else {
        owned_candidates.as_deref()
    };
    fill_prepared_pairwise_tile(
        queries, candidates, (row_offset, column_offset), seed, mode, &mut output,
        TileScorers { queries: prepared_queries, candidates: prepared_candidates },
    );
    output
}

#[derive(Default)]
struct TileScorers<'a> {
    queries: Option<&'a [QueryScorer<'static>]>,
    candidates: Option<&'a [QueryScorer<'static>]>,
}

fn fill_prepared_pairwise_tile(
    queries: &SimilarityIndex,
    candidates: &SimilarityIndex,
    offsets: (usize, usize),
    seed: u64,
    mode: TileScores,
    output: &mut Array2<f64>,
    prepared: TileScorers<'_>,
) {
    let distances = mode == TileScores::Distances;
    let skip_self = mode != TileScores::Similarities;
    let (row_offset, column_offset) = offsets;
    let rows = queries.len();
    let columns = candidates.len();
    let diagonal = row_offset == column_offset;
    debug_assert_eq!(queries.measure(), candidates.measure());
    debug_assert_eq!(queries.dimensions(), candidates.dimensions());
    debug_assert_eq!(output.dim(), (rows, columns));
    debug_assert!(row_offset <= column_offset);
    debug_assert!(!diagonal || rows == columns);
    debug_assert!(row_offset.checked_add(rows).is_some());
    debug_assert!(column_offset.checked_add(columns).is_some());
    debug_assert!(diagonal || row_offset + rows <= column_offset);
    debug_assert!(prepared.queries.is_none_or(|scorers| scorers.len() == rows));
    debug_assert!(prepared.candidates.is_none_or(|scorers| scorers.len() == columns));
    if rows == 0 || columns == 0 || (diagonal && rows == 1 && skip_self) {
        return;
    }
    let values = output
        .as_slice_mut()
        .expect("new output has standard layout");
    let workers = rayon::current_num_threads().min(rows);
    let chunk_rows = rows / workers + usize::from(rows % workers != 0);
    // Bound the number of live query preparations, including when a metric
    // itself uses Rayon and suspends its caller while other tasks run.
    values
        .par_chunks_mut(chunk_rows * columns)
        .enumerate()
        .for_each(|(chunk, values)| {
            for (offset, row) in values.chunks_mut(columns).enumerate() {
                let i = chunk * chunk_rows + offset;
                let first = if diagonal { i + usize::from(skip_self) } else { 0 };
                if first == columns {
                    continue;
                }
                let owned_scorer;
                let scorer = if let Some(scorers) = prepared.queries {
                    &scorers[i]
                } else {
                    owned_scorer = pair_scorer_at(queries, i, row_offset + i, seed);
                    &owned_scorer
                };
                if prepared.candidates.is_none()
                    && candidates.score_contiguous_range(scorer, first, &mut row[first..])
                {
                    if distances {
                        for value in &mut row[first..] {
                            *value = pair_value(*value, true);
                        }
                    }
                } else {
                    for (j, value) in row.iter_mut().enumerate().skip(first) {
                        let score = match prepared.candidates {
                            Some(scorers) => scorer.score_prepared_distance(&scorers[j]),
                            None => candidates.score_with_row_id(scorer, j, column_offset + j),
                        };
                        *value = pair_value(score, distances);
                    }
                }
            }
        });
    // Every source entry is above the diagonal, and every destination is below
    // it. Mirror after parallel scoring without aliasing or unsafe access.
    if diagonal {
        for i in 1..rows {
            let (earlier, row_and_later) = values.split_at_mut(i * columns);
            for j in 0..i {
                row_and_later[j] = earlier[j * columns + i];
            }
        }
    }
}

#[cfg(test)]
mod chunk_range_tests {
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn the_final_range_near_usize_max_does_not_overflow_column_mapping() {
        // C(rows, 2) fits in usize, while total + rows does not. No coordinate
        // or corpus allocation is needed for a raw metric with zero columns.
        let rows = 6_074_001_000usize;
        let total = super::pair_count(rows).unwrap();
        assert!(total > usize::MAX - rows);
        let candidates = ndarray::Array2::zeros((rows, 0));
        let index =
            crate::SimilarityIndex::new(candidates.clone(), crate::SimilarityMeasure::KendallTau);
        let mut values = [0.0; 3];
        super::score_condensed_range(&index, 1, false, total, total - 3, &mut values);
        assert!(values.into_iter().all(f64::is_nan));
    }
}
