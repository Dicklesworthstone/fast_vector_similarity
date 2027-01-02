//! Parallel query-to-corpus scoring and bounded-storage exact top-k search.

use crate::cosine::PreparedCosine;
use crate::distance_fast::PreparedDistanceCorrelation;
use crate::histogram::PreparedHistogram;
use crate::hoeffding::PreparedHoeffding;
use crate::kendall::PreparedKendall;
use crate::spearman::PreparedSpearman;
use crate::{SimilarityIndex, SimilarityMeasure};
use ndarray::{Array1, Array2, ArrayView1};
use rayon::prelude::*;
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::{error::Error, fmt};

const BATCH_STREAM: u64 = 0x4241_5443_485f_524f;

/// A finite-scoring corpus row returned by [`top_k_similarity`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityMatch {
    pub index: usize,
    pub score: f64,
}

/// Invalid query dimensions, row indices, or search filters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SearchError {
    QueryDimensionMismatch { expected: usize, actual: usize },
    QueryIndexOutOfBounds { index: usize, query_count: usize },
    IndexMeasureMismatch { expected: SimilarityMeasure, actual: SimilarityMeasure },
    CandidateIndexOutOfBounds { index: usize, corpus_len: usize },
    ExcludedIndexOutOfBounds { index: usize, corpus_len: usize },
    SelectionCorpusMismatch { expected: usize, actual: usize },
    ExclusionCountMismatch { expected: usize, actual: usize },
    QueryOptionsCountMismatch { expected: usize, actual: usize },
    InvalidMinScore,
}

impl fmt::Display for SearchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueryDimensionMismatch { expected, actual } => write!(
                formatter,
                "query has {actual} coordinates; expected {expected}"
            ),
            Self::QueryIndexOutOfBounds { index, query_count } => write!(
                formatter,
                "query row index {index} is out of bounds for a query index of length {query_count}"
            ),
            Self::IndexMeasureMismatch { expected, actual } => write!(
                formatter,
                "query index uses {actual}; expected {expected}"
            ),
            Self::CandidateIndexOutOfBounds { index, corpus_len } => write!(
                formatter,
                "candidate row index {index} is out of bounds for a corpus of length {corpus_len}"
            ),
            Self::ExcludedIndexOutOfBounds { index, corpus_len } => write!(
                formatter,
                "excluded row index {index} is out of bounds for a corpus of length {corpus_len}"
            ),
            Self::SelectionCorpusMismatch { expected, actual } => write!(
                formatter,
                "candidate selection was created for {actual} corpus rows; expected {expected}"
            ),
            Self::ExclusionCountMismatch { expected, actual } => write!(
                formatter,
                "exclude_indices has {actual} entries; expected {expected}, one per query"
            ),
            Self::QueryOptionsCountMismatch { expected, actual } => write!(
                formatter, "received {actual} query filters; expected {expected}, one per query"
            ),
            Self::InvalidMinScore => formatter.write_str("min_score must be finite"),
        }
    }
}

impl Error for SearchError {}

/// A reusable selection of original corpus rows, without copying their vectors.
///
/// Construction validates every index, then sorts and deduplicates the owned
/// indices. Search visits only these rows and returns their original indices;
/// ordering or repeating indices does not change results or seeded streams.
/// An empty selection means no candidates, unlike an absent selection. The
/// recorded corpus length prevents accidental reuse with a different row count.
/// Selections may be shared by concurrent searches and by different indexes
/// with the same row numbering and length. Cloning a selection shares its
/// immutable row IDs and takes constant time and space.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateSelection {
    corpus_len: usize,
    indices: Arc<Vec<usize>>,
}

impl CandidateSelection {
    /// Validate and own a sparse set of rows. Costs O(m log m) time and O(m)
    /// storage for m supplied indices; no corpus coordinates are copied.
    pub fn new(
        corpus_len: usize,
        indices: impl IntoIterator<Item = usize>,
    ) -> Result<Self, SearchError> {
        let mut indices: Vec<_> = indices.into_iter().collect();
        for &index in &indices {
            if index >= corpus_len {
                return Err(SearchError::CandidateIndexOutOfBounds { index, corpus_len });
            }
        }
        indices.sort_unstable();
        indices.dedup();
        Ok(Self {
            corpus_len,
            indices: Arc::new(indices),
        })
    }

    pub fn len(&self) -> usize {
        self.indices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// The original corpus length against which row bounds were checked.
    pub fn corpus_len(&self) -> usize {
        self.corpus_len
    }

    /// The unique original row indices in ascending order.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
}

/// Restrictions applied by filtered top-k searches.
///
/// An absent selection permits every corpus row. Exclusion uses an original
/// row ID, so other rows containing the same vector remain eligible. A finite
/// minimum score is inclusive and may be outside a measure's usual range.
/// Default options preserve unrestricted search behavior. All fields are
/// validated before searching, even with k = 0 or no queries/candidates.
#[derive(Clone, Copy, Debug, Default)]
pub struct SearchOptions<'a> {
    pub selection: Option<&'a CandidateSelection>,
    pub exclude_index: Option<usize>,
    pub min_score: Option<f64>,
}

impl SearchOptions<'_> {
    pub(crate) fn validate(self, corpus_len: usize) -> Result<(), SearchError> {
        if let Some(selection) = self.selection {
            if selection.corpus_len != corpus_len {
                return Err(SearchError::SelectionCorpusMismatch {
                    expected: corpus_len,
                    actual: selection.corpus_len,
                });
            }
        }
        validate_exclusion(self.exclude_index, corpus_len)?;
        if self.min_score.is_some_and(|score| !score.is_finite()) {
            return Err(SearchError::InvalidMinScore);
        }
        Ok(())
    }

    pub(crate) fn candidate_count(self, corpus_len: usize) -> usize {
        self.selection.map_or(corpus_len, CandidateSelection::len)
    }
}

pub(crate) fn validate_dimensions(actual: usize, expected: usize) -> Result<(), SearchError> {
    if actual == expected {
        Ok(())
    } else {
        Err(SearchError::QueryDimensionMismatch { expected, actual })
    }
}

fn validate_exclusion(excluded: Option<usize>, corpus_len: usize) -> Result<(), SearchError> {
    if let Some(index) = excluded {
        if index >= corpus_len {
            return Err(SearchError::ExcludedIndexOutOfBounds { index, corpus_len });
        }
    }
    Ok(())
}

pub(crate) fn validate_many_exclusions(
    excluded: Option<&[Option<usize>]>,
    queries: usize,
    corpus_len: usize,
) -> Result<(), SearchError> {
    if let Some(excluded) = excluded {
        if excluded.len() != queries {
            return Err(SearchError::ExclusionCountMismatch {
                expected: queries,
                actual: excluded.len(),
            });
        }
        for &index in excluded {
            validate_exclusion(index, corpus_len)?;
        }
    }
    Ok(())
}

enum QueryPreparation<'a> {
    Invalid,
    SampledDistance(Cow<'a, Array1<f64>>),
    Cosine(PreparedCosine<'a>),
    Pearson(PreparedCosine<'a>),
    Spearman(PreparedSpearman<'a>),
    Hoeffding(PreparedHoeffding<'a>),
    Kendall(PreparedKendall),
    DistanceCorrelation(PreparedDistanceCorrelation),
    Histogram(Cow<'a, PreparedHistogram>),
}

pub(crate) struct QueryScorer<'a> {
    measure: SimilarityMeasure,
    seed: Option<u64>,
    preparation: QueryPreparation<'a>,
    pub(crate) valid_query: bool,
}

impl<'a> QueryScorer<'a> {
    /// Retain this scorer independently of borrowed query or index storage.
    /// Cached coordinates, ranks, and histograms are copied only when borrowed;
    /// their preparation, seed, and undefined-query state remain unchanged.
    pub(crate) fn into_owned(self) -> QueryScorer<'static> {
        let preparation = match self.preparation {
            QueryPreparation::Invalid => QueryPreparation::Invalid,
            QueryPreparation::SampledDistance(query) =>
                QueryPreparation::SampledDistance(Cow::Owned(query.into_owned())),
            QueryPreparation::Cosine(query) => QueryPreparation::Cosine(query.into_owned()),
            QueryPreparation::Pearson(query) => QueryPreparation::Pearson(query.into_owned()),
            QueryPreparation::Spearman(query) => QueryPreparation::Spearman(query.into_owned()),
            QueryPreparation::Hoeffding(query) => QueryPreparation::Hoeffding(query.into_owned()),
            QueryPreparation::Kendall(query) => QueryPreparation::Kendall(query),
            QueryPreparation::DistanceCorrelation(query) => QueryPreparation::DistanceCorrelation(query),
            QueryPreparation::Histogram(query) => QueryPreparation::Histogram(Cow::Owned(query.into_owned())),
        };
        QueryScorer {
            measure: self.measure,
            seed: self.seed,
            preparation,
            valid_query: self.valid_query,
        }
    }

    pub(crate) fn new(
        query: &'a Array1<f64>,
        measure: SimilarityMeasure,
        seed: Option<u64>,
    ) -> Self {
        Self::from_query(Cow::Borrowed(query), measure, seed)
    }

    fn from_query(
        query: Cow<'a, Array1<f64>>,
        measure: SimilarityMeasure,
        seed: Option<u64>,
    ) -> Self {
        let preparation = match measure {
            SimilarityMeasure::CosineSimilarity => PreparedCosine::new(query.iter().copied())
                .map(QueryPreparation::Cosine),
            SimilarityMeasure::PearsonCorrelation => PreparedCosine::centered(query.view())
                .map(QueryPreparation::Pearson),
            SimilarityMeasure::SpearmanRho => PreparedSpearman::new(query.iter().copied())
                .map(QueryPreparation::Spearman),
            SimilarityMeasure::HoeffdingD => PreparedHoeffding::new(query.iter().copied())
                .map(QueryPreparation::Hoeffding),
            SimilarityMeasure::KendallTau => PreparedKendall::new(query.view())
                .map(QueryPreparation::Kendall),
            SimilarityMeasure::DistanceCorrelation => PreparedDistanceCorrelation::new(query.view())
                .map(QueryPreparation::DistanceCorrelation),
            SimilarityMeasure::ApproximateDistanceCorrelation if query.len() <= crate::DISTANCE_SAMPLE_CAP =>
                PreparedDistanceCorrelation::new(query.view())
                    .map(QueryPreparation::DistanceCorrelation),
            SimilarityMeasure::NormalizedMutualInformation
            | SimilarityMeasure::JensenShannonDependencyMeasure =>
                PreparedHistogram::new(query.view())
                    .map(|histogram| QueryPreparation::Histogram(Cow::Owned(histogram))),
            SimilarityMeasure::ApproximateDistanceCorrelation =>
                query.iter().all(|value| value.is_finite())
                    .then_some(QueryPreparation::SampledDistance(query)),
        }
        .unwrap_or(QueryPreparation::Invalid);
        Self::with_preparation(preparation, measure, seed)
    }

    /// Reuse an index row's normalized coordinates or centered ranks directly.
    /// Its norm records whether the original row had a defined preparation.
    pub(crate) fn from_prepared_coordinates(
        coordinates: ArrayView1<'a, f64>,
        norm: f64,
        measure: SimilarityMeasure,
        seed: Option<u64>,
    ) -> Self {
        let preparation = match measure {
            SimilarityMeasure::CosineSimilarity => PreparedCosine::from_prepared(coordinates, norm)
                .map(QueryPreparation::Cosine),
            SimilarityMeasure::PearsonCorrelation => PreparedCosine::from_prepared(coordinates, norm)
                .map(QueryPreparation::Pearson),
            SimilarityMeasure::SpearmanRho => PreparedSpearman::from_prepared(coordinates, norm)
                .map(QueryPreparation::Spearman),
            _ => unreachable!("prepared coordinates require a norm-based metric"),
        }.unwrap_or(QueryPreparation::Invalid);
        Self::with_preparation(preparation, measure, seed)
    }

    /// Borrow uncentered average ranks from a prepared Hoeffding index.
    pub(crate) fn from_prepared_hoeffding(
        ranks: ArrayView1<'a, f64>,
        valid: bool,
        seed: Option<u64>,
    ) -> Self {
        let preparation = PreparedHoeffding::from_prepared(ranks, valid)
            .map(QueryPreparation::Hoeffding).unwrap_or(QueryPreparation::Invalid);
        Self::with_preparation(preparation, SimilarityMeasure::HoeffdingD, seed)
    }

    /// Borrow compact histogram labels and marginal statistics without copying
    /// or re-binning. A missing row represents an undefined original query.
    pub(crate) fn from_prepared_histogram(
        histogram: Option<&'a PreparedHistogram>,
        measure: SimilarityMeasure,
        seed: Option<u64>,
    ) -> Self {
        let preparation = histogram.map_or(QueryPreparation::Invalid, |histogram| {
            QueryPreparation::Histogram(Cow::Borrowed(histogram))
        });
        Self::with_preparation(preparation, measure, seed)
    }

    fn with_preparation(
        preparation: QueryPreparation<'a>,
        measure: SimilarityMeasure,
        seed: Option<u64>,
    ) -> Self {
        let valid_query = !matches!(&preparation, QueryPreparation::Invalid);
        Self {
            measure,
            seed,
            preparation,
            valid_query,
        }
    }

    fn candidate_seed(&self, index: usize) -> Option<u64> {
        self.seed
            .map(|seed| crate::stats::derive_seed(seed, BATCH_STREAM, index as u64))
    }

    pub(crate) fn score(
        &self,
        index: usize,
        candidate: ArrayView1<'_, f64>,
        prepared_norm: Option<f64>,
    ) -> f64 {
        match &self.preparation {
            QueryPreparation::Invalid => f64::NAN,
            QueryPreparation::Cosine(query) => match prepared_norm {
                Some(norm) => query.score_prepared(candidate.iter().copied(), norm),
                None => query.score(candidate.iter().copied()),
            },
            QueryPreparation::Pearson(query) => match prepared_norm {
                Some(norm) => query.score_prepared(candidate.iter().copied(), norm),
                None => query.score_centered(candidate),
            },
            QueryPreparation::Spearman(query) => match prepared_norm {
                Some(norm) => query.score_prepared(candidate.iter().copied(), norm),
                None => query.score(candidate.iter().copied()),
            },
            QueryPreparation::Hoeffding(query) => query.score(candidate),
            QueryPreparation::Kendall(query) => query.score(candidate),
            QueryPreparation::DistanceCorrelation(query) => query.score(candidate),
            QueryPreparation::Histogram(_) => PreparedHistogram::new(candidate)
                .map_or(f64::NAN, |candidate| self.score_histogram(index, &candidate)),
            QueryPreparation::SampledDistance(query) => {
                let mut rng = crate::stats::distance_rng(self.candidate_seed(index));
                crate::sampled_distance_correlation_with_valid_query(
                    query.view(), candidate, &mut rng,
                )
            }
        }
    }

    /// Reuse a distance candidate's marginal preparation in a bounded tile.
    /// Sampled distance uses this path only at or below the sampling cap.
    /// Invalid rows stay NaN even when the other operand is constant.
    pub(crate) fn score_prepared_distance(&self, candidate: &QueryScorer<'_>) -> f64 {
        debug_assert!(matches!(self.measure, SimilarityMeasure::DistanceCorrelation
            | SimilarityMeasure::ApproximateDistanceCorrelation));
        debug_assert_eq!(self.measure, candidate.measure);
        match (&self.preparation, &candidate.preparation) {
            (QueryPreparation::DistanceCorrelation(query),
             QueryPreparation::DistanceCorrelation(candidate)) => query.score_prepared(candidate),
            _ => f64::NAN,
        }
    }

    pub(crate) fn prepares_distance_candidate(&self) -> bool {
        matches!(&self.preparation,
            QueryPreparation::DistanceCorrelation(query) if !query.is_constant())
    }

    /// Reuse cosine query preparation when probing successive angular shards.
    pub(crate) fn cosine_coordinates(&self) -> Option<ArrayView1<'_, f64>> {
        match &self.preparation {
            QueryPreparation::Cosine(query) => Some(query.coordinates()),
            _ => None,
        }
    }

    /// Borrow prepared cosine or Pearson coordinates for contiguous slice scoring.
    pub(crate) fn prepared_cosine(&self) -> Option<&PreparedCosine<'_>> {
        match &self.preparation {
            QueryPreparation::Cosine(query) | QueryPreparation::Pearson(query) => Some(query),
            _ => None,
        }
    }

    /// Score saved marginal ranks without ranking either operand again.
    pub(crate) fn score_hoeffding(&self, ranks: ArrayView1<'_, f64>, valid: bool) -> f64 {
        match &self.preparation {
            QueryPreparation::Hoeffding(query) => query.score_prepared(ranks, valid),
            _ => f64::NAN,
        }
    }

    /// Score cached labels while preserving original row IDs and the scalar
    /// JSD stream. Neither query nor candidate discretization is repeated.
    pub(crate) fn score_histogram(&self, index: usize, candidate: &PreparedHistogram) -> f64 {
        let QueryPreparation::Histogram(query) = &self.preparation else {
            return f64::NAN;
        };
        match self.measure {
            SimilarityMeasure::NormalizedMutualInformation => query.nmi(candidate),
            SimilarityMeasure::JensenShannonDependencyMeasure => {
                let mut rng = crate::stats::jsd_rng(self.candidate_seed(index));
                query.jsd_with_rng(candidate, &mut rng)
            }
            _ => unreachable!("histogram preparation requires a histogram metric"),
        }
    }
}

/// Own preparations for one caller-bounded index block. At most one outer
/// task per worker can be preparing a row, including during nested Rayon work.
/// This helper is not used to cache a complete in-memory candidate corpus.
pub(crate) fn prepare_query_batch(
    queries: &SimilarityIndex,
    seed: impl Fn(usize) -> Option<u64> + Sync,
) -> Vec<QueryScorer<'static>> {
    let rows = queries.len();
    if rows == 0 { return Vec::new(); }
    let workers = rayon::current_num_threads().min(rows);
    let chunk_rows = rows / workers + usize::from(rows % workers != 0);
    (0..workers).into_par_iter().map(|worker| {
        let start = worker * chunk_rows;
        let end = (start + chunk_rows).min(rows);
        (start..end).map(|row| queries.query_scorer(row, seed(row)).into_owned())
            .collect::<Vec<_>>()
    }).collect::<Vec<_>>().into_iter().flatten().collect()
}

/// Preparing a candidate block pays off only when more than one nonconstant
/// distance query uses it. Sampled distance qualifies only at or below its
/// sampling cap. Single-query, constant-only, invalid and other metric paths
/// keep their current per-score behavior and storage costs.
pub(crate) fn prepare_distance_candidates(
    queries: &[QueryScorer<'_>],
    candidates: &SimilarityIndex,
) -> Option<Vec<QueryScorer<'static>>> {
    if !shares_distance_marginals(candidates.measure(), queries) {
        return None;
    }
    Some(prepare_query_batch(candidates, |_| None))
}

/// Sampled distance can share full marginals only at or below its sampling
/// cap, where its query scorer contains the same prepared distance state.
pub(crate) fn shares_distance_marginals(
    measure: SimilarityMeasure,
    queries: &[QueryScorer<'_>],
) -> bool {
    matches!(measure, SimilarityMeasure::DistanceCorrelation
        | SimilarityMeasure::ApproximateDistanceCorrelation)
        && queries.iter().filter(|query| query.prepares_distance_candidate()).take(2).count() == 2
}

impl QueryScorer<'static> {
    /// Own one query while reusing its preparation across successive blocks.
    pub(crate) fn from_owned(
        query: Array1<f64>,
        measure: SimilarityMeasure,
        seed: Option<u64>,
    ) -> Self {
        Self::from_query(Cow::Owned(query), measure, seed)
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
/// corpus changes the random streams assigned to its rows. Cosine, Pearson,
/// Spearman, Hoeffding, NMI, and JSD prepare the query once without copying raw
/// candidate coordinates. Full-data distance correlation reuses the query's
/// normalization, sorted order, marginal distance sums, and variance.
/// Sampled distance reuses that same preparation at or below 1,000 dimensions;
/// above the cap it validates the query once and samples paired observations
/// directly from candidate views, without allocating a full candidate copy.
/// Kendall reuses the query's sorted observation order, tie ranges, and exact
/// marginal pair count; only candidate ordering within query ties is repeated.
/// Raw candidates still need preparation; reusable indexes cache their norms,
/// centered ranks, or compact histogram labels and marginals.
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
pub(crate) struct RankedMatch(pub(crate) SimilarityMatch);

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

pub(crate) fn retain_best(heap: &mut BinaryHeap<RankedMatch>, candidate: RankedMatch, k: usize) {
    if heap.len() < k {
        heap.push(candidate);
    } else if heap.peek().is_some_and(|worst| candidate < *worst) {
        *heap.peek_mut().expect("A full heap is nonempty") = candidate;
    }
}

pub(crate) fn sorted_matches(heap: BinaryHeap<RankedMatch>) -> Vec<SimilarityMatch> {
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

/// Rank only eligible original corpus rows, skipping other rows before scoring.
///
/// Results equal unrestricted scores followed by these filters and stable
/// descending ranking, for deterministic measures or an explicit seed. A row's
/// random stream is keyed by its original corpus index, not its selection
/// position. Only selected rows are scanned; undefined scores remain excluded.
/// A minimum score is inclusive. All dimensions and options are validated before
/// returning, including with k = 0 or an empty selection/corpus.
///
/// With m selected rows, scanning uses O(m) score evaluations and bounded
/// O(workers * min(k, m)) heap storage. No filtered corpus or score vector is
/// materialized. Existing unfiltered APIs retain their assertion behavior;
/// this API reports dimension and filter errors through [`SearchError`].
pub fn top_k_similarity_filtered(
    query: &Array1<f64>,
    candidates: &Array2<f64>,
    k: usize,
    measure: SimilarityMeasure,
    seed: Option<u64>,
    options: SearchOptions<'_>,
) -> Result<Vec<SimilarityMatch>, SearchError> {
    validate_dimensions(query.len(), candidates.ncols())?;
    options.validate(candidates.nrows())?;
    if k == 0 || options.candidate_count(candidates.nrows()) == 0 {
        return Ok(Vec::new());
    }
    let scorer = QueryScorer::new(query, measure, seed);
    if !scorer.valid_query {
        return Ok(Vec::new());
    }
    Ok(select_top_k_filtered(
        candidates.nrows(),
        k,
        true,
        options,
        None,
        |index| scorer.score(index, candidates.row(index), None),
    ))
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
    select_top_k_filtered(rows, k, parallel, SearchOptions::default(), None, score)
}

// The caller validates options and query_exclusion before entering this shared
// engine. A sparse selection maps scan positions to original row indices before
// either scoring or ranking; no seed or tie-breaker uses the scan position.
pub(crate) fn select_top_k_filtered(
    rows: usize,
    k: usize,
    parallel: bool,
    options: SearchOptions<'_>,
    query_exclusion: Option<usize>,
    score: impl Fn(usize) -> f64 + Sync,
) -> Vec<SimilarityMatch> {
    select_top_k_range(0..rows, k, parallel, options, query_exclusion, score)
}

// Use snapshot-local IDs even when only one prepared chunk is in memory.
// Borrow the sorted sub-slice directly instead of copying/re-sorting it per query.
pub(crate) fn select_top_k_range(
    range: std::ops::Range<usize>,
    k: usize,
    parallel: bool,
    options: SearchOptions<'_>,
    query_exclusion: Option<usize>,
    score: impl Fn(usize) -> f64 + Sync,
) -> Vec<SimilarityMatch> {
    let selected = options.selection.map(|selection| {
        let ids = selection.indices();
        if range.start == 0 && range.end == selection.corpus_len() {
            return ids;
        }
        let start = ids.partition_point(|&id| id < range.start);
        let end = ids.partition_point(|&id| id < range.end);
        &ids[start..end]
    });
    let count = selected.map_or(range.len(), <[usize]>::len);
    let k = k.min(count);
    if k == 0 {
        return Vec::new();
    }
    let workers = if parallel {
        rayon::current_num_threads().min(count)
    } else {
        1
    };
    let chunk = count / workers;
    let remainder = count % workers;
    let scan = |worker: usize| {
        // Balanced contiguous partitions avoid creating a heap per row or
        // a potentially unbounded number of Rayon split-task heaps.
        let start = worker * chunk + worker.min(remainder);
        let end = start + chunk + usize::from(worker < remainder);
        let mut heap = BinaryHeap::with_capacity(k.min(end - start));
        for position in start..end {
            let index = selected.map_or_else(|| range.start + position, |ids| ids[position]);
            if options.exclude_index == Some(index) || query_exclusion == Some(index) {
                continue;
            }
            let score = score(index);
            if score.is_finite() && options.min_score.map_or(true, |minimum| score >= minimum) {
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
    sorted_matches(heap)
}

#[cfg(test)]
mod filtered_tests {
    use super::{select_top_k_filtered, CandidateSelection, SearchOptions};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn sparse_and_excluded_rows_are_skipped_before_expensive_score_evaluation() {
        let selection = CandidateSelection::new(10_000, [9_999, 7, 3, 7]).unwrap();
        for parallel in [false, true] {
            let calls = AtomicUsize::new(0);
            let options = SearchOptions {
                selection: Some(&selection),
                exclude_index: Some(7),
                min_score: None,
            };
            let matches =
                select_top_k_filtered(10_000, 10, parallel, options, Some(9_999), |index| {
                    assert_eq!(index, 3, "unselected or excluded rows must never be scored");
                    calls.fetch_add(1, Ordering::Relaxed);
                    0.5
                });
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert_eq!(matches.len(), 1);
            assert_eq!(matches[0].index, 3);
        }
    }
}
