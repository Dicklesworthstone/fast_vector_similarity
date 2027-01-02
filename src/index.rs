//! Reusable immutable corpora for single-query and many-query exact search.

use crate::cosine::prepare_in_place as prepare_cosine;
use crate::histogram::PreparedHistogram;
use crate::query_batch::SmallQueryPlan;
use crate::search::{
    retain_best, select_top_k_filtered, sorted_matches, validate_dimensions,
    validate_many_exclusions, QueryScorer, RankedMatch, SearchError, SearchOptions,
};
use crate::spearman::prepare_in_place as prepare_spearman;
use crate::{SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2, Axis};
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::sync::Arc;

#[path = "cosine_lsh.rs"]
mod cosine_lsh;
pub use cosine_lsh::{CosineLshError, CosineLshFileIndex, CosineLshFileRerankedTopK, CosineLshFileTopK, CosineLshIndex, CosineLshTopKRows};

#[path = "index_edits.rs"]
mod edits;
pub use edits::IndexEditError;

#[path = "index_io.rs"]
pub(crate) mod persistence;

/// An owned corpus with a fixed similarity measure and stable row indices.
///
/// For cosine, construction scales each candidate row once and caches its
/// compensated norm. Subsequent queries need only the compensated dot product
/// and cached norm; neither corpus conversion nor normalization is repeated.
/// Scaling takes place in the owned matrix, without retaining another raw copy.
/// For Pearson, range scaling and mean centering take place once per row.
/// Scoring uses the same compensated dot product as cosine.
/// For Spearman, construction replaces rows with centered average ranks and
/// caches their norms. Each subsequent query is ranked once; candidate scoring
/// is an O(dimensions) dot product with no repeated sorting or row allocation.
/// Hoeffding replaces rows with average ranks, so searches reuse both marginal
/// rankings and compute only the pair-dependent joint ranks and statistic.
/// NMI and JSD replace raw coordinates with compact bin labels and cached
/// marginal statistics. No original f64 corpus is retained for those measures.
/// Other measures retain original coordinates. Every path preserves the same
/// per-candidate random streams as [`crate::batch_similarity`].
///
/// This is an exact scan, not an approximate-nearest-neighbor data structure.
/// Each measure retains its own documented sampling or approximation. Reversed,
/// strided, and column-major arrays are read in logical order. Invalid/zero
/// cosine rows remain at their original positions with undefined scores.
///
/// All search methods borrow the index immutably, allowing concurrent searches.
/// A seed has exactly the same meaning as in the one-shot batch API. In the
/// many-query methods it is reused independently for each query, so regrouping
/// or reordering queries does not change any query's seeded results.
/// Cloning an index shares its immutable prepared corpus without copying or
/// repeating preparation. Owned pairwise iterators use this same shared data.
#[derive(Clone)]
pub struct SimilarityIndex {
    corpus: Arc<Corpus>,
    measure: SimilarityMeasure,
}

// Fixed-metric storage owns exactly one representation of the corpus. The
// histogram variant deliberately drops the original f64 matrix after binning.
enum Corpus {
    Coordinates {
        candidates: Array2<f64>,
        prepared_norms: Option<Vec<f64>>,
    },
    Ranks {
        ranks: Array2<f64>,
        // Fewer than five observations always have undefined Hoeffding D.
        // Avoid allocating per-row flags for an arbitrarily large zero-width
        // logical matrix, including when reading legacy raw snapshots.
        valid: Option<Vec<bool>>,
    },
    Histograms {
        rows: Vec<Option<PreparedHistogram>>,
        dimensions: usize,
    },
}

impl SimilarityIndex {
    /// Take ownership of candidate rows and prepare them for repeated search.
    /// Construction costs O(rows * dimensions) for cosine and Pearson, and
    /// O(rows * dimensions * log dimensions) for Spearman and Hoeffding.
    /// Prepared coordinates replace the owned matrix in place; cosine,
    /// Pearson, and Spearman retain a norm, and Hoeffding a validity flag.
    /// NMI and JSD construction costs O(rows * dimensions) plus fixed-size
    /// marginal work. Their persistent coordinate payload is one byte per
    /// observation plus per-row marginal metadata, with no raw f64 matrix.
    /// Other metrics need no preparation or auxiliary corpus copy.
    pub fn new(mut candidates: Array2<f64>, measure: SimilarityMeasure) -> Self {
        if measure == SimilarityMeasure::HoeffdingD {
            let valid = (candidates.ncols() >= 5).then(|| {
                candidates.axis_iter_mut(Axis(0)).into_par_iter()
                    .map(crate::hoeffding::prepare_in_place).collect()
            });
            return Self {
                corpus: Arc::new(Corpus::Ranks { ranks: candidates, valid }),
                measure,
            };
        }
        if matches!(
            measure,
            SimilarityMeasure::NormalizedMutualInformation
                | SimilarityMeasure::JensenShannonDependencyMeasure
        ) {
            let dimensions = candidates.ncols();
            let rows = candidates
                .axis_iter(Axis(0))
                .into_par_iter()
                .map(PreparedHistogram::new)
                .collect();
            return Self {
                corpus: Arc::new(Corpus::Histograms { rows, dimensions }),
                measure,
            };
        }
        let prepare_row: Option<fn(ndarray::ArrayViewMut1<'_, f64>) -> f64> = match measure {
            SimilarityMeasure::CosineSimilarity => Some(prepare_cosine),
            SimilarityMeasure::PearsonCorrelation => Some(crate::cosine::prepare_centered_in_place),
            SimilarityMeasure::SpearmanRho => Some(prepare_spearman),
            _ => None,
        };
        let prepared_norms = prepare_row.map(|prepare| {
            candidates.axis_iter_mut(Axis(0)).into_par_iter().map(prepare).collect()
        });
        Self {
            corpus: Arc::new(Corpus::Coordinates {
                candidates,
                prepared_norms,
            }),
            measure,
        }
    }

    /// The number of corpus rows, including rows with undefined scores.
    pub fn len(&self) -> usize {
        match self.corpus.as_ref() {
            Corpus::Coordinates { candidates, .. } => candidates.nrows(),
            Corpus::Ranks { ranks, .. } => ranks.nrows(),
            Corpus::Histograms { rows, .. } => rows.len(),
        }
    }

    /// Whether the corpus has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of coordinates per row, including for an empty corpus.
    pub fn dimensions(&self) -> usize {
        match self.corpus.as_ref() {
            Corpus::Coordinates { candidates, .. } => candidates.ncols(),
            Corpus::Ranks { ranks, .. } => ranks.ncols(),
            Corpus::Histograms { dimensions, .. } => *dimensions,
        }
    }

    /// The fixed measure used by every search on this index.
    pub fn measure(&self) -> SimilarityMeasure {
        self.measure
    }

    fn check_dimensions(&self, dimensions: usize) {
        assert_eq!(
            dimensions,
            self.dimensions(),
            "Candidate dimensions must match the query"
        );
    }

    fn validate_query_index(&self, queries: &Self) -> Result<(), SearchError> {
        validate_dimensions(queries.dimensions(), self.dimensions())?;
        if queries.measure != self.measure {
            return Err(SearchError::IndexMeasureMismatch {
                expected: self.measure,
                actual: queries.measure,
            });
        }
        Ok(())
    }

    // Prepared query rows are borrowed where possible. Raw-only metrics and
    // noncontiguous coordinate rows copy at most one row per active worker.
    // Callers validate the row before obtaining its scorer.
    pub(crate) fn query_scorer(&self, row: usize, seed: Option<u64>) -> QueryScorer<'_> {
        match self.corpus.as_ref() {
            Corpus::Coordinates { candidates, prepared_norms } => match prepared_norms {
                Some(norms) => QueryScorer::from_prepared_coordinates(
                    candidates.row(row), norms[row], self.measure, seed,
                ),
                None => QueryScorer::from_owned(candidates.row(row).to_owned(), self.measure, seed),
            },
            Corpus::Ranks { ranks, valid } => {
                QueryScorer::from_prepared_hoeffding(
                    ranks.row(row), valid.as_ref().is_some_and(|valid| valid[row]), seed,
                )
            }
            Corpus::Histograms { rows, .. } => {
                QueryScorer::from_prepared_histogram(rows[row].as_ref(), self.measure, seed)
            }
        }
    }

    pub(crate) fn score(&self, scorer: &QueryScorer<'_>, index: usize) -> f64 {
        self.score_with_row_id(scorer, index, index)
    }

    /// Borrow contiguous prepared coordinate storage when the corpus has standard
    /// row-major layout and cached norms (Cosine or Pearson).
    fn contiguous_prepared_cosine<'a>(
        &'a self,
        scorer: &'a QueryScorer<'_>,
    ) -> Option<(&'a crate::cosine::PreparedCosine<'a>, &'a [f64], &'a [f64], usize)> {
        let query = scorer.prepared_cosine()?;
        let Corpus::Coordinates {
            candidates,
            prepared_norms: Some(norms),
        } = self.corpus.as_ref()
        else {
            return None;
        };
        let data = candidates.as_slice()?;
        Some((query, data, norms.as_slice(), candidates.ncols()))
    }

    /// Fill `out` with scores for contiguous rows `start..start + out.len()` when
    /// this index holds contiguous prepared Cosine or Pearson rows. Returns `false`
    /// for other measures or non-contiguous layouts so callers use the generic path.
    pub(crate) fn score_contiguous_range(
        &self,
        scorer: &QueryScorer<'_>,
        start: usize,
        out: &mut [f64],
    ) -> bool {
        let Some((query, data, norms, dims)) = self.contiguous_prepared_cosine(scorer) else {
            return false;
        };
        query.score_prepared_contiguous(data, norms, dims, start, out);
        true
    }

    /// Score a prepared local row using its identity in a larger corpus.
    /// Streaming blocks retain global seeded streams without changing their
    /// local storage or preparing the query again. Callers validate row IDs.
    pub(crate) fn score_with_row_id(
        &self,
        scorer: &QueryScorer<'_>,
        index: usize,
        row_id: usize,
    ) -> f64 {
        match self.corpus.as_ref() {
            Corpus::Coordinates {
                candidates,
                prepared_norms,
            } => {
                let norm = prepared_norms.as_ref().map(|norms| norms[index]);
                scorer.score(row_id, candidates.row(index), norm)
            }
            Corpus::Ranks { ranks, valid } => scorer.score_hoeffding(
                ranks.row(index), valid.as_ref().is_some_and(|valid| valid[index]),
            ),
            Corpus::Histograms { rows, .. } => rows[index]
                .as_ref()
                .map_or(f64::NAN, |candidate| scorer.score_histogram(row_id, candidate)),
        }
    }

    fn score_parallel_contiguous(&self, scorer: &QueryScorer<'_>) -> Option<Vec<f64>> {
        let (prepared, data, norms, dims) = self.contiguous_prepared_cosine(scorer)?;
        let mut out = vec![0.0; self.len()];
        let workers = rayon::current_num_threads().min(self.len());
        if workers <= 1 || self.len() < 64 {
            prepared.score_prepared_contiguous(data, norms, dims, 0, &mut out);
        } else {
            let chunk_rows =
                (self.len() / workers + usize::from(self.len() % workers != 0)).max(64);
            out.par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(chunk, slot)| {
                    prepared.score_prepared_contiguous(
                        data,
                        norms,
                        dims,
                        chunk * chunk_rows,
                        slot,
                    );
                });
        }
        Some(out)
    }

    /// Score every corpus row in parallel, preserving original row order.
    /// Undefined scores are NaN. Dimensions must agree even for an empty corpus.
    /// A seed replays the corresponding one-shot batch scores exactly.
    pub fn scores(&self, query: &Array1<f64>, seed: Option<u64>) -> Vec<f64> {
        self.check_dimensions(query.len());
        if self.is_empty() {
            return Vec::new();
        }
        let scorer = QueryScorer::new(query, self.measure, seed);
        if !scorer.valid_query {
            return vec![f64::NAN; self.len()];
        }
        if let Some(out) = self.score_parallel_contiguous(&scorer) {
            return out;
        }
        (0..self.len())
            .into_par_iter()
            .map(|index| self.score(&scorer, index))
            .collect()
    }

    /// Return up to k finite matches in descending score order; exact ties use
    /// the lower original row index. Undefined rows are excluded. Dimensions
    /// must agree even for an empty corpus or k = 0.
    ///
    /// Selection uses O(workers * min(k, rows)) working storage, plus returned
    /// matches and metric/query working storage; no full score vector is built.
    pub fn top_k(&self, query: &Array1<f64>, k: usize, seed: Option<u64>) -> Vec<SimilarityMatch> {
        self.check_dimensions(query.len());
        self.top_k_inner(query, k, seed, true, SearchOptions::default(), None)
    }

    /// Rank eligible original rows without rebuilding or copying the corpus.
    /// Sparse selections skip unselected rows before metric evaluation. A
    /// finite minimum score is inclusive; exclusion removes only the specified
    /// original row, including when other rows contain identical vectors.
    /// Seeded scores and ties are identical to unrestricted scoring. Dimensions
    /// and filters are validated even for k = 0 or an empty selection/corpus.
    pub fn top_k_filtered(
        &self,
        query: &Array1<f64>,
        k: usize,
        seed: Option<u64>,
        options: SearchOptions<'_>,
    ) -> Result<Vec<SimilarityMatch>, SearchError> {
        validate_dimensions(query.len(), self.dimensions())?;
        options.validate(self.len())?;
        Ok(self.top_k_inner(query, k, seed, true, options, None))
    }

    fn top_k_inner(
        &self,
        query: &Array1<f64>,
        k: usize,
        seed: Option<u64>,
        parallel: bool,
        options: SearchOptions<'_>,
        query_exclusion: Option<usize>,
    ) -> Vec<SimilarityMatch> {
        if k == 0 || options.candidate_count(self.len()) == 0 {
            return Vec::new();
        }
        let scorer = QueryScorer::new(query, self.measure, seed);
        self.top_k_scorer(&scorer, k, parallel, options, query_exclusion)
    }

    fn top_k_scorer(
        &self,
        scorer: &QueryScorer<'_>,
        k: usize,
        parallel: bool,
        options: SearchOptions<'_>,
        query_exclusion: Option<usize>,
    ) -> Vec<SimilarityMatch> {
        if !scorer.valid_query {
            return Vec::new();
        }
        if options.selection.is_none() {
            if let Some((prepared, data, norms, dims)) = self.contiguous_prepared_cosine(scorer) {
                return Self::top_k_contiguous_prepared(
                    prepared,
                    data,
                    norms,
                    dims,
                    k,
                    parallel,
                    options,
                    query_exclusion,
                );
            }
        }
        select_top_k_filtered(self.len(), k, parallel, options, query_exclusion, |index| {
            self.score(scorer, index)
        })
    }

    fn top_k_contiguous_prepared(
        prepared: &crate::cosine::PreparedCosine<'_>,
        data: &[f64],
        norms: &[f64],
        dims: usize,
        k: usize,
        parallel: bool,
        options: SearchOptions<'_>,
        query_exclusion: Option<usize>,
    ) -> Vec<SimilarityMatch> {
        const BLOCK_ROWS: usize = 64;
        let count = norms.len();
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
            let start = worker * chunk + worker.min(remainder);
            let end = start + chunk + usize::from(worker < remainder);
            let mut heap = BinaryHeap::with_capacity(k.min(end - start));
            let mut buf = [0.0_f64; BLOCK_ROWS];
            let mut row = start;
            while row < end {
                let len = (end - row).min(BLOCK_ROWS);
                prepared.score_prepared_contiguous(data, norms, dims, row, &mut buf[..len]);
                for (offset, &score) in buf[..len].iter().enumerate() {
                    let index = row + offset;
                    if options.exclude_index == Some(index) || query_exclusion == Some(index) {
                        continue;
                    }
                    if score.is_finite()
                        && options.min_score.map_or(true, |minimum| score >= minimum)
                    {
                        retain_best(&mut heap, RankedMatch(SimilarityMatch { index, score }), k);
                    }
                }
                row += len;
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

    /// Score a matrix of query rows, returning shape (queries, corpus rows).
    /// For deterministic measures or an explicit seed, the result matches
    /// calling [`Self::scores`] separately for each query. Undefined entries
    /// are NaN. Both input axes retain logical order.
    /// Dimensions are checked even when either matrix has no rows.
    ///
    /// The full output requires O(queries * corpus rows) storage. Parallel
    /// query chunks bound active preparation by the worker count. Small query
    /// batches also split sufficiently large candidate scans among spare
    /// workers, sharing each prepared query across its disjoint partitions.
    /// A single query uses corpus parallelism.
    pub fn scores_many(&self, queries: &Array2<f64>, seed: Option<u64>) -> Array2<f64> {
        self.check_dimensions(queries.ncols());
        self.score_query_rows(queries.nrows(), 0, |row| {
            QueryScorer::from_owned(queries.row(row).to_owned(), self.measure, seed)
        })
    }

    /// Score rows of another prepared index without reconstructing raw queries.
    ///
    /// Returns shape (query index rows, this index's rows), preserving both row
    /// orders and NaN for undefined scores. Metrics and dimensions must match,
    /// including empty indexes. The seed has the same per-candidate meaning as
    /// scores_many: query regrouping or reordering does not change its scores.
    /// Cached norms, ranks, and histogram marginals are reused directly.
    ///
    /// Output requires O(queries * candidates) storage. Active prepared queries
    /// are bounded by worker count, including when small batches partition the
    /// candidate scan. No complete query corpus is copied. Both indexes remain
    /// immutable and may be the same object or shared by other searches.
    pub fn scores_index(
        &self,
        queries: &Self,
        seed: Option<u64>,
    ) -> Result<Array2<f64>, SearchError> {
        self.validate_query_index(queries)?;
        Ok(self.scores_index_block(queries, seed, 0))
    }

    // Callers validate schema and global candidate bounds before scoring.
    pub(crate) fn scores_index_block(
        &self,
        queries: &Self,
        seed: Option<u64>,
        candidate_offset: usize,
    ) -> Array2<f64> {
        self.score_query_rows(queries.len(), candidate_offset, |row| {
            queries.query_scorer(row, seed)
        })
    }

    fn score_query_rows<'q>(
        &self,
        count: usize,
        candidate_offset: usize,
        make_scorer: impl Fn(usize) -> QueryScorer<'q> + Sync,
    ) -> Array2<f64> {
        if count == 1 {
            let scores = if self.is_empty() {
                Vec::new()
            } else {
                let scorer = make_scorer(0);
                if !scorer.valid_query {
                    vec![f64::NAN; self.len()]
                } else if let Some(out) = self.score_parallel_contiguous(&scorer) {
                    out
                } else {
                    (0..self.len()).into_par_iter()
                        .map(|row| self.score_with_row_id(&scorer, row, candidate_offset + row))
                        .collect()
                }
            };
            return Array2::from_shape_vec(
                (1, self.len()),
                scores,
            )
            .expect("one score per corpus row");
        }
        let mut output = Array2::zeros((count, self.len()));
        if count == 0 || self.is_empty() {
            return output;
        }
        if let Some(plan) = SmallQueryPlan::new(count, self.len()) {
            // Small batches share one preparation per query while borrowing
            // spare workers for disjoint candidate partitions. The plan caps
            // query/partition tasks and prepared scorers at the worker count.
            let scorers: Vec<_> = (0..count).into_par_iter().map(&make_scorer).collect();
            plan.fill_scores(
                output.as_slice_mut().expect("new result has standard layout"),
                |query, candidate| self.score_with_row_id(
                    &scorers[query], candidate, candidate_offset + candidate,
                ),
            );
            return output;
        }
        let chunk_rows = query_chunk_rows(count);
        // The result is standard-layout, and each chunk contains complete
        // query rows. There are at most `current_num_threads()` chunks, even
        // when a metric itself performs nested Rayon work.
        output
            .as_slice_mut()
            .expect("new result has standard layout")
            .par_chunks_mut(chunk_rows * self.len())
            .enumerate()
            .for_each(|(chunk, values)| {
                for (offset, scores) in values.chunks_mut(self.len()).enumerate() {
                    let scorer = make_scorer(chunk * chunk_rows + offset);
                    if !scorer.valid_query {
                        scores.fill(f64::NAN);
                        continue;
                    }
                    if self.score_contiguous_range(&scorer, 0, scores) {
                        continue;
                    }
                    for (index, score) in scores.iter_mut().enumerate() {
                        *score = self.score_with_row_id(&scorer, index, candidate_offset + index);
                    }
                }
            });
        output
    }

    /// Rank each query against the same corpus without a query-by-corpus score
    /// matrix. Results match repeated [`Self::top_k`] calls for deterministic
    /// measures or an explicit seed, preserving query order and the original
    /// corpus row indices.
    /// Dimensions are checked even for no queries, no candidates, or k = 0.
    ///
    /// Output storage is O(queries * min(k, corpus rows)). For multiple queries,
    /// at most `workers` chunks run concurrently, each scanning its queries in
    /// order with one O(min(k, corpus rows)) heap and one prepared query at a
    /// time. Metric working storage is additional. A single query instead uses
    /// parallel corpus partitions, with O(workers * min(k, rows)) heap storage.
    pub fn top_k_many(
        &self,
        queries: &Array2<f64>,
        k: usize,
        seed: Option<u64>,
    ) -> Vec<Vec<SimilarityMatch>> {
        self.check_dimensions(queries.ncols());
        self.top_k_many_inner(queries, k, seed, SearchOptions::default(), None)
    }

    /// Filter and rank a batch of queries while retaining original corpus IDs.
    ///
    /// The selection, minimum score, and optional common excluded row apply to
    /// every query. `exclude_indices`, when supplied, must have one entry per
    /// query: `None` excludes no additional row; `Some(i)` excludes original
    /// corpus row i for that query. Common and per-query exclusions both apply.
    /// This supports self-neighbor exclusion without removing duplicate vectors
    /// in other rows, copying the corpus, or changing seeded random streams.
    ///
    /// Every exclusion and the complete option/dimension schema is validated
    /// before any early return or parallel work. Results match repeated single
    /// searches with the same seed and filters. With m selected rows, output
    /// uses O(queries * min(k, m)) storage and active heaps use at most
    /// O(workers * min(k, m)), plus query/metric working storage.
    pub fn top_k_many_filtered(
        &self,
        queries: &Array2<f64>,
        k: usize,
        seed: Option<u64>,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
        validate_dimensions(queries.ncols(), self.dimensions())?;
        options.validate(self.len())?;
        validate_many_exclusions(exclude_indices, queries.nrows(), self.len())?;
        Ok(self.top_k_many_inner(queries, k, seed, options, exclude_indices))
    }

    fn top_k_many_inner(
        &self,
        queries: &Array2<f64>,
        k: usize,
        seed: Option<u64>,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Vec<Vec<SimilarityMatch>> {
        self.rank_query_rows(queries.nrows(), k, options, exclude_indices, |row| {
            QueryScorer::from_owned(queries.row(row).to_owned(), self.measure, seed)
        })
    }

    /// Rank rows of another prepared index against this corpus, reusing each
    /// saved representation directly. Results match top_k_many on the original
    /// raw queries for an explicit seed or deterministic metric. No full score
    /// matrix or query-corpus copy is built. Both metric and dimension schemas
    /// are checked even for k = 0 or empty inputs. Use top_k_index_filtered for
    /// selections, thresholds, or self-neighbor exclusions.
    pub fn top_k_index(
        &self,
        queries: &Self,
        k: usize,
        seed: Option<u64>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
        self.top_k_index_filtered(queries, k, seed, SearchOptions::default(), None)
    }

    /// Rank prepared queries with the same filters as top_k_many_filtered.
    /// Selections and exclusions always refer to this candidate index's row
    /// IDs; exclude_indices has exactly one optional candidate ID per query.
    /// Shared and per-query exclusions combine before bounded selection.
    /// Every schema and filter is validated before any early return.
    ///
    /// Output uses O(queries * min(k, selected candidates)) storage; active
    /// heaps are bounded by worker count. Norms, ranks, and histogram queries
    /// are borrowed, with one row copy for noncontiguous coordinates or metrics
    /// retaining raw values. The complete query index is never duplicated.
    pub fn top_k_index_filtered(
        &self,
        queries: &Self,
        k: usize,
        seed: Option<u64>,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
        self.validate_query_index(queries)?;
        options.validate(self.len())?;
        validate_many_exclusions(exclude_indices, queries.len(), self.len())?;
        Ok(self.rank_query_rows(queries.len(), k, options, exclude_indices, |row| {
            queries.query_scorer(row, seed)
        }))
    }

    /// Rank each raw query against its own candidate selection and score threshold.
    /// All filters are validated before any scoring. IDs, seeded scores and ties
    /// match a separate call to [`Self::top_k_filtered`] for each query.
    pub fn top_k_many_with_options(
        &self,
        queries: &Array2<f64>,
        k: usize,
        seed: Option<u64>,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
        validate_dimensions(queries.ncols(), self.dimensions())?;
        self.rank_rows_with_options(queries.nrows(), k, options, exclude_indices, |row| {
            QueryScorer::from_owned(queries.row(row).to_owned(), self.measure, seed)
        })
    }

    /// Rank prepared queries against separate shortlists. Options correspond to
    /// query rows and refer to candidate corpus IDs. Optional per-query exclusions
    /// combine with each option's exclusion. Empty selections yield empty rows.
    pub fn top_k_index_with_options(
        &self,
        queries: &Self,
        k: usize,
        seed: Option<u64>,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
        self.validate_query_index(queries)?;
        self.rank_rows_with_options(queries.len(), k, options, exclude_indices, |row| {
            queries.query_scorer(row, seed)
        })
    }

    fn rank_rows_with_options<'q>(
        &self,
        queries: usize,
        k: usize,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
        make_scorer: impl Fn(usize) -> QueryScorer<'q> + Sync,
    ) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
        if options.len() != queries {
            return Err(SearchError::QueryOptionsCountMismatch {
                expected: queries, actual: options.len(),
            });
        }
        for option in options {
            option.validate(self.len())?;
        }
        validate_many_exclusions(exclude_indices, queries, self.len())?;
        Ok(options.par_iter().enumerate().map(|(row, &option)| {
            if k == 0 || option.candidate_count(self.len()) == 0 {
                return Vec::new();
            }
            self.top_k_scorer(
                &make_scorer(row), k, queries == 1, option,
                exclude_indices.and_then(|indices| indices[row]),
            )
        }).collect())
    }

    fn rank_query_rows<'q>(
        &self,
        count: usize,
        k: usize,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
        make_scorer: impl Fn(usize) -> QueryScorer<'q> + Sync,
    ) -> Vec<Vec<SimilarityMatch>> {
        if count == 0 || k == 0 || options.candidate_count(self.len()) == 0 {
            return vec![Vec::new(); count];
        }
        if count == 1 {
            return vec![self.top_k_scorer(
                &make_scorer(0),
                k,
                true,
                options,
                exclude_indices.and_then(|excluded| excluded[0]),
            )];
        }
        if let Some(plan) = SmallQueryPlan::new(count, options.candidate_count(self.len())) {
            let scorers: Vec<_> = (0..count).into_par_iter().map(&make_scorer).collect();
            return plan.rank(
                k,
                options,
                |query| scorers[query].valid_query,
                |query| exclude_indices.and_then(|excluded| excluded[query]),
                |query, candidate| self.score(&scorers[query], candidate),
            );
        }
        let mut output = vec![Vec::new(); count];
        let chunk_rows = query_chunk_rows(count);
        output
            .par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(chunk, matches)| {
                for (offset, result) in matches.iter_mut().enumerate() {
                    let query_index = chunk * chunk_rows + offset;
                    *result = self.top_k_scorer(
                        &make_scorer(query_index),
                        k,
                        false,
                        options,
                        exclude_indices.and_then(|excluded| excluded[query_index]),
                    );
                }
            });
        output
    }
}

// Ceiling division without adding count + workers, which could overflow.
// The caller handles zero query counts before reaching this helper.
fn query_chunk_rows(count: usize) -> usize {
    let workers = rayon::current_num_threads().min(count);
    count / workers + usize::from(count % workers != 0)
}
