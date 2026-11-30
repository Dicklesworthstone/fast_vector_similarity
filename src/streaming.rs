//! Exact top-k retrieval over successive contiguous candidate blocks.

use crate::search::{select_top_k_filtered, QueryScorer};
use crate::{SearchError, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2, Axis};
use rayon::prelude::*;
use std::{error::Error, fmt};

/// An invalid candidate block supplied to a streaming search.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StreamingSearchError {
    BlockDimensionMismatch { expected: usize, actual: usize },
    RowCountOverflow { rows_seen: usize, block_rows: usize },
    InvalidFilter(SearchError),
}

impl fmt::Display for StreamingSearchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlockDimensionMismatch { expected, actual } => write!(
                formatter,
                "candidate block has {actual} coordinates per row; expected {expected}"
            ),
            Self::RowCountOverflow {
                rows_seen,
                block_rows,
            } => write!(
                formatter,
                "adding {block_rows} candidate rows to {rows_seen} rows exceeds the supported row count"
            ),
            Self::InvalidFilter(error) => write!(formatter, "invalid candidate block filter: {error}"),
        }
    }
}

impl Error for StreamingSearchError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidFilter(error) => Some(error),
            _ => None,
        }
    }
}

/// Incremental exact top-k search without retaining the candidate corpus.
///
/// Each added block continues the same logical corpus. Row IDs are zero-based
/// positions in the concatenation of all accepted blocks, including rows whose
/// scores are undefined. Empty blocks do not advance those IDs. The query is
/// owned, with cosine or Spearman preparation performed once for the stream.
/// Blocks are borrowed only for the duration of [`Self::add_block`].
///
/// With deterministic measures or an explicit seed, results equal searching the
/// concatenated corpus in one call, independent of block boundaries and Rayon
/// worker count. Seeded random streams use global row IDs. Unseeded randomized
/// measures retain their usual nondeterminism. Each measure retains its own
/// documented sampling or approximation; this API does exact top-k selection
/// of the resulting scores. Larger scores rank first, with lower global row IDs
/// resolving exact ties. Undefined scores never enter the results.
///
/// Persistent storage is O(dimensions + k), independent of rows seen. An active
/// block uses bounded O(workers * min(k, block rows)) selection storage plus
/// metric working storage. No corpus or full score vector is retained. Merging
/// block results takes O(k) time and O(k) additional storage.
pub struct StreamingTopK {
    scorer: QueryScorer<'static>,
    dimensions: usize,
    k: usize,
    measure: SimilarityMeasure,
    rows_seen: usize,
    best: Vec<SimilarityMatch>,
}

impl StreamingTopK {
    /// Own and prepare a query for a sequence of contiguous candidate blocks.
    /// A zero k or undefined query still accepts blocks and counts their rows.
    pub fn new(
        query: Array1<f64>,
        k: usize,
        measure: SimilarityMeasure,
        seed: Option<u64>,
    ) -> Self {
        let dimensions = query.len();
        Self {
            scorer: QueryScorer::from_owned(query, measure, seed),
            dimensions,
            k,
            measure,
            rows_seen: 0,
            best: Vec::new(),
        }
    }

    /// Scan the next block and update the best matches seen so far.
    ///
    /// Every block must have the query's number of columns, including empty
    /// blocks. Dimensions and cumulative row-count overflow are checked before
    /// any mutation, including with k = 0 or an undefined query. A rejected
    /// block leaves both the results and row count unchanged. All ndarray
    /// layouts are read in logical row and coordinate order.
    pub fn add_block(&mut self, candidates: &Array2<f64>) -> Result<(), StreamingSearchError> {
        self.add_block_filtered(candidates, SearchOptions::default())
    }

    /// Scan eligible rows from the next block before updating the global top k.
    ///
    /// Selection and exclusion indices are local to this block, in
    /// `0..candidates.nrows()`. The selection's corpus length must equal this
    /// block's row count. Returned match IDs and seeded random streams always
    /// use global positions in the concatenation of all accepted blocks.
    /// Every row advances that position, including unselected, excluded, and
    /// undefined rows. Filtering never compacts or renumbers the corpus.
    ///
    /// Options apply only to the current block; previous matches keep the
    /// eligibility rules used when they were added. Apply a common threshold
    /// to every block for a stream-wide threshold. A sparse selection skips
    /// unselected rows before metric evaluation, and a finite minimum score
    /// is inclusive. Filtering occurs before bounded top-k selection, so
    /// ineligible high-scoring rows cannot displace eligible winners.
    ///
    /// Shapes, filters, and cumulative row counts are validated even for k = 0,
    /// an undefined query, or an empty selection/block. Any rejected block
    /// leaves both matches and rows_seen unchanged. No block is retained.
    pub fn add_block_filtered(
        &mut self,
        candidates: &Array2<f64>,
        options: SearchOptions<'_>,
    ) -> Result<(), StreamingSearchError> {
        if candidates.ncols() != self.dimensions {
            return Err(StreamingSearchError::BlockDimensionMismatch {
                expected: self.dimensions,
                actual: candidates.ncols(),
            });
        }
        options
            .validate(candidates.nrows())
            .map_err(StreamingSearchError::InvalidFilter)?;
        let next_rows = self.rows_seen.checked_add(candidates.nrows()).ok_or(
            StreamingSearchError::RowCountOverflow {
                rows_seen: self.rows_seen,
                block_rows: candidates.nrows(),
            },
        )?;
        if options.candidate_count(candidates.nrows()) == 0
            || self.k == 0
            || !self.scorer.valid_query
        {
            self.rows_seen = next_rows;
            return Ok(());
        }

        let offset = self.rows_seen;
        let mut block_best =
            select_top_k_filtered(candidates.nrows(), self.k, true, options, None, |index| {
                self.scorer
                    .score(offset + index, candidates.row(index), None)
            });
        for entry in &mut block_best {
            entry.index += offset;
        }
        // Both inputs are already ordered by score and then global row ID.
        // Retaining only a block's own top k cannot discard a global winner.
        let best = merge_best(&self.best, &block_best, self.k);
        self.best = best;
        self.rows_seen = next_rows;
        Ok(())
    }

    /// The current finite matches, sorted by descending score and ascending ID.
    pub fn matches(&self) -> &[SimilarityMatch] {
        &self.best
    }

    /// Consume the accumulator and return its current sorted matches.
    pub fn into_matches(self) -> Vec<SimilarityMatch> {
        self.best
    }

    /// The number of accepted candidate rows, including undefined scores.
    pub fn rows_seen(&self) -> usize {
        self.rows_seen
    }

    /// The number of coordinates required in every candidate row.
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// The requested maximum number of matches.
    pub fn k(&self) -> usize {
        self.k
    }

    /// The fixed similarity measure used throughout the stream.
    pub fn measure(&self) -> SimilarityMeasure {
        self.measure
    }
}

/// Exact top-k retrieval for many queries in one pass over candidate blocks.
///
/// Queries are owned and prepared once. Each accepted block is shared by every
/// query, so a disk-backed or generated corpus need only be read once. For
/// multiple queries, cosine norms, Spearman ranks, and NMI/JSD histograms are
/// prepared once per block and reused across all queries. Other metrics read
/// raw block rows without retaining or copying the whole block. A single query
/// uses the same borrowed-block scoring as [`StreamingTopK`].
///
/// Results are in query order. For deterministic metrics or an explicit seed,
/// each result exactly matches a separate [`StreamingTopK`] over the same
/// corpus, independently of block boundaries, query order, or worker count.
/// The seed is reused independently for each query; randomized candidate
/// streams use global row IDs in the concatenation of all accepted blocks.
/// Equal scores favor smaller global IDs, and undefined scores are omitted.
/// Each metric retains its documented approximation or randomization.
///
/// For q queries of d coordinates, persistent storage is O(q * (d + k)),
/// independent of the total corpus size. No query-by-corpus score matrix is
/// allocated. A prepared block adds O(block rows * d) temporary storage, with
/// at most one bounded heap and merge per active query chunk. There are at
/// most `rayon::current_num_threads()` chunks, giving O(workers * k) selection
/// and merge storage, plus metric working storage. All block storage is
/// released before [`Self::add_block`] returns.
pub struct StreamingTopKMany {
    scorers: Vec<QueryScorer<'static>>,
    dimensions: usize,
    k: usize,
    measure: SimilarityMeasure,
    rows_seen: usize,
    best: Vec<Vec<SimilarityMatch>>,
}

impl StreamingTopKMany {
    /// Own and prepare query rows, preserving their logical order and shape.
    ///
    /// An empty query matrix retains its column dimension. Empty queries,
    /// undefined queries, and k = 0 still validate and count accepted blocks.
    pub fn new(
        queries: Array2<f64>,
        k: usize,
        measure: SimilarityMeasure,
        seed: Option<u64>,
    ) -> Self {
        let dimensions = queries.ncols();
        let scorers = queries
            .axis_iter(Axis(0))
            .into_par_iter()
            .map(|query| QueryScorer::from_owned(query.to_owned(), measure, seed))
            .collect();
        Self {
            scorers,
            dimensions,
            k,
            measure,
            rows_seen: 0,
            best: vec![Vec::new(); queries.nrows()],
        }
    }

    /// Scan a candidate block once for all queries and update their results.
    ///
    /// Dimensions and cumulative row-count overflow are checked before any
    /// mutation, including for empty blocks, no queries, k = 0, and undefined
    /// queries. A rejected block leaves every result and the row count intact.
    /// Rows with undefined scores still consume global IDs. The caller may
    /// release or modify a block as soon as this method returns.
    pub fn add_block(&mut self, candidates: &Array2<f64>) -> Result<(), StreamingSearchError> {
        self.add_block_filtered(candidates, SearchOptions::default(), None)
    }

    /// Filter and rank one candidate block for every query.
    ///
    /// The shared selection and `options.exclude_index` use block-local row
    /// indices, exactly as in [`StreamingTopK::add_block_filtered`]. A finite
    /// minimum score is inclusive. `exclude_indices`, when supplied, has one
    /// entry per query and uses global row IDs in the concatenation of all
    /// accepted blocks. `None` excludes no extra row for that query. Global
    /// IDs outside the current block are ignored, so the same query self IDs
    /// can be supplied for every block, including before those rows arrive.
    /// The stream's final corpus length is unknown; global exclusions are not
    /// upper-bound checked. Common and per-query exclusions both apply.
    ///
    /// Filtering occurs before bounded top-k selection. Every candidate row
    /// advances the global row count, including unselected and excluded rows,
    /// and seeded scores retain their original global IDs. Duplicate vectors
    /// in other rows remain eligible when a self row is excluded. Cached block
    /// preparation remains shared, and no query-by-block score matrix is built.
    ///
    /// All dimensions, shared filters, exclusion counts, and row-count limits
    /// are validated before any mutation or early return. Rejected blocks
    /// leave every result and the row count unchanged, including for k = 0,
    /// no queries, undefined queries, and empty blocks or selections.
    /// Filters apply only to this block; earlier matches are not removed by
    /// later options. Repeat a threshold or query self IDs on every block when
    /// those restrictions should apply throughout the stream.
    pub fn add_block_filtered(
        &mut self,
        candidates: &Array2<f64>,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<(), StreamingSearchError> {
        if candidates.ncols() != self.dimensions {
            return Err(StreamingSearchError::BlockDimensionMismatch {
                expected: self.dimensions,
                actual: candidates.ncols(),
            });
        }
        options
            .validate(candidates.nrows())
            .map_err(StreamingSearchError::InvalidFilter)?;
        if let Some(excluded) = exclude_indices {
            if excluded.len() != self.len() {
                return Err(StreamingSearchError::InvalidFilter(
                    SearchError::ExclusionCountMismatch {
                        expected: self.len(),
                        actual: excluded.len(),
                    },
                ));
            }
        }
        let next_rows = validate_block(candidates, self.dimensions, self.rows_seen)?;
        if options.candidate_count(candidates.nrows()) == 0
            || self.k == 0
            || !self.scorers.iter().any(|scorer| scorer.valid_query)
        {
            self.rows_seen = next_rows;
            return Ok(());
        }

        let offset = self.rows_seen;
        let k = self.k;
        let query_exclusion = |query_index: usize| {
            exclude_indices
                .and_then(|excluded| excluded[query_index])
                .and_then(|global| global.checked_sub(offset))
                .filter(|&local| local < candidates.nrows())
        };
        if self.len() == 1 {
            let scorer = &self.scorers[0];
            let mut block_best = select_top_k_filtered(
                candidates.nrows(),
                k,
                true,
                options,
                query_exclusion(0),
                |index| scorer.score(offset + index, candidates.row(index), None),
            );
            for entry in &mut block_best {
                entry.index += offset;
            }
            self.best[0] = merge_best(&self.best[0], &block_best, k);
            self.rows_seen = next_rows;
            return Ok(());
        }

        // Only the metrics with reusable corpus preparation need an owned
        // block. Raw metrics can borrow rows, avoiding an otherwise redundant
        // matrix copy. No block representation survives this call.
        let prepared = match self.measure {
            SimilarityMeasure::CosineSimilarity
            | SimilarityMeasure::SpearmanRho
            | SimilarityMeasure::NormalizedMutualInformation
            | SimilarityMeasure::JensenShannonDependencyMeasure => {
                // Copy only logical coordinates. A sliced owned array may
                // retain a much larger backing allocation than this block.
                let owned =
                    Array2::from_shape_vec(candidates.dim(), candidates.iter().copied().collect())
                        .expect("logical coordinates retain the candidate block shape");
                Some(SimilarityIndex::new(owned, self.measure))
            }
            _ => None,
        };
        let workers = rayon::current_num_threads().min(self.len());
        let chunk_rows = self.len() / workers + usize::from(self.len() % workers != 0);
        self.best
            .par_chunks_mut(chunk_rows)
            .zip(self.scorers.par_chunks(chunk_rows))
            .enumerate()
            .for_each(|(chunk, (results, scorers))| {
                for (within_chunk, (result, scorer)) in
                    results.iter_mut().zip(scorers).enumerate()
                {
                    if !scorer.valid_query {
                        continue;
                    }
                    // Corpus scanning is sequential inside each bounded
                    // query chunk; nested worker-sized heaps are unnecessary.
                    let mut block_best = select_top_k_filtered(
                        candidates.nrows(),
                        k,
                        false,
                        options,
                        query_exclusion(chunk * chunk_rows + within_chunk),
                        |index| {
                            prepared.as_ref().map_or_else(
                                || scorer.score(offset + index, candidates.row(index), None),
                                |prepared| prepared.score_with_row_id(scorer, index, offset + index),
                            )
                        },
                    );
                    for entry in &mut block_best {
                        entry.index += offset;
                    }
                    *result = merge_best(result, &block_best, k);
                }
            });
        self.rows_seen = next_rows;
        Ok(())
    }

    /// Current matches for each query, preserving original query order.
    /// Each list is sorted by descending score and ascending global row ID.
    pub fn matches(&self) -> &[Vec<SimilarityMatch>] {
        &self.best
    }

    /// Consume the accumulator and return the sorted matches for every query.
    pub fn into_matches(self) -> Vec<Vec<SimilarityMatch>> {
        self.best
    }

    /// The number of query rows, including queries with undefined scores.
    pub fn len(&self) -> usize {
        self.scorers.len()
    }

    /// Whether this accumulator contains no queries.
    pub fn is_empty(&self) -> bool {
        self.scorers.is_empty()
    }

    /// The number of accepted candidate rows, including undefined scores.
    pub fn rows_seen(&self) -> usize {
        self.rows_seen
    }

    /// The number of coordinates required in every candidate row.
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// The requested maximum number of matches per query.
    pub fn k(&self) -> usize {
        self.k
    }

    /// The fixed similarity measure used throughout the stream.
    pub fn measure(&self) -> SimilarityMeasure {
        self.measure
    }
}

fn validate_block(
    candidates: &Array2<f64>,
    dimensions: usize,
    rows_seen: usize,
) -> Result<usize, StreamingSearchError> {
    if candidates.ncols() != dimensions {
        return Err(StreamingSearchError::BlockDimensionMismatch {
            expected: dimensions,
            actual: candidates.ncols(),
        });
    }
    rows_seen
        .checked_add(candidates.nrows())
        .ok_or(StreamingSearchError::RowCountOverflow {
            rows_seen,
            block_rows: candidates.nrows(),
        })
}

fn merge_best(
    previous: &[SimilarityMatch],
    block: &[SimilarityMatch],
    k: usize,
) -> Vec<SimilarityMatch> {
    let count = k.min(previous.len().saturating_add(block.len()));
    let mut merged = Vec::with_capacity(count);
    let (mut left, mut right) = (0, 0);
    while merged.len() < count {
        let take_previous = right == block.len()
            || (left < previous.len()
                && (previous[left].score > block[right].score
                    || (previous[left].score == block[right].score
                        && previous[left].index < block[right].index)));
        if take_previous {
            merged.push(previous[left]);
            left += 1;
        } else {
            merged.push(block[right]);
            right += 1;
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::{StreamingSearchError, StreamingTopK, StreamingTopKMany};
    use crate::{SearchOptions, SimilarityMeasure};
    use ndarray::{array, Array2};

    #[test]
    fn row_count_overflow_is_transactional_even_for_zero_k_or_invalid_queries() {
        for (query, k) in [
            (array![1.0, 2.0], 1),
            (array![1.0, 2.0], 0),
            (array![0.0, 0.0], 1),
        ] {
            let mut stream =
                StreamingTopK::new(query, k, SimilarityMeasure::CosineSimilarity, None);
            stream.add_block(&array![[1.0, 2.0]]).unwrap();
            stream.rows_seen = usize::MAX;
            let previous = stream.matches().to_vec();
            assert_eq!(
                stream.add_block(&array![[1.0, 2.0]]).unwrap_err(),
                StreamingSearchError::RowCountOverflow {
                    rows_seen: usize::MAX,
                    block_rows: 1,
                }
            );
            assert_eq!(stream.rows_seen(), usize::MAX);
            assert_eq!(stream.matches(), previous);
            stream.add_block(&Array2::zeros((0, 2))).unwrap();
            assert_eq!(stream.rows_seen(), usize::MAX);
            assert_eq!(stream.matches(), previous);
        }
    }

    #[test]
    fn final_representable_rows_keep_global_ids_and_tie_order() {
        let mut stream = StreamingTopK::new(
            array![1.0, 0.0],
            2,
            SimilarityMeasure::CosineSimilarity,
            None,
        );
        stream.rows_seen = usize::MAX - 2;
        stream.add_block(&array![[1.0, 0.0], [2.0, 0.0]]).unwrap();
        assert_eq!(stream.rows_seen(), usize::MAX);
        assert_eq!(
            stream
                .matches()
                .iter()
                .map(|hit| hit.index)
                .collect::<Vec<_>>(),
            [usize::MAX - 2, usize::MAX - 1]
        );
    }

    #[test]
    fn many_query_row_overflow_is_transactional_even_when_no_scores_are_needed() {
        for queries in [
            Array2::zeros((0, 2)),
            array![[1.0, 2.0]],
            array![[1.0, 2.0], [2.0, 1.0]],
            Array2::zeros((3, 2)),
        ] {
            for k in [0, 2] {
                let mut stream = StreamingTopKMany::new(
                    queries.clone(),
                    k,
                    SimilarityMeasure::CosineSimilarity,
                    None,
                );
                stream.add_block(&array![[1.0, 2.0]]).unwrap();
                stream.rows_seen = usize::MAX;
                let previous = stream.matches().to_vec();
                assert_eq!(
                    stream.add_block(&array![[1.0, 2.0]]).unwrap_err(),
                    StreamingSearchError::RowCountOverflow {
                        rows_seen: usize::MAX,
                        block_rows: 1,
                    }
                );
                assert_eq!(stream.rows_seen(), usize::MAX);
                assert_eq!(stream.matches(), previous);
                stream.add_block(&Array2::zeros((0, 2))).unwrap();
                assert_eq!(stream.rows_seen(), usize::MAX);
                assert_eq!(stream.matches(), previous);
            }
        }
    }

    #[test]
    fn many_query_final_representable_ids_match_single_streams_for_every_metric() {
        let queries = array![[1.0, 0.0, 2.0, 4.0, 2.0], [3.0, 1.0, 4.0, 2.0, 0.0]];
        let rows = array![
            [1.0, 0.0, 2.0, 4.0, 2.0],
            [3.0, 1.0, 4.0, 2.0, 0.0],
            [1.0, 0.0, 2.0, 4.0, 2.0],
        ];
        for measure in SimilarityMeasure::ALL {
            let mut many = StreamingTopKMany::new(queries.clone(), 3, measure, Some(42));
            many.rows_seen = usize::MAX - 3;
            many.add_block(&rows).unwrap();
            assert_eq!(many.rows_seen(), usize::MAX);
            for (query_index, query) in queries.rows().into_iter().enumerate() {
                let mut single = StreamingTopK::new(query.to_owned(), 3, measure, Some(42));
                single.rows_seen = usize::MAX - 3;
                single.add_block(&rows).unwrap();
                assert_eq!(many.matches()[query_index], single.matches());
                assert!(many.matches()[query_index]
                    .iter()
                    .all(|entry| entry.index >= usize::MAX - 3));
            }
        }
    }

    #[test]
    fn many_filtered_global_exclusions_handle_the_last_representable_rows() {
        let queries = array![
            [1.0, 0.0, 2.0, 4.0, 2.0],
            [3.0, 1.0, 4.0, 2.0, 0.0],
            [0.0, 3.0, 1.0, 2.0, 4.0],
        ];
        let rows = queries.clone();
        let exclusions = [Some(usize::MAX - 2), Some(0), Some(usize::MAX)];
        for measure in SimilarityMeasure::ALL {
            let mut baseline = StreamingTopKMany::new(queries.clone(), 3, measure, Some(42));
            baseline.rows_seen = usize::MAX - 3;
            baseline.add_block(&rows).unwrap();
            let mut filtered = StreamingTopKMany::new(queries.clone(), 3, measure, Some(42));
            filtered.rows_seen = usize::MAX - 3;
            filtered.add_block_filtered(
                &rows,
                SearchOptions { exclude_index: Some(0), ..SearchOptions::default() },
                Some(&exclusions),
            ).unwrap();
            for (query, &excluded) in exclusions.iter().enumerate() {
                let expected: Vec<_> = baseline.matches()[query].iter().copied()
                    .filter(|hit| hit.index != usize::MAX - 3 && Some(hit.index) != excluded)
                    .collect();
                assert_eq!(filtered.matches()[query], expected);
            }
            assert_eq!(filtered.rows_seen(), usize::MAX);
            let before = filtered.matches().to_vec();
            filtered.add_block_filtered(&Array2::zeros((0, 5)),
                SearchOptions::default(), Some(&exclusions)).unwrap();
            assert_eq!(filtered.matches(), before);
            assert_eq!(filtered.add_block_filtered(&rows, SearchOptions::default(), Some(&exclusions)),
                Err(StreamingSearchError::RowCountOverflow { rows_seen: usize::MAX, block_rows: 3 }));
            assert_eq!(filtered.rows_seen(), usize::MAX);
            assert_eq!(filtered.matches(), before);
        }
    }
}
