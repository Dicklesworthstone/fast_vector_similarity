//! Exact top-k retrieval over successive contiguous candidate blocks.

use crate::search::{select_top_k_filtered, QueryScorer};
use crate::{SearchError, SearchOptions, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2};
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
        let mut block_best = select_top_k_filtered(
            candidates.nrows(),
            self.k,
            true,
            options,
            None,
            |index| self.scorer.score(offset + index, candidates.row(index), None),
        );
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
    use super::{StreamingSearchError, StreamingTopK};
    use crate::SimilarityMeasure;
    use ndarray::{array, Array2};

    #[test]
    fn row_count_overflow_is_transactional_even_for_zero_k_or_invalid_queries() {
        for (query, k) in [
            (array![1.0, 2.0], 1),
            (array![1.0, 2.0], 0),
            (array![0.0, 0.0], 1),
        ] {
            let mut stream = StreamingTopK::new(query, k, SimilarityMeasure::CosineSimilarity, None);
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
            stream.matches().iter().map(|hit| hit.index).collect::<Vec<_>>(),
            [usize::MAX - 2, usize::MAX - 1]
        );
    }
}
