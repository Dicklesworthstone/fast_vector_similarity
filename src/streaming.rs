//! Top-k retrieval over successive exact blocks or approximate cosine LSH shards.

#[path = "streaming_lsh.rs"]
mod lsh;

use crate::index::persistence::SnapshotReader;
use crate::search::{
    retain_best, select_top_k_filtered, select_top_k_range, shares_distance_marginals,
    sorted_matches, QueryScorer, RankedMatch,
};
use crate::{CandidateSelection, SearchError, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2, Axis};
use rayon::prelude::*;
use std::{cmp::Reverse, collections::BinaryHeap, error::Error, fmt};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// An invalid candidate block supplied to a streaming search.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StreamingSearchError {
    BlockDimensionMismatch { expected: usize, actual: usize },
    IndexMeasureMismatch {
        expected: SimilarityMeasure,
        actual: SimilarityMeasure,
    },
    RowCountOverflow { rows_seen: usize, block_rows: usize },
    InvalidLshProbeCount { probes: usize, maximum: usize },
    InvalidFilter(SearchError),
}

impl fmt::Display for StreamingSearchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlockDimensionMismatch { expected, actual } => write!(
                formatter,
                "candidate block has {actual} coordinates per row; expected {expected}"
            ),
            Self::IndexMeasureMismatch { expected, actual } => write!(
                formatter,
                "candidate index uses {actual}; expected {expected}"
            ),
            Self::RowCountOverflow {
                rows_seen,
                block_rows,
            } => write!(
                formatter,
                "adding {block_rows} candidate rows to {rows_seen} rows exceeds the supported row count"
            ),
            Self::InvalidFilter(error) => write!(formatter, "invalid candidate block filter: {error}"),
            Self::InvalidLshProbeCount { probes, maximum } => write!(
                formatter,
                "probes_per_table must be in 1..={maximum} for this LSH shard; got {probes}"
            ),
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

// Both raw blocks and persisted/prepared shards share validation, selection,
// global row numbering and merging. An index is never copied or reconstructed.
#[derive(Clone, Copy)]
enum CandidateBlock<'a> {
    Raw(&'a Array2<f64>),
    Prepared(&'a SimilarityIndex),
}

// A shared representation of only the raw rows used by active query
// shortlists. Selectors retain their original row IDs; this map changes only
// coordinate lookup. None means the complete logical block was prepared.
struct ShortlistPreparation {
    index: SimilarityIndex,
    original_ids: Option<Vec<usize>>,
}

impl ShortlistPreparation {
    fn score(&self, scorer: &QueryScorer<'_>, row: usize, global_row: usize) -> f64 {
        let stored = self.original_ids.as_ref().map_or(row, |ids| {
            ids.binary_search(&row).expect("eligible row is in the prepared union")
        });
        self.index.score_with_row_id(scorer, stored, global_row)
    }
}

impl CandidateBlock<'_> {
    fn rows(self) -> usize {
        match self {
            Self::Raw(candidates) => candidates.nrows(),
            Self::Prepared(index) => index.len(),
        }
    }

    fn validate_schema(
        self,
        dimensions: usize,
        measure: SimilarityMeasure,
    ) -> Result<(), StreamingSearchError> {
        let actual = match self {
            Self::Raw(candidates) => candidates.ncols(),
            Self::Prepared(index) => index.dimensions(),
        };
        if actual != dimensions {
            return Err(StreamingSearchError::BlockDimensionMismatch {
                expected: dimensions,
                actual,
            });
        }
        if let Self::Prepared(index) = self {
            if index.measure() != measure {
                return Err(StreamingSearchError::IndexMeasureMismatch {
                    expected: measure,
                    actual: index.measure(),
                });
            }
        }
        Ok(())
    }

    fn score(self, scorer: &QueryScorer<'_>, index: usize, row_id: usize) -> f64 {
        match self {
            Self::Raw(candidates) => scorer.score(row_id, candidates.row(index), None),
            Self::Prepared(prepared) => prepared.score_with_row_id(scorer, index, row_id),
        }
    }
}

/// Incremental top-k search without retaining the candidate corpus.
///
/// Each added block continues the same logical corpus. Row IDs are zero-based
/// positions in the concatenation of all accepted blocks, including rows whose
/// scores are undefined. Empty blocks do not advance those IDs. The query is
/// owned, with cosine or Spearman preparation performed once for the stream.
/// Raw blocks or prepared indexes are borrowed only for the duration of each
/// [`Self::add_block`] or [`Self::add_index`] call.
///
/// For exact raw/prepared appends, deterministic measures or an explicit seed
/// give results equal to searching the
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
///
/// Cosine streams can also accept approximate candidate coverage through
/// [`Self::add_lsh_index`] and [`Self::add_lsh_file`]. Exact block methods retain
/// the guarantees above; LSH methods rank only retrieved shard candidates and
/// merge their exact cosine scores into the same global result. Shards may use
/// independent hyperplanes and configurations. Saved shards keep postings and
/// embeddings on disk while searches use the saved planes and bounded buffers.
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

    /// Own one query row's cached representation from an immutable index.
    ///
    /// The metric and dimensions come from the query index. Cached coordinates,
    /// ranks, and histograms are copied without normalizing, ranking, or binning
    /// them again. Raw-only metrics prepare the selected row once. The source
    /// index can be dropped after this call; later appends need no raw query.
    /// Row bounds are checked even for k = 0 or an undefined query.
    pub fn from_index(
        queries: &SimilarityIndex,
        query_row: usize,
        k: usize,
        seed: Option<u64>,
    ) -> Result<Self, SearchError> {
        if query_row >= queries.len() {
            return Err(SearchError::QueryIndexOutOfBounds {
                index: query_row,
                query_count: queries.len(),
            });
        }
        Ok(Self {
            scorer: queries.query_scorer(query_row, seed).into_owned(),
            dimensions: queries.dimensions(),
            k,
            measure: queries.measure(),
            rows_seen: 0,
            best: Vec::new(),
        })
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
        self.add_block_inner(CandidateBlock::Raw(candidates), options)
    }

    /// Scan a prepared index as the next contiguous shard of the corpus.
    ///
    /// The index must have this stream's measure and query dimension. Cached
    /// norms, ranks and histograms are used directly, including after loading
    /// an index snapshot; no raw vectors are needed or reconstructed. The
    /// index is borrowed only for this call and may be released afterward.
    ///
    /// Shard-local row zero receives global ID [`Self::rows_seen`]. Scores and
    /// ties use the same global IDs as raw blocks, so raw and prepared blocks
    /// can be freely interleaved without changing seeded results. Empty shards
    /// consume no IDs. Validation still occurs for k = 0 or undefined queries,
    /// and a rejected shard leaves the stream unchanged.
    pub fn add_index(&mut self, index: &SimilarityIndex) -> Result<(), StreamingSearchError> {
        self.add_index_filtered(index, SearchOptions::default())
    }

    /// Scan eligible rows from a prepared shard without copying its data.
    ///
    /// Filters use shard-local row IDs, exactly as block-local filters in
    /// [`Self::add_block_filtered`]. The selection must have `index.len()` as
    /// its corpus length. All rows advance global IDs, even when excluded or
    /// undefined, and options affect only this shard. Schema, filters and
    /// cumulative row limits are validated before any mutation or early return.
    pub fn add_index_filtered(
        &mut self,
        index: &SimilarityIndex,
        options: SearchOptions<'_>,
    ) -> Result<(), StreamingSearchError> {
        self.add_block_inner(CandidateBlock::Prepared(index), options)
    }

    fn add_block_inner(
        &mut self,
        block: CandidateBlock<'_>,
        options: SearchOptions<'_>,
    ) -> Result<(), StreamingSearchError> {
        block.validate_schema(self.dimensions, self.measure)?;
        let rows = block.rows();
        options
            .validate(rows)
            .map_err(StreamingSearchError::InvalidFilter)?;
        let next_rows = validate_row_count(rows, self.rows_seen)?;
        if options.candidate_count(rows) == 0
            || self.k == 0
            || !self.scorer.valid_query
        {
            self.rows_seen = next_rows;
            return Ok(());
        }

        let offset = self.rows_seen;
        let mut block_best =
            select_top_k_filtered(rows, self.k, true, options, None, |index| {
                block.score(&self.scorer, index, offset + index)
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


    /// Search a saved prepared snapshot without loading the complete corpus.
    ///
    /// At most chunk_rows prepared rows are held at once. Candidate preparation
    /// is restored exactly, and seeded scores use global IDs after prior blocks.
    /// A positive chunk_rows is required. Every byte, row, checksum and trailing
    /// EOF is validated even with k = 0 or an undefined query. Read/format errors
    /// leave both matches and rows_seen unchanged; invalid schema or options
    /// report io::ErrorKind::InvalidInput.
    pub fn add_reader(
        &mut self,
        reader: impl Read,
        chunk_rows: usize,
    ) -> io::Result<()> {
        self.add_reader_filtered(reader, chunk_rows, SearchOptions::default())
    }

    /// Search a snapshot with filters local to the complete saved corpus.
    ///
    /// Selection and exclusion positions refer to the snapshot, independent
    /// of chunk_rows. All snapshot rows advance global IDs, including filtered
    /// and undefined rows. Options affect only this append. Results are adopted
    /// only after the complete snapshot passes validation.
    pub fn add_reader_filtered(
        &mut self,
        reader: impl Read,
        chunk_rows: usize,
        options: SearchOptions<'_>,
    ) -> io::Result<()> {
        self.add_snapshot_filtered(SnapshotReader::new(reader)?, chunk_rows, options)
    }

    /// Open and search a prepared snapshot using bounded candidate storage.
    pub fn add_file(
        &mut self,
        path: impl AsRef<Path>,
        chunk_rows: usize,
    ) -> io::Result<()> {
        self.add_reader(File::open(path)?, chunk_rows)
    }

    /// Open a snapshot and apply filters local to its complete saved corpus.
    pub fn add_file_filtered(
        &mut self,
        path: impl AsRef<Path>,
        chunk_rows: usize,
        options: SearchOptions<'_>,
    ) -> io::Result<()> {
        self.add_reader_filtered(File::open(path)?, chunk_rows, options)
    }

    // Python reads the header before building a validated sparse selection.
    // Keeping the same reader avoids reopening the file or racing its identity.
    pub(crate) fn add_snapshot_filtered<R: Read>(
        &mut self,
        snapshot: SnapshotReader<R>,
        chunk_rows: usize,
        options: SearchOptions<'_>,
    ) -> io::Result<()> {
        let next_rows = validate_snapshot(
            &snapshot, chunk_rows, self.dimensions, self.measure, self.rows_seen, options,
        )?;
        let mut best = self.best.clone();
        visit_snapshot(snapshot, chunk_rows, self.rows_seen, options, |index, offset, options| {
            let matches = snapshot_matches(
                index, &self.scorer, self.k, options, None, offset, true,
            );
            best = merge_best(&best, &matches, self.k);
        })?;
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

/// Top-k retrieval for many queries in one pass over candidate blocks.
///
/// Queries are owned and prepared once. Each accepted block is shared by every
/// query, so a disk-backed or generated corpus need only be read once. For
/// multiple queries, cosine/Pearson norms, Spearman/Hoeffding ranks, and NMI/JSD
/// histograms are prepared once per block and reused across all queries. A
/// sparse candidate selection prepares only selected rows, preserving their
/// original global IDs. Shared-filter distance searches can reuse each eligible
/// candidate marginal across nonconstant queries, retaining at most 32 marginals
/// at a time. This covers full distance correlation and sampled vectors within
/// the 1,000-observation limit. Sparse IDs and exclusions keep their original
/// row numbering; smaller scans retain existing scheduling and merge paths.
/// Other metrics read raw rows directly. Prepared shards supplied through
/// [`Self::add_index`] retain their saved representations. A single query uses the same borrowed-block scoring as
/// [`StreamingTopK`].
///
/// Results are in query order. For exact raw/prepared appends with deterministic
/// metrics or an explicit seed,
/// each result exactly matches a separate [`StreamingTopK`] over the same
/// corpus, independently of block boundaries, query order, or worker count.
/// The seed is reused independently for each query; randomized candidate
/// streams use global row IDs in the concatenation of all accepted blocks.
/// Equal scores favor smaller global IDs, and undefined scores are omitted.
/// Each metric retains its documented approximation or randomization.
///
/// For q queries of d coordinates, persistent storage is O(q * (d + k)),
/// independent of the total corpus size. No query-by-corpus score matrix is
/// allocated. A prepared raw block adds O(selected rows * d) temporary storage
/// and O(selected rows) IDs for a sparse selection; without a selection all
/// block rows are prepared. Small query batches split sufficiently large
/// candidate selections among spare workers; other batches parallelize query
/// chunks. Both plans bound active query/partition heaps by
/// `rayon::current_num_threads()`, giving O(workers * k) selection and merge
/// storage, plus metric working storage. All block storage is released before
/// [`Self::add_block`] returns.
///
/// Cosine streams can interleave exact blocks with [`Self::add_lsh_index`] or
/// [`Self::add_lsh_file`] for approximate retrieval over independent ANN shards.
/// These methods merge exact scores for each shard's retrieved candidates;
/// they do not promise exhaustive coverage unless every bucket is probed.
/// File-backed appends read postings and embeddings in bounded buffers and
/// stage up to k matches per query before advancing the stream.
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

    /// Own all query rows from a prepared or loaded index, in their saved order.
    ///
    /// Cached coordinates, ranks, and histograms are copied once without
    /// repeating their preparation or reconstructing the raw query corpus.
    /// Raw-only metrics prepare each row once. The index supplies the measure
    /// and dimensions, including when it contains no queries, and can be
    /// released after this call. Persistent storage remains O(q * (d + k)).
    /// Seeds use each candidate's global row ID, exactly as in [`Self::new`].
    pub fn from_index(
        queries: &SimilarityIndex,
        k: usize,
        seed: Option<u64>,
    ) -> Self {
        let scorers = (0..queries.len()).into_par_iter()
            .map(|row| queries.query_scorer(row, seed).into_owned()).collect();
        Self {
            scorers,
            dimensions: queries.dimensions(),
            k,
            measure: queries.measure(),
            rows_seen: 0,
            best: vec![Vec::new(); queries.len()],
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
        self.add_block_inner(CandidateBlock::Raw(candidates), options, exclude_indices)
    }

    /// Scan a prepared index as the next shared shard for every query.
    ///
    /// The index must use this stream's fixed measure and dimension. Cached
    /// candidate preparation is borrowed directly, so a loaded shard can serve
    /// every query without raw vectors or a second candidate representation.
    /// No index data is retained after this call.
    ///
    /// Raw blocks and prepared shards may be interleaved. All rows receive
    /// contiguous global IDs in append order; seeded scores, undefined rows
    /// and ties behave exactly as in [`Self::add_block`]. A rejected shard
    /// leaves every result and rows_seen unchanged, including with no queries,
    /// k = 0, or undefined queries.
    pub fn add_index(&mut self, index: &SimilarityIndex) -> Result<(), StreamingSearchError> {
        self.add_index_filtered(index, SearchOptions::default(), None)
    }

    /// Filter and rank a prepared shard for every query without copying it.
    ///
    /// Shared selection and exclusion use shard-local IDs; per-query
    /// `exclude_indices` use global corpus IDs, exactly as in
    /// [`Self::add_block_filtered`]. IDs outside this shard are ignored. Every
    /// supplied row advances the global count, and filters apply only to this
    /// append. Schema, filters, exclusion counts and row limits are validated
    /// before any mutation, including when no score evaluation is needed.
    pub fn add_index_filtered(
        &mut self,
        index: &SimilarityIndex,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<(), StreamingSearchError> {
        self.add_block_inner(CandidateBlock::Prepared(index), options, exclude_indices)
    }

    /// Rank each query against its own block-local candidate selection. The
    /// optional additional exclusions are global IDs in the full stream.
    /// Multiple active queries share preparation of their eligible row union
    /// for cached metrics. Sparse shortlists do not copy the complete block.
    /// Distance marginals are shared in windows of at most 32 eligible rows;
    /// merging shortlist cursors uses O(queries) metadata without collecting
    /// the complete union. Approximate distance uses this only at or below
    /// its sampling cap. Constants retain zero scores against finite rows.
    /// Original row IDs still determine random streams and tie ordering.
    pub fn add_block_with_options(
        &mut self,
        candidates: &Array2<f64>,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<(), StreamingSearchError> {
        self.add_filtered_rows(CandidateBlock::Raw(candidates), options, exclude_indices)
    }

    /// Append a prepared shard using distinct shard-local filters for each query.
    pub fn add_index_with_options(
        &mut self,
        index: &SimilarityIndex,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<(), StreamingSearchError> {
        self.add_filtered_rows(CandidateBlock::Prepared(index), options, exclude_indices)
    }

    // The pinned file scan validates options against the complete snapshot
    // before decoding. Use whole-file IDs and avoid copying each query's
    // shortlist into a new selection for every candidate block.
    pub(crate) fn rank_file_chunk_with_options(
        &mut self,
        chunk: &SimilarityIndex,
        options: &[SearchOptions<'_>],
        exclusions: Option<&[Option<usize>]>,
    ) {
        debug_assert_eq!(options.len(), self.len());
        debug_assert_eq!(chunk.measure(), self.measure);
        debug_assert_eq!(chunk.dimensions(), self.dimensions);
        rank_shortlist_chunk(
            &mut self.best, &self.scorers, self.k, CandidateBlock::Prepared(chunk),
            self.measure, 0, self.rows_seen, options, exclusions, None,
        );
        self.rows_seen += chunk.len();
    }

    fn validate_query_options(
        &self,
        rows: usize,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<(), StreamingSearchError> {
        if options.len() != self.len() {
            return Err(StreamingSearchError::InvalidFilter(SearchError::QueryOptionsCountMismatch {
                expected: self.len(), actual: options.len(),
            }));
        }
        for option in options {
            option.validate(rows).map_err(StreamingSearchError::InvalidFilter)?;
        }
        if let Some(excluded) = exclude_indices {
            if excluded.len() != self.len() {
                return Err(StreamingSearchError::InvalidFilter(SearchError::ExclusionCountMismatch {
                    expected: self.len(), actual: excluded.len(),
                }));
            }
        }
        Ok(())
    }

    fn add_filtered_rows(
        &mut self,
        block: CandidateBlock<'_>,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<(), StreamingSearchError> {
        block.validate_schema(self.dimensions, self.measure)?;
        self.validate_query_options(block.rows(), options, exclude_indices)?;
        let next = validate_row_count(block.rows(), self.rows_seen)?;
        let active = |query: usize| self.scorers[query].valid_query
            && options[query].candidate_count(block.rows()) != 0;
        let active_count = (0..self.len()).filter(|&query| active(query)).take(2).count();
        if self.k == 0 || active_count == 0 {
            self.rows_seen = next;
            return Ok(());
        }
        let prepared = match (block, self.measure) {
            (CandidateBlock::Raw(candidates), SimilarityMeasure::CosineSimilarity
            | SimilarityMeasure::PearsonCorrelation
            | SimilarityMeasure::SpearmanRho
            | SimilarityMeasure::HoeffdingD
            | SimilarityMeasure::NormalizedMutualInformation
            | SimilarityMeasure::JensenShannonDependencyMeasure) if active_count > 1 => {
                let original_ids = if (0..self.len()).any(|query| {
                    active(query) && options[query].selection.is_none()
                }) {
                    None
                } else {
                    // Deduplicate while collecting: overlapping shortlists
                    // retain O(unique eligible rows) temporary IDs, not one
                    // ID per query hit. No full-block bitmap is allocated.
                    let mut union = std::collections::BTreeSet::new();
                    for (query, option) in options.iter().enumerate().filter(|&(query, _)| active(query)) {
                        let self_id = exclude_indices.and_then(|ids| ids[query]);
                        union.extend(option.selection.expect("active queries have a shortlist")
                            .indices().iter().copied().filter(|&row| {
                                option.exclude_index != Some(row)
                                    && self_id != Some(self.rows_seen + row)
                            }));
                    }
                    if union.is_empty() {
                        self.rows_seen = next;
                        return Ok(());
                    }
                    (union.len() < candidates.nrows()).then(|| union.into_iter().collect::<Vec<_>>())
                };
                let owned = match &original_ids {
                    Some(ids) => Array2::from_shape_fn((ids.len(), candidates.ncols()), |(row, column)| {
                        candidates[(ids[row], column)]
                    }),
                    None => Array2::from_shape_vec(
                        candidates.dim(), candidates.iter().copied().collect(),
                    ).expect("logical coordinates preserve the candidate block shape"),
                };
                Some(ShortlistPreparation {
                    index: SimilarityIndex::new(owned, self.measure), original_ids,
                })
            }
            _ => None,
        };
        rank_shortlist_chunk(
            &mut self.best, &self.scorers, self.k, block, self.measure,
            self.rows_seen, 0, options, exclude_indices,
            prepared.as_ref(),
        );
        self.rows_seen = next;
        Ok(())
    }

    fn add_block_inner(
        &mut self,
        block: CandidateBlock<'_>,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<(), StreamingSearchError> {
        block.validate_schema(self.dimensions, self.measure)?;
        let rows = block.rows();
        options
            .validate(rows)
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
        let next_rows = validate_row_count(rows, self.rows_seen)?;
        if options.candidate_count(rows) == 0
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
                .filter(|&local| local < rows)
        };
        if self.len() == 1 {
            let scorer = &self.scorers[0];
            let mut block_best = select_top_k_filtered(
                rows,
                k,
                true,
                options,
                query_exclusion(0),
                |index| block.score(scorer, index, offset + index),
            );
            for entry in &mut block_best {
                entry.index += offset;
            }
            self.best[0] = merge_best(&self.best[0], &block_best, k);
            self.rows_seen = next_rows;
            return Ok(());
        }

        if shares_distance_marginals(self.measure, &self.scorers)
            && shared_distance_scan(&self.best, rows, options)
        {
            rank_distance_block(
                &mut self.best, &self.scorers, k, block, self.measure, offset, options, exclude_indices,
            );
            self.rows_seen = next_rows;
            return Ok(());
        }

        // Only the metrics with reusable corpus preparation need an owned
        // block. For sparse selections, prepare just the eligible rows and
        // retain their original local IDs. Their sorted order also preserves
        // the original-ID tie order in the compact top-k heaps.
        let (prepared, original_ids) = match (block, self.measure) {
            (CandidateBlock::Raw(candidates), SimilarityMeasure::CosineSimilarity
            | SimilarityMeasure::PearsonCorrelation
            | SimilarityMeasure::SpearmanRho
            | SimilarityMeasure::HoeffdingD
            | SimilarityMeasure::NormalizedMutualInformation
            | SimilarityMeasure::JensenShannonDependencyMeasure) => {
                let original_ids = options.selection.filter(|selection| selection.len() < rows)
                    .map(|selection| {
                        selection.indices().iter().copied()
                            .filter(|&index| options.exclude_index != Some(index))
                            .collect::<Vec<_>>()
                    });
                if original_ids.as_ref().is_some_and(Vec::is_empty) {
                    self.rows_seen = next_rows;
                    return Ok(());
                }
                // Copy logical coordinates, including for strided arrays.
                // The compact map and matrix scale with selected rows, never
                // with the size of the full raw block's backing allocation.
                let owned = match &original_ids {
                    Some(indices) => Array2::from_shape_fn(
                        (indices.len(), candidates.ncols()),
                        |(row, column)| candidates[(indices[row], column)],
                    ),
                    None => Array2::from_shape_vec(
                        candidates.dim(), candidates.iter().copied().collect(),
                    ).expect("logical coordinates retain the candidate block shape"),
                };
                (Some(SimilarityIndex::new(owned, self.measure)), original_ids)
            }
            _ => (None, None),
        };
        let block = prepared.as_ref().map_or(block, CandidateBlock::Prepared);
        let scan_rows = original_ids.as_ref().map_or(rows, Vec::len);
        let scan_options = if original_ids.is_some() {
            SearchOptions {
                selection: None,
                exclude_index: None,
                min_score: options.min_score,
            }
        } else {
            options
        };
        let original_index = |index| original_ids.as_ref().map_or(index, |ids| ids[index]);
        let scan_exclusion = |query| {
            let excluded = query_exclusion(query);
            match &original_ids {
                Some(ids) => excluded.and_then(|index| ids.binary_search(&index).ok()),
                None => excluded,
            }
        };
        if let Some(plan) = crate::query_batch::SmallQueryPlan::new(
            self.len(), scan_options.candidate_count(scan_rows),
        ) {
            // The partition plan scans compact positions when preparation
            // narrowed the block. Exclusions and comparisons use that same
            // position space; only seed IDs and published matches are global.
            let results = plan.rank(
                k,
                scan_options,
                |query| self.scorers[query].valid_query,
                scan_exclusion,
                |query, index| block.score(
                    &self.scorers[query], index, offset + original_index(index),
                ),
            );
            for (result, mut block_best) in self.best.iter_mut().zip(results) {
                for entry in &mut block_best {
                    entry.index = offset + original_index(entry.index);
                }
                *result = merge_best(result, &block_best, k);
            }
            self.rows_seen = next_rows;
            return Ok(());
        }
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
                        scan_rows,
                        k,
                        false,
                        scan_options,
                        scan_exclusion(chunk * chunk_rows + within_chunk),
                        |index| block.score(scorer, index, offset + original_index(index)),
                    );
                    for entry in &mut block_best {
                        entry.index = offset + original_index(entry.index);
                    }
                    *result = merge_best(result, &block_best, k);
                }
            });
        self.rows_seen = next_rows;
        Ok(())
    }


    /// Search one saved prepared snapshot for every query in a single pass.
    ///
    /// At most chunk_rows prepared rows are held at once and shared across all
    /// queries. No full corpus or query-by-corpus score matrix is allocated.
    /// A positive chunk_rows is required. The complete snapshot, including
    /// checksum and EOF, is validated before adopting any result or row count,
    /// even for k = 0, no queries, or undefined queries. I/O and format errors
    /// preserve the stream; invalid schema/options report InvalidInput.
    pub fn add_reader(
        &mut self,
        reader: impl Read,
        chunk_rows: usize,
    ) -> io::Result<()> {
        self.add_reader_filtered(reader, chunk_rows, SearchOptions::default(), None)
    }

    /// Search a saved snapshot with complete-snapshot filters and query self IDs.
    ///
    /// Shared selection and exclude_index positions are local to the complete
    /// saved snapshot, independent of chunk_rows. Per-query exclude_indices are
    /// global IDs, exactly as in add_index_filtered. Every supplied row advances
    /// the global count, and filters affect only this append. All query results
    /// are committed together after checksum and end-of-stream validation.
    pub fn add_reader_filtered(
        &mut self,
        reader: impl Read,
        chunk_rows: usize,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<()> {
        self.add_snapshot_filtered(
            SnapshotReader::new(reader)?, chunk_rows, options, exclude_indices,
        )
    }

    /// Open and search a prepared snapshot using bounded candidate storage.
    pub fn add_file(
        &mut self,
        path: impl AsRef<Path>,
        chunk_rows: usize,
    ) -> io::Result<()> {
        self.add_reader(File::open(path)?, chunk_rows)
    }

    /// Open a snapshot with whole-snapshot filters and global query exclusions.
    pub fn add_file_filtered(
        &mut self,
        path: impl AsRef<Path>,
        chunk_rows: usize,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<()> {
        self.add_reader_filtered(File::open(path)?, chunk_rows, options, exclude_indices)
    }

    /// Append one complete snapshot with a separate selection and threshold per
    /// query. Selections and option exclusions address the whole snapshot.
    /// Additional exclusions address the global stream. Results are committed
    /// only after validation of the checksum and exact end of stream.
    pub fn add_reader_with_options(
        &mut self,
        reader: impl Read,
        chunk_rows: usize,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<()> {
        self.add_snapshot_with_options(SnapshotReader::new(reader)?, chunk_rows, options, exclude_indices)
    }

    /// Open and append one saved index using independent whole-file selections.
    pub fn add_file_with_options(
        &mut self,
        path: impl AsRef<Path>,
        chunk_rows: usize,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<()> {
        self.add_reader_with_options(File::open(path)?, chunk_rows, options, exclude_indices)
    }

    pub(crate) fn add_snapshot_with_options<R: Read>(
        &mut self,
        snapshot: SnapshotReader<R>,
        chunk_rows: usize,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<()> {
        let base = self.rows_seen;
        let next = validate_snapshot(
            &snapshot, chunk_rows, self.dimensions, self.measure, base, SearchOptions::default(),
        )?;
        self.validate_query_options(snapshot.len(), options, exclude_indices).map_err(snapshot_input)?;
        let mut staged = self.best.clone();
        visit_snapshot(snapshot, chunk_rows, base, SearchOptions::default(), |chunk, offset, _| {
            rank_shortlist_chunk(
                &mut staged, &self.scorers, self.k, CandidateBlock::Prepared(chunk),
                self.measure, base, offset - base, options, exclude_indices,
                None,
            );
        })?;
        self.best = staged;
        self.rows_seen = next;
        Ok(())
    }

    pub(crate) fn add_snapshot_filtered<R: Read>(
        &mut self,
        snapshot: SnapshotReader<R>,
        chunk_rows: usize,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<()> {
        let next_rows = validate_snapshot(
            &snapshot, chunk_rows, self.dimensions, self.measure, self.rows_seen, options,
        )?;
        if let Some(excluded) = exclude_indices {
            if excluded.len() != self.len() {
                return Err(snapshot_input(StreamingSearchError::InvalidFilter(
                    SearchError::ExclusionCountMismatch {
                        expected: self.len(), actual: excluded.len(),
                    },
                )));
            }
        }
        let mut best = self.best.clone();
        let score_any = self.k != 0 && self.scorers.iter().any(|scorer| scorer.valid_query);
        let shared_distance = score_any && shares_distance_marginals(self.measure, &self.scorers);
        visit_snapshot(snapshot, chunk_rows, self.rows_seen, options, |index, offset, options| {
            if !score_any || options.candidate_count(index.len()) == 0 {
                return;
            }
            if shared_distance && shared_distance_scan(&best, index.len(), options) {
                rank_distance_block(
                    &mut best, &self.scorers, self.k, CandidateBlock::Prepared(index),
                    self.measure, offset, options, exclude_indices,
                );
                return;
            }
            let query_exclusion = |query: usize| {
                exclude_indices
                    .and_then(|excluded| excluded[query])
                    .and_then(|global| global.checked_sub(offset))
                    .filter(|&local| local < index.len())
            };
            if self.len() == 1 {
                let matches = snapshot_matches(
                    index, &self.scorers[0], self.k, options, query_exclusion(0), offset, true,
                );
                best[0] = merge_best(&best[0], &matches, self.k);
                return;
            }
            if let Some(plan) = crate::query_batch::SmallQueryPlan::new(
                self.len(), options.candidate_count(index.len()),
            ) {
                let results = plan.rank(
                    self.k,
                    options,
                    |query| self.scorers[query].valid_query,
                    query_exclusion,
                    |query, row| index.score_with_row_id(&self.scorers[query], row, offset + row),
                );
                for (result, mut matches) in best.iter_mut().zip(results) {
                    for entry in &mut matches {
                        entry.index += offset;
                    }
                    *result = merge_best(result, &matches, self.k);
                }
                return;
            }
            // Bound active query heaps even if a metric uses nested Rayon work.
            let workers = rayon::current_num_threads().min(self.len());
            let queries_per_chunk = self.len() / workers + usize::from(self.len() % workers != 0);
            best.par_chunks_mut(queries_per_chunk)
                .zip(self.scorers.par_chunks(queries_per_chunk))
                .enumerate()
                .for_each(|(chunk, (results, scorers))| {
                    for (within_chunk, (result, scorer)) in results.iter_mut().zip(scorers).enumerate() {
                        let query = chunk * queries_per_chunk + within_chunk;
                        let matches = snapshot_matches(
                            index, scorer, self.k, options, query_exclusion(query), offset, false,
                        );
                        *result = merge_best(result, &matches, self.k);
                    }
                });
        })?;
        self.best = best;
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


fn snapshot_input(error: StreamingSearchError) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, error)
}

fn validate_snapshot<R: Read>(
    snapshot: &SnapshotReader<R>,
    chunk_rows: usize,
    dimensions: usize,
    measure: SimilarityMeasure,
    rows_seen: usize,
    options: SearchOptions<'_>,
) -> io::Result<usize> {
    if chunk_rows == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "chunk_rows must be positive"));
    }
    if snapshot.dimensions() != dimensions {
        return Err(snapshot_input(StreamingSearchError::BlockDimensionMismatch {
            expected: dimensions, actual: snapshot.dimensions(),
        }));
    }
    if snapshot.measure() != measure {
        return Err(snapshot_input(StreamingSearchError::IndexMeasureMismatch {
            expected: measure, actual: snapshot.measure(),
        }));
    }
    options.validate(snapshot.len())
        .map_err(|error| snapshot_input(StreamingSearchError::InvalidFilter(error)))?;
    validate_row_count(snapshot.len(), rows_seen).map_err(snapshot_input)
}

// Filters describe the complete snapshot. Rebase only the selected row IDs
// belonging to each chunk; binary searches avoid rescanning a large selection.
// All row data is still decoded and validated, including unselected rows.
fn visit_snapshot<R: Read>(
    mut snapshot: SnapshotReader<R>,
    chunk_rows: usize,
    global_offset: usize,
    options: SearchOptions<'_>,
    mut visit: impl FnMut(&SimilarityIndex, usize, SearchOptions<'_>),
) -> io::Result<()> {
    snapshot.skip_empty_raw_rows();
    let mut chunk_start = 0;
    while snapshot.remaining_rows() != 0 {
        let index = snapshot.read_chunk(chunk_rows)?;
        let chunk_end = chunk_start + index.len();
        let selection = options.selection.map(|selection| {
            let indices = selection.indices();
            let start = indices.partition_point(|&row| row < chunk_start);
            let end = indices.partition_point(|&row| row < chunk_end);
            CandidateSelection::new(
                index.len(), indices[start..end].iter().map(|&row| row - chunk_start),
            ).expect("validated snapshot selection remains within chunk bounds")
        });
        let exclude_index = options.exclude_index
            .and_then(|row| row.checked_sub(chunk_start))
            .filter(|&row| row < index.len());
        let chunk_options = SearchOptions {
            selection: selection.as_ref(), exclude_index, min_score: options.min_score,
        };
        visit(&index, global_offset + chunk_start, chunk_options);
        chunk_start = chunk_end;
    }
    snapshot.finish()
}

// Decide from eligible work, not the full block's row count. Sparse selections
// and exclusions retain the same scheduling and long-history safeguards as
// unrestricted scans.
fn shared_distance_scan(
    best: &[Vec<SimilarityMatch>],
    rows: usize,
    options: SearchOptions<'_>,
) -> bool {
    let count = options.candidate_count(rows);
    // Keep spare-worker candidate partitions when a small query batch benefits.
    count != 0 && crate::query_batch::SmallQueryPlan::new(best.len(), count).is_none()
        // A long sorted history is cheaper to merge with a short eligible block.
        && best.iter().all(|matches| matches.len() <= count)
}

// Every query needs the candidate's same univariate marginal. Bound the
// cache even when add_index receives an entire in-memory corpus. Each query
// owns one heap across all sub-blocks, so k does not multiply by their count.
// Sparse positions map directly to original local IDs: no full selection map
// or candidate matrix is copied, and a common exclusion is never prepared.
fn rank_distance_block(
    best: &mut [Vec<SimilarityMatch>],
    scorers: &[QueryScorer<'_>],
    k: usize,
    block: CandidateBlock<'_>,
    measure: SimilarityMeasure,
    offset: usize,
    options: SearchOptions<'_>,
    exclude_indices: Option<&[Option<usize>]>,
) {
    const MARGINAL_BLOCK_ROWS: usize = 32;
    // Use the previous results as the heap backing storage. Only one row
    // needs conversion space at a time.
    let mut heaps: Vec<BinaryHeap<_>> = best.iter_mut()
        .map(|matches| std::mem::take(matches).into_iter().map(RankedMatch).collect())
        .collect();
    let count = options.candidate_count(block.rows());
    for start in (0..count).step_by(MARGINAL_BLOCK_ROWS) {
        let width = (count - start).min(MARGINAL_BLOCK_ROWS);
        let marginals: Vec<_> = (start..start + width).into_par_iter().filter_map(|position| {
            let row = options.selection.map_or(position, |selected| selected.indices()[position]);
            if options.exclude_index == Some(row) { return None; }
            let marginal = match block {
                CandidateBlock::Prepared(index) => index.query_scorer(row, None).into_owned(),
                CandidateBlock::Raw(candidates) => QueryScorer::from_owned(
                    candidates.row(row).to_owned(), measure, None,
                ),
            };
            Some((row, marginal))
        }).collect();
        heaps.par_iter_mut().zip(scorers).enumerate().for_each(|(query_row, (heap, query))| {
            if !query.valid_query { return; }
            let excluded = exclude_indices.and_then(|indices| indices[query_row]);
            for (row, candidate) in &marginals {
                let index = offset + *row;
                if excluded == Some(index) { continue; }
                let score = query.score_prepared_distance(candidate);
                if score.is_finite()
                    && options.min_score.map_or(true, |minimum| score >= minimum)
                {
                    retain_best(heap, RankedMatch(SimilarityMatch { index, score }), k);
                }
            }
        });
    }
    for (result, heap) in best.iter_mut().zip(heaps) {
        *result = sorted_matches(heap);
    }
}

// Each scorer sees only its selected positions within this chunk. File scans
// share decoded candidates, keep the original IDs for seeds and ties, and use
// query-parallel bounded heaps rather than allocating a score matrix.
fn rank_shortlist_chunk(
    best: &mut [Vec<SimilarityMatch>],
    scorers: &[QueryScorer<'_>],
    k: usize,
    block: CandidateBlock<'_>,
    measure: SimilarityMeasure,
    base: usize,
    chunk_start: usize,
    options: &[SearchOptions<'_>],
    exclude_indices: Option<&[Option<usize>]>,
    prepared: Option<&ShortlistPreparation>,
) {
    if k == 0 || block.rows() == 0 || best.is_empty() {
        return;
    }
    let cached_distance = shares_distance_marginals(measure, scorers)
        && rank_shortlist_distance_chunk(
            best, scorers, k, block, measure, base, chunk_start, options, exclude_indices,
        );
    let range = chunk_start..chunk_start + block.rows();
    let single = best.len() == 1;
    let workers = rayon::current_num_threads().min(best.len());
    let chunk_rows = best.len() / workers + usize::from(best.len() % workers != 0);
    // Bound simultaneously active query heaps even when a metric performs
    // nested Rayon work; a task retains just one query's heap at a time.
    best.par_chunks_mut(chunk_rows).enumerate().for_each(|(chunk, results)| {
        for (within, previous) in results.iter_mut().enumerate() {
            let query = chunk * chunk_rows + within;
            let scorer = &scorers[query];
            if !scorer.valid_query || cached_distance && scorer.prepares_distance_candidate() {
                continue;
            }
            let excluded = exclude_indices.and_then(|ids| ids[query])
                .and_then(|id| id.checked_sub(base));
            let mut current = select_top_k_range(range.clone(), k, single, options[query], excluded, |row| {
                prepared.map_or_else(
                    || block.score(scorer, row - chunk_start, base + row),
                    |prepared| prepared.score(scorer, row - chunk_start, base + row),
                )
            });
            if !current.is_empty() {
                for entry in &mut current { entry.index += base; }
                *previous = merge_best(previous, &current, k);
            }
        }
    });
}

// Advance one sorted shortlist, or an implicit unrestricted selection. The
// positions are bounded to this decoded chunk, while IDs still address the
// original block/snapshot. Both exclusions are applied before preparation.
fn next_shortlist_row(
    options: SearchOptions<'_>,
    excluded: Option<usize>,
    mut position: usize,
    end: usize,
) -> Option<(usize, usize)> {
    while position < end {
        let row = options.selection.map_or(position, |selection| selection.indices()[position]);
        if options.exclude_index != Some(row) && excluded != Some(row) {
            return Some((row, position));
        }
        position += 1;
    }
    None
}

// Share at most 32 candidate marginals without allocating the complete union
// or its query/candidate incidence matrix. A k-way merge holds one next ID per
// nonconstant query; each touched query gets a 32-bit mask for this window.
// Constants retain their existing O(d) candidate-validity checks, and rows
// used by only one nonconstant query retain ordinary one-candidate scoring.
// Work is proportional to eligible shortlist entries rather than queries times
// the full union, so mostly disjoint sparse selections remain sparse. Cursor,
// mask and work metadata use O(queries) space, and candidate storage is O(32*d).
// Existing result vectors become heap backing storage; only participating
// queries are converted, and the long-history/short-block merge path is kept.
#[allow(clippy::too_many_arguments)]
fn rank_shortlist_distance_chunk(
    best: &mut [Vec<SimilarityMatch>],
    scorers: &[QueryScorer<'_>],
    k: usize,
    block: CandidateBlock<'_>,
    measure: SimilarityMeasure,
    base: usize,
    chunk_start: usize,
    options: &[SearchOptions<'_>],
    exclude_indices: Option<&[Option<usize>]>,
) -> bool {
    const MARGINAL_BLOCK_ROWS: usize = 32;
    let chunk_end = chunk_start + block.rows();
    let exclusion = |query: usize| exclude_indices.and_then(|ids| ids[query])
        .and_then(|global| global.checked_sub(base));
    // Entries are (original row, query, position, end position). Repeated row
    // IDs are consumed together, and each query contributes at most one entry.
    let mut cursors = BinaryHeap::new();
    for (query, scorer) in scorers.iter().enumerate() {
        if !scorer.prepares_distance_candidate() { continue; }
        let (start, end) = options[query].selection.map_or((chunk_start, chunk_end), |selection| {
            let ids = selection.indices();
            (ids.partition_point(|&row| row < chunk_start), ids.partition_point(|&row| row < chunk_end))
        });
        let Some((row, position)) = next_shortlist_row(options[query], exclusion(query), start, end) else {
            continue;
        };
        if best[query].len() > end - start { return false; }
        cursors.push(Reverse((row, query, position, end)));
    }
    // A constant query needs only candidate validity, and a single nonconstant
    // query cannot amortize candidate preparation over repeated comparisons.
    if cursors.len() < 2 { return false; }

    // Distinct query lists can overlap in their bounding ranges without
    // sharing any eligible row. Check the actual sorted IDs before converting
    // results or allocating cache windows. Each query has one cursor, so an
    // equal heap head after a pop necessarily belongs to another query. Stop
    // at the first reusable candidate; fully disjoint lists keep the ordinary
    // query-parallel scan with only O(queries) preflight metadata.
    let mut probe = cursors.clone();
    let mut overlapping = false;
    while let Some(Reverse((row, query, position, end))) = probe.pop() {
        if probe.peek().is_some_and(|entry| entry.0.0 == row) {
            overlapping = true;
            break;
        }
        if let Some((next, position)) = next_shortlist_row(
            options[query], exclusion(query), position + 1, end,
        ) {
            probe.push(Reverse((next, query, position, end)));
        }
    }
    if !overlapping { return false; }
    drop(probe);

    let mut heaps: Vec<Option<BinaryHeap<RankedMatch>>> = (0..best.len()).map(|_| None).collect();
    for &Reverse((_, query, _, _)) in &cursors {
        heaps[query] = Some(std::mem::take(&mut best[query]).into_iter().map(RankedMatch).collect());
    }
    let mut masks = vec![0_u32; best.len()];
    let mut active = Vec::new();
    let mut rows = Vec::with_capacity(MARGINAL_BLOCK_ROWS);
    let mut shared = Vec::with_capacity(MARGINAL_BLOCK_ROWS);
    let mut work = Vec::new();
    while !cursors.is_empty() {
        rows.clear();
        shared.clear();
        while rows.len() < MARGINAL_BLOCK_ROWS {
            let Some(&Reverse((row, _, _, _))) = cursors.peek() else { break; };
            let bit = 1_u32 << rows.len();
            let mut users = 0;
            while cursors.peek().is_some_and(|entry| entry.0.0 == row) {
                let Reverse((_, query, position, end)) = cursors.pop().expect("matching cursor exists");
                users += 1;
                if masks[query] == 0 { active.push(query); }
                masks[query] |= bit;
                if let Some((next, position)) = next_shortlist_row(
                    options[query], exclusion(query), position + 1, end,
                ) {
                    cursors.push(Reverse((next, query, position, end)));
                }
            }
            rows.push(row);
            shared.push(users > 1);
        }
        let marginals: Vec<_> = rows.par_iter().zip(&shared).map(|(&row, &shared)| {
            if !shared { return None; }
            let local = row - chunk_start;
            Some(match block {
                CandidateBlock::Prepared(index) => index.query_scorer(local, None).into_owned(),
                CandidateBlock::Raw(candidates) => QueryScorer::from_owned(
                    candidates.row(local).to_owned(), measure, None,
                ),
            })
        }).collect();
        for &query in &active {
            work.push((query, masks[query], heaps[query].take().expect("active query owns one heap")));
        }
        work.par_iter_mut().for_each(|(query, mask, heap)| {
            let query = *query;
            let mut remaining = *mask;
            while remaining != 0 {
                let position = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1;
                let index = base + rows[position];
                let score = marginals[position].as_ref().map_or_else(
                    || block.score(&scorers[query], rows[position] - chunk_start, index),
                    |candidate| scorers[query].score_prepared_distance(candidate),
                );
                if score.is_finite()
                    && options[query].min_score.map_or(true, |minimum| score >= minimum)
                {
                    retain_best(heap, RankedMatch(SimilarityMatch { index, score }), k);
                }
            }
        });
        for (query, _, heap) in work.drain(..) {
            heaps[query] = Some(heap);
            masks[query] = 0;
        }
        active.clear();
    }
    for (previous, heap) in best.iter_mut().zip(heaps) {
        if let Some(heap) = heap { *previous = sorted_matches(heap); }
    }
    true
}

fn snapshot_matches(
    index: &SimilarityIndex,
    scorer: &QueryScorer<'_>,
    k: usize,
    options: SearchOptions<'_>,
    query_exclusion: Option<usize>,
    offset: usize,
    parallel: bool,
) -> Vec<SimilarityMatch> {
    if !scorer.valid_query {
        return Vec::new();
    }
    let mut matches = select_top_k_filtered(
        index.len(), k, parallel, options, query_exclusion,
        |row| index.score_with_row_id(scorer, row, offset + row),
    );
    for entry in &mut matches { entry.index += offset; }
    matches
}

fn validate_row_count(block_rows: usize, rows_seen: usize) -> Result<usize, StreamingSearchError> {
    rows_seen
        .checked_add(block_rows)
        .ok_or(StreamingSearchError::RowCountOverflow {
            rows_seen,
            block_rows,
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
    use crate::{CandidateSelection, SearchOptions, SimilarityIndex, SimilarityMeasure};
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
            let index = SimilarityIndex::new(array![[1.0, 2.0]], stream.measure());
            assert_eq!(
                stream.add_index(&index).unwrap_err(),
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
                let index = SimilarityIndex::new(array![[1.0, 2.0]], stream.measure());
                assert_eq!(
                    stream.add_index(&index).unwrap_err(),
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

    #[test]
    fn prepared_shards_keep_the_last_global_ids_and_query_exclusions() {
        let queries = array![[1.0, 0.0, 2.0, 4.0, 2.0], [3.0, 1.0, 4.0, 2.0, 0.0]];
        let rows = array![
            [1.0, 0.0, 2.0, 4.0, 2.0],
            [3.0, 1.0, 4.0, 2.0, 0.0],
            [1.0, 0.0, 2.0, 4.0, 2.0],
        ];
        let exclusions = [Some(usize::MAX - 2), Some(0)];
        for measure in SimilarityMeasure::ALL {
            let index = SimilarityIndex::new(rows.clone(), measure);
            let mut many = StreamingTopKMany::new(queries.clone(), 3, measure, Some(42));
            many.rows_seen = usize::MAX - 3;
            many.add_index_filtered(&index, SearchOptions::default(), Some(&exclusions)).unwrap();
            assert_eq!(many.rows_seen(), usize::MAX);
            for (query_index, query) in queries.rows().into_iter().enumerate() {
                let mut raw = StreamingTopK::new(query.to_owned(), 3, measure, Some(42));
                raw.rows_seen = usize::MAX - 3;
                raw.add_block(&rows).unwrap();
                let mut prepared = StreamingTopK::new(query.to_owned(), 3, measure, Some(42));
                prepared.rows_seen = usize::MAX - 3;
                prepared.add_index(&index).unwrap();
                assert_eq!(prepared.matches(), raw.matches());
                let expected: Vec<_> = raw.matches().iter().copied()
                    .filter(|entry| Some(entry.index) != exclusions[query_index]).collect();
                assert_eq!(many.matches()[query_index], expected);
                assert!(prepared.matches().iter().all(|entry| entry.index >= usize::MAX - 3));
            }
        }
    }

    #[test]
    fn sparse_raw_preparation_preserves_final_global_ids_and_transactional_overflow() {
        let rows = Array2::from_shape_fn((9, 1013), |(row, column)| {
            let row = if row == 8 { 1 } else { row };
            ((column * column + (row + 3) * column + row * 11) % 47) as f64
        });
        let queries = Array2::from_shape_fn((3, 1013), |(row, column)| rows[(row, column)]);
        let selection = CandidateSelection::new(9, [8, 5, 2, 1, 8]).unwrap();
        let offset = usize::MAX - rows.nrows();
        let exclusions = [Some(offset + 1), Some(offset + 8), Some(0)];
        for measure in [SimilarityMeasure::CosineSimilarity,
            SimilarityMeasure::PearsonCorrelation, SimilarityMeasure::SpearmanRho,
            SimilarityMeasure::HoeffdingD, SimilarityMeasure::NormalizedMutualInformation,
            SimilarityMeasure::JensenShannonDependencyMeasure]
        {
            let mut stream = StreamingTopKMany::new(queries.clone(), 3, measure, Some(42));
            stream.rows_seen = offset;
            stream.add_block_filtered(&rows, SearchOptions {
                selection: Some(&selection), exclude_index: Some(5), min_score: None,
            }, Some(&exclusions)).unwrap();
            for (query_index, query) in queries.rows().into_iter().enumerate() {
                let mut raw = StreamingTopK::new(query.to_owned(), 9, measure, Some(42));
                raw.rows_seen = offset;
                raw.add_block(&rows).unwrap();
                let expected: Vec<_> = raw.matches().iter().copied()
                    .filter(|hit| [1, 2, 8].contains(&(hit.index - offset))
                        && Some(hit.index) != exclusions[query_index]).collect();
                assert_eq!(stream.matches()[query_index], expected, "{measure:?}");
                for (actual, expected) in stream.matches()[query_index].iter().zip(expected) {
                    assert_eq!(actual.score.to_bits(), expected.score.to_bits());
                }
            }
            assert_eq!(stream.rows_seen(), usize::MAX);
            let previous = stream.matches().to_vec();
            assert_eq!(stream.add_block_filtered(&rows, SearchOptions {
                selection: Some(&selection), exclude_index: Some(5), min_score: None,
            }, Some(&exclusions)), Err(StreamingSearchError::RowCountOverflow {
                rows_seen: usize::MAX, block_rows: 9,
            }));
            assert_eq!(stream.rows_seen(), usize::MAX);
            assert_eq!(stream.matches(), previous);
        }
    }
}
