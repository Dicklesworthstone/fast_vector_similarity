//! Fused angular retrieval and cross-measure ranking from four saved corpora.

use super::{allocation, input, invalid, CosineLshError, CosineLshFileIndex};
use crate::index::persistence::{
    pinned::{query_row_range, FileCursor, PinnedSnapshot}, SnapshotReader,
};
use crate::search::{validate_dimensions, validate_many_exclusions};
use crate::{CandidateSelection, SearchError, SearchOptions, SimilarityMatch, SimilarityMeasure};
use std::{fs::File, io, iter::FusedIterator, ops::{Range, RangeBounds}, path::Path};

#[derive(Clone, Copy, Eq, PartialEq)]
enum State { Open, Validated, Closed, Failed }

/// Stream cross-measure ANN search when both queries and candidates exceed
/// memory. Angular and scoring query snapshots must describe the same rows in
/// the same order. The angular candidate snapshot and scoring candidate
/// snapshot must likewise align. Shapes and measures are checked; semantic
/// row identity remains the caller's responsibility.
///
/// Prepared cosine queries probe the actual saved hyperplanes. Independently
/// prepared scoring queries rank only retrieved, eligible candidate IDs using
/// the scoring measure. No raw queries or materialized candidate unions are
/// needed. One bounded query pair and one scoring candidate block are decoded
/// at a time. Each query block makes one sequential scoring-corpus pass and
/// retains its bucket cursors and bounded top-k heaps.
///
/// All four file generations are pinned across atomic pathname replacement.
/// The ANN snapshot validates on opening. Each scoring pass validates its
/// complete checksum and EOF and must match earlier passes. Both query files,
/// including skipped prefixes/suffixes, validate at exhaustion or finish.
/// Earlier output is provisional until that succeeds; the final selected
/// batch is withheld until validation. Inputs must remain immutable in place.
pub struct CosineLshFileRerankedTopK {
    angular_queries: Option<SnapshotReader<File>>,
    scoring_queries: Option<SnapshotReader<File>>,
    candidates: Option<CosineLshFileIndex>,
    scoring_source: Option<PinnedSnapshot>,
    first_scoring_pass: Option<SnapshotReader<FileCursor>>,
    query_rows: usize,
    candidate_rows: usize,
    dimensions: usize,
    measure: SimilarityMeasure,
    query_block_rows: usize,
    candidate_block_rows: usize,
    rows: Range<usize>,
    next_row: usize,
    k: usize,
    probes: usize,
    seed: u64,
    selection: Option<CandidateSelection>,
    query_selections: Option<Vec<Option<CandidateSelection>>>,
    excluded: Option<Vec<Option<usize>>>,
    exclude_index: Option<usize>,
    exclude_self: bool,
    min_score: Option<f64>,
    state: State,
}

impl CosineLshFileRerankedTopK {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        angular_query_path: impl AsRef<Path>, scoring_query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>, scoring_path: impl AsRef<Path>,
        k: usize, probes_per_table: usize, query_block_rows: usize,
        candidate_block_rows: usize, seed: Option<u64>, min_score: Option<f64>,
    ) -> io::Result<Self> {
        Self::open_range(angular_query_path, scoring_query_path, candidate_path, scoring_path,
            k, probes_per_table, query_block_rows, candidate_block_rows, seed, min_score, ..)
    }

    /// Apply shared original-candidate filters. Self exclusion removes the
    /// candidate matching the original query row ID, if that candidate exists.
    #[allow(clippy::too_many_arguments)]
    pub fn open_filtered(
        angular_query_path: impl AsRef<Path>, scoring_query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>, scoring_path: impl AsRef<Path>,
        k: usize, probes_per_table: usize, query_block_rows: usize,
        candidate_block_rows: usize, seed: Option<u64>, options: SearchOptions<'_>,
        exclude_self: bool,
    ) -> io::Result<Self> {
        Self::open_range_filtered(angular_query_path, scoring_query_path, candidate_path, scoring_path,
            k, probes_per_table, query_block_rows, candidate_block_rows, seed, options, exclude_self, ..)
    }

    /// Select original query rows for partitioned or resumable jobs. Use the
    /// same files, seed and probes to preserve scores across different blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn open_range(
        angular_query_path: impl AsRef<Path>, scoring_query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>, scoring_path: impl AsRef<Path>,
        k: usize, probes_per_table: usize, query_block_rows: usize,
        candidate_block_rows: usize, seed: Option<u64>, min_score: Option<f64>,
        rows: impl RangeBounds<usize>,
    ) -> io::Result<Self> {
        Self::open_range_filtered(angular_query_path, scoring_query_path, candidate_path, scoring_path,
            k, probes_per_table, query_block_rows, candidate_block_rows, seed,
            SearchOptions { min_score, ..Default::default() }, false, rows)
    }

    /// Filter and partition the queries without renumbering either corpus.
    /// Even empty ranges, zero k and empty selections validate all four files.
    #[allow(clippy::too_many_arguments)]
    pub fn open_range_filtered(
        angular_query_path: impl AsRef<Path>, scoring_query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>, scoring_path: impl AsRef<Path>,
        k: usize, probes_per_table: usize, query_block_rows: usize,
        candidate_block_rows: usize, seed: Option<u64>, options: SearchOptions<'_>,
        exclude_self: bool, rows: impl RangeBounds<usize>,
    ) -> io::Result<Self> {
        if query_block_rows == 0 || candidate_block_rows == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "query_block_rows and candidate_block_rows must be positive"));
        }
        SearchOptions { min_score: options.min_score, ..Default::default() }.validate(0).map_err(input)?;
        let angular_queries = SnapshotReader::new(File::open(angular_query_path)?)?;
        let scoring_queries = SnapshotReader::new(File::open(scoring_query_path)?)?;
        if angular_queries.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(input(SearchError::IndexMeasureMismatch {
                expected: SimilarityMeasure::CosineSimilarity, actual: angular_queries.measure(),
            }));
        }
        if angular_queries.len() != scoring_queries.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "angular and scoring query snapshots must have the same row count"));
        }
        validate_dimensions(scoring_queries.dimensions(), angular_queries.dimensions()).map_err(input)?;
        let rows = query_row_range(rows, angular_queries.len())?;
        let candidates = CosineLshFileIndex::open(candidate_path)?;
        candidates.validate_query(angular_queries.dimensions(), probes_per_table)?;
        options.validate(candidates.len()).map_err(input)?;
        let (scoring_source, first_scoring_pass) = PinnedSnapshot::open(scoring_path)?;
        if scoring_source.len() != candidates.len() {
            return Err(input(CosineLshError::RerankRowCountMismatch {
                expected: candidates.len(), actual: scoring_source.len(),
            }));
        }
        validate_dimensions(scoring_source.dimensions(), candidates.dimensions()).map_err(input)?;
        if scoring_source.measure() != scoring_queries.measure() {
            return Err(input(SearchError::IndexMeasureMismatch {
                expected: scoring_source.measure(), actual: scoring_queries.measure(),
            }));
        }
        Ok(Self {
            query_rows: angular_queries.len(), candidate_rows: candidates.len(),
            dimensions: candidates.dimensions(), measure: scoring_source.measure(),
            angular_queries: Some(angular_queries), scoring_queries: Some(scoring_queries),
            candidates: Some(candidates), scoring_source: Some(scoring_source),
            first_scoring_pass: Some(first_scoring_pass), query_block_rows, candidate_block_rows,
            rows, next_row: 0, k, probes: probes_per_table, seed: seed.unwrap_or_else(rand::random),
            selection: options.selection.cloned(), query_selections: None, excluded: None,
            exclude_index: options.exclude_index, exclude_self, min_score: options.min_score,
            state: State::Open,
        })
    }

    #[cfg(feature = "python")]
    pub(crate) fn configure_filters(&mut self, options: SearchOptions<'_>, exclude_self: bool) -> io::Result<()> {
        self.require_new()?;
        options.validate(self.candidate_rows).map_err(input)?;
        if options.selection.is_some() && self.query_selections.is_some() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "supply either shared or per-query candidate selections"));
        }
        self.selection = options.selection.cloned();
        self.exclude_index = options.exclude_index;
        self.min_score = options.min_score;
        self.exclude_self = exclude_self;
        Ok(())
    }

    /// Supply one optional selection per selected query, beginning at
    /// row_start. None permits every retrieved candidate; an empty selection
    /// permits none. Cannot be combined with a shared selection.
    pub fn with_query_selections(mut self, selections: Vec<Option<CandidateSelection>>) -> io::Result<Self> {
        self.require_new()?;
        if self.selection.is_some() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "supply either shared or per-query candidate selections"));
        }
        if selections.len() != self.rows.len() {
            return Err(input(SearchError::QueryOptionsCountMismatch {
                expected: self.rows.len(), actual: selections.len(),
            }));
        }
        for selection in selections.iter().flatten() {
            SearchOptions { selection: Some(selection), ..Default::default() }
                .validate(self.candidate_rows).map_err(input)?;
        }
        self.query_selections = Some(selections);
        Ok(self)
    }

    /// Supply one optional original-candidate exclusion per selected query.
    /// Shared, per-query and self exclusions all apply before top-k selection.
    pub fn with_exclude_indices(mut self, excluded: Vec<Option<usize>>) -> io::Result<Self> {
        self.require_new()?;
        validate_many_exclusions(Some(&excluded), self.rows.len(), self.candidate_rows).map_err(input)?;
        self.excluded = Some(excluded);
        Ok(self)
    }

    fn require_new(&self) -> io::Result<()> {
        if self.is_closed() || self.next_row != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "filters require a newly opened iterator"));
        }
        Ok(())
    }

    pub fn query_rows(&self) -> usize { self.query_rows }
    pub fn candidate_rows(&self) -> usize { self.candidate_rows }
    pub fn dimensions(&self) -> usize { self.dimensions }
    pub fn measure(&self) -> SimilarityMeasure { self.measure }
    pub fn query_block_rows(&self) -> usize { self.query_block_rows }
    pub fn candidate_block_rows(&self) -> usize { self.candidate_block_rows }
    pub fn row_start(&self) -> usize { self.rows.start }
    pub fn row_stop(&self) -> usize { self.rows.end }
    pub fn k(&self) -> usize { self.k }
    pub fn probes_per_table(&self) -> usize { self.probes }
    pub fn seed(&self) -> u64 { self.seed }
    pub fn min_score(&self) -> Option<f64> { self.min_score }
    pub fn exclude_index(&self) -> Option<usize> { self.exclude_index }
    pub fn exclude_self(&self) -> bool { self.exclude_self }
    pub fn is_closed(&self) -> bool { self.state != State::Open }
    pub fn is_validated(&self) -> bool { self.state == State::Validated }

    /// Release every file without reading or scoring further. Closing after
    /// successful validation preserves that status.
    pub fn close(&mut self) {
        self.angular_queries = None;
        self.scoring_queries = None;
        self.candidates = None;
        self.scoring_source = None;
        self.first_scoring_pass = None;
        if self.state == State::Open { self.state = State::Closed; }
    }

    fn fail(&mut self) {
        self.close();
        self.state = State::Failed;
    }

    /// Validate unread input without further retrieval or ranking. Success
    /// closes the iterator and is idempotent. A prematurely closed or failed
    /// iterator cannot subsequently claim complete validation.
    pub fn finish(&mut self) -> io::Result<()> {
        match self.state {
            State::Validated => return Ok(()),
            State::Closed | State::Failed => return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "angular reranking iterator is closed without complete validation")),
            State::Open => {}
        }
        let result = (|| {
            self.candidates.as_ref().expect("open iterator has candidates").check_source()?;
            self.skip_queries(self.query_rows - self.next_row)?;
            self.angular_queries.take().expect("open iterator has angular queries").finish()?;
            self.scoring_queries.take().expect("open iterator has scoring queries").finish()?;
            let source = self.scoring_source.as_mut().expect("open iterator has scoring source");
            if !source.is_validated() {
                let reader = match self.first_scoring_pass.take() {
                    Some(reader) => reader,
                    None => source.reader()?,
                };
                source.drain_pass(reader, self.candidate_block_rows)?;
            }
            self.candidates.as_ref().expect("open iterator has candidates").check_source()
        })();
        if result.is_err() { self.fail(); } else {
            self.close();
            self.state = State::Validated;
        }
        result
    }

    fn skip_queries(&mut self, mut count: usize) -> io::Result<()> {
        while count != 0 {
            let limit = count.min(self.query_block_rows);
            let angular = self.angular_queries.as_mut().expect("open iterator has angular queries")
                .read_chunk(limit)?;
            let scoring = self.scoring_queries.as_mut().expect("open iterator has scoring queries")
                .read_chunk(limit)?;
            if angular.len() != limit || scoring.len() != limit {
                return Err(invalid("aligned query snapshots ended before their declared row count"));
            }
            count -= limit;
            self.next_row += limit;
        }
        Ok(())
    }

    fn next_batch(&mut self) -> io::Result<Option<(usize, Vec<Vec<SimilarityMatch>>)>> {
        if self.rows.is_empty() {
            self.finish()?;
            return Ok(None);
        }
        if self.next_row < self.rows.start { self.skip_queries(self.rows.start - self.next_row)?; }
        let offset = self.next_row;
        let limit = self.query_block_rows.min(self.rows.end - offset);
        let angular = self.angular_queries.as_mut().expect("open iterator has angular queries")
            .read_chunk(limit)?;
        let scoring = self.scoring_queries.as_mut().expect("open iterator has scoring queries")
            .read_chunk(limit)?;
        if angular.len() != limit || scoring.len() != limit {
            return Err(invalid("aligned query snapshots ended before their declared row count"));
        }
        self.next_row += limit;
        let first = offset - self.rows.start;
        let excluded = self.excluded.as_ref().map(|ids| &ids[first..first + limit]);
        let mut self_ids = Vec::new();
        if self.exclude_self {
            self_ids.try_reserve_exact(limit).map_err(allocation)?;
            self_ids.extend((offset..offset + limit).map(|row| (row < self.candidate_rows).then_some(row)));
        }
        let source = self.scoring_source.as_mut().expect("open iterator has scoring source");
        let reader = match self.first_scoring_pass.take() {
            Some(reader) => reader,
            None => source.reader()?,
        };
        let candidates = self.candidates.as_ref().expect("open iterator has candidates");
        let common = SearchOptions {
            selection: self.selection.as_ref(), exclude_index: self.exclude_index, min_score: self.min_score,
        };
        let selections = self.query_selections.as_ref();
        let (matches, reader) = candidates.rerank_prepared_snapshot(
            &angular, &scoring, reader, self.k, self.probes, Some(self.seed), self.candidate_block_rows,
            |row| SearchOptions {
                selection: match selections {
                    Some(selections) => selections[first + row].as_ref(),
                    None => common.selection,
                },
                ..common
            },
            excluded, self.exclude_self.then_some(self_ids.as_slice()),
        )?;
        source.validate_pass(reader)?;
        candidates.check_source()?;
        drop(angular);
        drop(scoring);
        if self.next_row == self.rows.end { self.finish()?; }
        Ok(Some((offset, matches)))
    }
}

impl Iterator for CosineLshFileRerankedTopK {
    type Item = io::Result<(usize, Vec<Vec<SimilarityMatch>>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.is_closed() { return None; }
        match self.next_batch() {
            Ok(batch) => batch.map(Ok),
            Err(error) => { self.fail(); Some(Err(error)) }
        }
    }
}

impl FusedIterator for CosineLshFileRerankedTopK {}
