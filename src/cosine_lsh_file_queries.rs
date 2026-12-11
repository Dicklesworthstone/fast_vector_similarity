//! Prepared and bounded saved-query retrieval against a pinned angular corpus.

use super::{allocation, input, invalid, BucketUnion, CosineLshFileIndex};
use crate::index::persistence::SnapshotReader;
use crate::search::{validate_many_exclusions, QueryScorer};
use crate::{CandidateSelection, SearchError, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use rayon::prelude::*;
use ndarray::ArrayView1;
use std::fs::File;
use std::io;
use std::iter::FusedIterator;
use std::ops::{Bound, Range, RangeBounds};
use std::path::Path;

impl CosineLshFileIndex {
    fn validate_prepared_queries(&self, queries: &SimilarityIndex, probes: usize) -> io::Result<()> {
        if queries.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(input(SearchError::IndexMeasureMismatch {
                expected: SimilarityMeasure::CosineSimilarity, actual: queries.measure(),
            }));
        }
        self.validate_query(queries.dimensions(), probes)
    }

    /// Retrieve angular shortlists directly from prepared cosine query rows.
    /// Coordinates and cached norms are reused without normalization. Undefined
    /// queries return empty selections. Limit query batches when retaining all
    /// shortlist IDs would be expensive; ranking methods stream their unions.
    pub fn candidates_index(
        &self, queries: &SimilarityIndex, probes_per_table: usize,
    ) -> io::Result<Vec<CandidateSelection>> {
        self.validate_prepared_queries(queries, probes_per_table)?;
        self.check_source()?;
        let rows = (0..queries.len()).into_par_iter().map(|row| {
            let scorer = queries.query_scorer(row, None);
            let mut ids = Vec::new();
            if let Some(values) = scorer.cosine_coordinates().filter(|_| self.valid_rows != 0) {
                let mut union = BucketUnion::new(self, values, probes_per_table, SearchOptions::default(), None)?;
                while let Some(id) = union.next_row()? {
                    ids.try_reserve(1).map_err(allocation)?;
                    ids.push(id);
                }
            }
            CandidateSelection::new(self.len(), ids).map_err(input)
        }).collect::<io::Result<Vec<_>>>()?;
        self.check_source()?;
        Ok(rows)
    }

    /// Rank prepared cosine queries without re-normalizing their saved rows.
    /// Results match resident angular retrieval, including exact score bits.
    /// Exclusions refer to this candidate corpus, with one entry per query.
    /// Matching query/candidate row IDs remain eligible unless excluded.
    pub fn top_k_index(
        &self, queries: &SimilarityIndex, k: usize, probes_per_table: usize,
        min_score: Option<f64>, exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.top_k_index_filtered(queries, k, probes_per_table,
            SearchOptions { min_score, ..Default::default() }, exclude_indices)
    }

    /// Apply a shared candidate selection, exclusion and threshold to prepared
    /// queries. The shared exclusion and per-query exclusions both apply.
    /// Query schema, filters and source identity validate even for empty input
    /// and k = 0. The complete batch is published only after every read succeeds.
    pub fn top_k_index_filtered(
        &self, queries: &SimilarityIndex, k: usize, probes_per_table: usize,
        options: SearchOptions<'_>, exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.validate_prepared_queries(queries, probes_per_table)?;
        options.validate(self.len()).map_err(input)?;
        validate_many_exclusions(exclude_indices, queries.len(), self.len()).map_err(input)?;
        self.rank_prepared_queries(queries, k, probes_per_table, |_| options, exclude_indices)
    }

    /// Rank prepared queries with one selection, threshold and exclusion per
    /// query. Each exclusion combines with its entry in exclude_indices.
    /// Candidate unions are streamed, so working storage contains only active
    /// workers' bounded buffers and the returned O(queries * k) match lists.
    pub fn top_k_index_with_options(
        &self, queries: &SimilarityIndex, k: usize, probes_per_table: usize,
        query_options: &[SearchOptions<'_>], exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.validate_prepared_queries(queries, probes_per_table)?;
        if query_options.len() != queries.len() {
            return Err(input(SearchError::QueryOptionsCountMismatch {
                expected: queries.len(), actual: query_options.len(),
            }));
        }
        for option in query_options { option.validate(self.len()).map_err(input)?; }
        validate_many_exclusions(exclude_indices, queries.len(), self.len()).map_err(input)?;
        self.rank_prepared_queries(queries, k, probes_per_table, |row| query_options[row], exclude_indices)
    }

    fn rank_prepared_queries<'a>(
        &self, queries: &SimilarityIndex, k: usize, probes: usize,
        options: impl Fn(usize) -> SearchOptions<'a> + Sync,
        excluded: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.check_source()?;
        let rows = (0..queries.len()).into_par_iter().map(|row| {
            let options = options(row);
            if k == 0 || self.valid_rows == 0 || options.candidate_count(self.rows) == 0 {
                return Ok(Vec::new());
            }
            let scorer = queries.query_scorer(row, None);
            self.rank_scorer(&scorer, k, probes, options, excluded.and_then(|ids| ids[row]))
        }).collect::<io::Result<Vec<_>>>()?;
        self.check_source()?;
        Ok(rows)
    }

    fn rank_scorer_excluding(
        &self, scorer: &QueryScorer<'_>, k: usize, probes: usize,
        options: SearchOptions<'_>, query_exclusion: Option<usize>, extra_exclusion: Option<usize>,
    ) -> io::Result<Vec<SimilarityMatch>> {
        let k = k.min(options.candidate_count(self.rows));
        if k == 0 || self.valid_rows == 0 { return Ok(Vec::new()); }
        let Some(query) = scorer.cosine_coordinates() else { return Ok(Vec::new()); };
        self.rank_candidates(query, k, probes, options, query_exclusion, |index, values, norm| {
            if Some(index) == extra_exclusion { f64::NAN }
            else { scorer.score(index, ArrayView1::from(values), Some(norm)) }
        })
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum State { Open, Validated, Closed, Failed }

fn query_range(rows: impl RangeBounds<usize>, count: usize) -> io::Result<Range<usize>> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "query row range is out of bounds");
    let start = match rows.start_bound() {
        Bound::Included(&row) => row,
        Bound::Excluded(&row) => row.checked_add(1).ok_or_else(invalid)?,
        Bound::Unbounded => 0,
    };
    let end = match rows.end_bound() {
        Bound::Included(&row) => row.checked_add(1).ok_or_else(invalid)?,
        Bound::Excluded(&row) => row,
        Bound::Unbounded => count,
    };
    if start > end || end > count { return Err(invalid()); }
    Ok(start..end)
}

/// Stream approximate cosine top-k retrieval from a saved prepared query
/// corpus against a saved angular candidate index. Both opened files stay
/// pinned, so replacing either pathname cannot switch generations mid-search.
/// Each item is an original query offset and one ranked list per query.
/// Scores, candidate IDs and ties match resident prepared-query ANN retrieval.
///
/// Only one query block, active workers' bounded candidate buffers, and one
/// output block are retained. No complete corpus, postings or shortlist batch
/// is loaded. Optional user-supplied filters occupy their own storage. The
/// angular snapshot validates in full on opening; its identity is checked for
/// each batch. The query checksum and exact EOF validate at exhaustion or
/// successful finish. Stage earlier output until validation succeeds. The
/// final selected batch is withheld until skipped query suffixes also validate.
pub struct CosineLshFileTopK {
    queries: Option<SnapshotReader<File>>,
    candidates: Option<CosineLshFileIndex>,
    query_rows: usize,
    candidate_rows: usize,
    dimensions: usize,
    block_rows: usize,
    rows: Range<usize>,
    next_row: usize,
    k: usize,
    probes: usize,
    selection: Option<CandidateSelection>,
    query_selections: Option<Vec<Option<CandidateSelection>>>,
    excluded: Option<Vec<Option<usize>>>,
    exclude_index: Option<usize>,
    exclude_self: bool,
    min_score: Option<f64>,
    state: State,
}

impl CosineLshFileTopK {
    pub fn open(
        query_path: impl AsRef<Path>, candidate_path: impl AsRef<Path>,
        k: usize, probes_per_table: usize, query_block_rows: usize, min_score: Option<f64>,
    ) -> io::Result<Self> {
        Self::open_range(query_path, candidate_path, k, probes_per_table, query_block_rows, min_score, ..)
    }

    /// Apply one selection and exclusion to all queries. With exclude_self,
    /// original query row i excludes candidate i if that candidate exists.
    pub fn open_filtered(
        query_path: impl AsRef<Path>, candidate_path: impl AsRef<Path>,
        k: usize, probes_per_table: usize, query_block_rows: usize,
        options: SearchOptions<'_>, exclude_self: bool,
    ) -> io::Result<Self> {
        Self::open_range_filtered(query_path, candidate_path, k, probes_per_table,
            query_block_rows, options, exclude_self, ..)
    }

    /// Restrict output to original query rows while validating the whole input.
    pub fn open_range(
        query_path: impl AsRef<Path>, candidate_path: impl AsRef<Path>,
        k: usize, probes_per_table: usize, query_block_rows: usize,
        min_score: Option<f64>, rows: impl RangeBounds<usize>,
    ) -> io::Result<Self> {
        Self::open_range_filtered(query_path, candidate_path, k, probes_per_table,
            query_block_rows, SearchOptions { min_score, ..Default::default() }, false, rows)
    }

    /// Filter global candidate IDs and select a half-open query row range.
    /// Empty ranges, k = 0 and empty filters still validate complete snapshots.
    #[allow(clippy::too_many_arguments)]
    pub fn open_range_filtered(
        query_path: impl AsRef<Path>, candidate_path: impl AsRef<Path>,
        k: usize, probes_per_table: usize, query_block_rows: usize,
        options: SearchOptions<'_>, exclude_self: bool, rows: impl RangeBounds<usize>,
    ) -> io::Result<Self> {
        if query_block_rows == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "query_block_rows must be positive"));
        }
        SearchOptions { min_score: options.min_score, ..Default::default() }.validate(0).map_err(input)?;
        let queries = SnapshotReader::new(File::open(query_path)?)?;
        if queries.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(input(SearchError::IndexMeasureMismatch {
                expected: SimilarityMeasure::CosineSimilarity, actual: queries.measure(),
            }));
        }
        let rows = query_range(rows, queries.len())?;
        let candidates = CosineLshFileIndex::open(candidate_path)?;
        candidates.validate_query(queries.dimensions(), probes_per_table)?;
        options.validate(candidates.len()).map_err(input)?;
        Ok(Self {
            query_rows: queries.len(), candidate_rows: candidates.len(), dimensions: queries.dimensions(),
            queries: Some(queries), candidates: Some(candidates), block_rows: query_block_rows,
            rows, next_row: 0, k, probes: probes_per_table, selection: options.selection.cloned(),
            query_selections: None, excluded: None, exclude_index: options.exclude_index,
            exclude_self, min_score: options.min_score, state: State::Open,
        })
    }

    // Python parses candidate filters after reading the pinned headers.
    #[cfg(feature = "python")]
    pub(crate) fn configure_filters(&mut self, options: SearchOptions<'_>, exclude_self: bool) -> io::Result<()> {
        self.require_new()?;
        options.validate(self.candidate_rows).map_err(input)?;
        if options.selection.is_some() && self.query_selections.is_some() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "supply either shared or per-query candidate selections"));
        }
        self.selection = options.selection.cloned();
        self.exclude_index = options.exclude_index;
        self.min_score = options.min_score;
        self.exclude_self = exclude_self;
        Ok(())
    }

    /// Consume one candidate selection per selected query, starting at
    /// row_start. None searches all candidates; an empty selection searches
    /// none. Shared and per-query selections are mutually exclusive. Common
    /// exclusions, self exclusion, and the inclusive threshold still apply.
    pub fn with_query_selections(mut self, selections: Vec<Option<CandidateSelection>>) -> io::Result<Self> {
        self.require_new()?;
        if self.selection.is_some() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "supply either shared or per-query candidate selections"));
        }
        if selections.len() != self.rows.len() {
            return Err(input(SearchError::QueryOptionsCountMismatch { expected: self.rows.len(), actual: selections.len() }));
        }
        for selection in selections.iter().flatten() {
            SearchOptions { selection: Some(selection), ..Default::default() }
                .validate(self.candidate_rows).map_err(input)?;
        }
        self.query_selections = Some(selections);
        Ok(self)
    }

    /// Consume one optional candidate exclusion per selected query. These
    /// exclusions combine with exclude_index and exclude_self, and always
    /// reference the full candidate corpus. Set before iteration or finish.
    pub fn with_exclude_indices(mut self, excluded: Vec<Option<usize>>) -> io::Result<Self> {
        self.require_new()?;
        validate_many_exclusions(Some(&excluded), self.rows.len(), self.candidate_rows).map_err(input)?;
        self.excluded = Some(excluded);
        Ok(self)
    }

    fn require_new(&self) -> io::Result<()> {
        if self.is_closed() || self.next_row != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "filters require a newly opened iterator"));
        }
        Ok(())
    }

    pub fn query_rows(&self) -> usize { self.query_rows }
    pub fn candidate_rows(&self) -> usize { self.candidate_rows }
    pub fn dimensions(&self) -> usize { self.dimensions }
    pub fn measure(&self) -> SimilarityMeasure { SimilarityMeasure::CosineSimilarity }
    pub fn query_block_rows(&self) -> usize { self.block_rows }
    pub fn row_start(&self) -> usize { self.rows.start }
    pub fn row_stop(&self) -> usize { self.rows.end }
    pub fn k(&self) -> usize { self.k }
    pub fn probes_per_table(&self) -> usize { self.probes }
    pub fn min_score(&self) -> Option<f64> { self.min_score }
    pub fn exclude_index(&self) -> Option<usize> { self.exclude_index }
    pub fn exclude_self(&self) -> bool { self.exclude_self }
    pub fn is_closed(&self) -> bool { self.state != State::Open }
    pub fn is_validated(&self) -> bool { self.state == State::Validated }

    /// Release both files immediately without validating unread query rows.
    /// Calling close after successful validation preserves validated status.
    pub fn close(&mut self) {
        self.queries = None;
        self.candidates = None;
        if self.state == State::Open { self.state = State::Closed; }
    }

    fn fail(&mut self) {
        self.close();
        self.state = State::Failed;
    }

    /// Drain unread query rows, verify their checksum and exact EOF, and check
    /// the candidate snapshot identity without computing any more rankings.
    /// Success closes both files and is idempotent; an unvalidated closed or
    /// failed iterator cannot be finished.
    pub fn finish(&mut self) -> io::Result<()> {
        match self.state {
            State::Validated => return Ok(()),
            State::Closed | State::Failed => return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "angular query iterator is closed without complete validation")),
            State::Open => {}
        }
        let result = (|| {
            self.candidates.as_ref().expect("open iterator has candidates").check_source()?;
            self.skip_queries(self.query_rows - self.next_row)?;
            self.queries.take().expect("open iterator has queries").finish()?;
            self.candidates.as_ref().expect("open iterator has candidates").check_source()
        })();
        if result.is_err() { self.fail(); } else {
            self.close();
            self.state = State::Validated;
        }
        result
    }

    fn skip_queries(&mut self, mut count: usize) -> io::Result<()> {
        let reader = self.queries.as_mut().expect("open iterator has queries");
        while count != 0 {
            let query = reader.read_chunk(count.min(self.block_rows))?;
            if query.is_empty() { return Err(invalid("query snapshot ended before its declared row count")); }
            count -= query.len();
            self.next_row += query.len();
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
        let query = self.queries.as_mut().expect("open iterator has queries")
            .read_chunk(self.block_rows.min(self.rows.end - offset))?;
        if query.is_empty() { return Err(invalid("query snapshot ended before its declared row count")); }
        self.next_row += query.len();
        let candidates = self.candidates.as_ref().expect("open iterator has candidates");
        candidates.check_source()?;
        let rows = (0..query.len()).into_par_iter().map(|row| {
            let original = offset + row;
            let selected_row = original - self.rows.start;
            let selection = match &self.query_selections {
                Some(selections) => selections[selected_row].as_ref(),
                None => self.selection.as_ref(),
            };
            let excluded = self.excluded.as_ref().and_then(|ids| ids[selected_row]);
            let self_id = (self.exclude_self && original < self.candidate_rows).then_some(original);
            let options = SearchOptions { selection, exclude_index: self.exclude_index, min_score: self.min_score };
            let scorer = query.query_scorer(row, None);
            // BucketUnion supports two exclusions. A third exclusion is only
            // needed when common, explicit per-query and self IDs all differ.
            // Removing it before retaining the heap keeps top-k complete.
            if let Some(self_id) = self_id.filter(|id| Some(*id) != excluded && Some(*id) != self.exclude_index) {
                candidates.rank_scorer_excluding(&scorer, self.k, self.probes, options, excluded, Some(self_id))
            } else {
                candidates.rank_scorer(&scorer, self.k, self.probes, options, excluded)
            }
        }).collect::<io::Result<Vec<_>>>()?;
        candidates.check_source()?;
        drop(query);
        if self.next_row == self.rows.end { self.finish()?; }
        Ok(Some((offset, rows)))
    }
}

impl Iterator for CosineLshFileTopK {
    type Item = io::Result<(usize, Vec<Vec<SimilarityMatch>>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.is_closed() { return None; }
        match self.next_batch() {
            Ok(batch) => batch.map(Ok),
            Err(error) => { self.fail(); Some(Err(error)) }
        }
    }
}

impl FusedIterator for CosineLshFileTopK {}
