//! Exact directed retrieval from two saved indexes.

use super::{PinnedSnapshot, ScoreFileTiles};
use crate::{CandidateSelection, SearchOptions, SimilarityMatch, SimilarityMeasure, StreamingTopKMany};
use std::io;
use std::iter::FusedIterator;
use std::ops::{Range, RangeBounds};
use std::path::Path;

/// Stream complete ranked matches for query rows against an independent saved
/// candidate corpus. Each item is a global query offset and one list per query,
/// ordered by descending finite score and ascending global candidate ID.
/// A finite minimum score is inclusive. Matching row IDs, including when both
/// paths point to the same snapshot, remain eligible by default. Filtered
/// constructors can restrict candidates by original row ID and exclude each
/// query's matching candidate ID. Duplicate vectors at other IDs stay eligible.
///
/// With the same seed, results match `candidates.top_k_index(&queries, k, seed)`
/// after thresholding. Each requested query block scans the candidates once and
/// holds bounded preparations and ranked matches without a dense matrix. Both
/// files are pinned. Stage emitted batches until exhaustion or successful
/// [`Self::finish`], which validates remaining input without computing scores.
pub struct ScoreFileTopK {
    scan: ScoreFileTiles,
    rows: Range<usize>,
    k: usize,
    min_score: Option<f64>,
    selection: Option<CandidateSelection>,
    query_selections: Option<Vec<Option<CandidateSelection>>>,
    exclude_index: Option<usize>,
    exclude_self: bool,
}

impl ScoreFileTopK {
    pub fn open(
        query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>,
        k: usize,
        seed: Option<u64>,
        query_block_rows: usize,
        candidate_block_rows: usize,
        min_score: Option<f64>,
    ) -> io::Result<Self> {
        Self::open_filtered(
            query_path, candidate_path, k, seed, query_block_rows, candidate_block_rows,
            SearchOptions { min_score, ..Default::default() }, false,
        )
    }

    /// Apply one candidate selection, exclusion, and threshold to every query.
    ///
    /// Options refer to original candidate IDs and are validated against the
    /// complete candidate snapshot, including for k = 0 and empty selections.
    /// The optional selection is cloned once; it may be dropped after opening.
    /// With `exclude_self`, candidate ID i is excluded for original query row i,
    /// regardless of whether the paths name the same file. A query ID beyond
    /// the candidate row count excludes nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn open_filtered(
        query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>,
        k: usize,
        seed: Option<u64>,
        query_block_rows: usize,
        candidate_block_rows: usize,
        options: SearchOptions<'_>,
        exclude_self: bool,
    ) -> io::Result<Self> {
        Self::open_range_filtered(
            query_path, candidate_path, k, seed, query_block_rows, candidate_block_rows,
            options, exclude_self, ..,
        )
    }

    /// Restrict the emitted query rows. Candidate IDs and seeded results remain
    /// global. Even an empty range validates both full snapshots on exhaustion.
    #[allow(clippy::too_many_arguments)]
    pub fn open_range(
        query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>,
        k: usize,
        seed: Option<u64>,
        query_block_rows: usize,
        candidate_block_rows: usize,
        min_score: Option<f64>,
        rows: impl RangeBounds<usize>,
    ) -> io::Result<Self> {
        Self::open_range_filtered(
            query_path, candidate_path, k, seed, query_block_rows, candidate_block_rows,
            SearchOptions { min_score, ..Default::default() }, false, rows,
        )
    }

    /// Filter candidates while restricting emitted query rows. Self exclusion
    /// uses original query IDs, not positions within this range or a batch.
    /// Skipped and unselected data still undergo full schema, checksum, and EOF
    /// validation before the selected final batch is returned.
    #[allow(clippy::too_many_arguments)]
    pub fn open_range_filtered(
        query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>,
        k: usize,
        seed: Option<u64>,
        query_block_rows: usize,
        candidate_block_rows: usize,
        options: SearchOptions<'_>,
        exclude_self: bool,
        rows: impl RangeBounds<usize>,
    ) -> io::Result<Self> {
        SearchOptions { min_score: options.min_score, ..Default::default() }.validate(0)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?;
        let scan = ScoreFileTiles::open_sources(
            query_path, candidate_path, seed, query_block_rows, candidate_block_rows,
        )?;
        let rows = super::super::pinned::query_row_range(rows, scan.query_rows())?;
        let mut search = Self {
            scan, rows, k, min_score: None, selection: None, query_selections: None, exclude_index: None, exclude_self: false,
        };
        search.configure_filters(options, exclude_self)?;
        Ok(search)
    }

    // The Python constructor parses selections after opening the headers. This
    // avoids reopening paths and validates before changing any filter state.
    // Call only on a newly opened iterator, before iteration or finish.
    pub(crate) fn configure_filters(
        &mut self,
        options: SearchOptions<'_>,
        exclude_self: bool,
    ) -> io::Result<()> {
        debug_assert_eq!(self.scan.next_query_offset, 0);
        debug_assert!(!self.is_closed());
        options.validate(self.candidate_rows())
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?;
        let selection = options.selection.cloned();
        self.selection = selection;
        self.exclude_index = options.exclude_index;
        self.min_score = options.min_score;
        self.exclude_self = exclude_self;
        Ok(())
    }

    /// Rerank a different set of global candidate IDs for each selected query.
    ///
    /// Pass one entry per row of the requested query range, in order. `None`
    /// searches every candidate and an empty selection returns no matches.
    /// Selections must refer to the complete candidate corpus. A common
    /// exclusion, self exclusion and minimum score still apply. This consumes
    /// the lists and requires a newly opened iterator without a common selection.
    /// Only shortlisted pairs are scored, but complete files still validate.
    pub fn with_query_selections(
        mut self,
        selections: Vec<Option<CandidateSelection>>,
    ) -> io::Result<Self> {
        if self.is_closed() || self.scan.next_query_offset != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "query selections require a newly opened iterator"));
        }
        if self.selection.is_some() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "supply either shared or per-query candidate selections"));
        }
        if selections.len() != self.rows.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!(
                "expected one candidate selection per selected query row ({}); got {}",
                self.rows.len(), selections.len(),
            )));
        }
        for selection in selections.iter().flatten() {
            SearchOptions { selection: Some(selection), ..Default::default() }
                .validate(self.candidate_rows())
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        }
        self.query_selections = Some(selections);
        Ok(self)
    }

    pub fn query_rows(&self) -> usize { self.scan.query_rows() }
    pub fn candidate_rows(&self) -> usize { self.scan.candidate_rows() }
    pub fn dimensions(&self) -> usize { self.scan.dimensions() }
    pub fn measure(&self) -> SimilarityMeasure { self.scan.measure() }
    pub fn query_block_rows(&self) -> usize { self.scan.query_block_rows() }
    pub fn candidate_block_rows(&self) -> usize { self.scan.candidate_block_rows() }
    pub fn row_start(&self) -> usize { self.rows.start }
    pub fn row_stop(&self) -> usize { self.rows.end }
    pub fn k(&self) -> usize { self.k }
    pub fn seed(&self) -> u64 { self.scan.seed() }
    pub fn min_score(&self) -> Option<f64> { self.min_score }
    pub fn exclude_index(&self) -> Option<usize> { self.exclude_index }
    pub fn exclude_self(&self) -> bool { self.exclude_self }
    pub fn is_closed(&self) -> bool { self.scan.is_closed() }
    pub fn is_validated(&self) -> bool { self.scan.is_validated() }

    pub fn close(&mut self) { self.scan.close(); }
    pub fn finish(&mut self) -> io::Result<()> { self.scan.finish() }

    fn next_batch(&mut self) -> io::Result<Option<(usize, Vec<Vec<SimilarityMatch>>)>> {
        let scan = &mut self.scan;
        if self.rows.is_empty() {
            scan.finish()?;
            return Ok(None);
        }
        if scan.next_query_offset < self.rows.start {
            let reader = scan.queries.as_mut().expect("query prefix is unread");
            PinnedSnapshot::skip_rows(reader, self.rows.start - scan.next_query_offset, scan.query_block_rows)?;
            scan.next_query_offset = self.rows.start;
        }
        let offset = scan.next_query_offset;
        let limit = scan.query_block_rows.min(self.rows.end - offset);
        let query = scan.read_query_block(limit)?;
        let batch_options = self.query_selections.as_ref().map(|selections| {
            let first = offset - self.rows.start;
            selections[first..first + query.len()].iter().map(|selection| SearchOptions {
                selection: selection.as_ref(),
                exclude_index: self.exclude_index,
                min_score: self.min_score,
            }).collect::<Vec<_>>()
        });
        let eligible = match &batch_options {
            Some(options) => options.iter().map(|opt| opt.candidate_count(scan.candidate_rows))
                .max().unwrap_or(0),
            None => self.selection.as_ref().map_or(scan.candidate_rows, CandidateSelection::len),
        };
        let k = self.k.min(eligible);
        let matches = if k == 0 || scan.dimensions == 0 {
            let mut result = Vec::new();
            result.try_reserve_exact(query.len()).map_err(super::super::allocation)?;
            result.resize_with(query.len(), Vec::new);
            result
        } else {
            let exclusions = if self.exclude_self {
                let mut ids = Vec::new();
                ids.try_reserve_exact(query.len()).map_err(super::super::allocation)?;
                ids.extend((0..query.len()).map(|row| Some(offset + row)));
                Some(ids)
            } else {
                None
            };
            let mut search = StreamingTopKMany::from_index(&query, k, Some(scan.seed));
            drop(query);
            scan.start_candidate_pass()?;
            while scan.candidates.is_some() {
                let candidate_offset = scan.candidate_offset;
                let candidates = scan.read_candidate_block()?;
                if let Some(options) = &batch_options {
                    search.rank_file_chunk_with_options(&candidates, options, exclusions.as_deref());
                    continue;
                }
                // Only the current chunk's selected IDs are copied. Appending
                // even an empty selection preserves global IDs and RNG streams.
                let selection = self.selection.as_ref().map(|selection| {
                    let ids = selection.indices();
                    let start = ids.partition_point(|&id| id < candidate_offset);
                    let stop = ids.partition_point(|&id| id < scan.candidate_offset);
                    CandidateSelection::new(candidates.len(), ids[start..stop].iter().map(|&id| id - candidate_offset))
                }).transpose().map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
                let exclude_index = self.exclude_index
                    .and_then(|id| id.checked_sub(candidate_offset))
                    .filter(|&id| id < candidates.len());
                let options = SearchOptions {
                    selection: selection.as_ref(), exclude_index, min_score: self.min_score,
                };
                search.add_index_filtered(&candidates, options, exclusions.as_deref())
                    .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
            }
            search.into_matches()
        };
        if scan.next_query_offset == self.rows.end {
            // Validate any unread query suffix, and the candidate input even
            // when k or the candidate count was zero, before final publication.
            scan.finish()?;
        }
        Ok(Some((offset, matches)))
    }
}

impl Iterator for ScoreFileTopK {
    type Item = io::Result<(usize, Vec<Vec<SimilarityMatch>>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.is_closed() { return None; }
        match self.next_batch() {
            Ok(batch) => batch.map(Ok),
            Err(error) => {
                self.scan.fail();
                Some(Err(error))
            }
        }
    }
}

impl FusedIterator for ScoreFileTopK {}
