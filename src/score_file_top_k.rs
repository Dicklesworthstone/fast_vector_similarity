//! Exact directed retrieval from two saved indexes.

use super::{PinnedSnapshot, ScoreFileTiles};
use crate::{SearchOptions, SimilarityMatch, SimilarityMeasure, StreamingTopKMany};
use std::io;
use std::iter::FusedIterator;
use std::ops::{Range, RangeBounds};
use std::path::Path;

/// Stream complete ranked matches for query rows against an independent saved
/// candidate corpus. Each item is a global query offset and one list per query,
/// ordered by descending finite score and ascending global candidate ID.
/// A finite minimum score is inclusive. Matching row IDs, including when both
/// paths point to the same snapshot, remain eligible.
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
        Self::open_range(
            query_path, candidate_path, k, seed, query_block_rows, candidate_block_rows, min_score, ..,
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
        SearchOptions { min_score, ..Default::default() }.validate(0)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?;
        let scan = ScoreFileTiles::open_sources(
            query_path, candidate_path, seed, query_block_rows, candidate_block_rows,
        )?;
        let rows = super::super::pinned::query_row_range(rows, scan.query_rows())?;
        Ok(Self { scan, rows, k, min_score })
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
        let k = self.k.min(scan.candidate_rows);
        let matches = if k == 0 || scan.dimensions == 0 {
            let mut result = Vec::new();
            result.try_reserve_exact(query.len()).map_err(super::super::allocation)?;
            result.resize_with(query.len(), Vec::new);
            result
        } else {
            let mut search = StreamingTopKMany::from_index(&query, k, Some(scan.seed));
            drop(query);
            scan.start_candidate_pass()?;
            let options = SearchOptions { min_score: self.min_score, ..Default::default() };
            while scan.candidates.is_some() {
                let candidates = scan.read_candidate_block()?;
                search.add_index_filtered(&candidates, options, None)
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
