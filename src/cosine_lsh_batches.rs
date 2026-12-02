//! Bounded and resumable output for approximate cosine neighbor graphs.

use super::{CosineLshError, CosineLshIndex};
use crate::SimilarityMatch;
use std::{iter::FusedIterator, ops::Range};

/// An owned iterator over bounded batches of approximate graph rows.
///
/// Each item contains the first original row ID and that batch's neighbor
/// lists. Every selected row searches the complete indexed corpus. Skipped
/// rows are never scored, and output exactly matches the corresponding rows
/// of [`CosineLshIndex::pairwise_top_k`]. The corpus, planes, and postings are
/// shared with the source index, so creating an iterator does not copy them
/// and the source may be dropped immediately afterward.
///
/// Only the current batch, worker-local borrowed bucket streams, and ranking
/// heaps are allocated. Output storage is O(batch_rows * (1 + min(k, rows - 1))).
/// Large buckets can still require scoring the complete corpus, but their row
/// union is never materialized. The iterator never retains previous batches.
///
/// Save [`Self::row_offset`] after consuming a batch to resume, using the same
/// saved index and search settings. [`Self::seek_rows`] moves directly within
/// the configured half-open range without scoring skipped rows. Completion,
/// errors, [`Self::close`], and dropping the iterator release its shared index.
/// An exhausted or closed iterator cannot be sought or restarted.
pub struct CosineLshTopKRows {
    index: Option<CosineLshIndex>,
    total_rows: usize,
    dimensions: usize,
    k: usize,
    probes: usize,
    min_score: Option<f64>,
    batch_rows: usize,
    start: usize,
    stop: usize,
    offset: usize,
    seed: u64,
}

impl CosineLshIndex {
    /// Iterate over a half-open range of approximate neighbor-graph rows.
    ///
    /// Construction validates all arguments but does no scoring. Each batch
    /// contains at most `batch_rows` query rows. The batch size must be positive
    /// and fit an addressable vector of row lists. Empty ranges and k = 0 still
    /// validate the range, probe budget, threshold, and batch size.
    pub fn pairwise_top_k_batches(
        &self,
        k: usize,
        probes_per_table: usize,
        min_score: Option<f64>,
        batch_rows: usize,
        rows: Range<usize>,
    ) -> Result<CosineLshTopKRows, CosineLshError> {
        if batch_rows == 0
            || batch_rows > isize::MAX as usize / std::mem::size_of::<Vec<SimilarityMatch>>()
        {
            return Err(CosineLshError::InvalidBatchRows(batch_rows));
        }
        self.validate_graph_rows(probes_per_table, min_score, &rows)?;
        Ok(CosineLshTopKRows {
            index: Some(self.clone()),
            total_rows: self.len(),
            dimensions: self.dimensions(),
            k,
            probes: probes_per_table,
            min_score,
            batch_rows,
            start: rows.start,
            stop: rows.end,
            offset: rows.start,
            seed: self.seed(),
        })
    }
}

impl CosineLshTopKRows {
    pub fn total_rows(&self) -> usize { self.total_rows }
    pub fn dimensions(&self) -> usize { self.dimensions }
    pub fn k(&self) -> usize { self.k }
    pub fn probes_per_table(&self) -> usize { self.probes }
    pub fn min_score(&self) -> Option<f64> { self.min_score }
    pub fn batch_rows(&self) -> usize { self.batch_rows }
    pub fn start_row(&self) -> usize { self.start }
    pub fn stop_row(&self) -> usize { self.stop }
    /// The next original query row, or the exclusive stop after completion.
    pub fn row_offset(&self) -> usize { self.offset }
    pub fn seed(&self) -> u64 { self.seed }
    pub fn is_closed(&self) -> bool { self.index.is_none() }

    /// Move the next query row within start_row..=stop_row without scoring.
    /// Invalid seeks leave both the cursor and open state unchanged.
    pub fn seek_rows(&mut self, row: usize) -> Result<(), CosineLshError> {
        if self.is_closed() { return Err(CosineLshError::GraphIteratorClosed); }
        if row < self.start || row > self.stop {
            return Err(CosineLshError::RowOffsetOutOfBounds {
                offset: row, start: self.start, stop: self.stop,
            });
        }
        self.offset = row;
        Ok(())
    }

    /// Release the shared index without scoring any remaining graph rows.
    /// Closing is idempotent and preserves the last cursor for resumption.
    pub fn close(&mut self) { self.index = None; }
}

impl Iterator for CosineLshTopKRows {
    type Item = Result<(usize, Vec<Vec<SimilarityMatch>>), CosineLshError>;

    fn next(&mut self) -> Option<Self::Item> {
        let index = self.index.as_ref()?;
        if self.offset == self.stop {
            self.close();
            return None;
        }
        let start = self.offset;
        let stop = start + self.batch_rows.min(self.stop - start);
        match index.graph_rows(self.k, self.probes, self.min_score, start..stop) {
            Ok(rows) => {
                self.offset = stop;
                if stop == self.stop { self.close(); }
                Some(Ok((start, rows)))
            }
            Err(error) => {
                self.close();
                Some(Err(error))
            }
        }
    }
}

impl FusedIterator for CosineLshTopKRows {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SimilarityIndex, SimilarityMeasure};
    use ndarray::array;
    use std::sync::Arc;

    #[test]
    fn iterator_and_clone_share_corpus_and_all_tables() {
        let corpus = SimilarityIndex::new(array![[1., 0.], [0., 1.]], SimilarityMeasure::CosineSimilarity);
        let lookup = CosineLshIndex::from_index(&corpus, 2, 3, 41).unwrap();
        let clone = lookup.clone();
        assert!(Arc::ptr_eq(&lookup.index.corpus, &clone.index.corpus));
        assert!(Arc::ptr_eq(&lookup.tables, &clone.tables));
        let mut batches = lookup.pairwise_top_k_batches(1, 1, None, 1, 0..2).unwrap();
        let shared = batches.index.as_ref().unwrap();
        assert!(Arc::ptr_eq(&lookup.index.corpus, &shared.index.corpus));
        assert!(Arc::ptr_eq(&lookup.tables, &shared.tables));
        assert_eq!(Arc::strong_count(&lookup.tables), 3);
        batches.close();
        assert_eq!(Arc::strong_count(&lookup.tables), 2);
    }
}
