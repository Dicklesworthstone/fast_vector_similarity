//! Bounded rectangular scoring between two pinned prepared-index snapshots.

use super::pinned::{FileCursor, PinnedSnapshot};
use super::SnapshotReader;
use crate::search::{prepare_distance_candidates, prepare_query_batch, QueryScorer};
use crate::{SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use rayon::prelude::*;
use std::io;
use std::iter::FusedIterator;
use std::path::Path;

#[derive(Clone, Copy, Eq, PartialEq)]
enum State {
    Open,
    Validated,
    Closed,
    Failed,
}

fn validate_block_sizes(query_rows: usize, candidate_rows: usize) -> io::Result<()> {
    if query_rows == 0 || candidate_rows == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "query_block_rows and candidate_block_rows must be positive",
        ));
    }
    Ok(())
}

#[path = "score_file_top_k.rs"]
mod ranked;
pub use ranked::ScoreFileTopK;

fn validate_tile_size(query_rows: usize, candidate_rows: usize) -> io::Result<()> {
    if query_rows.checked_mul(candidate_rows)
        .filter(|&values| values <= isize::MAX as usize / std::mem::size_of::<f64>())
        .is_none()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "query_block_rows times candidate_block_rows exceeds the maximum score tile size",
        ));
    }
    Ok(())
}

/// Stream a query-by-candidate score matrix from two saved prepared indexes.
///
/// Items are `(query_offset, candidate_offset, values)`, in query-block outer
/// and candidate-block inner order. Every matrix cell is emitted exactly once.
/// Each output has at most `query_block_rows` rows and `candidate_block_rows`
/// columns. There is no mirroring or special diagonal treatment, including
/// when both paths name the same snapshot.
///
/// With an explicit seed, reassembling tiles exactly reproduces
/// `candidate_index.scores_index(&query_index, seed)`. Candidate streams use
/// original global row IDs, independently of either block size. An omitted
/// seed is chosen once and exposed by [`Self::seed`] for replay. These are
/// query-to-corpus streams, not the unordered-pair streams of PairwiseFileTiles.
/// Undefined scores remain NaN.
///
/// Memory retains one bounded prepared query batch, one candidate block, and
/// one output tile, plus decoding buffers and metric working storage. When
/// multiple nonconstant full-distance queries share a tile, its candidate
/// marginals are prepared once in additional O(candidate_block_rows * dimensions)
/// space. Single-query and constant-only tiles avoid this extra cache. Query
/// preparation is retained across candidate blocks, including cached Kendall
/// ordering and distance-correlation marginals. Candidates
/// are rescanned for each query block. Both inputs keep their original open
/// file handles, so replacing a pathname does not switch later scans to a new
/// file. Input contents must remain unchanged in place while being read.
///
/// Earlier tiles are provisional until complete validation. Every completed
/// candidate pass validates its checksum and exact EOF and must agree with
/// previous passes. Its final tile is withheld until that pass validates; the
/// iterator's final tile is withheld until both inputs have validated. Empty
/// query or candidate corpora produce no tiles but still validate both inputs.
/// Errors close resources and fuse iteration after yielding the error once.
/// Stage externally written output until iteration or `finish` succeeds.
///
/// `finish` validates unfinished input without computing omitted scores.
/// `close` and Drop release the sources without reading further or claiming
/// validation. Returned tiles own their data and outlive the iterator.
pub struct ScoreFileTiles {
    query_source: Option<PinnedSnapshot>,
    candidate_source: Option<PinnedSnapshot>,
    queries: Option<SnapshotReader<FileCursor>>,
    candidates: Option<SnapshotReader<FileCursor>>,
    query: Option<Vec<QueryScorer<'static>>>,
    query_rows: usize,
    candidate_rows: usize,
    dimensions: usize,
    measure: SimilarityMeasure,
    query_block_rows: usize,
    candidate_block_rows: usize,
    seed: u64,
    next_query_offset: usize,
    query_offset: usize,
    candidate_offset: usize,
    state: State,
}

impl ScoreFileTiles {
    /// Open both saved inputs and validate their metric/dimension schema.
    ///
    /// Invalid block sizes are rejected before opening either path. Schema
    /// compatibility is checked even for empty corpora. No row or tile storage
    /// is preallocated from untrusted snapshot header counts.
    pub fn open(
        query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>,
        seed: Option<u64>,
        query_block_rows: usize,
        candidate_block_rows: usize,
    ) -> io::Result<Self> {
        validate_tile_size(query_block_rows, candidate_block_rows)?;
        Self::open_sources(query_path, candidate_path, seed, query_block_rows, candidate_block_rows)
    }

    fn open_sources(
        query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>,
        seed: Option<u64>,
        query_block_rows: usize,
        candidate_block_rows: usize,
    ) -> io::Result<Self> {
        validate_block_sizes(query_block_rows, candidate_block_rows)?;
        let (query_source, queries) = PinnedSnapshot::open(query_path)?;
        let (candidate_source, candidates) = PinnedSnapshot::open(candidate_path)?;
        if query_source.measure() != candidate_source.measure() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "query index uses {}; candidate index uses {}",
                    query_source.measure(), candidate_source.measure(),
                ),
            ));
        }
        if query_source.dimensions() != candidate_source.dimensions() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "query index has {} coordinates; candidate index has {}",
                    query_source.dimensions(), candidate_source.dimensions(),
                ),
            ));
        }
        Ok(Self {
            query_rows: query_source.len(),
            candidate_rows: candidate_source.len(),
            dimensions: query_source.dimensions(),
            measure: query_source.measure(),
            query_source: Some(query_source),
            candidate_source: Some(candidate_source),
            queries: Some(queries),
            candidates: Some(candidates),
            query: None,
            query_block_rows,
            candidate_block_rows,
            seed: seed.unwrap_or_else(rand::random),
            next_query_offset: 0,
            query_offset: 0,
            candidate_offset: 0,
            state: State::Open,
        })
    }

    /// Declared input row counts; these do not certify payload validity.
    pub fn query_rows(&self) -> usize { self.query_rows }

    pub fn candidate_rows(&self) -> usize { self.candidate_rows }

    pub fn dimensions(&self) -> usize { self.dimensions }

    pub fn measure(&self) -> SimilarityMeasure { self.measure }

    pub fn query_block_rows(&self) -> usize { self.query_block_rows }

    pub fn candidate_block_rows(&self) -> usize { self.candidate_block_rows }

    /// The fixed root seed, including the one chosen when open received None.
    pub fn seed(&self) -> u64 { self.seed }

    pub fn is_closed(&self) -> bool { self.state != State::Open }

    /// Whether both inputs validated. Early finish may omit remaining scores.
    pub fn is_validated(&self) -> bool { self.state == State::Validated }

    /// Validate unfinished scans while skipping every omitted score tile.
    ///
    /// Both inputs are validated even if either has zero rows. Raw/Hoeffding
    /// zero-width records use the shared decoder's bounded fast skip. Success
    /// closes the sources and can be repeated. An early-closed or previously
    /// failed iterator cannot subsequently claim validation.
    pub fn finish(&mut self) -> io::Result<()> {
        match self.state {
            State::Validated => return Ok(()),
            State::Closed | State::Failed => return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "score file iterator is closed without complete validation",
            )),
            State::Open => {}
        }
        self.query = None;
        let result = (|| {
            if let Some(snapshot) = self.queries.take() {
                self.query_source.as_mut().expect("open query source")
                    .drain_pass(snapshot, self.query_block_rows)?;
            }
            if let Some(snapshot) = self.candidates.take() {
                self.candidate_source.as_mut().expect("open candidate source")
                    .drain_pass(snapshot, self.candidate_block_rows)?;
            }
            self.complete();
            Ok(())
        })();
        if result.is_err() { self.fail(); }
        result
    }

    /// Release both sources without reading further. Closing is idempotent.
    /// An already successful validation is preserved; early closure stays
    /// unvalidated permanently.
    pub fn close(&mut self) {
        self.release();
        if self.state == State::Open { self.state = State::Closed; }
    }

    fn release(&mut self) {
        self.query = None;
        self.queries = None;
        self.candidates = None;
        self.query_source = None;
        self.candidate_source = None;
    }

    fn fail(&mut self) {
        self.release();
        self.state = State::Failed;
    }

    fn complete(&mut self) {
        debug_assert!(self.query_source.as_ref().is_some_and(PinnedSnapshot::is_validated));
        debug_assert!(self.candidate_source.as_ref().is_some_and(PinnedSnapshot::is_validated));
        self.release();
        self.state = State::Validated;
    }

    fn read_query_block(&mut self, rows: usize) -> io::Result<SimilarityIndex> {
        let reader = self.queries.as_mut().expect("query rows remain unread");
        let query = reader.read_chunk(rows)?;
        self.query_offset = self.next_query_offset;
        self.next_query_offset += query.len();
        if reader.remaining_rows() == 0 {
            let snapshot = self.queries.take().expect("query pass just completed");
            self.query_source.as_mut().expect("open query source").validate_pass(snapshot)?;
        }
        Ok(query)
    }

    fn start_candidate_pass(&mut self) -> io::Result<()> {
        if self.candidates.is_none() {
            self.candidates = Some(self.candidate_source.as_ref().expect("open candidate source").reader()?);
        }
        self.candidate_offset = 0;
        Ok(())
    }

    fn read_candidate_block(&mut self) -> io::Result<SimilarityIndex> {
        let reader = self.candidates.as_mut().expect("query block has a candidate pass");
        let candidate = reader.read_chunk(self.candidate_block_rows)?;
        self.candidate_offset += candidate.len();
        if reader.remaining_rows() == 0 {
            let snapshot = self.candidates.take().expect("candidate pass just completed");
            self.candidate_source.as_mut().expect("open candidate source").validate_pass(snapshot)?;
        }
        Ok(candidate)
    }

    fn next_tile(&mut self) -> io::Result<Option<(usize, usize, Array2<f64>)>> {
        if self.query_rows == 0 || self.candidate_rows == 0 {
            self.finish()?;
            return Ok(None);
        }
        if self.query.is_none() {
            let query = self.read_query_block(self.query_block_rows)?;
            self.query = Some(prepare_query_batch(&query, |_| Some(self.seed)));
            self.start_candidate_pass()?;
        }

        let candidate_offset = self.candidate_offset;
        let candidate = self.read_candidate_block()?;
        let query = self.query.as_ref().expect("query block is prepared");
        let values = score_tile(query, &candidate, candidate_offset);
        let query_offset = self.query_offset;
        if self.candidates.is_none() {
            self.query = None;
            if self.next_query_offset == self.query_rows { self.complete(); }
        }
        Ok(Some((query_offset, candidate_offset, values)))
    }
}

fn score_tile(
    queries: &[QueryScorer<'static>],
    candidates: &SimilarityIndex,
    candidate_offset: usize,
) -> Array2<f64> {
    let rows = queries.len();
    let columns = candidates.len();
    let mut output = Array2::zeros((rows, columns));
    if rows == 0 || columns == 0 { return output; }
    let prepared_candidates = prepare_distance_candidates(queries, candidates);
    let workers = rayon::current_num_threads().min(rows);
    let chunk_rows = rows / workers + usize::from(rows % workers != 0);
    // The saved query batch is reused for every candidate tile. Bounded chunks
    // also limit per-worker metric scratch when scoring uses nested Rayon work.
    output.as_slice_mut().expect("new output has standard layout")
        .par_chunks_mut(chunk_rows * columns)
        .enumerate()
        .for_each(|(chunk, values)| {
            for (offset, row) in values.chunks_mut(columns).enumerate() {
                let scorer = &queries[chunk * chunk_rows + offset];
                for (column, value) in row.iter_mut().enumerate() {
                    *value = match &prepared_candidates {
                        Some(prepared) => scorer.score_prepared_distance(&prepared[column]),
                        None => candidates.score_with_row_id(scorer, column, candidate_offset + column),
                    };
                }
            }
        });
    output
}

impl Iterator for ScoreFileTiles {
    type Item = io::Result<(usize, usize, Array2<f64>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.state != State::Open { return None; }
        match self.next_tile() {
            Ok(tile) => tile.map(Ok),
            Err(error) => {
                self.fail();
                Some(Err(error))
            }
        }
    }

    // Do not turn untrusted row counts into collection allocation hints.
}

impl FusedIterator for ScoreFileTiles {}
