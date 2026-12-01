//! Bounded query-by-candidate scoring over two saved prepared indexes.

use super::{invalid, SimilarityIndexReader, SnapshotReader};
use crate::{SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use std::fs::File;
use std::io::{self, Seek};
use std::iter::FusedIterator;
use std::path::Path;

/// Stream rectangular similarity tiles from two saved indexes.
///
/// Items are (global query offset, global candidate offset, scores) in row-major
/// block order. Scores use the query and candidate roles of
/// [`SimilarityIndex::scores_index`], including its per-candidate random streams.
/// The two paths may designate the same file; every matrix entry is still scored
/// in its original direction. Empty axes yield no tiles and validate both files.
///
/// Both file handles are pinned at open. Keep the files unchanged during use.
/// The query index is decoded once and the candidate index rescanned per query
/// block. Complete candidate passes must agree in checksum. A final tile is
/// returned only after both inputs validate; stage earlier results until then.
/// Storage is bounded by the two configured blocks, their rectangular output
/// and the scoring kernel's per-worker workspace.
pub struct ScoreFileTiles {
    queries: SimilarityIndexReader<File>,
    source: Option<File>,
    candidates: Option<SnapshotReader<File>>,
    query: Option<SimilarityIndex>,
    candidate_rows: usize,
    candidate_block_rows: usize,
    row_offset: usize,
    column_offset: usize,
    seed: Option<u64>,
    candidate_hash: Option<u64>,
    validated: bool,
}

impl ScoreFileTiles {
    /// Open two saved indexes with the same dimensions and similarity measure.
    /// Both block sizes must be positive and their product must fit a score tile.
    pub fn open(
        query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>,
        seed: Option<u64>,
        query_block_rows: usize,
        candidate_block_rows: usize,
    ) -> io::Result<Self> {
        if query_block_rows == 0 || candidate_block_rows == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "block sizes must be positive"));
        }
        if query_block_rows.checked_mul(candidate_block_rows)
            .is_none_or(|size| size > isize::MAX as usize / std::mem::size_of::<f64>())
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "score tile size overflows"));
        }
        let queries = SimilarityIndexReader::open(query_path, query_block_rows)?;
        let source = File::open(candidate_path)?;
        let candidates = SnapshotReader::new(source.try_clone()?)?;
        if queries.dimensions() != candidates.dimensions() || queries.measure() != candidates.measure() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "query and candidate indexes must have matching dimensions and similarity measures"));
        }
        Ok(Self {
            candidate_rows: candidates.len(),
            queries,
            source: Some(source),
            candidates: Some(candidates),
            query: None,
            candidate_block_rows,
            row_offset: 0,
            column_offset: 0,
            seed,
            candidate_hash: None,
            validated: false,
        })
    }

    pub fn query_rows(&self) -> usize { self.queries.total_rows() }
    pub fn candidate_rows(&self) -> usize { self.candidate_rows }
    pub fn dimensions(&self) -> usize { self.queries.dimensions() }
    pub fn measure(&self) -> SimilarityMeasure { self.queries.measure() }
    pub fn query_block_rows(&self) -> usize { self.queries.chunk_rows() }
    pub fn candidate_block_rows(&self) -> usize { self.candidate_block_rows }
    pub fn is_closed(&self) -> bool { self.source.is_none() }
    pub fn is_validated(&self) -> bool { self.validated }

    /// Release both files without reading further.
    pub fn close(&mut self) {
        self.query = None;
        self.queries.close();
        self.candidates = None;
        self.source = None;
    }

    /// Validate both inputs with bounded memory, skipping all remaining scores.
    pub fn finish(&mut self) -> io::Result<()> {
        if self.validated { return Ok(()); }
        if self.is_closed() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "score file iterator is closed without complete validation"));
        }
        self.query = None;
        let result = (|| {
            self.queries.finish()?;
            if let Some(scan) = &mut self.candidates {
                scan.skip_empty_raw_rows();
                while scan.remaining_rows() != 0 {
                    drop(scan.read_chunk(self.candidate_block_rows)?);
                }
                self.validate_candidate_pass()?;
            }
            Ok(())
        })();
        self.close();
        self.validated = result.is_ok();
        result
    }

    fn validate_candidate_pass(&mut self) -> io::Result<()> {
        let scan = self.candidates.take().expect("candidate scan exists");
        let hash = scan.decoder.hash;
        scan.finish()?;
        if self.candidate_hash.is_some_and(|previous| previous != hash) {
            return Err(invalid("candidate index changed between score tile passes"));
        }
        self.candidate_hash = Some(hash);
        Ok(())
    }

    fn restart_candidates(&mut self) -> io::Result<()> {
        let source = self.source.as_mut().expect("open candidate file");
        // Cloned File handles share their position. There is only one active
        // candidate reader, and it was consumed before we rewind its handle.
        source.rewind()?;
        let scan = SnapshotReader::new(source.try_clone()?)?;
        if scan.len() != self.candidate_rows || scan.dimensions() != self.dimensions()
            || scan.measure() != self.measure()
        {
            return Err(invalid("candidate index schema changed between score tile passes"));
        }
        self.candidates = Some(scan);
        self.column_offset = 0;
        Ok(())
    }

    fn next_tile(&mut self) -> io::Result<Option<(usize, usize, Array2<f64>)>> {
        if self.query_rows() == 0 || self.candidate_rows == 0 {
            self.finish()?;
            return Ok(None);
        }
        if self.query.is_none() {
            let (offset, query) = self.queries.next().expect("query rows remain")?;
            self.row_offset = offset;
            self.query = Some(query);
            if self.candidates.is_none() { self.restart_candidates()?; }
        }
        let scan = self.candidates.as_mut().expect("active candidate scan");
        let block = scan.read_chunk(self.candidate_block_rows)?;
        let column = self.column_offset;
        self.column_offset += block.len();
        let last_column = scan.remaining_rows() == 0;
        if last_column { self.validate_candidate_pass()?; }

        let scores = block.scores_index_block(
            self.query.as_ref().expect("active query block"), self.seed, column,
        );
        if last_column {
            self.query = None;
            if self.queries.is_validated() {
                self.close();
                self.validated = true;
            }
        }
        Ok(Some((self.row_offset, column, scores)))
    }
}

impl Iterator for ScoreFileTiles {
    type Item = io::Result<(usize, usize, Array2<f64>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.is_closed() { return None; }
        match self.next_tile() {
            Ok(tile) => tile.map(Ok),
            Err(error) => {
                self.close();
                Some(Err(error))
            }
        }
    }
}

impl FusedIterator for ScoreFileTiles {}
