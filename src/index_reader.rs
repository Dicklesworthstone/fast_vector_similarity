//! Bounded iteration over saved prepared indexes.

use super::SnapshotReader;
use crate::{SimilarityIndex, SimilarityMeasure};
use std::fs::File;
use std::io::{self, Read};
use std::iter::FusedIterator;
use std::path::Path;

#[derive(Clone, Copy, Eq, PartialEq)]
enum State {
    Open,
    Validated,
    Closed,
    Failed,
}

fn validate_chunk_rows(chunk_rows: usize) -> io::Result<()> {
    if chunk_rows == 0 {
        Err(io::Error::new(io::ErrorKind::InvalidInput, "chunk_rows must be positive"))
    } else {
        Ok(())
    }
}

/// Read prepared query or candidate corpora without loading their whole file.
///
/// Each item contains the original row offset and an owned prepared index with
/// at most `chunk_rows` rows. Cached representations are preserved, including
/// undefined rows. Legacy raw Hoeffding snapshots are prepared while decoding.
/// The reader retains no returned chunks and uses bounded input buffers.
/// Retaining all returned indexes naturally retains their combined storage.
/// Sources need only implement Read; seeking is never required.
///
/// Earlier chunks are provisional until complete validation. The final chunk
/// is returned only after its checksum and exact end of stream are verified.
/// An empty snapshot validates on the first next call and yields no chunk.
/// A read or validation error is returned once, closes the source, and fuses
/// the iterator. Consumers publishing results should stage them until the
/// iterator is exhausted or [`Self::finish`] succeeds.
///
/// `finish` drains unread rows using bounded memory and validates the complete
/// snapshot. `close` and Drop release the source without reading further; they
/// do not claim validation. A file must remain unchanged while it is read.
pub struct SimilarityIndexReader<R: Read> {
    snapshot: Option<SnapshotReader<R>>,
    total_rows: usize,
    dimensions: usize,
    measure: SimilarityMeasure,
    chunk_rows: usize,
    rows_read: usize,
    state: State,
}

impl<R: Read> SimilarityIndexReader<R> {
    /// Read a snapshot header and choose a positive maximum chunk size.
    ///
    /// Invalid chunk sizes are rejected before reading from the source. Header
    /// claims do not reserve corpus or chunk storage; payload allocations grow
    /// only after the corresponding bytes are read and validated.
    pub fn new(reader: R, chunk_rows: usize) -> io::Result<Self> {
        validate_chunk_rows(chunk_rows)?;
        let snapshot = SnapshotReader::new(reader)?;
        Ok(Self {
            total_rows: snapshot.len(),
            dimensions: snapshot.dimensions(),
            measure: snapshot.measure(),
            snapshot: Some(snapshot),
            chunk_rows,
            rows_read: 0,
            state: State::Open,
        })
    }

    /// Number of rows declared by the snapshot header, including invalid rows.
    /// This is metadata, not a promise of successful payload validation.
    pub fn total_rows(&self) -> usize { self.total_rows }

    /// Successfully decoded rows, including rows discarded by `finish`.
    /// This may equal total_rows after a checksum failure; use is_validated to
    /// distinguish complete validation from merely reading all row records.
    pub fn rows_read(&self) -> usize { self.rows_read }

    pub fn dimensions(&self) -> usize { self.dimensions }

    pub fn measure(&self) -> SimilarityMeasure { self.measure }

    pub fn chunk_rows(&self) -> usize { self.chunk_rows }

    /// Whether exhaustion, finish, close, or an error released the source.
    pub fn is_closed(&self) -> bool { self.state != State::Open }

    /// Whether all row records, the checksum, and exact EOF were verified.
    pub fn is_validated(&self) -> bool { self.state == State::Validated }

    /// Drain remaining rows and validate the complete snapshot.
    ///
    /// At most one decoded chunk is retained. Raw and Hoeffding zero-width
    /// shapes contain no per-row payload and can be skipped without a row
    /// loop. Success closes the source and is idempotent. A closed, unvalidated
    /// or failed reader cannot be finished and returns InvalidInput.
    pub fn finish(&mut self) -> io::Result<()> {
        match self.state {
            State::Validated => return Ok(()),
            State::Closed | State::Failed => return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "index reader is closed without complete validation",
            )),
            State::Open => {}
        }
        let result = (|| {
            let snapshot = self.snapshot.as_mut().expect("open reader has a source");
            snapshot.skip_empty_raw_rows();
            self.rows_read = self.total_rows - snapshot.remaining_rows();
            while snapshot.remaining_rows() != 0 {
                let index = snapshot.read_chunk(self.chunk_rows)?;
                self.rows_read += index.len();
                drop(index);
            }
            self.validate_end()
        })();
        if result.is_err() { self.fail(); }
        result
    }

    /// Release the source immediately without consuming unread data.
    ///
    /// Closing is idempotent and does not erase an already successful
    /// validation. An early close leaves is_validated false permanently.
    pub fn close(&mut self) {
        self.snapshot = None;
        if self.state == State::Open { self.state = State::Closed; }
    }

    fn fail(&mut self) {
        self.snapshot = None;
        self.state = State::Failed;
    }

    fn validate_end(&mut self) -> io::Result<()> {
        let snapshot = self.snapshot.take().expect("open reader has a source");
        match snapshot.finish() {
            Ok(()) => {
                self.state = State::Validated;
                Ok(())
            }
            Err(error) => {
                self.state = State::Failed;
                Err(error)
            }
        }
    }
}

impl SimilarityIndexReader<File> {
    /// Open one snapshot file and retain that handle until closure.
    ///
    /// A later replacement of its pathname does not switch this reader to a
    /// different file. Zero chunk sizes are rejected before opening the path.
    pub fn open(path: impl AsRef<Path>, chunk_rows: usize) -> io::Result<Self> {
        validate_chunk_rows(chunk_rows)?;
        Self::new(File::open(path)?, chunk_rows)
    }
}

impl<R: Read> Iterator for SimilarityIndexReader<R> {
    type Item = io::Result<(usize, SimilarityIndex)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.state != State::Open { return None; }
        if self.rows_read == self.total_rows {
            return self.validate_end().err().map(Err);
        }
        let offset = self.rows_read;
        let index = match self.snapshot.as_mut().expect("open reader has a source")
            .read_chunk(self.chunk_rows)
        {
            Ok(index) => index,
            Err(error) => {
                self.fail();
                return Some(Err(error));
            }
        };
        self.rows_read += index.len();
        if self.rows_read == self.total_rows {
            // Do not expose the final prepared block before checking the
            // checksum and trailing bytes, including for one-block files.
            if let Err(error) = self.validate_end() { return Some(Err(error)); }
        }
        Some(Ok((offset, index)))
    }

    // Deliberately retain Iterator's (0, None) size hint. A header-derived
    // allocation hint would let a bogus header allocate before payload reads.
}

impl<R: Read> FusedIterator for SimilarityIndexReader<R> {}
