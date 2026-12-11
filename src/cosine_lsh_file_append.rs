//! Grow a saved angular corpus without loading or rehashing its existing rows.

use super::super::build_file::{CopyingReader, Scratch, TableRuns};
use super::super::persistence::{Decoder, Encoder};
use super::{input, invalid, CosineLshError, CosineLshFileIndex, Cursor};
use crate::index::persistence::{write_atomically, SnapshotReader};
use crate::index::Corpus;
use crate::SimilarityMeasure;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

fn argument(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn payload_bytes(rows: usize, dimensions: usize) -> io::Result<u64> {
    (dimensions as u64)
        .checked_add(1)
        .and_then(|width| width.checked_mul(rows as u64))
        .and_then(|values| values.checked_mul(8))
        .ok_or_else(|| argument("appended cosine payload size overflows"))
}

fn copy_exact(input: &mut impl Read, output: &mut impl Write, length: u64) -> io::Result<()> {
    let copied = io::copy(&mut input.take(length), output)?;
    if copied != length {
        return Err(invalid("truncated angular append input"));
    }
    Ok(())
}

// The external sorter produces a byte stream. Merge it immediately with the
// original table, so the final sort pass needs neither a full candidate list
// nor another complete sorted file. At most one old and one new posting wait.
pub(super) struct PostingMerge<'a, R: Read, W: Write> {
    input: &'a mut R,
    output: &'a mut W,
    remaining: usize,
    next: Option<(u64, u64)>,
    last: Option<(u64, u64)>,
    record: [u8; 16],
    filled: usize,
    excluded: Option<&'a HashSet<usize>>,
}

impl<'a, R: Read, W: Write> PostingMerge<'a, R, W> {
    fn new(input: &'a mut R, output: &'a mut W, rows: usize) -> io::Result<Self> {
        Self::with_exclusions(input, output, rows, None)
    }

    pub(super) fn with_exclusions(
        input: &'a mut R,
        output: &'a mut W,
        rows: usize,
        excluded: Option<&'a HashSet<usize>>,
    ) -> io::Result<Self> {
        let mut merge = Self {
            input,
            output,
            remaining: rows,
            next: None,
            last: None,
            record: [0; 16],
            filled: 0,
            excluded,
        };
        merge.advance()?;
        Ok(merge)
    }

    fn advance(&mut self) -> io::Result<()> {
        self.next = None;
        while self.remaining != 0 {
            let mut bytes = [0; 16];
            self.input.read_exact(&mut bytes)?;
            self.remaining -= 1;
            let posting = decode_posting(&bytes);
            let row = usize::try_from(posting.1)
                .map_err(|_| invalid("angular posting row overflows"))?;
            if !self.excluded.is_some_and(|ids| ids.contains(&row)) {
                self.next = Some(posting);
                break;
            }
        }
        Ok(())
    }

    fn emit(&mut self, posting: (u64, u64)) -> io::Result<()> {
        if self.last.is_some_and(|last| last >= posting) {
            return Err(invalid(
                "angular postings are not strictly ordered",
            ));
        }
        self.output.write_all(&posting.0.to_le_bytes())?;
        self.output.write_all(&posting.1.to_le_bytes())?;
        self.last = Some(posting);
        Ok(())
    }

    pub(super) fn finish(mut self) -> io::Result<()> {
        if self.filled != 0 {
            return Err(invalid("incomplete angular posting"));
        }
        while let Some(posting) = self.next {
            self.emit(posting)?;
            self.advance()?;
        }
        Ok(())
    }
}

fn decode_posting(bytes: &[u8; 16]) -> (u64, u64) {
    (
        u64::from_le_bytes(bytes[..8].try_into().expect("signature bytes")),
        u64::from_le_bytes(bytes[8..].try_into().expect("row bytes")),
    )
}

impl<R: Read, W: Write> Write for PostingMerge<'_, R, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut offset = 0;
        while offset != bytes.len() {
            let count = (16 - self.filled).min(bytes.len() - offset);
            self.record[self.filled..self.filled + count]
                .copy_from_slice(&bytes[offset..offset + count]);
            self.filled += count;
            offset += count;
            if self.filled == 16 {
                let incoming = decode_posting(&self.record);
                while let Some(existing) = self.next.filter(|&posting| posting < incoming) {
                    self.emit(existing)?;
                    self.advance()?;
                }
                self.emit(incoming)?;
                self.filled = 0;
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.output.flush()
    }
}

impl CosineLshFileIndex {
    /// Append a saved prepared cosine shard and atomically publish a new angular
    /// snapshot without loading either corpus or the complete posting arrays.
    ///
    /// Existing prepared coordinates, norms, actual hyperplanes and original
    /// row IDs are preserved. New rows begin at `self.len()`, including undefined
    /// slots. Only the appended valid rows are hashed. Their bounded sorted runs
    /// merge directly with the old sorted postings; old signatures are not
    /// recomputed. Never-populated indexes initialize planes from the configured
    /// seed on the first valid addition; retained version-2 planes are reused.
    ///
    /// The incoming .fvs snapshot is opened once and staged while validating and
    /// hashing its rows, so published coordinates match their generated postings.
    /// Its measure and dimensions must match even when it is empty. The original
    /// angular checksum is verified during copying, and source identity checks
    /// bracket the operation. Errors leave an existing destination unchanged.
    ///
    /// `block_rows` must be positive and bounds decoded rows and each table's
    /// sort run. Working memory scales with tables*bits*dimensions plus
    /// block_rows*(dimensions+tables+1) and bounded merge buffers. Temporary disk
    /// space holds the incoming shard, its postings and the completed output.
    /// The destination may equal the original path. This handle remains pinned
    /// to its original generation; reopen the destination to query the new one.
    pub fn append_from_file(
        &self,
        source: impl AsRef<Path>,
        destination: impl AsRef<Path>,
        block_rows: usize,
    ) -> io::Result<()> {
        if block_rows == 0 {
            return Err(argument("block_rows must be positive"));
        }
        self.check_source()?;
        let input_file = File::open(source)?;
        let destination = destination.as_ref();
        let name = destination
            .file_name()
            .ok_or_else(|| argument("destination must name a file"))?;
        let parent = destination
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .canonicalize()?;
        let scratch = Scratch::create(&parent)?;
        let staged_path = scratch.path("incoming.fvs");
        let mut staged = BufWriter::new(File::create(&staged_path)?);
        let mut snapshot = SnapshotReader::new(CopyingReader::new(input_file, &mut staged))?;
        if snapshot.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(input(CosineLshError::RequiresCosine(snapshot.measure())));
        }
        if snapshot.dimensions() != self.dimensions() {
            return Err(argument(
                "appended corpus dimensions do not match angular index",
            ));
        }
        let added_rows = snapshot.len();
        let total_rows = self
            .len()
            .checked_add(added_rows)
            .filter(|&rows| rows <= isize::MAX as usize)
            .filter(|&rows| {
                rows.checked_mul(self.dimensions())
                    .is_some_and(|cells| cells <= isize::MAX as usize / 8)
            })
            .ok_or_else(|| argument("appended cosine index shape overflows"))?;
        let payload = payload_bytes(total_rows, self.dimensions())?;
        let corpus_bytes = payload
            .checked_add(48)
            .ok_or_else(|| argument("appended cosine snapshot size overflows"))?;
        let has_saved_planes = !self.tables[0].angular.planes.is_empty();
        let mut runs = if has_saved_planes {
            self.tables
                .iter()
                .enumerate()
                .map(|(number, table)| TableRuns::from_table(&scratch, number, &table.angular))
                .collect::<io::Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let mut added_valid = 0;
        while snapshot.remaining_rows() != 0 {
            let offset = self.len() + added_rows - snapshot.remaining_rows();
            let block = snapshot.read_chunk(block_rows)?;
            let Corpus::Coordinates {
                candidates,
                prepared_norms: Some(norms),
            } = block.corpus.as_ref()
            else {
                unreachable!("prepared cosine blocks contain norms")
            };
            let valid = norms
                .iter()
                .filter(|&&norm| norm.is_finite() && norm > 0.0)
                .count();
            if valid == 0 {
                continue;
            }
            if runs.is_empty() {
                for number in 0..self.tables() {
                    runs.push(TableRuns::create(
                        &scratch,
                        number,
                        self.dimensions(),
                        self.bits(),
                        self.seed(),
                    )?);
                }
            }
            let add =
                |table: &mut TableRuns| table.add_block(candidates, norms, offset, block_rows);
            if self.tables() > 1 && valid.saturating_mul(self.bits() * self.dimensions()) >= 8192 {
                runs.par_iter_mut().try_for_each(add)?;
            } else {
                runs.iter_mut().try_for_each(add)?;
            }
            added_valid += valid;
        }
        snapshot.finish()?;
        staged.flush()?;
        drop(staged);
        self.check_source()?;
        let total_valid = self.valid_rows + added_valid;
        let plane_bytes = if runs.is_empty() {
            0
        } else {
            (self.bits() * self.dimensions() * 8) as u64
        };
        (total_valid as u64)
            .checked_mul(16)
            .and_then(|postings| postings.checked_add(plane_bytes))
            .and_then(|table| table.checked_mul(self.tables() as u64))
            .and_then(|tables| tables.checked_add(corpus_bytes))
            .and_then(|body| body.checked_add(56))
            .ok_or_else(|| argument("appended angular snapshot size overflows"))?;

        write_atomically(&parent.join(name), |file| {
            let mut output = Encoder::start(
                file,
                self.tables(),
                self.bits(),
                self.seed(),
                corpus_bytes,
                total_valid == 0 && has_saved_planes,
            )?;
            // Walk the original file in physical order, hashing every byte but
            // never recalculating signatures. The merge below resumes this same
            // decoder at each table, so finish verifies the original full hash.
            let mut original = Decoder::new(Cursor {
                source: &self.source,
                position: 0,
            });
            let header = original.read_array::<88>()?;
            if header != self.identity.header {
                return Err(invalid("angular snapshot changed during append"));
            }
            let mut corpus_header: [u8; 40] =
                header[48..].try_into().expect("prepared corpus header");
            corpus_header[16..24].copy_from_slice(&(total_rows as u64).to_le_bytes());
            corpus_header[32..40].copy_from_slice(&payload.to_le_bytes());
            let mut corpus = Encoder::new(&mut output);
            corpus.write_all(&corpus_header)?;
            copy_exact(
                &mut original,
                &mut corpus,
                payload_bytes(self.len(), self.dimensions())?,
            )?;
            if original.read_array::<8>()? != self.identity.corpus_checksum {
                return Err(invalid("original cosine checksum changed during append"));
            }
            let mut incoming = Decoder::new(File::open(&staged_path)?);
            let mut incoming_header = corpus_header;
            incoming_header[16..24].copy_from_slice(&(added_rows as u64).to_le_bytes());
            let added_payload = payload_bytes(added_rows, self.dimensions())?;
            incoming_header[32..40].copy_from_slice(&added_payload.to_le_bytes());
            if incoming.read_array::<40>()? != incoming_header {
                return Err(invalid("staged cosine header changed during append"));
            }
            copy_exact(&mut incoming, &mut corpus, added_payload)?;
            incoming.finish()?;
            corpus.finish()?;
            for (number, table) in runs.into_iter().enumerate() {
                for &coefficient in &self.tables[number].angular.planes {
                    if original.number()? != coefficient.to_bits() {
                        return Err(invalid("angular hyperplanes changed during append"));
                    }
                }
                table.write_planes(&mut output)?;
                let mut merged = PostingMerge::new(&mut original, &mut output, self.valid_rows)?;
                table.emit_postings(&scratch, added_valid, block_rows, &mut merged)?;
                merged.finish()?;
            }
            original.finish()?;
            self.check_source()?;
            output.finish()
        })
    }
}
