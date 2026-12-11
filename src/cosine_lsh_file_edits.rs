//! Replace or remove saved angular rows without loading the original corpus.

use super::super::build_file::{CopyingReader, Scratch, TableRuns};
use super::super::persistence::{Decoder, Encoder};
use super::append::PostingMerge;
use super::{allocation, input, invalid, CosineLshError, CosineLshFileIndex, Cursor, RowBuffer};
use crate::index::persistence::{write_atomically, SnapshotReader};
use crate::index::Corpus;
use crate::SimilarityMeasure;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

fn argument(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

struct Edits {
    ids: HashSet<usize>,
    // Original target ID and its position in the incoming prepared shard.
    ordered: Vec<(usize, usize)>,
}

impl Edits {
    fn new(row_ids: &[usize], rows: usize, unique: bool) -> io::Result<Self> {
        let mut ids = HashSet::new();
        let mut ordered = Vec::new();
        for (source, &target) in row_ids.iter().enumerate() {
            if target >= rows {
                return Err(input(CosineLshError::RowIndexOutOfBounds {
                    index: target,
                    rows,
                }));
            }
            if ids.contains(&target) {
                if unique {
                    return Err(input(CosineLshError::DuplicateReplacementIndex(target)));
                }
            } else {
                // Repeated deletion IDs do not enlarge membership storage.
                ids.try_reserve(1).map_err(allocation)?;
                ordered.try_reserve(1).map_err(allocation)?;
                ids.insert(target);
                ordered.push((target, source));
            }
        }
        ordered.sort_unstable();
        Ok(Self { ids, ordered })
    }
}

fn destination(path: &Path) -> io::Result<(PathBuf, PathBuf)> {
    let name = path
        .file_name()
        .ok_or_else(|| argument("destination must name a file"))?;
    let parent = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .canonicalize()?;
    Ok((parent.join(name), parent))
}

fn copy_exact(input: &mut impl Read, output: &mut impl Write, length: u64) -> io::Result<()> {
    if io::copy(&mut input.take(length), output)? != length {
        return Err(invalid("truncated angular edit input"));
    }
    Ok(())
}

fn row_bytes(dimensions: usize) -> io::Result<u64> {
    (dimensions as u64)
        .checked_add(1)
        .and_then(|width| width.checked_mul(8))
        .ok_or_else(|| argument("edited cosine row size overflows"))
}

fn write_tombstone(output: &mut impl Write, dimensions: usize) -> io::Result<()> {
    output.write_all(&f64::NAN.to_le_bytes())?;
    let zeros = [0; 8192];
    let mut remaining = (dimensions as u64) * 8;
    while remaining != 0 {
        let count = remaining.min(zeros.len() as u64) as usize;
        output.write_all(&zeros[..count])?;
        remaining -= count as u64;
    }
    Ok(())
}

impl CosineLshFileIndex {
    /// Replace original rows from a saved prepared cosine shard in bounded memory.
    ///
    /// Incoming row i replaces `row_ids[i]`; IDs may arrive in any order but
    /// must be distinct, in bounds, and match the shard's row count. The measure
    /// and dimensions must match even for empty edits. Corpus length and every
    /// original ID remain unchanged. Prepared coordinate/norm bits are copied
    /// exactly; undefined replacements keep their slots without postings.
    ///
    /// Only new valid rows are hashed with the actual saved planes. Their sorted
    /// runs merge with existing postings while dropping replaced IDs. A never-
    /// populated index initializes planes on its first valid replacement; planes
    /// retained after removing all valid rows are reused, including across saves.
    ///
    /// The incoming file is opened once and staged through its validating reader.
    /// Its complete staged checksum and the original angular checksum are checked
    /// before atomic publication. Errors preserve an existing destination. The
    /// destination may equal either source path. This handle stays on the original
    /// generation; reopen the destination to query the replacements.
    ///
    /// Working memory is O(edited IDs + tables*bits*dimensions +
    /// block_rows*(dimensions+tables+1)), plus bounded I/O buffers. Temporary disk
    /// holds the replacement shard, its posting runs and the complete output.
    /// Untouched rows are copied sequentially, never normalized or hashed again.
    pub fn replace_from_file(
        &self,
        row_ids: &[usize],
        source: impl AsRef<Path>,
        destination_path: impl AsRef<Path>,
        block_rows: usize,
    ) -> io::Result<()> {
        if block_rows == 0 {
            return Err(argument("block_rows must be positive"));
        }
        self.check_source()?;
        let edits = Edits::new(row_ids, self.len(), true)?;
        let old_valid = self.edited_valid_rows(&edits)?;
        let input_file = File::open(source)?;
        let (destination, parent) = destination(destination_path.as_ref())?;
        let scratch = Scratch::create(&parent)?;
        let staged_path = scratch.path("replacements.fvs");
        let mut staged = BufWriter::new(File::create(&staged_path)?);
        let mut snapshot = SnapshotReader::new(CopyingReader::new(input_file, &mut staged))?;
        if snapshot.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(input(CosineLshError::RequiresCosine(snapshot.measure())));
        }
        if snapshot.dimensions() != self.dimensions() {
            return Err(argument(
                "replacement corpus dimensions do not match angular index",
            ));
        }
        if snapshot.len() != row_ids.len() {
            return Err(input(CosineLshError::ReplacementCountMismatch {
                indices: row_ids.len(),
                rows: snapshot.len(),
            }));
        }
        let mut runs = Vec::new();
        let mut new_valid = 0;
        while snapshot.remaining_rows() != 0 {
            let offset = snapshot.len() - snapshot.remaining_rows();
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
                for (number, table) in self.tables.iter().enumerate() {
                    runs.push(if table.angular.planes.is_empty() {
                        TableRuns::create(
                            &scratch,
                            number,
                            self.dimensions(),
                            self.bits(),
                            self.seed(),
                        )?
                    } else {
                        TableRuns::from_table(&scratch, number, &table.angular)?
                    });
                }
            }
            let mapped = &row_ids[offset..offset + norms.len()];
            let add = |table: &mut TableRuns| {
                table.add_mapped_block(candidates, norms, mapped, block_rows)
            };
            if self.tables() > 1 && valid.saturating_mul(self.bits() * self.dimensions()) >= 8192 {
                runs.par_iter_mut().try_for_each(add)?;
            } else {
                runs.iter_mut().try_for_each(add)?;
            }
            new_valid += valid;
        }
        snapshot.finish()?;
        staged.flush()?;
        drop(staged);
        self.publish_edits(
            &edits,
            old_valid,
            new_valid,
            Some(&staged_path),
            runs,
            &scratch,
            &destination,
            block_rows,
        )
    }

    /// Atomically publish a saved generation with the specified rows removed.
    ///
    /// Removed rows become canonical undefined zero-vector tombstones. Length
    /// and all original IDs remain unchanged; future replacements can revive
    /// them. Duplicate IDs are applied once and deletion is idempotent. Invalid
    /// IDs fail before publication. Actual planes survive even removal of all
    /// valid rows, and untouched rows and postings are never rehashed.
    ///
    /// The original checksum is fully rechecked, including for empty deletions.
    /// Memory scales with distinct edited IDs and saved planes, plus bounded I/O
    /// buffers; the original corpus and postings stay on disk. The destination
    /// is replaced only on success and may be this index's path. Existing readers
    /// remain pinned to their previous generation. Reopen to see the removals.
    pub fn remove_rows(
        &self,
        row_ids: &[usize],
        destination_path: impl AsRef<Path>,
    ) -> io::Result<()> {
        self.check_source()?;
        let edits = Edits::new(row_ids, self.len(), false)?;
        let old_valid = self.edited_valid_rows(&edits)?;
        let (destination, parent) = destination(destination_path.as_ref())?;
        let scratch = Scratch::create(&parent)?;
        self.publish_edits(
            &edits,
            old_valid,
            0,
            None,
            Vec::new(),
            &scratch,
            &destination,
            1,
        )
    }

    fn edited_valid_rows(&self, edits: &Edits) -> io::Result<usize> {
        if edits.ordered.is_empty() {
            return Ok(0);
        }
        let mut row = RowBuffer::new(self.dimensions())?;
        let mut offset = 0;
        let mut valid = 0;
        while offset < edits.ordered.len() {
            let first = edits.ordered[offset].0;
            let mut count = 1;
            while offset + count < edits.ordered.len()
                && count < row.max_run()
                && edits.ordered[offset + count].0 == first + count
            {
                count += 1;
            }
            row.read_run(&self.source, first, count)?;
            for position in 0..count {
                let norm = row.decode(position)?;
                valid += usize::from(norm.is_finite() && norm > 0.0);
            }
            offset += count;
        }
        Ok(valid)
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_edits(
        &self,
        edits: &Edits,
        old_valid: usize,
        new_valid: usize,
        replacements: Option<&Path>,
        runs: Vec<TableRuns>,
        scratch: &Scratch,
        destination: &Path,
        block_rows: usize,
    ) -> io::Result<()> {
        self.check_source()?;
        let total_valid = self
            .valid_rows
            .checked_sub(old_valid)
            .and_then(|kept| kept.checked_add(new_valid))
            .filter(|&count| count <= self.rows)
            .ok_or_else(|| invalid("edited angular valid-row count is inconsistent"))?;
        let width = row_bytes(self.dimensions())?;
        let payload = width
            .checked_mul(self.rows as u64)
            .ok_or_else(|| argument("edited cosine payload size overflows"))?;
        let corpus_bytes = payload
            .checked_add(48)
            .ok_or_else(|| argument("edited cosine snapshot size overflows"))?;
        let has_saved_planes = !self.tables[0].angular.planes.is_empty();
        let plane_bytes = if has_saved_planes || new_valid != 0 {
            (self.bits() * self.dimensions() * 8) as u64
        } else {
            0
        };
        (total_valid as u64)
            .checked_mul(16)
            .and_then(|postings| postings.checked_add(plane_bytes))
            .and_then(|table| table.checked_mul(self.tables() as u64))
            .and_then(|tables| tables.checked_add(corpus_bytes))
            .and_then(|body| body.checked_add(56))
            .ok_or_else(|| argument("edited angular snapshot size overflows"))?;

        write_atomically(destination, |file| {
            let mut output = Encoder::start(
                file,
                self.tables(),
                self.bits(),
                self.seed(),
                corpus_bytes,
                total_valid == 0 && has_saved_planes,
            )?;
            let mut original = Decoder::new(Cursor {
                source: &self.source,
                position: 0,
            });
            let header = original.read_array::<88>()?;
            if header != self.identity.header {
                return Err(invalid("angular snapshot changed during editing"));
            }
            let mut corpus = Encoder::new(&mut output);
            corpus.write_all(&header[48..])?;
            let mut incoming = replacements.map(File::open).transpose()?;
            let mut offset = 0;
            let mut discarded_valid = 0;
            let mut copied_valid = 0;
            for &(target, source) in &edits.ordered {
                copy_exact(&mut original, &mut corpus, (target - offset) as u64 * width)?;
                // Consume replaced bytes too: the original complete checksum
                // must still detect corruption inside a discarded record.
                let old_norm = f64::from_le_bytes(original.read_array()?);
                discarded_valid += usize::from(old_norm.is_finite() && old_norm > 0.0);
                copy_exact(&mut original, &mut io::sink(), width - 8)?;
                if let Some(incoming) = incoming.as_mut() {
                    let position = (source as u64)
                        .checked_mul(width)
                        .and_then(|bytes| bytes.checked_add(40))
                        .ok_or_else(|| argument("replacement row offset overflows"))?;
                    incoming.seek(SeekFrom::Start(position))?;
                    let mut norm_bytes = [0; 8];
                    incoming.read_exact(&mut norm_bytes)?;
                    let norm = f64::from_le_bytes(norm_bytes);
                    copied_valid += usize::from(norm.is_finite() && norm > 0.0);
                    corpus.write_all(&norm_bytes)?;
                    copy_exact(incoming, &mut corpus, width - 8)?;
                } else {
                    write_tombstone(&mut corpus, self.dimensions())?;
                }
                offset = target + 1;
            }
            copy_exact(
                &mut original,
                &mut corpus,
                (self.rows - offset) as u64 * width,
            )?;
            if original.read_array::<8>()? != self.identity.corpus_checksum {
                return Err(invalid("original cosine checksum changed during editing"));
            }
            if discarded_valid != old_valid || copied_valid != new_valid {
                return Err(invalid(
                    "angular edit valid-row counts changed during copying",
                ));
            }
            corpus.finish()?;
            if let Some(mut incoming) = incoming {
                // Row permutation uses positioned reads of the private stage.
                // Recheck every staged byte, its checksum and exact EOF before
                // publishing, just as append's sequential copy does.
                incoming.seek(SeekFrom::Start(0))?;
                let mut verified = Decoder::new(incoming);
                copy_exact(
                    &mut verified,
                    &mut io::sink(),
                    40 + edits.ordered.len() as u64 * width,
                )?;
                verified.finish()?;
            }
            let mut runs = runs.into_iter();
            for saved in &self.tables {
                for &coefficient in &saved.angular.planes {
                    if original.number()? != coefficient.to_bits() {
                        return Err(invalid("angular hyperplanes changed during editing"));
                    }
                }
                let replacement = runs.next();
                if let Some(table) = replacement.as_ref() {
                    table.write_planes(&mut output)?;
                } else {
                    for coefficient in &saved.angular.planes {
                        output.write_all(&coefficient.to_le_bytes())?;
                    }
                }
                let mut merged = PostingMerge::with_exclusions(
                    &mut original,
                    &mut output,
                    self.valid_rows,
                    Some(&edits.ids),
                )?;
                if let Some(table) = replacement {
                    table.emit_postings(scratch, new_valid, block_rows, &mut merged)?;
                }
                merged.finish()?;
            }
            original.finish()?;
            self.check_source()?;
            output.finish()
        })
    }
}
