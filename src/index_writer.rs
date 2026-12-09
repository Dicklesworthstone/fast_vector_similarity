//! Incremental, atomic construction of the existing prepared index format.

use super::{
    create_temporary, hash_bytes, index_payload, write_header, write_records, Encoder, HASH_OFFSET,
    HEADER_BYTES,
};
use crate::{SimilarityIndex, SimilarityIndexReader, SimilarityMeasure};
use ndarray::Array2;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Eq, PartialEq)]
enum State {
    Open,
    Finished,
    Aborted,
    Failed,
}

/// Build one saved prepared index from successive owned or prepared blocks.
///
/// Only the current block and bounded I/O buffers are retained. Raw blocks are
/// prepared once; existing indexes reuse their exact representation. Every
/// accepted block continues the saved row order, including undefined rows.
/// The fixed metric and dimensions are checked even for empty blocks.
///
/// Construction writes a private sibling temporary file. The destination is
/// unchanged until [`Self::finish`] completes the header, checksums the file
/// with a bounded reread, syncs it, and atomically publishes it. The resulting
/// bytes use the same versioned format as [`SimilarityIndex::save`]; no special
/// reader or reconstructed raw corpus is needed.
///
/// Invalid schemas and cumulative sizes are recoverable and do not write any
/// data. An I/O failure closes the writer and abandons its pending output.
/// Explicit abort or dropping an unfinished writer leaves the destination
/// unchanged. A finished writer cannot be appended to or publish again.
pub struct SimilarityIndexWriter {
    destination: PathBuf,
    temporary: Option<PathBuf>,
    file: Option<File>,
    permissions: Option<fs::Permissions>,
    measure: SimilarityMeasure,
    dimensions: usize,
    rows: usize,
    payload: u64,
    state: State,
}

impl SimilarityIndexWriter {
    /// Start a fixed-schema snapshot without replacing an existing file.
    ///
    /// Parent directories must exist. New snapshots are private on Unix;
    /// replacing an existing destination preserves its permission bits.
    pub fn create(
        path: impl AsRef<Path>,
        dimensions: usize,
        measure: SimilarityMeasure,
    ) -> io::Result<Self> {
        validate_shape(0, dimensions)?;
        // Freeze the parent while the writer is created. Later cwd changes
        // must not redirect publication or cleanup of a relative path. Resolve
        // only the parent, preserving replacement of a final symlink itself.
        let path = path.as_ref();
        let filename = path
            .file_name()
            .ok_or_else(|| input("index path must name a file"))?;
        let parent = path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let destination = fs::canonicalize(parent)?.join(filename);
        let (temporary, file, permissions) = create_temporary(&destination, true)?;
        let mut writer = Self {
            destination,
            temporary: Some(temporary),
            file: Some(file),
            permissions,
            measure,
            dimensions,
            rows: 0,
            payload: 0,
            state: State::Open,
        };
        if let Err(error) = writer.write_current_header() {
            writer.poison();
            return Err(error);
        }
        Ok(writer)
    }

    /// Prepare an owned block and append it without retaining its rows.
    ///
    /// Logical ndarray order is preserved. Non-finite and undefined Rust rows
    /// retain the same representation and row positions as a monolithic index.
    /// Validation failures leave the writer open and its progress unchanged.
    pub fn add_block(&mut self, candidates: Array2<f64>) -> io::Result<()> {
        self.ensure_open()?;
        self.validate_append(candidates.nrows(), candidates.ncols(), self.measure)?;
        let index = SimilarityIndex::new(candidates, self.measure);
        self.add_index(&index)
    }

    /// Append a prepared index directly, without normalizing, ranking, binning,
    /// or copying its complete representation again.
    ///
    /// The index is borrowed only during this call and can be released after
    /// it returns. A CosineIndex can be supplied through its AsRef conversion.
    pub fn add_index(&mut self, index: &SimilarityIndex) -> io::Result<()> {
        self.ensure_open()?;
        let rows = self.validate_append(index.len(), index.dimensions(), index.measure())?;
        let payload = self
            .payload
            .checked_add(index_payload(index)?)
            .filter(|&bytes| bytes.checked_add(HEADER_BYTES + 8).is_some())
            .ok_or_else(|| input("index payload size overflows"))?;
        let result = {
            let file = self.file.as_mut().expect("open writer has a file");
            let mut encoder = Encoder {
                inner: BufWriter::new(file),
                hash: None,
            };
            write_records(index, &mut encoder).and_then(|()| encoder.inner.flush())
        };
        if let Err(error) = result {
            self.poison();
            return Err(error);
        }
        self.rows = rows;
        self.payload = payload;
        Ok(())
    }

    /// Append a complete saved shard in bounded prepared blocks. The source
    /// snapshot is opened once and must remain immutable while it is read.
    /// A late source error (including checksum or trailing data) rolls back
    /// the entire shard. Earlier appends remain available for a retry.
    /// An output or rollback I/O failure abandons the unpublished writer.
    pub fn add_file(&mut self, path: impl AsRef<Path>, chunk_rows: usize) -> io::Result<()> {
        self.add_file_edited(path, chunk_rows, &[], None, &[])
    }

    /// Append a saved shard while replacing or removing original rows in one pass.
    ///
    /// Row IDs are local to this shard. Each replacement ID receives the
    /// corresponding row of the prepared replacement index. Removal writes an
    /// undefined slot without renumbering later rows. Repeated removal IDs
    /// are harmless; duplicate replacement IDs and overlapping edits are errors.
    /// Both the writer and replacement index must match the shard's schema.
    ///
    /// Only the edits, replacements and current input chunk need to be resident.
    /// Unchanged rows retain their prepared state. As with add_file, invalid
    /// inputs and late source errors leave previously appended data available
    /// for retry; publication is atomic at finish, even for an in-place rewrite.
    pub fn add_file_edited(
        &mut self,
        path: impl AsRef<Path>,
        chunk_rows: usize,
        replacement_ids: &[usize],
        replacements: Option<&SimilarityIndex>,
        remove_ids: &[usize],
    ) -> io::Result<()> {
        self.ensure_open()?;
        let mut reader = SimilarityIndexReader::open(path, chunk_rows)?;
        let total = self.validate_append(reader.total_rows(), reader.dimensions(), reader.measure())?;
        if let Some(index) = replacements {
            if index.measure() != self.measure || index.dimensions() != self.dimensions {
                return Err(input("replacement index must match source measure and dimensions"));
            }
        }
        let edits = sorted_edits(reader.total_rows(), replacement_ids, replacements, remove_ids)?;
        // These representations have no per-row bytes at zero width. A valid
        // snapshot can describe billions of such rows with just its header.
        if self.dimensions == 0 && matches!(self.measure,
            SimilarityMeasure::KendallTau | SimilarityMeasure::DistanceCorrelation |
            SimilarityMeasure::ApproximateDistanceCorrelation | SimilarityMeasure::HoeffdingD)
        {
            reader.finish()?;
            self.rows = total;
            return Ok(());
        }

        let (prior_rows, prior_payload) = (self.rows, self.payload);
        let mut pending = edits.as_slice();
        let result = reader.try_for_each(|chunk| {
            let (offset, mut block) = chunk?;
            let end = offset + block.len();
            let count = pending.partition_point(|&(id, _)| id < end);
            block.edit_decoded_chunk(offset, &pending[..count], replacements);
            pending = &pending[count..];
            self.add_index(&block)
        });
        if result.is_err() && !self.is_closed() && self.rows != prior_rows {
            // add_index flushes its buffer before advancing these counters.
            let offset = HEADER_BYTES + prior_payload;
            let file = self.file.as_mut().expect("open writer has a file");
            if let Err(error) = file.set_len(offset).and_then(|()| file.seek(SeekFrom::Start(offset))) {
                self.poison();
                return Err(error);
            }
            self.rows = prior_rows;
            self.payload = prior_payload;
        }
        result
    }

    /// Complete and atomically publish the snapshot.
    ///
    /// Finalization uses bounded buffers to reread the written representation
    /// once, because row and payload totals in the checksummed header were not
    /// known before all blocks arrived. No corpus-sized allocation is made.
    ///
    /// Successful finalization is idempotent. Finalizing an aborted or failed
    /// writer returns InvalidInput. Every reported error before publication
    /// preserves the destination and closes the pending writer.
    pub fn finish(&mut self) -> io::Result<()> {
        if self.state == State::Finished {
            return Ok(());
        }
        self.ensure_open()?;
        if let Err(error) = self.finish_inner() {
            self.poison();
            return Err(error);
        }
        self.state = State::Finished;
        Ok(())
    }

    /// Abandon unpublished output and close the writer.
    ///
    /// This operation is idempotent. Aborting after successful finish does not
    /// remove or alter the published file. A cleanup error is returned, and
    /// Drop will make a final best-effort attempt to remove the temporary file.
    pub fn abort(&mut self) -> io::Result<()> {
        if self.state == State::Finished {
            return Ok(());
        }
        self.state = State::Aborted;
        drop(self.file.take());
        self.remove_temporary()
    }

    /// Number of rows accepted so far, including undefined and empty rows.
    /// After finish or abort this retains the number accepted by this writer.
    pub fn rows_written(&self) -> usize {
        self.rows
    }

    /// Fixed number of coordinates per input row.
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// Fixed similarity measure used to prepare and encode every block.
    pub fn measure(&self) -> SimilarityMeasure {
        self.measure
    }

    /// Whether finish, abort, or an I/O failure has closed this writer.
    pub fn is_closed(&self) -> bool {
        self.state != State::Open
    }

    /// Whether the completed snapshot was successfully published.
    pub fn is_finished(&self) -> bool {
        self.state == State::Finished
    }

    fn ensure_open(&self) -> io::Result<()> {
        if self.state == State::Open {
            Ok(())
        } else {
            Err(input("index writer is closed"))
        }
    }

    fn validate_append(
        &self,
        block_rows: usize,
        dimensions: usize,
        measure: SimilarityMeasure,
    ) -> io::Result<usize> {
        if dimensions != self.dimensions {
            return Err(input(
                "candidate block dimensions do not match the index writer",
            ));
        }
        if measure != self.measure {
            return Err(input(
                "candidate index measure does not match the index writer",
            ));
        }
        let rows = self
            .rows
            .checked_add(block_rows)
            .ok_or_else(|| input("index row count overflows"))?;
        validate_shape(rows, dimensions)?;
        Ok(rows)
    }

    fn write_current_header(&mut self) -> io::Result<()> {
        let file = self.file.as_mut().expect("open writer has a file");
        file.seek(SeekFrom::Start(0))?;
        let mut encoder = Encoder {
            inner: BufWriter::new(file),
            hash: None,
        };
        write_header(
            &mut encoder,
            self.measure,
            self.rows as u64,
            self.dimensions as u64,
            self.payload,
        )?;
        encoder.inner.flush()
    }

    fn finish_inner(&mut self) -> io::Result<()> {
        self.write_current_header()?;
        let file = self.file.as_mut().expect("open writer has a file");
        file.seek(SeekFrom::Start(0))?;
        let mut remaining = HEADER_BYTES + self.payload;
        let mut hash = HASH_OFFSET;
        let mut buffer = [0u8; 8192];
        while remaining != 0 {
            let count = remaining.min(buffer.len() as u64) as usize;
            file.read_exact(&mut buffer[..count])?;
            hash_bytes(&mut hash, &buffer[..count]);
            remaining -= count as u64;
        }
        file.write_all(&hash.to_le_bytes())?;
        file.set_len(HEADER_BYTES + self.payload + 8)?;
        if let Some(permissions) = &self.permissions {
            file.set_permissions(permissions.clone())?;
        }
        file.sync_all()?;
        // Close before rename, including on platforms that prohibit moving
        // open files. No fallible operation follows successful publication.
        drop(self.file.take());
        fs::rename(
            self.temporary.as_ref().expect("pending writer has a path"),
            &self.destination,
        )?;
        self.temporary = None;
        Ok(())
    }

    fn remove_temporary(&mut self) -> io::Result<()> {
        if let Some(path) = &self.temporary {
            match fs::remove_file(path) {
                Ok(()) => self.temporary = None,
                Err(error) if error.kind() == io::ErrorKind::NotFound => self.temporary = None,
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    fn poison(&mut self) {
        self.state = State::Failed;
        drop(self.file.take());
        let _ = self.remove_temporary();
    }
}

impl Drop for SimilarityIndexWriter {
    fn drop(&mut self) {
        drop(self.file.take());
        let _ = self.remove_temporary();
    }
}

// Sort once, retaining the correspondence to incoming rows. Chunk processing
// then visits only the edits in that part of the shard.
fn sorted_edits(
    rows: usize,
    replacement_ids: &[usize],
    replacements: Option<&SimilarityIndex>,
    remove_ids: &[usize],
) -> io::Result<Vec<(usize, Option<usize>)>> {
    if replacement_ids.len() != replacements.map_or(0, SimilarityIndex::len) {
        return Err(input("replacement_ids must contain one ID per replacement row"));
    }
    let count = replacement_ids.len().checked_add(remove_ids.len())
        .ok_or_else(|| input("too many row edits"))?;
    let mut edits = Vec::new();
    edits.try_reserve_exact(count).map_err(super::allocation)?;
    edits.extend(replacement_ids.iter().enumerate().map(|(i, &id)| (id, Some(i))));
    edits.extend(remove_ids.iter().map(|&id| (id, None)));
    if edits.iter().any(|&(id, _)| id >= rows) {
        return Err(input("edited row ID is out of bounds for the source shard"));
    }
    edits.sort_unstable_by_key(|&(id, _)| id);
    for pair in edits.windows(2) {
        if pair[0].0 == pair[1].0 && (pair[0].1.is_some() || pair[1].1.is_some()) {
            return Err(input("replacement IDs must be distinct and disjoint from removal IDs"));
        }
    }
    edits.dedup_by_key(|(id, _)| *id);
    Ok(edits)
}

fn input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

// Match SnapshotReader's complete-shape and axis constraints, independently
// of the current block size. This guarantees the completed v1 file is loadable.
fn validate_shape(rows: usize, dimensions: usize) -> io::Result<()> {
    if rows > isize::MAX as usize || dimensions > isize::MAX as usize {
        return Err(input("index axis overflows"));
    }
    rows.checked_mul(dimensions)
        .filter(|&count| count <= isize::MAX as usize / std::mem::size_of::<f64>())
        .ok_or_else(|| input("index shape overflows"))?;
    u64::try_from(rows).map_err(|_| input("too many index rows"))?;
    u64::try_from(dimensions).map_err(|_| input("too many index dimensions"))?;
    Ok(())
}

#[cfg(test)]
mod writer_failure_tests {
    use super::*;
    use ndarray::array;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn an_append_io_failure_poison_closes_and_removes_only_pending_output() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let folder = std::env::temp_dir().join(format!(
            "fvs-writer-io-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&folder).unwrap();
        let destination = folder.join("corpus.fvs");
        fs::write(&destination, b"existing destination").unwrap();
        let mut writer =
            SimilarityIndexWriter::create(&destination, 2, SimilarityMeasure::CosineSimilarity)
                .unwrap();
        let temporary = writer.temporary.clone().unwrap();
        // Inject a real OS write failure after successful construction. The
        // public writer never exposes this handle, but every append must still
        // handle I/O failures without allowing partial output to be published.
        let read_only = File::open(&temporary).unwrap();
        drop(writer.file.replace(read_only));
        assert!(writer.add_block(array![[1.0, 2.0]]).is_err());
        assert!(writer.is_closed());
        assert!(!writer.is_finished());
        assert_eq!(writer.rows_written(), 0);
        assert!(!temporary.exists());
        assert_eq!(fs::read(&destination).unwrap(), b"existing destination");
        assert_eq!(
            writer.finish().unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            writer.add_block(array![[2.0, 1.0]]).unwrap_err().kind(),
            io::ErrorKind::InvalidInput,
        );
        writer.abort().unwrap();
        drop(writer);
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
        fs::remove_dir_all(folder).unwrap();
    }
}
