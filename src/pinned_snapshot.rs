//! Shared bounded scans over one pinned, immutable snapshot file.

use super::SnapshotReader;
use crate::SimilarityMeasure;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::{Bound, Range, RangeBounds};
use std::path::Path;
use std::sync::{Arc, Mutex};

// Cloning an OS file handle also shares its seek position. Keep logical
// positions here instead, serializing seek/read while SnapshotReader buffers
// input above this adapter. All passes retain the same opened file identity.
pub(super) struct FileCursor {
    file: Arc<Mutex<File>>,
    position: u64,
}

impl FileCursor {
    fn new(file: &Arc<Mutex<File>>) -> Self {
        Self { file: Arc::clone(file), position: 0 }
    }
}

impl Read for FileCursor {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let mut file = self.file.lock().map_err(|_| {
            io::Error::new(io::ErrorKind::Other, "snapshot file lock is poisoned")
        })?;
        file.seek(SeekFrom::Start(self.position))?;
        let count = file.read(output)?;
        self.position = self.position.checked_add(count as u64)
            .ok_or_else(|| super::invalid("snapshot read offset overflows"))?;
        Ok(count)
    }
}

#[derive(Clone)]
pub(super) struct PinnedSnapshot {
    file: Arc<Mutex<File>>,
    rows: usize,
    dimensions: usize,
    measure: SimilarityMeasure,
    validated_hash: Option<u64>,
}

impl PinnedSnapshot {
    pub(super) fn open(
        path: impl AsRef<Path>,
    ) -> io::Result<(Self, SnapshotReader<FileCursor>)> {
        let file = Arc::new(Mutex::new(File::open(path)?));
        let reader = SnapshotReader::new(FileCursor::new(&file))?;
        let owner = Self {
            rows: reader.len(),
            dimensions: reader.dimensions(),
            measure: reader.measure(),
            file,
            validated_hash: None,
        };
        Ok((owner, reader))
    }

    pub(super) fn len(&self) -> usize { self.rows }

    pub(super) fn dimensions(&self) -> usize { self.dimensions }

    pub(super) fn measure(&self) -> SimilarityMeasure { self.measure }

    pub(super) fn is_validated(&self) -> bool { self.validated_hash.is_some() }

    pub(super) fn reader(&self) -> io::Result<SnapshotReader<FileCursor>> {
        let reader = SnapshotReader::new(FileCursor::new(&self.file))?;
        if reader.len() != self.rows || reader.dimensions() != self.dimensions
            || reader.measure() != self.measure
        {
            return Err(super::invalid("index snapshot schema changed between scans"));
        }
        Ok(reader)
    }

    pub(super) fn validate_pass(&mut self, reader: SnapshotReader<FileCursor>) -> io::Result<()> {
        // Never accept a hash from an incomplete, corrupt, or extended stream.
        let hash = reader.decoder.hash;
        reader.finish()?;
        if self.validated_hash.is_some_and(|expected| expected != hash) {
            return Err(super::invalid("index snapshot changed between scans"));
        }
        self.validated_hash = Some(hash);
        Ok(())
    }

    pub(super) fn skip_rows(
        reader: &mut SnapshotReader<FileCursor>,
        mut rows: usize,
        chunk_rows: usize,
    ) -> io::Result<()> {
        if chunk_rows == 0 || rows > reader.remaining_rows() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid snapshot skip range"));
        }
        if matches!(reader.storage, 0 | 3) && reader.dimensions() == 0 {
            // These representations carry no row payload or metadata. This
            // handles very large logical offsets without a header-sized loop.
            reader.rows_read += rows;
            return Ok(());
        }
        while rows != 0 {
            let block = reader.read_chunk(rows.min(chunk_rows))?;
            rows -= block.len();
            drop(block);
        }
        Ok(())
    }

    pub(super) fn drain_pass(
        &mut self,
        mut reader: SnapshotReader<FileCursor>,
        chunk_rows: usize,
    ) -> io::Result<()> {
        let rows = reader.remaining_rows();
        Self::skip_rows(&mut reader, rows, chunk_rows)?;
        self.validate_pass(reader)
    }
}

/// Normalize a caller-selected query row range against its pinned header.
pub(super) fn query_row_range(rows: impl RangeBounds<usize>, count: usize) -> io::Result<Range<usize>> {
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
