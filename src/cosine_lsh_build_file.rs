//! Out-of-core construction of the ordinary, self-contained angular snapshot.

use super::persistence::Encoder;
use super::{validate_configuration, CosineLshFileIndex, Table, LSH_STREAM};
use crate::index::persistence::{write_atomically, SnapshotReader};
use crate::index::Corpus;
use ndarray::Array2;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const FAN_IN: usize = 16;
const POSTING_SIZE: u64 = 16;

pub(super) struct Scratch(PathBuf);

impl Scratch {
    pub(super) fn create(parent: &Path) -> io::Result<Self> {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        loop {
            let path = parent.join(format!(".fvs-lsh-{:016x}.tmp", rand::random::<u64>()));
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
    }

    pub(super) fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// The embedded bytes must describe exactly the observations used for hashing.
// Copy the stream as the validating decoder consumes it, including its checksum.
pub(super) struct CopyingReader<'a, W> {
    input: File,
    output: &'a mut W,
}

impl<'a, W> CopyingReader<'a, W> {
    pub(super) fn new(input: File, output: &'a mut W) -> Self { Self { input, output } }
}

impl<W: Write> Read for CopyingReader<'_, W> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let count = self.input.read(buffer)?;
        self.output.write_all(&buffer[..count])?;
        Ok(count)
    }
}

fn write_posting(output: &mut impl Write, (key, row): (u64, u64)) -> io::Result<()> {
    output.write_all(&key.to_le_bytes())?;
    output.write_all(&row.to_le_bytes())
}

pub(super) struct TableRuns {
    table: Table,
    path: PathBuf,
    runs: BufWriter<File>,
}

impl TableRuns {
    pub(super) fn create(
        scratch: &Scratch, number: usize, dimensions: usize, bits: usize, seed: u64,
    ) -> io::Result<Self> {
        let seed = crate::stats::derive_seed(seed, LSH_STREAM, number as u64);
        Self::with_table(scratch, number, Table::with_planes(dimensions, bits, seed))
    }

    pub(super) fn from_table(scratch: &Scratch, number: usize, table: &Table) -> io::Result<Self> {
        let mut planes = Vec::new();
        planes.try_reserve_exact(table.planes.len()).map_err(|error| {
            io::Error::new(io::ErrorKind::OutOfMemory, error.to_string())
        })?;
        planes.extend_from_slice(&table.planes);
        Self::with_table(scratch, number, Table { planes, postings: Vec::new() })
    }

    fn with_table(scratch: &Scratch, number: usize, table: Table) -> io::Result<Self> {
        let path = scratch.0.join(number.to_string());
        let runs = BufWriter::new(File::create(&path)?);
        Ok(Self { table, path, runs })
    }

    fn flush_run(&mut self) -> io::Result<()> {
        self.table.postings.sort_unstable();
        for (key, row) in self.table.postings.drain(..) {
            write_posting(&mut self.runs, (key, row as u64))?;
        }
        Ok(())
    }

    pub(super) fn add_block(
        &mut self, candidates: &Array2<f64>, norms: &[f64], offset: usize, run_size: usize,
    ) -> io::Result<()> {
        self.add_rows(candidates, norms, run_size, |local| offset + local)
    }

    pub(super) fn add_mapped_block(
        &mut self, candidates: &Array2<f64>, norms: &[f64], row_ids: &[usize], run_size: usize,
    ) -> io::Result<()> {
        debug_assert_eq!(norms.len(), row_ids.len());
        self.add_rows(candidates, norms, run_size, |local| row_ids[local])
    }

    fn add_rows(
        &mut self, candidates: &Array2<f64>, norms: &[f64], run_size: usize,
        row_id: impl Fn(usize) -> usize,
    ) -> io::Result<()> {
        for (local, &norm) in norms.iter().enumerate() {
            if norm.is_finite() && norm > 0.0 {
                let key = self.table.signature(candidates.row(local), |_, _| {});
                self.table.postings.push((key, row_id(local)));
                if self.table.postings.len() == run_size {
                    self.flush_run()?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn write_planes(&self, output: &mut impl Write) -> io::Result<()> {
        for coefficient in &self.table.planes {
            output.write_all(&coefficient.to_le_bytes())?;
        }
        Ok(())
    }

    fn emit(self, scratch: &Scratch, rows: usize, run_size: usize, output: &mut impl Write)
        -> io::Result<()> {
        self.write_planes(output)?;
        self.emit_postings(scratch, rows, run_size, output)
    }

    pub(super) fn emit_postings(
        mut self, scratch: &Scratch, rows: usize, run_size: usize, output: &mut impl Write,
    ) -> io::Result<()> {
        self.flush_run()?;
        self.runs.flush()?;
        drop(self.runs);
        drop(self.table);

        // Intermediate passes alternate between two paths. The number of
        // paths, run cursors and open file handles never grows with the corpus.
        let mut input = self.path;
        let mut next = scratch.0.join("merge");
        let mut width = run_size;
        while rows.div_ceil(width) > FAN_IN {
            let mut merged = BufWriter::new(File::create(&next)?);
            merge_pass(&input, rows, width, &mut merged)?;
            merged.flush()?;
            fs::remove_file(&input)?;
            std::mem::swap(&mut input, &mut next);
            width *= FAN_IN; // More than FAN_IN runs remain, so this fits.
        }
        if rows > width {
            merge_pass(&input, rows, width, output)?;
        } else {
            io::copy(&mut File::open(&input)?, output)?;
        }
        fs::remove_file(input)
    }
}

struct Run {
    input: BufReader<File>,
    remaining: usize,
}

impl Run {
    fn next(&mut self) -> io::Result<Option<(u64, u64)>> {
        if self.remaining == 0 { return Ok(None); }
        let mut bytes = [0; 16];
        self.input.read_exact(&mut bytes)?;
        self.remaining -= 1;
        let key = u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes"));
        let row = u64::from_le_bytes(bytes[8..].try_into().expect("eight bytes"));
        Ok(Some((key, row)))
    }
}

fn merge_pass(path: &Path, rows: usize, width: usize, output: &mut impl Write) -> io::Result<()> {
    let count = rows.div_ceil(width).min(FAN_IN);
    let mut runs = (0..count)
        .map(|_| Ok(Run { input: BufReader::new(File::open(path)?), remaining: 0 }))
        .collect::<io::Result<Vec<_>>>()?;
    let mut heap = BinaryHeap::with_capacity(count);
    let mut pos = 0;
    while pos < rows {
        for (id, run) in runs.iter_mut().enumerate() {
            if pos == rows { break; }
            let offset = (pos as u64).checked_mul(POSTING_SIZE)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "posting offset overflows"))?;
            run.input.seek(SeekFrom::Start(offset))?;
            run.remaining = (rows - pos).min(width);
            pos += run.remaining;
            if let Some(posting) = run.next()? {
                heap.push(Reverse((posting, id)));
            }
        }
        while let Some(Reverse((posting, id))) = heap.pop() {
            write_posting(output, posting)?;
            if let Some(next) = runs[id].next()? {
                heap.push(Reverse((next, id)));
            }
        }
    }
    Ok(())
}

impl CosineLshFileIndex {
    /// Build an angular snapshot from a saved prepared cosine index without
    /// loading its corpus or complete posting arrays into memory. The output
    /// matches an in-memory build and save with the same seed and settings.
    ///
    /// The source is opened once, copied and fully validated while computing
    /// signatures. Original row IDs and undefined rows are preserved. Sorted
    /// runs of up to `block_rows` valid postings per table are merged with a
    /// fixed fan-in. With T tables, B bits and D dimensions, working memory
    /// scales with T*B*D + block_rows*(T+D+1) plus bounded I/O buffers.
    /// Temporary postings require O(T*valid_rows) disk space beside the output.
    ///
    /// The destination is atomically replaced after the complete output is
    /// written and synced. Invalid input or I/O errors preserve its prior contents.
    pub fn build_from_file(
        source: impl AsRef<Path>, destination: impl AsRef<Path>, tables: usize, bits: usize,
        seed: u64, block_rows: usize,
    ) -> io::Result<()> {
        if block_rows == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "block_rows must be positive"));
        }
        let input = File::open(source)?;
        let length = input.metadata()?.len();
        let destination = destination.as_ref();
        let name = destination.file_name().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "destination must name a file")
        })?;
        let parent = destination.parent().filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new(".")).canonicalize()?;
        write_atomically(&parent.join(name), |file| {
            let mut writer = Encoder::start(file, tables, bits, seed, length, false)?;
            let mut snapshot = SnapshotReader::new(CopyingReader { input, output: &mut writer })?;
            validate_configuration(snapshot.measure(), snapshot.dimensions(), tables, bits)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            let expected = (snapshot.dimensions() as u64 + 1).checked_mul(snapshot.len() as u64)
                .and_then(|n| n.checked_mul(8)).and_then(|n| n.checked_add(48));
            if expected != Some(length) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid cosine snapshot length"));
            }
            let scratch = Scratch::create(&parent)?;
            let mut runs = Vec::new();
            let mut valid_rows = 0;
            while snapshot.remaining_rows() > 0 {
                let offset = snapshot.len() - snapshot.remaining_rows();
                let block = snapshot.read_chunk(block_rows)?;
                let Corpus::Coordinates { candidates, prepared_norms: Some(norms) } = block.corpus.as_ref()
                    else { unreachable!("validated cosine blocks contain norms") };
                let valid = norms.iter().filter(|&&norm| norm.is_finite() && norm > 0.0).count();
                if valid == 0 { continue; }
                if runs.is_empty() {
                    for number in 0..tables {
                        runs.push(TableRuns::create(&scratch, number, block.dimensions(), bits, seed)?);
                    }
                }
                let add = |table: &mut TableRuns| table.add_block(candidates, norms, offset, block_rows);
                // Each table owns its planes, run buffer and file. Small
                // blocks avoid dispatching tasks for just a handful of dots.
                let products_per_table = valid.saturating_mul(bits * block.dimensions());
                if tables > 1 && products_per_table >= 8192 {
                    runs.par_iter_mut().try_for_each(add)?;
                } else {
                    runs.iter_mut().try_for_each(add)?;
                }
                valid_rows += valid;
            }
            snapshot.finish()?;
            for table in runs {
                table.emit(&scratch, valid_rows, block_rows, &mut writer)?;
            }
            writer.finish()
        })
    }
}
