//! Write native float64 NumPy matrices from bounded score tiles.

use super::{write_atomically, PairwiseFileTiles, ScoreFileTiles};
use ndarray::{Array2, ArrayView2};
use std::fs::{self, File};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::Path;

fn distinct_output(output: &Path, inputs: &[&Path]) -> io::Result<()> {
    let destination = match fs::canonicalize(output) {
        Ok(path) => path,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    for input in inputs {
        if destination == fs::canonicalize(input)? {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "matrix output must be a different path from the input snapshot"));
        }
    }
    Ok(())
}

fn header(rows: usize, columns: usize) -> io::Result<Vec<u8>> {
    let dict = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({rows}, {columns}), }}");
    // NPY v1 stores its ASCII dictionary length in the ten-byte preamble.
    let offset = (10 + dict.len() + 1).next_multiple_of(64);
    let mut bytes = Vec::with_capacity(offset);
    bytes.extend_from_slice(b"\x93NUMPY\x01\x00");
    bytes.extend_from_slice(&((offset - 10) as u16).to_le_bytes());
    bytes.extend_from_slice(dict.as_bytes());
    bytes.resize(offset - 1, b' ');
    bytes.push(b'\n');
    (rows as u64).checked_mul(columns as u64)
        .and_then(|cells| cells.checked_mul(8))
        .and_then(|length| length.checked_add(offset as u64))
        .filter(|&end| end <= i64::MAX as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "matrix exceeds file offset limit"))?;
    Ok(bytes)
}

struct MatrixWriter<'a> {
    file: &'a mut File,
    data_offset: u64,
    columns: usize,
    buffer: Vec<u8>,
}

impl MatrixWriter<'_> {
    fn write_tile(&mut self, row: usize, column: usize, tile: ArrayView2<'_, f64>) -> io::Result<()> {
        // The complete matrix extent was checked before writing the header.
        for (i, values) in tile.rows().into_iter().enumerate() {
            let cell = (row + i) as u64 * self.columns as u64 + column as u64;
            self.file.seek(SeekFrom::Start(self.data_offset + cell * 8))?;
            self.buffer.clear();
            self.buffer.try_reserve(values.len() * 8).map_err(super::allocation)?;
            for &value in values {
                self.buffer.extend_from_slice(&value.to_le_bytes());
            }
            self.file.write_all(&self.buffer)?;
        }
        Ok(())
    }
}

fn write_matrix(
    output: &Path, rows: usize, columns: usize, mirror: bool,
    tiles: impl Iterator<Item = io::Result<(usize, usize, Array2<f64>)>>,
) -> io::Result<()> {
    let header = header(rows, columns)?;
    write_atomically(output, |file| {
        file.write_all(&header)?;
        let mut writer = MatrixWriter { file, data_offset: header.len() as u64, columns, buffer: Vec::new() };
        for item in tiles {
            let (row, column, tile) = item?;
            writer.write_tile(row, column, tile.view())?;
            if mirror && row != column {
                writer.write_tile(column, row, tile.t())?;
            }
        }
        Ok(())
    })
}

/// Save a C-order float64 NumPy matrix equivalent to `candidates.scores_index(queries, seed)`.
/// Returns the seed used. Validates both snapshots and atomically publishes the
/// file on success. Working memory is bounded by the configured score tiles.
pub fn write_score_matrix_npy(
    query_path: impl AsRef<Path>, candidate_path: impl AsRef<Path>, output_path: impl AsRef<Path>,
    seed: Option<u64>, query_block_rows: usize, candidate_block_rows: usize,
) -> io::Result<u64> {
    let (queries, candidates, output) = (query_path.as_ref(), candidate_path.as_ref(), output_path.as_ref());
    let tiles = ScoreFileTiles::open(queries, candidates, seed, query_block_rows, candidate_block_rows)?;
    distinct_output(output, &[queries, candidates])?;
    let seed = tiles.seed();
    write_matrix(output, tiles.query_rows(), tiles.candidate_rows(), false, tiles)?;
    Ok(seed)
}

/// Save a symmetric pairwise similarity or distance matrix as a memory-mappable
/// float64 NumPy file. Each unordered pair is scored once. Returns the seed used.
/// An existing destination is replaced only after input validation and output sync.
pub fn write_pairwise_matrix_npy(
    index_path: impl AsRef<Path>, output_path: impl AsRef<Path>,
    seed: Option<u64>, block_rows: usize, distances: bool,
) -> io::Result<u64> {
    let (index, output) = (index_path.as_ref(), output_path.as_ref());
    let tiles = PairwiseFileTiles::open(index, seed, block_rows, distances)?;
    distinct_output(output, &[index])?;
    let seed = tiles.seed();
    write_matrix(output, tiles.total_rows(), tiles.total_rows(), true, tiles)?;
    Ok(seed)
}
