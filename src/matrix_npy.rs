//! Write native float64 NumPy matrices from bounded score tiles.

use super::{write_atomically, PairwiseFileTiles, ScoreFileTiles};
use ndarray::{s, Array2, ArrayView1, ArrayView2};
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

fn file_offset(cells: u128, data_offset: u64) -> io::Result<u64> {
    u64::try_from(cells).ok().and_then(|count| count.checked_mul(8))
        .and_then(|bytes| bytes.checked_add(data_offset))
        .filter(|&end| end <= i64::MAX as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "matrix exceeds file offset limit"))
}

fn header(shape: &str) -> Vec<u8> {
    let dict = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': {shape}, }}");
    // NPY v1 stores its ASCII dictionary length in the ten-byte preamble.
    let offset = (10 + dict.len() + 1).next_multiple_of(64);
    let mut bytes = Vec::with_capacity(offset);
    bytes.extend_from_slice(b"\x93NUMPY\x01\x00");
    bytes.extend_from_slice(&((offset - 10) as u16).to_le_bytes());
    bytes.extend_from_slice(dict.as_bytes());
    bytes.resize(offset - 1, b' ');
    bytes.push(b'\n');
    bytes
}

struct NpyWriter<'a> {
    file: &'a mut File,
    data_offset: u64,
    buffer: Vec<u8>,
}

impl NpyWriter<'_> {
    fn write_row(&mut self, cell: u128, values: ArrayView1<'_, f64>) -> io::Result<()> {
        self.file.seek(SeekFrom::Start(file_offset(cell, self.data_offset)?))?;
        self.buffer.clear();
        self.buffer.try_reserve(values.len() * 8).map_err(super::allocation)?;
        for &value in values {
            self.buffer.extend_from_slice(&value.to_le_bytes());
        }
        self.file.write_all(&self.buffer)
    }

    fn write_tile(&mut self, columns: usize, row: usize, column: usize, tile: ArrayView2<'_, f64>) -> io::Result<()> {
        for (i, values) in tile.rows().into_iter().enumerate() {
            self.write_row((row + i) as u128 * columns as u128 + column as u128, values)?;
        }
        Ok(())
    }
}

fn write_array(
    output: &Path, shape: String, cells: u128, write: impl FnOnce(&mut NpyWriter<'_>) -> io::Result<()>,
) -> io::Result<()> {
    let header = header(&shape);
    let data_offset = header.len() as u64;
    file_offset(cells, data_offset)?;
    write_atomically(output, |file| {
        file.write_all(&header)?;
        write(&mut NpyWriter { file, data_offset, buffer: Vec::new() })
    })
}

fn write_matrix(
    output: &Path, rows: usize, columns: usize, mirror: bool,
    tiles: impl Iterator<Item = io::Result<(usize, usize, Array2<f64>)>>,
) -> io::Result<()> {
    write_array(output, format!("({rows}, {columns})"), rows as u128 * columns as u128, |writer| {
        for item in tiles {
            let (row, column, tile) = item?;
            writer.write_tile(columns, row, column, tile.view())?;
            if mirror && row != column {
                writer.write_tile(columns, column, row, tile.t())?;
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

fn distinct_pairs(rows: usize) -> u128 {
    (rows as u128) * (rows.saturating_sub(1) as u128) / 2
}

/// Save one float64 value per distinct pair in SciPy condensed order, using
/// bounded tiles. Set distances to true for score-complement dissimilarities.
/// Returns the seed used. Empty and singleton snapshots produce shape (0,).
/// The destination is published only after full validation of the source.
pub fn write_pairwise_condensed_npy(
    index_path: impl AsRef<Path>, output_path: impl AsRef<Path>,
    seed: Option<u64>, block_rows: usize, distances: bool,
) -> io::Result<u64> {
    let (index, output) = (index_path.as_ref(), output_path.as_ref());
    let mut tiles = PairwiseFileTiles::open(index, seed, block_rows, distances)?;
    distinct_output(output, &[index])?;
    let seed = tiles.seed();
    let rows = tiles.total_rows();
    let count = distinct_pairs(rows);
    write_array(output, format!("({count},)"), count, |writer| {
        if count == 0 {
            return tiles.finish();
        }
        for item in tiles {
            let (row, column, tile) = item?;
            for (i, values) in tile.rows().into_iter().enumerate() {
                let source = row + i;
                let skip = (source + 1).saturating_sub(column);
                if skip >= values.len() {
                    continue;
                }
                // Subtract the unprocessed suffix triangle to locate this
                // row, then jump to the first strict-upper entry in the tile.
                let first = count - distinct_pairs(rows - source);
                let within = column + skip - (source + 1);
                writer.write_row(first + within as u128, values.slice(s![skip..]))?;
            }
        }
        Ok(())
    })?;
    Ok(seed)
}
