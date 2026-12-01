//! Native NumPy file export. NumPy is only needed to open the resulting file.

use crate::{python_index, python_score_file::{block_rows, score_error}, python_stats};
use pyo3::prelude::*;

/// Atomically save every directed query-to-candidate score as a float64 .npy
/// matrix and return the seed used. Each block size defaults to 128.
/// Both saved indexes must use the same measure and dimensions.
#[pyfunction]
#[pyo3(signature = (query_path, candidate_path, output_path, *, seed=None, query_block_rows=None, candidate_block_rows=None))]
pub(crate) fn write_score_matrix_npy(
    py: Python<'_>, query_path: &PyAny, candidate_path: &PyAny, output_path: &PyAny,
    seed: Option<&PyAny>, query_block_rows: Option<&PyAny>, candidate_block_rows: Option<&PyAny>,
) -> PyResult<u64> {
    let q = block_rows(query_block_rows, "query_block_rows")?;
    let c = block_rows(candidate_block_rows, "candidate_block_rows")?;
    let seed = python_stats::seed(seed)?;
    let queries = python_index::snapshot_path(py, query_path)?;
    let candidates = python_index::snapshot_path(py, candidate_path)?;
    let output = python_index::snapshot_path(py, output_path)?;
    py.allow_threads(|| crate::write_score_matrix_npy(queries, candidates, output, seed, q, c))
        .map_err(score_error)
}

/// Atomically save a symmetric float64 .npy matrix from one prepared index.
/// Set distances=True for pairwise distances. Returns the seed used for replay.
/// block_rows defaults to 128. Scoring and filesystem I/O release the GIL.
#[pyfunction]
#[pyo3(signature = (index_path, output_path, *, seed=None, block_rows=None, distances=false))]
pub(crate) fn write_pairwise_matrix_npy(
    py: Python<'_>, index_path: &PyAny, output_path: &PyAny,
    seed: Option<&PyAny>, block_rows: Option<&PyAny>, distances: bool,
) -> PyResult<u64> {
    let rows = crate::python_score_file::block_rows(block_rows, "block_rows")?;
    let seed = python_stats::seed(seed)?;
    let index = python_index::snapshot_path(py, index_path)?;
    let output = python_index::snapshot_path(py, output_path)?;
    py.allow_threads(|| crate::write_pairwise_matrix_npy(index, output, seed, rows, distances))
        .map_err(score_error)
}

/// Save pairwise distances directly to a one-dimensional, float64 .npy file
/// in SciPy condensed order. Set distances=False for similarities. Returns
/// the seed used. The snapshot and output are processed with bounded tiles.
#[pyfunction]
#[pyo3(signature = (index_path, output_path, *, seed=None, block_rows=None, distances=true))]
pub(crate) fn write_pairwise_condensed_npy(
    py: Python<'_>, index_path: &PyAny, output_path: &PyAny,
    seed: Option<&PyAny>, block_rows: Option<&PyAny>, distances: bool,
) -> PyResult<u64> {
    let rows = crate::python_score_file::block_rows(block_rows, "block_rows")?;
    let seed = python_stats::seed(seed)?;
    let index = python_index::snapshot_path(py, index_path)?;
    let output = python_index::snapshot_path(py, output_path)?;
    py.allow_threads(|| crate::write_pairwise_condensed_npy(index, output, seed, rows, distances))
        .map_err(score_error)
}
