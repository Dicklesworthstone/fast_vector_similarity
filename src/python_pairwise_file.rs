//! Native Python pairwise traversal of corpora larger than memory.

use crate::{python_index, python_pairwise, python_stats, PairwiseFileTiles, PairwiseFileTopK};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::io;

pub(crate) fn tile_error(error: io::Error) -> PyErr {
    if error.kind() == io::ErrorKind::InvalidInput {
        PyValueError::new_err(error.to_string())
    } else {
        python_index::snapshot_error(error)
    }
}

pub(crate) struct TileRows(usize);

struct TileOffset(u128);

impl<'py> FromPyObject<'py> for TileOffset {
    fn extract(value: &'py PyAny) -> PyResult<Self> {
        python_index::nonnegative_u128(value, "start_tile").map(Self)
    }
}

impl<'py> FromPyObject<'py> for TileRows {
    fn extract(value: &'py PyAny) -> PyResult<Self> {
        let rows = python_index::nonnegative_size(value, "block_rows")?;
        if rows == 0 {
            return Err(PyValueError::new_err("block_rows must be positive"));
        }
        if rows.checked_mul(rows).is_none_or(|values| values > isize::MAX as usize / 8) {
            return Err(PyValueError::new_err("block_rows exceeds addressable tile size"));
        }
        Ok(Self(rows))
    }
}

/// Build an exact nearest-neighbor graph directly from a saved prepared index.
///
/// Returns one list of (neighbor_index, similarity) pairs per saved row. Self
/// pairs and undefined scores are omitted, min_score is an inclusive finite
/// threshold, and exact ties favor the smaller original row index. The stored
/// measure is used. Seeded results match pairwise_top_k on the original rows,
/// independently of block_rows, including randomized measures.
///
/// Only two prepared input blocks and one score tile are held at a time; the
/// returned graph still needs O(rows * (1 + min(k, rows - 1))) memory. Each unordered
/// pair is scored once, with repeated file scans to bound corpus memory. The
/// pinned source must remain unchanged. No result is returned until checksums,
/// exact EOF, and consistency across all scans validate. Even k=0 validates
/// the complete input, but skips scoring. File I/O and scoring release the GIL.
#[pyfunction]
#[pyo3(signature = (path, k, *, seed=None, block_rows=TileRows(128), min_score=None))]
#[pyo3(text_signature = "(path, k, *, seed=None, block_rows=128, min_score=None)")]
pub(crate) fn pairwise_top_k_file(
    py: Python<'_>,
    path: &PyAny,
    k: &PyAny,
    seed: Option<&PyAny>,
    block_rows: TileRows,
    min_score: Option<&PyAny>,
) -> PyResult<Vec<Vec<(usize, f64)>>> {
    let k = python_index::nonnegative_size(k, "k")?;
    let seed = python_stats::seed(seed)?;
    let min_score = python_index::minimum_score(min_score)?;
    let path = python_index::snapshot_path(py, path)?;
    py.allow_threads(|| crate::pairwise_top_k_file(path, k, seed, block_rows.0, min_score))
        .map(|rows| rows.into_iter().map(python_index::matches).collect())
        .map_err(tile_error)
}

/// Compute upper-triangle tiles directly from a saved prepared index.
///
/// Each item is (row_offset, column_offset, values), where values is a nested
/// list with at most block_rows rows and columns. Off-diagonal rectangles can
/// be mirrored by transposing them; diagonal tiles are already symmetric.
/// With an explicit seed, assembling the tiles exactly reproduces the ordinary
/// pairwise matrix. distances=True selects score complements and zero diagonals.
///
/// Only two prepared blocks and bounded tile output are retained. Candidate
/// blocks are rescanned for each query block using the same pinned file handle.
/// The source file must remain unchanged. Earlier tiles are provisional until
/// complete validation. Exhaustion validates before returning the final tile.
/// finish() validates unread input without computing the remaining tiles.
/// close() and abandonment do not validate. A normal context exit finishes;
/// an exceptional exit closes. Stage external output until validation succeeds.
/// File I/O and numerical work release the GIL. Serialize one iterator's use;
/// independent instances can run concurrently. No collection length hint exists.
/// start_tile and stop_tile select a half-open range of global tile ordinals.
/// Skipped prefixes are decoded without scoring; the complete source still
/// validates before the last selected tile. Save seed and tile_offset to resume.
#[pyclass(name = "PairwiseFileTiles", module = "fast_vector_similarity")]
pub(crate) struct PyPairwiseFileTiles {
    inner: PairwiseFileTiles,
}

#[pymethods]
impl PyPairwiseFileTiles {
    #[new]
    #[pyo3(signature = (path, *, block_rows=TileRows(128), seed=None, distances=false, start_tile=TileOffset(0), stop_tile=None))]
    #[pyo3(text_signature = "(path, *, block_rows=128, seed=None, distances=False, start_tile=0, stop_tile=None)")]
    fn new(
        py: Python<'_>,
        path: &PyAny,
        block_rows: TileRows,
        seed: Option<&PyAny>,
        distances: bool,
        start_tile: TileOffset,
        stop_tile: Option<&PyAny>,
    ) -> PyResult<Self> {
        let seed = python_stats::seed(seed)?;
        let stop_tile = stop_tile.filter(|value| !value.is_none())
            .map(|value| python_index::nonnegative_u128(value, "stop_tile")).transpose()?;
        if stop_tile.is_some_and(|stop| start_tile.0 > stop) {
            return Err(PyValueError::new_err("start_tile must not exceed stop_tile"));
        }
        let path = python_index::snapshot_path(py, path)?;
        let inner = py.allow_threads(|| match stop_tile {
            Some(stop) => PairwiseFileTiles::open_range(
                path, seed, block_rows.0, distances, start_tile.0..stop,
            ),
            None => PairwiseFileTiles::open_range(
                path, seed, block_rows.0, distances, start_tile.0..,
            ),
        }).map_err(tile_error)?;
        Ok(Self { inner })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(usize, usize, PyObject)>> {
        match py.allow_threads(|| self.inner.next()) {
            None => Ok(None),
            Some(Err(error)) => Err(tile_error(error)),
            Some(Ok((row, column, values))) => {
                Ok(Some((row, column, python_pairwise::into_python(py, values)?)))
            }
        }
    }

    /// Validate all unfinished input, skipping any remaining pair calculations.
    /// Success closes the source and can be repeated. A closed, unvalidated
    /// iterator cannot later claim validation and raises ValueError.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish()).map_err(tile_error)
    }

    /// Release input blocks and the file without scanning unread content.
    fn close(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.close());
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() {
            return Err(PyValueError::new_err("pairwise file iterator is closed"));
        }
        Ok(slf)
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        exc_type: &PyAny,
        _exc_value: &PyAny,
        _traceback: &PyAny,
    ) -> PyResult<bool> {
        if exc_type.is_none() {
            py.allow_threads(|| self.inner.finish()).map_err(tile_error)?;
        } else {
            py.allow_threads(|| self.inner.close());
        }
        Ok(false)
    }

    #[getter]
    fn total_rows(&self) -> usize { self.inner.total_rows() }

    #[getter]
    fn dimensions(&self) -> usize { self.inner.dimensions() }

    #[getter]
    fn similarity_measure(&self) -> &'static str { self.inner.measure().as_str() }

    #[getter]
    fn block_rows(&self) -> usize { self.inner.block_rows() }

    #[getter]
    fn total_tiles(&self) -> u128 { self.inner.total_tiles() }

    #[getter]
    fn tile_offset(&self) -> u128 { self.inner.tile_offset() }

    #[getter]
    fn start_tile(&self) -> u128 { self.inner.start_tile() }

    #[getter]
    fn stop_tile(&self) -> u128 { self.inner.stop_tile() }

    #[getter]
    fn seed(&self) -> u64 { self.inner.seed() }

    #[getter]
    fn distances(&self) -> bool { self.inner.is_distances() }

    #[getter]
    fn closed(&self) -> bool { self.inner.is_closed() }

    #[getter]
    fn validated(&self) -> bool { self.inner.is_validated() }
}

/// Iterate over batches of exact nearest neighbors from a saved prepared index.
///
/// Each item is (first_row, neighbor_lists), with global row IDs in each
/// (neighbor_id, similarity) tuple. Each row searches the full corpus.
/// start_row and stop_row select a half-open range of query row IDs.
/// Every selected row still searches every candidate in the file.
/// Equal scores favor smaller IDs. Self and undefined scores are skipped.
/// min_score is inclusive. An explicit seed reproduces pairwise_top_k.
///
/// Keep the source unchanged and stage output until validation succeeds.
/// A normal context exit validates unread input. An exceptional exit closes.
/// Numerical work and file I/O release the GIL.
#[pyclass(name = "PairwiseFileTopK", module = "fast_vector_similarity")]
pub(crate) struct PyPairwiseFileTopK {
    inner: PairwiseFileTopK,
}

#[pymethods]
impl PyPairwiseFileTopK {
    #[new]
    #[pyo3(signature = (path, k, *, block_rows=TileRows(128), seed=None, min_score=None, start_row=None, stop_row=None))]
    #[pyo3(text_signature = "(path, k, *, block_rows=128, seed=None, min_score=None, start_row=None, stop_row=None)")]
    fn new(
        py: Python<'_>,
        path: &PyAny,
        k: &PyAny,
        block_rows: TileRows,
        seed: Option<&PyAny>,
        min_score: Option<&PyAny>,
        start_row: Option<&PyAny>,
        stop_row: Option<&PyAny>,
    ) -> PyResult<Self> {
        let k = python_index::nonnegative_size(k, "k")?;
        let seed = python_stats::seed(seed)?;
        let min_score = python_index::minimum_score(min_score)?;
        let path = python_index::snapshot_path(py, path)?;
        let start = python_index::optional_index(start_row, "start_row")?.unwrap_or(0);
        let stop = python_index::optional_index(stop_row, "stop_row")?;
        let inner = py.allow_threads(|| match stop {
            Some(stop) => PairwiseFileTopK::open_range(path, k, seed, block_rows.0, min_score, start..stop),
            None => PairwiseFileTopK::open_range(path, k, seed, block_rows.0, min_score, start..),
        }).map_err(tile_error)?;
        Ok(Self { inner })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(usize, Vec<Vec<(usize, f64)>>)>> {
        py.allow_threads(|| self.inner.next().transpose())
            .map(|batch| batch.map(|(offset, rows)| {
                (offset, rows.into_iter().map(python_index::matches).collect())
            }))
            .map_err(tile_error)
    }

    /// Verify unread input and release the file, skipping remaining graph rows.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish()).map_err(tile_error)
    }

    /// Release the file immediately.
    fn close(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.close());
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() {
            return Err(PyValueError::new_err("pairwise file iterator is closed"));
        }
        Ok(slf)
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        exc_type: &PyAny,
        _exc_value: &PyAny,
        _traceback: &PyAny,
    ) -> PyResult<bool> {
        if exc_type.is_none() {
            self.finish(py)?;
        } else {
            self.close(py);
        }
        Ok(false)
    }

    #[getter]
    fn total_rows(&self) -> usize { self.inner.total_rows() }

    #[getter]
    fn dimensions(&self) -> usize { self.inner.dimensions() }

    #[getter]
    fn similarity_measure(&self) -> &'static str { self.inner.measure().as_str() }

    #[getter]
    fn block_rows(&self) -> usize { self.inner.block_rows() }

    #[getter]
    fn k(&self) -> usize { self.inner.k() }

    #[getter]
    fn min_score(&self) -> Option<f64> { self.inner.min_score() }

    #[getter]
    fn seed(&self) -> u64 { self.inner.seed() }

    #[getter]
    fn start_row(&self) -> usize { self.inner.row_start() }

    #[getter]
    fn stop_row(&self) -> usize { self.inner.row_stop() }

    #[getter]
    fn closed(&self) -> bool { self.inner.is_closed() }

    #[getter]
    fn validated(&self) -> bool { self.inner.is_validated() }
}
