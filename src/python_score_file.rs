//! Rectangular score tiles from independent query and candidate snapshots.

use crate::{python_index, python_pairwise, python_pairwise_file, python_stats, ScoreFileTiles};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn block_rows(value: Option<&PyAny>, name: &str) -> PyResult<usize> {
    value.map_or(Ok(128), |value| python_index::nonnegative_size(value, name))
}

/// Iterate over (query_offset, candidate_offset, scores) for two saved indexes.
///
/// Each row of scores belongs to a query and each column to a candidate. With
/// an explicit seed, results match candidate_index.scores_index(query_index).
/// The stored measures and dimensions must agree. Both block sizes default to
/// 128. Undefined scores remain NaN. If either index is empty no tiles are
/// emitted, and exhaustion still verifies both snapshots.
///
/// Keep the files unchanged until validation finishes. Earlier tiles are
/// provisional. finish() and normal context exit validate unread input while
/// skipping remaining score calculations. close() releases both files.
/// File I/O and numerical work release the GIL.
#[pyclass(name = "ScoreFileTiles", module = "fast_vector_similarity")]
pub(crate) struct PyScoreFileTiles {
    inner: ScoreFileTiles,
}

#[pymethods]
impl PyScoreFileTiles {
    #[new]
    #[pyo3(signature = (query_path, candidate_path, *, seed=None, query_block_rows=None, candidate_block_rows=None))]
    fn new(
        py: Python<'_>,
        query_path: &PyAny,
        candidate_path: &PyAny,
        seed: Option<&PyAny>,
        query_block_rows: Option<&PyAny>,
        candidate_block_rows: Option<&PyAny>,
    ) -> PyResult<Self> {
        let query_rows = block_rows(query_block_rows, "query_block_rows")?;
        let candidate_rows = block_rows(candidate_block_rows, "candidate_block_rows")?;
        let seed = python_stats::seed(seed)?;
        let query_path = python_index::snapshot_path(py, query_path)?;
        let candidate_path = python_index::snapshot_path(py, candidate_path)?;
        let inner = py.allow_threads(|| {
            ScoreFileTiles::open(query_path, candidate_path, seed, query_rows, candidate_rows)
        }).map_err(python_pairwise_file::tile_error)?;
        Ok(Self { inner })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(usize, usize, PyObject)>> {
        match py.allow_threads(|| self.inner.next().transpose()).map_err(python_pairwise_file::tile_error)? {
            Some((row, column, values)) => Ok(Some((row, column, python_pairwise::into_python(py, values)?))),
            None => Ok(None),
        }
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish()).map_err(python_pairwise_file::tile_error)
    }

    fn close(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.close());
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() {
            return Err(PyValueError::new_err("score file iterator is closed"));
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
        if exc_type.is_none() { self.finish(py)?; } else { self.close(py); }
        Ok(false)
    }

    #[getter]
    fn query_rows(&self) -> usize { self.inner.query_rows() }

    #[getter]
    fn candidate_rows(&self) -> usize { self.inner.candidate_rows() }

    #[getter]
    fn dimensions(&self) -> usize { self.inner.dimensions() }

    #[getter]
    fn similarity_measure(&self) -> &'static str { self.inner.measure().as_str() }

    #[getter]
    fn query_block_rows(&self) -> usize { self.inner.query_block_rows() }

    #[getter]
    fn candidate_block_rows(&self) -> usize { self.inner.candidate_block_rows() }

    #[getter]
    fn closed(&self) -> bool { self.inner.is_closed() }

    #[getter]
    fn validated(&self) -> bool { self.inner.is_validated() }
}
