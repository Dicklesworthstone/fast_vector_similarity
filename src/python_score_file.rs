//! Native rectangular score tiles between two saved prepared corpora.

use crate::{python_index, python_pairwise, python_stats, ScoreFileTiles};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::io;

pub(crate) fn score_error(error: io::Error) -> PyErr {
    if error.kind() == io::ErrorKind::InvalidInput {
        PyValueError::new_err(error.to_string())
    } else {
        python_index::snapshot_error(error)
    }
}

pub(crate) fn block_rows(value: Option<&PyAny>, name: &str) -> PyResult<usize> {
    let rows = value.map_or(Ok(128), |value| python_index::nonnegative_size(value, name))?;
    if rows == 0 {
        return Err(PyValueError::new_err("block row counts must be positive"));
    }
    Ok(rows)
}

/// Stream the full query-by-candidate score matrix between two saved indexes.
///
/// Yields (query_offset, candidate_offset, values), where values is a nested
/// list bounded by query_block_rows and candidate_block_rows. Each matrix cell
/// is returned once; no symmetry or special diagonal is imposed. An explicit
/// seed reproduces candidate_index.scores_index(query_index, seed=seed), using
/// original global candidate IDs even across block boundaries. An omitted seed
/// is chosen once and exposed through seed for replay. Undefined scores are NaN.
/// Both block sizes default to 128, including when explicitly set to None.
///
/// Both source handles stay pinned; their measures and dimensions must agree.
/// Query preparation is reused across candidate blocks. Working storage holds
/// bounded query/candidate preparation and one tile, plus metric scratch space.
/// Earlier tiles are provisional until validation of both inputs completes.
/// The final tile is withheld until checksum and exact EOF validation succeed.
/// finish validates unread input while skipping omitted calculations; close or
/// abandonment does not validate. Normal context exit finishes, exceptional
/// exit closes. Stage external output until successful complete validation.
/// File I/O, preparation, and scoring release the GIL.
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
        if query_rows.checked_mul(candidate_rows)
            .is_none_or(|count| count > isize::MAX as usize / 8)
        {
            return Err(PyValueError::new_err("block sizes exceed addressable score tile size"));
        }
        let seed = python_stats::seed(seed)?;
        let query_path = python_index::snapshot_path(py, query_path)?;
        let candidate_path = python_index::snapshot_path(py, candidate_path)?;
        let inner = py.allow_threads(|| ScoreFileTiles::open(
            query_path, candidate_path, seed, query_rows, candidate_rows,
        )).map_err(score_error)?;
        Ok(Self { inner })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(usize, usize, PyObject)>> {
        match py.allow_threads(|| self.inner.next()) {
            None => Ok(None),
            Some(Err(error)) => Err(score_error(error)),
            Some(Ok((query, candidate, values))) => {
                Ok(Some((query, candidate, python_pairwise::into_python(py, values)?)))
            }
        }
    }

    /// Validate unfinished input without calculating the remaining score tiles.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish()).map_err(score_error)
    }

    /// Release both input handles without claiming validation of unread data.
    fn close(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.close());
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() { return Err(PyValueError::new_err("score file iterator is closed")); }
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
            py.allow_threads(|| self.inner.finish()).map_err(score_error)?;
        } else {
            py.allow_threads(|| self.inner.close());
        }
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
    fn seed(&self) -> u64 { self.inner.seed() }

    #[getter]
    fn closed(&self) -> bool { self.inner.is_closed() }

    #[getter]
    fn validated(&self) -> bool { self.inner.is_validated() }
}
