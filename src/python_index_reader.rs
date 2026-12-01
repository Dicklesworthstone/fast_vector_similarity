//! Native Python iteration over bounded prepared snapshot chunks.

use crate::python_index::{self, PySimilarityIndex};
use crate::SimilarityIndexReader;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::fs::File;
use std::io;

fn reader_error(error: io::Error) -> PyErr {
    if error.kind() == io::ErrorKind::InvalidInput {
        PyValueError::new_err(error.to_string())
    } else {
        python_index::snapshot_error(error)
    }
}

/// Iterate over a saved prepared index as (original_row_offset, index) pairs.
///
/// Returned indexes own their cached representations and remain usable after
/// this reader closes. The reader retains no earlier chunks. File I/O and
/// numerical preparation release the GIL. Serialize operations on one reader;
/// independent readers may be used concurrently.
///
/// Earlier chunks are provisional until complete validation. The final chunk
/// is withheld until checksum and exact EOF validation succeed. Exhaustion or
/// finish validates the entire source; close or abandonment does not. A normal
/// context-manager exit finishes, while an exceptional exit only closes. For
/// atomic output, keep its writer outside this reader's context so validation
/// finishes before the writer publishes. No collection length hint is exposed.
#[pyclass(name = "SimilarityIndexReader", module = "fast_vector_similarity")]
pub(crate) struct PySimilarityIndexReader {
    inner: SimilarityIndexReader<File>,
}

#[pymethods]
impl PySimilarityIndexReader {
    #[new]
    #[pyo3(signature = (path, chunk_rows=None))]
    fn new(py: Python<'_>, path: &PyAny, chunk_rows: Option<&PyAny>) -> PyResult<Self> {
        let chunk_rows = python_index::optional_index(chunk_rows, "chunk_rows")?.unwrap_or(4096);
        if chunk_rows == 0 { return Err(PyValueError::new_err("chunk_rows must be positive")); }
        let path = python_index::snapshot_path(py, path)?;
        let inner = py.allow_threads(|| SimilarityIndexReader::open(path, chunk_rows))
            .map_err(reader_error)?;
        Ok(Self { inner })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(usize, PySimilarityIndex)>> {
        py.allow_threads(|| self.inner.next())
            .map(|result| result.map(|(offset, index)| (offset, PySimilarityIndex::from_inner(index)))
                .map_err(reader_error))
            .transpose()
    }

    /// Drain unread rows with bounded memory and verify the complete file.
    /// Success closes the reader and can be repeated. A reader closed early or
    /// by a prior error cannot later claim validation and raises ValueError.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish()).map_err(reader_error)
    }

    /// Close without reading or validating any remaining content.
    fn close(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.close());
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() {
            return Err(PyValueError::new_err("index reader is closed"));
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
            py.allow_threads(|| self.inner.finish()).map_err(reader_error)?;
        } else {
            py.allow_threads(|| self.inner.close());
        }
        Ok(false)
    }

    #[getter]
    fn total_rows(&self) -> usize { self.inner.total_rows() }

    #[getter]
    fn rows_read(&self) -> usize { self.inner.rows_read() }

    #[getter]
    fn dimensions(&self) -> usize { self.inner.dimensions() }

    #[getter]
    fn similarity_measure(&self) -> &'static str { self.inner.measure().as_str() }

    #[getter]
    fn chunk_rows(&self) -> usize { self.inner.chunk_rows() }

    #[getter]
    fn closed(&self) -> bool { self.inner.is_closed() }

    #[getter]
    fn validated(&self) -> bool { self.inner.is_validated() }
}
