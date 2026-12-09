//! Native Python construction of prepared snapshots from bounded input blocks.

use crate::{python_index, SimilarityIndexWriter, SimilarityMeasure};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::io;

fn writer_error(error: io::Error) -> PyErr {
    if error.kind() == io::ErrorKind::InvalidInput {
        PyValueError::new_err(error.to_string())
    } else {
        python_index::snapshot_error(error)
    }
}

fn require_open(writer: &SimilarityIndexWriter) -> PyResult<()> {
    if writer.is_closed() {
        Err(PyValueError::new_err("index writer is closed"))
    } else {
        Ok(())
    }
}

/// Build one prepared index file from successive bounded blocks.
///
/// The measure and dimension are fixed at construction. add_block prepares
/// only the supplied rows; add_index writes an existing prepared representation
/// directly. No complete corpus or previous block is retained. An existing
/// destination is unchanged until finish successfully publishes the snapshot.
/// A normal context-manager exit finishes; an exceptional exit aborts.
/// Abandoning an unfinished writer removes its temporary file.
///
/// Python inputs are validated and owned before preparation. Preparation and
/// file I/O release the GIL. Serialize operations on one writer; independent
/// writers may execute concurrently. The output uses the ordinary snapshot
/// format accepted by SimilarityIndex.load and StreamingTopK.add_file.
#[pyclass(name = "SimilarityIndexWriter", module = "fast_vector_similarity")]
pub(crate) struct PySimilarityIndexWriter {
    inner: SimilarityIndexWriter,
}

#[pymethods]
impl PySimilarityIndexWriter {
    #[new]
    #[pyo3(signature = (path, dimensions, similarity_measure = "cosine_similarity"))]
    fn new(
        py: Python<'_>,
        path: &PyAny,
        dimensions: &PyAny,
        similarity_measure: &str,
    ) -> PyResult<Self> {
        let dimensions = python_index::nonnegative_size(dimensions, "dimensions")?;
        let measure = similarity_measure
            .parse::<SimilarityMeasure>()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let path = python_index::snapshot_path(py, path)?;
        let inner = py
            .allow_threads(|| SimilarityIndexWriter::create(path, dimensions, measure))
            .map_err(writer_error)?;
        Ok(Self { inner })
    }

    /// Prepare and append one finite matrix of rows to the pending snapshot.
    ///
    /// Row order is preserved across blocks, including undefined statistics.
    /// Invalid input or schema leaves the writer usable and its row count
    /// unchanged. An I/O failure closes the writer without publishing it.
    fn add_block(&mut self, py: Python<'_>, candidates: &PyAny) -> PyResult<()> {
        require_open(&self.inner)?;
        let candidates = python_index::matrix(
            py, candidates, "candidates", Some(self.inner.dimensions()),
        )?;
        py.allow_threads(|| self.inner.add_block(candidates))
            .map_err(writer_error)
    }

    /// Append a matching immutable SimilarityIndex or CosineIndex directly.
    ///
    /// Cached preparation is written without copying or reconstructing the
    /// corpus. The source index is borrowed only for this call.
    fn add_index(&mut self, py: Python<'_>, index: &PyAny) -> PyResult<()> {
        require_open(&self.inner)?;
        let index = python_index::prepared_index(index)?;
        py.allow_threads(|| self.inner.add_index(index))
            .map_err(writer_error)
    }

    /// Append one complete saved shard. A malformed shard consumes no rows
    /// and may be retried without replaying previously accepted inputs.
    #[pyo3(signature = (path, chunk_rows=None))]
    fn add_file(&mut self, py: Python<'_>, path: &PyAny, chunk_rows: Option<&PyAny>) -> PyResult<()> {
        require_open(&self.inner)?;
        let chunk_rows = python_index::optional_index(chunk_rows, "chunk_rows")?.unwrap_or(4096);
        let path = python_index::snapshot_path(py, path)?;
        py.allow_threads(|| self.inner.add_file(path, chunk_rows)).map_err(writer_error)
    }

    /// Append a saved shard with replacements and removals at its original IDs.
    /// replacements may be a prepared index or a finite matrix. IDs are local
    /// to this input file even when earlier blocks have already been appended.
    #[pyo3(signature = (path, *, replacement_ids=None, replacements=None, remove_ids=None, chunk_rows=None))]
    fn add_file_edited(
        &mut self,
        py: Python<'_>,
        path: &PyAny,
        replacement_ids: Option<&PyAny>,
        replacements: Option<&PyAny>,
        remove_ids: Option<&PyAny>,
        chunk_rows: Option<&PyAny>,
    ) -> PyResult<()> {
        require_open(&self.inner)?;
        let path = python_index::snapshot_path(py, path)?;
        let chunk_rows = python_index::optional_index(chunk_rows, "chunk_rows")?.unwrap_or(4096);
        let replacement_ids = replacement_ids
            .map(|ids| python_index::row_indices(ids, "replacement_ids"))
            .transpose()?.unwrap_or_default();
        let remove_ids = remove_ids
            .map(|ids| python_index::row_indices(ids, "remove_ids"))
            .transpose()?.unwrap_or_default();
        let prepared;
        let replacements = match replacements {
            None => None,
            Some(value) => match python_index::prepared_index(value) {
                Ok(index) => Some(index),
                Err(_) => {
                    let raw = python_index::matrix(py, value, "replacements", Some(self.inner.dimensions()))?;
                    if raw.nrows() != replacement_ids.len() {
                        return Err(PyValueError::new_err("replacement_ids must contain one ID per replacement row"));
                    }
                    let measure = self.inner.measure();
                    prepared = py.allow_threads(|| crate::SimilarityIndex::new(raw, measure));
                    Some(&prepared)
                }
            },
        };
        py.allow_threads(|| self.inner.add_file_edited(
            path, chunk_rows, &replacement_ids, replacements, &remove_ids,
        )).map_err(writer_error)
    }

    /// Finalize counts and checksum, sync, and atomically publish the file.
    ///
    /// Finalization makes a bounded sequential pass over the temporary file;
    /// it never loads the complete corpus. Success closes the writer and is
    /// idempotent. Finishing an aborted or failed writer raises ValueError.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish()).map_err(writer_error)
    }

    /// Close and discard unfinished output, preserving any destination file.
    ///
    /// Repeated aborts are harmless. Aborting after a successful finish does
    /// not remove the published file.
    fn abort(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.abort()).map_err(writer_error)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        require_open(&slf.inner)?;
        Ok(slf)
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        exc_type: &PyAny,
        _exc_value: &PyAny,
        _traceback: &PyAny,
    ) -> PyResult<bool> {
        if !self.inner.is_closed() {
            if exc_type.is_none() {
                py.allow_threads(|| self.inner.finish()).map_err(writer_error)?;
            } else {
                py.allow_threads(|| self.inner.abort()).map_err(writer_error)?;
            }
        }
        Ok(false)
    }

    #[getter]
    fn rows_written(&self) -> usize {
        self.inner.rows_written()
    }

    #[getter]
    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    #[getter]
    fn similarity_measure(&self) -> &'static str {
        self.inner.measure().as_str()
    }

    #[getter]
    fn closed(&self) -> bool {
        self.inner.is_closed()
    }

    #[getter]
    fn finished(&self) -> bool {
        self.inner.is_finished()
    }
}

