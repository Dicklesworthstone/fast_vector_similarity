//! Native reusable medoid models and bounded prediction iterators.

use crate::{
    python_index, python_score_file::score_error, python_stats, MedoidFilePredictions, MedoidModel,
    MedoidPrediction,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

fn prediction(py: Python<'_>, value: MedoidPrediction) -> PyResult<PyObject> {
    let result = PyDict::new(py);
    result.set_item("labels", value.labels)?;
    result.set_item("distances", value.distances)?;
    result.set_item("inertia", value.inertia)?;
    Ok(result.into())
}

/// A fitted set of prepared medoids for repeated prediction on incoming rows.
///
/// Build with a training snapshot, fit["medoids"], and seed=fit["seed"]. The
/// complete source validates during construction, then only the selected
/// representatives and their original IDs are retained. Models are immutable
/// and can be shared across predictions, threads, and saved-file iterators.
///
/// By default, input rows have IDs starting at training_rows, treating them as
/// newly appended data. Pass row_offset=0 to predict the original training
/// rows; explicit offsets assert original identity and matching medoid IDs own
/// themselves with distance zero. For successive batches or incoming shards,
/// pass training_rows plus the number of earlier incoming rows. This keeps
/// randomized pair scores stable when work is split into batches.
///
/// Predictions return labels (cluster slots indexing medoids), distances, and
/// their sum as inertia. Ties favor the lowest original medoid ID. Distinct
/// queries require finite distances to every representative. Numerical work,
/// file reads, validation and persistence release the GIL.
#[pyclass(name = "MedoidModel", module = "fast_vector_similarity", frozen)]
pub(crate) struct PyMedoidModel {
    inner: MedoidModel,
}

#[pymethods]
impl PyMedoidModel {
    #[new]
    #[pyo3(signature = (training_path, medoids, *, seed=None, block_rows=None))]
    fn new(
        py: Python<'_>,
        training_path: &PyAny,
        medoids: &PyAny,
        seed: Option<&PyAny>,
        block_rows: Option<&PyAny>,
    ) -> PyResult<Self> {
        let ids = python_index::row_indices(medoids, "medoids")?;
        let seed = python_stats::seed(seed)?;
        let rows = crate::python_score_file::block_rows(block_rows, "block_rows")?;
        let path = python_index::snapshot_path(py, training_path)?;
        py.allow_threads(|| MedoidModel::from_file(path, &ids, seed, rows))
            .map(|inner| Self { inner })
            .map_err(score_error)
    }

    /// Extract a fitted model from a fully validated training snapshot.
    #[staticmethod]
    #[pyo3(signature = (training_path, medoids, *, seed=None, block_rows=None))]
    fn from_file(
        py: Python<'_>,
        training_path: &PyAny,
        medoids: &PyAny,
        seed: Option<&PyAny>,
        block_rows: Option<&PyAny>,
    ) -> PyResult<Self> {
        Self::new(py, training_path, medoids, seed, block_rows)
    }

    /// Prepare raw rows once and return labels, distances, and inertia.
    /// Empty matrices retain their declared dimensions; input data must be real
    /// and finite, consistent with the other native index APIs.
    #[pyo3(signature = (queries, *, row_offset=None))]
    fn predict(
        &self,
        py: Python<'_>,
        queries: &PyAny,
        row_offset: Option<&PyAny>,
    ) -> PyResult<PyObject> {
        let offset = python_index::optional_index(row_offset, "row_offset")?;
        let rows = python_index::matrix(py, queries, "queries", Some(self.inner.dimensions()))?;
        let result = py
            .allow_threads(|| self.inner.predict(rows, offset))
            .map_err(score_error)?;
        prediction(py, result)
    }

    /// Reuse a SimilarityIndex or CosineIndex without preparing its rows again.
    /// The measure and dimensions must match even for an empty query index.
    #[pyo3(signature = (query_index, *, row_offset=None))]
    fn predict_index(
        &self,
        py: Python<'_>,
        query_index: &PyAny,
        row_offset: Option<&PyAny>,
    ) -> PyResult<PyObject> {
        let queries = python_index::prepared_index(query_index)?;
        let offset = python_index::optional_index(row_offset, "row_offset")?;
        let result = py
            .allow_threads(|| self.inner.predict_index(queries, offset))
            .map_err(score_error)?;
        prediction(py, result)
    }

    /// Stream (local_file_row_offset, prediction_dict) in bounded batches.
    /// The iterator keeps its own shared model and remains usable if this
    /// Python model is released. The default block size is 128.
    #[pyo3(signature = (query_path, *, row_offset=None, block_rows=None))]
    fn predict_file(
        &self,
        py: Python<'_>,
        query_path: &PyAny,
        row_offset: Option<&PyAny>,
        block_rows: Option<&PyAny>,
    ) -> PyResult<PyMedoidFilePredictions> {
        let offset = python_index::optional_index(row_offset, "row_offset")?;
        let rows = crate::python_score_file::block_rows(block_rows, "block_rows")?;
        let path = python_index::snapshot_path(py, query_path)?;
        py.allow_threads(|| self.inner.predict_file(path, offset, rows))
            .map(|inner| PyMedoidFilePredictions { inner })
            .map_err(score_error)
    }

    /// Atomically save only this model's representatives and identity metadata.
    fn save(&self, py: Python<'_>, path: &PyAny) -> PyResult<()> {
        let path = python_index::snapshot_path(py, path)?;
        py.allow_threads(|| self.inner.save(path))
            .map_err(score_error)
    }

    /// Restore a complete validated model without reopening its training file.
    #[staticmethod]
    fn load(py: Python<'_>, path: &PyAny) -> PyResult<Self> {
        let path = python_index::snapshot_path(py, path)?;
        py.allow_threads(|| MedoidModel::load(path))
            .map(|inner| Self { inner })
            .map_err(score_error)
    }

    /// Export a versioned model with prepared rows, original IDs, and seed.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<&'py PyBytes> {
        let bytes = py
            .allow_threads(|| self.inner.to_bytes())
            .map_err(score_error)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Restore exactly one complete model from immutable bytes.
    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &PyBytes) -> PyResult<Self> {
        let bytes = data.as_bytes();
        py.allow_threads(|| MedoidModel::from_bytes(bytes))
            .map(|inner| Self { inner })
            .map_err(score_error)
    }

    fn __len__(&self) -> usize {
        self.inner.medoids().len()
    }

    #[getter]
    fn medoids(&self) -> Vec<usize> {
        self.inner.medoids().to_vec()
    }

    #[getter]
    fn training_rows(&self) -> usize {
        self.inner.training_rows()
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
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    fn __repr__(&self) -> String {
        format!(
            "MedoidModel(medoids={}, training_rows={}, dimensions={}, similarity_measure='{}')",
            self.inner.medoids().len(),
            self.inner.training_rows(),
            self.inner.dimensions(),
            self.inner.measure(),
        )
    }
}

/// Bounded predictions from one saved prepared corpus.
///
/// Each item is (local_file_row_offset, {labels, distances, inertia}). Labels
/// index the model's medoids. Metric row IDs start at row_offset and advance
/// across batches. The source handle stays pinned across pathname replacement.
/// Earlier batches are provisional until exhaustion or finish() validates the
/// full snapshot; the last batch is withheld on checksum or EOF failure.
/// finish() skips omitted prediction work while validating the remaining rows.
/// Normal context exit finishes; an exceptional exit only closes. Closing or
/// abandoning an iterator does not claim validation. Returned batches own their
/// values and remain usable after the iterator and model are released.
#[pyclass(name = "MedoidFilePredictions", module = "fast_vector_similarity")]
pub(crate) struct PyMedoidFilePredictions {
    inner: MedoidFilePredictions,
}

#[pymethods]
impl PyMedoidFilePredictions {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(usize, PyObject)>> {
        let next = py
            .allow_threads(|| self.inner.next().transpose())
            .map_err(score_error)?;
        next.map(|(offset, result)| prediction(py, result).map(|result| (offset, result)))
            .transpose()
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish())
            .map_err(score_error)
    }

    fn close(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.close());
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() {
            return Err(PyValueError::new_err(
                "medoid prediction iterator is closed",
            ));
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
    fn total_rows(&self) -> usize {
        self.inner.total_rows()
    }

    #[getter]
    fn rows_read(&self) -> usize {
        self.inner.rows_read()
    }

    #[getter]
    fn row_offset(&self) -> usize {
        self.inner.row_offset()
    }

    #[getter]
    fn block_rows(&self) -> usize {
        self.inner.block_rows()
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
    fn validated(&self) -> bool {
        self.inner.is_validated()
    }
}
