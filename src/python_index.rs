//! Native Python access to reusable corpora and exact filtered search.

use crate::{
    CandidateSelection, CosineIndex, IndexEditError, SearchOptions, SimilarityIndex, SimilarityMatch,
    SimilarityMeasure,
};
use crate::python_pairwise::{self, ChunkSize, PyPairwiseChunks};
use ndarray::{Array1, Array2};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyComplex, PyFloat, PyLong};
use std::io;
use std::path::PathBuf;

fn edit_error(error: IndexEditError) -> PyErr {
    match error {
        IndexEditError::Capacity => pyo3::exceptions::PyMemoryError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}

pub(crate) fn snapshot_error(error: io::Error) -> PyErr {
    match error.kind() {
        io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof => {
            PyValueError::new_err(error.to_string())
        }
        io::ErrorKind::OutOfMemory => pyo3::exceptions::PyMemoryError::new_err(error.to_string()),
        _ => error.into(),
    }
}

pub(crate) fn snapshot_path(py: Python<'_>, path: &PyAny) -> PyResult<PathBuf> {
    // PyO3 0.19 handles pathlib.Path but not arbitrary os.PathLike objects.
    // fsdecode resolves that protocol and bytes with the filesystem encoding,
    // including surrogate escapes, before releasing the GIL.
    py.import("os")?.call_method1("fsdecode", (path,))?.extract()
}

// NumPy complex scalars permit float conversion by discarding the imaginary
// component, and NumPy booleans are not instances of Python's bool type.
// Validate their type before conversion, including inside object arrays or
// ordinary lists. Reading dtype metadata does not require importing NumPy.
fn real_numeric_type(value: &PyAny, name: &str) -> PyResult<()> {
    let invalid = || {
        PyValueError::new_err(format!(
            "{name} must contain real numeric values, not boolean or complex values",
        ))
    };
    if value.is_instance_of::<PyBool>() || value.is_instance_of::<PyComplex>() {
        return Err(invalid());
    }
    if value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyLong>() {
        return Ok(());
    }
    match value
        .getattr("dtype")
        .and_then(|dtype| dtype.getattr("kind"))
    {
        Ok(kind) => {
            let kind: &str = kind.extract().map_err(|_| invalid())?;
            // Object arrays are checked element by element by the fallback.
            if matches!(kind, "f" | "i" | "u" | "O") {
                Ok(())
            } else {
                Err(invalid())
            }
        }
        Err(error) if error.is_instance_of::<PyAttributeError>(value.py()) => Ok(()),
        Err(error) => Err(error),
    }
}

// PyBuffer::to_vec copies bytes without converting endianness. Check this
// explicitly as well as PyO3's element-format check before interpreting them.
fn native_format(format: &[u8]) -> bool {
    match format.first() {
        Some(b'>') | Some(b'!') => cfg!(target_endian = "big"),
        Some(b'<') => cfg!(target_endian = "little"),
        _ => true,
    }
}

fn check_rank(shape: &[usize], rank: usize, name: &str) -> PyResult<()> {
    if shape.len() != rank {
        return Err(PyValueError::new_err(format!(
            "{name} must have {rank} dimensions; got {}",
            shape.len(),
        )));
    }
    Ok(())
}

// Copy Python-owned memory while holding the GIL, then release the exporter.
// Computation never reads borrowed Python storage while the GIL is released.
// to_vec follows logical C order for Fortran, reversed, and strided buffers.
fn float_buffer(
    py: Python<'_>,
    value: &PyAny,
    rank: usize,
    name: &str,
) -> PyResult<Option<(Vec<usize>, Vec<f64>)>> {
    if let Ok(buffer) = PyBuffer::<f64>::get(value) {
        check_rank(buffer.shape(), rank, name)?;
        if native_format(buffer.format().to_bytes()) {
            return Ok(Some((buffer.shape().to_vec(), buffer.to_vec(py)?)));
        }
    }
    if let Ok(buffer) = PyBuffer::<f32>::get(value) {
        check_rank(buffer.shape(), rank, name)?;
        if native_format(buffer.format().to_bytes()) {
            let values = buffer.to_vec(py)?.into_iter().map(f64::from).collect();
            return Ok(Some((buffer.shape().to_vec(), values)));
        }
    }
    // This also handles nonnative-endian NumPy arrays through numeric scalar
    // conversion, rather than ever interpreting their raw bytes as native data.
    Ok(None)
}

// Array exporters can carry dimensions even when they contain no values. Keep
// that schema for the scalar-conversion fallback too (for example >f8 arrays).
fn input_shape(value: &PyAny, name: &str) -> PyResult<Option<Vec<usize>>> {
    match value.getattr("shape") {
        Ok(shape) => {
            let shape: Vec<usize> = shape
                .extract()
                .map_err(|_| PyValueError::new_err(format!("{name} has an invalid array shape")))?;
            Ok(Some(shape))
        }
        Err(error) if error.is_instance_of::<PyAttributeError>(value.py()) => Ok(None),
        Err(error) => Err(error),
    }
}

fn array_shape(value: &PyAny, rank: usize, name: &str) -> PyResult<Option<Vec<usize>>> {
    let shape = input_shape(value, name)?;
    if let Some(shape) = &shape {
        check_rank(shape, rank, name)?;
    }
    Ok(shape)
}

fn finite_values(values: &[f64], name: &str) -> PyResult<()> {
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "{name} contains a non-finite number at flattened index {index}",
        )));
    }
    Ok(())
}

pub(crate) fn vector(py: Python<'_>, value: &PyAny, name: &str) -> PyResult<Array1<f64>> {
    real_numeric_type(value, name)?;
    if let Some((_, values)) = float_buffer(py, value, 1, name)? {
        finite_values(&values, name)?;
        return Ok(Array1::from(values));
    }
    let shape = array_shape(value, 1, name)?;
    let items: Vec<&PyAny> = value.extract().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a sequence of finite numbers"))
    })?;
    let values: PyResult<Vec<f64>> = items
        .into_iter()
        .enumerate()
        .map(|(index, item)| {
            real_numeric_type(item, name)?;
            if let Ok(number) = item.extract::<f64>() {
                if number.is_finite() {
                    return Ok(number);
                }
            }
            Err(PyValueError::new_err(format!(
                "{name}[{index}] must be a finite number",
            )))
        })
        .collect();
    let values = values?;
    if let Some(shape) = shape {
        check_dimensions(values.len(), shape[0], name)?;
    }
    Ok(Array1::from(values))
}

fn check_dimensions(actual: usize, expected: usize, name: &str) -> PyResult<()> {
    if actual != expected {
        return Err(PyValueError::new_err(format!(
            "{name} has {actual} coordinates; expected {expected}",
        )));
    }
    Ok(())
}

pub(crate) fn matrix(
    py: Python<'_>,
    value: &PyAny,
    name: &str,
    dimensions: Option<usize>,
) -> PyResult<Array2<f64>> {
    real_numeric_type(value, name)?;
    if let Some((shape, values)) = float_buffer(py, value, 2, name)? {
        if let Some(expected) = dimensions {
            check_dimensions(shape[1], expected, name)?;
        }
        finite_values(&values, name)?;
        return Array2::from_shape_vec((shape[0], shape[1]), values)
            .map_err(|error| PyValueError::new_err(format!("Invalid {name} matrix: {error}")));
    }
    let shape = array_shape(value, 2, name)?;
    if let (Some(shape), Some(expected)) = (&shape, dimensions) {
        check_dimensions(shape[1], expected, name)?;
    }
    let rows: Vec<&PyAny> = value.extract().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a sequence of finite-number rows"))
    })?;
    let row_count = rows.len();
    if let Some(shape) = &shape {
        check_dimensions(row_count, shape[0], name)?;
    }
    let mut dimensions = dimensions.or_else(|| shape.as_ref().map(|shape| shape[1]));
    let mut values = Vec::new();
    for (index, row) in rows.into_iter().enumerate() {
        let row_name = format!("{name}[{index}]");
        let row = vector(py, row, &row_name)?;
        let expected = *dimensions.get_or_insert(row.len());
        check_dimensions(row.len(), expected, &row_name)?;
        values.extend(row);
    }
    Array2::from_shape_vec((row_count, dimensions.unwrap_or(0)), values)
        .map_err(|error| PyValueError::new_err(format!("Invalid {name} matrix: {error}")))
}

fn optional_scores(scores: Vec<f64>) -> Vec<Option<f64>> {
    scores
        .into_iter()
        .map(|score| score.is_finite().then_some(score))
        .collect()
}

pub(crate) fn matches(matches: Vec<SimilarityMatch>) -> Vec<(usize, f64)> {
    matches
        .into_iter()
        .map(|entry| (entry.index, entry.score))
        .collect()
}

/// An immutable set of eligible original corpus rows, validated once for reuse.
/// Duplicate indices are removed and the remaining indices are sorted. This
/// stores row identifiers only; it neither copies nor changes a corpus.
#[pyclass(name = "CandidateSelection", module = "fast_vector_similarity", frozen)]
pub(crate) struct PyCandidateSelection {
    inner: CandidateSelection,
}

impl PyCandidateSelection {
    pub(crate) fn from_inner(inner: CandidateSelection) -> Self { Self { inner } }
}

#[pymethods]
impl PyCandidateSelection {
    #[new]
    #[pyo3(signature = (indices, *, corpus_size))]
    fn new(indices: &PyAny, corpus_size: &PyAny) -> PyResult<Self> {
        let corpus_size = nonnegative_size(corpus_size, "corpus_size")?;
        let indices = row_indices(indices, "indices")?;
        let inner = CandidateSelection::new(corpus_size, indices)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn corpus_size(&self) -> usize {
        self.inner.corpus_len()
    }

    #[getter]
    fn indices(&self) -> Vec<usize> {
        self.inner.indices().to_vec()
    }

    fn __repr__(&self) -> String {
        format!(
            "CandidateSelection(rows={}, corpus_size={})",
            self.inner.len(),
            self.inner.corpus_len(),
        )
    }
}

pub(crate) enum CandidateFilter<'py> {
    Owned(CandidateSelection),
    Borrowed(PyRef<'py, PyCandidateSelection>),
}

impl CandidateFilter<'_> {
    pub(crate) fn selection(&self) -> &CandidateSelection {
        match self {
            Self::Owned(selection) => selection,
            Self::Borrowed(selection) => &selection.inner,
        }
    }
}

pub(crate) fn row_indices(value: &PyAny, name: &str) -> PyResult<Vec<usize>> {
    array_shape(value, 1, name)?;
    let items: Vec<&PyAny> = value.extract().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a sequence of non-negative integers"))
    })?;
    items
        .into_iter()
        .enumerate()
        .map(|(index, item)| nonnegative_size(item, &format!("{name}[{index}]")))
        .collect()
}

pub(crate) fn candidate_filter(
    value: Option<&PyAny>,
    corpus_size: usize,
) -> PyResult<Option<CandidateFilter<'_>>> {
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok(None);
    };
    if value.is_instance_of::<PyCandidateSelection>() {
        return Ok(Some(CandidateFilter::Borrowed(value.extract()?)));
    }
    let indices = row_indices(value, "candidate_indices")?;
    let selection = CandidateSelection::new(corpus_size, indices)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(Some(CandidateFilter::Owned(selection)))
}

pub(crate) fn optional_index(value: Option<&PyAny>, name: &str) -> PyResult<Option<usize>> {
    value
        .filter(|value| !value.is_none())
        .map(|value| nonnegative_size(value, name))
        .transpose()
}

pub(crate) fn excluded_indices(value: Option<&PyAny>) -> PyResult<Option<Vec<Option<usize>>>> {
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok(None);
    };
    array_shape(value, 1, "exclude_indices")?;
    let items: Vec<&PyAny> = value.extract().map_err(|_| {
        PyValueError::new_err("exclude_indices must be a sequence of row indices or None")
    })?;
    items
        .into_iter()
        .enumerate()
        .map(|(index, item)| optional_index(Some(item), &format!("exclude_indices[{index}]")))
        .collect::<PyResult<Vec<_>>>()
        .map(Some)
}

pub(crate) fn minimum_score(value: Option<&PyAny>) -> PyResult<Option<f64>> {
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok(None);
    };
    real_numeric_type(value, "min_score")?;
    value
        .extract::<f64>()
        .ok()
        .filter(|score| score.is_finite())
        .map(Some)
        .ok_or_else(|| PyValueError::new_err("min_score must be a finite real number"))
}

#[derive(Clone, Copy)]
enum BatchQueries<'a> {
    Raw(&'a Array2<f64>),
    Prepared(&'a SimilarityIndex),
}

pub(crate) enum BatchOptions<'a> {
    Shared(SearchOptions<'a>),
    PerQuery(&'a [SearchOptions<'a>]),
}

// Keep Python selection owners alive across the GIL-free search. Both in-memory
// and streaming queries use the same strict shape, ID and threshold conversion.
pub(crate) fn with_batch_options<T: Send>(
    py: Python<'_>,
    corpus_len: usize,
    expected: usize,
    candidate_indices: Option<&PyAny>,
    candidate_indices_by_query: Option<&PyAny>,
    exclude_index: Option<&PyAny>,
    exclude_indices: Option<&PyAny>,
    min_score: Option<&PyAny>,
    apply: impl FnOnce(BatchOptions<'_>, Option<&[Option<usize>]>) -> T + Send,
) -> PyResult<T> {
    let exclude_index = optional_index(exclude_index, "exclude_index")?;
    let exclusions = excluded_indices(exclude_indices)?;
    let excluded = exclusions.as_deref();
    let min_score = minimum_score(min_score)?;
    if let Some(rows) = candidate_indices_by_query.filter(|rows| !rows.is_none()) {
        if candidate_indices.is_some_and(|value| !value.is_none()) {
            return Err(PyValueError::new_err(
                "supply either candidate_indices or candidate_indices_by_query",
            ));
        }
        SearchOptions { selection: None, exclude_index, min_score }.validate(corpus_len)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        if let Some(shape) = input_shape(rows, "candidate_indices_by_query")? {
            if !(1..=2).contains(&shape.len()) {
                return Err(PyValueError::new_err(
                    "candidate_indices_by_query must contain one shortlist per query",
                ));
            }
        }
        let items: Vec<&PyAny> = rows.extract().map_err(|_| PyValueError::new_err(
            "candidate_indices_by_query must be a sequence with one shortlist per query",
        ))?;
        if items.len() != expected {
            return Err(PyValueError::new_err(format!(
                "candidate_indices_by_query has {} entries; expected {expected}", items.len()
            )));
        }
        let filters = items.into_iter()
            .map(|item| candidate_filter(Some(item), corpus_len))
            .collect::<PyResult<Vec<_>>>()?;
        let options: Vec<_> = filters.iter().map(|filter| SearchOptions {
            selection: filter.as_ref().map(CandidateFilter::selection),
            exclude_index,
            min_score,
        }).collect();
        Ok(py.allow_threads(|| apply(BatchOptions::PerQuery(&options), excluded)))
    } else {
        let filter = candidate_filter(candidate_indices, corpus_len)?;
        let options = SearchOptions {
            selection: filter.as_ref().map(CandidateFilter::selection),
            exclude_index,
            min_score,
        };
        Ok(py.allow_threads(|| apply(BatchOptions::Shared(options), excluded)))
    }
}

fn batch_top_k(
    py: Python<'_>,
    index: &SimilarityIndex,
    queries: BatchQueries<'_>,
    k: usize,
    seed: Option<u64>,
    candidate_indices: Option<&PyAny>,
    candidate_indices_by_query: Option<&PyAny>,
    exclude_index: Option<&PyAny>,
    exclude_indices: Option<&PyAny>,
    min_score: Option<&PyAny>,
) -> PyResult<Vec<Vec<(usize, f64)>>> {
    let count = match queries {
        BatchQueries::Raw(raw) => raw.nrows(),
        BatchQueries::Prepared(prepared) => prepared.len(),
    };
    let result = with_batch_options(
        py, index.len(), count, candidate_indices, candidate_indices_by_query,
        exclude_index, exclude_indices, min_score, |filters, excluded| match (queries, filters) {
            (BatchQueries::Raw(raw), BatchOptions::Shared(options)) =>
                index.top_k_many_filtered(raw, k, seed, options, excluded),
            (BatchQueries::Prepared(prepared), BatchOptions::Shared(options)) =>
                index.top_k_index_filtered(prepared, k, seed, options, excluded),
            (BatchQueries::Raw(raw), BatchOptions::PerQuery(options)) =>
                index.top_k_many_with_options(raw, k, seed, options, excluded),
            (BatchQueries::Prepared(prepared), BatchOptions::PerQuery(options)) =>
                index.top_k_index_with_options(prepared, k, seed, options, excluded),
        },
    )?;
    result.map(|rows| rows.into_iter().map(matches).collect())
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Immutable exact cosine search over a corpus copied and prepared once.
///
/// Accepts nested numeric sequences or float32/float64 array buffers, including
/// NumPy arrays. All coordinates must be finite. Zero rows remain in the corpus
/// but have undefined scores. The index owns its data; changing the source has
/// no effect. An empty sequence needs dimensions=N to retain an N-dimensional
/// schema; a two-dimensional empty array carries its own shape.
#[pyclass(name = "CosineIndex", module = "fast_vector_similarity", frozen)]
pub(crate) struct PyCosineIndex {
    inner: CosineIndex,
}

#[pymethods]
impl PyCosineIndex {

    /// Compute a symmetric similarity matrix using this prepared corpus.
    /// Cached preparation and seeded unordered-pair streams are reused.
    #[pyo3(signature = (*, seed=None))]
    fn pairwise_similarity(&self, py: Python<'_>, seed: Option<&PyAny>) -> PyResult<PyObject> {
        python_pairwise::prepared_matrix(py, self.inner.as_ref(), seed, false)
    }

    /// Compute score-complement distances, with exactly zero on the diagonal.
    #[pyo3(signature = (*, seed=None))]
    fn pairwise_distances(&self, py: Python<'_>, seed: Option<&PyAny>) -> PyResult<PyObject> {
        python_pairwise::prepared_matrix(py, self.inner.as_ref(), seed, true)
    }

    /// Return upper-triangle similarities without allocating a square matrix.
    #[pyo3(signature = (*, seed=None))]
    fn pairwise_similarity_condensed(&self, py: Python<'_>, seed: Option<&PyAny>) -> PyResult<Vec<f64>> {
        python_pairwise::prepared_condensed(py, self.inner.as_ref(), seed, false)
    }

    /// Return upper-triangle score-complement distances in condensed order.
    #[pyo3(signature = (*, seed=None))]
    fn pairwise_distances_condensed(&self, py: Python<'_>, seed: Option<&PyAny>) -> PyResult<Vec<f64>> {
        python_pairwise::prepared_condensed(py, self.inner.as_ref(), seed, true)
    }

    /// Iterate over bounded pair chunks while sharing the prepared corpus.
    /// The iterator remains usable after this Python index is released.
    #[pyo3(signature = (*, seed=None, chunk_size=ChunkSize(65_536)))]
    #[pyo3(text_signature = "($self, *, seed=None, chunk_size=65536)")]
    fn pairwise_similarity_chunks(
        &self, py: Python<'_>, seed: Option<&PyAny>, chunk_size: ChunkSize,
    ) -> PyResult<PyPairwiseChunks> {
        python_pairwise::prepared_chunks(py, self.inner.as_ref(), seed, chunk_size, false)
    }

    /// Iterate over condensed distance chunks without copying the corpus.
    #[pyo3(signature = (*, seed=None, chunk_size=ChunkSize(65_536)))]
    #[pyo3(text_signature = "($self, *, seed=None, chunk_size=65536)")]
    fn pairwise_distances_chunks(
        &self, py: Python<'_>, seed: Option<&PyAny>, chunk_size: ChunkSize,
    ) -> PyResult<PyPairwiseChunks> {
        python_pairwise::prepared_chunks(py, self.inner.as_ref(), seed, chunk_size, true)
    }

    /// Build exact neighbor lists by scoring each unordered pair once.
    /// Self rows and undefined scores are excluded; min_score is inclusive.
    #[pyo3(signature = (k, *, seed=None, min_score=None))]
    fn pairwise_top_k(
        &self, py: Python<'_>, k: &PyAny, seed: Option<&PyAny>, min_score: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        python_pairwise::prepared_top_k(py, self.inner.as_ref(), k, seed, min_score)
    }
    #[new]
    #[pyo3(signature = (candidates, *, dimensions=None))]
    fn new(py: Python<'_>, candidates: &PyAny, dimensions: Option<usize>) -> PyResult<Self> {
        let candidates = matrix(py, candidates, "candidates", dimensions)?;
        Ok(py.allow_threads(|| Self {
            inner: CosineIndex::from_owned(candidates),
        }))
    }

    /// Append raw rows to a new immutable generation. Only incoming rows are
    /// prepared; existing coordinates and cached norms retain their exact bits.
    /// Old row IDs stay fixed, and new IDs start at the previous len().
    fn with_appended(&self, py: Python<'_>, candidates: &PyAny) -> PyResult<Self> {
        let rows = matrix(py, candidates, "candidates", Some(self.inner.dimensions()))?;
        py.allow_threads(|| self.inner.with_appended(rows))
            .map(|inner| Self { inner }).map_err(edit_error)
    }

    /// Append a prepared cosine index without repeating normalization.
    /// The original generation and its readers remain usable.
    fn with_appended_index(&self, py: Python<'_>, index: &PyAny) -> PyResult<Self> {
        let rows = prepared_index(index)?;
        py.allow_threads(|| self.inner.with_appended_index(rows))
            .map(|inner| Self { inner }).map_err(edit_error)
    }

    /// Replace distinct original row IDs in the supplied order. The number of
    /// replacement rows must match the IDs. Length and other row IDs stay fixed.
    fn with_replaced(&self, py: Python<'_>, row_ids: &PyAny, candidates: &PyAny) -> PyResult<Self> {
        let ids = row_indices(row_ids, "row_ids")?;
        let rows = matrix(py, candidates, "candidates", Some(self.inner.dimensions()))?;
        py.allow_threads(|| self.inner.with_replaced(&ids, rows))
            .map(|inner| Self { inner }).map_err(edit_error)
    }

    /// Replace row slots from another prepared cosine index, preserving its
    /// stored coordinates and norms exactly. Duplicate replacement IDs fail.
    fn with_replaced_index(&self, py: Python<'_>, row_ids: &PyAny, index: &PyAny) -> PyResult<Self> {
        let ids = row_indices(row_ids, "row_ids")?;
        let rows = prepared_index(index)?;
        py.allow_threads(|| self.inner.with_replaced_index(&ids, rows))
            .map(|inner| Self { inner }).map_err(edit_error)
    }

    /// Deactivate row IDs without compacting the corpus. Removed rows have
    /// undefined scores as candidates and queries; replacement can revive them.
    /// Duplicate IDs are accepted. This returns a separate immutable generation.
    fn without_rows(&self, py: Python<'_>, row_ids: &PyAny) -> PyResult<Self> {
        let ids = row_indices(row_ids, "row_ids")?;
        py.allow_threads(|| self.inner.without_rows(&ids))
            .map(|inner| Self { inner }).map_err(edit_error)
    }

    /// Atomically save a prepared snapshot to a string, bytes or path-like path.
    fn save(&self, py: Python<'_>, path: &PyAny) -> PyResult<()> {
        let path = snapshot_path(py, path)?;
        py.allow_threads(|| self.inner.save(path)).map_err(snapshot_error)
    }

    /// Load a cosine snapshot without repeating corpus preparation.
    #[staticmethod]
    fn load(py: Python<'_>, path: &PyAny) -> PyResult<Self> {
        let path = snapshot_path(py, path)?;
        py.allow_threads(|| CosineIndex::load(path))
            .map(|inner| Self { inner }).map_err(snapshot_error)
    }

    /// Return the versioned snapshot as immutable bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<&'py PyBytes> {
        let bytes = py.allow_threads(|| {
            let mut bytes = Vec::new();
            self.inner.write_to(&mut bytes).map(|()| bytes)
        }).map_err(snapshot_error)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Restore one complete cosine snapshot, rejecting corrupt or trailing data.
    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &PyBytes) -> PyResult<Self> {
        let data = data.as_bytes();
        py.allow_threads(|| CosineIndex::read_from(data))
            .map(|inner| Self { inner }).map_err(snapshot_error)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "CosineIndex(rows={}, dimensions={})",
            self.inner.len(),
            self.inner.dimensions(),
        )
    }

    #[getter]
    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    /// Score every corpus row in its original order; undefined scores are None.
    fn scores(&self, py: Python<'_>, query: &PyAny) -> PyResult<Vec<Option<f64>>> {
        let query = vector(py, query, "query")?;
        check_dimensions(query.len(), self.inner.dimensions(), "query")?;
        Ok(py.allow_threads(|| optional_scores(self.inner.scores(&query))))
    }

    /// Return up to k (row_index, score) tuples, descending by score, then
    /// ascending by original row index. Undefined scores are excluded.
    #[pyo3(signature = (query, k=10, *, candidate_indices=None, exclude_index=None, min_score=None))]
    fn top_k(
        &self,
        py: Python<'_>,
        query: &PyAny,
        k: usize,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        min_score: Option<&PyAny>,
    ) -> PyResult<Vec<(usize, f64)>> {
        let query = vector(py, query, "query")?;
        check_dimensions(query.len(), self.inner.dimensions(), "query")?;
        let selection = candidate_filter(candidate_indices, self.inner.len())?;
        let options = SearchOptions {
            selection: selection.as_ref().map(CandidateFilter::selection),
            exclude_index: optional_index(exclude_index, "exclude_index")?,
            min_score: minimum_score(min_score)?,
        };
        py.allow_threads(|| self.inner.top_k_filtered(&query, k, options))
            .map(matches)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Score multiple query rows in one call, preserving query and corpus order.
    /// The full result contains len(queries) * len(self) scores.
    fn scores_many(&self, py: Python<'_>, queries: &PyAny) -> PyResult<Vec<Vec<Option<f64>>>> {
        let queries = matrix(py, queries, "queries", Some(self.inner.dimensions()))?;
        Ok(py.allow_threads(|| {
            self.inner
                .scores_many(&queries)
                .into_iter()
                .map(optional_scores)
                .collect()
        }))
    }

    /// Return a top-k list for each query, preserving query order and avoiding
    /// the full query-by-corpus score matrix. Safe for concurrent callers.
    #[pyo3(signature = (queries, k=10, *, candidate_indices=None, exclude_index=None, exclude_indices=None, min_score=None, candidate_indices_by_query=None))]
    fn top_k_many(
        &self,
        py: Python<'_>,
        queries: &PyAny,
        k: usize,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        exclude_indices: Option<&PyAny>,
        min_score: Option<&PyAny>,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let queries = matrix(py, queries, "queries", Some(self.inner.dimensions()))?;
        batch_top_k(
            py, self.inner.as_ref(), BatchQueries::Raw(&queries), k, None,
            candidate_indices, candidate_indices_by_query, exclude_index, exclude_indices, min_score,
        )
    }
    /// Score a saved cosine query index, reusing its normalized coordinates.
    /// Both frozen index classes are accepted when their metric is cosine.
    /// Result rows follow query order; undefined scores remain None.
    fn scores_index(
        &self,
        py: Python<'_>,
        query_index: &PyAny,
    ) -> PyResult<Vec<Vec<Option<f64>>>> {
        let queries = prepared_index(query_index)?;
        py.allow_threads(|| {
            self.inner.scores_index(queries)
                .map(|scores| scores.into_iter().map(optional_scores).collect())
        })
        .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Search a prepared query index without copying or normalizing its corpus.
    /// Filters refer to this candidate index; exclude_indices has one optional
    /// candidate row ID per query. Both indexes may be the same object.
    #[pyo3(signature = (query_index, k=10, *, candidate_indices=None, exclude_index=None, exclude_indices=None, min_score=None, candidate_indices_by_query=None))]
    fn top_k_index(
        &self,
        py: Python<'_>,
        query_index: &PyAny,
        k: usize,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        exclude_indices: Option<&PyAny>,
        min_score: Option<&PyAny>,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let queries = prepared_index(query_index)?;
        batch_top_k(
            py, self.inner.as_ref(), BatchQueries::Prepared(queries), k, None,
            candidate_indices, candidate_indices_by_query, exclude_index, exclude_indices, min_score,
        )
    }

}

pub(crate) fn nonnegative_size(value: &PyAny, name: &str) -> PyResult<usize> {
    real_numeric_type(value, name)?;
    if !value.is_instance_of::<PyBool>() {
        if let Ok(value) = value.extract::<usize>() {
            return Ok(value);
        }
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a non-negative integer"
    )))
}

pub(crate) fn nonnegative_u128(value: &PyAny, name: &str) -> PyResult<u128> {
    real_numeric_type(value, name)?;
    value.extract::<u128>().map_err(|_| PyValueError::new_err(format!(
        "{name} must be a non-negative integer fitting 128 bits"
    )))
}

fn seed(value: Option<&PyAny>) -> PyResult<Option<u64>> {
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok(None);
    };
    if !value.is_instance_of::<PyBool>() {
        if let Ok(value) = value.extract::<u64>() {
            return Ok(Some(value));
        }
    }
    Err(PyValueError::new_err(
        "seed must be an unsigned 64-bit integer",
    ))
}

fn query_vector(
    py: Python<'_>,
    value: &PyAny,
    name: &str,
    dimensions: usize,
) -> PyResult<Array1<f64>> {
    let query = vector(py, value, name)?;
    check_dimensions(query.len(), dimensions, name)?;
    Ok(query)
}

/// An immutable snapshot of a corpus for repeated exact similarity searches.
///
/// Accepts native float32/float64 buffers or nested real-number sequences.
/// Cosine, Spearman, NMI, and JSD preparation is cached. Undefined scores are NaN;
/// top-k returns (original_row_index, score) pairs and omits undefined rows.
#[pyclass(name = "SimilarityIndex", module = "fast_vector_similarity", frozen)]
pub(crate) struct PySimilarityIndex {
    inner: SimilarityIndex,
}

impl PySimilarityIndex {
    pub(crate) fn from_inner(inner: SimilarityIndex) -> Self {
        Self { inner }
    }
}

// Both classes are frozen and own their complete Rust representation. Borrow
// it directly while the Python argument keeps its owner alive; a shared Rust
// reference can then cross allow_threads without retaining a GIL-bound guard.
// This deliberately does not accept arbitrary array-like objects or rebuild an
// index from a serialized snapshot.
pub(crate) fn prepared_index(value: &PyAny) -> PyResult<&SimilarityIndex> {
    if let Ok(index) = value.downcast::<PyCell<PySimilarityIndex>>() {
        return Ok(&index.get().inner);
    }
    if let Ok(index) = value.downcast::<PyCell<PyCosineIndex>>() {
        return Ok(index.get().inner.as_ref());
    }
    Err(PyTypeError::new_err(
        "index must be a SimilarityIndex or CosineIndex",
    ))
}

#[pymethods]
impl PySimilarityIndex {

    /// Compute a symmetric similarity matrix using this prepared corpus.
    /// Cached preparation and seeded unordered-pair streams are reused.
    #[pyo3(signature = (*, seed=None))]
    fn pairwise_similarity(&self, py: Python<'_>, seed: Option<&PyAny>) -> PyResult<PyObject> {
        python_pairwise::prepared_matrix(py, &self.inner, seed, false)
    }

    /// Compute score-complement distances, with exactly zero on the diagonal.
    #[pyo3(signature = (*, seed=None))]
    fn pairwise_distances(&self, py: Python<'_>, seed: Option<&PyAny>) -> PyResult<PyObject> {
        python_pairwise::prepared_matrix(py, &self.inner, seed, true)
    }

    /// Return upper-triangle similarities without allocating a square matrix.
    #[pyo3(signature = (*, seed=None))]
    fn pairwise_similarity_condensed(&self, py: Python<'_>, seed: Option<&PyAny>) -> PyResult<Vec<f64>> {
        python_pairwise::prepared_condensed(py, &self.inner, seed, false)
    }

    /// Return upper-triangle score-complement distances in condensed order.
    #[pyo3(signature = (*, seed=None))]
    fn pairwise_distances_condensed(&self, py: Python<'_>, seed: Option<&PyAny>) -> PyResult<Vec<f64>> {
        python_pairwise::prepared_condensed(py, &self.inner, seed, true)
    }

    /// Iterate over bounded pair chunks while sharing the prepared corpus.
    /// The iterator remains usable after this Python index is released.
    #[pyo3(signature = (*, seed=None, chunk_size=ChunkSize(65_536)))]
    #[pyo3(text_signature = "($self, *, seed=None, chunk_size=65536)")]
    fn pairwise_similarity_chunks(
        &self, py: Python<'_>, seed: Option<&PyAny>, chunk_size: ChunkSize,
    ) -> PyResult<PyPairwiseChunks> {
        python_pairwise::prepared_chunks(py, &self.inner, seed, chunk_size, false)
    }

    /// Iterate over condensed distance chunks without copying the corpus.
    #[pyo3(signature = (*, seed=None, chunk_size=ChunkSize(65_536)))]
    #[pyo3(text_signature = "($self, *, seed=None, chunk_size=65536)")]
    fn pairwise_distances_chunks(
        &self, py: Python<'_>, seed: Option<&PyAny>, chunk_size: ChunkSize,
    ) -> PyResult<PyPairwiseChunks> {
        python_pairwise::prepared_chunks(py, &self.inner, seed, chunk_size, true)
    }

    /// Build exact neighbor lists by scoring each unordered pair once.
    /// Self rows and undefined scores are excluded; min_score is inclusive.
    #[pyo3(signature = (k, *, seed=None, min_score=None))]
    fn pairwise_top_k(
        &self, py: Python<'_>, k: &PyAny, seed: Option<&PyAny>, min_score: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        python_pairwise::prepared_top_k(py, &self.inner, k, seed, min_score)
    }
    #[new]
    #[pyo3(signature = (candidates, similarity_measure = "cosine_similarity", *, dimensions = None))]
    fn new(
        py: Python<'_>,
        candidates: &PyAny,
        similarity_measure: &str,
        dimensions: Option<&PyAny>,
    ) -> PyResult<Self> {
        let measure = similarity_measure
            .parse::<SimilarityMeasure>()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let dimensions = dimensions
            .filter(|value| !value.is_none())
            .map(|value| nonnegative_size(value, "dimensions"))
            .transpose()?;
        let candidates = matrix(py, candidates, "candidates", dimensions)?;
        Ok(Self {
            inner: py.allow_threads(|| SimilarityIndex::new(candidates, measure)),
        })
    }

    /// Append raw rows to a new immutable generation with the same measure.
    /// Only incoming rows are prepared. Existing rows retain their cached
    /// coordinates, ranks, or histograms, and their original IDs and score bits.
    fn with_appended(&self, py: Python<'_>, candidates: &PyAny) -> PyResult<Self> {
        let rows = matrix(py, candidates, "candidates", Some(self.inner.dimensions()))?;
        py.allow_threads(|| self.inner.with_appended(rows))
            .map(|inner| Self { inner }).map_err(edit_error)
    }

    /// Append prepared rows with the same metric and dimension. No original
    /// raw vectors or repeated normalization, ranking, or binning are needed.
    fn with_appended_index(&self, py: Python<'_>, index: &PyAny) -> PyResult<Self> {
        let rows = prepared_index(index)?;
        py.allow_threads(|| self.inner.with_appended_index(rows))
            .map(|inner| Self { inner }).map_err(edit_error)
    }

    /// Replace distinct original row IDs in order, preparing only incoming
    /// raw rows. The old generation and owned iterators remain unchanged.
    /// Length, other row IDs, and the metric's original-ID seed streams persist.
    fn with_replaced(&self, py: Python<'_>, row_ids: &PyAny, candidates: &PyAny) -> PyResult<Self> {
        let ids = row_indices(row_ids, "row_ids")?;
        let rows = matrix(py, candidates, "candidates", Some(self.inner.dimensions()))?;
        py.allow_threads(|| self.inner.with_replaced(&ids, rows))
            .map(|inner| Self { inner }).map_err(edit_error)
    }

    /// Replace row slots with already prepared rows of the same metric.
    /// Stored values are copied exactly. Counts, IDs, metric, and dimension
    /// are validated even for an empty edit.
    fn with_replaced_index(&self, py: Python<'_>, row_ids: &PyAny, index: &PyAny) -> PyResult<Self> {
        let ids = row_indices(row_ids, "row_ids")?;
        let rows = prepared_index(index)?;
        py.allow_threads(|| self.inner.with_replaced_index(&ids, rows))
            .map(|inner| Self { inner }).map_err(edit_error)
    }

    /// Deactivate original row IDs without changing corpus length. Removed
    /// rows score NaN and are excluded from rankings, including when used as
    /// prepared queries. Duplicate removals are harmless; replacement revives
    /// a slot. Tombstones persist in the existing saved-index format.
    fn without_rows(&self, py: Python<'_>, row_ids: &PyAny) -> PyResult<Self> {
        let ids = row_indices(row_ids, "row_ids")?;
        py.allow_threads(|| self.inner.without_rows(&ids))
            .map(|inner| Self { inner }).map_err(edit_error)
    }

    /// Atomically save the exact prepared corpus to a path-like destination.
    fn save(&self, py: Python<'_>, path: &PyAny) -> PyResult<()> {
        let path = snapshot_path(py, path)?;
        py.allow_threads(|| self.inner.save(path)).map_err(snapshot_error)
    }

    /// Restore a prepared corpus and its metric without re-preparing its rows.
    #[staticmethod]
    fn load(py: Python<'_>, path: &PyAny) -> PyResult<Self> {
        let path = snapshot_path(py, path)?;
        py.allow_threads(|| SimilarityIndex::load(path))
            .map(|inner| Self { inner }).map_err(snapshot_error)
    }

    /// Return the versioned prepared snapshot as immutable bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<&'py PyBytes> {
        let bytes = py.allow_threads(|| {
            let mut bytes = Vec::new();
            self.inner.write_to(&mut bytes).map(|()| bytes)
        }).map_err(snapshot_error)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Restore one complete prepared snapshot from immutable bytes.
    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &PyBytes) -> PyResult<Self> {
        let data = data.as_bytes();
        py.allow_threads(|| SimilarityIndex::read_from(data))
            .map(|inner| Self { inner }).map_err(snapshot_error)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    #[getter]
    fn similarity_measure(&self) -> &'static str {
        self.inner.measure().as_str()
    }

    /// Score every corpus row in original order. Undefined scores are NaN.
    #[pyo3(signature = (query, *, seed = None))]
    fn scores(&self, py: Python<'_>, query: &PyAny, seed: Option<&PyAny>) -> PyResult<Vec<f64>> {
        let query = query_vector(py, query, "query", self.inner.dimensions())?;
        let seed = self::seed(seed)?;
        Ok(py.allow_threads(|| self.inner.scores(&query, seed)))
    }

    /// Return at most k finite (row_index, score) pairs, best first.
    #[pyo3(signature = (query, k, *, seed=None, candidate_indices=None, exclude_index=None, min_score=None))]
    fn top_k(
        &self,
        py: Python<'_>,
        query: &PyAny,
        k: &PyAny,
        seed: Option<&PyAny>,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        min_score: Option<&PyAny>,
    ) -> PyResult<Vec<(usize, f64)>> {
        let query = query_vector(py, query, "query", self.inner.dimensions())?;
        let k = nonnegative_size(k, "k")?;
        let seed = self::seed(seed)?;
        let selection = candidate_filter(candidate_indices, self.inner.len())?;
        let options = SearchOptions {
            selection: selection.as_ref().map(CandidateFilter::selection),
            exclude_index: optional_index(exclude_index, "exclude_index")?,
            min_score: minimum_score(min_score)?,
        };
        py.allow_threads(|| self.inner.top_k_filtered(&query, k, seed, options))
            .map(matches)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Score a query matrix, returning one corpus-ordered score list per query.
    #[pyo3(signature = (queries, *, seed = None))]
    fn scores_many(
        &self,
        py: Python<'_>,
        queries: &PyAny,
        seed: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let queries = matrix(py, queries, "queries", Some(self.inner.dimensions()))?;
        let seed = self::seed(seed)?;
        Ok(py.allow_threads(|| {
            self.inner
                .scores_many(&queries, seed)
                .rows()
                .into_iter()
                .map(|row| row.to_vec())
                .collect()
        }))
    }

    /// Search a query matrix without materializing a query-by-corpus score matrix.
    /// A seed gives the same scores as repeated single-query calls with that seed.
    #[pyo3(signature = (queries, k, *, seed=None, candidate_indices=None, exclude_index=None, exclude_indices=None, min_score=None, candidate_indices_by_query=None))]
    fn top_k_many(
        &self,
        py: Python<'_>,
        queries: &PyAny,
        k: &PyAny,
        seed: Option<&PyAny>,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        exclude_indices: Option<&PyAny>,
        min_score: Option<&PyAny>,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let queries = matrix(py, queries, "queries", Some(self.inner.dimensions()))?;
        let k = nonnegative_size(k, "k")?;
        let seed = self::seed(seed)?;
        batch_top_k(
            py, &self.inner, BatchQueries::Raw(&queries), k, seed,
            candidate_indices, candidate_indices_by_query, exclude_index, exclude_indices, min_score,
        )
    }
    /// Score rows of another saved or in-memory prepared index.
    ///
    /// Metrics and dimensions must match, even for empty indexes. Norms,
    /// centered ranks, and histograms are reused directly without reconstructing
    /// raw queries. Results follow query and candidate order; undefined scores
    /// remain NaN. A seed has the same meaning as scores_many.
    #[pyo3(signature = (query_index, *, seed=None))]
    fn scores_index(
        &self,
        py: Python<'_>,
        query_index: &PyAny,
        seed: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let queries = prepared_index(query_index)?;
        let seed = self::seed(seed)?;
        py.allow_threads(|| {
            self.inner.scores_index(queries, seed).map(|scores| {
                scores.rows().into_iter().map(|row| row.to_vec()).collect()
            })
        })
        .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Rank prepared query rows without a dense score matrix or raw queries.
    ///
    /// Filters address this candidate index, including one optional self ID per
    /// query in exclude_indices. All schemas and filters are checked with k=0
    /// or empty indexes. Query order, candidate IDs, ties and seeded streams
    /// match top_k_many. Both indexes remain immutable and can be shared safely.
    #[pyo3(signature = (query_index, k, *, seed=None, candidate_indices=None, exclude_index=None, exclude_indices=None, min_score=None, candidate_indices_by_query=None))]
    fn top_k_index(
        &self,
        py: Python<'_>,
        query_index: &PyAny,
        k: &PyAny,
        seed: Option<&PyAny>,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        exclude_indices: Option<&PyAny>,
        min_score: Option<&PyAny>,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let queries = prepared_index(query_index)?;
        let k = nonnegative_size(k, "k")?;
        let seed = self::seed(seed)?;
        batch_top_k(
            py, &self.inner, BatchQueries::Prepared(queries), k, seed,
            candidate_indices, candidate_indices_by_query, exclude_index, exclude_indices, min_score,
        )
    }

}
