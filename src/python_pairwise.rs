//! Native Python pairwise matrices and bounded iterators.

use crate::{pairwise_distances as distances, pairwise_similarity as similarities};
use crate::{
    pairwise_distances_chunks as chunked_distances,
    pairwise_distances_condensed as condensed_distances,
    pairwise_similarity_chunks as chunked_similarities,
    pairwise_similarity_condensed as condensed_similarities, PairwiseChunks, PairwiseChunksError,
};
use crate::{python_index, python_stats, SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

// Convert one row at a time directly to the Python result, without retaining
// an additional Vec<Vec<f64>> copy of the quadratic Rust matrix.
pub(crate) fn into_python(py: Python<'_>, values: Array2<f64>) -> PyResult<PyObject> {
    let result = PyList::empty(py);
    for row in values.rows() {
        result.append(PyList::new(py, row.iter().copied()))?;
    }
    Ok(result.into_py(py))
}

/// Symmetric within-corpus similarities as nested numeric lists.
///
/// Accepts finite real-number sequences and float32/float64 array buffers in
/// logical order. The upper triangle is evaluated once and mirrored exactly,
/// including randomized measures. Actual self-statistics form the diagonal;
/// undefined statistics are NaN. Seeded pair streams are independent of worker
/// count but depend on row positions, and differ from scores_many streams.
/// Numerical work releases the GIL. Output requires quadratic memory.
#[pyfunction]
#[pyo3(signature = (candidates, similarity_measure = "cosine_similarity", *, seed = None))]
pub(crate) fn pairwise_similarity(
    py: Python<'_>,
    candidates: &PyAny,
    similarity_measure: &str,
    seed: Option<&PyAny>,
) -> PyResult<PyObject> {
    let measure = similarity_measure
        .parse::<SimilarityMeasure>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let seed = python_stats::seed(seed)?;
    let candidates = python_index::matrix(py, candidates, "candidates", None)?;
    into_python(
        py,
        py.allow_threads(|| similarities(&candidates, measure, seed)),
    )
}

/// Symmetric score-complement dissimilarities for precomputed clustering.
///
/// Off-diagonal values are max(0, 1 - similarity); undefined values remain NaN.
/// The diagonal is always exactly +0.0. These dissimilarities do not generally
/// satisfy the triangle inequality. In particular, dependence measures need
/// not distinguish inverse relationships or distinct rows. Convert with
/// numpy.asarray(..., dtype=float) and handle non-finite off-diagonal values
/// before use with finite-distance consumers such as silhouette_score.
/// Input validation, seeding, and GIL behavior match pairwise_similarity.
#[pyfunction]
#[pyo3(signature = (candidates, similarity_measure = "cosine_similarity", *, seed = None))]
pub(crate) fn pairwise_distances(
    py: Python<'_>,
    candidates: &PyAny,
    similarity_measure: &str,
    seed: Option<&PyAny>,
) -> PyResult<PyObject> {
    let measure = similarity_measure
        .parse::<SimilarityMeasure>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let seed = python_stats::seed(seed)?;
    let candidates = python_index::matrix(py, candidates, "candidates", None)?;
    into_python(
        py,
        py.allow_threads(|| distances(&candidates, measure, seed)),
    )
}

/// Distinct-pair similarities in condensed upper-triangle order.
///
/// Returns n*(n-1)/2 floats ordered (0,1), (0,2), ..., (1,2), ... . Diagonal
/// statistics are omitted, undefined scores remain NaN, and no square matrix
/// is allocated. Seeded entries exactly match pairwise_similarity. Input
/// validation and released-GIL computation follow the square matrix API.
#[pyfunction]
#[pyo3(signature = (candidates, similarity_measure = "cosine_similarity", *, seed = None))]
pub(crate) fn pairwise_similarity_condensed(
    py: Python<'_>,
    candidates: &PyAny,
    similarity_measure: &str,
    seed: Option<&PyAny>,
) -> PyResult<Vec<f64>> {
    let measure = similarity_measure
        .parse::<SimilarityMeasure>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let seed = python_stats::seed(seed)?;
    let candidates = python_index::matrix(py, candidates, "candidates", None)?;
    Ok(py.allow_threads(|| condensed_similarities(&candidates, measure, seed)))
}

/// Score-complement dissimilarities in SciPy-compatible condensed order.
///
/// Returns one float per distinct unordered pair, in the same order as pdist.
/// Values match pairwise_distances without allocating its square matrix.
/// Undefined distances remain NaN; no diagonal is included. The output still
/// uses quadratic memory, and score complements need not satisfy metric axioms.
#[pyfunction]
#[pyo3(signature = (candidates, similarity_measure = "cosine_similarity", *, seed = None))]
pub(crate) fn pairwise_distances_condensed(
    py: Python<'_>,
    candidates: &PyAny,
    similarity_measure: &str,
    seed: Option<&PyAny>,
) -> PyResult<Vec<f64>> {
    let measure = similarity_measure
        .parse::<SimilarityMeasure>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let seed = python_stats::seed(seed)?;
    let candidates = python_index::matrix(py, candidates, "candidates", None)?;
    Ok(py.allow_threads(|| condensed_distances(&candidates, measure, seed)))
}

/// Bounded condensed pair chunks, created by the pairwise_*_chunks functions.
///
/// Iteration yields (offset, values), with a fresh list of at most chunk_size
/// floats. Offsets are positions in the complete condensed result. The owned
/// corpus is prepared once, so later changes to the source object have no
/// effect. Previously returned lists are never retained by this iterator.
/// Preparation and each next() release the GIL during numerical work.
#[pyclass(name = "PairwiseChunks", module = "fast_vector_similarity")]
pub(crate) struct PyPairwiseChunks {
    inner: PairwiseChunks,
}

#[pymethods]
impl PyPairwiseChunks {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> Option<(usize, Vec<f64>)> {
        py.allow_threads(|| self.inner.next())
    }

    /// Resume iteration at a condensed offset without scoring preceding pairs.
    fn seek(&mut self, offset: &PyAny) -> PyResult<()> {
        let offset = python_index::nonnegative_size(offset, "offset")?;
        self.inner.seek(offset).map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Read [start, stop) without moving the cursor. Length is limited to chunk_size.
    fn read_range(&self, py: Python<'_>, start: &PyAny, stop: &PyAny) -> PyResult<Vec<f64>> {
        let start = python_index::nonnegative_size(start, "start")?;
        let stop = python_index::nonnegative_size(stop, "stop")?;
        py.allow_threads(|| self.inner.read_range(start..stop))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Number of pairs in the complete condensed result.
    #[getter]
    fn total_pairs(&self) -> usize {
        self.inner.total_pairs()
    }

    /// Position of the next chunk; total_pairs after exhaustion.
    #[getter]
    fn offset(&self) -> usize {
        self.inner.offset()
    }

    /// Maximum number of values returned per iteration.
    #[getter]
    fn chunk_size(&self) -> usize {
        self.inner.chunk_size()
    }
}

// A typed default preserves the public chunk_size=65536 signature while
// rejecting booleans, floats, complex numbers, and invalid NumPy scalars.
pub(crate) struct ChunkSize(pub(crate) usize);

impl<'py> FromPyObject<'py> for ChunkSize {
    fn extract(value: &'py PyAny) -> PyResult<Self> {
        let size = python_index::nonnegative_size(value, "chunk_size")?;
        if size == 0 {
            return Err(PyValueError::new_err(
                PairwiseChunksError::ZeroChunkSize.to_string(),
            ));
        }
        if size > isize::MAX as usize / std::mem::size_of::<f64>() {
            return Err(PyValueError::new_err(
                PairwiseChunksError::ChunkSizeOverflow.to_string(),
            ));
        }
        Ok(Self(size))
    }
}

fn chunks(
    py: Python<'_>,
    candidates: &PyAny,
    similarity_measure: &str,
    seed: Option<&PyAny>,
    chunk_size: ChunkSize,
    distances: bool,
) -> PyResult<PyPairwiseChunks> {
    let measure = similarity_measure
        .parse::<SimilarityMeasure>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let seed = python_stats::seed(seed)?;
    let candidates = python_index::matrix(py, candidates, "candidates", None)?;
    let inner = py
        .allow_threads(|| {
            if distances {
                chunked_distances(candidates, measure, seed, chunk_size.0)
            } else {
                chunked_similarities(candidates, measure, seed, chunk_size.0)
            }
        })
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(PyPairwiseChunks { inner })
}

/// Stream similarities as (offset, values) chunks in condensed order.
///
/// At most chunk_size values are computed and returned by each next() call;
/// the default is 65536. Values exactly match pairwise_similarity_condensed
/// for an explicit seed, independently of chunk size and worker count. The
/// root seed is chosen once when omitted. Diagonal entries are omitted and
/// undefined scores remain NaN. The input is copied and validated immediately,
/// then prepared once. Memory holds one prepared corpus representation plus one
/// chunk and metric scratch space, without a complete quadratic output.
#[pyfunction]
#[pyo3(signature = (candidates, similarity_measure = "cosine_similarity", *, seed = None, chunk_size = ChunkSize(65_536)))]
#[pyo3(
    text_signature = "(candidates, similarity_measure='cosine_similarity', *, seed=None, chunk_size=65536)"
)]
pub(crate) fn pairwise_similarity_chunks(
    py: Python<'_>,
    candidates: &PyAny,
    similarity_measure: &str,
    seed: Option<&PyAny>,
    chunk_size: ChunkSize,
) -> PyResult<PyPairwiseChunks> {
    chunks(py, candidates, similarity_measure, seed, chunk_size, false)
}

/// Stream score-complement dissimilarities as bounded (offset, values) chunks.
///
/// Values exactly match pairwise_distances_condensed for an explicit seed.
/// Each list contains at most chunk_size values in SciPy condensed order,
/// with no diagonal. Undefined scores remain NaN; score complements need not
/// satisfy metric axioms. Ownership, validation, seeding, and memory bounds
/// follow pairwise_similarity_chunks. Each chunk can be consumed or written
/// to disk before the next is requested.
#[pyfunction]
#[pyo3(signature = (candidates, similarity_measure = "cosine_similarity", *, seed = None, chunk_size = ChunkSize(65_536)))]
#[pyo3(
    text_signature = "(candidates, similarity_measure='cosine_similarity', *, seed=None, chunk_size=65536)"
)]
pub(crate) fn pairwise_distances_chunks(
    py: Python<'_>,
    candidates: &PyAny,
    similarity_measure: &str,
    seed: Option<&PyAny>,
    chunk_size: ChunkSize,
) -> PyResult<PyPairwiseChunks> {
    chunks(py, candidates, similarity_measure, seed, chunk_size, true)
}

/// Return the strongest finite neighbors of every row as (row_index, score) pairs.
///
/// Each distinct pair is scored once. Ranking excludes the row itself, applies
/// the optional inclusive minimum score, then orders by decreasing score and
/// increasing neighbor index for ties. Each row independently retains up to k
/// neighbors, so a selected edge can be one-way. Seeded scores equal those in
/// pairwise_similarity. Numerical computation releases the GIL.
#[pyfunction]
#[pyo3(signature = (candidates, k, similarity_measure = "cosine_similarity", *, seed = None, min_score = None))]
pub(crate) fn pairwise_top_k(
    py: Python<'_>,
    candidates: &PyAny,
    k: &PyAny,
    similarity_measure: &str,
    seed: Option<&PyAny>,
    min_score: Option<&PyAny>,
) -> PyResult<Vec<Vec<(usize, f64)>>> {
    let measure = similarity_measure
        .parse::<SimilarityMeasure>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let k = python_index::nonnegative_size(k, "k")?;
    let seed = python_stats::seed(seed)?;
    let min_score = python_index::minimum_score(min_score)?;
    let candidates = python_index::matrix(py, candidates, "candidates", None)?;
    py.allow_threads(|| crate::pairwise_top_k(&candidates, k, measure, seed, min_score))
        .map(|rows| rows.into_iter().map(python_index::matches).collect())
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

// Both frozen Python index classes use these adapters. Their immutable Rust
// storage is borrowed during matrix/graph work and shared by owned iterators.
pub(crate) fn prepared_matrix(
    py: Python<'_>,
    index: &SimilarityIndex,
    seed: Option<&PyAny>,
    distances: bool,
) -> PyResult<PyObject> {
    let seed = python_stats::seed(seed)?;
    let values = py.allow_threads(|| {
        if distances { index.pairwise_distances(seed) } else { index.pairwise_similarity(seed) }
    });
    into_python(py, values)
}

pub(crate) fn prepared_condensed(
    py: Python<'_>,
    index: &SimilarityIndex,
    seed: Option<&PyAny>,
    distances: bool,
) -> PyResult<Vec<f64>> {
    let seed = python_stats::seed(seed)?;
    Ok(py.allow_threads(|| {
        if distances {
            index.pairwise_distances_condensed(seed)
        } else {
            index.pairwise_similarity_condensed(seed)
        }
    }))
}

pub(crate) fn prepared_chunks(
    py: Python<'_>,
    index: &SimilarityIndex,
    seed: Option<&PyAny>,
    chunk_size: ChunkSize,
    distances: bool,
) -> PyResult<PyPairwiseChunks> {
    let seed = python_stats::seed(seed)?;
    let inner = py.allow_threads(|| {
        if distances {
            index.pairwise_distances_chunks(seed, chunk_size.0)
        } else {
            index.pairwise_similarity_chunks(seed, chunk_size.0)
        }
    }).map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(PyPairwiseChunks { inner })
}

pub(crate) fn prepared_top_k(
    py: Python<'_>,
    index: &SimilarityIndex,
    k: &PyAny,
    seed: Option<&PyAny>,
    min_score: Option<&PyAny>,
) -> PyResult<Vec<Vec<(usize, f64)>>> {
    let k = python_index::nonnegative_size(k, "k")?;
    let seed = python_stats::seed(seed)?;
    let min_score = python_index::minimum_score(min_score)?;
    py.allow_threads(|| index.pairwise_top_k(k, seed, min_score))
        .map(|rows| rows.into_iter().map(python_index::matches).collect())
        .map_err(|error| PyValueError::new_err(error.to_string()))
}
