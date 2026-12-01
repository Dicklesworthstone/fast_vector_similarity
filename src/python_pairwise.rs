//! Native Python square matrices using the shared validated array boundary.

use crate::{pairwise_distances as distances, pairwise_similarity as similarities};
use crate::{
    pairwise_distances_condensed as condensed_distances,
    pairwise_similarity_condensed as condensed_similarities,
};
use crate::{python_index, python_stats, SimilarityMeasure};
use ndarray::Array2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

// Convert one row at a time directly to the Python result, without retaining
// an additional Vec<Vec<f64>> copy of the quadratic Rust matrix.
fn into_python(py: Python<'_>, values: Array2<f64>) -> PyResult<PyObject> {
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
    into_python(py, py.allow_threads(|| similarities(&candidates, measure, seed)))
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
    into_python(py, py.allow_threads(|| distances(&candidates, measure, seed)))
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
