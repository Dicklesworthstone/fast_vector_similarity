//! Native Python statistics with the same numerical contracts as the JSON API.

use crate::{python_index, stats, BootstrapIntervalError, SimilarityMeasure};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyComplex, PyDict, PyList};
use serde_json::Value;

fn selection(value: Option<&PyAny>) -> PyResult<Option<String>> {
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok(None);
    };
    let name: String = value.extract().map_err(|_| {
        PyValueError::new_err("similarity_measure must be a supported measure name or 'all'")
    })?;
    if name != "all" {
        name.parse::<SimilarityMeasure>()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
    }
    Ok(Some(name))
}

// NumPy booleans are not instances of Python's bool and may implement
// __index__. Complex NumPy scalars can also define a lossy __float__. Inspect
// their numeric kind before using either conversion, without requiring NumPy.
fn forbidden_numeric_type(value: &PyAny) -> PyResult<bool> {
    if value.is_instance_of::<PyBool>() || value.is_instance_of::<PyComplex>() {
        return Ok(true);
    }
    if let Ok(dtype) = value.getattr("dtype") {
        if let Ok(kind) = dtype.getattr("kind") {
            let kind: &str = kind.extract()?;
            return Ok(!matches!(kind, "f" | "i" | "u"));
        }
    }
    Ok(false)
}

pub(crate) fn seed(value: Option<&PyAny>) -> PyResult<Option<u64>> {
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok(None);
    };
    if !forbidden_numeric_type(value).unwrap_or(true) {
        if let Ok(value) = value.extract::<u64>() {
            return Ok(Some(value));
        }
    }
    Err(PyValueError::new_err(
        "seed must be an unsigned 64-bit integer",
    ))
}

fn positive_size(value: &PyAny, name: &str) -> PyResult<usize> {
    if !forbidden_numeric_type(value).unwrap_or(true) {
        if let Ok(value) = value.extract::<usize>() {
            if value > 0 {
                return Ok(value);
            }
        }
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a positive integer"
    )))
}

fn confidence_level(value: Option<&PyAny>) -> PyResult<Option<f64>> {
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok(None);
    };
    if !forbidden_numeric_type(value).unwrap_or(true) {
        if let Ok(level) = value.extract::<f64>() {
            if level.is_finite() && level > 0.0 && level < 1.0 {
                return Ok(Some(level));
            }
        }
    }
    Err(PyValueError::new_err(BootstrapIntervalError.to_string()))
}

fn equal_lengths(left: usize, right: usize) -> PyResult<()> {
    if left != right {
        return Err(PyValueError::new_err("Input vectors must have equal lengths"));
    }
    Ok(())
}

// Preserve integers, floats, nulls, and nested interval dictionaries without
// serializing text and invoking a second JSON parser at the Python boundary.
fn into_python(py: Python<'_>, value: Value) -> PyResult<PyObject> {
    Ok(match value {
        Value::Null => py.None(),
        Value::Bool(value) => value.into_py(py),
        Value::Number(value) => {
            if let Some(value) = value.as_i64() {
                value.into_py(py)
            } else if let Some(value) = value.as_u64() {
                value.into_py(py)
            } else {
                value
                    .as_f64()
                    .expect("JSON numbers have a finite f64 representation")
                    .into_py(py)
            }
        }
        Value::String(value) => value.into_py(py),
        Value::Array(values) => {
            let list = PyList::empty(py);
            for value in values {
                list.append(into_python(py, value)?)?;
            }
            list.into_py(py)
        }
        Value::Object(values) => {
            let dict = PyDict::new(py);
            for (key, value) in values {
                dict.set_item(key, into_python(py, value)?)?;
            }
            dict.into_py(py)
        }
    })
}

/// Compute similarity statistics from native sequences or float array buffers.
///
/// Returns a Python dict with the same keys and values as decoding the JSON
/// API's response. Undefined statistics are None. Inputs are copied in logical
/// order while the GIL is held; numerical work then releases the GIL. Both
/// vectors must have equal lengths and contain only finite real numbers.
#[pyfunction]
#[pyo3(signature = (vector_1, vector_2, similarity_measure = None, *, seed = None))]
pub(crate) fn compute_vector_similarity_stats(
    py: Python<'_>,
    vector_1: &PyAny,
    vector_2: &PyAny,
    similarity_measure: Option<&PyAny>,
    seed: Option<&PyAny>,
) -> PyResult<PyObject> {
    let vector_1 = python_index::vector(py, vector_1, "vector_1")?;
    let vector_2 = python_index::vector(py, vector_2, "vector_2")?;
    equal_lengths(vector_1.len(), vector_2.len())?;
    let selection = selection(similarity_measure)?;
    let seed = self::seed(seed)?;
    let result = py.allow_threads(|| {
        stats::vector_stats(&vector_1, &vector_2, selection.as_deref(), seed)
    });
    into_python(py, result)
}

/// Compute paired bootstrap statistics from native sequences or array buffers.
///
/// sample_size and number_of_bootstraps must be positive integers. With an
/// explicit seed, scores and intervals equal the JSON API's results. An optional
/// confidence_level strictly between 0 and 1 requests percentile intervals from
/// the full untrimmed distribution. Undefined results are None. Inputs are owned
/// snapshots, and the GIL is released while resampling and evaluating metrics.
#[pyfunction]
#[pyo3(signature = (x, y, sample_size, number_of_bootstraps, similarity_measure = None, *, seed = None, confidence_level = None))]
pub(crate) fn compute_bootstrapped_similarity_stats(
    py: Python<'_>,
    x: &PyAny,
    y: &PyAny,
    sample_size: &PyAny,
    number_of_bootstraps: &PyAny,
    similarity_measure: Option<&PyAny>,
    seed: Option<&PyAny>,
    confidence_level: Option<&PyAny>,
) -> PyResult<PyObject> {
    let x = python_index::vector(py, x, "x")?;
    let y = python_index::vector(py, y, "y")?;
    equal_lengths(x.len(), y.len())?;
    let sample_size = positive_size(sample_size, "sample_size")?;
    let number_of_bootstraps = positive_size(number_of_bootstraps, "number_of_bootstraps")?;
    let selection = selection(similarity_measure)?;
    let seed = self::seed(seed)?;
    let confidence_level = self::confidence_level(confidence_level)?;
    let result = py
        .allow_threads(|| match confidence_level {
            Some(level) => stats::compute_bootstrapped_similarity_stats_with_intervals(
                &x,
                &y,
                sample_size,
                number_of_bootstraps,
                selection.as_deref(),
                seed,
                level,
            ),
            None => Ok(stats::bootstrap_stats(
                &x,
                &y,
                sample_size,
                number_of_bootstraps,
                selection.as_deref(),
                seed,
            )),
        })
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    into_python(py, result)
}
