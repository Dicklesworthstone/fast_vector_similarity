//! File-backed silhouette statistics with native Python cluster labels.

use crate::{python_index, python_score_file::{block_rows, score_error}, python_stats};
use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString};
use std::io;
use std::path::PathBuf;

fn encode_labels<'py>(py: Python<'py>, labels: &PyAny) -> PyResult<(Vec<usize>, &'py PyDict)> {
    if labels.is_instance_of::<PyString>() || labels.is_instance_of::<PyBytes>() {
        return Err(PyValueError::new_err("labels must be a sequence of cluster labels"));
    }
    // Empty arrays still carry rank information; do not infer rank from their elements.
    match labels.getattr("shape") {
        Ok(shape) => {
            let shape: Vec<usize> = shape.extract()
                .map_err(|_| PyValueError::new_err("labels has an invalid array shape"))?;
            if shape.len() != 1 {
                return Err(PyValueError::new_err("labels must be one-dimensional"));
            }
        }
        Err(error) if error.is_instance_of::<PyAttributeError>(py) => {}
        Err(error) => return Err(error),
    }
    let groups = PyDict::new(py);
    let items = labels.iter()
        .map_err(|_| PyValueError::new_err("labels must be an iterable of cluster labels"))?;
    let mut ids = Vec::new();
    for (row, item) in items.enumerate() {
        let label = item?;
        let known = groups.get_item_with_error(label).map_err(|error| {
            if error.is_instance_of::<PyTypeError>(py) {
                PyValueError::new_err(format!("labels[{row}] must be hashable"))
            } else {
                error
            }
        })?;
        let id = match known {
            Some(value) => value.extract::<usize>()?,
            None => {
                let next = groups.len();
                groups.set_item(label, next)?;
                next
            }
        };
        ids.push(id);
    }
    Ok((ids, groups))
}

fn evaluate<T: Send>(
    py: Python<'_>, index_path: &PyAny, labels: &PyAny, block_size: Option<&PyAny>,
    seed: Option<&PyAny>,
    compute: impl FnOnce(PathBuf, &[usize], Option<u64>, usize) -> io::Result<T> + Send,
) -> PyResult<T> {
    let rows = block_rows(block_size, "block_rows")?;
    let seed = python_stats::seed(seed)?;
    let path = python_index::snapshot_path(py, index_path)?;
    let (ids, _) = encode_labels(py, labels)?;
    py.allow_threads(|| compute(path, &ids, seed, rows)).map_err(score_error)
}

/// Compute each row's silhouette from a prepared snapshot in bounded tiles.
/// Supply one hashable cluster label per original row. Singleton clusters
/// contribute zero. The calculation uses the index's pairwise distances.
/// With sample_indices, compute only those original rows against all clusters,
/// preserving requested order and duplicate IDs.
#[pyfunction]
#[pyo3(signature = (index_path, labels, *, block_rows=None, seed=None, sample_indices=None))]
pub(crate) fn silhouette_samples_file(
    py: Python<'_>, index_path: &PyAny, labels: &PyAny,
    block_rows: Option<&PyAny>, seed: Option<&PyAny>, sample_indices: Option<&PyAny>,
) -> PyResult<Vec<f64>> {
    let selected = sample_indices.filter(|value| !value.is_none())
        .map(|value| python_index::row_indices(value, "sample_indices")).transpose()?;
    evaluate(py, index_path, labels, block_rows, seed, |path, labels, seed, rows| {
        match selected {
            Some(indices) => crate::silhouette_samples_file_selected(path, labels, &indices, seed, rows),
            None => crate::silhouette_samples_file(path, labels, seed, rows),
        }
    })
}

/// Compute the mean of the per-row silhouettes without storing a distance matrix.
/// Hashable labels follow Python dictionary equality. The default block size is 128.
/// With sample_indices, average exact coefficients for selected original rows;
/// each selected row still uses every cluster member. Empty samples are invalid.
#[pyfunction]
#[pyo3(signature = (index_path, labels, *, block_rows=None, seed=None, sample_indices=None))]
pub(crate) fn silhouette_score_file(
    py: Python<'_>, index_path: &PyAny, labels: &PyAny,
    block_rows: Option<&PyAny>, seed: Option<&PyAny>, sample_indices: Option<&PyAny>,
) -> PyResult<f64> {
    let selected = sample_indices.filter(|value| !value.is_none())
        .map(|value| python_index::row_indices(value, "sample_indices")).transpose()?;
    evaluate(py, index_path, labels, block_rows, seed, |path, labels, seed, rows| {
        match selected {
            Some(indices) => crate::silhouette_score_file_selected(path, labels, &indices, seed, rows),
            None => crate::silhouette_score_file(path, labels, seed, rows),
        }
    })
}

/// Evaluate multiple cluster assignments against the same pairwise distances.
/// Pass one sequence of hashable labels per clustering, in snapshot row order.
/// Returns one mean silhouette per clustering, in the supplied order.
/// With sample_indices, share selected original rows and their distances across
/// every clustering. Full cluster populations still determine each coefficient;
/// repeated sample IDs contribute repeatedly to the mean. Empty samples fail.
#[pyfunction]
#[pyo3(signature = (index_path, labelings, *, block_rows=None, seed=None, sample_indices=None))]
pub(crate) fn silhouette_scores_file(
    py: Python<'_>, index_path: &PyAny, labelings: &PyAny,
    block_rows: Option<&PyAny>, seed: Option<&PyAny>, sample_indices: Option<&PyAny>,
) -> PyResult<Vec<f64>> {
    let rows = crate::python_score_file::block_rows(block_rows, "block_rows")?;
    let seed = python_stats::seed(seed)?;
    let selected = sample_indices.filter(|value| !value.is_none())
        .map(|value| python_index::row_indices(value, "sample_indices")).transpose()?;
    let path = python_index::snapshot_path(py, index_path)?;
    let partitions = labelings.iter()
        .map_err(|_| PyValueError::new_err("labelings must contain one label sequence per clustering"))?
        .map(|item| encode_labels(py, item?).map(|(ids, _)| ids)).collect::<PyResult<Vec<_>>>()?;
    py.allow_threads(|| match selected {
        Some(indices) => crate::silhouette_scores_file_selected(path, &partitions, &indices, seed, rows),
        None => crate::silhouette_scores_file(path, &partitions, seed, rows),
    }).map_err(score_error)
}

/// Return a dictionary mapping each hashable cluster label to its medoid.
/// The medoid minimizes total within-cluster distance; ties favor the lowest
/// row ID. A singleton represents itself. Only within-cluster pairs are scored.
#[pyfunction]
#[pyo3(signature = (index_path, labels, *, seed=None, block_rows=None))]
pub(crate) fn cluster_medoids_file(
    py: Python<'_>, index_path: &PyAny, labels: &PyAny, seed: Option<&PyAny>, block_rows: Option<&PyAny>,
) -> PyResult<PyObject> {
    let rows = crate::python_score_file::block_rows(block_rows, "block_rows")?;
    let seed = python_stats::seed(seed)?;
    let path = python_index::snapshot_path(py, index_path)?;
    let (ids, groups) = encode_labels(py, labels)?;
    let medoids = py.allow_threads(|| crate::cluster_medoids_file(path, &ids, seed, rows)).map_err(score_error)?;
    let result = PyDict::new(py);
    for (label, id) in groups.iter() {
        result.set_item(label, medoids[id.extract::<usize>()?])?;
    }
    Ok(result.into())
}

/// Fit k-medoids from distinct original row IDs or a count k. The default
/// limit is 100 alternating update rounds. Use zero for initial assignment only.
/// With k, init="random" samples uniformly and init="build" greedily minimizes
/// full-corpus assignment cost. BUILD can take O(k*n²) metric scores.
/// Returns a dict containing medoids, labels, inertia, iterations, converged,
/// and seed. Each label indexes the corresponding entry of medoids.
#[pyfunction]
#[pyo3(signature = (index_path, initial_medoids=None, *, k=None, max_iterations=None, block_rows=None, seed=None, init="random"))]
pub(crate) fn k_medoids_file(
    py: Python<'_>, index_path: &PyAny, initial_medoids: Option<&PyAny>, k: Option<&PyAny>,
    max_iterations: Option<&PyAny>, block_rows: Option<&PyAny>, seed: Option<&PyAny>, init: &str,
) -> PyResult<PyObject> {
    fit_k_medoids(py, index_path, initial_medoids, k, max_iterations, block_rows, seed, false, init)
}

/// Fit or refine k-medoids by globally replacing one medoid per round.
/// Supply distinct original row IDs, including medoids from k_medoids_file,
/// or use k for seeded initialization. The default limit is 100 swap rounds;
/// zero evaluates the initial assignment. Returns the same fields as
/// k_medoids_file. Converged means no single replacement improves inertia.
/// With k, init="build" chooses greedy representatives before the swap rounds;
/// init="random" retains uniform sampling. Explicit medoids need no BUILD step.
#[pyfunction]
#[pyo3(signature = (index_path, initial_medoids=None, *, k=None, max_iterations=None, block_rows=None, seed=None, init="random"))]
pub(crate) fn k_medoids_pam_file(
    py: Python<'_>, index_path: &PyAny, initial_medoids: Option<&PyAny>, k: Option<&PyAny>,
    max_iterations: Option<&PyAny>, block_rows: Option<&PyAny>, seed: Option<&PyAny>, init: &str,
) -> PyResult<PyObject> {
    fit_k_medoids(py, index_path, initial_medoids, k, max_iterations, block_rows, seed, true, init)
}

fn medoid_initialization(init: &str) -> PyResult<crate::MedoidInitialization> {
    match init {
        "random" => Ok(crate::MedoidInitialization::Random),
        "build" => Ok(crate::MedoidInitialization::Build),
        _ => Err(PyValueError::new_err("init must be 'random' or 'build'")),
    }
}

fn fit_k_medoids(
    py: Python<'_>, index_path: &PyAny, initial_medoids: Option<&PyAny>, k: Option<&PyAny>,
    max_iterations: Option<&PyAny>, block_rows: Option<&PyAny>, seed: Option<&PyAny>,
    use_pam: bool, init: &str,
) -> PyResult<PyObject> {
    let initialization = medoid_initialization(init)?;
    let rows = crate::python_score_file::block_rows(block_rows, "block_rows")?;
    let iterations = max_iterations.map_or(Ok(100), |value| python_index::nonnegative_size(value, "max_iterations"))?;
    let seed = python_stats::seed(seed)?;
    let path = python_index::snapshot_path(py, index_path)?;
    let fit = match (initial_medoids, k) {
        (Some(ids), None) => {
            if initialization == crate::MedoidInitialization::Build {
                return Err(PyValueError::new_err("init='build' requires k instead of initial_medoids"));
            }
            let initial = python_index::row_indices(ids, "initial_medoids")?;
            py.allow_threads(|| if use_pam {
                crate::k_medoids_pam_file(path, &initial, iterations, seed, rows)
            } else {
                crate::k_medoids_file(path, &initial, iterations, seed, rows)
            })
        }
        (None, Some(count)) => {
            let count = python_index::nonnegative_size(count, "k")?;
            py.allow_threads(|| if use_pam {
                crate::k_medoids_pam_file_with_init(path, count, iterations, seed, rows, initialization)
            } else {
                crate::k_medoids_file_with_init(path, count, iterations, seed, rows, initialization)
            })
        }
        _ => return Err(PyValueError::new_err("supply exactly one of initial_medoids and k")),
    }.map_err(score_error)?;
    let result = PyDict::new(py);
    result.set_item("medoids", fit.medoids)?;
    result.set_item("labels", fit.labels)?;
    result.set_item("inertia", fit.inertia)?;
    result.set_item("iterations", fit.iterations)?;
    result.set_item("converged", fit.converged)?;
    result.set_item("seed", fit.seed)?;
    Ok(result.into())
}

/// Choose greedy BUILD representatives using complete original-row objectives.
/// Return medoids in selection order, labels indexing those medoids, inertia,
/// and the metric seed. Ties favor the lowest original row ID; medoids own their
/// rows. This initializes representatives without claiming PAM convergence.
/// Requires 1 <= k <= n. For k < n all distinct distances must be finite; k=n
/// returns every row without pair scoring. Memory is bounded by row summaries
/// and prepared blocks; exhaustive BUILD can take O(k*n²) metric scores.
#[pyfunction]
#[pyo3(signature = (index_path, k, *, block_rows=None, seed=None))]
pub(crate) fn k_medoids_build_file(
    py: Python<'_>, index_path: &PyAny, k: &PyAny,
    block_rows: Option<&PyAny>, seed: Option<&PyAny>,
) -> PyResult<PyObject> {
    let k = python_index::nonnegative_size(k, "k")?;
    let rows = crate::python_score_file::block_rows(block_rows, "block_rows")?;
    let seed = python_stats::seed(seed)?;
    let path = python_index::snapshot_path(py, index_path)?;
    let fit = py.allow_threads(|| crate::k_medoids_build_file(path, k, seed, rows)).map_err(score_error)?;
    let result = PyDict::new(py);
    result.set_item("medoids", fit.medoids)?;
    result.set_item("labels", fit.labels)?;
    result.set_item("inertia", fit.inertia)?;
    result.set_item("seed", fit.seed)?;
    Ok(result.into())
}

/// Fit medoids on bounded samples and select by full-corpus assignment cost.
/// Each of sampling_rounds independent samples contains sample_size distinct
/// original rows; its PAM fit uses at most max_iterations swap rounds. Defaults
/// are 5 samples and 100 swap rounds. The returned sample_converged flag applies
/// only to the winning sample, not the full corpus. All labels index the sorted
/// original medoid IDs. Sampling and metric scores use separate seed streams.
/// init="build" greedily initializes each sample from its cached distances,
/// without extra metric scoring. init="random" uses its first k sampled rows.
#[pyfunction]
#[pyo3(signature = (index_path, k, sample_size, *, sampling_rounds=None, max_iterations=None, block_rows=None, seed=None, init="random"))]
pub(crate) fn k_medoids_clara_file(
    py: Python<'_>, index_path: &PyAny, k: &PyAny, sample_size: &PyAny,
    sampling_rounds: Option<&PyAny>, max_iterations: Option<&PyAny>,
    block_rows: Option<&PyAny>, seed: Option<&PyAny>, init: &str,
) -> PyResult<PyObject> {
    let initialization = medoid_initialization(init)?;
    let k = python_index::nonnegative_size(k, "k")?;
    let sample_size = python_index::nonnegative_size(sample_size, "sample_size")?;
    let rounds = sampling_rounds.map_or(Ok(5), |value| python_index::nonnegative_size(value, "sampling_rounds"))?;
    let iterations = max_iterations.map_or(Ok(100), |value| python_index::nonnegative_size(value, "max_iterations"))?;
    let rows = crate::python_score_file::block_rows(block_rows, "block_rows")?;
    let seed = python_stats::seed(seed)?;
    let path = python_index::snapshot_path(py, index_path)?;
    let fit = py.allow_threads(|| crate::k_medoids_clara_file_with_init(
        path, k, sample_size, rounds, iterations, seed, rows, initialization,
    )).map_err(score_error)?;
    let result = PyDict::new(py);
    result.set_item("medoids", fit.medoids)?;
    result.set_item("labels", fit.labels)?;
    result.set_item("inertia", fit.inertia)?;
    result.set_item("seed", fit.seed)?;
    result.set_item("best_round", fit.best_round)?;
    result.set_item("sampling_rounds", fit.sampling_rounds)?;
    result.set_item("sample_size", fit.sample_size)?;
    result.set_item("sample_inertia", fit.sample_inertia)?;
    result.set_item("sample_iterations", fit.sample_iterations)?;
    result.set_item("sample_converged", fit.sample_converged)?;
    Ok(result.into())
}
