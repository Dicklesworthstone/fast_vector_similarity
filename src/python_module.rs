//! Python extension entry point and JSON compatibility functions.

use crate::{
    batch_similarity, compute_bootstrapped_similarity_stats_with_intervals, stats,
    top_k_similarity_filtered, BootstrapIntervalError, CandidateSelection, SearchError,
    SearchOptions, SimilarityMeasure,
};
use crate::{
    python_components, python_cosine_lsh, python_cosine_lsh_file, python_cosine_lsh_file_queries,
    python_cosine_lsh_file_reranked,
    python_density, python_index,
    python_index_reader, python_index_writer, python_matrix_npy, python_medoid_model, python_pairwise, python_pairwise_edges,
    python_pairwise_file, python_score_edges, python_score_file, python_score_top_k,
    python_silhouette, python_stats, python_streaming,
};
use ndarray::{Array1, Array2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use serde_json::Value;

fn parse_json_params(json_params: &str) -> PyResult<Value> {
    let params: Value = serde_json::from_str(json_params)
        .map_err(|error| PyValueError::new_err(format!("Invalid JSON parameters: {error}")))?;
    if !params.is_object() {
        return Err(PyValueError::new_err("JSON parameters must be an object"));
    }
    Ok(params)
}

fn parse_similarity_measure(params: &Value) -> PyResult<Option<&str>> {
    match params.get("similarity_measure") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) if name == "all" => Ok(Some(name)),
        Some(Value::String(name)) => name.parse::<SimilarityMeasure>()
            .map(|_| Some(name.as_str()))
            .map_err(|error| PyValueError::new_err(error.to_string())),
        Some(_) => Err(PyValueError::new_err(
            "similarity_measure must be a supported measure name or 'all'",
        )),
    }
}

fn parse_seed(params: &Value) -> PyResult<Option<u64>> {
    match params.get("seed") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or_else(|| {
            PyValueError::new_err("seed must be an unsigned 64-bit integer")
        }),
    }
}

fn parse_confidence_level(params: &Value) -> PyResult<Option<f64>> {
    match params.get("confidence_level") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_f64()
            .filter(|level| level.is_finite() && *level > 0.0 && *level < 1.0)
            .map(Some)
            .ok_or_else(|| PyValueError::new_err(BootstrapIntervalError.to_string())),
    }
}

fn parse_vector(params: &Value, name: &str) -> PyResult<Array1<f64>> {
    let values = params[name].as_array().ok_or_else(|| {
        PyValueError::new_err(format!("{name} must be an array of finite numbers"))
    })?;
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_f64()
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    PyValueError::new_err(format!("{name}[{index}] must be a finite number"))
                })
        })
        .collect()
}

fn parse_positive_size(params: &Value, name: &str) -> PyResult<usize> {
    params[name]
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .filter(|&value| value > 0)
        .ok_or_else(|| PyValueError::new_err(format!("{name} must be a positive integer")))
}

fn check_vector_lengths(x: &Array1<f64>, y: &Array1<f64>) -> PyResult<()> {
    if x.len() != y.len() {
        return Err(PyValueError::new_err("Input vectors must have equal lengths"));
    }
    Ok(())
}

fn parse_candidates(params: &Value, dimensions: usize) -> PyResult<Array2<f64>> {
    let rows = params["candidates"].as_array().ok_or_else(|| {
        PyValueError::new_err("candidates must be an array of finite-number arrays")
    })?;
    let capacity = rows.len().checked_mul(dimensions).ok_or_else(|| {
        PyValueError::new_err("candidate matrix exceeds addressable memory")
    })?;
    // Validate every row shape before reserving the dense matrix. A malformed
    // matrix with many short rows must not allocate rows * query dimensions.
    for (row_index, row) in rows.iter().enumerate() {
        let row = row.as_array().ok_or_else(|| {
            PyValueError::new_err(format!("candidates[{row_index}] must be an array"))
        })?;
        if row.len() != dimensions {
            return Err(PyValueError::new_err(format!(
                "candidates[{row_index}] has {} dimensions; query has {dimensions}",
                row.len(),
            )));
        }
    }
    let mut values = Vec::with_capacity(capacity);
    for (row_index, row) in rows.iter().enumerate() {
        let row = row.as_array().expect("candidate row shape was validated");
        for (column, value) in row.iter().enumerate() {
            values.push(value.as_f64().filter(|value| value.is_finite()).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "candidates[{row_index}][{column}] must be a finite number",
                ))
            })?);
        }
    }
    Array2::from_shape_vec((rows.len(), dimensions), values)
        .map_err(|error| PyValueError::new_err(format!("Invalid candidate matrix: {error}")))
}

fn parse_top_k(params: &Value) -> PyResult<Option<usize>> {
    match params.get("top_k") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .map(Some)
            .ok_or_else(|| PyValueError::new_err("top_k must be a non-negative integer")),
    }
}

fn parse_search_index(value: &Value, name: &str) -> PyResult<usize> {
    value
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| PyValueError::new_err(format!("{name} must be a non-negative integer")))
}

fn parse_candidate_selection(params: &Value, rows: usize) -> PyResult<Option<CandidateSelection>> {
    let Some(value) = params.get("candidate_indices").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let values = value.as_array().ok_or_else(|| {
        PyValueError::new_err("candidate_indices must be an array of non-negative integers")
    })?;
    let indices = values
        .iter()
        .enumerate()
        .map(|(index, value)| parse_search_index(value, &format!("candidate_indices[{index}]")))
        .collect::<PyResult<Vec<_>>>()?;
    CandidateSelection::new(rows, indices)
        .map(Some)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

fn parse_search_exclusion(params: &Value) -> PyResult<Option<usize>> {
    params
        .get("exclude_index")
        .filter(|value| !value.is_null())
        .map(|value| parse_search_index(value, "exclude_index"))
        .transpose()
}

fn parse_min_score(params: &Value) -> PyResult<Option<f64>> {
    params
        .get("min_score")
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_f64()
                .filter(|score| score.is_finite())
                .ok_or_else(|| PyValueError::new_err("min_score must be a finite real number"))
        })
        .transpose()
}

#[pyfunction]
fn py_compute_vector_similarity_stats(py: Python, json_params: &str) -> PyResult<String> {
    let params = parse_json_params(json_params)?;
    let vector_1 = parse_vector(&params, "vector_1")?;
    let vector_2 = parse_vector(&params, "vector_2")?;
    check_vector_lengths(&vector_1, &vector_2)?;
    let similarity_measure = parse_similarity_measure(&params)?;
    let seed = parse_seed(&params)?;

    Ok(py.allow_threads(|| {
        stats::vector_stats(&vector_1, &vector_2, similarity_measure, seed).to_string()
    }))
}

#[pyfunction]
fn py_compute_bootstrapped_similarity_stats(py: Python, json_params: &str) -> PyResult<String> {
    let params = parse_json_params(json_params)?;
    let x = parse_vector(&params, "x")?;
    let y = parse_vector(&params, "y")?;
    check_vector_lengths(&x, &y)?;
    let sample_size = parse_positive_size(&params, "sample_size")?;
    let number_of_bootstraps = parse_positive_size(&params, "number_of_bootstraps")?;
    let similarity_measure = parse_similarity_measure(&params)?;
    let seed = parse_seed(&params)?;
    let confidence_level = parse_confidence_level(&params)?;

    py.allow_threads(|| {
        match confidence_level {
            Some(level) => compute_bootstrapped_similarity_stats_with_intervals(
                &x, &y, sample_size, number_of_bootstraps, similarity_measure, seed, level,
            ).map(|result| result.to_string()),
            None => Ok(stats::bootstrap_stats(
                &x, &y, sample_size, number_of_bootstraps, similarity_measure, seed,
            ).to_string()),
        }
    }).map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Score a query against candidate rows in one Python/Rust call. An optional
/// top_k selects bounded-storage ranking instead of returning every score.
#[pyfunction]
fn py_compute_batch_similarity_stats(py: Python, json_params: &str) -> PyResult<String> {
    let params = parse_json_params(json_params)?;
    let query = parse_vector(&params, "query")?;
    let candidates = parse_candidates(&params, query.len())?;
    let measure = match params.get("similarity_measure") {
        None | Some(Value::Null) => SimilarityMeasure::CosineSimilarity,
        Some(Value::String(name)) => name.parse::<SimilarityMeasure>()
            .map_err(|error| PyValueError::new_err(error.to_string()))?,
        Some(_) => return Err(PyValueError::new_err(
            "similarity_measure must name one supported measure",
        )),
    };
    let seed = parse_seed(&params)?;
    let top_k = parse_top_k(&params)?;
    let selection = parse_candidate_selection(&params, candidates.nrows())?;
    let options = SearchOptions {
        selection: selection.as_ref(),
        exclude_index: parse_search_exclusion(&params)?,
        min_score: parse_min_score(&params)?,
    };
    if top_k.is_none()
        && (selection.is_some() || options.exclude_index.is_some() || options.min_score.is_some())
    {
        return Err(PyValueError::new_err(
            "candidate_indices, exclude_index, and min_score require top_k",
        ));
    }

    py.allow_threads(|| -> Result<String, SearchError> {
        let mut result = serde_json::json!({
            "input_vector_dimensions": query.len(),
            "number_of_candidates": candidates.nrows(),
            "similarity_measure": measure.as_str(),
        });
        if let Some(k) = top_k {
            let matches: Vec<_> = top_k_similarity_filtered(
                &query, &candidates, k, measure, seed, options,
            )?
                .into_iter()
                .map(|entry| serde_json::json!({ "index": entry.index, "score": entry.score }))
                .collect();
            result["top_k"] = serde_json::json!(k);
            result["matches"] = serde_json::json!(matches);
        } else {
            result["scores"] = serde_json::json!(batch_similarity(&query, &candidates, measure, seed));
        }
        Ok(result.to_string())
    })
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pymodule]
fn fast_vector_similarity(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(python_components::connected_components_file, m)?)?;
    m.add_class::<python_components::PySingleLinkageForest>()?;
    m.add_function(wrap_pyfunction!(python_components::single_linkage_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_density::dbscan_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_density::dbscan_file_many, m)?)?;
    m.add_class::<python_index::PyCandidateSelection>()?;
    m.add_class::<python_index::PyCosineIndex>()?;
    m.add_class::<python_cosine_lsh::PyCosineLshIndex>()?;
    m.add_class::<python_cosine_lsh_file::PyCosineLshFileIndex>()?;
    m.add_class::<python_cosine_lsh_file_queries::PyCosineLshFileTopK>()?;
    m.add_class::<python_cosine_lsh_file_reranked::PyCosineLshFileRerankedTopK>()?;
    m.add_class::<python_cosine_lsh::PyCosineLshTopKRows>()?;
    m.add_class::<python_index::PySimilarityIndex>()?;
    m.add_class::<python_index_reader::PySimilarityIndexReader>()?;
    m.add_class::<python_index_writer::PySimilarityIndexWriter>()?;
    m.add_class::<python_streaming::PyStreamingTopK>()?;
    m.add_class::<python_streaming::PyStreamingTopKMany>()?;
    m.add_class::<python_pairwise::PyPairwiseChunks>()?;
    m.add_class::<python_pairwise_edges::PyPairwiseFileEdges>()?;
    m.add_function(wrap_pyfunction!(python_matrix_npy::write_score_matrix_npy, m)?)?;
    m.add_function(wrap_pyfunction!(python_matrix_npy::write_pairwise_matrix_npy, m)?)?;
    m.add_function(wrap_pyfunction!(python_matrix_npy::write_pairwise_condensed_npy, m)?)?;
    m.add_function(wrap_pyfunction!(python_silhouette::cluster_medoids_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_silhouette::k_medoids_build_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_silhouette::k_medoids_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_silhouette::k_medoids_pam_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_silhouette::k_medoids_clara_file, m)?)?;
    m.add_class::<python_medoid_model::PyMedoidModel>()?;
    m.add_class::<python_medoid_model::PyMedoidFilePredictions>()?;
    m.add_function(wrap_pyfunction!(python_silhouette::silhouette_samples_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_silhouette::silhouette_score_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_silhouette::silhouette_scores_file, m)?)?;
    m.add_class::<python_score_file::PyScoreFileTiles>()?;
    m.add_class::<python_score_top_k::PyScoreFileTopK>()?;
    m.add_class::<python_score_edges::PyScoreFileEdges>()?;
    m.add_class::<python_pairwise_file::PyPairwiseFileTiles>()?;
    m.add_function(wrap_pyfunction!(python_pairwise_file::pairwise_top_k_file, m)?)?;
    m.add_class::<python_pairwise_file::PyPairwiseFileTopK>()?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_distances, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_similarity_condensed, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_distances_condensed, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_similarity_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_distances_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_vector_similarity_stats, m)?)?;
    m.add_function(wrap_pyfunction!(python_stats::compute_vector_similarity_stats, m)?)?;
    m.add_function(wrap_pyfunction!(python_stats::compute_bootstrapped_similarity_stats, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_bootstrapped_similarity_stats, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_batch_similarity_stats, m)?)?;
    Ok(())
}
