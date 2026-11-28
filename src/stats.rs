//! Shared metric dispatch and reproducible, numerical bootstrap evaluation.

use crate::{
    approximate_distance_correlation_with_rng, cosine_similarity,
    compute_average_and_stdev_of_25th_to_75th_percentile_func, exact_hoeffdings_d_func,
    has_non_finite, jensen_shannon_dependency_measure_with_rng, kendall_tau, logical_values,
    normalized_mutual_information, spearman_rho,
};
use ndarray::Array1;
use rand::{
    distributions::{Distribution, Uniform},
    rngs::StdRng,
    SeedableRng,
};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::{error::Error, fmt, str::FromStr};

/// A supported similarity statistic, shared by scalar and bootstrap dispatch.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SimilarityMeasure {
    SpearmanRho,
    KendallTau,
    ApproximateDistanceCorrelation,
    JensenShannonDependencyMeasure,
    HoeffdingD,
    NormalizedMutualInformation,
    CosineSimilarity,
}

impl SimilarityMeasure {
    /// Every supported statistic, in a stable presentation order.
    pub const ALL: [Self; 7] = [
        Self::SpearmanRho,
        Self::KendallTau,
        Self::ApproximateDistanceCorrelation,
        Self::JensenShannonDependencyMeasure,
        Self::HoeffdingD,
        Self::NormalizedMutualInformation,
        Self::CosineSimilarity,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SpearmanRho => "spearman_rho",
            Self::KendallTau => "kendall_tau",
            Self::ApproximateDistanceCorrelation => "approximate_distance_correlation",
            Self::JensenShannonDependencyMeasure => "jensen_shannon_dependency_measure",
            Self::HoeffdingD => "hoeffding_d",
            Self::NormalizedMutualInformation => "normalized_mutual_information",
            Self::CosineSimilarity => "cosine_similarity",
        }
    }
}

impl fmt::Display for SimilarityMeasure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// An unrecognized metric name. `all` selects a collection, not one metric.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParseSimilarityMeasureError {
    name: String,
}

impl fmt::Display for ParseSimilarityMeasureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Unknown similarity measure {:?}; expected ",
            self.name
        )?;
        for (index, measure) in SimilarityMeasure::ALL.iter().enumerate() {
            if index > 0 {
                formatter.write_str(", ")?;
            }
            formatter.write_str(measure.as_str())?;
        }
        Ok(())
    }
}

impl Error for ParseSimilarityMeasureError {}

impl FromStr for SimilarityMeasure {
    type Err = ParseSimilarityMeasureError;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|measure| measure.as_str() == name)
            .ok_or_else(|| ParseSimilarityMeasureError {
                name: name.to_owned(),
            })
    }
}

// Named streams, rather than enum ordinals or RNG consumption order, keep a
// metric's draws unchanged when another metric is selected or added later.
const DISTANCE_STREAM: u64 = 0x6469_7374_616e_6365;
const JSD_STREAM: u64 = 0x6a73_645f_7368_7566;
const BOOTSTRAP_STREAM: u64 = 0x626f_6f74_7374_7261;
const SAMPLE_STREAM: u64 = 0x7361_6d70_6c65_5f69;

/// Derives a deterministic stream seed without depending on Rayon task order.
/// This is a statistical stream separator, not a cryptographic construction.
pub(crate) fn derive_seed(seed: u64, stream: u64, index: u64) -> u64 {
    fn mix(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
    mix(mix(seed ^ stream) ^ index.wrapping_add(0x9e37_79b9_7f4a_7c15))
}

/// Evaluates one typed measure, with optional reproducible randomness.
///
/// The same seed gives the same sampling/permutation stream in this library
/// version, independently of thread count and other selected measures. RNG
/// algorithms may change across dependency or library versions. Undefined
/// statistics return NaN; the inputs must have equal lengths.
pub fn score_similarity(
    x: &Array1<f64>,
    y: &Array1<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
) -> f64 {
    match measure {
        SimilarityMeasure::SpearmanRho => spearman_rho(&logical_values(x), &logical_values(y)),
        SimilarityMeasure::KendallTau => kendall_tau(&logical_values(x), &logical_values(y)),
        SimilarityMeasure::ApproximateDistanceCorrelation => {
            let seed = seed.unwrap_or_else(rand::random);
            let mut rng = StdRng::seed_from_u64(derive_seed(seed, DISTANCE_STREAM, 0));
            approximate_distance_correlation_with_rng(x, y, &mut rng)
        }
        SimilarityMeasure::JensenShannonDependencyMeasure => {
            let seed = seed.unwrap_or_else(rand::random);
            let mut rng = StdRng::seed_from_u64(derive_seed(seed, JSD_STREAM, 0));
            jensen_shannon_dependency_measure_with_rng(x, y, &mut rng)
        }
        SimilarityMeasure::HoeffdingD => exact_hoeffdings_d_func(x, y),
        SimilarityMeasure::NormalizedMutualInformation => normalized_mutual_information(x, y),
        SimilarityMeasure::CosineSimilarity => {
            cosine_similarity(&logical_values(x), &logical_values(y))
        }
    }
}

fn selected_measures(selection: Option<&str>) -> Vec<SimilarityMeasure> {
    match selection {
        None | Some("all") => SimilarityMeasure::ALL.to_vec(),
        // Keep the old Rust string API's metadata-only response for unknown
        // names. Typed callers and the Python boundary can reject them instead.
        Some(name) => name.parse().into_iter().collect(),
    }
}

pub(crate) fn vector_stats(
    x: &Array1<f64>,
    y: &Array1<f64>,
    selection: Option<&str>,
    seed: Option<u64>,
) -> Value {
    assert_eq!(x.len(), y.len());
    let invalid = x.is_empty() || has_non_finite(x.iter().chain(y.iter()));
    let seed = seed.unwrap_or_else(rand::random);
    let measures = selected_measures(selection);
    let scores: Vec<_> = measures
        .par_iter()
        .map(|&measure| {
            let score = if invalid {
                f64::NAN
            } else {
                score_similarity(x, y, measure, Some(seed))
            };
            (measure, score)
        })
        .collect();
    let mut result = json!({ "input_vector_dimensions": x.len() });
    for (measure, score) in scores {
        result[measure.as_str()] = json!(score);
    }
    result
}

pub(crate) fn bootstrap_stats(
    x: &Array1<f64>,
    y: &Array1<f64>,
    sample_size: usize,
    number_of_bootstraps: usize,
    selection: Option<&str>,
    seed: Option<u64>,
) -> Value {
    assert_eq!(x.len(), y.len());
    let measures = selected_measures(selection);
    let mut result = json!({
        "number_of_bootstraps": number_of_bootstraps,
        "sample_size": sample_size,
    });
    if measures.is_empty() {
        return result;
    }
    // Validate every source observation before sampling. Fewer than two
    // replicates cannot produce a summary, so avoid doing expensive work then.
    if x.is_empty()
        || sample_size == 0
        || number_of_bootstraps < 2
        || has_non_finite(x.iter().chain(y.iter()))
    {
        for measure in measures {
            result[measure.as_str()] = Value::Null;
            result[format!("stdev_{measure}")] = Value::Null;
        }
        return result;
    }

    let seed = seed.unwrap_or_else(rand::random);
    // A compact numerical matrix replaces a JSON object (and its string keys)
    // for every replicate. Each worker owns one disjoint row of scores.
    let slots = number_of_bootstraps
        .checked_mul(measures.len())
        .expect("bootstrap result size exceeds addressable memory");
    let mut scores = vec![f64::NAN; slots];
    let source_indices = Uniform::new(0, x.len());
    scores
        .par_chunks_mut(measures.len())
        .enumerate()
        .for_each(|(index, row)| {
            let replicate_seed = derive_seed(seed, BOOTSTRAP_STREAM, index as u64);
            let mut rng = StdRng::seed_from_u64(derive_seed(replicate_seed, SAMPLE_STREAM, 0));
            let mut sampled_x = Vec::with_capacity(sample_size);
            let mut sampled_y = Vec::with_capacity(sample_size);
            for _ in 0..sample_size {
                // One index for both coordinates preserves observation pairs.
                let source = source_indices.sample(&mut rng);
                sampled_x.push(x[source]);
                sampled_y.push(y[source]);
            }
            let sampled_x = Array1::from(sampled_x);
            let sampled_y = Array1::from(sampled_y);
            for (slot, &measure) in row.iter_mut().zip(&measures) {
                *slot = score_similarity(&sampled_x, &sampled_y, measure, Some(replicate_seed));
            }
        });

    for (column, measure) in measures.iter().enumerate() {
        let values = Array1::from_iter(scores.chunks_exact(measures.len()).map(|row| row[column]));
        let (mean, stdev) = compute_average_and_stdev_of_25th_to_75th_percentile_func(&values);
        result[measure.as_str()] = json!(mean);
        result[format!("stdev_{measure}")] = json!(stdev);
    }
    result
}
