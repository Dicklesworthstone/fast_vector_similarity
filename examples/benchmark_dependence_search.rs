//! Reproducible single-worker comparison of repeated dependence searches.
//!
//! Run this release-mode example through the repository's DSR quality runner.
//! It compares the current scalar API, one-shot batch search, and an already
//! constructed index. Every path must first produce exactly the same scores.
//! Corpus construction is timed separately, excluding the input matrix copy.
//! Results are JSON lines with medians; they are workload observations, not
//! performance assertions. Candidate arrays for the scalar loop are allocated
//! before timing so its baseline does not include avoidable per-row copying.

use fast_vector_similarity::{
    batch_similarity, score_similarity, SimilarityIndex, SimilarityMeasure,
};
use ndarray::{Array1, Array2};
use rayon::ThreadPoolBuilder;
use serde_json::json;
use std::hint::black_box;
use std::time::Instant;

const ROWS: usize = 64;
const DIMENSIONS: usize = 2048;
const ROUNDS: usize = 9;
const SCANS_PER_ROUND: usize = 3;

fn shuffled_values(mut state: u64, tied: bool) -> Vec<f64> {
    let mut values: Vec<_> = (0..DIMENSIONS)
        .map(|value| if tied { (value % 17) as f64 } else { value as f64 })
        .collect();
    for end in (1..values.len()).rev() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let position = ((state >> 32) % (end as u64 + 1)) as usize;
        values.swap(end, position);
    }
    values
}

fn fixture(tied: bool) -> (Array1<f64>, Array2<f64>) {
    let query = Array1::from(shuffled_values(0x71d9_a7e4_b802_3d6f, tied));
    let values = (0..ROWS)
        .flat_map(|row| shuffled_values(0x951a_5c4b_72e3_d80f_u64.wrapping_add(row as u64), tied))
        .collect();
    let candidates = Array2::from_shape_vec((ROWS, DIMENSIONS), values).unwrap();
    (query, candidates)
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn exact_scores(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert_eq!(actual.to_bits(), expected.to_bits(), "search changed a scalar score");
    }
}

fn run_case(measure: SimilarityMeasure, tied: bool) {
    let (query, candidates) = fixture(tied);
    let raw_rows: Vec<_> = candidates.outer_iter().map(|row| row.to_owned()).collect();
    let scalar = || {
        raw_rows.iter()
            .map(|candidate| score_similarity(black_box(&query), black_box(candidate), measure, None))
            .collect::<Vec<_>>()
    };

    let mut construction = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let owned = candidates.clone();
        let started = Instant::now();
        let index = SimilarityIndex::new(black_box(owned), measure);
        construction.push(started.elapsed().as_secs_f64() * 1000.0);
        black_box(index);
    }
    let index = SimilarityIndex::new(candidates.clone(), measure);
    let score = |path: usize| match path {
        0 => scalar(),
        1 => batch_similarity(black_box(&query), black_box(&candidates), measure, None),
        2 => index.scores(black_box(&query), None),
        _ => unreachable!(),
    };
    let expected = scalar();
    exact_scores(&score(1), &expected);
    exact_scores(&score(2), &expected);
    for _ in 0..2 {
        for path in 0..3 {
            black_box(score(path));
        }
    }

    let mut samples = [Vec::new(), Vec::new(), Vec::new()];
    for round in 0..ROUNDS {
        // Rotate the order to avoid always giving one path the same position.
        for position in 0..3 {
            let path = (round + position) % 3;
            let started = Instant::now();
            for _ in 0..SCANS_PER_ROUND {
                black_box(score(path));
            }
            samples[path].push(started.elapsed().as_secs_f64() * 1000.0 / SCANS_PER_ROUND as f64);
        }
    }
    let [scalar_ms, batch_ms, prepared_ms] = samples.map(median);
    println!("{}", json!({
        "measure": measure.as_str(),
        "data": if tied { "17 tied values" } else { "unique shuffled values" },
        "rows": ROWS,
        "dimensions": DIMENSIONS,
        "workers": 1,
        "rounds": ROUNDS,
        "scans_per_round": SCANS_PER_ROUND,
        "exact_scalar_score_bits": true,
        "index_build_median_ms_excluding_input_copy": median(construction),
        "scalar_scan_median_ms": scalar_ms,
        "batch_scan_median_ms": batch_ms,
        "prepared_index_scan_median_ms": prepared_ms,
        "batch_speedup_over_scalar": scalar_ms / batch_ms,
        "prepared_index_speedup_over_scalar": scalar_ms / prepared_ms,
    }));
}

fn main() {
    ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        for measure in [SimilarityMeasure::HoeffdingD, SimilarityMeasure::DistanceCorrelation] {
            for tied in [false, true] {
                run_case(measure, tied);
            }
        }
    });
}
