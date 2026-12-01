//! Preparation-inclusive comparison of sparse streaming and its former path.
//!
//! Run through the repository's required DSR workflow:
//! cargo run --release --example benchmark_streaming_sparse
//!
//! Both paths receive the same pre-generated raw block, candidate selection,
//! and prepared queries. Fresh query accumulators are constructed before each
//! timing. The baseline copies and prepares the entire raw block, then calls
//! add_index_filtered; the new path calls add_block_filtered directly. Timing
//! includes candidate copying, preparation, filtered scoring, top-k merging,
//! and candidate destruction. Query construction, result destruction, fixture
//! generation, external I/O, and correctness assertions are excluded from both
//! paths. Reported coordinate/map bytes are structural counts, not measured
//! peak memory; metric caches, working storage, and allocator overhead differ.
//!
//! A fixed moderate workload exercises all six cached metrics. Warmup and every
//! measured result must agree bit for bit. Alternating five rounds report the
//! median and observed min/max, not confidence intervals or performance gates.

use fast_vector_similarity::{
    CandidateSelection, SearchOptions, SimilarityIndex, SimilarityMatch,
    SimilarityMeasure, StreamingTopKMany,
};
use ndarray::Array2;
use rayon::ThreadPoolBuilder;
use serde_json::json;
use std::{hint::black_box, mem::size_of, time::Instant};

const ROWS: usize = 2048;
const DIMENSIONS: usize = 512;
const QUERIES: usize = 16;
const SELECTED: usize = 12;
const K: usize = 8;
const REPEATS: usize = 5;
const THREADS: usize = 2;
const SEED: u64 = 817;

fn measure_path(
    full_preparation: bool,
    queries: &SimilarityIndex,
    corpus: &Array2<f64>,
    selection: &CandidateSelection,
) -> (f64, Vec<Vec<SimilarityMatch>>) {
    let mut stream = StreamingTopKMany::from_index(queries, K, Some(SEED));
    let options = SearchOptions { selection: Some(selection), ..SearchOptions::default() };
    let start = Instant::now();
    if full_preparation {
        // This reproduces the previous multi-query raw-block preparation:
        // own every candidate, cache every row, then apply the sparse filter.
        let prepared = SimilarityIndex::new(black_box(corpus).clone(), queries.measure());
        stream.add_index_filtered(&prepared, options, None).unwrap();
    } else {
        stream.add_block_filtered(black_box(corpus), options, None).unwrap();
    }
    black_box(&stream);
    let milliseconds = start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(stream.rows_seen(), ROWS);
    (milliseconds, stream.into_matches())
}

fn assert_parity(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index);
            assert_eq!(actual.score.to_bits(), expected.score.to_bits());
        }
    }
}

fn summary(mut samples: Vec<f64>) -> serde_json::Value {
    samples.sort_by(f64::total_cmp);
    json!({
        "median_ms": samples[samples.len() / 2],
        "min_ms": samples[0],
        "max_ms": samples[samples.len() - 1],
        "samples_ms": samples,
    })
}

fn run() {
    let mut state = 0x8ce3_715a_0d42_f6b9_u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    };
    let corpus = Array2::from_shape_fn((ROWS, DIMENSIONS), |_| next());
    let raw_queries = Array2::from_shape_fn((QUERIES, DIMENSIONS), |_| next());
    let selection = CandidateSelection::new(ROWS,
        (0..SELECTED).map(|index| index * (ROWS - 1) / (SELECTED - 1))).unwrap();
    println!("{}", json!({
        "benchmark": "streaming_sparse_preparation",
        "rows": ROWS, "dimensions": DIMENSIONS, "queries": QUERIES,
        "selected_rows": SELECTED, "k": K, "repeats": REPEATS,
        "threads": THREADS, "seed": SEED,
        "timing_includes": ["candidate copy", "candidate preparation", "filtered scoring",
            "top-k merge", "candidate destruction"],
        "timing_excludes": ["query construction", "fixture generation", "external I/O",
            "result destruction", "parity assertions"],
        "full_coordinate_copy_bytes": ROWS * DIMENSIONS * size_of::<f64>(),
        "sparse_coordinate_copy_bytes": SELECTED * DIMENSIONS * size_of::<f64>(),
        "sparse_id_map_bytes": SELECTED * size_of::<usize>(),
        "memory_note": "Structural copy/map sizes only; excludes metric caches and working storage",
    }));
    for measure in [SimilarityMeasure::CosineSimilarity,
        SimilarityMeasure::PearsonCorrelation, SimilarityMeasure::SpearmanRho,
        SimilarityMeasure::HoeffdingD, SimilarityMeasure::NormalizedMutualInformation,
        SimilarityMeasure::JensenShannonDependencyMeasure]
    {
        let queries = SimilarityIndex::new(raw_queries.clone(), measure);
        let (_, expected) = measure_path(true, &queries, &corpus, &selection);
        let (_, sparse) = measure_path(false, &queries, &corpus, &selection);
        assert_parity(&sparse, &expected);
        let mut full_samples = Vec::with_capacity(REPEATS);
        let mut sparse_samples = Vec::with_capacity(REPEATS);
        for repeat in 0..REPEATS {
            for full_preparation in [repeat % 2 == 0, repeat % 2 != 0] {
                let (milliseconds, actual) = measure_path(full_preparation, &queries, &corpus, &selection);
                assert_parity(&actual, &expected);
                if full_preparation { full_samples.push(milliseconds); }
                else { sparse_samples.push(milliseconds); }
            }
        }
        let full = summary(full_samples);
        let sparse = summary(sparse_samples);
        let speedup = full["median_ms"].as_f64().unwrap() / sparse["median_ms"].as_f64().unwrap();
        println!("{}", json!({
            "measure": measure.as_str(), "full_preparation": full,
            "sparse_preparation": sparse, "median_speedup": speedup,
            "bitwise_parity": true,
        }));
    }
}

fn main() {
    ThreadPoolBuilder::new().num_threads(THREADS).build().unwrap().install(run);
}
