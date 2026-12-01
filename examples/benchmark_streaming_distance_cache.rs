//! Compare prepared-query distance scans with per-block candidate marginal reuse.
//!
//! Run through the repository's DSR runner in release mode:
//! cargo run --release --example benchmark_streaming_distance_cache
//!
//! Both paths prepare queries once and rank the same immutable candidate index.
//! The reference calls top_k_index; the optimized path uses a fresh
//! StreamingTopKMany and one add_index. One worker isolates reuse from scheduling.
//! Timing includes query preparation, candidate work, bounded heaps, merging,
//! and cache destruction. Fixture/index construction and parity checks are
//! excluded. Medians are observations, not assertions about other workloads.

use fast_vector_similarity::{
    CandidateSelection, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure,
    StreamingTopKMany,
};
use ndarray::Array2;
use rayon::ThreadPoolBuilder;
use serde_json::json;
use std::hint::black_box;
use std::time::Instant;

const CANDIDATES: usize = 96;
const REPEATS: usize = 5;
const K: usize = 10;

fn fixture(rows: usize, dimensions: usize, seed: u64, tied: bool) -> Array2<f64> {
    let values: Vec<_> = (0..rows).flat_map(|row| {
        let mut state = seed.wrapping_add(row as u64);
        let mut values: Vec<_> = (0..dimensions)
            .map(|column| if tied { (column % 17) as f64 } else { column as f64 }).collect();
        for end in (1..dimensions).rev() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let position = ((state >> 32) % (end as u64 + 1)) as usize;
            values.swap(end, position);
        }
        values
    }).collect();
    Array2::from_shape_vec((rows, dimensions), values).unwrap()
}

fn same(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index);
            assert_eq!(actual.score.to_bits(), expected.score.to_bits());
        }
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn run() {
    for (measure, dimensions) in [
        (SimilarityMeasure::DistanceCorrelation, 1024),
        (SimilarityMeasure::ApproximateDistanceCorrelation, 768),
    ] {
        for tied in [false, true] {
            let candidates = SimilarityIndex::new(
                fixture(CANDIDATES, dimensions, 0x951a_5c4b_72e3_d80f, tied), measure,
            );
            let selection = CandidateSelection::new(CANDIDATES, (0..CANDIDATES).step_by(2)).unwrap();
            for filtered in [false, true] {
                for query_count in [1, 16] {
                    let queries = SimilarityIndex::new(
                        fixture(query_count, dimensions, 0x71d9_a7e4_b802_3d6f, tied), measure,
                    );
                    let exclusions: Vec<_> = (0..query_count)
                        .map(|row| Some((row * 2) % CANDIDATES)).collect();
                    let excluded = filtered.then_some(exclusions.as_slice());
                    let options = if filtered {
                        SearchOptions {
                            selection: Some(&selection), exclude_index: Some(0), min_score: Some(0.0),
                        }
                    } else { SearchOptions::default() };
                    let scan = |cached| {
                        if cached {
                            let mut stream = StreamingTopKMany::from_index(&queries, K, Some(381));
                            stream.add_index_filtered(&candidates, options, excluded).unwrap();
                            stream.into_matches()
                        } else {
                            candidates.top_k_index_filtered(
                                &queries, K, Some(381), options, excluded,
                            ).unwrap()
                        }
                    };
                    let expected = scan(false);
                    same(&scan(true), &expected);
                    let mut reference = Vec::with_capacity(REPEATS);
                    let mut cached = Vec::with_capacity(REPEATS);
                    for round in 0..REPEATS {
                        for use_cache in [round % 2 == 0, round % 2 != 0] {
                            let started = Instant::now();
                            let actual = scan(use_cache);
                            black_box(&actual);
                            let milliseconds = started.elapsed().as_secs_f64() * 1000.0;
                            same(&actual, &expected);
                            if use_cache { cached.push(milliseconds); }
                            else { reference.push(milliseconds); }
                        }
                    }
                    let reference_ms = median(&mut reference);
                    let cached_ms = median(&mut cached);
                    println!("{}", json!({
                        "benchmark": "streaming_distance_candidate_cache",
                        "measure": measure.as_str(),
                        "data": if tied { "17 tied values" } else { "unique shuffled values" },
                        "filter": if filtered { "every second row plus common and per-query exclusions" }
                            else { "unrestricted" },
                        "query_rows": query_count, "candidate_rows": CANDIDATES,
                        "selected_rows_before_exclusion": if filtered { selection.len() } else { CANDIDATES },
                        "dimensions": dimensions, "workers": 1, "k": K, "repeats": REPEATS,
                        "reference_top_k_index_median_ms": reference_ms,
                        "streaming_candidate_cache_median_ms": cached_ms,
                        "median_speedup": reference_ms / cached_ms,
                        "bitwise_parity": true,
                        "maximum_cached_marginals": if query_count > 1 { 32 } else { 0 },
                        "cache_storage": "at most 32 candidate marginals, independent of provided corpus size",
                    }));
                }
            }
        }
    }
}

fn main() {
    ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(run);
}
