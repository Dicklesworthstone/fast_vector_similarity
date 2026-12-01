//! Compare overlapping and disjoint distance shortlists against independent queries.
//!
//! Execute through DSR in release mode:
//! cargo run --release --example benchmark_streaming_shortlist_distance_cache -- --repeats 3
//!
//! The default single worker isolates candidate reuse from thread scheduling.
//! Both paths own fresh query preparations, search the same immutable prepared
//! corpus, and apply identical local/global exclusions and thresholds. The
//! independent reference uses one StreamingTopK per query. Fixture/index/filter
//! construction and exact-bit parity checks are outside timed regions; query
//! preparation, scoring, heaps and result destruction are included.

use fast_vector_similarity::{
    CandidateSelection, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure,
    StreamingTopK, StreamingTopKMany,
};
use ndarray::Array2;
use rayon::ThreadPoolBuilder;
use serde_json::json;
use std::hint::black_box;
use std::time::Instant;

struct Config {
    queries: usize,
    shortlist: usize,
    dimensions: usize,
    repeats: usize,
    threads: usize,
}

fn fixture(rows: usize, dimensions: usize, seed: u64) -> Array2<f64> {
    let mut values = Vec::with_capacity(rows * dimensions);
    for row in 0..rows {
        let start = values.len();
        values.extend((0..dimensions).map(|column| column as f64));
        let mut state = seed.wrapping_add(row as u64);
        for end in (1..dimensions).rev() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let position = ((state >> 32) % (end as u64 + 1)) as usize;
            values.swap(start + end, start + position);
        }
    }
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

fn run(config: &Config) {
    let rows = config.queries.checked_mul(config.shortlist).expect("candidate row count overflows");
    let k = 10.min(config.shortlist);
    for (measure, dimensions) in [
        (SimilarityMeasure::DistanceCorrelation, config.dimensions),
        (SimilarityMeasure::DistanceCorrelation, config.dimensions.min(31)),
        (SimilarityMeasure::ApproximateDistanceCorrelation, config.dimensions.min(768)),
    ] {
        let candidates = SimilarityIndex::new(fixture(rows, dimensions, 0x813c_2d9a), measure);
        let queries = SimilarityIndex::new(fixture(config.queries, dimensions, 0x629a_4b17), measure);
        for overlapping in [true, false] {
            let selected: Vec<_> = (0..config.queries).map(|query| {
                let start = if overlapping { query * 3 % rows } else { query * config.shortlist };
                CandidateSelection::new(rows, (0..config.shortlist).map(|within| (start + within) % rows)).unwrap()
            }).collect();
            let exclusions: Vec<_> = selected.iter().map(|selection| Some(selection.indices()[0])).collect();
            let options: Vec<_> = selected.iter().map(|selection| SearchOptions {
                selection: Some(selection), exclude_index: Some(0), min_score: Some(0.0),
            }).collect();
            let reference_selected: Vec<_> = selected.iter().zip(&exclusions).map(|(selection, &excluded)| {
                CandidateSelection::new(rows, selection.indices().iter().copied()
                    .filter(|&row| excluded != Some(row))).unwrap()
            }).collect();
            let reference_options: Vec<_> = reference_selected.iter().map(|selection| SearchOptions {
                selection: Some(selection), exclude_index: Some(0), min_score: Some(0.0),
            }).collect();
            let mut uses = vec![0; rows];
            for (query, selection) in selected.iter().enumerate() {
                for &row in selection.indices() {
                    if row != 0 && exclusions[query] != Some(row) { uses[row] += 1; }
                }
            }
            let scan = |cached: bool| {
                if cached {
                    let mut stream = StreamingTopKMany::from_index(&queries, k, Some(381));
                    stream.add_index_with_options(&candidates, &options, Some(&exclusions)).unwrap();
                    stream.into_matches()
                } else {
                    (0..config.queries).map(|query| {
                        let mut stream = StreamingTopK::from_index(&queries, query, k, Some(381)).unwrap();
                        stream.add_index_filtered(&candidates, reference_options[query]).unwrap();
                        stream.into_matches()
                    }).collect()
                }
            };
            let expected = scan(false);
            same(&scan(true), &expected);
            let mut independent = Vec::with_capacity(config.repeats);
            let mut cached = Vec::with_capacity(config.repeats);
            for round in 0..config.repeats {
                for use_cache in [round % 2 == 0, round % 2 != 0] {
                    let started = Instant::now();
                    black_box(scan(use_cache));
                    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                    if use_cache { cached.push(elapsed); } else { independent.push(elapsed); }
                }
            }
            let independent_ms = median(&mut independent);
            let cached_ms = median(&mut cached);
            println!("{}", json!({
                "benchmark": "streaming_shortlist_distance_cache",
                "measure": measure.as_str(), "dimensions": dimensions,
                "shortlists": if overlapping { "overlapping" } else { "disjoint" },
                "query_rows": config.queries, "candidate_rows": rows,
                "shortlist_rows_before_exclusions": config.shortlist,
                "eligible_union_rows": uses.iter().filter(|&&count| count != 0).count(),
                "reused_candidate_rows": uses.iter().filter(|&&count| count > 1).count(),
                "eligible_query_candidate_pairs": uses.iter().sum::<usize>(),
                "k": k, "workers": config.threads, "repeats": config.repeats,
                "independent_single_query_median_ms": independent_ms,
                "shared_shortlist_median_ms": cached_ms,
                "median_speedup": independent_ms / cached_ms,
                "bitwise_parity": true,
                "maximum_cached_marginals": 32,
                "cache_storage": "32 candidate marginals plus O(query_rows) cursor and membership metadata",
            }));
        }
    }
}

fn main() {
    let mut config = Config { queries: 16, shortlist: 32, dimensions: 1024, repeats: 3, threads: 1 };
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        if flag == "--help" {
            println!("--queries N --shortlist N --dimensions N --repeats N --threads N");
            return;
        }
        let value: usize = args.next().unwrap_or_else(|| panic!("missing value for {flag}"))
            .parse().unwrap_or_else(|_| panic!("expected a positive integer for {flag}"));
        assert!(value != 0, "{flag} must be positive");
        match flag.as_str() {
            "--queries" => config.queries = value,
            "--shortlist" => config.shortlist = value,
            "--dimensions" => config.dimensions = value,
            "--repeats" => config.repeats = value,
            "--threads" => config.threads = value,
            _ => panic!("unknown argument {flag}"),
        }
    }
    assert!(config.dimensions >= 2, "--dimensions must be at least two");
    ThreadPoolBuilder::new().num_threads(config.threads).build().unwrap().install(|| run(&config));
}

