//! Measure shared raw preparation for independently filtered query shortlists.
//!
//! Run through the repository's required DSR workflow, for example:
//! cargo run --release --example benchmark_streaming_shortlists --
//!   --queries 16 --rows 2048 --dimensions 257 --shortlist 128
//!   --k 10 --repeats 5 --threads 4
//!
//! Each timed workload first verifies exact ranked IDs and score bits against
//! independent single-query streams. Timings include fresh query preparation,
//! candidate preparation, scoring, selection, and result destruction. Fixture
//! generation and shortlist construction are excluded from both paths. Results
//! are measurements for this workload, never performance assertions.

use fast_vector_similarity::{
    CandidateSelection, SearchOptions, SimilarityMatch, SimilarityMeasure,
    StreamingTopK, StreamingTopKMany,
};
use ndarray::Array2;
use rayon::ThreadPoolBuilder;
use std::{collections::BTreeSet, hint::black_box, time::Instant};

const SEED: u64 = 719;

struct Config {
    queries: usize,
    rows: usize,
    dimensions: usize,
    shortlist: usize,
    k: usize,
    repeats: usize,
    threads: usize,
}

fn config() -> Config {
    let mut config = Config {
        queries: 16, rows: 2048, dimensions: 257, shortlist: 128,
        k: 10, repeats: 5, threads: 4,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if matches!(arg.as_str(), "-h" | "--help") {
            println!("Options: --queries N --rows N --dimensions N --shortlist N --k N --repeats N --threads N");
            println!("Defaults: 16 queries, 2048 rows, 257 dimensions, 128 candidates/query, k=10, 5 repeats, 4 threads.");
            std::process::exit(0);
        }
        let value: usize = args.next().expect("each option needs an integer")
            .parse().expect("option must be a nonnegative integer");
        match arg.as_str() {
            "--queries" => config.queries = value,
            "--rows" => config.rows = value,
            "--dimensions" => config.dimensions = value,
            "--shortlist" => config.shortlist = value,
            "--k" => config.k = value,
            "--repeats" => config.repeats = value,
            "--threads" => config.threads = value,
            _ => panic!("unknown option: {arg}"),
        }
    }
    assert!(config.queries > 0 && config.rows > 0 && config.dimensions >= 5
        && config.shortlist > 0 && config.k > 0 && config.repeats > 0 && config.threads > 0,
        "all counts must be positive and dimensions must be at least five");
    config.shortlist = config.shortlist.min(config.rows);
    config
}

fn independent(
    queries: &Array2<f64>, candidates: &Array2<f64>, options: &[SearchOptions<'_>],
    k: usize, measure: SimilarityMeasure,
) -> Vec<Vec<SimilarityMatch>> {
    queries.outer_iter().zip(options).map(|(query, &options)| {
        let mut stream = StreamingTopK::new(query.to_owned(), k, measure, Some(SEED));
        stream.add_block_filtered(candidates, options).unwrap();
        stream.into_matches()
    }).collect()
}

fn shared(
    queries: &Array2<f64>, candidates: &Array2<f64>, options: &[SearchOptions<'_>],
    k: usize, measure: SimilarityMeasure,
) -> Vec<Vec<SimilarityMatch>> {
    let mut stream = StreamingTopKMany::new(queries.clone(), k, measure, Some(SEED));
    stream.add_block_with_options(candidates, options, None).unwrap();
    stream.into_matches()
}

fn assert_bits(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index);
            assert_eq!(actual.score.to_bits(), expected.score.to_bits());
        }
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 0 { (values[middle - 1] + values[middle]) * 0.5 }
    else { values[middle] }
}

fn run(config: &Config) {
    let mut state = 0x528b_01ef_73a9_4d62_u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 32) % 257) as f64 - 128.0
    };
    let candidates = Array2::from_shape_fn((config.rows, config.dimensions), |_| next());
    let queries = Array2::from_shape_fn((config.queries, config.dimensions), |_| next());
    let shift = (config.shortlist / 16).max(1);
    let selections: Vec<_> = (0..config.queries).map(|query| {
        CandidateSelection::new(config.rows,
            (0..config.shortlist).map(|position| (position + query * shift) % config.rows),
        ).unwrap()
    }).collect();
    let options: Vec<_> = selections.iter().map(|selection| SearchOptions {
        selection: Some(selection),
        exclude_index: selection.indices().first().copied(),
        min_score: None,
    }).collect();
    let union: BTreeSet<_> = options.iter().flat_map(|option| {
        option.selection.unwrap().indices().iter().copied()
            .filter(move |row| option.exclude_index != Some(*row))
    }).collect();
    println!("queries={} rows={} dimensions={} shortlist={} unique_eligible_rows={} k={} repeats={} threads={}",
        config.queries, config.rows, config.dimensions, config.shortlist, union.len(),
        config.k, config.repeats, config.threads);
    println!("measure,independent_median_ms,shared_median_ms,speedup");
    for measure in [
        SimilarityMeasure::CosineSimilarity, SimilarityMeasure::SpearmanRho,
        SimilarityMeasure::HoeffdingD, SimilarityMeasure::NormalizedMutualInformation,
    ] {
        // Retain all selected rows once so parity checks every score, not just
        // the final winners. Verify/warm the actual timed k separately.
        assert_bits(&shared(&queries, &candidates, &options, config.shortlist, measure),
            &independent(&queries, &candidates, &options, config.shortlist, measure));
        let single = || independent(&queries, &candidates, &options, config.k, measure);
        let batch = || shared(&queries, &candidates, &options, config.k, measure);
        assert_bits(&batch(), &single());
        let time = |operation: &dyn Fn() -> Vec<Vec<SimilarityMatch>>| {
            let start = Instant::now();
            black_box(operation());
            start.elapsed().as_secs_f64() * 1000.0
        };
        let mut independent_ms = Vec::new();
        let mut shared_ms = Vec::new();
        for repeat in 0..config.repeats {
            if repeat % 2 == 0 {
                independent_ms.push(time(&single));
                shared_ms.push(time(&batch));
            } else {
                shared_ms.push(time(&batch));
                independent_ms.push(time(&single));
            }
        }
        let independent_ms = median(independent_ms);
        let shared_ms = median(shared_ms);
        println!("{},{independent_ms:.3},{shared_ms:.3},{:.3}", measure.as_str(), independent_ms / shared_ms);
    }
    println!("Every workload passed exact full-shortlist and top-k parity before timing.");
}

fn main() {
    let config = config();
    ThreadPoolBuilder::new().num_threads(config.threads).build().unwrap()
        .install(|| run(&config));
}
