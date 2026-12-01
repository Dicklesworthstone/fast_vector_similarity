//! Compare independent single-query streams with shared many-query streaming.
//!
//! Example (run through the repository's required DSR workflow):
//! cargo run --release --example benchmark_streaming_many --
//!     --queries 16 --rows 1024 --dimensions 512 --block-rows 256
//!     --repeats 5 --threads 4
//!
//! Checks all nine metrics against independently sorted full scores on a small
//! fixture. The timed cosine, Spearman, and Hoeffding corpora also receive
//! complete-score parity checks. Timing covers new query accumulators, candidate preparation,
//! scoring, top-k merging, and result destruction. Block generation, Python
//! conversion, and external I/O are excluded from both paths. Results are
//! measurements for these workloads, not performance thresholds.

use fast_vector_similarity::{
    batch_similarity, SimilarityMatch, SimilarityMeasure, StreamingTopK, StreamingTopKMany,
};
use ndarray::{s, Array2, Axis};
use rayon::ThreadPoolBuilder;
use std::{hint::black_box, time::Instant};

const SEED: u64 = 817;

struct Options {
    queries: usize,
    rows: usize,
    dimensions: usize,
    block_rows: usize,
    k: usize,
    repeats: usize,
    threads: usize,
}

fn options() -> Options {
    let mut options = Options {
        queries: 16,
        rows: 1024,
        dimensions: 512,
        block_rows: 256,
        k: 10,
        repeats: 5,
        threads: 4,
    };
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == "--help" || argument == "-h" {
            println!(
                "Options: --queries N --rows N --dimensions N --block-rows N --k N \
                 --repeats N --threads N"
            );
            println!(
                "Defaults: 16 queries, 1024 rows, 512 dimensions, blocks of 256, \
                 k=10, 5 repeats, 4 threads."
            );
            println!("Runs query counts 1, 2, and N, deduplicated and limited to --queries N.");
            std::process::exit(0);
        }
        let value: usize = args
            .next()
            .expect("every option requires an integer")
            .parse()
            .expect("option value must be a nonnegative integer");
        match argument.as_str() {
            "--queries" => options.queries = value,
            "--rows" => options.rows = value,
            "--dimensions" => options.dimensions = value,
            "--block-rows" => options.block_rows = value,
            "--k" => options.k = value,
            "--repeats" => options.repeats = value,
            "--threads" => options.threads = value,
            _ => panic!("unknown option: {argument}"),
        }
    }
    assert!(
        options.queries > 0
            && options.rows > 0
            && options.dimensions > 1
            && options.block_rows > 0
            && options.k > 0
            && options.repeats > 0
            && options.threads > 0,
        "all sizes must be positive; dimensions must exceed one"
    );
    options
}

fn independent_streams(
    queries: &Array2<f64>,
    blocks: &[Array2<f64>],
    k: usize,
    measure: SimilarityMeasure,
) -> Vec<Vec<SimilarityMatch>> {
    let mut streams: Vec<_> = queries
        .rows()
        .into_iter()
        .map(|query| StreamingTopK::new(query.to_owned(), k, measure, Some(SEED)))
        .collect();
    for block in blocks {
        for stream in &mut streams {
            stream.add_block(block).unwrap();
        }
    }
    streams
        .into_iter()
        .map(StreamingTopK::into_matches)
        .collect()
}

fn shared_stream(
    queries: &Array2<f64>,
    blocks: &[Array2<f64>],
    k: usize,
    measure: SimilarityMeasure,
) -> Vec<Vec<SimilarityMatch>> {
    let mut stream = StreamingTopKMany::new(queries.clone(), k, measure, Some(SEED));
    for block in blocks {
        stream.add_block(block).unwrap();
    }
    stream.into_matches()
}

// Materialize and fully sort every finite score, independent of the production
// bounded heaps and block merges. k = corpus rows checks every finite score.
fn reference(
    queries: &Array2<f64>,
    corpus: &Array2<f64>,
    measure: SimilarityMeasure,
) -> Vec<Vec<SimilarityMatch>> {
    queries
        .rows()
        .into_iter()
        .map(|query| {
            let mut ranked: Vec<_> =
                batch_similarity(&query.to_owned(), corpus, measure, Some(SEED))
                    .into_iter()
                    .enumerate()
                    .filter(|(_, score)| score.is_finite())
                    .map(|(index, score)| SimilarityMatch { index, score })
                    .collect();
            ranked.sort_by(|left, right| {
                right
                    .score
                    .partial_cmp(&left.score)
                    .unwrap()
                    .then_with(|| left.index.cmp(&right.index))
            });
            ranked
        })
        .collect()
}

fn assert_parity(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len(), "query count differs");
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len(), "finite match count differs");
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index, "ranked row ID differs");
            assert_eq!(
                actual.score.to_bits(),
                expected.score.to_bits(),
                "score differs for row {}",
                actual.index
            );
        }
    }
}

fn check_all_measures() {
    let queries = Array2::from_shape_fn((3, 37), |(row, column)| {
        ((column * (row + 5) + column * column + row * 3) % 19) as f64 - 9.0
    });
    let mut corpus = Array2::from_shape_fn((17, 37), |(row, column)| {
        ((column * (row + 3) + column * column + row * 7) % 23) as f64 - 11.0
    });
    corpus.row_mut(0).assign(&queries.row(0));
    corpus.row_mut(4).fill(0.0);
    corpus.row_mut(12).assign(&queries.row(0));
    let blocks = vec![
        corpus.slice(s![..3, ..]).to_owned(),
        Array2::zeros((0, corpus.ncols())),
        corpus.slice(s![3..9, ..]).to_owned(),
        corpus.slice(s![9.., ..]).to_owned(),
    ];
    for measure in SimilarityMeasure::ALL {
        let expected = reference(&queries, &corpus, measure);
        assert_parity(
            &independent_streams(&queries, &blocks, corpus.nrows(), measure),
            &expected,
        );
        assert_parity(
            &shared_stream(&queries, &blocks, corpus.nrows(), measure),
            &expected,
        );
    }
    println!("All nine metrics passed bit-for-bit full-score parity on a 3 x 17 x 37 fixture.");
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    let middle = samples.len() / 2;
    if samples.len() % 2 == 0 {
        (samples[middle - 1] + samples[middle]) / 2.0
    } else {
        samples[middle]
    }
}

fn main() {
    let options = options();
    ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()
        .unwrap()
        .install(|| run(&options));
}

fn run(options: &Options) {
    check_all_measures();

    let mut state = 0x8ce3_715a_0d42_f6b9_u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    };
    let corpus = Array2::from_shape_fn((options.rows, options.dimensions), |_| next());
    let queries = Array2::from_shape_fn((options.queries, options.dimensions), |_| next());
    let blocks: Vec<_> = corpus
        .axis_chunks_iter(Axis(0), options.block_rows)
        .map(|block| block.to_owned())
        .collect();
    let mut query_counts = vec![1, 2.min(options.queries), options.queries];
    query_counts.sort_unstable();
    query_counts.dedup();

    println!(
        "rows={} dimensions={} block_rows={} k={} repeats={} threads={}",
        options.rows,
        options.dimensions,
        options.block_rows,
        options.k,
        options.repeats,
        options.threads
    );
    println!(
        "Timing includes fresh accumulator construction and all candidate preparation/search."
    );
    println!("Pre-generated blocks exclude I/O and Python conversion from both paths.");
    println!("measure,queries,independent_streams_median_ms,shared_stream_median_ms,speedup");

    for measure in [
        SimilarityMeasure::CosineSimilarity,
        SimilarityMeasure::SpearmanRho,
        SimilarityMeasure::HoeffdingD,
    ] {
        for &count in &query_counts {
            let queries = queries.slice(s![..count, ..]).to_owned();
            let mut expected = reference(&queries, &corpus, measure);
            assert_parity(
                &independent_streams(&queries, &blocks, options.rows, measure),
                &expected,
            );
            assert_parity(
                &shared_stream(&queries, &blocks, options.rows, measure),
                &expected,
            );
            for matches in &mut expected {
                matches.truncate(options.k);
            }
            let independent = || independent_streams(&queries, &blocks, options.k, measure);
            let shared = || shared_stream(&queries, &blocks, options.k, measure);
            // Check/warm the actual bounded-k timed paths as well as all scores.
            assert_parity(&independent(), &expected);
            assert_parity(&shared(), &expected);

            let time = |run: &dyn Fn() -> Vec<Vec<SimilarityMatch>>| {
                let start = Instant::now();
                black_box(run());
                start.elapsed().as_secs_f64() * 1000.0
            };
            let mut independent_ms = Vec::with_capacity(options.repeats);
            let mut shared_ms = Vec::with_capacity(options.repeats);
            for repeat in 0..options.repeats {
                // Alternate ordering to limit systematic cache/CPU bias.
                if repeat % 2 == 0 {
                    independent_ms.push(time(&independent));
                    shared_ms.push(time(&shared));
                } else {
                    shared_ms.push(time(&shared));
                    independent_ms.push(time(&independent));
                }
            }
            let independent_ms = median(independent_ms);
            let shared_ms = median(shared_ms);
            println!(
                "{},{count},{independent_ms:.3},{shared_ms:.3},{:.3}",
                measure.as_str(),
                independent_ms / shared_ms
            );
        }
    }
    println!("Every timed workload also passed complete-score and top-k parity before timing.");
}
