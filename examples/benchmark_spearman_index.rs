//! Compare raw Rust batch scoring with a prepared Spearman index, without JSON
//! or Python conversion in either timed path. Construction is reported apart
//! from query latency; every output is checked before timing.
//!
//! Example: cargo run --release --example benchmark_spearman_index --
//!     --rows 1024 --dimensions 768 --queries 4 --repeats 9 --threads 4
//! Run through the repository's required DSR workflow.

use fast_vector_similarity::{batch_similarity, SimilarityIndex, SimilarityMeasure};
use ndarray::{Array1, Array2};
use rayon::ThreadPoolBuilder;
use std::hint::black_box;
use std::time::Instant;

struct Options {
    rows: usize,
    dimensions: usize,
    queries: usize,
    repeats: usize,
    threads: usize,
}

fn options() -> Options {
    let mut result = Options {
        rows: 1024,
        dimensions: 768,
        queries: 4,
        repeats: 9,
        threads: 4,
    };
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == "--help" || argument == "-h" {
            println!("Options: --rows N --dimensions N --queries N --repeats N --threads N");
            println!("Defaults: 1024 rows, 768 dimensions, 4 queries, 9 repeats, 4 threads.");
            std::process::exit(0);
        }
        let value: usize = args
            .next()
            .expect("every option requires an integer")
            .parse()
            .expect("option value must be a nonnegative integer");
        match argument.as_str() {
            "--rows" => result.rows = value,
            "--dimensions" => result.dimensions = value,
            "--queries" => result.queries = value,
            "--repeats" => result.repeats = value,
            "--threads" => result.threads = value,
            _ => panic!("unknown option: {argument}"),
        }
    }
    assert!(
        result.rows > 0
            && result.dimensions > 1
            && result.queries > 0
            && result.repeats > 0
            && result.threads > 0,
        "sizes must be positive; dimensions must exceed one"
    );
    result
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let middle = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

fn main() {
    let options = options();
    let pool = ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()
        .unwrap();
    pool.install(|| run(&options));
}

fn run(options: &Options) {
    let mut state = 0x8ce3_715a_0d42_f6b9_u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let corpus = Array2::from_shape_fn((options.rows, options.dimensions), |_| next());
    let queries: Vec<_> = (0..options.queries)
        .map(|_| Array1::from_iter((0..options.dimensions).map(|_| next())))
        .collect();

    let copy_start = Instant::now();
    let owned_corpus = corpus.clone();
    let copy_ms = copy_start.elapsed().as_secs_f64() * 1000.0;
    let build_start = Instant::now();
    let index = SimilarityIndex::new(owned_corpus, SimilarityMeasure::SpearmanRho);
    let prepare_ms = build_start.elapsed().as_secs_f64() * 1000.0;

    for query in &queries {
        let raw = batch_similarity(query, &corpus, SimilarityMeasure::SpearmanRho, None);
        let prepared = index.scores(query, None);
        assert_eq!(raw.len(), prepared.len());
        for (&a, &b) in raw.iter().zip(&prepared) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "prepared score differs from raw batch"
            );
        }
    }

    let raw = || {
        for query in &queries {
            black_box(batch_similarity(
                black_box(query),
                black_box(&corpus),
                SimilarityMeasure::SpearmanRho,
                None,
            ));
        }
    };
    let prepared = || {
        for query in &queries {
            black_box(index.scores(black_box(query), None));
        }
    };
    raw();
    prepared();
    let mut raw_ms = Vec::with_capacity(options.repeats);
    let mut prepared_ms = Vec::with_capacity(options.repeats);
    let measure = |run: &dyn Fn()| {
        let start = Instant::now();
        run();
        start.elapsed().as_secs_f64() * 1000.0 / options.queries as f64
    };
    for repeat in 0..options.repeats {
        // Alternate execution order to avoid systematically giving one path
        // the warmer cache or the first slice of shared CPU time.
        if repeat % 2 == 0 {
            raw_ms.push(measure(&raw));
            prepared_ms.push(measure(&prepared));
        } else {
            prepared_ms.push(measure(&prepared));
            raw_ms.push(measure(&raw));
        }
    }
    let raw_median = median(&mut raw_ms);
    let prepared_median = median(&mut prepared_ms);
    println!(
        "Spearman: {} rows x {} dimensions; {} queries, {} repeats, {} Rayon threads",
        options.rows, options.dimensions, options.queries, options.repeats, options.threads
    );
    println!(
        "All {} scores matched bit-for-bit before timing.",
        options.rows * options.queries
    );
    println!("Corpus copy: {copy_ms:.3} ms; rank preparation: {prepare_ms:.3} ms");
    println!("Raw Rust batch median: {raw_median:.3} ms/query");
    println!("Prepared index median: {prepared_median:.3} ms/query");
    println!(
        "Prepared speedup over raw batch: {:.2}x",
        raw_median / prepared_median
    );
    println!("Both paths prepare each query once; only raw batch ranks corpus rows on each call.");
}
