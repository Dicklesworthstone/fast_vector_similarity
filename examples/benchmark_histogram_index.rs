//! Same-process comparison of raw and reusable histogram search.
//! Run through the project's DSR quality workload, in the release profile.

use fast_vector_similarity::{batch_similarity, SimilarityIndex, SimilarityMeasure};
use ndarray::{Array1, Array2};
use rayon::ThreadPoolBuilder;
use std::{hint::black_box, time::Instant};

const ROWS: usize = 512;
const DIMENSIONS: usize = 1536;
const QUERIES: usize = 4;
const REPEATS: usize = 7;
const THREADS: usize = 2;
const SEED: u64 = 817;

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

fn main() {
    ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap()
        .install(run);
}

fn run() {
    let corpus = Array2::from_shape_fn((ROWS, DIMENSIONS), |(row, column)| {
        ((column * (row + 7) + column * column + row * 11) % 257) as f64 - 128.0
    });
    let queries: Vec<Array1<f64>> = (0..QUERIES)
        .map(|query| {
            Array1::from_shape_fn(DIMENSIONS, |column| {
                ((column * (query + 13) + column * column * (query + 1)) % 251) as f64
            })
        })
        .collect();
    println!("rows={ROWS} dimensions={DIMENSIONS} queries={QUERIES} repeats={REPEATS} threads={THREADS}");
    println!("construction excludes input cloning; search covers all four queries, excludes construction");
    println!("measure,construction_median_ms,raw_batch_median_ms,prepared_index_median_ms,speedup");

    for measure in [
        SimilarityMeasure::NormalizedMutualInformation,
        SimilarityMeasure::JensenShannonDependencyMeasure,
    ] {
        let index = SimilarityIndex::new(corpus.clone(), measure);
        // Warm both paths and verify exact values before timing. Each path
        // applies the same query sequence and original-row seeded streams.
        for query in &queries {
            let expected = batch_similarity(query, &corpus, measure, Some(SEED));
            let actual = index.scores(query, Some(SEED));
            for (actual, expected) in actual.iter().zip(expected) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }

        let raw = || {
            for query in &queries {
                black_box(batch_similarity(black_box(query), &corpus, measure, Some(SEED)));
            }
        };
        let prepared = || {
            for query in &queries {
                black_box(index.scores(black_box(query), Some(SEED)));
            }
        };
        let mut construction = Vec::new();
        let mut raw_samples = Vec::new();
        let mut prepared_samples = Vec::new();
        for repeat in 0..REPEATS {
            let owned = corpus.clone();
            let start = Instant::now();
            let constructed = black_box(SimilarityIndex::new(owned, measure));
            construction.push(start.elapsed().as_secs_f64() * 1000.0);
            drop(constructed);
            // Alternate order to reduce systematic first/second-path bias.
            for run_prepared in [repeat % 2 == 0, repeat % 2 != 0] {
                let start = Instant::now();
                if run_prepared {
                    prepared();
                    prepared_samples.push(start.elapsed().as_secs_f64() * 1000.0);
                } else {
                    raw();
                    raw_samples.push(start.elapsed().as_secs_f64() * 1000.0);
                }
            }
        }
        let raw_ms = median(raw_samples);
        let prepared_ms = median(prepared_samples);
        println!("{},{:.3},{:.3},{:.3},{:.3}", measure.as_str(), median(construction),
                 raw_ms, prepared_ms, raw_ms / prepared_ms);
    }
}
