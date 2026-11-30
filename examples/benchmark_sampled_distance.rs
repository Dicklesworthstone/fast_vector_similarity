//! Compare the sampled fast estimator with independent dense double centering.
//! Run through the project's DSR quality workload, in the release profile.
//! Dense timings are an algorithmic reference, not a previous-release baseline.

use fast_vector_similarity::{
    approximate_distance_correlation_with_rng, compute_bootstrapped_similarity_stats_seeded,
};
use ndarray::{Array1, Axis};
use rand::{rngs::StdRng, seq::IteratorRandom, SeedableRng};
use rayon::ThreadPoolBuilder;
use std::{hint::black_box, time::Instant};

const PAIRS: usize = 4;
const REPEATS: usize = 7;
const THREADS: usize = 2;
const SEED: u64 = 817;

fn dense_reference(x: &Array1<f64>, y: &Array1<f64>, seed: u64) -> f64 {
    let indices = (0..x.len()).choose_multiple(&mut StdRng::seed_from_u64(seed), x.len().min(1000));
    let x = x.select(Axis(0), &indices);
    let y = y.select(Axis(0), &indices);
    fn centered(values: &Array1<f64>) -> Vec<f64> {
        let n = values.len();
        let mut matrix: Vec<_> = values
            .iter()
            .flat_map(|&a| values.iter().map(move |&b| (a - b).abs()))
            .collect();
        let rows: Vec<f64> = matrix
            .chunks_exact(n)
            .map(|row| row.iter().sum::<f64>() / n as f64)
            .collect();
        let grand = rows.iter().sum::<f64>() / n as f64;
        for (i, row) in matrix.chunks_exact_mut(n).enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = *cell - rows[i] - rows[j] + grand;
            }
        }
        matrix
    }
    let x = centered(&x);
    let y = centered(&y);
    let (mut covariance, mut variance_x, mut variance_y) = (0.0, 0.0, 0.0);
    for (&a, &b) in x.iter().zip(&y) {
        covariance += a * b;
        variance_x += a * a;
        variance_y += b * b;
    }
    if variance_x == 0.0 || variance_y == 0.0 {
        return 0.0;
    }
    (covariance / variance_x.sqrt() / variance_y.sqrt())
        .clamp(0.0, 1.0)
        .sqrt()
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

fn fixtures(n: usize) -> Vec<(Array1<f64>, Array1<f64>)> {
    (0..PAIRS)
        .map(|pair| {
            let x = Array1::from_iter(
                (0..n).map(|i| ((i * (37 + pair) + i * i + pair * 11) % 541) as f64 / 540.0),
            );
            let y = Array1::from_iter(
                (0..n).map(|i| ((i * (29 + pair) + i * i * 3 + pair * 17) % 521) as f64 / 520.0),
            );
            (x, y)
        })
        .collect()
}

fn main() {
    ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap()
        .install(run);
}

fn run() {
    println!("pairs={PAIRS} repeats={REPEATS} threads={THREADS} max_sample=1000");
    println!("Both paths include paired reservoir sampling; dense is an independent oracle, not the previous implementation.");
    println!("source_dimensions,dense_median_ms,fast_median_ms,dense_over_fast");
    for n in [64, 256, 1000, 4096] {
        let pairs = fixtures(n);
        for (index, (x, y)) in pairs.iter().enumerate() {
            let seed = SEED + index as u64;
            let expected = dense_reference(x, y, seed);
            let actual =
                approximate_distance_correlation_with_rng(x, y, &mut StdRng::seed_from_u64(seed));
            assert!(
                (actual - expected).abs() < 2e-12,
                "expected {expected}, got {actual}"
            );
        }
        let mut dense_samples = Vec::new();
        let mut fast_samples = Vec::new();
        for repeat in 0..REPEATS {
            for fast in [repeat % 2 == 0, repeat % 2 != 0] {
                let start = Instant::now();
                for (index, (x, y)) in pairs.iter().enumerate() {
                    let seed = SEED + index as u64;
                    if fast {
                        black_box(approximate_distance_correlation_with_rng(
                            black_box(x),
                            black_box(y),
                            &mut StdRng::seed_from_u64(seed),
                        ));
                    } else {
                        black_box(dense_reference(black_box(x), black_box(y), seed));
                    }
                }
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                if fast {
                    fast_samples.push(elapsed);
                } else {
                    dense_samples.push(elapsed);
                }
            }
        }
        let dense = median(dense_samples);
        let fast = median(fast_samples);
        println!("{n},{dense:.3},{fast:.3},{:.3}", dense / fast);
    }

    let pairs = fixtures(4096);
    let (x, y) = &pairs[0];
    for selection in ["approximate_distance_correlation", "all"] {
        let mut timings = Vec::new();
        for _ in 0..REPEATS {
            let start = Instant::now();
            let result = compute_bootstrapped_similarity_stats_seeded(
                black_box(x),
                black_box(y),
                1000,
                64,
                Some(selection),
                SEED,
            );
            assert!(result["approximate_distance_correlation"]
                .as_f64()
                .unwrap()
                .is_finite());
            black_box(result);
            timings.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        println!(
            "bootstrap measure={selection} source=4096 sample=1000 replicates=64 median_ms={:.3}",
            median(timings)
        );
    }
}
