//! Measure candidate-marginal reuse in saved full-distance-correlation tiles.
//!
//! Run in release mode through the repository's required DSR workflow:
//! cargo run --release --example benchmark_prepared_distance_tiles
//!
//! Every sample uses one complete query block and one complete candidate block.
//! The reference loads both snapshots and calls candidate.scores_index(query),
//! whose raw-candidate scoring prepares candidate marginals for each query.
//! ScoreFileTiles reads the same snapshots at exactly those block sizes. Thus
//! both paths prepare each query once: the reference does not artificially
//! repeat query preparation that file tiles already reused before this change.
//! Timing includes file opens, decoding and checksum validation, query and
//! candidate work, the score matrix, and input/cache destruction. Fixture and
//! snapshot generation, result destruction, and parity checks are excluded.
//!
//! The one-query case exercises the unchanged candidate path; multiple queries
//! can amortize one candidate marginal cache per tile. Five warmed alternating
//! rounds report actual medians and observed spread, not a performance gate.
//! Additional cache bytes are logical payload estimates, not measured peak RAM.

use fast_vector_similarity::{ScoreFileTiles, SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use rayon::ThreadPoolBuilder;
use serde_json::json;
use std::{fs, hint::black_box, mem::size_of, path::{Path, PathBuf}, time::Instant};

const CANDIDATES: usize = 64;
const DIMENSIONS: usize = 1024;
const REPEATS: usize = 5;
const THREADS: usize = 2;
const SEED: u64 = 817;

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "fvs-benchmark-prepared-distance-{}", std::process::id(),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn shuffled_values(mut state: u64, tied: bool) -> Vec<f64> {
    let mut values: Vec<_> = (0..DIMENSIONS)
        .map(|value| if tied { (value % 17) as f64 } else { value as f64 }).collect();
    for end in (1..values.len()).rev() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let position = ((state >> 32) % (end as u64 + 1)) as usize;
        values.swap(end, position);
    }
    values
}

fn fixture(rows: usize, seed: u64, tied: bool) -> Array2<f64> {
    let coordinates: Vec<_> = (0..rows)
        .flat_map(|row| shuffled_values(seed.wrapping_add(row as u64), tied)).collect();
    Array2::from_shape_vec((rows, DIMENSIONS), coordinates).unwrap()
}

fn raw_candidate_reference(query_path: &Path, candidate_path: &Path) -> Array2<f64> {
    let queries = SimilarityIndex::load(query_path).unwrap();
    let candidates = SimilarityIndex::load(candidate_path).unwrap();
    candidates.scores_index(&queries, Some(SEED)).unwrap()
}

fn cached_tile(query_path: &Path, candidate_path: &Path, queries: usize) -> Array2<f64> {
    let mut tiles = ScoreFileTiles::open(
        query_path, candidate_path, Some(SEED), queries, CANDIDATES,
    ).unwrap();
    let (row, column, values) = tiles.next().unwrap().unwrap();
    assert_eq!((row, column), (0, 0));
    assert!(tiles.is_validated() && tiles.is_closed());
    assert!(tiles.next().is_none());
    values
}

fn same(actual: &Array2<f64>, expected: &Array2<f64>) {
    assert_eq!(actual.dim(), expected.dim());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
            "score bits changed: {actual:?} != {expected:?}");
    }
}

fn summary(mut milliseconds: Vec<f64>) -> serde_json::Value {
    milliseconds.sort_by(f64::total_cmp);
    json!({
        "median_ms": milliseconds[milliseconds.len() / 2],
        "min_ms": milliseconds[0],
        "max_ms": milliseconds[milliseconds.len() - 1],
        "samples_ms": milliseconds,
    })
}

fn run() {
    let directory = TestDir::new();
    let query_path = directory.0.join("queries.fvs");
    let candidate_path = directory.0.join("candidates.fvs");
    println!("{}", json!({
        "benchmark": "prepared_distance_file_tiles",
        "measure": SimilarityMeasure::DistanceCorrelation.as_str(),
        "candidate_rows": CANDIDATES, "dimensions": DIMENSIONS,
        "threads": THREADS, "repeats": REPEATS, "seed": SEED,
        "tile_layout": "one full query block and one full candidate block per sample",
        "reference": "load both snapshots, then candidate.scores_index(query, seed)",
        "optimized": "ScoreFileTiles on the same snapshots with exact corpus-sized blocks",
        "timing_includes": ["file opens", "decoding/checksum validation", "query preparation",
            "candidate preparation and scoring", "score output", "input/cache destruction"],
        "timing_excludes": ["fixture/snapshot generation", "result destruction", "parity checks"],
        "bounds": "Warm filesystem cache; moderate complete tiles; not a cold-storage benchmark",
    }));
    for tied in [false, true] {
        SimilarityIndex::new(fixture(CANDIDATES, 0x951a_5c4b_72e3_d80f, tied),
            SimilarityMeasure::DistanceCorrelation).save(&candidate_path).unwrap();
        for queries in [1, 16] {
            SimilarityIndex::new(fixture(queries, 0x71d9_a7e4_b802_3d6f, tied),
                SimilarityMeasure::DistanceCorrelation).save(&query_path).unwrap();
            let expected = raw_candidate_reference(&query_path, &candidate_path);
            same(&cached_tile(&query_path, &candidate_path, queries), &expected);
            let mut reference_samples = Vec::with_capacity(REPEATS);
            let mut cached_samples = Vec::with_capacity(REPEATS);
            for round in 0..REPEATS {
                for cached in [round % 2 == 0, round % 2 != 0] {
                    let start = Instant::now();
                    let actual = if cached { cached_tile(&query_path, &candidate_path, queries) }
                        else { raw_candidate_reference(&query_path, &candidate_path) };
                    black_box(&actual);
                    let milliseconds = start.elapsed().as_secs_f64() * 1000.0;
                    same(&actual, &expected);
                    if cached { cached_samples.push(milliseconds); }
                    else { reference_samples.push(milliseconds); }
                }
            }
            let reference = summary(reference_samples);
            let cached = summary(cached_samples);
            let speedup = reference["median_ms"].as_f64().unwrap() / cached["median_ms"].as_f64().unwrap();
            // All fixture rows are finite and nonconstant. A cached candidate
            // owns f64 values, usize sort order, and two-f64 distance-row sums.
            // Tie groups add two usize positions each. Container capacity,
            // metadata, query caches and temporary worker scratch are excluded.
            let cached_rows = if queries > 1 { CANDIDATES } else { 0 };
            let marginal_payload = cached_rows * DIMENSIONS * (3 * size_of::<f64>() + size_of::<usize>());
            let tie_payload = cached_rows * if tied { 17 * 2 * size_of::<usize>() } else { 0 };
            println!("{}", json!({
                "data": if tied { "17 tied values" } else { "unique shuffled values" },
                "query_rows": queries, "candidate_rows": CANDIDATES,
                "query_block_rows": queries, "candidate_block_rows": CANDIDATES,
                "raw_candidate_reference": reference, "cached_file_tile": cached,
                "median_speedup": speedup, "bitwise_or_nan_parity": true,
                "additional_candidate_cache_rows": cached_rows,
                "candidate_marginal_logical_payload_bytes": marginal_payload,
                "candidate_tie_group_logical_payload_bytes": tie_payload,
                "cache_memory_note": "O(candidate block rows × dimensions); logical payload only, not measured peak RAM; excludes Vec capacity, metadata, query caches and worker scratch",
            }));
        }
    }
}

fn main() {
    ThreadPoolBuilder::new().num_threads(THREADS).build().unwrap().install(run);
}
