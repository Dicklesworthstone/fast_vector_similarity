use fast_vector_similarity::{
    PairwiseFileTiles, ScoreFileTiles, SimilarityIndex, SimilarityMeasure,
};
use ndarray::{s, Array2};
use rayon::ThreadPoolBuilder;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-prepared-distance-tiles-{}-{}", std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
}

impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn same_value(actual: f64, expected: f64) {
    assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
        "score bits changed: {actual:?} != {expected:?}");
}

fn same_tile(expected: &Array2<f64>, row: usize, column: usize, actual: &Array2<f64>) {
    for ((i, j), &score) in actual.indexed_iter() {
        same_value(score, expected[(row + i, column + j)]);
    }
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(row, column)| {
        let tied = ((column * column + column * (row + 3) + row * 11) % 17) as f64 - 8.0;
        match row % 12 {
            1 => 3.0,
            2 => 0.0,
            3 => tied * f64::from_bits(1),
            4 => tied * 1.0e307,
            5 => if column + 1 == dimensions { 1.0 } else { 0.0 },
            6 => [f64::MAX, -f64::MAX, 0.0][column % 3],
            7 if column + 1 == dimensions => f64::NAN,
            8 if column + 1 == dimensions => f64::INFINITY,
            9 => 1.0 + ((column * 7) % 13) as f64 * f64::EPSILON,
            10 => column as f64,
            _ => tied,
        }
    })
}

#[test]
fn cached_distance_candidates_match_raw_candidate_scores_index_bit_for_bit() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let pools: Vec<_> = [1, 3].into_iter()
        .map(|workers| ThreadPoolBuilder::new().num_threads(workers).build().unwrap()).collect();
    for dimensions in [1, 2, 37, 129] {
        let logical = fixture(12, dimensions);
        let queries = Array2::from_shape_fn((7, dimensions), |(row, column)| {
            logical[([0, 3, 4, 7, 8, 9, 10][row], column)]
        });
        // Both stored corpora exercise logical ordering, including negative
        // strides. Reference scoring still prepares each raw candidate per pair.
        let queries = queries.slice_move(s![..;-1, ..;-1]);
        let candidates = Array2::from_shape_fn((24, dimensions * 2), |(row, column)| {
            logical[(row / 2, column / 2)]
        }).slice_move(s![..;2, ..;2]).slice_move(s![..;-1, ..;-1]);
        let source = SimilarityIndex::new(queries, SimilarityMeasure::DistanceCorrelation);
        let target = SimilarityIndex::new(candidates, SimilarityMeasure::DistanceCorrelation);
        let expected = target.scores_index(&source, Some(91)).unwrap();
        source.save(&query_path).unwrap();
        target.save(&candidate_path).unwrap();
        for pool in &pools {
            for (query_rows, candidate_rows) in [(1, 3), (2, 1), (3, 5), (20, 20)] {
                pool.install(|| {
                    let mut tiles = ScoreFileTiles::open(
                        &query_path, &candidate_path, Some(91), query_rows, candidate_rows,
                    ).unwrap();
                    let mut seen = Array2::from_elem(expected.dim(), false);
                    for item in tiles.by_ref() {
                        let (row, column, values) = item.unwrap();
                        same_tile(&expected, row, column, &values);
                        for ((i, j), _) in values.indexed_iter() {
                            assert!(!seen[(row + i, column + j)]);
                            seen[(row + i, column + j)] = true;
                        }
                    }
                    assert!(seen.iter().all(|&seen| seen));
                    assert!(tiles.is_closed() && tiles.is_validated());
                });
            }
        }
    }
}

#[test]
fn distance_cache_handles_zero_widths_and_zero_one_or_many_nondegenerate_queries() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    for dimensions in [0, 43] {
        for nonconstant in [0, 1, 2, 4] {
            let queries = Array2::from_shape_fn((4, dimensions), |(row, column)| {
                if row < nonconstant { ((column * (row + 3) + column * column) % 29) as f64 }
                else if row == 3 { f64::NAN } else { 7.0 }
            });
            let candidates = fixture(11, dimensions);
            let source = SimilarityIndex::new(queries, SimilarityMeasure::DistanceCorrelation);
            let target = SimilarityIndex::new(candidates, SimilarityMeasure::DistanceCorrelation);
            let expected = target.scores_index(&source, Some(0)).unwrap();
            source.save(&query_path).unwrap();
            target.save(&candidate_path).unwrap();
            let mut tiles = ScoreFileTiles::open(&query_path, &candidate_path, Some(0), 4, 3).unwrap();
            for item in tiles.by_ref() {
                let (row, column, values) = item.unwrap();
                same_tile(&expected, row, column, &values);
            }
            assert!(tiles.is_validated());
        }
    }
    for (queries, candidates) in [(0, 5), (3, 0), (0, 0)] {
        SimilarityIndex::new(Array2::zeros((queries, 37)), SimilarityMeasure::DistanceCorrelation)
            .save(&query_path).unwrap();
        SimilarityIndex::new(Array2::zeros((candidates, 37)), SimilarityMeasure::DistanceCorrelation)
            .save(&candidate_path).unwrap();
        let mut tiles = ScoreFileTiles::open(&query_path, &candidate_path, None, 2, 3).unwrap();
        assert!(tiles.next().is_none());
        assert!(tiles.is_closed() && tiles.is_validated());
    }
}

#[test]
fn pairwise_cached_queries_keep_all_metric_ranges_and_replayable_seeds() {
    let directory = TestDir::new();
    let path = directory.path("pairwise.fvs");
    let rows = fixture(7, 41).slice_move(s![..;-1, ..;-1]);
    for measure in SimilarityMeasure::ALL {
        let index = SimilarityIndex::new(rows.clone(), measure);
        index.save(&path).unwrap();
        for block_rows in [2, 3] {
            let blocks = rows.nrows().div_ceil(block_rows);
            let total = (blocks * (blocks + 1) / 2) as u128;
            let positions: Vec<_> = (0..rows.nrows()).step_by(block_rows)
                .flat_map(|row| (row..rows.nrows()).step_by(block_rows).map(move |column| (row, column)))
                .collect();
            for explicit_seed in [Some(0), Some(u64::MAX), None] {
                for distances in [false, true] {
                    let mut tiles = PairwiseFileTiles::open_range(
                        &path, explicit_seed, block_rows, distances, 1..total - 1,
                    ).unwrap();
                    let seed = tiles.seed();
                    let expected = if distances { index.pairwise_distances(Some(seed)) }
                        else { index.pairwise_similarity(Some(seed)) };
                    for ordinal in 1..total - 1 {
                        let (row, column, values) = tiles.next().unwrap().unwrap();
                        assert_eq!((row, column), positions[ordinal as usize]);
                        assert_eq!(tiles.tile_offset(), ordinal + 1);
                        same_tile(&expected, row, column, &values);
                    }
                    assert!(tiles.next().is_none());
                    assert!(tiles.is_closed() && tiles.is_validated());
                    let mut replay = PairwiseFileTiles::open(&path, Some(seed), block_rows, distances).unwrap();
                    for item in replay.by_ref() {
                        let (row, column, values) = item.unwrap();
                        same_tile(&expected, row, column, &values);
                    }
                    assert!(replay.is_validated());
                }
            }
        }
    }
}

#[test]
fn sampled_pairwise_query_cache_keeps_global_ids_after_a_midrow_start() {
    let directory = TestDir::new();
    let path = directory.path("sampled.fvs");
    let rows = fixture(5, 1013);
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation,
        SimilarityMeasure::JensenShannonDependencyMeasure]
    {
        let index = SimilarityIndex::new(rows.clone(), measure);
        index.save(&path).unwrap();
        for workers in [1, 3] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                let mut tiles = PairwiseFileTiles::open_range(&path, None, 2, false, 1..5).unwrap();
                let seed = tiles.seed();
                let expected = index.pairwise_similarity(Some(seed));
                for item in tiles.by_ref() {
                    let (row, column, values) = item.unwrap();
                    same_tile(&expected, row, column, &values);
                }
                assert!(tiles.is_validated());
                let mut replay = PairwiseFileTiles::open_range(&path, Some(seed), 2, false, 1..5).unwrap();
                for item in replay.by_ref() {
                    let (row, column, values) = item.unwrap();
                    same_tile(&expected, row, column, &values);
                }
                assert!(replay.is_validated());
            });
        }
    }
}
