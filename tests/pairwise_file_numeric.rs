use fast_vector_similarity::{
    pairwise_similarity, score_similarity, PairwiseFileTiles, SimilarityIndex, SimilarityMeasure,
};
use ndarray::{s, Array2};
use rayon::ThreadPoolBuilder;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct SnapshotFile(PathBuf);

impl SnapshotFile {
    fn new(rows: &Array2<f64>, measure: SimilarityMeasure) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-pairwise-file-numeric-{}-{}.fvs",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        SimilarityIndex::new(rows.clone(), measure).save(&path).unwrap();
        Self(path)
    }
}

impl Drop for SnapshotFile {
    fn drop(&mut self) { let _ = fs::remove_file(&self.0); }
}

fn same(actual: &Array2<f64>, expected: &Array2<f64>) {
    assert_eq!(actual.dim(), expected.dim());
    for ((i, j), &a) in actual.indexed_iter() {
        let b = expected[(i, j)];
        assert!(a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits(), "({i}, {j}): {a:?} != {b:?}");
    }
}

// This reference deliberately does not use the block kernel or its seed helper.
fn pair_seed(seed: u64, i: usize, j: usize) -> u64 {
    fn derive(seed: u64, stream: u64, row: usize) -> u64 {
        fn mix(mut value: u64) -> u64 {
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            value ^ (value >> 31)
        }
        mix(mix(seed ^ stream) ^ (row as u64).wrapping_add(0x9e37_79b9_7f4a_7c15))
    }
    derive(derive(seed, 0x7061_6972_7769_7365, i), 0x4241_5443_485f_524f, j)
}

fn reference(rows: &Array2<f64>, measure: SimilarityMeasure, seed: u64) -> Array2<f64> {
    let expected = pairwise_similarity(rows, measure, Some(seed));
    for i in 0..rows.nrows() {
        for j in i..rows.nrows() {
            let scalar = score_similarity(
                &rows.row(i).to_owned(), &rows.row(j).to_owned(), measure,
                Some(pair_seed(seed, i, j)),
            );
            assert!(
                expected[(i, j)].is_nan() && scalar.is_nan()
                    || (expected[(i, j)] - scalar).abs() < 3e-14,
                "{measure:?}, pair ({i}, {j}): {:?} != {scalar:?}", expected[(i, j)],
            );
            assert_eq!(expected[(i, j)].to_bits(), expected[(j, i)].to_bits());
        }
    }
    expected
}

fn distances(scores: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn(scores.dim(), |(i, j)| {
        if i == j {
            0.0
        } else if scores[(i, j)].is_finite() {
            (1.0 - scores[(i, j)]).max(0.0)
        } else {
            scores[(i, j)]
        }
    })
}

fn reassemble(
    path: &Path, rows: usize, seed: u64, block_rows: usize, distances: bool,
) -> Array2<f64> {
    let mut tiles = PairwiseFileTiles::open(path, Some(seed), block_rows, distances).unwrap();
    let mut output = Array2::zeros((rows, rows));
    let mut seen = Array2::from_elem((rows, rows), false);
    for row_offset in (0..rows).step_by(block_rows) {
        for column_offset in (row_offset..rows).step_by(block_rows) {
            let (actual_row, actual_column, tile) = tiles.next().expect("missing tile").unwrap();
            assert_eq!((actual_row, actual_column), (row_offset, column_offset));
            assert_eq!(tile.dim(), (block_rows.min(rows - row_offset), block_rows.min(rows - column_offset)));
            let diagonal = row_offset == column_offset;
            for ((i, j), &value) in tile.indexed_iter() {
                let (r, c) = (row_offset + i, column_offset + j);
                assert!(!seen[(r, c)], "pair ({r}, {c}) emitted twice");
                seen[(r, c)] = true;
                output[(r, c)] = value;
                if diagonal {
                    assert_eq!(value.to_bits(), tile[(j, i)].to_bits(), "diagonal tile must mirror exactly");
                    if distances && i == j {
                        assert_eq!(value.to_bits(), 0.0_f64.to_bits());
                    }
                } else {
                    assert!(!seen[(c, r)]);
                    seen[(c, r)] = true;
                    output[(c, r)] = value;
                }
            }
        }
    }
    assert!(seen.iter().all(|&value| value));
    assert!(tiles.next().is_none());
    assert!(tiles.next().is_none());
    output
}

#[test]
fn every_metric_preserves_global_pairs_and_diagonals_across_irregular_tile_edges() {
    let logical = Array2::from_shape_fn((9, 37), |(r, c)| match r {
        1 => 3.0,
        2 => if c % 2 == 0 { -0.0 } else { 0.0 },
        3 => [f64::MAX, -f64::MAX, f64::from_bits(1), -f64::from_bits(1), 0.0][c % 5],
        5 if c == 36 => f64::NAN,
        6 if c == 36 => f64::INFINITY,
        _ => ((c * c + (r % 4 + 3) * c + r % 4 * 7) % 23) as f64 - 11.0,
    });
    // A reversed, strided owned layout also verifies that saved logical row
    // IDs, rather than backing-buffer positions, define the global streams.
    let rows = Array2::from_shape_fn((18, 74), |(r, c)| {
        if r % 2 == 0 && c % 2 == 0 { logical[(r / 2, c / 2)] } else { f64::NAN }
    }).slice_move(s![..;2, ..;2]).slice_move(s![..;-1, ..;-1]);
    let pools: Vec<_> = [1, 3].into_iter()
        .map(|workers| ThreadPoolBuilder::new().num_threads(workers).build().unwrap()).collect();
    for measure in SimilarityMeasure::ALL {
        let expected = reference(&rows, measure, 0x7654_3210_fedc_ba98);
        let expected_distances = distances(&expected);
        let snapshot = SnapshotFile::new(&rows, measure);
        let original_bytes = fs::read(&snapshot.0).unwrap();
        for pool in &pools {
            for block_rows in [1, 3, 4, 100] {
                pool.install(|| {
                    same(&reassemble(&snapshot.0, rows.nrows(), 0x7654_3210_fedc_ba98, block_rows, false), &expected);
                    same(&reassemble(&snapshot.0, rows.nrows(), 0x7654_3210_fedc_ba98, block_rows, true), &expected_distances);
                });
            }
        }
        assert_eq!(fs::read(&snapshot.0).unwrap(), original_bytes);
    }
}

#[test]
fn sampled_measures_keep_both_global_row_ids_and_worker_independent_streams() {
    let rows = Array2::from_shape_fn((5, 1031), |(r, c)| {
        ((c * c + (r + 7) * c + 13 * r) % 43) as f64 - 21.0
    });
    let pools: Vec<_> = [1, 3].into_iter()
        .map(|workers| ThreadPoolBuilder::new().num_threads(workers).build().unwrap()).collect();
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let snapshot = SnapshotFile::new(&rows, measure);
        for seed in [0, u64::MAX] {
            let expected = reference(&rows, measure, seed);
            let expected_distances = distances(&expected);
            for pool in &pools {
                for block_rows in [1, 2, 4, 100] {
                    pool.install(|| {
                        same(&reassemble(&snapshot.0, rows.nrows(), seed, block_rows, false), &expected);
                        same(&reassemble(&snapshot.0, rows.nrows(), seed, block_rows, true), &expected_distances);
                    });
                }
            }
        }
    }
}

#[test]
fn empty_singleton_and_zero_coordinate_files_preserve_undefined_statistics() {
    for measure in SimilarityMeasure::ALL {
        for shape in [(0, 0), (0, 17), (1, 0), (1, 7), (3, 0), (3, 1)] {
            let rows = Array2::zeros(shape);
            let snapshot = SnapshotFile::new(&rows, measure);
            let expected = reference(&rows, measure, 17);
            let expected_distances = distances(&expected);
            for block_rows in [1, 4] {
                same(&reassemble(&snapshot.0, rows.nrows(), 17, block_rows, false), &expected);
                same(&reassemble(&snapshot.0, rows.nrows(), 17, block_rows, true), &expected_distances);
            }
        }
    }
}
