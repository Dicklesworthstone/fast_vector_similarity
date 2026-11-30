use fast_vector_similarity::{
    pairwise_distances, pairwise_similarity, score_similarity, SimilarityMeasure,
};
use ndarray::{array, s, Array2};
use rayon::ThreadPoolBuilder;

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(row, col)| {
        ((col * col + (row + 3) * col + 7 * row) % 29) as f64
    })
}

fn assert_close(actual: f64, expected: f64) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "expected NaN, got {actual}");
    } else {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 3e-14,
            "expected {expected}, got {actual}"
        );
    }
}

fn assert_same_matrix(actual: &Array2<f64>, expected: &Array2<f64>) {
    assert_eq!(actual.dim(), expected.dim());
    for (a, b) in actual.iter().zip(expected) {
        if b.is_nan() {
            assert!(a.is_nan());
        } else {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

// Independent specification of the named stream derivation. Use the scalar
// dispatcher as the oracle, rather than any prepared-index or matrix routine.
fn stream_seed(seed: u64, stream: u64, index: u64) -> u64 {
    fn mix(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
    mix(mix(seed ^ stream) ^ index.wrapping_add(0x9e37_79b9_7f4a_7c15))
}

fn pair_seed(seed: u64, smaller: usize, larger: usize) -> u64 {
    let row_seed = stream_seed(seed, 0x7061_6972_7769_7365, smaller as u64);
    stream_seed(row_seed, 0x4241_5443_485f_524f, larger as u64)
}

#[test]
fn all_measures_match_independent_scalar_pairs_and_exact_mirrors() {
    let rows = fixture(5, 43);
    let before = rows.clone();
    let seed = 0x7654_3210_fedc_ba98;
    for measure in SimilarityMeasure::ALL {
        let similarities = pairwise_similarity(&rows, measure, Some(seed));
        let distances = pairwise_distances(&rows, measure, Some(seed));
        assert_eq!(similarities.dim(), (5, 5));
        assert_eq!(distances.dim(), (5, 5));
        for i in 0..5 {
            assert_eq!(distances[(i, i)].to_bits(), 0.0_f64.to_bits());
            for j in i..5 {
                let score = score_similarity(
                    &rows.row(i).to_owned(),
                    &rows.row(j).to_owned(),
                    measure,
                    Some(pair_seed(seed, i, j)),
                );
                assert_close(similarities[(i, j)], score);
                assert_eq!(similarities[(i, j)].to_bits(), similarities[(j, i)].to_bits());
                if i != j {
                    let expected = if score.is_finite() { (1.0 - score).max(0.0) } else { score };
                    assert_close(distances[(i, j)], expected);
                    assert_eq!(distances[(i, j)].to_bits(), distances[(j, i)].to_bits());
                    assert!(distances[(i, j)] >= 0.0 || distances[(i, j)].is_nan());
                }
            }
        }
    }
    assert_eq!(rows, before, "preparation must never modify the input");
}

#[test]
fn cosine_and_rank_distances_have_known_independent_values() {
    let rows = array![[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 1.0]];
    let root_half = 1.0 / 2.0_f64.sqrt();
    let expected = array![
        [0.0, 1.0, 2.0, 1.0 - root_half],
        [1.0, 0.0, 1.0, 1.0 - root_half],
        [2.0, 1.0, 0.0, 1.0 + root_half],
        [1.0 - root_half, 1.0 - root_half, 1.0 + root_half, 0.0],
    ];
    let actual = pairwise_distances(&rows, SimilarityMeasure::CosineSimilarity, None);
    for (actual, expected) in actual.iter().zip(&expected) {
        assert_close(*actual, *expected);
    }

    // One adjacent swap out of six unordered observation pairs gives Kendall
    // tau = 2/3; squared rank displacement of two gives Spearman rho = 4/5.
    let ranks = array![[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [1.0, 3.0, 2.0, 4.0]];
    for (measure, forward, reversed) in [
        (SimilarityMeasure::KendallTau, 1.0 / 3.0, 5.0 / 3.0),
        (SimilarityMeasure::SpearmanRho, 0.2, 1.8),
    ] {
        let actual = pairwise_distances(&ranks, measure, None);
        assert_close(actual[(0, 1)], 2.0);
        assert_close(actual[(0, 2)], forward);
        assert_close(actual[(1, 2)], reversed);
    }
}

#[test]
fn actual_self_statistics_are_preserved_but_distance_diagonals_are_zero() {
    let rows = array![
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0],
        [f64::INFINITY, 2.0, 3.0, 4.0, 5.0, 6.0],
    ];
    for measure in SimilarityMeasure::ALL {
        let similarities = pairwise_similarity(&rows, measure, Some(19));
        let distances = pairwise_distances(&rows, measure, Some(19));
        for i in 0..rows.nrows() {
            let row = rows.row(i).to_owned();
            assert_close(similarities[(i, i)], score_similarity(&row, &row, measure, Some(pair_seed(19, i, i))));
            assert_eq!(distances[(i, i)].to_bits(), 0.0_f64.to_bits());
            for j in [3, 4] {
                assert!(similarities[(i, j)].is_nan());
                assert!(similarities[(j, i)].is_nan());
                if i != j {
                    assert!(distances[(i, j)].is_nan());
                    assert!(distances[(j, i)].is_nan());
                }
            }
        }
    }
    let dependence = pairwise_similarity(&rows, SimilarityMeasure::DistanceCorrelation, None);
    assert_eq!(dependence[(0, 0)], 0.0, "constant self-statistic is not forced to one");
    let undefined = pairwise_similarity(&rows, SimilarityMeasure::CosineSimilarity, None);
    assert!(undefined[(0, 0)].is_nan());
}

#[test]
fn empty_singleton_and_zero_coordinate_shapes_keep_their_contract() {
    for measure in SimilarityMeasure::ALL {
        for dimensions in [0, 7] {
            let rows = Array2::zeros((0, dimensions));
            assert_eq!(pairwise_similarity(&rows, measure, None).dim(), (0, 0));
            assert_eq!(pairwise_distances(&rows, measure, None).dim(), (0, 0));
        }
        for count in [1, 3] {
            let rows = Array2::zeros((count, 0));
            let similarities = pairwise_similarity(&rows, measure, None);
            let distances = pairwise_distances(&rows, measure, None);
            assert_eq!(similarities.dim(), (count, count));
            assert!(similarities.iter().all(|value| value.is_nan()));
            for ((i, j), value) in distances.indexed_iter() {
                if i == j {
                    assert_eq!(value.to_bits(), 0.0_f64.to_bits());
                } else {
                    assert!(value.is_nan());
                }
            }
        }
        let singleton = array![[7.0]];
        assert_eq!(pairwise_distances(&singleton, measure, None), array![[0.0]]);
    }
}

#[test]
fn prepared_paths_preserve_logical_layouts_and_extreme_finite_scales() {
    let rows = fixture(4, 31);
    let fortran = Array2::from_shape_fn((31, 4), |(col, row)| rows[(row, col)]).reversed_axes();
    let reversed_storage = rows.slice(s![..;-1, ..;-1]).to_owned().slice_move(s![..;-1, ..;-1]);
    let mut padded = Array2::from_elem((8, 62), f64::NAN);
    padded.slice_mut(s![..;2, ..;2]).assign(&rows);
    let strided = padded.slice_move(s![..;2, ..;2]);
    for measure in SimilarityMeasure::ALL {
        let expected = pairwise_similarity(&rows, measure, Some(381));
        for layout in [&fortran, &reversed_storage, &strided] {
            assert_same_matrix(&pairwise_similarity(layout, measure, Some(381)), &expected);
        }
    }
    let values = array![[1.0, -2.0, 3.0, -4.0], [4.0, 3.0, -2.0, -1.0], [-3.0, 1.0, 4.0, 2.0]];
    let expected = pairwise_similarity(&values, SimilarityMeasure::CosineSimilarity, None);
    for scale in [f64::from_bits(1), f64::MIN_POSITIVE, f64::MAX / 4.0] {
        let scaled = values.mapv(|value| value * scale);
        let actual = pairwise_similarity(&scaled, SimilarityMeasure::CosineSimilarity, None);
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_close(*actual, *expected);
        }
    }
}

#[test]
fn seeded_sampling_is_symmetric_replayable_and_worker_independent_above_the_cap() {
    let rows = fixture(3, 1013);
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let one_worker = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let several_workers = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let expected = one_worker.install(|| pairwise_similarity(&rows, measure, Some(719)));
        let actual = several_workers.install(|| pairwise_similarity(&rows, measure, Some(719)));
        assert_same_matrix(&actual, &expected);
        for i in 0..3 {
            for j in i..3 {
                let scalar = score_similarity(&rows.row(i).to_owned(), &rows.row(j).to_owned(), measure, Some(pair_seed(719, i, j)));
                assert_close(actual[(i, j)], scalar);
                assert_eq!(actual[(i, j)].to_bits(), actual[(j, i)].to_bits());
            }
        }
        let different = pairwise_similarity(&rows, measure, Some(720));
        assert!((0..3).any(|i| (i + 1..3).any(|j| actual[(i, j)].to_bits() != different[(i, j)].to_bits())));
        let unseeded = pairwise_similarity(&rows, measure, None);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(unseeded[(i, j)].to_bits(), unseeded[(j, i)].to_bits());
            }
        }
    }
}
