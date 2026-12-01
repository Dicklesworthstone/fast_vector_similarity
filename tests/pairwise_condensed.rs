use fast_vector_similarity::{
    pairwise_distances, pairwise_distances_condensed, pairwise_similarity,
    pairwise_similarity_condensed, score_similarity, SimilarityMeasure,
};
use ndarray::{array, s, Array2};
use rayon::ThreadPoolBuilder;

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        ((c * c + (r + 3) * c + 7 * r) % 29) as f64 - 14.0
    })
}

fn same_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits(),
                "{a:?} != {b:?}");
    }
}

fn upper_triangle(matrix: &Array2<f64>) -> Vec<f64> {
    (0..matrix.nrows())
        .flat_map(|i| (i + 1..matrix.ncols()).map(move |j| matrix[(i, j)]))
        .collect()
}

// Independently specify the public unordered-pair stream contract.
fn stream_seed(seed: u64, stream: u64, index: u64) -> u64 {
    fn mix(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
    mix(mix(seed ^ stream) ^ index.wrapping_add(0x9e37_79b9_7f4a_7c15))
}

#[test]
fn all_measures_match_independent_scalar_pairs_in_condensed_order() {
    let candidates = fixture(7, 43);
    let seed = 719;
    for measure in SimilarityMeasure::ALL {
        let scores = pairwise_similarity_condensed(&candidates, measure, Some(seed));
        let distances = pairwise_distances_condensed(&candidates, measure, Some(seed));
        assert_eq!(scores.len(), 21);
        let mut position = 0;
        for i in 0..7 {
            for j in i + 1..7 {
                let row_seed = stream_seed(seed, 0x7061_6972_7769_7365, i as u64);
                let pair_seed = stream_seed(row_seed, 0x4241_5443_485f_524f, j as u64);
                let expected = score_similarity(&candidates.row(i).to_owned(),
                    &candidates.row(j).to_owned(), measure, Some(pair_seed));
                assert!(expected.is_nan() && scores[position].is_nan()
                    || (scores[position] - expected).abs() < 3e-14);
                let expected_distance = if expected.is_finite() {
                    (1.0 - expected).max(0.0)
                } else { expected };
                assert!(expected_distance.is_nan() && distances[position].is_nan()
                    || (distances[position] - expected_distance).abs() < 3e-14);
                position += 1;
            }
        }
    }
}

#[test]
fn irregular_chunks_and_worker_counts_match_square_upper_triangles_bit_for_bit() {
    for rows in [0, 1, 2, 3, 5, 17] {
        let candidates = fixture(rows, 19);
        for measure in SimilarityMeasure::ALL {
            let similarities = upper_triangle(&pairwise_similarity(&candidates, measure, Some(31)));
            let distances = upper_triangle(&pairwise_distances(&candidates, measure, Some(31)));
            for workers in [1, 2, 3, 8] {
                let pool = ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
                pool.install(|| {
                    same_bits(&pairwise_similarity_condensed(&candidates, measure, Some(31)), &similarities);
                    same_bits(&pairwise_distances_condensed(&candidates, measure, Some(31)), &distances);
                });
            }
        }
    }
}

#[test]
fn sampled_scores_preserve_pair_streams_above_the_sampling_cap() {
    let candidates = fixture(5, 1013);
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation,
                    SimilarityMeasure::JensenShannonDependencyMeasure] {
        for seed in [0, 17, u64::MAX] {
            let expected = upper_triangle(&pairwise_similarity(&candidates, measure, Some(seed)));
            same_bits(&pairwise_similarity_condensed(&candidates, measure, Some(seed)), &expected);
        }
        let first = pairwise_similarity_condensed(&candidates, measure, Some(17));
        let second = pairwise_similarity_condensed(&candidates, measure, Some(18));
        assert!(first.iter().zip(second).any(|(&a, b)| a.to_bits() != b.to_bits()));
    }
}

#[test]
fn invalid_rows_empty_coordinates_and_extremes_preserve_pair_positions() {
    let candidates = array![
        [f64::MAX, 0.0, -f64::MAX, 1.0, 2.0],
        [f64::from_bits(1), 0.0, -f64::from_bits(1), 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, f64::NAN, 4.0, 5.0],
        [1.0, f64::INFINITY, 3.0, 4.0, 5.0],
    ];
    for measure in SimilarityMeasure::ALL {
        for rows in [&candidates, &Array2::zeros((4, 0)), &Array2::zeros((0, 5)), &Array2::zeros((1, 0))] {
            same_bits(&pairwise_similarity_condensed(rows, measure, Some(1)),
                      &upper_triangle(&pairwise_similarity(rows, measure, Some(1))));
            same_bits(&pairwise_distances_condensed(rows, measure, Some(1)),
                      &upper_triangle(&pairwise_distances(rows, measure, Some(1))));
        }
    }
    let known = pairwise_distances_condensed(&array![[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
                                            SimilarityMeasure::CosineSimilarity, None);
    assert_eq!(known, [1.0, 2.0, 1.0]);
}

#[test]
fn nonstandard_layouts_keep_logical_pair_order_and_do_not_modify_inputs() {
    let candidates = fixture(6, 23);
    let fortran = candidates.t().to_owned().reversed_axes();
    let reversed = candidates.slice(s![..;-1, ..;-1]).to_owned().slice_move(s![..;-1, ..;-1]);
    let mut padded = Array2::from_elem((12, 46), f64::NAN);
    padded.slice_mut(s![..;2, ..;2]).assign(&candidates);
    let strided = padded.slice_move(s![..;2, ..;2]);
    for measure in SimilarityMeasure::ALL {
        let expected = pairwise_similarity_condensed(&candidates, measure, Some(7));
        for layout in [&fortran, &reversed, &strided] {
            same_bits(&pairwise_similarity_condensed(layout, measure, Some(7)), &expected);
            assert_eq!(layout, &candidates);
        }
    }
}

#[test]
#[should_panic(expected = "condensed pairwise output size overflows")]
fn oversized_zero_coordinate_shape_is_rejected_before_allocation() {
    let candidates = Array2::<f64>::zeros((usize::MAX / 16, 0));
    pairwise_distances_condensed(&candidates, SimilarityMeasure::CosineSimilarity, None);
}
