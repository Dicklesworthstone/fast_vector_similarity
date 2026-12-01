use fast_vector_similarity::{
    pairwise_distances, pairwise_distances_chunks, pairwise_similarity, pairwise_similarity_chunks,
    PairwiseChunks, PairwiseChunksError, SimilarityMeasure,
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
        assert!(
            a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits(),
            "{a:?} != {b:?}"
        );
    }
}

fn upper_triangle(matrix: &Array2<f64>) -> Vec<f64> {
    (0..matrix.nrows())
        .flat_map(|i| (i + 1..matrix.ncols()).map(move |j| matrix[(i, j)]))
        .collect()
}

fn consume(mut chunks: PairwiseChunks, expected: &[f64], chunk_size: usize) {
    assert_eq!(chunks.total_pairs(), expected.len());
    assert_eq!(chunks.chunk_size(), chunk_size);
    let mut offset = 0;
    loop {
        let remaining = expected.len() - offset;
        let count = remaining / chunk_size + usize::from(remaining % chunk_size != 0);
        assert_eq!(chunks.offset(), offset);
        assert_eq!(chunks.len(), count);
        assert_eq!(chunks.size_hint(), (count, Some(count)));
        let Some((start, values)) = chunks.next() else {
            break;
        };
        assert_eq!(start, offset);
        assert_eq!(values.len(), remaining.min(chunk_size));
        same_bits(&values, &expected[start..start + values.len()]);
        offset += values.len();
    }
    assert_eq!(offset, expected.len());
    assert!(chunks.next().is_none());
    assert!(chunks.next().is_none());
    assert_eq!(chunks.offset(), expected.len());
    assert_eq!(chunks.size_hint(), (0, Some(0)));
}

#[test]
fn irregular_chunk_boundaries_and_workers_match_square_pairs_for_all_measures() {
    let rows = fixture(9, 23);
    for measure in SimilarityMeasure::ALL {
        let similarities = upper_triangle(&pairwise_similarity(&rows, measure, Some(71)));
        let distances = upper_triangle(&pairwise_distances(&rows, measure, Some(71)));
        for workers in [1, 2, 3] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            for chunk_size in [1, 2, 5, 11, 19, 36, 100] {
                pool.install(|| {
                    consume(
                        pairwise_similarity_chunks(rows.clone(), measure, Some(71), chunk_size)
                            .unwrap(),
                        &similarities,
                        chunk_size,
                    );
                    consume(
                        pairwise_distances_chunks(rows.clone(), measure, Some(71), chunk_size)
                            .unwrap(),
                        &distances,
                        chunk_size,
                    );
                });
            }
        }
    }
}

#[test]
fn known_pairs_keep_condensed_order_and_an_omitted_seed_for_deterministic_scores() {
    let rows = array![[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];
    consume(
        pairwise_similarity_chunks(rows.clone(), SimilarityMeasure::CosineSimilarity, None, 2)
            .unwrap(),
        &[0.0, -1.0, 0.0],
        2,
    );
    consume(
        pairwise_distances_chunks(rows, SimilarityMeasure::CosineSimilarity, None, 2).unwrap(),
        &[1.0, 2.0, 1.0],
        2,
    );
}

#[test]
fn randomized_pairs_above_sampling_cap_retain_exact_global_streams() {
    let rows = fixture(5, 1013);
    for measure in [
        SimilarityMeasure::ApproximateDistanceCorrelation,
        SimilarityMeasure::JensenShannonDependencyMeasure,
    ] {
        for seed in [0, 17, u64::MAX] {
            let expected = upper_triangle(&pairwise_similarity(&rows, measure, Some(seed)));
            for chunk_size in [1, 3, 7] {
                consume(
                    pairwise_similarity_chunks(rows.clone(), measure, Some(seed), chunk_size)
                        .unwrap(),
                    &expected,
                    chunk_size,
                );
            }
        }
    }
}

#[test]
fn invalid_and_extreme_rows_preserve_positions_without_skipping_pairs() {
    let rows = array![
        [f64::MAX, 0.0, -f64::MAX, 1.0, 2.0],
        [f64::from_bits(1), 0.0, -f64::from_bits(1), 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, f64::NAN, 4.0, 5.0],
        [1.0, f64::INFINITY, 3.0, 4.0, 5.0],
    ];
    for measure in SimilarityMeasure::ALL {
        for rows in [&rows, &Array2::zeros((4, 0))] {
            consume(
                pairwise_similarity_chunks(rows.clone(), measure, Some(1), 4).unwrap(),
                &upper_triangle(&pairwise_similarity(rows, measure, Some(1))),
                4,
            );
            consume(
                pairwise_distances_chunks(rows.clone(), measure, Some(1), 4).unwrap(),
                &upper_triangle(&pairwise_distances(rows, measure, Some(1))),
                4,
            );
        }
        for shape in [(0, 0), (0, 5), (1, 0), (1, 5)] {
            consume(
                pairwise_similarity_chunks(Array2::zeros(shape), measure, Some(1), 3).unwrap(),
                &[],
                3,
            );
        }
    }
}

#[test]
fn nonstandard_layouts_are_owned_in_logical_pair_order() {
    let rows = fixture(6, 23);
    let fortran = rows.t().to_owned().reversed_axes();
    let reversed = rows
        .slice(s![..;-1, ..;-1])
        .to_owned()
        .slice_move(s![..;-1, ..;-1]);
    let mut padded = Array2::from_elem((12, 46), f64::NAN);
    padded.slice_mut(s![..;2, ..;2]).assign(&rows);
    let strided = padded.slice_move(s![..;2, ..;2]);
    for measure in SimilarityMeasure::ALL {
        let expected = upper_triangle(&pairwise_similarity(&rows, measure, Some(7)));
        for layout in [&fortran, &reversed, &strided] {
            consume(
                pairwise_similarity_chunks(layout.clone(), measure, Some(7), 4).unwrap(),
                &expected,
                4,
            );
            assert_eq!(layout, &rows);
        }
    }
}

#[test]
fn invalid_chunk_sizes_and_unrepresentable_pair_counts_fail_before_preparation() {
    let measure = SimilarityMeasure::CosineSimilarity;
    assert!(matches!(
        pairwise_similarity_chunks(Array2::zeros((0, 5)), measure, None, 0),
        Err(PairwiseChunksError::ZeroChunkSize)
    ));
    assert!(matches!(
        pairwise_distances_chunks(Array2::zeros((0, 5)), measure, None, usize::MAX),
        Err(PairwiseChunksError::ChunkSizeOverflow)
    ));
    assert!(matches!(
        pairwise_similarity_chunks(Array2::zeros((usize::MAX / 16, 0)), measure, None, 1),
        Err(PairwiseChunksError::PairCountOverflow)
    ));
}

#[test]
#[cfg(target_pointer_width = "64")]
fn a_prefix_can_be_consumed_even_when_complete_output_cannot_be_addressed() {
    // The zero-coordinate array has no allocation. With a raw metric its
    // prepared corpus also has no allocation, but there are more pairs than
    // can fit in one addressable f64 Vec. Only three NaNs are scored at a time.
    let rows = 1usize << 31;
    let candidates = Array2::zeros((rows, 0));
    let mut chunks =
        pairwise_similarity_chunks(candidates, SimilarityMeasure::KendallTau, Some(1), 3).unwrap();
    assert_eq!(chunks.total_pairs(), rows * (rows - 1) / 2);
    assert!(chunks.total_pairs() > isize::MAX as usize / std::mem::size_of::<f64>());
    for expected_offset in [0, 3, 6] {
        let (offset, values) = chunks.next().unwrap();
        assert_eq!(offset, expected_offset);
        assert_eq!(values.len(), 3);
        assert!(values.into_iter().all(f64::is_nan));
    }
    assert_eq!(chunks.offset(), 9);
    // Drop the iterator here: no remaining pairs are evaluated or allocated.
}
