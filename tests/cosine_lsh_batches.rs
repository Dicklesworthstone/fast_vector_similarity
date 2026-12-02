use fast_vector_similarity::{CosineLshError, CosineLshIndex, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use ndarray::{array, s, Array2, ShapeBuilder};

fn cosine(rows: Array2<f64>) -> SimilarityIndex {
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity)
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        ((r * 17 + c * c + r * c * 3) % 43) as f64 - 21.0
    })
}

fn same(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!((actual.index, actual.score.to_bits()), (expected.index, expected.score.to_bits()));
        }
    }
}

#[test]
fn ranged_batches_reproduce_complete_approximate_and_exact_graph_bits() {
    let exact = cosine(fixture(37, 7));
    let lookup = CosineLshIndex::from_index(&exact, 3, 4, 51).unwrap();
    for probes in [1, 5, 16] {
        for k in [0, 1, 9, usize::MAX] {
            for minimum in [None, Some(0.0), Some(1.0), Some(1.1)] {
                let complete = lookup.pairwise_top_k(k, probes, minimum).unwrap();
                if probes == 16 {
                    same(&complete, &exact.pairwise_top_k(k, Some(0), minimum).unwrap());
                }
                for range in [0..37, 3..29, 17..18, 0..0, 37..37] {
                    same(&lookup.pairwise_top_k_rows(k, probes, minimum, range.clone()).unwrap(),
                         &complete[range.clone()]);
                    for batch_size in [1, 8, 128] {
                        let mut batches = lookup.pairwise_top_k_batches(k, probes, minimum, batch_size, range.clone()).unwrap();
                        let mut combined = Vec::new();
                        let mut cursor = range.start;
                        while let Some(batch) = batches.next() {
                            let (offset, rows) = batch.unwrap();
                            assert_eq!(offset, cursor);
                            assert!(!rows.is_empty() && rows.len() <= batch_size);
                            cursor += rows.len();
                            assert_eq!(batches.row_offset(), cursor);
                            combined.extend(rows);
                        }
                        same(&combined, &complete[range.clone()]);
                        assert_eq!(cursor, range.end);
                        assert!(batches.is_closed());
                        assert!(batches.next().is_none());
                    }
                }
            }
        }
    }
}

#[test]
fn batches_preserve_duplicate_identity_undefined_rows_and_inclusive_thresholds() {
    let tiny = f64::from_bits(1);
    let exact = cosine(array![
        [1.0, 0.0], [f64::MAX, 0.0], [tiny, 0.0], [-tiny, 0.0],
        [0.0, 1.0], [0.0, 0.0], [f64::NAN, 1.0],
    ]);
    let lookup = CosineLshIndex::from_index(&exact, 2, 3, 19).unwrap();
    let expected = exact.pairwise_top_k(usize::MAX, None, Some(1.0)).unwrap();
    let batches = lookup.pairwise_top_k_batches(usize::MAX, 8, Some(1.0), 2, 1..7).unwrap();
    let rows: Vec<_> = batches.flat_map(|batch| batch.unwrap().1).collect();
    same(&rows, &expected[1..]);
    assert_eq!(rows[0].iter().map(|entry| entry.index).collect::<Vec<_>>(), [0, 2]);
    assert!(rows[4].is_empty() && rows[5].is_empty());
}

#[test]
fn ranged_rows_keep_canonical_rounding_at_exact_threshold_boundaries() {
    let exact = cosine(fixture(31, 7));
    let lookup = CosineLshIndex::from_index(&exact, 2, 4, 51).unwrap();
    let directed = exact.scores_index(&exact, None).unwrap();
    let canonical = exact.pairwise_similarity(Some(0));
    let (upper, lower) = (0..exact.len()).flat_map(|upper| (0..upper).map(move |lower| (upper, lower)))
        .find(|&(upper, lower)| canonical[(upper, lower)] > directed[(upper, lower)])
        .expect("fixture exercises noncommutative norm division rounding");
    let threshold = canonical[(upper, lower)];
    let expected = exact.pairwise_top_k(usize::MAX, None, Some(threshold)).unwrap();
    let actual = lookup.pairwise_top_k_rows(usize::MAX, 16, Some(threshold), upper..upper + 1).unwrap();
    same(&actual, &expected[upper..upper + 1]);
    assert!(actual[0].iter().any(|entry| entry.index == lower && entry.score.to_bits() == threshold.to_bits()));
}

#[test]
fn cursor_can_seek_rewind_and_resume_without_rewriting_global_ids() {
    let exact = cosine(fixture(23, 5));
    let lookup = CosineLshIndex::from_index(&exact, 2, 4, 71).unwrap();
    let expected = lookup.pairwise_top_k(6, 7, Some(-0.5)).unwrap();
    let mut batches = lookup.pairwise_top_k_batches(6, 7, Some(-0.5), 3, 2..21).unwrap();
    assert_eq!((batches.total_rows(), batches.dimensions(), batches.start_row(), batches.stop_row()), (23, 5, 2, 21));
    assert_eq!((batches.k(), batches.probes_per_table(), batches.batch_rows(), batches.seed()), (6, 7, 3, 71));
    assert_eq!(batches.min_score(), Some(-0.5));
    let (offset, rows) = batches.next().unwrap().unwrap();
    assert_eq!(offset, 2);
    same(&rows, &expected[2..5]);
    assert_eq!(batches.row_offset(), 5);
    for invalid in [0, 1, 22, usize::MAX] {
        assert!(matches!(batches.seek_rows(invalid), Err(CosineLshError::RowOffsetOutOfBounds { .. })));
        assert_eq!(batches.row_offset(), 5);
        assert!(!batches.is_closed());
    }
    batches.seek_rows(17).unwrap();
    let (offset, rows) = batches.next().unwrap().unwrap();
    assert_eq!(offset, 17);
    same(&rows, &expected[17..20]);
    batches.seek_rows(3).unwrap();
    let (offset, rows) = batches.next().unwrap().unwrap();
    assert_eq!(offset, 3);
    same(&rows, &expected[3..6]);
    let resume = batches.row_offset();
    batches.close();
    batches.close();
    assert_eq!(batches.row_offset(), resume);
    assert!(batches.next().is_none());
    assert!(matches!(batches.seek_rows(resume), Err(CosineLshError::GraphIteratorClosed)));
    let rest = lookup.pairwise_top_k_batches(6, 7, Some(-0.5), 4, resume..21).unwrap();
    let actual: Vec<_> = rest.flat_map(|batch| batch.unwrap().1).collect();
    same(&actual, &expected[resume..21]);
    let mut skipped = lookup.pairwise_top_k_batches(6, 7, None, 2, 2..21).unwrap();
    skipped.seek_rows(21).unwrap();
    assert!(skipped.next().is_none() && skipped.is_closed());
}

#[test]
fn owned_iterators_survive_parent_drop_and_partition_output_independently() {
    let (mut first, mut second, expected) = {
        let lookup = CosineLshIndex::from_index(&cosine(fixture(19, 5)), 2, 3, 51).unwrap();
        let expected = lookup.pairwise_top_k(4, 5, None).unwrap();
        (lookup.pairwise_top_k_batches(4, 5, None, 4, 0..9).unwrap(),
         lookup.pairwise_top_k_batches(4, 5, None, 3, 9..19).unwrap(), expected)
    };
    assert!(!first.is_closed() && !second.is_closed());
    let prefix: Vec<_> = first.by_ref().flat_map(|batch| batch.unwrap().1).collect();
    let suffix: Vec<_> = second.by_ref().flat_map(|batch| batch.unwrap().1).collect();
    same(&prefix, &expected[..9]);
    same(&suffix, &expected[9..]);
    assert!(first.is_closed() && second.is_closed());
    assert!(matches!(second.seek_rows(19), Err(CosineLshError::GraphIteratorClosed)));
}

#[test]
fn restored_indexes_layouts_and_worker_counts_preserve_batches() {
    let rows = fixture(31, 9);
    let expected_lookup = CosineLshIndex::from_index(&cosine(rows.clone()), 3, 5, 71).unwrap();
    let expected = expected_lookup.pairwise_top_k(8, 11, None).unwrap();
    let fortran = Array2::from_shape_fn((31, 9).f(), |(r, c)| rows[(r, c)]);
    for rows in [rows, fortran] {
        let lookup = CosineLshIndex::from_index(&cosine(rows), 3, 5, 71).unwrap();
        let mut bytes = Vec::new();
        lookup.write_to(&mut bytes).unwrap();
        let restored = CosineLshIndex::read_from(bytes.as_slice()).unwrap();
        for workers in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
            let actual = pool.install(|| restored.pairwise_top_k_batches(8, 11, None, 6, 4..28).unwrap()
                .flat_map(|batch| batch.unwrap().1).collect::<Vec<_>>());
            same(&actual, &expected[4..28]);
        }
    }
    let reversed = fixture(31, 9).slice_move(s![..;-1, ..;-1]);
    let lookup = CosineLshIndex::from_index(&cosine(reversed), 3, 5, 71).unwrap();
    let expected = lookup.pairwise_top_k(8, 11, None).unwrap();
    let actual: Vec<_> = lookup.pairwise_top_k_batches(8, 11, None, 5, 0..31).unwrap()
        .flat_map(|batch| batch.unwrap().1).collect();
    same(&actual, &expected);
}

#[test]
fn validation_runs_before_empty_range_zero_k_and_empty_corpus_shortcuts() {
    for rows in [Array2::zeros((0, 3)), Array2::zeros((2, 0)), fixture(4, 3)] {
        let lookup = CosineLshIndex::from_index(&cosine(rows), 2, 3, 7).unwrap();
        let n = lookup.len();
        for k in [0, 1] {
            for range in [1..0, 0..n + 1, usize::MAX..usize::MAX] {
                assert!(matches!(lookup.pairwise_top_k_rows(k, 1, None, range.clone()), Err(CosineLshError::InvalidRowRange { .. })));
                assert!(matches!(lookup.pairwise_top_k_batches(k, 1, None, 2, range), Err(CosineLshError::InvalidRowRange { .. })));
            }
            for batch in [0, usize::MAX] {
                assert!(matches!(lookup.pairwise_top_k_batches(k, 1, None, batch, 0..0), Err(CosineLshError::InvalidBatchRows(_))));
            }
            for probes in [0, 9] {
                assert!(matches!(lookup.pairwise_top_k_rows(k, probes, None, 0..0), Err(CosineLshError::InvalidProbeCount { .. })));
                assert!(matches!(lookup.pairwise_top_k_batches(k, probes, None, 1, 0..0), Err(CosineLshError::InvalidProbeCount { .. })));
            }
            for minimum in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(lookup.pairwise_top_k_rows(k, 1, Some(minimum), 0..0).is_err());
                assert!(lookup.pairwise_top_k_batches(k, 1, Some(minimum), 1, 0..0).is_err());
            }
            let mut empty = lookup.pairwise_top_k_batches(k, 1, None, 1, n..n).unwrap();
            assert!(!empty.is_closed());
            assert!(empty.next().is_none());
            assert!(empty.is_closed());
            assert_eq!(empty.row_offset(), n);
        }
    }
}
