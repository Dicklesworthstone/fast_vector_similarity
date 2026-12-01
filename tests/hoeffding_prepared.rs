use fast_vector_similarity::{
    batch_similarity, exact_hoeffdings_d_func, pairwise_similarity,
    pairwise_similarity_condensed, CandidateSelection, SearchOptions, SimilarityIndex,
    SimilarityMatch, SimilarityMeasure, StreamingTopK, StreamingTopKMany,
};
use ndarray::{s, Array1, Array2, ShapeBuilder};
use rayon::ThreadPoolBuilder;

const MEASURE: SimilarityMeasure = SimilarityMeasure::HoeffdingD;

fn fixture(dimensions: usize) -> Array2<f64> {
    let mut rows = Array2::from_shape_fn((9, dimensions), |(row, column)| {
        ((column * column + column * (row + 3) + row * 7) % 13) as f64 - 6.0
    });
    rows.row_mut(1).fill(f64::MAX);
    rows.row_mut(2).fill(-0.0);
    let duplicate = rows.row(0).to_owned();
    rows.row_mut(3).assign(&duplicate);
    if dimensions != 0 {
        rows[(4, dimensions / 2)] = f64::from_bits(0x7ff8_0000_0000_0123);
        rows[(5, dimensions - 1)] = f64::NEG_INFINITY;
    }
    let tiny = f64::from_bits(1);
    let extremes = [f64::MAX, -f64::MAX, tiny, -tiny, 0.0, -0.0, 1.0];
    for (column, value) in rows.row_mut(6).iter_mut().enumerate() {
        *value = extremes[column % extremes.len()];
    }
    rows
}

fn assert_same(actual: f64, expected: f64) {
    assert!(
        actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
        "expected {expected:?}, got {actual:?}"
    );
}

fn reference(queries: &Array2<f64>, candidates: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn((queries.nrows(), candidates.nrows()), |(query, candidate)| {
        exact_hoeffdings_d_func(
            &queries.row(query).to_owned(),
            &candidates.row(candidate).to_owned(),
        )
    })
}

fn ranked(scores: &Array1<f64>, k: usize, options: SearchOptions<'_>) -> Vec<SimilarityMatch> {
    let mut matches: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|&(index, &score)| {
            score.is_finite()
                && options.exclude_index != Some(index)
                && options
                    .selection
                    .map_or(true, |selection| selection.indices().contains(&index))
                && options.min_score.map_or(true, |minimum| score >= minimum)
        })
        .map(|(index, &score)| SimilarityMatch { index, score })
        .collect();
    matches.sort_by(|a, b| {
        b.score.partial_cmp(&a.score).unwrap().then(a.index.cmp(&b.index))
    });
    matches.truncate(k);
    matches
}

#[test]
fn cached_ranks_preserve_scalar_scores_and_top_k_for_every_logical_layout() {
    for dimensions in [5, 17, 129] {
        let values = fixture(dimensions);
        let fortran = Array2::from_shape_fn(values.raw_dim().f(), |index| values[index]);
        let reversed = values.clone().slice_move(s![..;-1, ..;-1]);
        let mut padded = Array2::from_elem((18, dimensions * 2), f64::NAN);
        padded.slice_mut(s![..;2, ..;2]).assign(&values);
        let strided = padded.slice_move(s![..;2, ..;2]);
        for candidates in [&values, &fortran, &reversed, &strided] {
            // The queries differ from the candidate logical order, and include
            // constant, duplicate, nonfinite, tied, and extreme finite rows.
            let queries = values.clone().slice_move(s![..;-1, ..]);
            let expected = reference(&queries, candidates);
            let target = SimilarityIndex::new(candidates.clone(), MEASURE);
            let prepared_queries = SimilarityIndex::new(queries.clone(), MEASURE);
            let selected = CandidateSelection::new(9, [8, 2, 0, 3, 6, 1, 3]).unwrap();
            for workers in [1, 3] {
                ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap()
                    .install(|| {
                        for actual in [
                            target.scores_many(&queries, Some(31)),
                            target.scores_index(&prepared_queries, Some(31)).unwrap(),
                        ] {
                            assert_eq!(actual.dim(), expected.dim());
                            for (&actual, &expected) in actual.iter().zip(&expected) {
                                assert_same(actual, expected);
                            }
                        }
                        for (query_id, query) in queries.outer_iter().enumerate() {
                            let query = query.to_owned();
                            let scores = expected.row(query_id).to_owned();
                            for actual in [
                                batch_similarity(&query, candidates, MEASURE, Some(7)),
                                target.scores(&query, Some(19)),
                            ] {
                                for (&actual, &expected) in actual.iter().zip(&scores) {
                                    assert_same(actual, expected);
                                }
                            }
                            for options in [
                                SearchOptions::default(),
                                SearchOptions {
                                    selection: Some(&selected),
                                    exclude_index: Some(3),
                                    min_score: Some(-1.0),
                                },
                            ] {
                                for k in [0, 1, 4, 50] {
                                    assert_eq!(
                                        target.top_k_filtered(&query, k, None, options).unwrap(),
                                        ranked(&scores, k, options),
                                    );
                                }
                            }
                        }
                    });
            }
        }
    }
}

#[test]
fn streaming_mixed_raw_and_prepared_blocks_preserves_global_ids_and_constant_scores() {
    let candidates = fixture(23);
    let queries = candidates.slice(s![..4, ..]).to_owned();
    let expected = reference(&queries, &candidates);
    let rankings: Vec<_> = expected.outer_iter()
        .map(|row| ranked(&row.to_owned(), 7, SearchOptions::default()))
        .collect();
    assert!(expected[(1, 2)].is_finite(), "constant Hoeffding rows remain defined");
    for workers in [1, 3] {
        ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
            let mut many = StreamingTopKMany::new(queries.clone(), 7, MEASURE, Some(99));
            let mut singles: Vec<_> = queries.outer_iter()
                .map(|query| StreamingTopK::new(query.to_owned(), 7, MEASURE, Some(99)))
                .collect();
            let mut start = 0;
            for (part, end) in [0, 2, 5, 5, 9].into_iter().enumerate() {
                let raw = candidates.slice(s![start..end, ..]).to_owned();
                if part % 2 == 0 {
                    many.add_block(&raw).unwrap();
                    for single in &mut singles {
                        single.add_block(&raw).unwrap();
                    }
                } else {
                    let index = SimilarityIndex::new(raw, MEASURE);
                    many.add_index(&index).unwrap();
                    for single in &mut singles {
                        single.add_index(&index).unwrap();
                    }
                }
                start = end;
            }
            assert_eq!(many.rows_seen(), candidates.nrows());
            assert_eq!(many.matches(), rankings);
            for (query_id, single) in singles.iter().enumerate() {
                assert_eq!(single.rows_seen(), candidates.nrows());
                assert_eq!(single.matches(), rankings[query_id]);
            }
        });
    }
}

#[test]
fn pairwise_prepared_rows_keep_the_exact_upper_triangle_statistic() {
    for dimensions in [0, 4, 5, 31] {
        let rows = fixture(dimensions).slice_move(s![..;-1, ..;-1]);
        let square = pairwise_similarity(&rows, MEASURE, Some(42));
        let condensed = pairwise_similarity_condensed(&rows, MEASURE, Some(42));
        let mut offset = 0;
        for i in 0..rows.nrows() {
            let left = rows.row(i).to_owned();
            assert_same(square[(i, i)], exact_hoeffdings_d_func(&left, &left));
            for j in i + 1..rows.nrows() {
                let expected = exact_hoeffdings_d_func(&left, &rows.row(j).to_owned());
                assert_same(square[(i, j)], expected);
                assert_same(square[(j, i)], expected);
                assert_same(condensed[offset], expected);
                offset += 1;
            }
        }
        assert_eq!(offset, condensed.len());
    }
}
