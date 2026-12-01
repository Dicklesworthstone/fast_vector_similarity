use fast_vector_similarity::{
    batch_similarity, distance_correlation, pairwise_similarity, pairwise_similarity_chunks,
    pairwise_similarity_condensed, SimilarityIndex, SimilarityMatch, SimilarityMeasure,
    StreamingTopK, StreamingTopKMany,
};
use ndarray::{s, Array1, Array2};
use rayon::ThreadPoolBuilder;

const MEASURE: SimilarityMeasure = SimilarityMeasure::DistanceCorrelation;

// Direct dense double centering, independent of cached marginal moments and
// the production sorted/Fenwick algorithms. Inputs here have bounded values.
fn dense_reference(x: &[f64], y: &[f64]) -> f64 {
    fn centered(values: &[f64]) -> Vec<Vec<f64>> {
        let n = values.len();
        let mut matrix: Vec<Vec<_>> = values.iter().map(|&a| {
            values.iter().map(|&b| (a - b).abs()).collect()
        }).collect();
        let rows: Vec<_> = matrix.iter().map(|row| row.iter().sum::<f64>() / n as f64).collect();
        let mean = rows.iter().sum::<f64>() / n as f64;
        for i in 0..n {
            for j in 0..n {
                matrix[i][j] = matrix[i][j] - rows[i] - rows[j] + mean;
            }
        }
        matrix
    }
    let x = centered(x);
    let y = centered(y);
    let (mut covariance, mut variance_x, mut variance_y) = (0.0, 0.0, 0.0);
    for (&a, &b) in x.iter().flatten().zip(y.iter().flatten()) {
        covariance += a * b;
        variance_x += a * a;
        variance_y += b * b;
    }
    if variance_x == 0.0 || variance_y == 0.0 {
        0.0
    } else {
        (covariance / variance_x.sqrt() / variance_y.sqrt()).clamp(0.0, 1.0).sqrt()
    }
}

fn same_scores(actual: impl IntoIterator<Item = f64>, expected: impl IntoIterator<Item = f64>) {
    let actual: Vec<_> = actual.into_iter().collect();
    let expected: Vec<_> = expected.into_iter().collect();
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
            "expected {expected:?}, got {actual:?}");
    }
}

fn sorted_scores(scores: Vec<f64>, k: usize) -> Vec<SimilarityMatch> {
    let mut matches: Vec<_> = scores.into_iter().enumerate()
        .filter(|(_, score)| score.is_finite())
        .map(|(index, score)| SimilarityMatch { index, score })
        .collect();
    matches.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.index.cmp(&b.index)));
    matches.truncate(k);
    matches
}

fn snapshot(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

#[test]
fn reused_queries_match_dense_oracle_for_ties_extremes_and_logical_strides() {
    let query = Array1::from_iter((0..19).map(|i| (i % 9) as f64 - 4.0));
    let candidates = Array2::from_shape_fn((6, query.len()), |(r, c)| match r {
        0 | 5 => query[c],
        1 => -query[c],
        2 => 2.0,
        _ => ((c * c + r * c + r * 3) % 9) as f64 - 4.0,
    });
    let oracle: Vec<_> = candidates.rows().into_iter()
        .map(|candidate| dense_reference(query.as_slice().unwrap(), candidate.as_slice().unwrap()))
        .collect();
    for variant in 0..4 {
        let map_value = |value: f64| match variant {
            1 => value / 4.0 * f64::MAX,
            2 => value * f64::from_bits(1),
            3 => f64::from_bits(1e300_f64.to_bits() + (value + 4.0) as u64),
            _ => value,
        };
        // Padding is deliberately non-finite; logical strides must exclude it.
        let query = Array1::from_iter(query.iter().flat_map(|&v| [map_value(v), f64::NAN]))
            .slice_move(s![..;2]);
        let candidates = Array2::from_shape_fn((6, candidates.ncols() * 2), |(r, c)| {
            if c % 2 == 0 { map_value(candidates[(r, c / 2)]) } else { f64::INFINITY }
        }).slice_move(s![.., ..;2]);
        let expected: Vec<_> = candidates.rows().into_iter()
            .map(|candidate| distance_correlation(&query, &candidate.to_owned()))
            .collect();
        for (&score, &reference) in expected.iter().zip(&oracle) {
            assert!((score * score - reference * reference).abs() < 2e-12);
        }
        let bytes = snapshot(&SimilarityIndex::new(candidates.clone(), MEASURE));
        let index = SimilarityIndex::read_from(bytes.as_slice()).unwrap();
        let queries = Array2::from_shape_fn((2, query.len()), |(r, c)| {
            if r == 0 { query[c] } else { query[query.len() - c - 1] }
        });
        let query_index = SimilarityIndex::new(queries.clone(), MEASURE);
        for workers in [1, 3] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                same_scores(batch_similarity(&query, &candidates, MEASURE, None), expected.clone());
                same_scores(index.scores(&query, Some(42)), expected.clone());
                assert_eq!(index.top_k(&query, 6, None), sorted_scores(expected.clone(), 6));
                let expected_many: Vec<_> = queries.rows().into_iter().flat_map(|query| {
                    candidates.rows().into_iter().map(move |candidate| {
                        distance_correlation(&query.to_owned(), &candidate.to_owned())
                    })
                }).collect();
                same_scores(index.scores_many(&queries, None).iter().copied(), expected_many.clone());
                same_scores(index.scores_index(&query_index, None).unwrap().iter().copied(), expected_many);
            });
        }
        assert_eq!(snapshot(&index), bytes, "scoring must not mutate saved coordinates");
    }
}

#[test]
fn one_cached_query_spans_raw_prepared_and_saved_candidate_blocks() {
    let dimensions = 4103;
    let candidates = Array2::from_shape_fn((9, dimensions), |(r, c)| match r {
        0 | 8 => ((c / 2) % 2) as f64,
        1 => (c % 2) as f64,
        2 => usize::from(c == dimensions - 1) as f64,
        3 => usize::from(c == dimensions - 2) as f64,
        4 => ((c * c + c * 17) % 31) as f64,
        5 => f64::MAX,
        6 if c == dimensions - 1 => f64::NAN,
        7 if c == dimensions - 1 => f64::INFINITY,
        _ => c as f64,
    });
    let queries = Array2::from_shape_fn((4, dimensions), |(r, c)| candidates[([0, 2, 5, 6][r], c)]);
    let expected: Vec<_> = queries.rows().into_iter().map(|query| {
        sorted_scores(candidates.rows().into_iter().map(|candidate| {
            distance_correlation(&query.to_owned(), &candidate.to_owned())
        }).collect(), 6)
    }).collect();
    let prefix = candidates.slice(s![..2, ..]).to_owned();
    let middle = SimilarityIndex::new(candidates.slice(s![2..5, ..]).to_owned(), MEASURE);
    let suffix = snapshot(&SimilarityIndex::new(candidates.slice(s![5.., ..]).to_owned(), MEASURE));
    for workers in [1, 3] {
        ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
            for chunk_rows in [1, 3] {
                let mut many = StreamingTopKMany::new(queries.clone(), 6, MEASURE, None);
                many.add_block(&prefix).unwrap();
                many.add_index(&middle).unwrap();
                many.add_reader(suffix.as_slice(), chunk_rows).unwrap();
                assert_eq!(many.rows_seen(), candidates.nrows());
                assert_eq!(many.matches(), expected);
                for (i, query) in queries.rows().into_iter().enumerate() {
                    let mut single = StreamingTopK::new(query.to_owned(), 6, MEASURE, Some(913));
                    single.add_block(&prefix).unwrap();
                    single.add_index(&middle).unwrap();
                    single.add_reader(suffix.as_slice(), chunk_rows).unwrap();
                    assert_eq!(single.matches(), expected[i]);
                }
            }
        });
    }
}

#[test]
fn pairwise_consumers_keep_scalar_bits_across_query_reuse_and_chunk_boundaries() {
    let rows = Array2::from_shape_fn((7, 129), |(r, c)| match r {
        0 => (c % 7) as f64,
        1 => ((c * c) % 17) as f64,
        2 => usize::from(c == 128) as f64,
        3 => usize::from(c == 127) as f64,
        4 => 0.0,
        5 if c == 128 => f64::NAN,
        _ => (c % 13) as f64,
    }).slice_move(s![..;-1, ..;-1]);
    let mut expected_square = Array2::zeros((rows.nrows(), rows.nrows()));
    let mut expected_pairs = Vec::new();
    for i in 0..rows.nrows() {
        for j in i..rows.nrows() {
            let score = distance_correlation(&rows.row(i).to_owned(), &rows.row(j).to_owned());
            expected_square[(i, j)] = score;
            expected_square[(j, i)] = score;
            if i != j {
                expected_pairs.push(score);
            }
        }
    }
    for workers in [1, 3] {
        ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
            same_scores(pairwise_similarity(&rows, MEASURE, None).iter().copied(), expected_square.iter().copied());
            same_scores(pairwise_similarity_condensed(&rows, MEASURE, None), expected_pairs.clone());
            let mut chunks = pairwise_similarity_chunks(rows.clone(), MEASURE, None, 4).unwrap();
            same_scores(chunks.read_range(3..7).unwrap(), expected_pairs[3..7].iter().copied());
            while let Some((offset, values)) = chunks.next() {
                let end = offset + values.len();
                same_scores(values, expected_pairs[offset..end].iter().copied());
            }
        });
    }
}
