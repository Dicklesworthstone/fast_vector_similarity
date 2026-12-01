use fast_vector_similarity::{
    batch_similarity, kendall_tau, pairwise_similarity, pairwise_similarity_chunks,
    pairwise_similarity_condensed, pairwise_top_k, CandidateSelection, SearchOptions,
    SimilarityIndex, SimilarityMatch, SimilarityMeasure, StreamingTopK, StreamingTopKMany,
};
use ndarray::{s, Array1, Array2, ShapeBuilder};
use rayon::ThreadPoolBuilder;

const MEASURE: SimilarityMeasure = SimilarityMeasure::KendallTau;

// Direct pair comparisons, independent of sorting and inversion counting.
fn quadratic_tau(x: &[f64], y: &[f64]) -> f64 {
    if x.len() < 2 || x.iter().chain(y).any(|value| !value.is_finite()) {
        return f64::NAN;
    }
    let (mut concordant, mut discordant, mut untied_x, mut untied_y) = (0_u128, 0_u128, 0_u128, 0_u128);
    for i in 0..x.len() {
        for j in i + 1..x.len() {
            untied_x += u128::from(x[i] != x[j]);
            untied_y += u128::from(y[i] != y[j]);
            if x[i] != x[j] && y[i] != y[j] {
                if (x[i] < x[j]) == (y[i] < y[j]) {
                    concordant += 1;
                } else {
                    discordant += 1;
                }
            }
        }
    }
    if untied_x == 0 || untied_y == 0 {
        return f64::NAN;
    }
    let numerator = if concordant >= discordant {
        (concordant - discordant) as f64
    } else {
        -((discordant - concordant) as f64)
    };
    numerator / (untied_x as f64).sqrt() / (untied_y as f64).sqrt()
}

fn same(actual: f64, expected: f64) {
    assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
        "expected {expected:?}, got {actual:?}");
}

fn same_scores(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) { same(actual, expected); }
}

fn ranked(scores: &[f64], k: usize, eligible: impl Fn(usize) -> bool) -> Vec<SimilarityMatch> {
    let mut matches: Vec<_> = scores.iter().enumerate()
        .filter(|&(index, value)| value.is_finite() && eligible(index))
        .map(|(index, &score)| SimilarityMatch { index, score }).collect();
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
fn prepared_queries_match_all_small_ternary_pair_counts() {
    for dimensions in 0..=4 {
        let count = 3_usize.pow(dimensions as u32);
        let candidates = Array2::from_shape_fn((count, dimensions), |(row, column)| {
            ((row / 3_usize.pow(column as u32)) % 3) as f64 - 1.0
        });
        for query in candidates.rows() {
            let query = query.to_owned();
            let actual = batch_similarity(&query, &candidates, MEASURE, None);
            for (row, candidate) in candidates.rows().into_iter().enumerate() {
                let x = query.as_slice().unwrap();
                let y = candidate.as_slice().unwrap();
                same(actual[row], kendall_tau(x, y));
                let reference = quadratic_tau(x, y);
                assert!(actual[row].is_nan() && reference.is_nan() || (actual[row] - reference).abs() < 1e-15);
            }
        }
    }
}

fn fixture(dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((9, dimensions), |(r, c)| match r {
        1 => f64::MAX,
        2 => if c % 2 == 0 { -0.0 } else { 0.0 },
        3 => [f64::MAX, -f64::MAX, f64::from_bits(1), -f64::from_bits(1), 0.0][c % 5],
        6 if c == dimensions - 1 => f64::NAN,
        7 if c == dimensions - 1 => f64::NEG_INFINITY,
        _ => ((c * c + (r + 3) * c + r * 7) % 17) as f64,
    })
}

#[test]
fn raw_and_saved_indexes_keep_scalar_bits_for_strided_extreme_and_constant_inputs() {
    let rows = fixture(37);
    let fortran = Array2::from_shape_fn(rows.raw_dim().f(), |i| rows[i]);
    let reversed = rows.clone().slice_move(s![..;-1, ..;-1]);
    let padded = Array2::from_shape_fn((18, 74), |(r, c)| {
        if r % 2 == 0 && c % 2 == 0 { rows[(r / 2, c / 2)] } else { f64::NAN }
    }).slice_move(s![..;2, ..;2]);
    for candidates in [&rows, &fortran, &reversed, &padded] {
        let queries = rows.clone().slice_move(s![..;-1, ..;-1]);
        let expected = Array2::from_shape_fn((queries.nrows(), candidates.nrows()), |(q, c)| {
            kendall_tau(&queries.row(q).to_vec(), &candidates.row(c).to_vec())
        });
        let index = SimilarityIndex::new(candidates.clone(), MEASURE);
        let bytes = snapshot(&index);
        assert_eq!(&bytes[8..16], &[1, 0, 0, 0, 2, 0, 0, 0], "raw v1 format is unchanged");
        let loaded = SimilarityIndex::read_from(bytes.as_slice()).unwrap();
        let source = SimilarityIndex::new(queries.clone(), MEASURE);
        let selection = CandidateSelection::new(9, [0, 2, 3, 5, 8, 8]).unwrap();
        let options = SearchOptions { selection: Some(&selection), exclude_index: Some(3), min_score: Some(-0.5) };
        for workers in [1, 3] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                for target in [&index, &loaded] {
                    let many = target.scores_many(&queries, Some(77));
                    let prepared = target.scores_index(&source, Some(77)).unwrap();
                    for ((&a, &b), &reference) in many.iter().zip(&prepared).zip(&expected) {
                        same(a, reference); same(b, reference);
                    }
                    for (q, query) in queries.rows().into_iter().enumerate() {
                        // The owning Array1 still has a logical stride, with
                        // deliberately invalid padding excluded from scoring.
                        let query = Array1::from_iter(query.iter().flat_map(|&value| [value, f64::NAN]))
                            .slice_move(s![..;2]);
                        let reference = expected.row(q).to_vec();
                        same_scores(&batch_similarity(&query, candidates, MEASURE, None), &reference);
                        same_scores(&target.scores(&query, None), &reference);
                        assert_eq!(target.top_k_filtered(&query, 5, None, options).unwrap(),
                            ranked(&reference, 5, |i| selection.indices().contains(&i) && i != 3 && reference[i] >= -0.5));
                    }
                }
            });
        }
        assert_eq!(snapshot(&loaded), bytes);
    }
}

#[test]
fn streaming_and_pairwise_consumers_reuse_query_orders_without_changing_scores() {
    let rows = fixture(129).slice_move(s![..;-1, ..;-1]);
    let queries = rows.slice(s![..4, ..]).to_owned();
    let expected: Vec<_> = queries.rows().into_iter().map(|query| {
        ranked(&rows.rows().into_iter().map(|candidate| {
            kendall_tau(&query.to_vec(), &candidate.to_vec())
        }).collect::<Vec<_>>(), 6, |_| true)
    }).collect();
    for workers in [1, 3] {
        ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
            let source = SimilarityIndex::new(queries.clone(), MEASURE);
            let mut many = StreamingTopKMany::from_index(&source, 6, Some(819));
            let mut singles: Vec<_> = (0..queries.nrows())
                .map(|q| StreamingTopK::from_index(&source, q, 6, None).unwrap()).collect();
            drop(source);
            for (part, (start, end)) in [(0, 3), (3, 6), (6, 9)].into_iter().enumerate() {
                let block = rows.slice(s![start..end, ..]).to_owned();
                if part == 0 {
                    many.add_block(&block).unwrap();
                    for single in &mut singles { single.add_block(&block).unwrap(); }
                } else {
                    let index = SimilarityIndex::new(block, MEASURE);
                    if part == 1 {
                        many.add_index(&index).unwrap();
                        for single in &mut singles { single.add_index(&index).unwrap(); }
                    } else {
                        let bytes = snapshot(&index);
                        many.add_reader(bytes.as_slice(), 1).unwrap();
                        for single in &mut singles { single.add_reader(bytes.as_slice(), 2).unwrap(); }
                    }
                }
            }
            assert_eq!(many.matches(), expected);
            for (single, reference) in singles.iter().zip(&expected) { assert_eq!(single.matches(), reference); }

            let mut square = Array2::zeros((rows.nrows(), rows.nrows()));
            let mut pairs = Vec::new();
            for i in 0..rows.nrows() {
                for j in i..rows.nrows() {
                    let value = kendall_tau(&rows.row(i).to_vec(), &rows.row(j).to_vec());
                    square[(i, j)] = value;
                    square[(j, i)] = value;
                    if i != j { pairs.push(value); }
                }
            }
            let actual = pairwise_similarity(&rows, MEASURE, None);
            same_scores(actual.as_slice().unwrap(), square.as_slice().unwrap());
            same_scores(&pairwise_similarity_condensed(&rows, MEASURE, None), &pairs);
            let mut chunks = pairwise_similarity_chunks(rows.clone(), MEASURE, None, 4).unwrap();
            same_scores(&chunks.read_range(6..10).unwrap(), &pairs[6..10]);
            while let Some((offset, values)) = chunks.next() {
                same_scores(&values, &pairs[offset..offset + values.len()]);
            }
            let graph = pairwise_top_k(&rows, 4, MEASURE, None, Some(-0.5)).unwrap();
            for (i, neighbors) in graph.iter().enumerate() {
                let reference = square.row(i).to_vec();
                assert_eq!(neighbors, &ranked(&reference, 4, |j| j != i && reference[j] >= -0.5));
            }
        });
    }
}
