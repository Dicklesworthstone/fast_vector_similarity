use fast_vector_similarity::{
    batch_similarity, pairwise_distances, pairwise_distances_condensed, pairwise_similarity,
    pairwise_similarity_condensed, pairwise_top_k, score_similarity, PairwiseChunksError,
    PairwiseRangeError, SearchError, SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{s, Array2, ShapeBuilder};
use rayon::ThreadPoolBuilder;

fn snapshot(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

fn same(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits(), "{a:?} != {b:?}");
    }
}

fn upper(matrix: &Array2<f64>) -> Vec<f64> {
    (0..matrix.nrows()).flat_map(|i| (i + 1..matrix.nrows()).map(move |j| matrix[(i, j)])).collect()
}

// Independently encode the existing public unordered-pair random stream.
fn derive(seed: u64, stream: u64, index: u64) -> u64 {
    fn mix(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
    mix(mix(seed ^ stream) ^ index.wrapping_add(0x9e37_79b9_7f4a_7c15))
}

fn reference(rows: &Array2<f64>, measure: SimilarityMeasure, seed: u64) -> Array2<f64> {
    let mut output = Array2::zeros((rows.nrows(), rows.nrows()));
    for i in 0..rows.nrows() {
        let query = rows.row(i).to_owned();
        let row_seed = derive(seed, 0x7061_6972_7769_7365, i as u64);
        let raw = batch_similarity(&query, rows, measure, Some(row_seed));
        for j in i..rows.nrows() {
            let pair_seed = derive(row_seed, 0x4241_5443_485f_524f, j as u64);
            let scalar = score_similarity(&query, &rows.row(j).to_owned(), measure, Some(pair_seed));
            assert!(raw[j].is_nan() && scalar.is_nan() || (raw[j] - scalar).abs() < 3e-14);
            output[(i, j)] = raw[j];
            output[(j, i)] = raw[j];
        }
    }
    output
}

fn distances(scores: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn(scores.dim(), |(i, j)| {
        if i == j { 0.0 } else if scores[(i, j)].is_finite() { (1.0 - scores[(i, j)]).max(0.0) } else { f64::NAN }
    })
}

fn neighbors(scores: &Array2<f64>, k: usize, minimum: f64) -> Vec<Vec<SimilarityMatch>> {
    scores.rows().into_iter().enumerate().map(|(i, row)| {
        let mut matches: Vec<_> = row.iter().enumerate()
            .filter(|&(j, value)| i != j && value.is_finite() && *value >= minimum)
            .map(|(index, &score)| SimilarityMatch { index, score }).collect();
        matches.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.index.cmp(&b.index)));
        matches.truncate(k);
        matches
    }).collect()
}

fn fixture() -> Array2<f64> {
    Array2::from_shape_fn((9, 37), |(r, c)| match r {
        1 => 3.0,
        2 => if c % 2 == 0 { -0.0 } else { 0.0 },
        3 => [f64::MAX, -f64::MAX, f64::from_bits(1), -f64::from_bits(1), 0.0][c % 5],
        5 if c == 36 => f64::NAN,
        6 if c == 36 => f64::INFINITY,
        _ => ((c * c + (r % 4 + 3) * c + r % 4 * 7) % 23) as f64 - 11.0,
    })
}

#[test]
fn prepared_and_saved_pairwise_methods_match_raw_and_scalar_contracts_for_every_metric() {
    let rows = fixture();
    let fortran = Array2::from_shape_fn(rows.raw_dim().f(), |i| rows[i]);
    let reversed = rows.clone().slice_move(s![..;-1, ..;-1]);
    let padded = Array2::from_shape_fn((18, 74), |(r, c)| {
        if r % 2 == 0 && c % 2 == 0 { rows[(r / 2, c / 2)] } else { f64::NAN }
    }).slice_move(s![..;2, ..;2]);
    for measure in SimilarityMeasure::ALL {
        for rows in [&rows, &fortran, &reversed, &padded] {
            let expected = reference(rows, measure, 418);
            let expected_distances = distances(&expected);
            let index = SimilarityIndex::new(rows.clone(), measure);
            let saved = snapshot(&index);
            let restored = SimilarityIndex::read_from(saved.as_slice()).unwrap();
            for workers in [1, 3] {
                ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                    for index in [&index, &restored] {
                        same(index.pairwise_similarity(Some(418)).as_slice().unwrap(), expected.as_slice().unwrap());
                        same(index.pairwise_distances(Some(418)).as_slice().unwrap(), expected_distances.as_slice().unwrap());
                        same(&index.pairwise_similarity_condensed(Some(418)), &upper(&expected));
                        same(&index.pairwise_distances_condensed(Some(418)), &upper(&expected_distances));
                        assert_eq!(index.pairwise_top_k(4, Some(418), Some(-0.25)).unwrap(), neighbors(&expected, 4, -0.25));
                    }
                    same(pairwise_similarity(rows, measure, Some(418)).as_slice().unwrap(), expected.as_slice().unwrap());
                    same(pairwise_distances(rows, measure, Some(418)).as_slice().unwrap(), expected_distances.as_slice().unwrap());
                    same(&pairwise_similarity_condensed(rows, measure, Some(418)), &upper(&expected));
                    same(&pairwise_distances_condensed(rows, measure, Some(418)), &upper(&expected_distances));
                    assert_eq!(pairwise_top_k(rows, 4, measure, Some(418), Some(-0.25)).unwrap(), neighbors(&expected, 4, -0.25));
                });
            }
            assert_eq!(snapshot(&index), saved);
            assert_eq!(snapshot(&restored), saved);
        }
    }
}

#[test]
fn independent_iterators_and_clones_keep_saved_corpus_alive_and_preserve_ranges() {
    let rows = fixture();
    for measure in SimilarityMeasure::ALL {
        let saved = snapshot(&SimilarityIndex::new(rows.clone(), measure));
        let source = SimilarityIndex::read_from(saved.as_slice()).unwrap();
        let expected = upper(&reference(&rows, measure, 71));
        let expected_distances: Vec<_> = expected.iter().map(|&score| {
            if score.is_finite() { (1.0 - score).max(0.0) } else { f64::NAN }
        }).collect();
        let clone = source.clone();
        let mut first = source.pairwise_similarity_chunks(Some(71), 4).unwrap();
        let mut second = clone.pairwise_similarity_chunks(Some(71), 7).unwrap();
        let mut distance = source.pairwise_distances_chunks(Some(71), 5).unwrap();
        assert_eq!(snapshot(&source), saved);
        drop(source);
        drop(clone);
        same(&first.read_range(6..10).unwrap(), &expected[6..10]);
        assert_eq!(first.offset(), 0);
        assert_eq!(first.read_range(1..6).unwrap_err(), PairwiseRangeError::ExceedsChunkSize);
        first.seek(6).unwrap();
        let (offset, values) = first.next().unwrap();
        assert_eq!(offset, 6);
        same(&values, &expected[6..10]);
        assert_eq!(first.offset(), 10);
        first.seek(0).unwrap();
        let (actual_first, actual_second) = rayon::join(
            || first.flat_map(|(_, values)| values).collect::<Vec<_>>(),
            || second.by_ref().flat_map(|(_, values)| values).collect::<Vec<_>>(),
        );
        same(&actual_first, &expected);
        same(&actual_second, &expected);
        assert!(second.next().is_none());
        same(&distance.by_ref().flat_map(|(_, values)| values).collect::<Vec<_>>(), &expected_distances);
        distance.seek(0).unwrap();
        same(&distance.next().unwrap().1, &expected_distances[..5]);
    }
}

#[test]
fn sampled_pair_streams_and_unspecified_seed_replays_survive_prepared_queries() {
    let rows = Array2::from_shape_fn((6, 1031), |(r, c)| ((c * c + (r + 7) * c + 13 * r) % 43) as f64);
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let source = SimilarityIndex::new(rows.clone(), measure);
        let before = snapshot(&source);
        for seed in [0, u64::MAX] {
            let expected = reference(&rows, measure, seed);
            let (matrix, graph) = rayon::join(
                || source.pairwise_similarity(Some(seed)),
                || source.pairwise_top_k(3, Some(seed), None).unwrap(),
            );
            same(matrix.as_slice().unwrap(), expected.as_slice().unwrap());
            assert_eq!(graph, neighbors(&expected, 3, f64::NEG_INFINITY));
            for size in [1, 4, 100] {
                let actual: Vec<_> = source.pairwise_similarity_chunks(Some(seed), size).unwrap()
                    .flat_map(|(_, values)| values).collect();
                same(&actual, &upper(&expected));
            }
        }
        let mut unseeded = source.pairwise_similarity_chunks(None, 5).unwrap();
        let repeated = unseeded.read_range(0..5).unwrap();
        same(&unseeded.next().unwrap().1, &repeated);
        unseeded.seek(0).unwrap();
        same(&unseeded.next().unwrap().1, &repeated);
        assert_eq!(snapshot(&source), before);
    }
}

#[test]
fn empty_shapes_and_invalid_parameters_keep_the_existing_contracts() {
    for measure in SimilarityMeasure::ALL {
        for shape in [(0, 0), (0, 17), (1, 0), (1, 7), (3, 0)] {
            let rows = Array2::zeros(shape);
            let index = SimilarityIndex::new(rows.clone(), measure);
            let expected = pairwise_similarity(&rows, measure, Some(17));
            same(index.pairwise_similarity(Some(17)).as_slice().unwrap(), expected.as_slice().unwrap());
            same(index.pairwise_distances(Some(17)).as_slice().unwrap(), distances(&expected).as_slice().unwrap());
            let actual: Vec<_> = index.pairwise_similarity_chunks(Some(17), 2).unwrap()
                .flat_map(|(_, values)| values).collect();
            same(&actual, &upper(&expected));
            assert_eq!(index.pairwise_top_k(0, None, None).unwrap(), vec![Vec::<SimilarityMatch>::new(); shape.0]);
            assert!(matches!(index.pairwise_top_k(0, None, Some(f64::NAN)), Err(SearchError::InvalidMinScore)));
            assert!(matches!(index.pairwise_similarity_chunks(None, 0), Err(PairwiseChunksError::ZeroChunkSize)));
            assert!(matches!(index.pairwise_distances_chunks(None, usize::MAX), Err(PairwiseChunksError::ChunkSizeOverflow)));
        }
    }
    let huge = SimilarityIndex::new(Array2::zeros((usize::MAX / 16, 0)), SimilarityMeasure::KendallTau);
    assert!(matches!(huge.pairwise_similarity_chunks(None, 1), Err(PairwiseChunksError::PairCountOverflow)));
}
