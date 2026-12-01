//! Reusable sampled-distance search must keep the scalar sampling contract.

use fast_vector_similarity::{
    approximate_distance_correlation_with_rng, batch_similarity, distance_correlation,
    pairwise_similarity, score_similarity, PairwiseFileTiles, ScoreFileTiles,
    SimilarityIndex, SimilarityMatch, SimilarityMeasure, StreamingTopK, StreamingTopKMany,
};
use ndarray::{s, Array1, Array2};
use rand::{rngs::StdRng, seq::IteratorRandom, RngCore, SeedableRng};
use rayon::ThreadPoolBuilder;
use std::{fs, path::PathBuf, sync::atomic::{AtomicU64, Ordering}};

const MEASURE: SimilarityMeasure = SimilarityMeasure::ApproximateDistanceCorrelation;

// Pin the pre-optimization public row-stream contract independently of the
// scorer's dispatch. The scalar API remains the numerical reference; changing
// candidate IDs, query grouping, or the named streams would change this oracle.
fn historical_seed(seed: u64, stream: u64, index: usize) -> u64 {
    fn mix(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
    mix(mix(seed ^ stream) ^ (index as u64).wrapping_add(0x9e37_79b9_7f4a_7c15))
}

fn scalar_rows(query: &Array1<f64>, rows: &Array2<f64>, seed: u64) -> Vec<f64> {
    rows.rows().into_iter().enumerate().map(|(row, candidate)| {
        let seed = historical_seed(seed, 0x4241_5443_485f_524f, row);
        score_similarity(query, &candidate.to_owned(), MEASURE, Some(seed))
    }).collect()
}

fn same_scores(actual: impl IntoIterator<Item = f64>, expected: impl IntoIterator<Item = f64>) {
    let actual: Vec<_> = actual.into_iter().collect();
    let expected: Vec<_> = expected.into_iter().collect();
    assert_eq!(actual.len(), expected.len());
    for (position, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
            "score {position}: expected {expected:?}, got {actual:?}");
    }
}

fn ranked(scores: &[f64]) -> Vec<SimilarityMatch> {
    let mut result: Vec<_> = scores.iter().copied().enumerate()
        .filter(|(_, score)| score.is_finite())
        .map(|(index, score)| SimilarityMatch { index, score }).collect();
    result.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.index.cmp(&b.index)));
    result
}

fn rows(dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((6, dimensions), |(row, column)| match row {
        2 => f64::MAX,
        3 if column + 1 == dimensions => f64::NAN,
        _ => ((column * column + column * (row * 7 + 3) + row * 11) % 53) as f64 - 26.0,
    })
}

fn padded_reverse(values: &Array1<f64>) -> Array1<f64> {
    Array1::from_iter(values.iter().rev().flat_map(|&value| [f64::NAN, value]))
        .slice_move(s![..;-2])
}

fn stored(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

#[test]
fn prepared_queries_match_scalar_bits_on_both_sides_of_the_sampling_cap() {
    let pools: Vec<_> = [1, 3].into_iter().map(|threads| {
        ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
    }).collect();
    for dimensions in [0, 1, 17, 999, 1000, 1001, 4097] {
        let source = rows(dimensions);
        // Unused backing values are invalid, while logical rows/coordinates
        // are reversed and strided. Sampling must still pair logical indices.
        let candidates = Array2::from_shape_fn((12, dimensions * 2), |(row, column)| {
            if row % 2 == 0 && column % 2 == 0 { source[(row / 2, column / 2)] }
            else { f64::INFINITY }
        }).slice_move(s![..;2, ..;2]).slice_move(s![..;-1, ..;-1]);
        let index = SimilarityIndex::new(candidates.clone(), MEASURE);
        for seed in [0, u64::MAX] {
            let query = padded_reverse(&candidates.row(0).to_owned());
            let expected = scalar_rows(&query, &candidates, seed);
            for pool in &pools {
                pool.install(|| {
                    same_scores(batch_similarity(&query, &candidates, MEASURE, Some(seed)), expected.clone());
                    same_scores(index.scores(&query, Some(seed)), expected.clone());
                    assert_eq!(index.top_k(&query, 20, Some(seed)), ranked(&expected));
                });
            }
            if dimensions <= 1000 {
                let exact: Vec<_> = candidates.rows().into_iter()
                    .map(|row| distance_correlation(&query, &row.to_owned())).collect();
                same_scores(expected, exact);
            }
        }
    }
}

#[test]
fn global_sampled_streams_survive_raw_prepared_and_saved_blocks() {
    for dimensions in [31, 1000, 1001, 4097] {
        let candidates = rows(dimensions);
        let queries = Array2::from_shape_fn((3, dimensions), |(row, column)| {
            candidates[([0, 1, 2][row], dimensions - column - 1)]
        });
        let prepared_queries = SimilarityIndex::new(queries.clone(), MEASURE);
        for seed in [0, u64::MAX] {
            let expected: Vec<_> = queries.rows().into_iter()
                .map(|query| ranked(&scalar_rows(&query.to_owned(), &candidates, seed))).collect();
            let mut many = StreamingTopKMany::from_index(&prepared_queries, 20, Some(seed));
            let mut single = StreamingTopK::from_index(&prepared_queries, 0, 20, Some(seed)).unwrap();
            let prefix = candidates.slice(s![..2, ..]).to_owned();
            let middle = SimilarityIndex::new(candidates.slice(s![2..4, ..]).to_owned(), MEASURE);
            let suffix = stored(&SimilarityIndex::new(candidates.slice(s![4.., ..]).to_owned(), MEASURE));
            many.add_block(&prefix).unwrap();
            single.add_block(&prefix).unwrap();
            many.add_index(&middle).unwrap();
            single.add_index(&middle).unwrap();
            many.add_reader(suffix.as_slice(), 1).unwrap();
            single.add_reader(suffix.as_slice(), 2).unwrap();
            assert_eq!(many.matches(), expected);
            assert_eq!(single.matches(), expected[0]);
        }
    }
}

#[test]
fn unsampled_nonfinite_candidates_are_rejected_even_for_constant_queries() {
    let dimensions = 4097;
    let seed = 71;
    let row_seed = historical_seed(seed, 0x4241_5443_485f_524f, 1);
    let rng_seed = historical_seed(row_seed, 0x6469_7374_616e_6365, 0);
    let subset = (0..dimensions).choose_multiple(&mut StdRng::seed_from_u64(rng_seed), 1000);
    let unsampled = (0..dimensions).find(|position| !subset.contains(position)).unwrap();
    for query in [Array1::from_elem(dimensions, 7.0), rows(dimensions).row(0).to_owned()] {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut candidates = Array2::from_shape_fn((2, dimensions), |(_, column)| column as f64);
            candidates[(1, unsampled)] = invalid;
            let expected = scalar_rows(&query, &candidates, seed);
            assert!(expected[0].is_finite() && expected[1].is_nan());
            same_scores(batch_similarity(&query, &candidates, MEASURE, Some(seed)), expected.clone());
            same_scores(SimilarityIndex::new(candidates, MEASURE).scores(&query, Some(seed)), expected);
            let mut rng = StdRng::seed_from_u64(rng_seed);
            let mut contaminated = query.clone();
            contaminated[unsampled] = invalid;
            assert!(approximate_distance_correlation_with_rng(&query, &contaminated, &mut rng).is_nan());
            assert_eq!(rng.next_u64(), StdRng::seed_from_u64(rng_seed).next_u64());
        }
    }
}

struct TestDir(PathBuf);
impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!("fvs-sampled-search-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

#[test]
fn bounded_score_and_pairwise_tiles_keep_scalar_scores_and_pair_streams() {
    let directory = TestDir::new();
    let queries_path = directory.0.join("queries.fvs");
    let candidates_path = directory.0.join("candidates.fvs");
    let seed = 919;
    for dimensions in [37, 1000, 1001] {
        let candidates = rows(dimensions);
        let queries = candidates.slice(s![..3, ..;-1]).to_owned();
        SimilarityIndex::new(queries.clone(), MEASURE).save(&queries_path).unwrap();
        SimilarityIndex::new(candidates.clone(), MEASURE).save(&candidates_path).unwrap();
        let expected: Vec<_> = queries.rows().into_iter()
            .map(|query| scalar_rows(&query.to_owned(), &candidates, seed)).collect();
        let mut tiles = ScoreFileTiles::open(&queries_path, &candidates_path, Some(seed), 2, 3).unwrap();
        for tile in tiles.by_ref() {
            let (row, column, values) = tile.unwrap();
            for ((i, j), &value) in values.indexed_iter() {
                same_scores([value], [expected[row + i][column + j]]);
            }
        }
        assert!(tiles.is_validated());

        let mut pair_expected = Array2::zeros((candidates.nrows(), candidates.nrows()));
        for row in 0..candidates.nrows() {
            let query_seed = historical_seed(seed, 0x7061_6972_7769_7365, row);
            let row_scores = scalar_rows(&candidates.row(row).to_owned(), &candidates, query_seed);
            for column in row..candidates.nrows() {
                pair_expected[(row, column)] = row_scores[column];
                pair_expected[(column, row)] = row_scores[column];
            }
        }
        same_scores(pairwise_similarity(&candidates, MEASURE, Some(seed)).iter().copied(),
            pair_expected.iter().copied());
        let mut tiles = PairwiseFileTiles::open(&candidates_path, Some(seed), 2, false).unwrap();
        for tile in tiles.by_ref() {
            let (row, column, values) = tile.unwrap();
            for ((i, j), &value) in values.indexed_iter() {
                same_scores([value], [pair_expected[(row + i, column + j)]]);
            }
        }
        assert!(tiles.is_validated());
    }
}
