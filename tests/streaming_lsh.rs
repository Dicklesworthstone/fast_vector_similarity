//! Independent LSH shards share one transactional, globally numbered stream.

use fast_vector_similarity::{
    batch_similarity, CandidateSelection, CosineLshIndex, SearchOptions, SimilarityIndex,
    SimilarityMatch, SimilarityMeasure, StreamingSearchError, StreamingTopK, StreamingTopKMany,
};
use ndarray::{array, s, Array1, Array2, ShapeBuilder};
use rayon::ThreadPoolBuilder;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

const COSINE: SimilarityMeasure = SimilarityMeasure::CosineSimilarity;

fn cosine(rows: Array2<f64>) -> SimilarityIndex { SimilarityIndex::new(rows, COSINE) }

fn lsh(rows: Array2<f64>, tables: usize, bits: usize, seed: u64) -> CosineLshIndex {
    CosineLshIndex::from_index(&cosine(rows), tables, bits, seed).unwrap()
}

fn fixture() -> (Array2<f64>, Array2<f64>) {
    let mut rows = Array2::from_shape_fn((81, 9).f(), |(r, c)| {
        ((r * 17 + c * c + r * c * 3) % 43) as f64 - 21.0
    });
    for column in 0..9 {
        rows[(5, column)] = if column % 2 == 0 { f64::MAX } else { -f64::MAX / 3.0 };
        rows[(6, column)] = f64::from_bits((column + 1) as u64);
    }
    let duplicate = rows.row(0).to_owned();
    for row in [30, 63] { rows.row_mut(row).assign(&duplicate); }
    rows.row_mut(79).fill(0.0);
    rows.row_mut(80).fill(f64::NAN);
    let queries = Array2::from_shape_fn((5, 9), |(r, c)| rows[([0, 5, 6, 17, 79][r], c)]);
    (queries, rows)
}

fn same(actual: &[SimilarityMatch], expected: &[SimilarityMatch]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!((actual.index, actual.score.to_bits()), (expected.index, expected.score.to_bits()));
    }
}

fn ranked(scores: &[f64], eligible: &[bool], k: usize) -> Vec<SimilarityMatch> {
    let mut result: Vec<_> = scores.iter().enumerate()
        .filter(|&(row, score)| eligible[row] && score.is_finite())
        .map(|(index, &score)| SimilarityMatch { index, score }).collect();
    result.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.index.cmp(&b.index)));
    result.truncate(k);
    result
}

fn scores(queries: &Array2<f64>, rows: &Array2<f64>) -> Vec<Vec<f64>> {
    queries.rows().into_iter().map(|query| batch_similarity(&query.to_owned(), rows, COSINE, None)).collect()
}

#[test]
fn independent_shards_and_exact_blocks_match_materialized_candidate_union_bitwise() {
    let (queries, rows) = fixture();
    let scores = scores(&queries, &rows);
    let a = lsh(rows.slice(s![3..28, ..]).to_owned(), 3, 4, 17);
    let empty = lsh(Array2::zeros((0, 9)), 1, 1, 9);
    let middle = cosine(rows.slice(s![28..32, ..]).to_owned());
    let b = lsh(rows.slice(s![32.., ..]).to_owned(), 5, 5, u64::MAX);
    for exhaustive in [false, true] {
        for workers in [1, 3] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                for k in [0, 1, 9, usize::MAX] {
                    let mut many = StreamingTopKMany::new(queries.clone(), k, COSINE, Some(932));
                    // Own prepared query data, then release the saved source.
                    let prepared = cosine(queries.clone());
                    let mut bytes = Vec::new();
                    prepared.write_to(&mut bytes).unwrap();
                    let saved = SimilarityIndex::read_from(bytes.as_slice()).unwrap();
                    let mut owned = StreamingTopKMany::from_index(&saved, k, None);
                    let mut singles: Vec<_> = (0..queries.nrows())
                        .map(|row| StreamingTopK::from_index(&saved, row, k, None).unwrap()).collect();
                    drop(saved);
                    let mut eligible = vec![vec![false; rows.nrows()]; queries.nrows()];
                    let prefix = rows.slice(s![..3, ..]).to_owned();
                    many.add_block(&prefix).unwrap();
                    owned.add_block(&prefix).unwrap();
                    for single in &mut singles { single.add_block(&prefix).unwrap(); }
                    for allowed in &mut eligible { allowed[..3].fill(true); }
                    for (shard, start, end, low_probes) in [(&a, 3, 28, 2), (&empty, 28, 28, 1), (&b, 32, 81, 3)] {
                        if start == 32 {
                            many.add_index(&middle).unwrap();
                            owned.add_index(&middle).unwrap();
                            for single in &mut singles { single.add_index(&middle).unwrap(); }
                            for allowed in &mut eligible { allowed[28..32].fill(true); }
                        }
                        let probes = if exhaustive { shard.max_probes_per_table() } else { low_probes };
                        for (query, allowed) in eligible.iter_mut().enumerate() {
                            // Materialized candidates plus full original-coordinate
                            // scores form an oracle independent of streaming merging.
                            for &local in shard.candidates(&queries.row(query).to_owned(), probes).unwrap().indices() {
                                allowed[start + local] = true;
                            }
                        }
                        many.add_lsh_index(shard, probes).unwrap();
                        owned.add_lsh_index(shard, probes).unwrap();
                        for single in &mut singles { single.add_lsh_index(shard, probes).unwrap(); }
                        assert_eq!((many.rows_seen(), owned.rows_seen()), (end, end));
                        for query in 0..queries.nrows() {
                            let expected = ranked(&scores[query], &eligible[query], k);
                            same(&many.matches()[query], &expected);
                            same(&owned.matches()[query], &expected);
                            same(singles[query].matches(), &expected);
                            assert_eq!(singles[query].rows_seen(), end);
                        }
                    }
                    if exhaustive {
                        for query in 0..queries.nrows() {
                            same(&many.matches()[query], &ranked(&scores[query], &vec![true; rows.nrows()], k));
                        }
                    }
                }
            });
        }
    }
}

#[test]
fn shared_and_per_query_filters_keep_local_ids_global_exclusions_and_prior_eligibility() {
    let (queries, rows) = fixture();
    let scores = scores(&queries, &rows);
    let excluded = [Some(0), Some(35), Some(usize::MAX), Some(50), None];
    let mut many = StreamingTopKMany::new(queries.clone(), 7, COSINE, None);
    let mut shared = StreamingTopKMany::new(queries.clone(), 7, COSINE, None);
    let mut single = StreamingTopK::new(queries.row(2).to_owned(), 7, COSINE, None);
    let mut eligible = vec![vec![false; rows.nrows()]; queries.nrows()];
    let mut common_eligible = eligible.clone();
    let mut single_eligible = vec![false; rows.nrows()];
    for (part, (start, end)) in [(0, 17), (17, 41), (41, 81)].into_iter().enumerate() {
        let shard = lsh(rows.slice(s![start..end, ..]).to_owned(), part + 1, part + 2, part as u64 + 71);
        let probes = part + 2;
        let sparse = CandidateSelection::new(shard.len(), [0, 3, 3, shard.len() - 1]).unwrap();
        let dense = CandidateSelection::new(shard.len(), (0..shard.len()).filter(|id| id % 3 != 1)).unwrap();
        let empty = CandidateSelection::new(shard.len(), []).unwrap();
        let options = [
            SearchOptions { selection: Some(&sparse), exclude_index: Some(0), min_score: None },
            SearchOptions { selection: Some(&dense), exclude_index: Some(1), min_score: Some(-0.4) },
            SearchOptions { selection: None, exclude_index: Some(3), min_score: Some(scores[2][start]) },
            SearchOptions { selection: Some(&empty), ..SearchOptions::default() },
            SearchOptions::default(),
        ];
        let common = SearchOptions { selection: Some(&dense), exclude_index: Some(3), min_score: Some(0.0) };
        for query in 0..queries.nrows() {
            for &local in shard.candidates(&queries.row(query).to_owned(), probes).unwrap().indices() {
                let global = start + local;
                let allowed = |option: SearchOptions<'_>| option.selection.map_or(true, |selection| {
                    selection.indices().binary_search(&local).is_ok()
                }) && option.exclude_index != Some(local)
                    && option.min_score.map_or(true, |min| scores[query][global] >= min);
                eligible[query][global] = allowed(options[query]) && excluded[query] != Some(global);
                common_eligible[query][global] = allowed(common) && excluded[query] != Some(global);
                if query == 2 { single_eligible[global] = allowed(common); }
            }
        }
        many.add_lsh_index_with_options(&shard, probes, &options, Some(&excluded)).unwrap();
        shared.add_lsh_index_filtered(&shard, probes, common, Some(&excluded)).unwrap();
        single.add_lsh_index_filtered(&shard, probes, common).unwrap();
        for query in 0..queries.nrows() {
            same(&many.matches()[query], &ranked(&scores[query], &eligible[query], 7));
            same(&shared.matches()[query], &ranked(&scores[query], &common_eligible[query], 7));
        }
        same(single.matches(), &ranked(&scores[2], &single_eligible, 7));
        assert_eq!((many.rows_seen(), shared.rows_seen(), single.rows_seen()), (end, end, end));
    }
    let before = many.matches().to_vec();
    let extra = lsh(Array2::ones((1, 9)), 1, 1, 0);
    many.add_lsh_index_filtered(&extra, 2, SearchOptions { min_score: Some(2.0), ..SearchOptions::default() }, None).unwrap();
    assert_eq!(many.matches(), before, "later thresholds must not remove earlier matches");
    assert_eq!(many.rows_seen(), rows.nrows() + 1);
}

struct TempFile(PathBuf);
impl TempFile {
    fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!("fvs-streaming-lsh-{}-{}.bin", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}
impl Drop for TempFile { fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); } }

fn bytes(index: &CosineLshIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

#[test]
fn saved_shards_support_shared_and_distinct_filters_and_release_the_file() {
    let (queries, rows) = fixture();
    let shard = lsh(rows, 4, 5, 31);
    let file = TempFile::new(&bytes(&shard));
    let sparse = CandidateSelection::new(shard.len(), [0, 5, 6, 30, 63, 79, 80]).unwrap();
    let common = SearchOptions { selection: Some(&sparse), exclude_index: Some(0), min_score: Some(-0.5) };
    let options = [SearchOptions::default(), common, SearchOptions::default(), common, common];
    let excluded = [Some(63), None, Some(usize::MAX), Some(5), Some(0)];
    let mut actual = StreamingTopKMany::new(queries.clone(), 9, COSINE, None);
    let mut expected = StreamingTopKMany::new(queries.clone(), 9, COSINE, None);
    let mut one = StreamingTopK::new(queries.row(0).to_owned(), 9, COSINE, None);
    let mut one_expected = StreamingTopK::new(queries.row(0).to_owned(), 9, COSINE, None);
    actual.add_lsh_file(&file.0, 3).unwrap();
    expected.add_lsh_index(&shard, 3).unwrap();
    one.add_lsh_file(&file.0, 3).unwrap();
    one_expected.add_lsh_index(&shard, 3).unwrap();
    actual.add_lsh_file_filtered(&file.0, 7, common, Some(&excluded)).unwrap();
    expected.add_lsh_index_filtered(&shard, 7, common, Some(&excluded)).unwrap();
    one.add_lsh_file_filtered(&file.0, 7, common).unwrap();
    one_expected.add_lsh_index_filtered(&shard, 7, common).unwrap();
    actual.add_lsh_file_with_options(&file.0, 32, &options, Some(&excluded)).unwrap();
    expected.add_lsh_index_with_options(&shard, 32, &options, Some(&excluded)).unwrap();
    std::fs::remove_file(&file.0).unwrap();
    for (actual, expected) in actual.matches().iter().zip(expected.matches()) { same(actual, expected); }
    same(one.matches(), one_expected.matches());
    assert_eq!(actual.rows_seen(), shard.len() * 3);
    assert_eq!(one.rows_seen(), shard.len() * 2);
}

#[test]
fn corrupt_files_and_bad_append_parameters_never_change_any_stream_state() {
    let shard = lsh(array![[1.0, 2.0], [-1.0, 2.0], [0.0, 0.0]], 2, 3, 12);
    let saved = bytes(&shard);
    let valid = TempFile::new(&saved);
    let mut damaged = saved.clone();
    let last = damaged.len() - 1;
    damaged[last] ^= 1;
    let mut trailing = saved.clone();
    trailing.push(0);
    let corrupt: Vec<_> = [Vec::new(), saved[..saved.len() / 2].to_vec(), damaged, trailing]
        .iter().map(|data| TempFile::new(data)).collect();
    let wrong_schema = TempFile::new(&bytes(&lsh(Array2::zeros((0, 3)), 1, 1, 0)));
    for k in [0, 3] {
        for queries in [array![[1.0, 2.0], [0.0, 0.0]], Array2::zeros((0, 2)), Array2::zeros((2, 2))] {
            let mut many = StreamingTopKMany::new(queries.clone(), k, COSINE, None);
            let mut single = StreamingTopK::new(array![1.0, 2.0], k, COSINE, None);
            many.add_lsh_index(&shard, 1).unwrap();
            single.add_lsh_index(&shard, 1).unwrap();
            let before = many.matches().to_vec();
            let single_before = single.matches().to_vec();
            for file in &corrupt {
                assert!(many.add_lsh_file(&file.0, 1).is_err());
                assert!(single.add_lsh_file(&file.0, 1).is_err());
            }
            for file in [&valid, &wrong_schema] {
                assert_eq!(many.add_lsh_file(&file.0, 0).unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
                assert_eq!(single.add_lsh_file(&file.0, 0).unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
            }
            let invalid = SearchOptions { min_score: Some(f64::NAN), ..SearchOptions::default() };
            assert!(many.add_lsh_file_filtered(&valid.0, 1, invalid, None).is_err());
            assert!(single.add_lsh_file_filtered(&valid.0, 1, invalid).is_err());
            assert!(many.add_lsh_file_with_options(&valid.0, 1, &[], Some(&[None])).is_err());
            assert_eq!(many.rows_seen(), shard.len());
            assert_eq!(single.rows_seen(), shard.len());
            assert_eq!(many.matches(), before);
            assert_eq!(single.matches(), single_before);
        }
    }
}

#[test]
fn schema_filters_probes_and_counts_validate_even_on_all_empty_fast_paths() {
    let wrong_selection = CandidateSelection::new(99, []).unwrap();
    for rows in [Array2::zeros((0, 2)), Array2::zeros((3, 2)), array![[1.0, 2.0]]] {
        let shard = lsh(rows, 1, 3, 0);
        for k in [0, 5] {
            for count in [0, 1, 3] {
                let mut many = StreamingTopKMany::new(Array2::zeros((count, 2)), k, COSINE, None);
                let mut single = StreamingTopK::new(array![0.0, 0.0], k, COSINE, None);
                let invalid_options = [
                    SearchOptions { selection: Some(&wrong_selection), ..SearchOptions::default() },
                    SearchOptions { exclude_index: Some(shard.len()), ..SearchOptions::default() },
                    SearchOptions { min_score: Some(f64::NAN), ..SearchOptions::default() },
                ];
                for option in invalid_options {
                    assert!(many.add_lsh_index_filtered(&shard, 1, option, None).is_err());
                    assert!(single.add_lsh_index_filtered(&shard, 1, option).is_err());
                    if count > 0 {
                        let mut options = vec![SearchOptions::default(); count];
                        options[count - 1] = option;
                        assert!(many.add_lsh_index_with_options(&shard, 1, &options, None).is_err());
                    }
                }
                for probes in [0, 9, usize::MAX] {
                    assert!(matches!(many.add_lsh_index(&shard, probes), Err(StreamingSearchError::InvalidLshProbeCount { .. })));
                    assert!(matches!(single.add_lsh_index(&shard, probes), Err(StreamingSearchError::InvalidLshProbeCount { .. })));
                }
                assert!(many.add_lsh_index_filtered(&shard, 1, SearchOptions::default(), Some(&vec![None; count + 1])).is_err());
                assert!(many.add_lsh_index_with_options(&shard, 1, &vec![SearchOptions::default(); count + 1], None).is_err());
                let wrong_dim = lsh(Array2::zeros((0, 3)), 1, 1, 0);
                assert!(matches!(many.add_lsh_index(&wrong_dim, 1), Err(StreamingSearchError::BlockDimensionMismatch { .. })));
                assert!(matches!(single.add_lsh_index(&wrong_dim, 1), Err(StreamingSearchError::BlockDimensionMismatch { .. })));
                assert_eq!((many.rows_seen(), single.rows_seen()), (0, 0));
                assert!(many.matches().iter().all(Vec::is_empty));
                assert!(single.matches().is_empty());
                many.add_lsh_index_with_options(&shard, 8, &vec![SearchOptions::default(); count], Some(&vec![Some(usize::MAX); count])).unwrap();
                single.add_lsh_index(&shard, 8).unwrap();
                assert_eq!((many.rows_seen(), single.rows_seen()), (shard.len(), shard.len()));
            }
        }
    }
    let shard = lsh(Array2::zeros((0, 2)), 1, 1, 0);
    for measure in SimilarityMeasure::ALL.into_iter().filter(|&measure| measure != COSINE) {
        let mut single = StreamingTopK::new(Array1::zeros(2), 0, measure, None);
        let mut many = StreamingTopKMany::new(Array2::zeros((0, 2)), 0, measure, None);
        assert!(matches!(single.add_lsh_index(&shard, 1), Err(StreamingSearchError::IndexMeasureMismatch { .. })));
        assert!(matches!(many.add_lsh_index(&shard, 1), Err(StreamingSearchError::IndexMeasureMismatch { .. })));
    }
    // Zero-coordinate shards still consume all of their row positions.
    let empty_vectors = lsh(Array2::zeros((5, 0)), 1, 1, 0);
    let mut single = StreamingTopK::new(Array1::zeros(0), 3, COSINE, None);
    let mut many = StreamingTopKMany::new(Array2::zeros((3, 0)), 3, COSINE, None);
    single.add_lsh_index(&empty_vectors, 2).unwrap();
    many.add_lsh_index(&empty_vectors, 2).unwrap();
    assert_eq!((single.rows_seen(), many.rows_seen()), (5, 5));
    assert!(single.matches().is_empty());
    assert!(many.matches().iter().all(Vec::is_empty));
}

#[test]
fn one_query_many_matches_single_with_large_duplicate_buckets_and_global_ties() {
    let rows = Array2::from_shape_fn((2_053, 1), |(row, _)| if row < 2_001 { 1.0 } else { -1.0 });
    let shard = lsh(rows, 8, 1, 93);
    for workers in [1, 3] {
        ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
            let mut many = StreamingTopKMany::new(array![[1.0]], 11, COSINE, None);
            let mut single = StreamingTopK::new(array![1.0], 11, COSINE, None);
            for _ in 0..3 {
                many.add_lsh_index(&shard, 1).unwrap();
                single.add_lsh_index(&shard, 1).unwrap();
                same(&many.matches()[0], single.matches());
                assert_eq!(single.matches().iter().map(|hit| hit.index).collect::<Vec<_>>(), (0..11).collect::<Vec<_>>());
                assert!(single.matches().iter().all(|hit| hit.score.to_bits() == 1.0f64.to_bits()));
            }
            assert_eq!(many.rows_seen(), shard.len() * 3);
        });
    }
}

#[test]
fn removed_and_replaced_shard_rows_preserve_global_slots_across_saved_generations() {
    let rows = array![[1.0, 2.0], [2.0, 1.0], [-1.0, -2.0], [0.0, 0.0]];
    let original = lsh(rows.clone(), 3, 3, 18);
    let edited = original.without_rows(&[0, 2, 2]).unwrap()
        .with_replaced(&[3], array![[1.0, 2.0]]).unwrap();
    let file = TempFile::new(&bytes(&edited));
    let mut expected_rows = Array2::zeros((8, 2));
    expected_rows.slice_mut(s![..4, ..]).assign(&rows);
    expected_rows.row_mut(5).assign(&rows.row(1));
    expected_rows.row_mut(7).assign(&rows.row(0));
    let queries = array![[1.0, 2.0], [-1.0, -2.0]];
    let scores = scores(&queries, &expected_rows);
    let mut many = StreamingTopKMany::new(queries.clone(), 8, COSINE, None);
    let mut single = StreamingTopK::new(queries.row(0).to_owned(), 8, COSINE, None);
    many.add_lsh_index(&original, 8).unwrap();
    single.add_lsh_index(&original, 8).unwrap();
    many.add_lsh_file(&file.0, 8).unwrap();
    single.add_lsh_file(&file.0, 8).unwrap();
    assert_eq!((many.rows_seen(), single.rows_seen()), (8, 8));
    for query in 0..queries.nrows() {
        same(&many.matches()[query], &ranked(&scores[query], &[true; 8], 8));
    }
    same(single.matches(), &many.matches()[0]);
    assert!(single.matches().iter().all(|entry| entry.index != 4 && entry.index != 6));
    assert!(single.matches().iter().any(|entry| entry.index == 7));
}
