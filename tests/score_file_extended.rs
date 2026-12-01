use fast_vector_similarity::{
    score_similarity, ScoreFileTiles, SimilarityIndex, SimilarityMeasure,
};
use ndarray::{s, Array2};
use rayon::ThreadPoolBuilder;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-score-file-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
}

impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        ((c * c + (r + 3) * c + r * 11) % 29) as f64 - 14.0
    })
}

fn bytes(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

fn checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

fn legacy_hoeffding(rows: &Array2<f64>) -> Vec<u8> {
    let mut data = b"FVSIDX\0\0".to_vec();
    data.extend(1u32.to_le_bytes());
    data.extend([5, 0, 0, 0]);
    data.extend((rows.nrows() as u64).to_le_bytes());
    data.extend((rows.ncols() as u64).to_le_bytes());
    data.extend((rows.len() as u64 * 8).to_le_bytes());
    for &value in rows { data.extend(value.to_le_bytes()); }
    data.extend([0; 8]);
    checksum(&mut data);
    data
}

fn same(actual: &Array2<f64>, expected: &Array2<f64>) {
    assert_eq!(actual.dim(), expected.dim());
    for ((i, j), &a) in actual.indexed_iter() {
        let b = expected[(i, j)];
        assert!(a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits(), "({i}, {j}): {a:?} != {b:?}");
    }
}

fn reassemble(tiles: &mut ScoreFileTiles) -> Array2<f64> {
    let shape = (tiles.query_rows(), tiles.candidate_rows());
    let mut output = Array2::zeros(shape);
    let mut seen = Array2::from_elem(shape, false);
    let mut expected_offsets = Vec::new();
    for query in (0..shape.0).step_by(tiles.query_block_rows()) {
        for candidate in (0..shape.1).step_by(tiles.candidate_block_rows()) {
            expected_offsets.push((query, candidate));
        }
    }
    let mut offsets = Vec::new();
    while let Some(value) = tiles.next() {
        let (query, candidate, values) = value.unwrap();
        offsets.push((query, candidate));
        assert_eq!(values.dim(), (
            tiles.query_block_rows().min(shape.0 - query),
            tiles.candidate_block_rows().min(shape.1 - candidate),
        ));
        for ((i, j), &score) in values.indexed_iter() {
            let location = (query + i, candidate + j);
            assert!(!seen[location], "score emitted more than once");
            seen[location] = true;
            output[location] = score;
        }
        assert_eq!(tiles.is_validated(), offsets.len() == expected_offsets.len());
    }
    assert_eq!(offsets, expected_offsets);
    assert!(seen.iter().all(|&seen| seen));
    assert!(tiles.is_validated() && tiles.is_closed());
    assert!(tiles.next().is_none());
    tiles.finish().unwrap();
    output
}

// Independently encode the public query-to-corpus stream. Query positions do
// not enter this derivation; candidate positions must remain global.
fn candidate_seed(seed: u64, row: usize) -> u64 {
    fn mix(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
    mix(mix(seed ^ 0x4241_5443_485f_524f) ^ (row as u64).wrapping_add(0x9e37_79b9_7f4a_7c15))
}

fn reference(
    queries: &Array2<f64>, candidates: &Array2<f64>, measure: SimilarityMeasure, seed: u64,
) -> Array2<f64> {
    let source = SimilarityIndex::new(queries.clone(), measure);
    let target = SimilarityIndex::new(candidates.clone(), measure);
    let expected = target.scores_index(&source, Some(seed)).unwrap();
    for ((i, j), &score) in expected.indexed_iter() {
        let scalar = score_similarity(
            &queries.row(i).to_owned(), &candidates.row(j).to_owned(),
            measure, Some(candidate_seed(seed, j)),
        );
        assert!(score.is_nan() && scalar.is_nan() || (score - scalar).abs() < 3e-14,
                "{measure:?} ({i}, {j}): {score:?} != {scalar:?}");
    }
    expected
}

#[test]
fn every_metric_reconstructs_rectangular_scores_with_global_candidate_ids() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let original = Array2::from_shape_fn((7, 37), |(r, c)| match r {
        1 => 3.0,
        2 => if c % 2 == 0 { -0.0 } else { 0.0 },
        3 => [f64::MAX, -f64::MAX, f64::from_bits(1), -f64::from_bits(1), 0.0][c % 5],
        5 if c == 36 => f64::NAN,
        6 if c == 36 => f64::INFINITY,
        _ => ((c * c + (r + 3) * c + r * 11) % 29) as f64 - 14.0,
    });
    let queries = original.clone().slice_move(s![..;2, ..;-1]);
    let candidates = original.slice_move(s![..;-1, ..;-1]);
    let pools: Vec<_> = [1, 3].into_iter()
        .map(|workers| ThreadPoolBuilder::new().num_threads(workers).build().unwrap()).collect();
    for measure in SimilarityMeasure::ALL {
        let expected = reference(&queries, &candidates, measure, 0x1234_5678_9abc_def0);
        SimilarityIndex::new(queries.clone(), measure).save(&query_path).unwrap();
        SimilarityIndex::new(candidates.clone(), measure).save(&candidate_path).unwrap();
        let query_before = fs::read(&query_path).unwrap();
        let candidate_before = fs::read(&candidate_path).unwrap();
        for pool in &pools {
            for (query_rows, candidate_rows) in [(1, 2), (3, 1), (2, 3), (100, 100)] {
                pool.install(|| {
                    let mut tiles = ScoreFileTiles::open(
                        &query_path, &candidate_path, Some(0x1234_5678_9abc_def0),
                        query_rows, candidate_rows,
                    ).unwrap();
                    assert_eq!((tiles.query_rows(), tiles.candidate_rows(), tiles.dimensions()), (4, 7, 37));
                    assert_eq!(tiles.measure(), measure);
                    assert_eq!((tiles.query_block_rows(), tiles.candidate_block_rows()), (query_rows, candidate_rows));
                    assert_eq!(tiles.seed(), 0x1234_5678_9abc_def0);
                    assert!(!tiles.is_closed() && !tiles.is_validated());
                    same(&reassemble(&mut tiles), &expected);
                });
            }
        }
        assert_eq!(fs::read(&query_path).unwrap(), query_before);
        assert_eq!(fs::read(&candidate_path).unwrap(), candidate_before);
    }
}

#[test]
fn sampled_measures_keep_candidate_streams_and_chosen_seeds_replay() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let queries = fixture(3, 1031).slice_move(s![..;-1, ..]);
    let candidates = fixture(5, 1031);
    let pools: Vec<_> = [1, 3].into_iter()
        .map(|workers| ThreadPoolBuilder::new().num_threads(workers).build().unwrap()).collect();
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        SimilarityIndex::new(queries.clone(), measure).save(&query_path).unwrap();
        SimilarityIndex::new(candidates.clone(), measure).save(&candidate_path).unwrap();
        for seed in [0, u64::MAX] {
            let expected = reference(&queries, &candidates, measure, seed);
            for pool in &pools {
                for (query_rows, candidate_rows) in [(1, 2), (2, 3), (10, 10)] {
                    pool.install(|| {
                        let mut tiles = ScoreFileTiles::open(
                            &query_path, &candidate_path, Some(seed), query_rows, candidate_rows,
                        ).unwrap();
                        same(&reassemble(&mut tiles), &expected);
                    });
                }
            }
        }
        let mut random = ScoreFileTiles::open(&query_path, &candidate_path, None, 2, 2).unwrap();
        let seed = random.seed();
        let actual = reassemble(&mut random);
        assert_eq!(random.seed(), seed);
        same(&actual, &reference(&queries, &candidates, measure, seed));
        let mut replay = ScoreFileTiles::open(&query_path, &candidate_path, Some(seed), 1, 4).unwrap();
        same(&reassemble(&mut replay), &actual);
    }
}

#[test]
fn same_path_uses_rectangular_search_semantics_and_legacy_inputs_interoperate() {
    let directory = TestDir::new();
    let path = directory.path("same.fvs");
    let other = directory.path("other.fvs");
    let rows = fixture(5, 1031);
    let measure = SimilarityMeasure::JensenShannonDependencyMeasure;
    SimilarityIndex::new(rows.clone(), measure).save(&path).unwrap();
    let expected = reference(&rows, &rows, measure, 19);
    assert!((0..rows.nrows()).any(|i| (i + 1..rows.nrows()).any(|j| {
        expected[(i, j)].to_bits() != expected[(j, i)].to_bits()
    })), "fixture must distinguish directed search streams from mirrored pairwise streams");
    let mut same_path = ScoreFileTiles::open(&path, &path, Some(19), 2, 3).unwrap();
    same(&reassemble(&mut same_path), &expected);

    let queries = fixture(3, 17);
    let candidates = fixture(5, 17);
    let expected = reference(&queries, &candidates, SimilarityMeasure::HoeffdingD, 7);
    for legacy_query in [false, true] {
        for legacy_candidate in [false, true] {
            if legacy_query { fs::write(&path, legacy_hoeffding(&queries)).unwrap(); }
            else { SimilarityIndex::new(queries.clone(), SimilarityMeasure::HoeffdingD).save(&path).unwrap(); }
            if legacy_candidate { fs::write(&other, legacy_hoeffding(&candidates)).unwrap(); }
            else { SimilarityIndex::new(candidates.clone(), SimilarityMeasure::HoeffdingD).save(&other).unwrap(); }
            let mut tiles = ScoreFileTiles::open(&path, &other, Some(7), 2, 3).unwrap();
            same(&reassemble(&mut tiles), &expected);
        }
    }
}

#[test]
fn empty_axes_zero_widths_and_schema_errors_have_explicit_contracts() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    for measure in SimilarityMeasure::ALL {
        for (queries, candidates, dimensions) in [(0, 0, 7), (0, 5, 7), (3, 0, 7), (1, 1, 0), (3, 5, 0), (1, 1, 1)] {
            let q = fixture(queries, dimensions);
            let c = fixture(candidates, dimensions);
            SimilarityIndex::new(q.clone(), measure).save(&query_path).unwrap();
            SimilarityIndex::new(c.clone(), measure).save(&candidate_path).unwrap();
            let mut tiles = ScoreFileTiles::open(&query_path, &candidate_path, Some(7), 2, 3).unwrap();
            same(&reassemble(&mut tiles), &reference(&q, &c, measure, 7));
        }
    }
    SimilarityIndex::new(Array2::zeros((0, 7)), SimilarityMeasure::KendallTau).save(&query_path).unwrap();
    for (shape, measure) in [((0, 8), SimilarityMeasure::KendallTau), ((0, 7), SimilarityMeasure::CosineSimilarity)] {
        SimilarityIndex::new(Array2::zeros(shape), measure).save(&candidate_path).unwrap();
        assert_eq!(ScoreFileTiles::open(&query_path, &candidate_path, None, 2, 3).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
}

fn corruptions(original: &[u8], rows: usize, dimensions: usize) -> Vec<(Vec<u8>, io::ErrorKind)> {
    let mut checksum_bad = original.to_vec();
    *checksum_bad.last_mut().unwrap() ^= 1;
    let mut trailing = original.to_vec();
    trailing.push(1);
    let mut semantic = original.to_vec();
    let last = 40 + (rows - 1) * (1 + dimensions * 8);
    semantic[last + 1..last + 9].copy_from_slice(&0.0_f64.to_le_bytes());
    checksum(&mut semantic);
    vec![
        (checksum_bad, io::ErrorKind::InvalidData),
        (original[..original.len() - 3].to_vec(), io::ErrorKind::UnexpectedEof),
        (trailing, io::ErrorKind::InvalidData),
        (semantic, io::ErrorKind::InvalidData),
    ]
}

#[test]
fn corruption_in_either_input_withholds_final_tiles_and_fuses_errors() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let query_bytes = bytes(&SimilarityIndex::new(fixture(5, 6), SimilarityMeasure::HoeffdingD));
    let candidate_bytes = bytes(&SimilarityIndex::new(fixture(7, 6), SimilarityMeasure::HoeffdingD));
    for corrupt_query in [true, false] {
        let cases = if corrupt_query { corruptions(&query_bytes, 5, 6) }
            else { corruptions(&candidate_bytes, 7, 6) };
        for (bad, kind) in cases {
            fs::write(&query_path, if corrupt_query { &bad } else { &query_bytes }).unwrap();
            fs::write(&candidate_path, if corrupt_query { &candidate_bytes } else { &bad }).unwrap();
            let mut tiles = ScoreFileTiles::open(&query_path, &candidate_path, Some(7), 2, 3).unwrap();
            let mut count = 0;
            loop {
                match tiles.next().expect("corruption must not silently exhaust the iterator") {
                    Ok((query, candidate, _)) => {
                        assert_ne!((query, candidate), (4, 6));
                        count += 1;
                        assert!(!tiles.is_validated());
                    }
                    Err(error) => { assert_eq!(error.kind(), kind); break; }
                }
            }
            assert_eq!(count, if corrupt_query { 6 } else { 2 });
            assert!(tiles.is_closed() && !tiles.is_validated());
            assert!(tiles.next().is_none());
            assert!(tiles.next().is_none());
            assert_eq!(tiles.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
            let mut single = ScoreFileTiles::open(&query_path, &candidate_path, Some(7), 100, 100).unwrap();
            assert_eq!(single.next().unwrap().unwrap_err().kind(), kind);
            assert!(single.next().is_none());
        }
    }
}

#[test]
fn finish_validates_unread_tails_of_both_inputs_even_with_an_empty_axis() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    for corrupt_query in [true, false] {
        for empty_other in [false, true] {
            let q_rows = if !corrupt_query && empty_other { 0 } else { 5 };
            let c_rows = if corrupt_query && empty_other { 0 } else { 7 };
            let mut q = bytes(&SimilarityIndex::new(fixture(q_rows, 17), SimilarityMeasure::KendallTau));
            let mut c = bytes(&SimilarityIndex::new(fixture(c_rows, 17), SimilarityMeasure::KendallTau));
            if corrupt_query { *q.last_mut().unwrap() ^= 1; }
            else { *c.last_mut().unwrap() ^= 1; }
            fs::write(&query_path, q).unwrap();
            fs::write(&candidate_path, c).unwrap();
            let mut tiles = ScoreFileTiles::open(&query_path, &candidate_path, None, 2, 3).unwrap();
            if !empty_other { tiles.next().unwrap().unwrap(); }
            assert_eq!(tiles.finish().unwrap_err().kind(), io::ErrorKind::InvalidData);
            assert!(tiles.is_closed() && !tiles.is_validated());
            assert!(tiles.next().is_none());
            if empty_other {
                let mut no_scores = ScoreFileTiles::open(&query_path, &candidate_path, None, 2, 3).unwrap();
                assert_eq!(no_scores.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
                assert!(no_scores.next().is_none());
            }
        }
    }
}

#[test]
fn close_finish_and_retained_tiles_have_independent_lifetimes() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let queries = fixture(5, 17);
    let candidates = fixture(7, 17);
    let measure = SimilarityMeasure::SpearmanRho;
    SimilarityIndex::new(queries.clone(), measure).save(&query_path).unwrap();
    SimilarityIndex::new(candidates.clone(), measure).save(&candidate_path).unwrap();
    let expected = reference(&queries, &candidates, measure, 7);
    let mut before_iteration = ScoreFileTiles::open(&query_path, &candidate_path, Some(7), 2, 3).unwrap();
    before_iteration.finish().unwrap();
    before_iteration.finish().unwrap();
    assert!(before_iteration.is_validated() && before_iteration.is_closed());
    assert!(before_iteration.next().is_none());
    let mut early = ScoreFileTiles::open(&query_path, &candidate_path, Some(7), 2, 3).unwrap();
    let retained = early.next().unwrap().unwrap().2;
    early.finish().unwrap();
    assert!(early.is_validated() && early.is_closed());
    assert!(early.next().is_none());
    early.close();
    assert!(early.is_validated());
    drop(early);
    same(&retained, &expected.slice(s![0..2, 0..3]).to_owned());
    let mut closed = ScoreFileTiles::open(&query_path, &candidate_path, None, 2, 3).unwrap();
    closed.next().unwrap().unwrap();
    closed.close();
    closed.close();
    assert!(closed.is_closed() && !closed.is_validated());
    assert!(closed.next().is_none());
    assert_eq!(closed.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
}

#[test]
fn all_passes_keep_original_handles_and_changed_candidates_are_rejected() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let q = fixture(4, 17);
    let c = fixture(5, 17);
    let measure = SimilarityMeasure::KendallTau;
    let source = SimilarityIndex::new(q.clone(), measure);
    let target = SimilarityIndex::new(c.clone(), measure);
    source.save(&query_path).unwrap();
    target.save(&candidate_path).unwrap();
    let expected = reference(&q, &c, measure, 7);
    let mut tiles = ScoreFileTiles::open(&query_path, &candidate_path, Some(7), 2, 2).unwrap();
    SimilarityIndex::new(Array2::zeros((1, 2)), SimilarityMeasure::CosineSimilarity).save(&query_path).unwrap();
    SimilarityIndex::new(Array2::zeros((2, 3)), SimilarityMeasure::PearsonCorrelation).save(&candidate_path).unwrap();
    same(&reassemble(&mut tiles), &expected);

    for finish_early in [false, true] {
        source.save(&query_path).unwrap();
        target.save(&candidate_path).unwrap();
        let mut changed = ScoreFileTiles::open(&query_path, &candidate_path, Some(7), 2, 2).unwrap();
        for column in [0, 2, 4] {
            let (query, actual_column, _) = changed.next().unwrap().unwrap();
            assert_eq!((query, actual_column), (0, column));
        }
        fs::write(&candidate_path, bytes(&SimilarityIndex::new(&c + 1.0, measure))).unwrap();
        let (row, column, _) = changed.next().unwrap().unwrap();
        assert_eq!((row, column), (2, 0));
        let error = if finish_early { changed.finish().unwrap_err() }
            else {
                changed.next().unwrap().unwrap();
                changed.next().unwrap().unwrap_err()
            };
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("changed"));
        assert!(changed.is_closed() && !changed.is_validated());
        assert!(changed.next().is_none());
    }
}

#[test]
fn oversized_headers_and_block_limits_do_not_allocate_complete_inputs_or_outputs() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let square_too_large = 1usize << ((usize::BITS - 4) / 2);
    for (queries, candidates) in [(0, 1), (1, 0), (usize::MAX, 1), (1, usize::MAX), (square_too_large, square_too_large)] {
        assert_eq!(ScoreFileTiles::open(&query_path, &candidate_path, None, queries, candidates).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(ScoreFileTiles::open(&query_path, &candidate_path, None, 2, 3).err().unwrap().kind(), io::ErrorKind::NotFound);
    for measure in [SimilarityMeasure::KendallTau, SimilarityMeasure::HoeffdingD] {
        let mut huge = bytes(&SimilarityIndex::new(Array2::zeros((0, 0)), measure));
        huge[16..24].copy_from_slice(&(isize::MAX as u64).to_le_bytes());
        checksum(&mut huge);
        fs::write(&query_path, &huge).unwrap();
        fs::write(&candidate_path, &huge).unwrap();
        let mut tiles = ScoreFileTiles::open(&query_path, &candidate_path, Some(7), 2, 3).unwrap();
        assert_eq!((tiles.query_rows(), tiles.candidate_rows()), (isize::MAX as usize, isize::MAX as usize));
        assert_eq!(tiles.size_hint(), (0, None));
        let (query, candidate, first) = tiles.next().unwrap().unwrap();
        assert_eq!((query, candidate, first.dim()), (0, 0, (2, 3)));
        assert!(first.iter().all(|value| value.is_nan()));
        tiles.finish().unwrap();
        assert!(tiles.is_validated());
    }
    let mut missing = bytes(&SimilarityIndex::new(Array2::zeros((0, 1)), SimilarityMeasure::KendallTau));
    missing.truncate(40);
    let rows = (isize::MAX as u64 / 16).min(100_000_000_000);
    missing[16..24].copy_from_slice(&rows.to_le_bytes());
    missing[32..40].copy_from_slice(&(rows * 8).to_le_bytes());
    fs::write(&query_path, missing).unwrap();
    SimilarityIndex::new(fixture(1, 1), SimilarityMeasure::KendallTau).save(&candidate_path).unwrap();
    let mut tiles = ScoreFileTiles::open(&query_path, &candidate_path, None, 4096, 4096).unwrap();
    assert_eq!(tiles.size_hint(), (0, None));
    assert_eq!(tiles.next().unwrap().unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
    assert!(tiles.next().is_none());
}
