use fast_vector_similarity::{SimilarityIndex, SimilarityMatch, SimilarityMeasure, ScoreFileTopK};
use ndarray::{array, s, Array2};
use rayon::ThreadPoolBuilder;
use std::fs;
use std::io;
use std::ops::Bound;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-score-file-top-k-extended-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
}

impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn fixture(rows: usize, width: usize, salt: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, width), |(r, c)| {
        ((c * c + (r + salt) * c + r * 13) % 43) as f64 - 21.0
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
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

fn legacy_hoeffding(rows: &Array2<f64>) -> Vec<u8> {
    let mut bytes = b"FVSIDX\0\0".to_vec();
    bytes.extend(1u32.to_le_bytes());
    bytes.extend([5, 0, 0, 0]);
    bytes.extend((rows.nrows() as u64).to_le_bytes());
    bytes.extend((rows.ncols() as u64).to_le_bytes());
    bytes.extend((rows.len() as u64 * 8).to_le_bytes());
    for &value in rows { bytes.extend(value.to_le_bytes()); }
    bytes.extend([0; 8]);
    checksum(&mut bytes);
    bytes
}

// Dense directed scores provide an independent ranking oracle. Equal row IDs
// are deliberately included, unlike a symmetric within-corpus graph.
fn ranked(scores: &Array2<f64>, k: usize, minimum: Option<f64>) -> Vec<Vec<SimilarityMatch>> {
    scores.outer_iter().map(|row| {
        let mut matches: Vec<_> = row.iter().enumerate()
            .filter(|&(_, &score)| score.is_finite() && minimum.map_or(true, |min| score >= min))
            .map(|(index, &score)| SimilarityMatch { index, score }).collect();
        matches.sort_unstable_by(|a, b| {
            b.score.partial_cmp(&a.score).unwrap().then(a.index.cmp(&b.index))
        });
        matches.truncate(k);
        matches
    }).collect()
}

fn same(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index);
            assert_eq!(actual.score.to_bits(), expected.score.to_bits());
        }
    }
}

fn collect(mut batches: ScoreFileTopK) -> Vec<Vec<SimilarityMatch>> {
    assert_eq!(batches.size_hint(), (0, None));
    let mut next = batches.row_start();
    let stop = batches.row_stop();
    let mut output = Vec::new();
    while let Some(batch) = batches.next() {
        let (offset, rows) = batch.unwrap();
        assert_eq!(offset, next);
        assert!(!rows.is_empty() && rows.len() <= batches.query_block_rows());
        next += rows.len();
        assert!(next <= stop);
        assert_eq!(batches.is_validated(), next == stop);
        output.extend(rows);
    }
    assert_eq!(next, stop);
    assert!(batches.is_closed() && batches.is_validated());
    assert!(batches.next().is_none());
    batches.finish().unwrap();
    output
}

#[test]
fn all_measures_match_dense_directed_rankings_across_rectangular_blocks_and_ranges() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let mut queries = fixture(7, 29, 3).slice_move(s![..;-1, ..;-1]);
    let mut candidates = fixture(9, 29, 8).slice_move(s![..;-1, ..;-1]);
    queries.row_mut(1).fill(0.0);
    queries[(4, 8)] = f64::NAN;
    candidates.row_mut(2).fill(-0.0);
    candidates[(6, 18)] = f64::INFINITY;
    let duplicate = candidates.row(0).to_owned();
    candidates.row_mut(8).assign(&duplicate);
    for measure in SimilarityMeasure::ALL {
        let query_index = SimilarityIndex::new(queries.clone(), measure);
        let candidate_index = SimilarityIndex::new(candidates.clone(), measure);
        query_index.save(&query_path).unwrap();
        candidate_index.save(&candidate_path).unwrap();
        let query_bytes = fs::read(&query_path).unwrap();
        let candidate_bytes = fs::read(&candidate_path).unwrap();
        let scores = candidate_index.scores_index(&query_index, Some(171)).unwrap();
        for (k, minimum) in [(0, None), (3, Some(0.0)), (usize::MAX, None), (2, Some(2.0))] {
            let expected = ranked(&scores, k, minimum);
            for (query_block, candidate_block) in [(1, 2), (3, 4), (32, 32)] {
                let batches = ScoreFileTopK::open(
                    &query_path, &candidate_path, k, Some(171), query_block, candidate_block, minimum,
                ).unwrap();
                assert_eq!((batches.query_rows(), batches.candidate_rows(), batches.dimensions()), (7, 9, 29));
                assert_eq!((batches.measure(), batches.k(), batches.min_score()), (measure, k, minimum));
                assert_eq!((batches.row_start(), batches.row_stop(), batches.seed()), (0, 7, 171));
                same(&collect(batches), &expected);
                let part = ScoreFileTopK::open_range(
                    &query_path, &candidate_path, k, Some(171), query_block, candidate_block, minimum, 2..6,
                ).unwrap();
                same(&collect(part), &expected[2..6]);
            }
        }
        assert_eq!(fs::read(&query_path).unwrap(), query_bytes);
        assert_eq!(fs::read(&candidate_path).unwrap(), candidate_bytes);
    }
}

#[test]
fn sampled_streams_replay_across_blocks_ranges_and_workers_without_self_exclusion() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let queries = fixture(5, 1009, 7);
    let candidates = fixture(7, 1009, 13);
    let pools: Vec<_> = [1, 3].into_iter().map(|workers| {
        ThreadPoolBuilder::new().num_threads(workers).build().unwrap()
    }).collect();
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let query_index = SimilarityIndex::new(queries.clone(), measure);
        let candidate_index = SimilarityIndex::new(candidates.clone(), measure);
        query_index.save(&query_path).unwrap();
        candidate_index.save(&candidate_path).unwrap();
        for seed in [0, u64::MAX] {
            let scores = candidate_index.scores_index(&query_index, Some(seed)).unwrap();
            let expected = ranked(&scores, 3, None);
            for pool in &pools {
                for (query_block, candidate_block) in [(1, 2), (3, 4)] {
                    let actual = pool.install(|| collect(ScoreFileTopK::open_range(
                        &query_path, &candidate_path, 3, Some(seed), query_block, candidate_block, None, 1..5,
                    ).unwrap()));
                    same(&actual, &expected[1..]);
                }
            }
        }
        let random = ScoreFileTopK::open(&query_path, &candidate_path, 3, None, 2, 3, None).unwrap();
        let seed = random.seed();
        let expected = collect(random);
        same(&collect(ScoreFileTopK::open(&query_path, &candidate_path, 3, Some(seed), 5, 7, None).unwrap()), &expected);

        let expected = ranked(&query_index.scores_index(&query_index, Some(29)).unwrap(), 5, None);
        same(&collect(ScoreFileTopK::open(&query_path, &query_path, 5, Some(29), 2, 3, None).unwrap()), &expected);
    }
}

#[test]
fn ties_and_equal_row_ids_remain_eligible_for_distinct_or_identical_sources() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let queries = SimilarityIndex::new(array![[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], SimilarityMeasure::CosineSimilarity);
    let candidates = SimilarityIndex::new(array![[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], SimilarityMeasure::CosineSimilarity);
    queries.save(&query_path).unwrap();
    candidates.save(&candidate_path).unwrap();
    let result = collect(ScoreFileTopK::open(&query_path, &candidate_path, 2, None, 2, 1, Some(1.0)).unwrap());
    assert_eq!(result, vec![
        vec![SimilarityMatch { index: 0, score: 1.0 }, SimilarityMatch { index: 1, score: 1.0 }],
        vec![SimilarityMatch { index: 2, score: 1.0 }],
        vec![SimilarityMatch { index: 3, score: 1.0 }],
    ]);
    let same_file = collect(ScoreFileTopK::open(&query_path, &query_path, 1, None, 2, 2, None).unwrap());
    for (row, matches) in same_file.iter().enumerate() {
        assert_eq!(matches, &[SimilarityMatch { index: row, score: 1.0 }]);
    }
}

#[test]
fn empty_inputs_zero_width_and_legacy_snapshots_preserve_query_row_counts() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    for measure in SimilarityMeasure::ALL {
        for (queries, candidates, width) in [(0, 5, 7), (5, 0, 7), (5, 4, 0), (0, 0, 0)] {
            SimilarityIndex::new(fixture(queries, width, 7), measure).save(&query_path).unwrap();
            SimilarityIndex::new(fixture(candidates, width, 13), measure).save(&candidate_path).unwrap();
            for k in [0, usize::MAX] {
                let batches = ScoreFileTopK::open(&query_path, &candidate_path, k, None, 2, 3, None).unwrap();
                assert_eq!(collect(batches), vec![vec![]; queries]);
            }
        }
    }
    let queries = fixture(5, 17, 3);
    let candidates = fixture(7, 17, 13);
    let query_index = SimilarityIndex::new(queries.clone(), SimilarityMeasure::HoeffdingD);
    let candidate_index = SimilarityIndex::new(candidates.clone(), SimilarityMeasure::HoeffdingD);
    let expected = ranked(&candidate_index.scores_index(&query_index, Some(4)).unwrap(), 3, None);
    for (query_bytes, candidate_bytes) in [
        (legacy_hoeffding(&queries), bytes(&candidate_index)),
        (bytes(&query_index), legacy_hoeffding(&candidates)),
    ] {
        fs::write(&query_path, query_bytes).unwrap();
        fs::write(&candidate_path, candidate_bytes).unwrap();
        same(&collect(ScoreFileTopK::open(&query_path, &candidate_path, 3, Some(4), 2, 3, None).unwrap()), &expected);
    }
}

#[test]
fn corruption_in_either_source_is_withheld_on_final_range_batch_and_errors_fuse() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let query_bytes = bytes(&SimilarityIndex::new(fixture(7, 19, 3), SimilarityMeasure::KendallTau));
    let candidate_bytes = bytes(&SimilarityIndex::new(fixture(9, 19, 13), SimilarityMeasure::KendallTau));
    for corrupt_queries in [false, true] {
        let original = if corrupt_queries { &query_bytes } else { &candidate_bytes };
        let mut bad_checksum = original.clone();
        *bad_checksum.last_mut().unwrap() ^= 1;
        let mut trailing = original.clone();
        trailing.push(1);
        for (bad, kind) in [
            (bad_checksum, io::ErrorKind::InvalidData),
            (trailing, io::ErrorKind::InvalidData),
            (original[..original.len() - 3].to_vec(), io::ErrorKind::UnexpectedEof),
        ] {
            fs::write(&query_path, if corrupt_queries { &bad } else { &query_bytes }).unwrap();
            fs::write(&candidate_path, if corrupt_queries { &candidate_bytes } else { &bad }).unwrap();
            for k in [0, 3] {
                for range in [1..3, 3..3] {
                    let mut batches = ScoreFileTopK::open_range(
                        &query_path, &candidate_path, k, Some(4), 2, 3, None, range,
                    ).unwrap();
                    assert_eq!(batches.next().unwrap().unwrap_err().kind(), kind);
                    assert!(batches.is_closed() && !batches.is_validated());
                    assert!(batches.next().is_none());
                    assert!(batches.next().is_none());
                    assert_eq!(batches.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
                }
            }
        }
    }
}

#[test]
fn in_place_candidate_mutation_between_passes_is_rejected_even_with_valid_checksums() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let measure = SimilarityMeasure::KendallTau;
    let queries = SimilarityIndex::new(fixture(5, 19, 3), measure);
    let candidates = SimilarityIndex::new(fixture(7, 19, 13), measure);
    queries.save(&query_path).unwrap();
    candidates.save(&candidate_path).unwrap();
    let expected = ranked(&candidates.scores_index(&queries, Some(7)).unwrap(), 3, None);
    let mut batches = ScoreFileTopK::open(&query_path, &candidate_path, 3, Some(7), 2, 3, None).unwrap();
    let (offset, first) = batches.next().unwrap().unwrap();
    assert_eq!(offset, 0);
    same(&first, &expected[..2]);
    assert!(!batches.is_validated());
    // Truncate/write the existing inode; do not atomically replace its path.
    fs::write(&candidate_path, bytes(&SimilarityIndex::new(fixture(7, 19, 29), measure))).unwrap();
    assert_eq!(batches.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(batches.is_closed() && !batches.is_validated());
    assert!(batches.next().is_none());
    assert_eq!(batches.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
    same(&first, &expected[..2]);
}

#[test]
fn both_paths_stay_pinned_and_finish_close_keep_validation_promises() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let queries = SimilarityIndex::new(fixture(7, 19, 3), SimilarityMeasure::SpearmanRho);
    let candidates = SimilarityIndex::new(fixture(9, 19, 13), SimilarityMeasure::SpearmanRho);
    queries.save(&query_path).unwrap();
    candidates.save(&candidate_path).unwrap();
    let expected = ranked(&candidates.scores_index(&queries, Some(7)).unwrap(), 3, None);
    let pinned = ScoreFileTopK::open(&query_path, &candidate_path, 3, Some(7), 2, 3, None).unwrap();
    let replacement = SimilarityIndex::new(array![[1.0, 0.0]], SimilarityMeasure::CosineSimilarity);
    replacement.save(&query_path).unwrap();
    replacement.save(&candidate_path).unwrap();
    same(&collect(pinned), &expected);

    queries.save(&query_path).unwrap();
    candidates.save(&candidate_path).unwrap();
    let mut early = ScoreFileTopK::open(&query_path, &candidate_path, 3, None, 2, 3, None).unwrap();
    let first = early.next().unwrap().unwrap().1;
    early.finish().unwrap();
    early.finish().unwrap();
    assert!(early.is_closed() && early.is_validated());
    assert!(early.next().is_none());
    early.close();
    assert!(early.is_validated());
    assert_eq!(first.len(), 2);
    let mut closed = ScoreFileTopK::open(&query_path, &candidate_path, 0, None, 2, 3, None).unwrap();
    closed.next().unwrap().unwrap();
    closed.close();
    closed.close();
    assert!(closed.is_closed() && !closed.is_validated());
    assert!(closed.next().is_none());
    assert_eq!(closed.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
}

#[test]
fn range_partitions_and_invalid_sizes_bounds_schemas_keep_original_ids() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let queries = SimilarityIndex::new(fixture(11, 19, 3), SimilarityMeasure::CosineSimilarity);
    let candidates = SimilarityIndex::new(fixture(9, 19, 13), SimilarityMeasure::CosineSimilarity);
    queries.save(&query_path).unwrap();
    candidates.save(&candidate_path).unwrap();
    let expected = ranked(&candidates.scores_index(&queries, Some(77)).unwrap(), 3, None);
    let mut joined = Vec::new();
    for rows in [0..0, 0..3, 3..3, 3..8, 8..11, 11..11] {
        joined.extend(collect(ScoreFileTopK::open_range(
            &query_path, &candidate_path, 3, Some(77), 4, 5, None, rows,
        ).unwrap()));
    }
    same(&joined, &expected);
    same(&collect(ScoreFileTopK::open_range(
        &query_path, &candidate_path, 3, Some(77), 4, 5, None, 8..,
    ).unwrap()), &expected[8..]);
    same(&collect(ScoreFileTopK::open_range(
        &query_path, &candidate_path, 3, Some(77), 4, 5, None, 3..=7,
    ).unwrap()), &expected[3..8]);
    for rows in [5..4, 0..12, 12..12] {
        assert_eq!(ScoreFileTopK::open_range(&query_path, &candidate_path, 0, None, 2, 3, None, rows).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    for rows in [
        (Bound::Excluded(usize::MAX), Bound::Unbounded),
        (Bound::Unbounded, Bound::Included(usize::MAX)),
    ] {
        assert_eq!(ScoreFileTopK::open_range(&query_path, &candidate_path, 0, None, 2, 3, None, rows).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    let missing = directory.path("missing.fvs");
    for minimum in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(ScoreFileTopK::open(&missing, &missing, 0, None, 2, 3, Some(minimum)).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    for (q, c) in [(0, 1), (1, 0)] {
        assert_eq!(ScoreFileTopK::open(&missing, &missing, 0, None, q, c, None).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    // Retrieval has no dense score tile: independent positive block limits
    // need not have an addressable product. Actual payloads bound decoding.
    same(&collect(ScoreFileTopK::open(
        &query_path, &candidate_path, 3, Some(77), usize::MAX, usize::MAX, None,
    ).unwrap()), &expected);
    for index in [
        SimilarityIndex::new(Array2::zeros((0, 20)), SimilarityMeasure::CosineSimilarity),
        SimilarityIndex::new(Array2::zeros((0, 19)), SimilarityMeasure::PearsonCorrelation),
    ] {
        index.save(&query_path).unwrap();
        assert_eq!(ScoreFileTopK::open(&query_path, &candidate_path, 0, None, 2, 3, None).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
}

#[test]
fn forged_headers_do_not_allocate_complete_queries_candidates_or_result_graphs() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let measure = SimilarityMeasure::KendallTau;
    let mut missing = bytes(&SimilarityIndex::new(Array2::zeros((0, 1)), measure));
    missing.truncate(40);
    let claimed = (isize::MAX as u64 / 16).min(100_000_000_000);
    missing[16..24].copy_from_slice(&claimed.to_le_bytes());
    missing[32..40].copy_from_slice(&(claimed * 8).to_le_bytes());
    let valid = bytes(&SimilarityIndex::new(fixture(2, 1, 3), measure));
    for bad_query in [false, true] {
        fs::write(&query_path, if bad_query { &missing } else { &valid }).unwrap();
        fs::write(&candidate_path, if bad_query { &valid } else { &missing }).unwrap();
        for k in [0, 3] {
            let mut batches = ScoreFileTopK::open(&query_path, &candidate_path, k, None, 2, 3, None).unwrap();
            assert_eq!(batches.size_hint(), (0, None));
            assert_eq!(batches.next().unwrap().unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
            assert!(batches.next().is_none());
        }
    }

    // Payload-free huge logical row counts must support a tiny late range in
    // bounded memory and time. Finishing skips the omitted zero-width rows.
    let mut huge = bytes(&SimilarityIndex::new(Array2::zeros((0, 0)), measure));
    let count = isize::MAX as usize;
    huge[16..24].copy_from_slice(&(count as u64).to_le_bytes());
    checksum(&mut huge);
    fs::write(&query_path, &huge).unwrap();
    fs::write(&candidate_path, &huge).unwrap();
    let batches = ScoreFileTopK::open_range(
        &query_path, &candidate_path, usize::MAX, None, 2, 3, None, count - 3..count,
    ).unwrap();
    assert_eq!(collect(batches), vec![vec![]; 3]);
    *huge.last_mut().unwrap() ^= 1;
    fs::write(&candidate_path, huge).unwrap();
    let mut bad = ScoreFileTopK::open_range(
        &query_path, &candidate_path, 0, None, 2, 3, None, 1..2,
    ).unwrap();
    assert_eq!(bad.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(bad.is_closed() && !bad.is_validated());
}
