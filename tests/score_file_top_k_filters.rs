use fast_vector_similarity::{
    CandidateSelection, ScoreFileTopK, SearchOptions, SimilarityIndex, SimilarityMatch,
    SimilarityMeasure,
};
use ndarray::{array, s, Array2};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-score-file-top-k-filters-{}-{}",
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
        ((c * c + (r + salt) * c + r * 13 + salt) % 43) as f64 - 21.0
    })
}

fn bytes(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

// Score the raw queries without any search filter, then independently filter
// and sort the dense matrix. No streaming selection code enters this oracle.
fn oracle(
    candidates: &SimilarityIndex,
    queries: &Array2<f64>,
    k: usize,
    seed: u64,
    options: SearchOptions<'_>,
    exclude_self: bool,
) -> Vec<Vec<SimilarityMatch>> {
    candidates.scores_many(queries, Some(seed)).outer_iter().enumerate().map(|(query, row)| {
        let mut matches: Vec<_> = row.iter().enumerate().filter_map(|(index, &score)| {
            let eligible = score.is_finite()
                && options.selection.map_or(true, |selection| selection.indices().binary_search(&index).is_ok())
                && options.exclude_index != Some(index)
                && (!exclude_self || query != index)
                && options.min_score.map_or(true, |minimum| score >= minimum);
            eligible.then_some(SimilarityMatch { index, score })
        }).collect();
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

fn collect(mut search: ScoreFileTopK) -> Vec<Vec<SimilarityMatch>> {
    let mut next = search.row_start();
    let stop = search.row_stop();
    let mut output = Vec::new();
    while let Some(batch) = search.next() {
        let (offset, rows) = batch.unwrap();
        assert_eq!(offset, next);
        assert!(!rows.is_empty() && rows.len() <= search.query_block_rows());
        next += rows.len();
        assert!(next <= stop);
        assert_eq!(search.is_validated(), next == stop);
        output.extend(rows);
    }
    assert_eq!(next, stop);
    assert!(search.is_closed() && search.is_validated());
    assert!(search.next().is_none());
    search.finish().unwrap();
    output
}

#[test]
fn all_metrics_filter_before_ranking_and_preserve_global_ids_across_blocks_and_ranges() {
    let directory = TestDir::new();
    let qpath = directory.path("queries.fvs");
    let cpath = directory.path("candidates.fvs");
    let mut queries = fixture(9, 19, 3).slice_move(s![..;-1, ..;-1]);
    let mut candidates = fixture(7, 19, 11).slice_move(s![..;-1, ..;-1]);
    queries.row_mut(0).fill(0.0);
    queries[(5, 7)] = f64::NAN;
    candidates[(2, 4)] = f64::INFINITY;
    let duplicate = candidates.row(0).to_owned();
    candidates.row_mut(5).assign(&duplicate);
    let selection = CandidateSelection::new(7, [6, 0, 1, 3, 5, 3]).unwrap();

    for measure in SimilarityMeasure::ALL {
        let query_index = SimilarityIndex::new(queries.clone(), measure);
        let candidate_index = SimilarityIndex::new(candidates.clone(), measure);
        query_index.save(&qpath).unwrap();
        candidate_index.save(&cpath).unwrap();
        let original_queries = fs::read(&qpath).unwrap();
        let original_candidates = fs::read(&cpath).unwrap();
        for (k, minimum) in [(0, None), (3, Some(0.0)), (usize::MAX, None)] {
            let options = SearchOptions { selection: Some(&selection), exclude_index: Some(1), min_score: minimum };
            let expected = oracle(&candidate_index, &queries, k, 197, options, true);
            for (query_block, candidate_block) in [(1, 1), (3, 2), (32, 32)] {
                let search = ScoreFileTopK::open_filtered(
                    &qpath, &cpath, k, Some(197), query_block, candidate_block, options, true,
                ).unwrap();
                assert!(search.exclude_self());
                assert_eq!(search.exclude_index(), Some(1));
                assert_eq!(search.min_score(), minimum);
                same(&collect(search), &expected);

                // The start is not aligned to the three-row query block; its
                // self IDs must remain 2..9, including IDs beyond this corpus.
                let part = ScoreFileTopK::open_range_filtered(
                    &qpath, &cpath, k, Some(197), query_block, candidate_block, options, true, 2..9,
                ).unwrap();
                same(&collect(part), &expected[2..9]);
            }
        }
        assert_eq!(fs::read(&qpath).unwrap(), original_queries);
        assert_eq!(fs::read(&cpath).unwrap(), original_candidates);
    }
}

#[test]
fn sampled_distance_at_and_above_cap_keeps_original_candidate_seed_streams() {
    let directory = TestDir::new();
    let qpath = directory.path("queries.fvs");
    let cpath = directory.path("candidates.fvs");
    for width in [1000, 1001] {
        let queries = fixture(3, width, 7);
        let candidates = SimilarityIndex::new(fixture(5, width, 17), SimilarityMeasure::ApproximateDistanceCorrelation);
        SimilarityIndex::new(queries.clone(), candidates.measure()).save(&qpath).unwrap();
        candidates.save(&cpath).unwrap();
        let selection = CandidateSelection::new(5, [4, 1, 3, 4]).unwrap();
        let options = SearchOptions { selection: Some(&selection), exclude_index: Some(4), min_score: None };
        for seed in [0, u64::MAX] {
            let expected = oracle(&candidates, &queries, 3, seed, options, true);
            for (query_block, candidate_block) in [(1, 1), (2, 3)] {
                let search = ScoreFileTopK::open_range_filtered(
                    &qpath, &cpath, 3, Some(seed), query_block, candidate_block, options, true, 1..3,
                ).unwrap();
                same(&collect(search), &expected[1..3]);
            }
        }
    }
}

#[test]
fn self_exclusion_is_opt_in_composes_with_common_exclusion_and_keeps_duplicate_vectors() {
    let directory = TestDir::new();
    let path = directory.path("shared.fvs");
    let values = array![[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];
    let index = SimilarityIndex::new(values.clone(), SimilarityMeasure::CosineSimilarity);
    index.save(&path).unwrap();
    let options = SearchOptions { min_score: Some(1.0), ..Default::default() };
    let default = collect(ScoreFileTopK::open(&path, &path, 2, Some(3), 2, 1, Some(1.0)).unwrap());
    same(&default, &oracle(&index, &values, 2, 3, options, false));
    let without_self = collect(ScoreFileTopK::open_filtered(&path, &path, 2, Some(3), 2, 1, options, true).unwrap());
    assert_eq!(without_self, vec![
        vec![SimilarityMatch { index: 1, score: 1.0 }],
        vec![SimilarityMatch { index: 0, score: 1.0 }],
        vec![], vec![],
    ]);
    let options = SearchOptions { exclude_index: Some(1), ..options };
    let result = collect(ScoreFileTopK::open_filtered(&path, &path, 2, Some(3), 3, 2, options, true).unwrap());
    assert_eq!(result, vec![vec![], vec![SimilarityMatch { index: 0, score: 1.0 }], vec![], vec![]]);

    // The iterator owns its selection; the caller can drop the source filter.
    let search = {
        let selection = CandidateSelection::new(4, [3, 1, 0]).unwrap();
        ScoreFileTopK::open_range_filtered(
            &path, &path, 2, Some(3), 2, 2,
            SearchOptions { selection: Some(&selection), min_score: Some(1.0), exclude_index: None },
            true, 1..4,
        ).unwrap()
    };
    assert_eq!(collect(search), vec![vec![SimilarityMatch { index: 0, score: 1.0 }], vec![], vec![]]);
}

#[test]
fn invalid_filters_are_rejected_before_empty_work_and_leave_snapshots_unchanged() {
    let directory = TestDir::new();
    let qpath = directory.path("queries.fvs");
    let cpath = directory.path("candidates.fvs");
    let queries = SimilarityIndex::new(fixture(3, 7, 3), SimilarityMeasure::CosineSimilarity);
    let candidates = SimilarityIndex::new(fixture(4, 7, 11), SimilarityMeasure::CosineSimilarity);
    queries.save(&qpath).unwrap();
    candidates.save(&cpath).unwrap();
    let qbytes = fs::read(&qpath).unwrap();
    let cbytes = fs::read(&cpath).unwrap();
    let mismatched = CandidateSelection::new(5, []).unwrap();
    let empty = CandidateSelection::new(4, []).unwrap();
    for options in [
        SearchOptions { selection: Some(&mismatched), ..Default::default() },
        SearchOptions { selection: Some(&empty), exclude_index: Some(4), min_score: None },
        SearchOptions { selection: Some(&empty), exclude_index: None, min_score: Some(f64::NAN) },
        SearchOptions { selection: None, exclude_index: None, min_score: Some(f64::INFINITY) },
    ] {
        for (k, rows) in [(0, 0..3), (3, 1..1)] {
            let error = ScoreFileTopK::open_range_filtered(
                &qpath, &cpath, k, Some(3), 2, 2, options, true, rows,
            ).err().unwrap();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        }
    }
    assert_eq!(fs::read(&qpath).unwrap(), qbytes);
    assert_eq!(fs::read(&cpath).unwrap(), cbytes);
    let options = SearchOptions { selection: Some(&empty), ..Default::default() };
    assert_eq!(collect(ScoreFileTopK::open_filtered(&qpath, &cpath, 3, None, 2, 2, options, true).unwrap()), vec![vec![]; 3]);
    same(
        &collect(ScoreFileTopK::open_filtered(&qpath, &cpath, 2, Some(3), 2, 2, SearchOptions::default(), true).unwrap()),
        &oracle(&candidates, &fixture(3, 7, 3), 2, 3, SearchOptions::default(), true),
    );

    // A zero-row candidate snapshot does not make an out-of-bounds common
    // exclusion valid, even when every query row is also omitted.
    SimilarityIndex::new(Array2::zeros((0, 7)), candidates.measure()).save(&cpath).unwrap();
    let error = ScoreFileTopK::open_range_filtered(
        &qpath, &cpath, 0, None, 2, 2,
        SearchOptions { exclude_index: Some(0), ..Default::default() }, true, 1..1,
    ).err().unwrap();
    assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
}

#[test]
fn unselected_rows_and_skipped_query_suffixes_still_validate_before_final_publication() {
    let directory = TestDir::new();
    let qpath = directory.path("queries.fvs");
    let cpath = directory.path("candidates.fvs");
    let measure = SimilarityMeasure::KendallTau;
    let qbytes = bytes(&SimilarityIndex::new(fixture(5, 11, 3), measure));
    let cbytes = bytes(&SimilarityIndex::new(fixture(6, 11, 13), measure));
    let selected = CandidateSelection::new(6, [1]).unwrap();
    let empty = CandidateSelection::new(6, []).unwrap();
    for bad_query in [false, true] {
        let original = if bad_query { &qbytes } else { &cbytes };
        let mut bad_checksum = original.clone();
        *bad_checksum.last_mut().unwrap() ^= 1;
        let mut trailing = original.clone();
        trailing.extend([1, 2, 3]);
        for (bad, kind) in [
            (bad_checksum, io::ErrorKind::InvalidData),
            (trailing, io::ErrorKind::InvalidData),
            (original[..original.len() - 2].to_vec(), io::ErrorKind::UnexpectedEof),
        ] {
            fs::write(&qpath, if bad_query { &bad } else { &qbytes }).unwrap();
            fs::write(&cpath, if bad_query { &cbytes } else { &bad }).unwrap();
            for selection in [&selected, &empty] {
                for k in [0, 2] {
                    for rows in [1..2, 2..2] {
                        let mut search = ScoreFileTopK::open_range_filtered(
                            &qpath, &cpath, k, Some(3), 2, 2,
                            SearchOptions { selection: Some(selection), ..Default::default() },
                            true, rows,
                        ).unwrap();
                        assert_eq!(search.next().unwrap().unwrap_err().kind(), kind);
                        assert!(search.is_closed() && !search.is_validated());
                        assert!(search.next().is_none());
                        assert_eq!(search.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
                    }
                }
            }
        }
    }
}

#[test]
fn later_pass_failure_preserves_earlier_provisional_results_without_yielding_failed_batch() {
    let directory = TestDir::new();
    let qpath = directory.path("queries.fvs");
    let cpath = directory.path("candidates.fvs");
    let measure = SimilarityMeasure::KendallTau;
    let queries = fixture(5, 13, 3);
    let candidates = SimilarityIndex::new(fixture(6, 13, 11), measure);
    SimilarityIndex::new(queries.clone(), measure).save(&qpath).unwrap();
    candidates.save(&cpath).unwrap();
    let selection = CandidateSelection::new(6, [0, 2, 5]).unwrap();
    let options = SearchOptions { selection: Some(&selection), ..Default::default() };
    let expected = oracle(&candidates, &queries, 2, 3, options, true);
    let mut search = ScoreFileTopK::open_filtered(&qpath, &cpath, 2, Some(3), 2, 2, options, true).unwrap();
    let (offset, first) = search.next().unwrap().unwrap();
    assert_eq!(offset, 0);
    same(&first, &expected[..2]);
    assert!(!search.is_validated());
    let mut corrupt = bytes(&candidates);
    *corrupt.last_mut().unwrap() ^= 1;
    // Rewrite the pinned inode, rather than atomically replacing its path.
    fs::write(&cpath, corrupt).unwrap();
    assert_eq!(search.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(search.is_closed() && !search.is_validated());
    assert!(search.next().is_none());
    same(&first, &expected[..2]);
}
