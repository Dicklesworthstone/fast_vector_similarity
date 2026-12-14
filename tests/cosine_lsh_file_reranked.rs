use fast_vector_similarity::{
    CandidateSelection, CosineLshFileRerankedTopK, CosineLshIndex, SearchOptions,
    SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, Array2};
use std::fs;
use std::io::{self, Write};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);
impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!("fvs-file-reranked-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)|
        ((r * 19 + c * c + r * c * 7) % 43) as f64 - 21.0)
}

fn cosine(values: Array2<f64>) -> SimilarityIndex {
    SimilarityIndex::new(values, SimilarityMeasure::CosineSimilarity)
}

struct Inputs {
    _directory: TestDir,
    paths: [PathBuf; 4],
    raw_queries: Array2<f64>,
    raw_candidates: Array2<f64>,
    queries: SimilarityIndex,
    angular: CosineLshIndex,
}

impl Inputs {
    fn new(query_rows: usize, candidate_rows: usize, dimensions: usize) -> Self {
        let directory = TestDir::new();
        let paths = ["angular-queries.fvs", "scoring-queries.fvs", "angular.fvslsh", "scoring.fvs"]
            .map(|name| directory.0.join(name));
        let mut raw_queries = fixture(query_rows, dimensions);
        let mut raw_candidates = fixture(candidate_rows, dimensions);
        if query_rows > 4 { raw_queries.row_mut(4).fill(0.0); }
        if candidate_rows > 5 { raw_candidates.row_mut(5).fill(0.0); }
        if candidate_rows > 3 {
            let duplicate = raw_candidates.row(1).to_owned();
            raw_candidates.row_mut(3).assign(&duplicate);
        }
        let queries = cosine(raw_queries.clone());
        queries.save(&paths[0]).unwrap();
        let angular = CosineLshIndex::from_index(&cosine(raw_candidates.clone()), 3, 3, 31).unwrap();
        angular.save(&paths[2]).unwrap();
        Self { _directory: directory, paths, raw_queries, raw_candidates, queries, angular }
    }

    fn prepare(&self, measure: SimilarityMeasure) -> (SimilarityIndex, SimilarityIndex) {
        let queries = SimilarityIndex::new(self.raw_queries.clone(), measure);
        let candidates = SimilarityIndex::new(self.raw_candidates.clone(), measure);
        queries.save(&self.paths[1]).unwrap();
        candidates.save(&self.paths[3]).unwrap();
        (queries, candidates)
    }

    fn open(&self, k: usize, probes: usize, query_block: usize, candidate_block: usize,
            seed: Option<u64>, rows: Range<usize>) -> io::Result<CosineLshFileRerankedTopK> {
        CosineLshFileRerankedTopK::open_range(
            &self.paths[0], &self.paths[1], &self.paths[2], &self.paths[3],
            k, probes, query_block, candidate_block, seed, None, rows,
        )
    }

    fn oracle(&self, queries: &SimilarityIndex, candidates: &SimilarityIndex,
              probes: usize, seed: u64) -> Vec<Vec<SimilarityMatch>> {
        // Materialize angular selections, then use the independent exact index
        // search API. No file-reranking helper participates in this oracle.
        let selections = self.angular.candidates_index(&self.queries, probes).unwrap();
        let options: Vec<_> = selections.iter().map(|selection| SearchOptions {
            selection: Some(selection), ..Default::default()
        }).collect();
        candidates.top_k_index_with_options(queries, usize::MAX, Some(seed), &options, None).unwrap()
    }
}

fn same(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.len(), expected.len(), "query {row}");
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index, "query {row}");
            assert_eq!(actual.score.to_bits(), expected.score.to_bits(), "query {row}, candidate {}", actual.index);
        }
    }
}

fn collect(mut stream: CosineLshFileRerankedTopK) -> Vec<Vec<SimilarityMatch>> {
    let mut rows = Vec::new();
    let mut next = stream.row_start();
    let end = stream.row_stop();
    while let Some(batch) = stream.next() {
        let (start, batch) = batch.unwrap();
        assert_eq!(start, next);
        assert!(!batch.is_empty() && batch.len() <= stream.query_block_rows());
        next += batch.len();
        assert_eq!(stream.is_validated(), next == end);
        rows.extend(batch);
    }
    assert_eq!(next, end);
    assert!(stream.is_closed() && stream.is_validated());
    stream.finish().unwrap();
    stream.close();
    assert!(stream.is_validated() && stream.next().is_none());
    rows
}

#[test]
fn every_metric_matches_materialized_prepared_shortlists_bit_for_bit() {
    let inputs = Inputs::new(7, 11, 31);
    for measure in SimilarityMeasure::ALL {
        let (queries, candidates) = inputs.prepare(measure);
        for probes in [1, 8] {
            let expected: Vec<_> = inputs.oracle(&queries, &candidates, probes, 47)
                .into_iter().map(|mut row| { row.truncate(4); row }).collect();
            for (query_block, candidate_block) in [(1, 3), (3, 1), (20, 20)] {
                let stream = inputs.open(4, probes, query_block, candidate_block, Some(47), 0..7).unwrap();
                assert_eq!((stream.query_rows(), stream.candidate_rows(), stream.dimensions()), (7, 11, 31));
                assert_eq!(stream.measure(), measure);
                assert_eq!((stream.k(), stream.probes_per_table(), stream.seed()), (4, probes, 47));
                assert_eq!((stream.query_block_rows(), stream.candidate_block_rows()), (query_block, candidate_block));
                same(&collect(stream), &expected);
            }
        }
    }
}

#[test]
fn ranged_filters_combine_all_three_exclusions_without_renumbering() {
    let inputs = Inputs::new(14, 10, 17);
    let (queries, candidates) = inputs.prepare(SimilarityMeasure::PearsonCorrelation);
    let selected = CandidateSelection::new(10, [0, 1, 2, 3, 5, 7, 9]).unwrap();
    let empty = CandidateSelection::new(10, []).unwrap();
    let selections: Vec<_> = (2..14).map(|row| match row % 3 {
        0 => None, 1 => Some(empty.clone()), _ => Some(selected.clone()),
    }).collect();
    let excluded: Vec<_> = (2..14).map(|row| Some((row + 4) % 10)).collect();
    for probes in [1, 5, 8] {
        let all = inputs.oracle(&queries, &candidates, probes, 91);
        for shared in [false, true] {
            let expected: Vec<Vec<_>> = (2..14).map(|row| {
                let selection = if shared { Some(&selected) } else { selections[row - 2].as_ref() };
                all[row].iter().copied().filter(|hit| hit.index != 1 && hit.index != row
                    && Some(hit.index) != excluded[row - 2] && hit.score >= -0.2
                    && selection.map_or(true, |selection| selection.indices().contains(&hit.index)))
                    .take(3).collect()
            }).collect();
            for (query_block, candidate_block) in [(1, 3), (5, 2)] {
                let options = SearchOptions { selection: shared.then_some(&selected),
                    exclude_index: Some(1), min_score: Some(-0.2) };
                let mut stream = CosineLshFileRerankedTopK::open_range_filtered(
                    &inputs.paths[0], &inputs.paths[1], &inputs.paths[2], &inputs.paths[3],
                    3, probes, query_block, candidate_block, Some(91), options, true, 2..14,
                ).unwrap();
                if !shared { stream = stream.with_query_selections(selections.clone()).unwrap(); }
                stream = stream.with_exclude_indices(excluded.clone()).unwrap();
                assert_eq!((stream.row_start(), stream.row_stop()), (2, 14));
                assert_eq!((stream.min_score(), stream.exclude_index(), stream.exclude_self()),
                    (Some(-0.2), Some(1), true));
                same(&collect(stream), &expected);
            }
        }
    }
}

#[test]
fn sampled_scores_replay_across_query_partitions_and_candidate_blocks() {
    let inputs = Inputs::new(6, 8, 1031);
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation,
                    SimilarityMeasure::JensenShannonDependencyMeasure] {
        let (queries, candidates) = inputs.prepare(measure);
        let stream = inputs.open(4, 8, 2, 3, None, 0..6).unwrap();
        let seed = stream.seed();
        let actual = collect(stream);
        let expected: Vec<_> = inputs.oracle(&queries, &candidates, 8, seed)
            .into_iter().map(|mut row| { row.truncate(4); row }).collect();
        same(&actual, &expected);
        let mut replay = Vec::new();
        for range in [0..1, 1..4, 4..6] {
            replay.extend(collect(inputs.open(4, 8, 1, 1, Some(seed), range).unwrap()));
        }
        same(&replay, &actual);
    }
}

#[test]
fn corrupt_query_suffix_withholds_last_selected_batch_and_fuses_errors() {
    let inputs = Inputs::new(9, 7, 11);
    inputs.prepare(SimilarityMeasure::SpearmanRho);
    for position in [0, 1] {
        let original = fs::read(&inputs.paths[position]).unwrap();
        let mut bad_checksum = original.clone();
        *bad_checksum.last_mut().unwrap() ^= 1;
        let mut trailing = original.clone();
        trailing.push(42);
        for bytes in [bad_checksum, trailing, original[..original.len() - 1].to_vec()] {
            fs::write(&inputs.paths[position], bytes).unwrap();
            let mut stream = inputs.open(3, 3, 2, 2, Some(11), 1..5).unwrap();
            assert_eq!(stream.next().unwrap().unwrap().0, 1);
            assert!(!stream.is_closed() && !stream.is_validated());
            assert!(stream.next().unwrap().is_err());
            assert!(stream.is_closed() && !stream.is_validated());
            assert!(stream.next().is_none());
            assert_eq!(stream.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
        }
        fs::write(&inputs.paths[position], original).unwrap();
    }
}

#[test]
fn empty_work_and_early_finish_validate_all_four_complete_inputs() {
    let inputs = Inputs::new(7, 8, 13);
    inputs.prepare(SimilarityMeasure::NormalizedMutualInformation);
    let originals: Vec<_> = inputs.paths.iter().map(|path| fs::read(path).unwrap()).collect();
    for position in 0..4 {
        let mut damaged = originals[position].clone();
        damaged.push(0);
        fs::write(&inputs.paths[position], damaged).unwrap();
        for (k, range) in [(0, 0..7), (3, 2..2), (3, 0..7)] {
            // ANN corruption can fail at open; query and scoring snapshots can
            // fail only when finish validates the complete unread payload.
            let result = inputs.open(k, 1, 2, 2, Some(4), range)
                .and_then(|mut stream| stream.finish());
            assert!(result.is_err(), "input {position}, k={k}");
        }
        fs::write(&inputs.paths[position], &originals[position]).unwrap();
    }
    assert_eq!(collect(inputs.open(0, 1, 2, 2, None, 0..7).unwrap()), vec![vec![]; 7]);
    assert!(collect(inputs.open(3, 1, 2, 2, None, 2..2).unwrap()).is_empty());
}

#[test]
fn lifecycle_and_filter_builders_reject_changes_after_work_or_closure() {
    let inputs = Inputs::new(7, 8, 13);
    inputs.prepare(SimilarityMeasure::CosineSimilarity);
    let open = || inputs.open(3, 3, 2, 2, Some(2), 0..7).unwrap();
    let mut completed = open();
    assert!(!completed.is_closed() && !completed.is_validated());
    completed.next().unwrap().unwrap();
    completed.finish().unwrap();
    completed.finish().unwrap();
    assert!(completed.is_closed() && completed.is_validated());
    completed.close();
    assert!(completed.is_validated() && completed.next().is_none());
    assert!(completed.with_query_selections(vec![None; 7]).is_err());
    let mut closed = open();
    closed.close();
    closed.close();
    assert!(closed.is_closed() && !closed.is_validated() && closed.next().is_none());
    assert!(closed.finish().is_err());
    assert!(closed.with_exclude_indices(vec![None; 7]).is_err());
    for selections in [false, true] {
        let mut started = open();
        started.next().unwrap().unwrap();
        if selections { assert!(started.with_query_selections(vec![None; 7]).is_err()); }
        else { assert!(started.with_exclude_indices(vec![None; 7]).is_err()); }
    }
    assert!(open().with_query_selections(vec![]).is_err());
    assert!(open().with_exclude_indices(vec![]).is_err());
    assert!(open().with_exclude_indices(vec![Some(8); 7]).is_err());
    let wrong = CandidateSelection::new(9, []).unwrap();
    assert!(open().with_query_selections(vec![Some(wrong); 7]).is_err());
    let selection = CandidateSelection::new(8, [1, 3, 7]).unwrap();
    let shared = CosineLshFileRerankedTopK::open_filtered(
        &inputs.paths[0], &inputs.paths[1], &inputs.paths[2], &inputs.paths[3],
        0, 1, 2, 2, None, SearchOptions { selection: Some(&selection), ..Default::default() }, false,
    ).unwrap();
    assert!(shared.with_query_selections(vec![None; 7]).is_err());
}

#[test]
fn no_op_constructors_validate_shapes_ranges_probes_and_thresholds() {
    let inputs = Inputs::new(7, 8, 13);
    inputs.prepare(SimilarityMeasure::PearsonCorrelation);
    for (query_block, candidate_block, probes, range, minimum) in [
        (0, 2, 1, 0..7, None), (2, 0, 1, 0..7, None), (2, 2, 0, 0..7, None),
        (2, 2, 9, 0..7, None), (2, 2, 1, 3..2, None), (2, 2, 1, 0..8, None),
        (2, 2, 1, 0..0, Some(f64::NAN)), (2, 2, 1, 0..0, Some(f64::INFINITY)),
    ] {
        let error = CosineLshFileRerankedTopK::open_range(
            &inputs.paths[0], &inputs.paths[1], &inputs.paths[2], &inputs.paths[3],
            0, probes, query_block, candidate_block, None, minimum, range,
        ).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }
    let bad_path = inputs._directory.0.join("bad.fvs");
    for (position, bad) in [
        (0, SimilarityIndex::new(fixture(7, 13), SimilarityMeasure::PearsonCorrelation)),
        (1, SimilarityIndex::new(fixture(6, 13), SimilarityMeasure::PearsonCorrelation)),
        (1, SimilarityIndex::new(fixture(7, 12), SimilarityMeasure::PearsonCorrelation)),
        (1, SimilarityIndex::new(fixture(7, 13), SimilarityMeasure::SpearmanRho)),
        (3, SimilarityIndex::new(fixture(7, 13), SimilarityMeasure::PearsonCorrelation)),
        (3, SimilarityIndex::new(fixture(8, 12), SimilarityMeasure::PearsonCorrelation)),
    ] {
        bad.save(&bad_path).unwrap();
        let mut paths = inputs.paths.clone();
        paths[position] = bad_path.clone();
        let error = CosineLshFileRerankedTopK::open(
            &paths[0], &paths[1], &paths[2], &paths[3], 0, 1, 2, 2, None, None,
        ).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }
}

#[test]
fn empty_query_candidate_and_zero_width_shapes_complete_successfully() {
    for (query_rows, candidate_rows, dimensions) in [(0, 8, 13), (5, 0, 13), (0, 0, 0), (3, 2, 0)] {
        let inputs = Inputs::new(query_rows, candidate_rows, dimensions);
        inputs.prepare(SimilarityMeasure::CosineSimilarity);
        let rows = collect(inputs.open(4, 1, 2, 2, None, 0..query_rows).unwrap());
        assert_eq!(rows, vec![vec![]; query_rows]);
    }
}

#[cfg(unix)]
#[test]
fn all_four_opened_generations_survive_atomic_path_replacement() {
    let inputs = Inputs::new(8, 11, 19);
    let (queries, candidates) = inputs.prepare(SimilarityMeasure::JensenShannonDependencyMeasure);
    let expected: Vec<_> = inputs.oracle(&queries, &candidates, 5, 89)
        .into_iter().map(|mut row| { row.truncate(4); row }).collect();
    let stream = inputs.open(4, 5, 2, 3, Some(89), 0..8).unwrap();
    cosine(array![[1., 0.]]).save(&inputs.paths[0]).unwrap();
    SimilarityIndex::new(array![[1., 0.]], SimilarityMeasure::PearsonCorrelation)
        .save(&inputs.paths[1]).unwrap();
    CosineLshIndex::from_index(&cosine(array![[0., 1.]]), 1, 1, 0).unwrap()
        .save(&inputs.paths[2]).unwrap();
    SimilarityIndex::new(array![[0., 1.]], SimilarityMeasure::PearsonCorrelation)
        .save(&inputs.paths[3]).unwrap();
    same(&collect(stream), &expected);
}

#[test]
fn valid_same_shape_scoring_change_between_passes_is_rejected_by_content_hash() {
    let inputs = Inputs::new(6, 8, 13);
    inputs.prepare(SimilarityMeasure::CosineSimilarity);
    let mut stream = inputs.open(4, 8, 1, 2, Some(81), 0..6).unwrap();
    assert_eq!(stream.next().unwrap().unwrap().0, 0);
    let original = fs::read(&inputs.paths[3]).unwrap();
    let mut changed = inputs.raw_candidates.clone();
    changed[(0, 0)] += 5.0;
    let replacement_path = inputs._directory.0.join("replacement.fvs");
    cosine(changed).save(&replacement_path).unwrap();
    let replacement = fs::read(replacement_path).unwrap();
    assert_eq!(original.len(), replacement.len());
    assert_ne!(original, replacement);
    // Overwrite the pinned inode with a complete valid snapshot of identical
    // shape and length. Neither schema nor checksum validity detects this;
    // the remembered hash from the first scoring pass must reject it.
    let mut file = fs::OpenOptions::new().write(true).open(&inputs.paths[3]).unwrap();
    file.write_all(&replacement).unwrap();
    file.sync_all().unwrap();
    let error = stream.next().unwrap().unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("changed between scans"));
    assert!(stream.is_closed() && !stream.is_validated() && stream.next().is_none());
    assert!(stream.finish().is_err());
}
