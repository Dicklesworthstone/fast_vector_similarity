use fast_vector_similarity::{
    CandidateSelection, CosineLshFileIndex, CosineLshFileTopK, CosineLshIndex,
    SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array2, ShapeBuilder};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);
impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!("fvs-angular-file-queries-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
}
impl Drop for TestDir { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions).f(), |(r, c)|
        ((r * 19 + c * c + r * c * 7) % 43) as f64 - 21.0)
}

fn prepared(rows: Array2<f64>) -> SimilarityIndex {
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity)
}

fn same(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert_eq!((a.index, a.score.to_bits()), (b.index, b.score.to_bits()));
        }
    }
}

fn collect(mut stream: CosineLshFileTopK) -> Vec<Vec<SimilarityMatch>> {
    let mut offset = stream.row_start();
    let mut result = Vec::new();
    while let Some(batch) = stream.next() {
        let (start, rows) = batch.unwrap();
        assert_eq!(start, offset);
        assert!(!rows.is_empty() && rows.len() <= stream.query_block_rows());
        offset += rows.len();
        result.extend(rows);
    }
    assert_eq!(offset, stream.row_stop());
    assert!(stream.is_validated() && stream.is_closed());
    stream.finish().unwrap();
    stream.close();
    assert!(stream.is_validated());
    assert!(stream.next().is_none());
    result
}

#[test]
fn prepared_disk_queries_match_resident_and_raw_exact_score_bits() {
    let dir = TestDir::new();
    let candidates = prepared(fixture(47, 7));
    let memory = CosineLshIndex::from_index(&candidates, 3, 3, 31).unwrap();
    let path = dir.path("angular.fvslsh");
    memory.save(&path).unwrap();
    let disk = CosineLshFileIndex::open(&path).unwrap();
    let mut raw = fixture(8, 7).slice_move(s![..;-1, ..;-1]);
    raw.row_mut(1).fill(0.0);
    raw.row_mut(2).fill(f64::NAN);
    raw.row_mut(3).fill(f64::INFINITY);
    for col in 0..7 {
        raw[(4, col)] = if col % 2 == 0 { f64::MAX } else { -f64::MAX / 2.0 };
        raw[(5, col)] = f64::from_bits(col as u64 + 1);
    }
    let queries = prepared(raw.clone());
    let query_path = dir.path("queries.fvs");
    queries.save(&query_path).unwrap();
    let restored = SimilarityIndex::load(&query_path).unwrap();
    let selected = CandidateSelection::new(47, [0, 4, 11, 24, 31, 44, 46]).unwrap();
    let empty = CandidateSelection::new(47, []).unwrap();
    let shared = SearchOptions { selection: Some(&selected), min_score: Some(-0.25), exclude_index: Some(4) };
    let excluded = [Some(11), None, Some(2), None, Some(24), Some(31), None, Some(44)];
    let mut options = vec![shared; queries.len()];
    options[0] = SearchOptions::default();
    options[3].selection = Some(&empty);
    options[7].min_score = Some(0.5);
    for probes in [1, 3, 8] {
        let actual = disk.candidates_index(&restored, probes).unwrap();
        let expected = memory.candidates_index(&queries, probes).unwrap();
        for (a, b) in actual.iter().zip(expected) { assert_eq!(a.indices(), b.indices()); }
        for k in [0, 1, 9, usize::MAX] {
            same(&disk.top_k_index(&restored, k, probes, None, Some(&excluded)).unwrap(),
                &memory.top_k_many(&raw, k, probes, None, Some(&excluded)).unwrap());
            for query in [&queries, &restored] {
                same(&disk.top_k_index_filtered(query, k, probes, shared, Some(&excluded)).unwrap(),
                    &memory.top_k_index_filtered(query, k, probes, shared, Some(&excluded)).unwrap());
                same(&disk.top_k_index_with_options(query, k, probes, &options, Some(&excluded)).unwrap(),
                    &memory.top_k_index_with_options(query, k, probes, &options, Some(&excluded)).unwrap());
            }
        }
    }
}

#[test]
fn prepared_validation_checks_no_ops_and_changed_source() {
    let dir = TestDir::new();
    let path = dir.path("angular.fvslsh");
    CosineLshIndex::from_index(&prepared(array![[1., 0.], [0., 1.]]), 1, 2, 0).unwrap().save(&path).unwrap();
    let disk = CosineLshFileIndex::open(&path).unwrap();
    let empty = prepared(Array2::zeros((0, 2)));
    assert!(disk.top_k_index(&empty, 0, 1, None, None).unwrap().is_empty());
    assert!(disk.candidates_index(&empty, 1).unwrap().is_empty());
    let wrong_measure = SimilarityIndex::new(Array2::zeros((0, 2)), SimilarityMeasure::PearsonCorrelation);
    let wrong_width = prepared(Array2::zeros((0, 1)));
    for query in [&wrong_measure, &wrong_width] {
        assert_eq!(disk.top_k_index(query, 0, 1, None, None).unwrap_err().kind(), io::ErrorKind::InvalidInput);
        assert!(disk.candidates_index(query, 1).is_err());
    }
    for probes in [0, 5] { assert!(disk.top_k_index(&empty, 0, probes, None, None).is_err()); }
    assert!(disk.top_k_index(&empty, 0, 1, Some(f64::NAN), None).is_err());
    assert!(disk.top_k_index(&empty, 0, 1, None, Some(&[None])).is_err());
    assert!(disk.top_k_index_with_options(&empty, 0, 1, &[SearchOptions::default()], None).is_err());
    let wrong_selection = CandidateSelection::new(3, []).unwrap();
    assert!(disk.top_k_index_filtered(&empty, 0, 1, SearchOptions {
        selection: Some(&wrong_selection), ..Default::default()
    }, None).is_err());
    let one = prepared(array![[1., 1.]]);
    assert!(disk.top_k_index(&one, 0, 1, None, Some(&[Some(2)])).is_err());
    fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(20).unwrap();
    assert_eq!(disk.top_k_index(&empty, 0, 1, None, None).unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(disk.candidates_index(&empty, 1).is_err());
}

#[test]
fn saved_queries_stream_ranges_filters_and_exact_prepared_score_bits() {
    let dir = TestDir::new();
    let query_path = dir.path("queries.fvs");
    let candidate_path = dir.path("candidates.fvslsh");
    let mut raw = fixture(12, 6);
    raw.row_mut(5).fill(0.0);
    let queries = prepared(raw);
    queries.save(&query_path).unwrap();
    let candidates = prepared(fixture(37, 6));
    let memory = CosineLshIndex::from_index(&candidates, 3, 3, 19).unwrap();
    memory.save(&candidate_path).unwrap();
    let selected = CandidateSelection::new(37, [0, 1, 2, 4, 9, 13, 18, 27, 36]).unwrap();
    let options = SearchOptions { selection: Some(&selected), exclude_index: Some(1), min_score: Some(-0.1) };
    for probes in [1, 4, 8] {
        for k in [0, 1, 7, usize::MAX] {
            let expected = memory.top_k_index_filtered(&queries, k, probes, options, None).unwrap();
            for block in [1, 4, 32] {
                for range in [0..12, 2..10, 6..6] {
                    let stream = CosineLshFileTopK::open_range_filtered(
                        &query_path, &candidate_path, k, probes, block, options, false, range.clone(),
                    ).unwrap();
                    assert_eq!((stream.query_rows(), stream.candidate_rows(), stream.dimensions()), (12, 37, 6));
                    assert_eq!((stream.k(), stream.probes_per_table(), stream.min_score()), (k, probes, Some(-0.1)));
                    assert_eq!(stream.measure(), SimilarityMeasure::CosineSimilarity);
                    same(&collect(stream), &expected[range]);
                }
            }
        }
    }
}

#[test]
fn per_query_selections_and_all_three_exclusions_preserve_global_ids() {
    let dir = TestDir::new();
    let query_path = dir.path("queries.fvs");
    let candidate_path = dir.path("candidates.fvslsh");
    let queries = prepared(fixture(14, 5));
    let memory = CosineLshIndex::from_index(&prepared(fixture(10, 5)), 2, 3, 11).unwrap();
    queries.save(&query_path).unwrap();
    memory.save(&candidate_path).unwrap();
    let selection = CandidateSelection::new(10, [0, 1, 2, 4, 5, 7, 9]).unwrap();
    let empty = CandidateSelection::new(10, []).unwrap();
    let selections: Vec<_> = (2..14).map(|row| match row % 3 {
        0 => Some(selection.clone()), 1 => Some(empty.clone()), _ => None,
    }).collect();
    let excluded: Vec<_> = (2..14).map(|row| Some((row + 4) % 10)).collect();
    for probes in [1, 5, 8] {
        let all = memory.top_k_index(&queries, usize::MAX, probes, None, None).unwrap();
        for k in [1, 5] {
            let expected: Vec<Vec<_>> = (2..14).map(|row| all[row].iter().copied()
                .filter(|hit| hit.index != 1 && hit.index != row && Some(hit.index) != excluded[row - 2]
                    && hit.score >= -0.2 && selections[row - 2].as_ref()
                        .map_or(true, |selection| selection.indices().contains(&hit.index)))
                .take(k).collect()).collect();
            for block in [1, 5] {
                let stream = CosineLshFileTopK::open_range_filtered(
                    &query_path, &candidate_path, k, probes, block,
                    SearchOptions { exclude_index: Some(1), min_score: Some(-0.2), ..Default::default() },
                    true, 2..14,
                ).unwrap().with_query_selections(selections.clone()).unwrap()
                    .with_exclude_indices(excluded.clone()).unwrap();
                same(&collect(stream), &expected);
            }
        }
    }
}

#[test]
fn corrupted_query_suffix_withholds_final_batch_and_fuses_even_with_no_work() {
    let dir = TestDir::new();
    let query_path = dir.path("queries.fvs");
    let candidate_path = dir.path("candidates.fvslsh");
    let queries = prepared(fixture(9, 4));
    queries.save(&query_path).unwrap();
    CosineLshIndex::from_index(&queries, 2, 3, 0).unwrap().save(&candidate_path).unwrap();
    let original = fs::read(&query_path).unwrap();
    for damaged in [
        { let mut bytes = original.clone(); let last = bytes.len() - 1; bytes[last] ^= 1; bytes },
        { let mut bytes = original.clone(); bytes.push(0); bytes },
        original[..original.len() - 4].to_vec(),
    ] {
        fs::write(&query_path, &damaged).unwrap();
        let mut stream = CosineLshFileTopK::open_range(&query_path, &candidate_path, 3, 1, 2, None, 1..5).unwrap();
        assert_eq!(stream.next().unwrap().unwrap().0, 1);
        assert!(stream.next().unwrap().is_err());
        assert!(stream.is_closed() && !stream.is_validated());
        assert!(stream.next().is_none());
        assert_eq!(stream.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
        for range in [0..0, 3..4] {
            let mut no_work = CosineLshFileTopK::open_range(&query_path, &candidate_path, 0, 1, 2, None, range).unwrap();
            assert!(no_work.next().unwrap().is_err());
            assert!(!no_work.is_validated());
        }
        let mut early_finish = CosineLshFileTopK::open(&query_path, &candidate_path, 5, 1, 2, None).unwrap();
        assert!(early_finish.finish().is_err());
        assert!(early_finish.is_closed());
    }
}

#[test]
fn finish_close_empty_shapes_and_invalid_filters_have_explicit_lifecycles() {
    let dir = TestDir::new();
    let query_path = dir.path("queries.fvs");
    let candidate_path = dir.path("candidates.fvslsh");
    let queries = prepared(fixture(7, 4));
    queries.save(&query_path).unwrap();
    CosineLshIndex::from_index(&queries, 2, 3, 0).unwrap().save(&candidate_path).unwrap();
    let open = || CosineLshFileTopK::open(&query_path, &candidate_path, 3, 1, 2, None).unwrap();
    let mut complete = open();
    assert!(!complete.is_closed() && !complete.is_validated());
    complete.next().unwrap().unwrap();
    complete.finish().unwrap();
    complete.finish().unwrap();
    assert!(complete.is_closed() && complete.is_validated());
    assert!(complete.next().is_none());
    let mut abandoned = open();
    abandoned.close();
    abandoned.close();
    assert!(!abandoned.is_validated() && abandoned.next().is_none());
    assert!(abandoned.finish().is_err());
    assert!(open().with_query_selections(vec![]).is_err());
    assert!(open().with_exclude_indices(vec![]).is_err());
    assert!(open().with_exclude_indices(vec![Some(7); 7]).is_err());
    let wrong = CandidateSelection::new(8, []).unwrap();
    assert!(open().with_query_selections(vec![Some(wrong); 7]).is_err());
    let mut started = open();
    started.next().unwrap().unwrap();
    assert!(started.with_exclude_indices(vec![None; 7]).is_err());
    let shared = CandidateSelection::new(7, []).unwrap();
    assert!(CosineLshFileTopK::open_filtered(&query_path, &candidate_path, 0, 1, 2,
        SearchOptions { selection: Some(&shared), ..Default::default() }, false).unwrap()
        .with_query_selections(vec![None; 7]).is_err());
    for (block, probes, range, min_score) in [
        (0, 1, 0..7, None), (2, 0, 0..7, None), (2, 9, 0..7, None),
        (2, 1, 2..1, None), (2, 1, 0..8, None), (2, 1, 0..0, Some(f64::INFINITY)),
    ] {
        assert_eq!(CosineLshFileTopK::open_range(&query_path, &candidate_path, 0, probes, block, min_score, range)
            .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    for rows in [0, 3] {
        let empty = prepared(Array2::zeros((rows, 0)));
        empty.save(&query_path).unwrap();
        CosineLshIndex::from_index(&empty, 1, 1, 0).unwrap().save(&candidate_path).unwrap();
        assert_eq!(collect(CosineLshFileTopK::open(&query_path, &candidate_path, 5, 1, 1, None).unwrap()),
            vec![Vec::<SimilarityMatch>::new(); rows]);
    }
}

#[test]
fn source_schema_and_in_place_candidate_changes_are_rejected() {
    let dir = TestDir::new();
    let query_path = dir.path("queries.fvs");
    let candidate_path = dir.path("candidates.fvslsh");
    let queries = prepared(fixture(7, 4));
    queries.save(&query_path).unwrap();
    CosineLshIndex::from_index(&queries, 2, 3, 0).unwrap().save(&candidate_path).unwrap();
    for bad in [prepared(Array2::zeros((0, 3))),
        SimilarityIndex::new(Array2::zeros((0, 4)), SimilarityMeasure::PearsonCorrelation)] {
        bad.save(&query_path).unwrap();
        assert_eq!(CosineLshFileTopK::open(&query_path, &candidate_path, 0, 1, 2, None).err().unwrap().kind(),
            io::ErrorKind::InvalidInput);
    }
    queries.save(&query_path).unwrap();
    let mut stream = CosineLshFileTopK::open(&query_path, &candidate_path, 3, 1, 2, None).unwrap();
    stream.next().unwrap().unwrap();
    fs::OpenOptions::new().write(true).open(&candidate_path).unwrap().set_len(20).unwrap();
    assert_eq!(stream.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(stream.next().is_none() && stream.is_closed() && !stream.is_validated());
}

#[cfg(unix)]
#[test]
fn both_query_and_candidate_file_handles_remain_pinned_across_atomic_replacements() {
    let dir = TestDir::new();
    let query_path = dir.path("queries.fvs");
    let candidate_path = dir.path("candidates.fvslsh");
    let queries = prepared(fixture(11, 4));
    let memory = CosineLshIndex::from_index(&prepared(fixture(23, 4)), 2, 3, 31).unwrap();
    queries.save(&query_path).unwrap();
    memory.save(&candidate_path).unwrap();
    let stream = CosineLshFileTopK::open(&query_path, &candidate_path, 7, 3, 2, None).unwrap();
    prepared(array![[1., 0.]]).save(&query_path).unwrap();
    CosineLshIndex::from_index(&prepared(array![[0., 1.]]), 1, 1, 0).unwrap().save(&candidate_path).unwrap();
    same(&collect(stream), &memory.top_k_index(&queries, 7, 3, None, None).unwrap());
}
