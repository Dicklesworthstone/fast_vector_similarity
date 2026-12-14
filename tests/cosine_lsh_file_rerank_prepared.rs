//! Prepared angular and scoring queries must retain their own representations.

use fast_vector_similarity::{
    CandidateSelection, CosineLshFileIndex, CosineLshIndex, SearchOptions,
    SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{s, Array2, Axis};
use std::{fs, io::ErrorKind, path::PathBuf};

struct Fixture {
    directory: PathBuf,
    angular: PathBuf,
    target: PathBuf,
    rows: Array2<f64>,
}

impl Fixture {
    fn new(name: &str, dimensions: usize) -> Self {
        let directory = std::env::temp_dir().join(format!(
            "fvs-prepared-rerank-{name}-{}", std::process::id(),
        ));
        fs::create_dir_all(&directory).unwrap();
        let mut rows = Array2::from_shape_fn((27, dimensions), |(r, c)| {
            ((r * 17 + c * c + r * c * 3) % 67) as f64 - 33.0
        });
        let duplicate = rows.row(0).to_owned();
        rows.row_mut(1).assign(&duplicate);
        rows.row_mut(6).fill(0.0);
        rows.row_mut(8).fill(4.0);
        rows[(17, 1)] = f64::NAN;
        let angular = directory.join("angular.fvslsh");
        let cosine = SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity);
        CosineLshIndex::from_index(&cosine, 3, 3, 17).unwrap().save(&angular).unwrap();
        Self { target: directory.join("target.fvs"), directory, angular, rows }
    }

    fn queries(&self) -> Array2<f64> {
        // Reversed coordinates and undefined rows exercise logical layouts and
        // independent validity in both query preparations.
        self.rows.select(Axis(0), &[0, 6, 8, 17, 20, 24, 26])
            .slice_move(s![.., ..;-1])
    }

    fn restored_queries(&self, values: &Array2<f64>, measure: SimilarityMeasure, name: &str) -> SimilarityIndex {
        let path = self.directory.join(name);
        SimilarityIndex::new(values.clone(), measure).save(&path).unwrap();
        SimilarityIndex::load(path).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.directory); }
}

fn bits(matches: &[Vec<SimilarityMatch>]) -> Vec<Vec<(usize, u64)>> {
    matches.iter().map(|row| row.iter().map(|m| (m.index, m.score.to_bits())).collect()).collect()
}

fn oracle(
    disk: &CosineLshFileIndex, angular_queries: &SimilarityIndex,
    scoring_queries: &SimilarityIndex, target: &SimilarityIndex,
    k: usize, probes: usize, options: &[SearchOptions<'_>],
    excluded: Option<&[Option<usize>]>,
) -> Vec<Vec<SimilarityMatch>> {
    let retrieved = disk.candidates_index(angular_queries, probes).unwrap();
    let selections: Vec<_> = retrieved.iter().zip(options).map(|(ids, option)| {
        CandidateSelection::new(target.len(), ids.indices().iter().copied().filter(|id| {
            option.selection.map_or(true, |selection| selection.indices().binary_search(id).is_ok())
        })).unwrap()
    }).collect();
    let options: Vec<_> = selections.iter().zip(options).map(|(selection, option)| SearchOptions {
        selection: Some(selection), exclude_index: option.exclude_index, min_score: option.min_score,
    }).collect();
    target.top_k_index_with_options(scoring_queries, k, Some(83), &options, excluded).unwrap()
}

#[test]
fn restored_preparations_match_explicit_shortlists_and_raw_queries_for_every_measure() {
    let fixture = Fixture::new("all-metrics", 15);
    let disk = CosineLshFileIndex::open(&fixture.angular).unwrap();
    let raw_queries = fixture.queries();
    let angular = fixture.restored_queries(&raw_queries, SimilarityMeasure::CosineSimilarity, "angular-queries.fvs");
    let selected = CandidateSelection::new(fixture.rows.nrows(), [0, 1, 2, 4, 5, 6, 8, 9, 12, 17, 20, 25, 26]).unwrap();
    let options = SearchOptions { selection: Some(&selected), exclude_index: Some(0), min_score: Some(-0.25) };
    let excluded = [Some(1), None, Some(8), None, Some(12), None, Some(25)];
    for measure in SimilarityMeasure::ALL {
        let scoring = fixture.restored_queries(&raw_queries, measure, "scoring-queries.fvs");
        let target = SimilarityIndex::new(fixture.rows.clone(), measure);
        target.save(&fixture.target).unwrap();
        for probes in [1, 8] {
            let expected = oracle(&disk, &angular, &scoring, &target, 5, probes,
                &vec![options; angular.len()], Some(&excluded));
            let raw = disk.top_k_reranked_many_filtered(&raw_queries, &target,
                5, probes, Some(83), options, Some(&excluded)).unwrap();
            assert_eq!(bits(&expected), bits(&raw), "raw oracle: {measure}, probes {probes}");
            let resident = disk.top_k_reranked_index(&angular, &scoring, &target,
                5, probes, Some(83), options, Some(&excluded)).unwrap();
            assert_eq!(bits(&resident), bits(&expected), "resident: {measure}, probes {probes}");
            for chunk_rows in [1, 7, 64] {
                let streamed = disk.top_k_reranked_file_index(&angular, &scoring,
                    &fixture.target, 5, probes, Some(83), chunk_rows, options, Some(&excluded)).unwrap();
                assert_eq!(bits(&streamed), bits(&expected),
                    "saved: {measure}, probes {probes}, chunks {chunk_rows}");
            }
        }
    }
}

#[test]
fn per_query_filters_and_independent_scoring_preparations_match_exact_shortlist_search() {
    let fixture = Fixture::new("query-filters", 13);
    let disk = CosineLshFileIndex::open(&fixture.angular).unwrap();
    let raw = fixture.queries();
    let angular = SimilarityIndex::new(raw.clone(), SimilarityMeasure::CosineSimilarity);
    // Supply a separate query representation for target scoring. Reusing the
    // cosine query coordinates as target observations would give other scores.
    let scoring_values = raw.mapv(|value| value * value + value);
    let sparse = CandidateSelection::new(fixture.rows.nrows(), [0, 1, 3, 8, 13, 20, 26]).unwrap();
    let empty = CandidateSelection::new(fixture.rows.nrows(), []).unwrap();
    let options = [
        SearchOptions { selection: Some(&sparse), exclude_index: Some(0), min_score: Some(-0.3) },
        SearchOptions::default(),
        SearchOptions { selection: Some(&empty), ..Default::default() },
        SearchOptions::default(),
        SearchOptions { selection: Some(&sparse), min_score: Some(0.1), ..Default::default() },
        SearchOptions { min_score: Some(-1.0), exclude_index: Some(24), ..Default::default() },
        SearchOptions { selection: Some(&sparse), exclude_index: Some(26), ..Default::default() },
    ];
    let excluded = [Some(1), None, Some(8), None, None, Some(26), Some(13)];
    for measure in SimilarityMeasure::ALL {
        let scoring = fixture.restored_queries(&scoring_values, measure, "scoring-queries.fvs");
        let target = SimilarityIndex::new(fixture.rows.clone(), measure);
        target.save(&fixture.target).unwrap();
        for probes in [1, 8] {
            let expected = oracle(&disk, &angular, &scoring, &target, 40, probes,
                &options, Some(&excluded));
            let resident = disk.top_k_reranked_index_with_options(&angular, &scoring,
                &target, 40, probes, Some(83), &options, Some(&excluded)).unwrap();
            let streamed = disk.top_k_reranked_file_index_with_options(&angular, &scoring,
                &fixture.target, 40, probes, Some(83), 2, &options, Some(&excluded)).unwrap();
            assert_eq!(bits(&resident), bits(&expected), "resident: {measure}");
            assert_eq!(bits(&streamed), bits(&expected), "saved: {measure}");
        }
    }
}

#[test]
fn sampled_distance_uses_original_candidate_ids_across_saved_target_chunks() {
    let fixture = Fixture::new("sampled-distance", 1_009);
    let disk = CosineLshFileIndex::open(&fixture.angular).unwrap();
    let values = fixture.queries();
    let angular = SimilarityIndex::new(values.clone(), SimilarityMeasure::CosineSimilarity);
    let measure = SimilarityMeasure::ApproximateDistanceCorrelation;
    let scoring = fixture.restored_queries(&values, measure, "queries.fvs");
    let target = SimilarityIndex::new(fixture.rows.clone(), measure);
    target.save(&fixture.target).unwrap();
    let selected = CandidateSelection::new(target.len(), [0, 1, 3, 12, 18, 21, 26]).unwrap();
    let option = SearchOptions { selection: Some(&selected), ..Default::default() };
    let expected = oracle(&disk, &angular, &scoring, &target, 6, 8,
        &vec![option; angular.len()], None);
    for chunk in [1, 4, 64] {
        let result = disk.top_k_reranked_file_index(&angular, &scoring, &fixture.target,
            6, 8, Some(83), chunk, option, None).unwrap();
        assert_eq!(bits(&result), bits(&expected), "chunk_rows={chunk}");
    }
}

#[test]
fn zero_work_validates_query_alignment_target_schema_and_all_filters() {
    let fixture = Fixture::new("validation", 13);
    let disk = CosineLshFileIndex::open(&fixture.angular).unwrap();
    let cosine = SimilarityMeasure::CosineSimilarity;
    let pearson = SimilarityMeasure::PearsonCorrelation;
    let angular = SimilarityIndex::new(Array2::zeros((0, 13)), cosine);
    let scoring = SimilarityIndex::new(Array2::zeros((0, 13)), pearson);
    let target = SimilarityIndex::new(fixture.rows.clone(), pearson);
    target.save(&fixture.target).unwrap();
    let default = SearchOptions::default();
    assert!(disk.top_k_reranked_index(&angular, &scoring, &target, 0, 1,
        None, default, None).unwrap().is_empty());
    assert!(disk.top_k_reranked_file_index(&angular, &scoring, &fixture.target,
        0, 1, None, 2, default, None).unwrap().is_empty());
    let one_angular = SimilarityIndex::new(fixture.rows.slice(s![..1, ..]).to_owned(), cosine);
    let one_scoring = SimilarityIndex::new(fixture.rows.slice(s![..1, ..]).to_owned(), pearson);
    let wrong_dimension = SimilarityIndex::new(Array2::zeros((0, 12)), cosine);
    let wrong_scoring_dimension = SimilarityIndex::new(Array2::zeros((0, 12)), pearson);
    for (a, q) in [(&scoring, &scoring), (&wrong_dimension, &scoring),
        (&angular, &wrong_scoring_dimension), (&one_angular, &scoring), (&angular, &angular)] {
        assert_eq!(disk.top_k_reranked_index(a, q, &target, 0, 1, None,
            default, None).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(disk.top_k_reranked_file_index(a, q, &fixture.target, 0, 1, None,
            1, default, None).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
    let bad_selection = CandidateSelection::new(target.len() + 1, []).unwrap();
    for option in [
        SearchOptions { selection: Some(&bad_selection), ..default },
        SearchOptions { min_score: Some(f64::NAN), ..default },
        SearchOptions { min_score: Some(f64::INFINITY), ..default },
        SearchOptions { exclude_index: Some(target.len()), ..default },
    ] {
        assert_eq!(disk.top_k_reranked_index(&angular, &scoring, &target,
            0, 1, None, option, None).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(disk.top_k_reranked_file_index(&angular, &scoring, &fixture.target,
            0, 1, None, 1, option, None).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(disk.top_k_reranked_index_with_options(&one_angular, &one_scoring,
            &target, 0, 1, None, &[option], None).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(disk.top_k_reranked_file_index_with_options(&one_angular, &one_scoring,
            &fixture.target, 0, 1, None, 1, &[option], None).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
    for excluded in [vec![], vec![Some(target.len())], vec![None, None]] {
        assert_eq!(disk.top_k_reranked_index(&one_angular, &one_scoring, &target,
            0, 1, None, default, Some(&excluded)).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(disk.top_k_reranked_file_index(&one_angular, &one_scoring, &fixture.target,
            0, 1, None, 1, default, Some(&excluded)).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
    assert_eq!(disk.top_k_reranked_index_with_options(&angular, &scoring, &target,
        0, 1, None, &[default], None).unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(disk.top_k_reranked_file_index_with_options(&angular, &scoring, &fixture.target,
        0, 1, None, 1, &[default], None).unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(disk.top_k_reranked_file_index(&angular, &scoring, &fixture.target,
        0, 1, None, 0, default, None).unwrap_err().kind(), ErrorKind::InvalidInput);
    for probes in [0, 9] {
        assert_eq!(disk.top_k_reranked_index(&angular, &scoring, &target,
            0, probes, None, default, None).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(disk.top_k_reranked_file_index(&angular, &scoring, &fixture.target,
            0, probes, None, 1, default, None).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
    for shape in [(26, 13), (27, 12)] {
        let bad_target = SimilarityIndex::new(Array2::zeros(shape), pearson);
        bad_target.save(&fixture.target).unwrap();
        assert_eq!(disk.top_k_reranked_index(&angular, &scoring, &bad_target,
            0, 1, None, default, None).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(disk.top_k_reranked_file_index(&angular, &scoring, &fixture.target,
            0, 1, None, 1, default, None).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
}

#[test]
fn corrupt_unused_target_suffix_and_changed_angular_snapshot_cannot_publish_results() {
    let fixture = Fixture::new("integrity", 13);
    let disk = CosineLshFileIndex::open(&fixture.angular).unwrap();
    let cosine = SimilarityMeasure::CosineSimilarity;
    let spearman = SimilarityMeasure::SpearmanRho;
    let angular = SimilarityIndex::new(fixture.rows.slice(s![..1, ..]).to_owned(), cosine);
    let scoring = SimilarityIndex::new(fixture.rows.slice(s![..1, ..]).to_owned(), spearman);
    let empty_angular = SimilarityIndex::new(Array2::zeros((0, 13)), cosine);
    let empty_scoring = SimilarityIndex::new(Array2::zeros((0, 13)), spearman);
    let target = SimilarityIndex::new(fixture.rows.clone(), spearman);
    target.save(&fixture.target).unwrap();
    let original = fs::read(&fixture.target).unwrap();
    let first = CandidateSelection::new(target.len(), [0]).unwrap();
    let empty = CandidateSelection::new(target.len(), []).unwrap();
    let mut corruptions = Vec::new();
    let mut checksum = original.clone();
    *checksum.last_mut().unwrap() ^= 1;
    corruptions.push((checksum, ErrorKind::InvalidData));
    let mut trailing = original.clone();
    trailing.push(0);
    corruptions.push((trailing, ErrorKind::InvalidData));
    corruptions.push((original[..original.len() - 1].to_vec(), ErrorKind::UnexpectedEof));
    for (bytes, kind) in corruptions {
        fs::write(&fixture.target, bytes).unwrap();
        for selection in [&first, &empty] {
            let option = SearchOptions { selection: Some(selection), ..Default::default() };
            for k in [0, 3] {
                assert_eq!(disk.top_k_reranked_file_index(&angular, &scoring, &fixture.target,
                    k, 8, Some(83), 1, option, None).unwrap_err().kind(), kind);
                assert_eq!(disk.top_k_reranked_file_index_with_options(&angular, &scoring,
                    &fixture.target, k, 8, Some(83), 1, &[option], None).unwrap_err().kind(), kind);
            }
        }
        assert_eq!(disk.top_k_reranked_file_index(&empty_angular, &empty_scoring,
            &fixture.target, 0, 1, None, 1, SearchOptions::default(), None)
            .unwrap_err().kind(), kind);
    }
    fs::write(&fixture.target, original).unwrap();
    fs::OpenOptions::new().write(true).open(&fixture.angular).unwrap().set_len(48).unwrap();
    assert_eq!(disk.top_k_reranked_index(&empty_angular, &empty_scoring, &target,
        0, 1, None, SearchOptions::default(), None).unwrap_err().kind(), ErrorKind::InvalidData);
    assert_eq!(disk.top_k_reranked_file_index(&empty_angular, &empty_scoring, &fixture.target,
        0, 1, None, 1, SearchOptions::default(), None).unwrap_err().kind(), ErrorKind::InvalidData);
}
