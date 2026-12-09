//! The two-file reranker must preserve original candidate IDs across target chunks.

use fast_vector_similarity::{
    CandidateSelection, CosineLshFileIndex, CosineLshIndex, SearchOptions, SimilarityIndex,
    SimilarityMatch, SimilarityMeasure,
};
use ndarray::{s, Array2};
use std::{fs, io::ErrorKind, path::PathBuf};

struct Fixture {
    directory: PathBuf,
    target: PathBuf,
    disk: CosineLshFileIndex,
    rows: Array2<f64>,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let directory = std::env::temp_dir().join(format!("fvs-target-{name}-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let mut rows = Array2::from_shape_fn((19, 13), |(r, c)| {
            ((r * 17 + c * c + r * c * 3) % 43) as f64 - 21.0
        });
        let copy = rows.row(0).to_owned();
        rows.row_mut(1).assign(&copy);
        rows.row_mut(4).fill(0.0);
        rows[(7, 1)] = f64::NAN;
        let cosine = SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity);
        let path = directory.join("angular.fvslsh");
        CosineLshIndex::from_index(&cosine, 3, 3, 17).unwrap().save(&path).unwrap();
        Self {
            target: directory.join("target.fvs"),
            disk: CosineLshFileIndex::open(path).unwrap(),
            directory,
            rows,
        }
    }
}

fn bits(matches: &[SimilarityMatch]) -> Vec<(usize, u64)> {
    matches.iter().map(|item| (item.index, item.score.to_bits())).collect()
}

#[test]
fn interleaved_query_cursors_agree_with_resident_targets_for_every_measure() {
    let f = Fixture::new("parity");
    let queries = f.rows.slice(s![..;4, ..;-1]).to_owned();
    let selected = CandidateSelection::new(f.rows.nrows(), [0, 1, 3, 5, 7, 10, 14, 16, 18]).unwrap();
    let options = SearchOptions { selection: Some(&selected), exclude_index: Some(10), min_score: Some(0.0) };
    let exclude = [Some(1), None, None, Some(0), None];
    for measure in SimilarityMeasure::ALL {
        let target = SimilarityIndex::new(f.rows.clone(), measure);
        target.save(&f.target).unwrap();
        for probes in [1, 8] {
            let expected = f.disk.top_k_reranked_many_filtered(
                &queries, &target, 6, probes, Some(83), options, Some(&exclude),
            ).unwrap();
            for chunk in [1, 4, 64] {
                let actual = f.disk.top_k_reranked_file_many(
                    &queries, &f.target, 6, probes, Some(83), chunk, options, Some(&exclude),
                ).unwrap();
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(&expected) { assert_eq!(bits(a), bits(b)); }
            }
        }
    }
    drop(f.disk);
    fs::remove_dir_all(f.directory).unwrap();
}

#[test]
fn empty_work_still_checks_shapes_options_and_the_entire_scoring_snapshot() {
    let f = Fixture::new("integrity");
    let query = f.rows.row(0).to_owned();
    let empty = Array2::zeros((0, f.rows.ncols()));
    let options = SearchOptions::default();
    for shape in [(1, f.rows.ncols()), (f.rows.nrows(), 2)] {
        SimilarityIndex::new(Array2::zeros(shape), SimilarityMeasure::CosineSimilarity)
            .save(&f.target).unwrap();
        assert_eq!(f.disk.top_k_reranked_file_many(&empty, &f.target, 0, 1, None, 1, options, None)
            .unwrap_err().kind(), ErrorKind::InvalidInput);
    }
    let target = SimilarityIndex::new(f.rows.clone(), SimilarityMeasure::SpearmanRho);
    target.save(&f.target).unwrap();
    assert!(f.disk.top_k_reranked_file_many(&empty, &f.target, 0, 1, None, 2, options, None).unwrap().is_empty());
    assert_eq!(f.disk.top_k_reranked_file_many(&empty, &f.target, 0, 1, None, 0, options, None)
        .unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(f.disk.top_k_reranked_file_many_with_options(&empty, &f.target, 0, 1, None, 1, &[options], None)
        .unwrap_err().kind(), ErrorKind::InvalidInput);

    let mut bytes = fs::read(&f.target).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&f.target, bytes).unwrap();
    let only_first = CandidateSelection::new(f.rows.nrows(), [0]).unwrap();
    let options = SearchOptions { selection: Some(&only_first), ..options };
    for k in [0, 3] {
        assert_eq!(f.disk.top_k_reranked_file(&query, &f.target, k, 8, None, 1, options)
            .unwrap_err().kind(), ErrorKind::InvalidData);
    }
    assert_eq!(f.disk.top_k_reranked_file_many(&empty, &f.target, 3, 1, None, 2, options, None)
        .unwrap_err().kind(), ErrorKind::InvalidData);
    drop(f.disk);
    fs::remove_dir_all(f.directory).unwrap();
}
