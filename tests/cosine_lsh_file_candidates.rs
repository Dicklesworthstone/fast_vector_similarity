use fast_vector_similarity::{CosineLshFileIndex, CosineLshIndex, SimilarityIndex, SimilarityMeasure};
use ndarray::{s, Array2};
use std::{fs, io::ErrorKind};

#[test]
fn disk_shortlists_match_in_memory_probes_in_original_query_order() {
    let mut rows = Array2::from_shape_fn((37, 13), |(r, c)| {
        ((r * 7 + c * 3 + r * c) % 19) as f64 - 9.0
    });
    rows.row_mut(2).fill(0.0);
    rows[(5, 12)] = f64::NAN;
    let index = SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity);
    let angular = CosineLshIndex::from_index(&index, 4, 4, 31).unwrap();
    let path = std::env::temp_dir().join(format!("fvs-file-candidates-{}.fvslsh", std::process::id()));
    angular.save(&path).unwrap();
    let disk = CosineLshFileIndex::open(&path).unwrap();
    let queries = rows.slice_move(s![..;-1, ..;-1]);
    for probes in [1, 5, 16] {
        let expected = angular.candidates_many(&queries, probes).unwrap();
        let got = disk.candidates_many(&queries, probes).unwrap();
        assert_eq!(got, expected);
        for (query, selected) in queries.outer_iter().zip(got) {
            assert_eq!(disk.candidates(&query.to_owned(), probes).unwrap(), selected);
            assert_eq!(selected.corpus_len(), index.len());
            assert!(selected.indices().windows(2).all(|pair| pair[0] < pair[1]));
        }
    }
    let empty = Array2::zeros((0, index.dimensions()));
    assert!(disk.candidates_many(&empty, 1).unwrap().is_empty());
    assert_eq!(disk.candidates_many(&empty, 0).unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(disk.candidates_many(&Array2::zeros((0, 1)), 1).unwrap_err().kind(), ErrorKind::InvalidInput);
    fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(48).unwrap();
    assert_eq!(disk.candidates_many(&empty, 1).unwrap_err().kind(), ErrorKind::InvalidData);
    drop(disk);
    fs::remove_file(path).unwrap();
}
