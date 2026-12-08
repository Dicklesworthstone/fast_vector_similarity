//! The file-backed bucket union must yield the same target scores and row IDs.
use fast_vector_similarity::{
    CandidateSelection, CosineLshFileIndex, CosineLshIndex, SearchOptions, SimilarityIndex,
    SimilarityMeasure,
};
use ndarray::{s, Array2};
use std::io::ErrorKind;

#[test]
fn streamed_postings_match_loaded_reranking_for_every_prepared_measure() {
    let mut rows = Array2::from_shape_fn((17, 13), |(r, c)| {
        ((r * 17 + c * c + r * c * 3) % 43) as f64 - 21.0
    });
    rows.row_mut(8).fill(0.0);
    let duplicate = rows.row(0).to_owned();
    rows.row_mut(1).assign(&duplicate);
    let cosine = SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity);
    let memory = CosineLshIndex::from_index(&cosine, 3, 3, 17).unwrap();
    let path = std::env::temp_dir().join(format!("fvs-file-rerank-{}.fvslsh", std::process::id()));
    memory.save(&path).unwrap();
    let disk = CosineLshFileIndex::open(&path).unwrap();
    let selected = CandidateSelection::new(rows.nrows(), [0, 1, 2, 4, 7, 8, 11]).unwrap();
    let options = SearchOptions { selection: Some(&selected), exclude_index: Some(2), min_score: Some(0.0) };
    let queries = rows.slice(s![..;4, ..;-1]).to_owned();
    let exclusions = [None, Some(4), Some(0), None, Some(7)];
    for measure in SimilarityMeasure::ALL {
        let target = SimilarityIndex::new(rows.clone(), measure);
        for probes in [1, 8] {
            let expected = memory.top_k_reranked_many_filtered(&queries, &target, 6, probes,
                Some(31), options, Some(&exclusions)).unwrap();
            let actual = disk.top_k_reranked_many_filtered(&queries, &target, 6, probes,
                Some(31), options, Some(&exclusions)).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(expected) {
                assert_eq!(a.iter().map(|m| (m.index, m.score.to_bits())).collect::<Vec<_>>(),
                    b.iter().map(|m| (m.index, m.score.to_bits())).collect::<Vec<_>>());
            }
        }
    }

    let empty = Array2::zeros((0, rows.ncols()));
    assert_eq!(disk.top_k_reranked_many(&empty, &cosine, 0, 0, None, None, None)
        .unwrap_err().kind(), ErrorKind::InvalidInput);
    let wrong = SimilarityIndex::new(rows.slice(s![..1, ..]).to_owned(), SimilarityMeasure::CosineSimilarity);
    assert_eq!(disk.top_k_reranked_many(&empty, &wrong, 0, 1, None, None, None)
        .unwrap_err().kind(), ErrorKind::InvalidInput);

    // The zero-work paths must still detect a changed pinned file.
    std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(48).unwrap();
    assert_eq!(disk.top_k_reranked_many(&empty, &cosine, 0, 1, None, None, None)
        .unwrap_err().kind(), ErrorKind::InvalidData);
    drop(disk);
    std::fs::remove_file(path).unwrap();
}
