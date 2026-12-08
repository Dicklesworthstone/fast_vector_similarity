use fast_vector_similarity::{
    CandidateSelection, ScoreFileTopK, SimilarityIndex, SimilarityMeasure,
};
use ndarray::Array2;
use std::fs;

#[test]
fn rerank_selected_query_rows_using_global_candidate_streams() {
    let path = std::env::temp_dir().join(format!("fvs-file-shortlists-{}", std::process::id()));
    let values = Array2::from_shape_fn((6, 1001), |(row, col)| {
        ((row * col * 7 + col * col + row) % 97) as f64
    });
    let index = SimilarityIndex::new(values.clone(), SimilarityMeasure::ApproximateDistanceCorrelation);
    index.save(&path).unwrap();
    let dense = index.scores_many(&values, Some(53));
    let selected = [vec![1, 3, 4], vec![0, 3], vec![], vec![1, 2, 4]];
    for (query_block, candidate_block) in [(1, 1), (3, 2)] {
        let lists = selected.iter().map(|ids| Some(CandidateSelection::new(
            6, ids.iter().copied(),
        ).unwrap())).collect();
        let mut scan = ScoreFileTopK::open_range(
            &path, &path, 5, Some(53), query_block, candidate_block, None, 1..5,
        ).unwrap().with_query_selections(lists).unwrap();
        let mut next = 1;
        for batch in &mut scan {
            let (first, rows) = batch.unwrap();
            assert_eq!(first, next);
            for row in rows {
                let mut expected: Vec<_> = selected[next - 1].iter().copied().collect();
                expected.sort_by(|&a, &b| dense[(next, b)].total_cmp(&dense[(next, a)]).then(a.cmp(&b)));
                assert_eq!(row.len(), expected.len());
                for (hit, id) in row.iter().zip(expected) {
                    assert_eq!(hit.index, id);
                    assert_eq!(hit.score.to_bits(), dense[(next, id)].to_bits());
                }
                next += 1;
            }
        }
        assert_eq!(next, 5);
        assert!(scan.is_validated());
    }
    fs::remove_file(path).unwrap();
}
