use fast_vector_similarity::{
    single_linkage_file, SimilarityEdge, SimilarityIndex, SimilarityMeasure,
};
use ndarray::{array, Array2};
use std::{fs, path::PathBuf};

struct Snapshot(PathBuf);
impl Snapshot {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!("fvs-single-linkage-{}.fvs", rand::random::<u64>())))
    }
}
impl Drop for Snapshot {
    fn drop(&mut self) { let _ = fs::remove_file(&self.0); }
}

// A dense independent oracle scans edges in global priority order and
// explicitly relabels each merged component, rather than using union-find.
fn reference_edges(scores: &Array2<f64>) -> Vec<SimilarityEdge> {
    let n = scores.nrows();
    let mut edges: Vec<_> = (0..n).flat_map(|row| {
        (row + 1..n).filter_map(move |column| {
            let score = scores[(row, column)];
            score.is_finite().then_some(SimilarityEdge { row, column, score })
        })
    }).collect();
    edges.sort_by(|a,b| b.score.partial_cmp(&a.score).unwrap()
        .then_with(|| (a.row, a.column).cmp(&(b.row, b.column))));
    let mut labels: Vec<_> = (0..n).collect();
    edges.retain(|edge| {
        let (a,b) = (labels[edge.row], labels[edge.column]);
        if a == b { return false; }
        for label in &mut labels { if *label == b { *label = a; } }
        true
    });
    edges
}

fn dense_cut(scores: &Array2<f64>, cutoff: f64) -> Vec<usize> {
    let n = scores.nrows();
    let mut labels = vec![usize::MAX; n];
    for start in 0..n {
        if labels[start] != usize::MAX { continue; }
        labels[start] = start;
        let mut stack = vec![start];
        while let Some(row) = stack.pop() {
            for column in 0..n {
                let score = scores[(row, column)];
                if labels[column] == usize::MAX && score.is_finite() && score >= cutoff {
                    labels[column] = start;
                    stack.push(column);
                }
            }
        }
    }
    labels
}

#[test]
fn every_measure_matches_the_complete_graph_and_inclusive_thresholds() {
    let snapshot = Snapshot::new();
    let corpus = Array2::from_shape_fn((7, 31), |(r,c)| {
        if r < 2 { 0.0 } else { ((c*c + (r%5 + 3)*c + r%5) % 17) as f64 }
    });
    for measure in SimilarityMeasure::ALL {
        let index = SimilarityIndex::new(corpus.clone(), measure);
        index.save(&snapshot.0).unwrap();
        let scores = index.pairwise_similarity(Some(123));
        let expected = reference_edges(&scores);
        for block in [2, 5] {
            let forest = single_linkage_file(&snapshot.0, Some(123), block).unwrap();
            assert_eq!(forest.total_rows(), corpus.nrows());
            assert_eq!(forest.seed(), 123);
            assert_eq!(forest.edges(), expected, "{measure:?}, block={block}");
            // Replay the dense oracle with explicit membership lists. Cluster
            // IDs, leaf counts and minimum-label cuts are independent of DSU.
            let n = corpus.nrows();
            let mut members: Vec<Vec<usize>> = (0..n).map(|row| vec![row]).collect();
            let mut labels: Vec<_> = (0..n).collect();
            let mut linkage = Vec::new();
            assert_eq!(forest.cut_count(n).unwrap(), labels);
            for (step, edge) in expected.iter().enumerate() {
                let first = members.iter().position(|rows| rows.contains(&edge.row)).unwrap();
                let second = members.iter().position(|rows| rows.contains(&edge.column)).unwrap();
                let mut joined = std::mem::take(&mut members[first]);
                joined.append(&mut members[second]);
                let minimum = *joined.iter().min().unwrap();
                for &row in &joined { labels[row] = minimum; }
                linkage.extend_from_slice(&[
                    first.min(second) as f64, first.max(second) as f64,
                    (1.0 - edge.score).max(0.0), joined.len() as f64,
                ]);
                members.push(joined);
                assert_eq!(forest.cut_count(n - step - 1).unwrap(), labels);
            }
            assert_eq!(forest.minimum_clusters(), n - expected.len());
            if forest.minimum_clusters() == 1 {
                let matrix = forest.linkage_matrix().unwrap();
                assert_eq!(matrix.dim(), (n - 1, 4));
                assert_eq!(matrix.into_raw_vec(), linkage);
            } else {
                assert_eq!(forest.linkage_matrix().unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
                assert!(forest.cut_count(forest.minimum_clusters() - 1).is_err());
            }
            for cutoff in [-2.0, 0.0, 0.4, 1.0, 2.0].into_iter()
                .chain(expected.iter().map(|edge| edge.score))
            {
                assert_eq!(forest.cut(cutoff).unwrap(), dense_cut(&scores, cutoff));
            }
        }
    }
}

#[test]
fn interleaved_compactions_keep_the_global_kruskal_tie_order() {
    // 7140 pairs span several batches; later tiles can introduce stronger
    // edges and earlier tie-breaking IDs than the forest retained so far.
    let rows = Array2::from_shape_fn((120, 4), |(r,c)| ((r * (c+3) + c*c) % 19) as f64 - 9.);
    let index = SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity);
    let snapshot = Snapshot::new();
    index.save(&snapshot.0).unwrap();
    let expected = reference_edges(&index.pairwise_similarity(Some(53)));
    for block in [19, 45] {
        let forest = single_linkage_file(&snapshot.0, Some(53), block).unwrap();
        assert_eq!(forest.edges(), expected);
    }
}

#[test]
fn scores_above_the_sampling_cap_replay_with_the_reported_seed() {
    let rows = Array2::from_shape_fn((5, 1021), |(r,c)| ((c*c + (r+13)*c + r*3) % 73) as f64);
    let index = SimilarityIndex::new(rows, SimilarityMeasure::ApproximateDistanceCorrelation);
    let snapshot = Snapshot::new();
    index.save(&snapshot.0).unwrap();
    let forest = single_linkage_file(&snapshot.0, None, 2).unwrap();
    let scores = index.pairwise_similarity(Some(forest.seed()));
    assert_eq!(forest.edges(), reference_edges(&scores));
    assert_eq!(forest.cut(0.12).unwrap(), dense_cut(&scores, 0.12));
}

#[test]
fn empty_disconnected_or_invalid_sources_and_detached_cuts() {
    let snapshot = Snapshot::new();
    for rows in [Array2::zeros((0,3)), Array2::zeros((4,0)), array![[0.,0.]], array![[0.,0.], [0.,0.]]] {
        let count = rows.nrows();
        SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity).save(&snapshot.0).unwrap();
        let forest = single_linkage_file(&snapshot.0, None, 2).unwrap();
        fs::remove_file(&snapshot.0).unwrap();
        assert!(forest.edges().is_empty());
        assert_eq!(forest.minimum_clusters(), count);
        assert_eq!(forest.cut_count(count).unwrap(), (0..count).collect::<Vec<_>>());
        assert!(forest.cut_count(count + 1).is_err());
        if count > 0 { assert!(forest.cut_count(count - 1).is_err()); }
        if count <= 1 {
            assert_eq!(forest.linkage_matrix().unwrap().dim(), (0, 4));
        } else {
            assert!(forest.linkage_matrix().is_err());
        }
        assert_eq!(forest.cut(-1.).unwrap(), (0..count).collect::<Vec<_>>());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] { assert!(forest.cut(bad).is_err()); }
    }
    let index = SimilarityIndex::new(array![[1.,0.], [1.,0.]], SimilarityMeasure::CosineSimilarity);
    index.save(&snapshot.0).unwrap();
    assert!(single_linkage_file(&snapshot.0, None, 0).is_err());
    let mut bytes = fs::read(&snapshot.0).unwrap();
    bytes.push(0);
    fs::write(&snapshot.0, &bytes).unwrap();
    assert!(single_linkage_file(&snapshot.0, None, 2).is_err());
}
