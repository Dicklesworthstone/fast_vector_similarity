//! Compare the complete disk-built snapshot, including multi-pass sorted postings.
use fast_vector_similarity::{CosineLshFileIndex, CosineLshIndex, SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("fvs-build-lsh-{:016x}", rand::random::<u64>()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn compare_builds(rows: Array2<f64>, tables: usize, bits: usize, blocks: &[usize]) {
    let dir = Directory::new();
    let input = dir.0.join("source.fvs");
    let output = dir.0.join("angular.fvslsh");
    let index = SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity);
    index.save(&input).unwrap();
    let oracle = CosineLshIndex::from_index(&index, tables, bits, 728).unwrap();
    let mut expected = Vec::new();
    oracle.write_to(&mut expected).unwrap();

    for &block in blocks {
        CosineLshFileIndex::build_from_file(&input, &output, tables, bits, 728, block).unwrap();
        assert_eq!(fs::read(&output).unwrap(), expected, "block_rows={block}");
        let saved = CosineLshFileIndex::open(&output).unwrap();
        assert_eq!(saved.len(), index.len());
        assert_eq!(saved.dimensions(), index.dimensions());
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);
    }
}

#[test]
fn external_merges_preserve_every_posting_and_prepared_bit() {
    let mut rows = Array2::from_shape_fn((333, 5), |(r, c)| {
        ((r * c + c * c * 3 + r * 3) % 53) as f64 - 26.0
    });
    for r in (0..333).step_by(11) { rows.row_mut(r).fill(0.0); }
    rows[(1, 0)] = f64::NAN;
    rows[(2, 1)] = f64::MAX;
    // Force multiple merge levels, partial runs, mixed valid/invalid blocks,
    // full-width signatures, and a single run with the same oracle.
    compare_builds(rows, 3, 64, &[1, 4, 33, usize::MAX]);
}

#[test]
fn no_planes_for_empty_or_undefined_indexes() {
    for (rows, dimensions) in [(0, 8), (5, 0), (17, 2)] {
        compare_builds(Array2::zeros((rows, dimensions)), 2, 3, &[1, 19]);
    }
}

#[test]
fn rejected_inputs_preserve_destination_and_remove_runs() {
    let dir = Directory::new();
    let input = dir.0.join("input");
    let output = dir.0.join("output");
    fs::write(&output, b"previous contents").unwrap();
    let rows = Array2::ones((71, 3));
    let cosine = SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity);
    cosine.save(&input).unwrap();
    for (tables, bits, block) in [(0, 4, 2), (2, 65, 2), (2, 4, 0)] {
        let error = CosineLshFileIndex::build_from_file(&input, &output, tables, bits, 0, block)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    let good = fs::read(&input).unwrap();
    for change in 0..3 {
        let mut bad = good.clone();
        match change {
            0 => { *bad.last_mut().unwrap() ^= 1; }
            1 => { bad.push(1); }
            _ => { bad.pop(); }
        }
        fs::write(&input, bad).unwrap();
        assert!(CosineLshFileIndex::build_from_file(&input, &output, 2, 4, 0, 3).is_err());
        assert_eq!(fs::read(&output).unwrap(), b"previous contents");
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);
    }
    SimilarityIndex::new(rows, SimilarityMeasure::PearsonCorrelation).save(&input).unwrap();
    let error = CosineLshFileIndex::build_from_file(&input, &output, 2, 4, 0, 2).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(fs::read(&output).unwrap(), b"previous contents");
}
