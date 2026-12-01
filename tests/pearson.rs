use fast_vector_similarity::{
    batch_similarity, pearson_correlation, SimilarityIndex, SimilarityMeasure,
};
use ndarray::{array, s, Array1, Array2};

#[test]
fn affine_changes_preserve_known_coefficient_across_finite_scales() {
    // For (0,1,2,3) and (0,2,1,3) the centered cross-product is 4,
    // and both centered sums of squares are 5.
    let y = [0., 2., 1., 3.];
    let large = 2.0_f64.powi(1020).to_bits();
    let cases = [
        [0., 1., 2., 3.],
        [0, 1, 2, 3].map(f64::from_bits),
        [large, large + 1, large + 2, large + 3].map(f64::from_bits),
        [-f64::MAX, -f64::MAX / 3., f64::MAX / 3., f64::MAX],
    ];
    for x in cases {
        assert!((pearson_correlation(&x, &y) - 0.8).abs() < 1e-14);
        assert!((pearson_correlation(&y, &x.map(|v| -v)) + 0.8).abs() < 1e-14);
    }
    assert!(pearson_correlation(&[], &[]).is_nan());
    assert!(pearson_correlation(&[1.], &[2.]).is_nan());
    assert!(pearson_correlation(&[3., 3.], &[0., 1.]).is_nan());
    assert!(pearson_correlation(&[3., f64::INFINITY], &[0., 1.]).is_nan());
}

#[test]
fn prepared_strided_and_restored_scores_match_scalar() {
    let rows: Array2<f64> = array![[0., 2., 1., 3.], [4., 4., 4., 4.], [3., 2., 1., 0.]];
    let rows = rows.slice_move(s![..;-1, ..;-1]);
    let query = Array1::from(vec![3., 2., 1., 0.]).slice_move(s![..;-1]);
    let measure = SimilarityMeasure::PearsonCorrelation;
    let batch = batch_similarity(&query, &rows, measure, None);
    let index = SimilarityIndex::new(rows.clone(), measure);
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    let restored = SimilarityIndex::read_from(bytes.as_slice()).unwrap();
    for scores in [batch, index.scores(&query, None), restored.scores(&query, None)] {
        for (row, &actual) in rows.rows().into_iter().zip(&scores) {
            let expected = pearson_correlation(&query.to_vec(), &row.to_vec());
            assert!(actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan());
        }
    }
}
