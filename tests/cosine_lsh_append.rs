use fast_vector_similarity::{CandidateSelection, CosineLshIndex, SearchOptions, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, concatenate, s, Array2, Axis};

fn prepared(rows: Array2<f64>) -> SimilarityIndex {
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity)
}

fn lsh(rows: Array2<f64>, tables: usize, bits: usize, seed: u64) -> CosineLshIndex {
    CosineLshIndex::from_index(&prepared(rows), tables, bits, seed).unwrap()
}

fn bytes(index: &CosineLshIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

fn set_seed(bytes: &mut [u8], seed: u64) {
    bytes[32..40].copy_from_slice(&seed.to_le_bytes());
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

#[test]
fn append_matches_complete_rebuild_bits_buckets_filters_and_original_ids() {
    let old = array![[1., -2., 3., -4.], [0., 0., 0., 0.], [-1., 3., -2., 4.]];
    let added = array![
        [1., -2., 3., -4.],
        [f64::MAX, f64::MAX / 2., -f64::MAX, 1.],
        [f64::from_bits(1), f64::from_bits(2), 0., -f64::from_bits(1)],
        [f64::from_bits(0x7ff8_0000_0000_0123), 0., 1., 2.],
        [1., 2., f64::INFINITY, 4.],
    ];
    let all = concatenate(Axis(0), &[old.view(), added.view()]).unwrap();
    for seed in [0, 123, u64::MAX] {
        for bits in [1, 5, 64] {
            let original = lsh(old.clone(), 3, bits, seed);
            let original_bytes = bytes(&original);
            let extended = original.with_appended(added.clone()).unwrap();
            let rebuilt = lsh(all.clone(), 3, bits, seed);
            assert_eq!(bytes(&extended), bytes(&rebuilt));
            assert_eq!(bytes(&original), original_bytes);
            assert_eq!((extended.len(), extended.dimensions(), extended.tables(), extended.bits(), extended.seed()),
                       (8, 4, 3, bits, seed));
            let selection = CandidateSelection::new(8, [0, 2, 3, 4, 5, 6, 7]).unwrap();
            for probes in [1, extended.max_probes_per_table().min(9)] {
                let query = old.row(0).to_owned();
                assert_eq!(extended.candidates(&query, probes).unwrap(), rebuilt.candidates(&query, probes).unwrap());
                let options = SearchOptions { selection: Some(&selection), exclude_index: Some(0), min_score: Some(-0.1) };
                assert_eq!(extended.top_k_filtered(&query, 8, probes, options).unwrap(),
                           rebuilt.top_k_filtered(&query, 8, probes, options).unwrap());
                assert_eq!(extended.top_k(&query, 1, probes, None, Some(0)).unwrap()[0].index, 3);
                let a = extended.pairwise_top_k(4, probes, None).unwrap();
                let b = rebuilt.pairwise_top_k(4, probes, None).unwrap();
                assert_eq!(a, b);
                assert!(a.iter().flatten().zip(b.iter().flatten())
                    .all(|(a, b)| a.score.to_bits() == b.score.to_bits()));
            }
            let restored = CosineLshIndex::read_from(bytes(&extended).as_slice()).unwrap();
            assert_eq!(bytes(&restored), bytes(&extended));
        }
    }
}

#[test]
fn prepared_append_preserves_logical_order_for_noncontiguous_inputs() {
    let rows = Array2::from_shape_fn((7, 9), |(r, c)| (r * c + c * c) as f64 - 13.);
    let layouts = [rows.clone(), rows.clone().slice_move(s![..;-1, ..;-1]), rows.t().to_owned().reversed_axes()];
    for old in &layouts {
        for added in &layouts {
            let original = lsh(old.clone(), 2, 5, 7);
            let extended = original.with_appended_index(&prepared(added.clone())).unwrap();
            let combined = concatenate(Axis(0), &[old.view(), added.view()]).unwrap();
            assert_eq!(bytes(&extended), bytes(&lsh(combined, 2, 5, 7)));
        }
    }
}

#[test]
fn sequential_empty_and_undefined_appends_retain_stable_row_positions() {
    let a = array![[0., 0.], [f64::NAN, 1.]];
    let b = array![[1., 0.], [0., 1.], [1., 0.]];
    let c = array![[0., 0.], [f64::NEG_INFINITY, 1.]];
    let d = array![[1., -1.]];
    let empty = lsh(Array2::zeros((0, 2)), 4, 7, 42);
    let first = empty.with_appended(a.clone()).unwrap();
    let first = CosineLshIndex::read_from(bytes(&first).as_slice()).unwrap();
    let second = first.with_appended_index(&prepared(b.clone())).unwrap();
    let third = second.with_appended(c.clone()).unwrap();
    let complete = third.with_appended(d.clone()).unwrap();
    let combined = concatenate(Axis(0), &[a.view(), b.view(), c.view(), d.view()]).unwrap();
    assert_eq!(bytes(&complete), bytes(&lsh(combined, 4, 7, 42)));
    assert_eq!(bytes(&complete.with_appended(Array2::zeros((0, 2))).unwrap()), bytes(&complete));
    assert_eq!(first.len(), 2);
    assert_eq!(second.len(), 5);
    assert_eq!(third.len(), 7);
    assert_eq!(empty.len(), 0);
    assert_eq!(complete.candidates(&array![1., 0.], 128).unwrap().indices(), &[2, 3, 4, 7]);
}

#[test]
fn restored_actual_planes_are_reused_even_when_seed_provenance_is_different() {
    let old = Array2::from_shape_fn((27, 11), |(r, c)| ((r * 17 + c * 11) % 31) as f64 - 15.);
    let added = Array2::from_shape_fn((8, 11), |(r, c)| ((r * 7 + c * 13) % 23) as f64 - 11.);
    let mut saved = bytes(&lsh(old.clone(), 3, 8, 7));
    set_seed(&mut saved, u64::MAX);
    let restored = CosineLshIndex::read_from(saved.as_slice()).unwrap();
    let extended = restored.with_appended(added.clone()).unwrap();
    let combined = concatenate(Axis(0), &[old.view(), added.view()]).unwrap();
    let mut expected = bytes(&lsh(combined, 3, 8, 7));
    set_seed(&mut expected, u64::MAX);
    assert_eq!(bytes(&extended), expected);
    assert_eq!(bytes(&restored), saved);
}

#[test]
fn append_validates_empty_inputs_and_handles_zero_width_corpora() {
    let original = lsh(array![[1., 2.]], 2, 3, 0);
    let saved = bytes(&original);
    assert!(original.with_appended(Array2::zeros((0, 3))).is_err());
    assert!(original.with_appended_index(&prepared(Array2::zeros((0, 3)))).is_err());
    assert!(original.with_appended_index(&SimilarityIndex::new(Array2::zeros((0, 2)), SimilarityMeasure::PearsonCorrelation)).is_err());
    assert_eq!(bytes(&original), saved);
    let zero = lsh(Array2::zeros((3, 0)), 2, 64, 99);
    let extended = zero.with_appended(Array2::zeros((4, 0))).unwrap();
    assert_eq!(bytes(&extended), bytes(&lsh(Array2::zeros((7, 0)), 2, 64, 99)));
    assert_eq!(extended.pairwise_top_k(10, 1, None).unwrap(), vec![Vec::new(); 7]);
}
