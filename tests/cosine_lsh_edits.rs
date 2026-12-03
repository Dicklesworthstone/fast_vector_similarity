use fast_vector_similarity::{
    CandidateSelection, CosineLshError, CosineLshIndex, SearchError, SearchOptions,
    SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, concatenate, s, Array2, Axis, ShapeBuilder};
use std::io;

fn prepared(rows: Array2<f64>) -> SimilarityIndex {
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity)
}

fn lsh(rows: Array2<f64>, tables: usize, bits: usize, seed: u64) -> CosineLshIndex {
    CosineLshIndex::from_index(&prepared(rows), tables, bits, seed).unwrap()
}

fn bytes(index: &CosineLshIndex) -> Vec<u8> {
    let mut result = Vec::new();
    index.write_to(&mut result).unwrap();
    result
}

fn fix_checksum(saved: &mut [u8]) {
    let end = saved.len() - 8;
    let hash = saved[..end].iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    saved[end..].copy_from_slice(&hash.to_le_bytes());
}

fn set_seed(saved: &mut [u8], seed: u64) {
    saved[32..40].copy_from_slice(&seed.to_le_bytes());
    fix_checksum(saved);
}

fn version(saved: &[u8]) -> (u32, u32) {
    (u32::from_le_bytes(saved[8..12].try_into().unwrap()),
     u32::from_le_bytes(saved[12..16].try_into().unwrap()))
}

fn same(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!((actual.index, actual.score.to_bits()), (expected.index, expected.score.to_bits()));
        }
    }
}

#[test]
fn raw_and_prepared_replacements_match_full_rebuild_bits_and_original_ids() {
    let old = array![
        [1., -2., 3., -4.], [0., 0., 0., 0.], [-1., 3., -2., 4.],
        [1., 1., 1., 1.], [2., -3., 1., 4.], [1., -2., 3., -4.],
    ];
    let replacement = array![
        [f64::MAX, f64::MAX / 2., -f64::MAX, 1.],
        [f64::from_bits(1), f64::from_bits(2), 0., -f64::from_bits(1)],
        [f64::from_bits(0x7ff8_0000_0000_0123), 0., 1., 2.],
        [1., -2., 3., -4.],
    ];
    let ids = [4, 1, 3, 2];
    let mut expected_rows = old.clone();
    for (source, &target) in ids.iter().enumerate() {
        expected_rows.row_mut(target).assign(&replacement.row(source));
    }
    for seed in [0, 17, u64::MAX] {
        for bits in [1, 5, 64] {
            let original = lsh(old.clone(), 3, bits, seed);
            let saved = bytes(&original);
            let rebuilt = lsh(expected_rows.clone(), 3, bits, seed);
            let updates = [
                original.with_replaced(&ids, replacement.clone()).unwrap(),
                original.with_replaced_index(&ids, &prepared(replacement.clone())).unwrap(),
            ];
            for updated in updates {
                assert_eq!(bytes(&updated), bytes(&rebuilt));
                assert_eq!(version(&bytes(&updated)), (1, 0));
                assert_eq!(bytes(&original), saved);
                assert_eq!((updated.len(), updated.dimensions(), updated.tables(), updated.bits(), updated.seed()),
                           (6, 4, 3, bits, seed));
                let selection = CandidateSelection::new(6, [0, 1, 2, 3, 4, 5]).unwrap();
                for probes in [1, updated.max_probes_per_table().min(9)] {
                    let query = old.row(0).to_owned();
                    assert_eq!(updated.candidates(&query, probes).unwrap(), rebuilt.candidates(&query, probes).unwrap());
                    let options = SearchOptions { selection: Some(&selection), exclude_index: Some(0), min_score: Some(-0.5) };
                    assert_eq!(updated.top_k_filtered(&query, 6, probes, options).unwrap(),
                               rebuilt.top_k_filtered(&query, 6, probes, options).unwrap());
                    assert_eq!(updated.top_k(&query, 1, probes, None, Some(0)).unwrap()[0].index, 2);
                    same(&updated.pairwise_top_k(5, probes, None).unwrap(),
                         &rebuilt.pairwise_top_k(5, probes, None).unwrap());
                }
                let restored = CosineLshIndex::read_from(bytes(&updated).as_slice()).unwrap();
                assert_eq!(bytes(&restored), bytes(&updated));
            }
        }
    }
}

#[test]
fn replacement_copies_logical_coordinates_and_untouched_bits_for_every_layout() {
    let rows = Array2::from_shape_fn((11, 7), |(r, c)| ((r * 17 + c * c) % 37) as f64 - 18.);
    let replacement = Array2::from_shape_fn((4, 7), |(r, c)| ((r * 13 + c * 19) % 31) as f64 - 15.);
    let old_layouts = [rows.clone(), rows.clone().slice_move(s![..;-1, ..;-1]),
        Array2::from_shape_fn((11, 7).f(), |(r, c)| rows[(r, c)])];
    let new_layouts = [replacement.clone(), replacement.clone().slice_move(s![..;-1, ..;-1]),
        Array2::from_shape_fn((4, 7).f(), |(r, c)| replacement[(r, c)])];
    let ids = [10, 0, 7, 2];
    for old in old_layouts {
        for changed in &new_layouts {
            let original = lsh(old.clone(), 2, 5, 7);
            let mut expected = old.clone();
            for (source, &target) in ids.iter().enumerate() { expected.row_mut(target).assign(&changed.row(source)); }
            let actual = original.with_replaced_index(&ids, &prepared(changed.clone())).unwrap();
            assert_eq!(bytes(&actual), bytes(&lsh(expected, 2, 5, 7)));
        }
    }
}

#[test]
fn deletion_preserves_slots_metadata_filters_and_old_graph_iterators() {
    let rows = array![[1., 0.], [1., 0.], [0., 1.], [-1., 0.], [1., 0.], [0., 0.]];
    let original = lsh(rows.clone(), 3, 3, 19);
    let saved = bytes(&original);
    let expected_original = original.pairwise_top_k(5, 8, None).unwrap();
    let old_batches = original.pairwise_top_k_batches(5, 8, None, 2, 0..6).unwrap();
    let deleted = original.without_rows(&[4, 0, 4]).unwrap();
    let mut changed = rows;
    changed.row_mut(0).fill(0.);
    changed.row_mut(4).fill(0.);
    let rebuilt = lsh(changed.clone(), 3, 3, 19);
    assert_eq!(bytes(&deleted), bytes(&rebuilt));
    assert_eq!(bytes(&deleted.without_rows(&[0, 4, 0]).unwrap()), bytes(&deleted));
    assert_eq!(bytes(&original), saved);
    assert_eq!(deleted.len(), original.len());
    let selected = CandidateSelection::new(6, [0, 1, 4, 5]).unwrap();
    let neighbors = deleted.top_k_filtered(&array![1., 0.], 6, 8,
        SearchOptions { selection: Some(&selected), ..SearchOptions::default() }).unwrap();
    assert_eq!(neighbors.iter().map(|entry| entry.index).collect::<Vec<_>>(), [1]);
    let graph = deleted.pairwise_top_k(6, 8, None).unwrap();
    assert!(graph[0].is_empty() && graph[4].is_empty() && graph[5].is_empty());
    assert!(graph.iter().flatten().all(|entry| entry.index != 0 && entry.index != 4));
    drop(original);
    let from_old: Vec<_> = old_batches.flat_map(|batch| batch.unwrap().1).collect();
    same(&from_old, &expected_original);
    let revived = deleted.with_replaced(&[4], array![[1., 0.]]).unwrap();
    changed.row_mut(4).assign(&array![1., 0.]);
    assert_eq!(bytes(&revived), bytes(&lsh(changed, 3, 3, 19)));
    assert_eq!(revived.top_k(&array![1., 0.], 2, 8, None, None).unwrap()
        .iter().map(|entry| entry.index).collect::<Vec<_>>(), [1, 4]);
}

#[test]
fn delete_all_round_trip_refills_reuse_actual_planes_instead_of_changed_seed() {
    let old = Array2::from_shape_fn((5, 7), |(r, c)| ((r * 17 + c * 11) % 31) as f64 - 15.);
    let mut saved = bytes(&lsh(old, 3, 8, 7));
    set_seed(&mut saved, u64::MAX);
    let original = CosineLshIndex::read_from(saved.as_slice()).unwrap();
    let empty = original.without_rows(&[4, 1, 2, 0, 3]).unwrap();
    let empty_bytes = bytes(&empty);
    assert_eq!(version(&empty_bytes), (2, 1));
    assert_eq!(empty.pairwise_top_k(5, 3, None).unwrap(), vec![Vec::new(); 5]);
    assert!(empty.candidates(&array![1., 2., 3., 4., 5., 6., 7.], 3).unwrap().is_empty());
    let restored = CosineLshIndex::read_from(empty_bytes.as_slice()).unwrap();
    assert_eq!(bytes(&restored), empty_bytes);
    assert_eq!(bytes(&restored.without_rows(&[0, 3, 0]).unwrap()), empty_bytes);
    assert_eq!(bytes(&restored.with_appended(Array2::zeros((0, 7))).unwrap()), empty_bytes);
    let replacement = array![[1., 2., -1., 3., 0., 1., 2.], [-2., 1., 3., 1., -1., 0., 4.]];
    let changed = restored.with_replaced(&[3, 1], replacement.clone()).unwrap();
    let mut expected_rows = Array2::zeros((5, 7));
    expected_rows.row_mut(3).assign(&replacement.row(0));
    expected_rows.row_mut(1).assign(&replacement.row(1));
    let mut expected = bytes(&lsh(expected_rows, 3, 8, 7));
    set_seed(&mut expected, u64::MAX);
    assert_eq!(bytes(&changed), expected);
    assert_eq!(version(&expected), (1, 0));
    let extended = restored.with_appended(replacement.clone()).unwrap();
    let expected_rows = concatenate(Axis(0), &[Array2::zeros((5, 7)).view(), replacement.view()]).unwrap();
    let mut expected = bytes(&lsh(expected_rows, 3, 8, 7));
    set_seed(&mut expected, u64::MAX);
    assert_eq!(bytes(&extended), expected);
    let still_empty = restored.with_appended(Array2::zeros((2, 7))).unwrap();
    assert_eq!(version(&bytes(&still_empty)), (2, 1));
    let still_empty = CosineLshIndex::read_from(bytes(&still_empty).as_slice()).unwrap();
    let filled = still_empty.with_replaced(&[6, 0], replacement.clone()).unwrap();
    let mut expected_rows = Array2::zeros((7, 7));
    expected_rows.row_mut(6).assign(&replacement.row(0));
    expected_rows.row_mut(0).assign(&replacement.row(1));
    let mut expected = bytes(&lsh(expected_rows, 3, 8, 7));
    set_seed(&mut expected, u64::MAX);
    assert_eq!(bytes(&filled), expected);
    assert_eq!(bytes(&original), saved);
}

#[test]
fn zero_replacements_retain_planes_and_first_valid_replacement_sorts_global_ids() {
    let original = lsh(array![[1., 0.], [0., 1.], [1., 1.], [-1., 0.]], 3, 4, 7);
    let invalid = original.with_replaced(&[3, 1, 0, 2], Array2::zeros((4, 2))).unwrap();
    assert_eq!(version(&bytes(&invalid)), (2, 1));
    assert_eq!(bytes(&invalid), bytes(&original.without_rows(&[0, 1, 2, 3]).unwrap()));
    let pristine = lsh(Array2::zeros((5, 2)), 3, 4, 7);
    assert_eq!(version(&bytes(&pristine)), (1, 0));
    let replacements = array![[1., 0.], [1., 0.], [0., 1.]];
    let initialized = pristine.with_replaced_index(&[4, 1, 3], &prepared(replacements)).unwrap();
    let expected = lsh(array![[0., 0.], [1., 0.], [0., 0.], [0., 1.], [1., 0.]], 3, 4, 7);
    assert_eq!(bytes(&initialized), bytes(&expected));
    assert_eq!(initialized.top_k(&array![1., 0.], 2, 16, None, None).unwrap()
        .iter().map(|entry| entry.index).collect::<Vec<_>>(), [1, 4]);
}

#[test]
fn replacement_and_deletion_validation_is_complete_before_empty_shortcuts() {
    let original = lsh(array![[1., 2.], [2., 1.]], 2, 3, 0);
    let saved = bytes(&original);
    assert!(matches!(original.with_replaced(&[0], Array2::zeros((0, 2))),
        Err(CosineLshError::ReplacementCountMismatch { indices: 1, rows: 0 })));
    assert!(matches!(original.with_replaced(&[], Array2::zeros((1, 2))),
        Err(CosineLshError::ReplacementCountMismatch { indices: 0, rows: 1 })));
    assert!(matches!(original.with_replaced(&[0, 0], Array2::zeros((2, 2))),
        Err(CosineLshError::DuplicateReplacementIndex(0))));
    assert!(matches!(original.with_replaced_index(&[1, 1], &prepared(Array2::zeros((2, 2)))),
        Err(CosineLshError::DuplicateReplacementIndex(1))));
    for invalid in [2, usize::MAX] {
        assert!(matches!(original.with_replaced(&[invalid], array![[1., 2.]]),
            Err(CosineLshError::RowIndexOutOfBounds { .. })));
        assert!(matches!(original.with_replaced_index(&[invalid], &prepared(array![[1., 2.]])),
            Err(CosineLshError::RowIndexOutOfBounds { .. })));
        assert!(matches!(original.without_rows(&[0, 0, invalid]),
            Err(CosineLshError::RowIndexOutOfBounds { .. })));
    }
    assert!(matches!(original.with_replaced(&[], Array2::zeros((0, 3))),
        Err(CosineLshError::Search(SearchError::QueryDimensionMismatch { .. }))));
    assert!(original.with_replaced_index(&[], &prepared(Array2::zeros((0, 3)))).is_err());
    let other = SimilarityIndex::new(Array2::zeros((0, 2)), SimilarityMeasure::PearsonCorrelation);
    assert!(matches!(original.with_replaced_index(&[], &other),
        Err(CosineLshError::Search(SearchError::IndexMeasureMismatch { .. }))));
    assert_eq!(bytes(&original.with_replaced(&[], Array2::zeros((0, 2))).unwrap()), saved);
    assert_eq!(bytes(&original.with_replaced_index(&[], &prepared(Array2::zeros((0, 2)))).unwrap()), saved);
    assert_eq!(bytes(&original.without_rows(&[]).unwrap()), saved);
    assert_eq!(bytes(&original), saved);
    let empty = lsh(Array2::zeros((0, 2)), 2, 3, 0);
    assert!(matches!(empty.without_rows(&[0]), Err(CosineLshError::RowIndexOutOfBounds { .. })));
    assert_eq!(bytes(&empty.without_rows(&[]).unwrap()), bytes(&empty));
    let zero = lsh(Array2::zeros((3, 0)), 2, 64, 99);
    assert_eq!(bytes(&zero.with_replaced(&[2, 0], Array2::zeros((2, 0))).unwrap()), bytes(&zero));
    assert_eq!(bytes(&zero.without_rows(&[0, 2]).unwrap()), bytes(&zero));
}

#[test]
fn retained_plane_snapshots_reject_unknown_flags_missing_planes_and_corrupt_payloads() {
    let original = lsh(array![[1., 0.], [0., 1.], [-1., 1.]], 2, 3, 7);
    let saved = bytes(&original.without_rows(&[0, 1, 2]).unwrap());
    assert_eq!(version(&saved), (2, 1));
    for end in 0..saved.len() {
        assert!(CosineLshIndex::read_from(&saved[..end]).is_err(), "accepted truncation at {end}");
    }
    for (offset, replacement) in [
        (8, 3u32.to_le_bytes().to_vec()),
        (8, 1u32.to_le_bytes().to_vec()),
        (12, 0u32.to_le_bytes().to_vec()),
        (12, 2u32.to_le_bytes().to_vec()),
        (12, u32::MAX.to_le_bytes().to_vec()),
    ] {
        let mut corrupt = saved.clone();
        corrupt[offset..offset + replacement.len()].copy_from_slice(&replacement);
        fix_checksum(&mut corrupt);
        assert!(CosineLshIndex::read_from(corrupt.as_slice()).is_err());
    }
    let corpus_bytes = u64::from_le_bytes(saved[40..48].try_into().unwrap()) as usize;
    let planes = 48 + corpus_bytes;
    for coefficient in [f64::NAN, 2., 0.] {
        let mut corrupt = saved.clone();
        corrupt[planes..planes + 8].copy_from_slice(&coefficient.to_bits().to_le_bytes());
        fix_checksum(&mut corrupt);
        assert!(CosineLshIndex::read_from(corrupt.as_slice()).is_err());
    }
    let mut missing = bytes(&original);
    missing[8..12].copy_from_slice(&2u32.to_le_bytes());
    fix_checksum(&mut missing);
    assert_eq!(CosineLshIndex::read_from(missing.as_slice()).err().unwrap().kind(), io::ErrorKind::InvalidData);
    let mut zero_width = bytes(&lsh(Array2::zeros((2, 0)), 2, 3, 7));
    zero_width[8..12].copy_from_slice(&2u32.to_le_bytes());
    zero_width[12..16].copy_from_slice(&1u32.to_le_bytes());
    fix_checksum(&mut zero_width);
    assert!(CosineLshIndex::read_from(zero_width.as_slice()).is_err());
    let mut trailing = saved;
    trailing.push(0);
    assert!(CosineLshIndex::read_from(trailing.as_slice()).is_err());
}
