//! Lifecycle operations retain prepared state, original IDs and seeded scores.

use fast_vector_similarity::{
    CandidateSelection, CosineIndex, CosineLshIndex, IndexEditError, SearchError,
    SearchOptions, SimilarityIndex, SimilarityMeasure, StreamingTopK,
};
use ndarray::{array, concatenate, s, Array1, Array2, Axis, ShapeBuilder};

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        ((r * 13 + c * c + r * c * 7) % 47) as f64 - 23.0
    })
}

fn bytes(index: &SimilarityIndex) -> Vec<u8> {
    let mut output = Vec::new();
    index.write_to(&mut output).unwrap();
    output
}

fn restored(index: &SimilarityIndex) -> SimilarityIndex {
    SimilarityIndex::read_from(bytes(index).as_slice()).unwrap()
}

fn same_scores(actual: impl IntoIterator<Item = f64>, expected: impl IntoIterator<Item = f64>) {
    let actual: Vec<_> = actual.into_iter().map(f64::to_bits).collect();
    let expected: Vec<_> = expected.into_iter().map(f64::to_bits).collect();
    assert_eq!(actual, expected);
}

fn same_index(actual: &SimilarityIndex, expected: &SimilarityIndex, queries: &Array2<f64>) {
    assert_eq!(bytes(actual), bytes(expected));
    let selected = CandidateSelection::new(actual.len(), [0, actual.len() - 1]).unwrap();
    let options = SearchOptions { selection: Some(&selected), min_score: Some(-0.5), exclude_index: Some(0) };
    same_scores(actual.scores_many(queries, Some(37)).iter().copied(),
                expected.scores_many(queries, Some(37)).iter().copied());
    assert_eq!(actual.top_k_many_filtered(queries, 7, Some(37), options, None).unwrap(),
               expected.top_k_many_filtered(queries, 7, Some(37), options, None).unwrap());
    let prepared_queries = SimilarityIndex::new(queries.clone(), actual.measure());
    same_scores(actual.scores_index(&prepared_queries, Some(37)).unwrap().iter().copied(),
                expected.scores_index(&prepared_queries, Some(37)).unwrap().iter().copied());
    assert_eq!(actual.top_k_index(&prepared_queries, 7, Some(37)).unwrap(),
               expected.top_k_index(&prepared_queries, 7, Some(37)).unwrap());
    assert_eq!(bytes(&restored(actual)), bytes(actual));
}

#[test]
fn all_measures_append_and_replace_match_full_rebuild_without_changing_old_generations() {
    let mut old_rows = fixture(7, 9);
    old_rows.row_mut(0).fill(0.0);
    old_rows.row_mut(1).fill(3.0);
    old_rows[(4, 2)] = f64::from_bits(0x7ff8_0000_0000_0123);
    let new_rows = fixture(3, 9).slice_move(s![..;-1, ..;-1]);
    let combined = concatenate(Axis(0), &[old_rows.view(), new_rows.view()]).unwrap();
    let ids = [6, 1, 4];
    let mut replaced = old_rows.clone();
    for (source, &target) in ids.iter().enumerate() { replaced.row_mut(target).assign(&new_rows.row(source)); }
    let queries = fixture(2, 9);

    for measure in SimilarityMeasure::ALL {
        let original = SimilarityIndex::new(old_rows.clone(), measure);
        let clone = original.clone();
        let before = bytes(&original);
        let incoming = restored(&SimilarityIndex::new(new_rows.clone(), measure));
        let appended = SimilarityIndex::new(combined.clone(), measure);
        same_index(&original.with_appended(new_rows.clone()).unwrap(), &appended, &queries);
        same_index(&original.with_appended_index(&incoming).unwrap(), &appended, &queries);
        let replacement = SimilarityIndex::new(replaced.clone(), measure);
        same_index(&original.with_replaced(&ids, new_rows.clone()).unwrap(), &replacement, &queries);
        same_index(&original.with_replaced_index(&ids, &incoming).unwrap(), &replacement, &queries);
        assert_eq!(bytes(&original), before);
        assert_eq!(bytes(&clone), before);

        let empty = SimilarityIndex::new(Array2::zeros((0, 9)), measure);
        assert_eq!(bytes(&empty.with_appended_index(&original).unwrap()), before);
        assert_eq!(bytes(&original.with_appended_index(&empty).unwrap()), before);
        assert_eq!(bytes(&original.with_replaced_index(&[], &empty).unwrap()), before);
        assert_eq!(bytes(&original.without_rows(&[]).unwrap()), before);
    }
}

#[test]
fn removed_slots_stay_undefined_in_both_roles_and_revive_for_every_representation() {
    // Dimensions below five exercise Hoeffding's absent validity vector;
    // zero dimensions exercise representations with no coordinate payload.
    for dimensions in [0, 1, 4, 9] {
        let rows = fixture(5, dimensions);
        for measure in SimilarityMeasure::ALL {
            let original = SimilarityIndex::new(rows.clone(), measure);
            let before = bytes(&original);
            let mut raw_removed = rows.clone();
            for row in [1, 3] { raw_removed.row_mut(row).fill(f64::NAN); }
            let expected = SimilarityIndex::new(raw_removed, measure);
            let deleted = original.without_rows(&[3, 1, 3]).unwrap();
            assert_eq!(bytes(&deleted), bytes(&expected));
            assert_eq!((deleted.len(), deleted.dimensions(), deleted.measure()), (5, dimensions, measure));
            assert_eq!(bytes(&deleted.without_rows(&[1, 3]).unwrap()), bytes(&deleted));
            let restored = restored(&deleted);
            assert_eq!(bytes(&restored), bytes(&deleted));
            let query = rows.row(0).to_owned();
            let scores = restored.scores(&query, Some(19));
            assert!(scores[1].is_nan() && scores[3].is_nan());
            assert!(restored.top_k(&query, 10, Some(19)).iter().all(|entry| entry.index != 1 && entry.index != 3));
            let query_scores = original.scores_index(&restored, Some(19)).unwrap();
            assert!(query_scores.row(1).iter().all(|score| score.is_nan()));
            assert!(query_scores.row(3).iter().all(|score| score.is_nan()));
            let graph = restored.pairwise_top_k(5, Some(19), None).unwrap();
            assert!(graph[1].is_empty() && graph[3].is_empty());
            assert!(graph.iter().flatten().all(|entry| entry.index != 1 && entry.index != 3));
            let refill = Array2::from_shape_fn((2, dimensions), |(r, c)| rows[([3, 1][r], c)]);
            let revived = restored.with_replaced_index(&[3, 1], &SimilarityIndex::new(refill, measure)).unwrap();
            assert_eq!(bytes(&revived), before);
            assert_eq!(bytes(&original), before);
        }
    }
}

fn records(index: &SimilarityIndex) -> Vec<Vec<u8>> {
    let saved = bytes(index);
    let dimensions = index.dimensions();
    let mut position = 40; // Stable prepared-index header, excluding checksum.
    (0..index.len()).map(|_| {
        let width = match index.measure() {
            SimilarityMeasure::CosineSimilarity | SimilarityMeasure::PearsonCorrelation
            | SimilarityMeasure::SpearmanRho => 8 + dimensions * 8,
            SimilarityMeasure::HoeffdingD => if dimensions == 0 { 0 } else { 1 + dimensions * 8 },
            SimilarityMeasure::NormalizedMutualInformation | SimilarityMeasure::JensenShannonDependencyMeasure => {
                if saved[position] == 0 { 1 } else { 1 + dimensions + 21 * 8 }
            },
            _ => dimensions * 8,
        };
        let record = saved[position..position + width].to_vec();
        position += width;
        record
    }).collect()
}

fn with_adjusted_histogram_entropy(index: SimilarityIndex) -> SimilarityIndex {
    let mut saved = bytes(&index);
    let entropy = 40 + 1 + index.dimensions() + 20 * 8;
    let bits = u64::from_le_bytes(saved[entropy..entropy + 8].try_into().unwrap());
    saved[entropy..entropy + 8].copy_from_slice(&(bits + 1).to_le_bytes());
    let end = saved.len() - 8;
    let hash = saved[..end].iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    saved[end..].copy_from_slice(&hash.to_le_bytes());
    // Loading deliberately accepts this one-ulp cached entropy variation.
    // Lifecycle operations must preserve it, rather than recompute marginals.
    SimilarityIndex::read_from(saved.as_slice()).unwrap()
}

#[test]
fn exact_saved_row_records_and_strided_prepared_inputs_are_preserved() {
    let rows = fixture(6, 12).slice_move(s![..;-1, ..;2]);
    let incoming = Array2::from_shape_fn((3, 6).f(), |(r, c)| {
        if r == 2 && c == 1 { f64::from_bits(0x7ff8_0000_0000_0456) }
        else { ((r * 11 + c * 7) % 19) as f64 - 7.0 }
    }).slice_move(s![..;-1, ..;-1]);
    for measure in SimilarityMeasure::ALL {
        let mut original = SimilarityIndex::new(rows.clone(), measure);
        let mut extra = SimilarityIndex::new(incoming.clone(), measure);
        if matches!(measure, SimilarityMeasure::NormalizedMutualInformation | SimilarityMeasure::JensenShannonDependencyMeasure) {
            original = with_adjusted_histogram_entropy(original);
            // Its first row is invalid; modify the last prepared row via a
            // separate finite corpus so both source generations carry state.
            extra = with_adjusted_histogram_entropy(SimilarityIndex::new(incoming.slice(s![..;-1, ..]).to_owned(), measure));
        }
        let old_records = records(&original);
        let incoming_records = records(&extra);
        let appended = original.with_appended_index(&extra).unwrap();
        let mut expected = old_records.clone();
        expected.extend(incoming_records.iter().cloned());
        assert_eq!(records(&appended), expected);
        let ids = [4, 0, 2];
        let replaced = original.with_replaced_index(&ids, &extra).unwrap();
        let mut expected = old_records.clone();
        for (source, &target) in ids.iter().enumerate() { expected[target] = incoming_records[source].clone(); }
        assert_eq!(records(&replaced), expected);
        let deleted = original.without_rows(&[1, 3]).unwrap();
        for row in [0, 2, 4, 5] { assert_eq!(records(&deleted)[row], old_records[row]); }
        for edited in [appended, replaced, deleted] { assert_eq!(bytes(&restored(&edited)), bytes(&edited)); }
        assert_eq!(records(&original), old_records);
    }
}

#[test]
fn seeded_appended_ids_and_replacements_match_rebuild_and_streaming_above_sample_cap() {
    const DIMENSIONS: usize = 1037;
    let mut rows = Array2::from_shape_fn((6, DIMENSIONS), |(r, c)| {
        ((c * (r + 3) + c * c + r * 17) % 53) as f64 + (c as f64 * 0.013).sin()
    });
    let query = Array1::from_shape_fn(DIMENSIONS, |c| ((c * 17 + c / 13) % 47) as f64);
    // A dependent marginal keeps JSD above its zero clamp, so distinct
    // seeded shuffles exercise stored global row streams as intended.
    rows.row_mut(0).assign(&query);
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let first = SimilarityIndex::new(rows.slice(s![..2, ..]).to_owned(), measure);
        let second = SimilarityIndex::new(rows.slice(s![2.., ..]).to_owned(), measure);
        let appended = first.with_appended_index(&second).unwrap();
        let rebuilt = SimilarityIndex::new(rows.clone(), measure);
        let replaced = appended.with_replaced(&[5, 1], rows.select(Axis(0), &[1, 5])).unwrap();
        let mut updated = rows.clone();
        updated.row_mut(5).assign(&rows.row(1));
        updated.row_mut(1).assign(&rows.row(5));
        let expected = SimilarityIndex::new(updated, measure);
        let mut seed_scores = Vec::new();
        for seed in [7, 23] {
            let scores = appended.scores(&query, Some(seed));
            same_scores(scores.clone(), rebuilt.scores(&query, Some(seed)));
            same_scores(replaced.scores(&query, Some(seed)), expected.scores(&query, Some(seed)));
            same_scores(scores[..2].iter().copied(), first.scores(&query, Some(seed)));
            let mut stream = StreamingTopK::new(query.clone(), 6, measure, Some(seed));
            stream.add_index(&first).unwrap();
            stream.add_index(&second).unwrap();
            assert_eq!(stream.matches(), appended.top_k(&query, 6, Some(seed)).as_slice());
            seed_scores.push(scores);
        }
        assert!(seed_scores[0].iter().zip(&seed_scores[1]).any(|(a, b)| a.to_bits() != b.to_bits()),
                "fixture must exercise random candidate streams for {measure}");
    }
}

#[test]
fn old_pairwise_iterators_and_aligned_angular_reranking_use_their_own_generation() {
    let rows = fixture(6, 9);
    let incoming = fixture(2, 9).slice_move(s![..;-1, ..;-1]);
    let lookup = CosineLshIndex::from_index(&SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity), 2, 3, 7).unwrap();
    let lookup = lookup.with_appended(incoming.clone()).unwrap()
        .with_replaced(&[1, 6], incoming.clone()).unwrap().without_rows(&[2, 5]).unwrap();
    let query = rows.row(4).to_owned();
    let pools: Vec<_> = [1, 3].into_iter().map(|workers| rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap()).collect();
    for measure in SimilarityMeasure::ALL {
        let original = SimilarityIndex::new(rows.clone(), measure);
        let expected_old = original.pairwise_similarity_condensed(Some(13));
        let old_chunks = original.pairwise_similarity_chunks(Some(13), 4).unwrap();
        let edited = original.with_appended(incoming.clone()).unwrap()
            .with_replaced(&[1, 6], incoming.clone()).unwrap().without_rows(&[2, 5]).unwrap();
        drop(original);
        same_scores(old_chunks.flat_map(|(_, values)| values), expected_old);
        let selection = lookup.candidates(&query, 8).unwrap();
        let expected = edited.top_k_filtered(&query, 8, Some(13), SearchOptions {
            selection: Some(&selection), ..SearchOptions::default()
        }).unwrap();
        for pool in &pools {
            pool.install(|| assert_eq!(lookup.top_k_reranked(&query, &edited, 8, 8, Some(13), None, None).unwrap(), expected));
        }
    }
}

#[test]
fn schema_count_duplicates_bounds_and_zero_work_are_validated() {
    for measure in SimilarityMeasure::ALL {
        let original = SimilarityIndex::new(fixture(3, 6), measure);
        let before = bytes(&original);
        let empty = SimilarityIndex::new(Array2::zeros((0, 6)), measure);
        let wrong_dimensions = SimilarityIndex::new(Array2::zeros((0, 7)), measure);
        let other_measure = if measure == SimilarityMeasure::CosineSimilarity { SimilarityMeasure::SpearmanRho }
                            else { SimilarityMeasure::CosineSimilarity };
        let wrong_measure = SimilarityIndex::new(Array2::zeros((0, 6)), other_measure);
        assert!(matches!(original.with_appended(Array2::zeros((0, 7))), Err(IndexEditError::Search(SearchError::QueryDimensionMismatch { .. }))));
        assert!(original.with_appended_index(&wrong_dimensions).is_err());
        assert!(original.with_replaced_index(&[], &wrong_dimensions).is_err());
        assert!(matches!(original.with_appended_index(&wrong_measure), Err(IndexEditError::Search(SearchError::IndexMeasureMismatch { .. }))));
        assert!(original.with_replaced_index(&[], &wrong_measure).is_err());
        assert!(original.with_replaced(&[], Array2::zeros((0, 7))).is_err());
        assert!(matches!(original.with_replaced(&[0], Array2::zeros((0, 6))), Err(IndexEditError::ReplacementCountMismatch { .. })));
        assert!(matches!(original.with_replaced_index(&[0], &empty), Err(IndexEditError::ReplacementCountMismatch { .. })));
        assert!(matches!(original.with_replaced(&[1, 1], fixture(2, 6)), Err(IndexEditError::DuplicateReplacementIndex(1))));
        assert!(matches!(original.with_replaced_index(&[1, 1], &SimilarityIndex::new(fixture(2, 6), measure)), Err(IndexEditError::DuplicateReplacementIndex(1))));
        assert!(matches!(original.with_replaced(&[3], fixture(1, 6)), Err(IndexEditError::Search(SearchError::CandidateIndexOutOfBounds { index: 3, corpus_len: 3 }))));
        assert!(matches!(original.without_rows(&[0, 3]), Err(IndexEditError::Search(SearchError::CandidateIndexOutOfBounds { index: 3, corpus_len: 3 }))));
        assert!(empty.without_rows(&[0]).is_err());
        assert_eq!(bytes(&original), before);
        assert_eq!(bytes(&original.with_replaced(&[], Array2::zeros((0, 6))).unwrap()), before);
    }
}

#[test]
fn zero_width_logical_capacity_is_checked_without_walking_or_allocating_all_rows() {
    let rows = isize::MAX as usize;
    for measure in [SimilarityMeasure::KendallTau, SimilarityMeasure::DistanceCorrelation,
                    SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::HoeffdingD] {
        // These representations need no per-row metadata for zero dimensions.
        let original = SimilarityIndex::new(Array2::from_shape_vec((rows, 0), vec![]).unwrap(), measure);
        let incoming = SimilarityIndex::new(Array2::zeros((1, 0)), measure);
        assert!(matches!(original.with_appended_index(&incoming), Err(IndexEditError::Capacity)));
        assert!(matches!(original.with_appended(Array2::zeros((1, 0))), Err(IndexEditError::Capacity)));
        let deleted = original.without_rows(&[rows - 1, 0]).unwrap();
        let replaced = deleted.with_replaced_index(&[rows - 1], &incoming).unwrap();
        assert_eq!((replaced.len(), replaced.dimensions()), (rows, 0));
        assert_eq!(bytes(&replaced), bytes(&original));
        assert_eq!(bytes(&restored(&replaced)), bytes(&original));
    }
}

#[test]
fn cosine_convenience_forwards_all_five_operations_with_same_validation() {
    let old = array![[1., 0.], [0., 1.], [2., -1.]];
    let incoming = array![[0., -1.], [-2., 1.]];
    let cosine = CosineIndex::from_owned(old.clone());
    let generic = SimilarityIndex::new(old, SimilarityMeasure::CosineSimilarity);
    let extra = SimilarityIndex::new(incoming.clone(), SimilarityMeasure::CosineSimilarity);
    assert_eq!(bytes(cosine.with_appended(incoming.clone()).unwrap().as_ref()), bytes(&generic.with_appended(incoming.clone()).unwrap()));
    assert_eq!(bytes(cosine.with_appended_index(&extra).unwrap().as_ref()), bytes(&generic.with_appended_index(&extra).unwrap()));
    assert_eq!(bytes(cosine.with_replaced(&[2, 0], incoming).unwrap().as_ref()), bytes(&generic.with_replaced_index(&[2, 0], &extra).unwrap()));
    assert_eq!(bytes(cosine.with_replaced_index(&[2, 0], &extra).unwrap().as_ref()), bytes(&generic.with_replaced_index(&[2, 0], &extra).unwrap()));
    assert_eq!(bytes(cosine.without_rows(&[1, 1]).unwrap().as_ref()), bytes(&generic.without_rows(&[1]).unwrap()));
    let wrong = SimilarityIndex::new(Array2::zeros((0, 2)), SimilarityMeasure::PearsonCorrelation);
    assert!(cosine.with_appended_index(&wrong).is_err());
    assert!(cosine.with_replaced_index(&[], &wrong).is_err());
    assert!(cosine.without_rows(&[3]).is_err());
}
