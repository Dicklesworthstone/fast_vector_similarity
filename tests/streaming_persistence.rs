use fast_vector_similarity::{
    CandidateSelection, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure,
    StreamingTopK, StreamingTopKMany,
};
use ndarray::{array, s, Array1, Array2};
use std::io::{self, Read};

fn corpus(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(row, column)| {
        ((column * column + column * (row + 3) + row * 11) % 31) as f64 - 15.0
    })
}

fn snapshot(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

fn assert_matches(actual: &[SimilarityMatch], expected: &[SimilarityMatch]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.index, expected.index);
        assert_eq!(actual.score.to_bits(), expected.score.to_bits());
    }
}

fn assert_many(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_matches(actual, expected);
    }
}

// Deliberately provides neither Seek nor a full requested read.
struct TinyReads<'a>(&'a [u8]);
impl Read for TinyReads<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let count = output.len().min(3);
        self.0.read(&mut output[..count])
    }
}

struct FailingReads<'a> {
    bytes: &'a [u8],
    until_error: usize,
}
impl Read for FailingReads<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if self.until_error == 0 {
            return Err(io::Error::new(io::ErrorKind::Other, "deliberate read failure"));
        }
        let count = output.len().min(self.until_error).min(17);
        let read = self.bytes.read(&mut output[..count])?;
        self.until_error -= read;
        Ok(read)
    }
}

fn fix_checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let checksum = bytes[..end].iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    bytes[end..].copy_from_slice(&checksum.to_le_bytes());
}

#[test]
fn saved_chunks_match_complete_corpus_for_every_metric_and_worker_count() {
    let candidates = corpus(10, 53).slice_move(s![..;-1, ..;-1]);
    let queries = corpus(3, 53);
    let prefix = candidates.slice(s![..2, ..]).to_owned();
    let middle = candidates.slice(s![2..8, ..]).to_owned();
    let suffix = candidates.slice(s![8.., ..]).to_owned();
    for workers in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
        pool.install(|| {
            for measure in SimilarityMeasure::ALL {
                let whole = SimilarityIndex::new(candidates.clone(), measure);
                let saved = snapshot(&SimilarityIndex::new(middle.clone(), measure));
                // The refactored full loader must still preserve exact saved bytes.
                assert_eq!(snapshot(&SimilarityIndex::read_from(TinyReads(&saved)).unwrap()), saved);
                for chunk_rows in [1, 4, usize::MAX] {
                    let mut single = StreamingTopK::new(queries.row(0).to_owned(), 5, measure, Some(42));
                    let mut many = StreamingTopKMany::new(queries.clone(), 5, measure, Some(42));
                    single.add_block(&prefix).unwrap();
                    many.add_block(&prefix).unwrap();
                    single.add_reader(TinyReads(&saved), chunk_rows).unwrap();
                    many.add_reader(TinyReads(&saved), chunk_rows).unwrap();
                    single.add_block(&suffix).unwrap();
                    many.add_block(&suffix).unwrap();
                    assert_eq!((single.rows_seen(), many.rows_seen()), (10, 10));
                    assert_matches(single.matches(), &whole.top_k(&queries.row(0).to_owned(), 5, Some(42)));
                    assert_many(many.matches(), &whole.top_k_many(&queries, 5, Some(42)));
                }
            }
        });
    }
}

#[test]
fn sampled_metrics_keep_global_streams_above_the_sampling_limit() {
    let candidates = corpus(7, 1207);
    let queries = corpus(2, 1207).slice_move(s![.., ..;-1]);
    let prefix = candidates.slice(s![..2, ..]).to_owned();
    let middle = candidates.slice(s![2.., ..]).to_owned();
    for measure in [
        SimilarityMeasure::ApproximateDistanceCorrelation,
        SimilarityMeasure::JensenShannonDependencyMeasure,
    ] {
        let saved = snapshot(&SimilarityIndex::new(middle.clone(), measure));
        let whole = SimilarityIndex::new(candidates.clone(), measure);
        for seed in [0, u64::MAX] {
            for chunk_rows in [1, 3] {
                let mut single = StreamingTopK::new(queries.row(0).to_owned(), 20, measure, Some(seed));
                let mut many = StreamingTopKMany::new(queries.clone(), 20, measure, Some(seed));
                single.add_block(&prefix).unwrap();
                many.add_block(&prefix).unwrap();
                single.add_reader(saved.as_slice(), chunk_rows).unwrap();
                many.add_reader(saved.as_slice(), chunk_rows).unwrap();
                assert_matches(single.matches(), &whole.top_k(&queries.row(0).to_owned(), 20, Some(seed)));
                assert_many(many.matches(), &whole.top_k_many(&queries, 20, Some(seed)));
            }
        }
    }
}

#[test]
fn whole_snapshot_filters_and_global_query_exclusions_do_not_depend_on_chunks() {
    let candidates = corpus(11, 29);
    let prefix = candidates.slice(s![..2, ..]).to_owned();
    let middle = candidates.slice(s![2..10, ..]).to_owned();
    let suffix = candidates.slice(s![10.., ..]).to_owned();
    let queries = Array2::from_shape_fn((3, 29), |(row, col)| {
        candidates[[[2, 9, 0][row], col]]
    });
    let selection = CandidateSelection::new(8, [7, 0, 3, 4, 7, 6]).unwrap();
    let options = SearchOptions {
        selection: Some(&selection), exclude_index: Some(4), min_score: Some(-0.15),
    };
    let exclusions = [Some(2), Some(9), Some(usize::MAX)];
    for measure in SimilarityMeasure::ALL {
        let prepared = SimilarityIndex::new(middle.clone(), measure);
        let saved = snapshot(&prepared);
        let mut expected_single = StreamingTopK::new(queries.row(0).to_owned(), 4, measure, Some(15));
        let mut expected_many = StreamingTopKMany::new(queries.clone(), 4, measure, Some(15));
        expected_single.add_block(&prefix).unwrap();
        expected_many.add_block(&prefix).unwrap();
        expected_single.add_index_filtered(&prepared, options).unwrap();
        expected_many.add_index_filtered(&prepared, options, Some(&exclusions)).unwrap();
        expected_single.add_block(&suffix).unwrap();
        expected_many.add_block(&suffix).unwrap();
        for chunk_rows in [1, 2, 5, usize::MAX] {
            let mut single = StreamingTopK::new(queries.row(0).to_owned(), 4, measure, Some(15));
            let mut many = StreamingTopKMany::new(queries.clone(), 4, measure, Some(15));
            single.add_block(&prefix).unwrap();
            many.add_block(&prefix).unwrap();
            single.add_reader_filtered(saved.as_slice(), chunk_rows, options).unwrap();
            many.add_reader_filtered(saved.as_slice(), chunk_rows, options, Some(&exclusions)).unwrap();
            single.add_block(&suffix).unwrap();
            many.add_block(&suffix).unwrap();
            assert_eq!((single.rows_seen(), many.rows_seen()), (11, 11));
            assert_matches(single.matches(), expected_single.matches());
            assert_many(many.matches(), expected_many.matches());
        }
    }
}

#[test]
fn late_read_corruption_and_semantic_failures_leave_all_results_unchanged() {
    let queries = corpus(2, 7);
    let prefix = corpus(2, 7).slice_move(s![..;-1, ..]);
    for measure in [
        SimilarityMeasure::KendallTau,
        SimilarityMeasure::CosineSimilarity,
        SimilarityMeasure::SpearmanRho,
        SimilarityMeasure::NormalizedMutualInformation,
    ] {
        let saved = snapshot(&SimilarityIndex::new(corpus(5, 7), measure));
        let mut corruptions = vec![saved[..saved.len() - 1].to_vec(), saved[..saved.len() / 2].to_vec()];
        let mut checksum = saved.clone();
        *checksum.last_mut().unwrap() ^= 1;
        corruptions.push(checksum);
        let mut trailing = saved.clone();
        trailing.push(0);
        corruptions.push(trailing);
        if matches!(measure, SimilarityMeasure::CosineSimilarity | SimilarityMeasure::SpearmanRho) {
            let mut invalid_norm = saved.clone();
            let last_row = 40 + 4 * (8 + 7 * 8);
            invalid_norm[last_row..last_row + 8].copy_from_slice(&(-1.0_f64).to_le_bytes());
            fix_checksum(&mut invalid_norm);
            corruptions.push(invalid_norm);
        } else if measure == SimilarityMeasure::NormalizedMutualInformation {
            let mut invalid_label = saved.clone();
            let last_row = 40 + 4 * (1 + 7 + 21 * 8);
            invalid_label[last_row + 1] = 20;
            fix_checksum(&mut invalid_label);
            corruptions.push(invalid_label);
        }
        let mut single = StreamingTopK::new(queries.row(0).to_owned(), 3, measure, Some(9));
        let mut many = StreamingTopKMany::new(queries.clone(), 3, measure, Some(9));
        single.add_block(&prefix).unwrap();
        many.add_block(&prefix).unwrap();
        let single_before = single.matches().to_vec();
        let many_before = many.matches().to_vec();
        for bad in corruptions {
            assert!(single.add_reader(TinyReads(&bad), 1).is_err());
            assert!(many.add_reader(TinyReads(&bad), 1).is_err());
            assert_eq!((single.rows_seen(), many.rows_seen()), (2, 2));
            assert_matches(single.matches(), &single_before);
            assert_many(many.matches(), &many_before);
        }
        assert_eq!(
            single.add_reader(FailingReads { bytes: &saved, until_error: saved.len() - 10 }, 1)
                .unwrap_err().kind(),
            io::ErrorKind::Other,
        );
        assert_eq!(
            many.add_reader(FailingReads { bytes: &saved, until_error: saved.len() - 10 }, 1)
                .unwrap_err().kind(),
            io::ErrorKind::Other,
        );
        assert_eq!((single.rows_seen(), many.rows_seen()), (2, 2));
        assert_matches(single.matches(), &single_before);
        assert_many(many.matches(), &many_before);
        single.add_reader(saved.as_slice(), 2).unwrap();
        many.add_reader(saved.as_slice(), 2).unwrap();
        assert_eq!((single.rows_seen(), many.rows_seen()), (7, 7));
    }
}

#[test]
fn all_input_and_payload_validation_remains_active_when_no_scores_are_needed() {
    let measure = SimilarityMeasure::CosineSimilarity;
    let saved = snapshot(&SimilarityIndex::new(corpus(5, 3), measure));
    let mut damaged = saved.clone();
    *damaged.last_mut().unwrap() ^= 1;
    for (query, k) in [(array![1.0, 2.0, 3.0], 0), (Array1::zeros(3), 5)] {
        let mut single = StreamingTopK::new(query, k, measure, Some(0));
        assert!(single.add_reader(damaged.as_slice(), 1).is_err());
        assert_eq!(single.rows_seen(), 0);
        assert_eq!(single.add_reader(saved.as_slice(), 0).unwrap_err().kind(), io::ErrorKind::InvalidInput);
        let wrong_selection = CandidateSelection::new(6, [1]).unwrap();
        for options in [
            SearchOptions { selection: Some(&wrong_selection), ..SearchOptions::default() },
            SearchOptions { exclude_index: Some(5), ..SearchOptions::default() },
            SearchOptions { min_score: Some(f64::NAN), ..SearchOptions::default() },
        ] {
            assert_eq!(single.add_reader_filtered(saved.as_slice(), 1, options).unwrap_err().kind(),
                       io::ErrorKind::InvalidInput);
        }
        single.add_reader(saved.as_slice(), 1).unwrap();
        assert_eq!(single.rows_seen(), 5);
        assert!(single.matches().is_empty());
    }
    for (queries, k) in [(Array2::zeros((0, 3)), 5), (Array2::zeros((2, 3)), 5), (corpus(2, 3), 0)] {
        let mut many = StreamingTopKMany::new(queries, k, measure, Some(0));
        assert!(many.add_reader(damaged.as_slice(), 1).is_err());
        assert_eq!(many.rows_seen(), 0);
        assert_eq!(many.add_reader(saved.as_slice(), 0).unwrap_err().kind(), io::ErrorKind::InvalidInput);
        let wrong_count = vec![None; many.len() + 1];
        assert_eq!(many.add_reader_filtered(saved.as_slice(), 1, SearchOptions::default(), Some(&wrong_count))
                   .unwrap_err().kind(), io::ErrorKind::InvalidInput);
        many.add_reader(saved.as_slice(), 1).unwrap();
        assert_eq!(many.rows_seen(), 5);
        assert!(many.matches().iter().all(Vec::is_empty));
    }
    let mut wrong_dimensions = StreamingTopK::new(array![1.0, 2.0], 0, measure, None);
    assert_eq!(wrong_dimensions.add_reader(saved.as_slice(), 1).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    let mut wrong_measure = StreamingTopKMany::new(Array2::zeros((0, 3)), 0, SimilarityMeasure::KendallTau, None);
    assert_eq!(wrong_measure.add_reader(saved.as_slice(), 1).unwrap_err().kind(), io::ErrorKind::InvalidInput);
}

fn raw_empty_snapshot(rows: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"FVSIDX\0\0");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&[2, 0, 0, 0]); // Kendall tau, unprepared coordinates.
    bytes.extend_from_slice(&(rows as u64).to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes()); // zero coordinates per row
    bytes.extend_from_slice(&0u64.to_le_bytes()); // no payload
    bytes.extend_from_slice(&0u64.to_le_bytes());
    fix_checksum(&mut bytes);
    bytes
}

#[test]
fn enormous_empty_shapes_do_not_allocate_or_loop_from_headers_and_overflow_is_atomic() {
    let rows = isize::MAX as usize;
    let saved = raw_empty_snapshot(rows);
    let mut single = StreamingTopK::new(Array1::zeros(0), 5, SimilarityMeasure::KendallTau, Some(1));
    let mut many = StreamingTopKMany::new(Array2::zeros((0, 0)), 5, SimilarityMeasure::KendallTau, Some(1));
    for _ in 0..2 {
        single.add_reader(saved.as_slice(), 1).unwrap();
        many.add_reader(saved.as_slice(), 1).unwrap();
    }
    assert_eq!((single.rows_seen(), many.rows_seen()), (usize::MAX - 1, usize::MAX - 1));
    let overflow = raw_empty_snapshot(2);
    assert_eq!(single.add_reader(overflow.as_slice(), 1).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(many.add_reader(overflow.as_slice(), 1).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    assert_eq!((single.rows_seen(), many.rows_seen()), (usize::MAX - 1, usize::MAX - 1));
    assert!(single.matches().is_empty());
    assert!(many.matches().is_empty());

    // A missing enormous nonempty body must fail on its first read, before
    // allocating from either the declared coordinate dimension or chunk size.
    let dimensions = isize::MAX as usize / 16;
    let mut absent_body = raw_empty_snapshot(1);
    absent_body.truncate(40);
    absent_body[24..32].copy_from_slice(&(dimensions as u64).to_le_bytes());
    absent_body[32..40].copy_from_slice(&((dimensions as u64) * 8).to_le_bytes());
    let queries = Array2::from_shape_vec((0, dimensions), Vec::new()).unwrap();
    let mut many = StreamingTopKMany::new(queries, 0, SimilarityMeasure::KendallTau, None);
    assert_eq!(many.add_reader(absent_body.as_slice(), usize::MAX).unwrap_err().kind(),
               io::ErrorKind::UnexpectedEof);
    assert_eq!(many.rows_seen(), 0);
}

#[test]
fn empty_snapshots_zero_coordinate_rows_and_single_query_batches_keep_shapes() {
    for measure in SimilarityMeasure::ALL {
        for (rows, dimensions) in [(0, 0), (0, 7), (5, 0), (3, 1)] {
            let candidates = Array2::zeros((rows, dimensions));
            let index = SimilarityIndex::new(candidates, measure);
            let saved = snapshot(&index);
            let query = Array1::zeros(dimensions);
            let mut single = StreamingTopK::new(query.clone(), 20, measure, Some(7));
            let mut many = StreamingTopKMany::new(
                Array2::from_shape_vec((1, dimensions), query.to_vec()).unwrap(),
                20, measure, Some(7),
            );
            single.add_reader(saved.as_slice(), 1).unwrap();
            many.add_reader(saved.as_slice(), 1).unwrap();
            let expected = index.top_k(&query, 20, Some(7));
            assert_matches(single.matches(), &expected);
            assert_many(many.matches(), &[expected]);
            assert_eq!((single.rows_seen(), many.rows_seen()), (rows, rows));
        }
    }
}

