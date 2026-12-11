use fast_vector_similarity::{
    k_medoids_clara_file, k_medoids_file, k_medoids_pam_file, MedoidModel, MedoidPrediction,
    SimilarityIndex, SimilarityMeasure,
};
use ndarray::{array, s, Array2};
use std::{fs, io::ErrorKind, path::PathBuf};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("fvs-medoid-model-{}", rand::random::<u64>()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        ((c * c + (r + 5) * c + r * 29 + c / (r + 1)) % 157) as f64
    })
}

fn oracle(
    matrix: &Array2<f64>,
    medoids: &[usize],
    rows: std::ops::Range<usize>,
) -> MedoidPrediction {
    let mut labels = Vec::new();
    let mut distances = Vec::new();
    for row in rows {
        let slot = medoids
            .iter()
            .position(|&medoid| medoid == row)
            .unwrap_or_else(|| {
                (0..medoids.len())
                    .min_by(|&a, &b| {
                        matrix[(row, medoids[a])]
                            .total_cmp(&matrix[(row, medoids[b])])
                            .then(medoids[a].cmp(&medoids[b]))
                    })
                    .unwrap()
            });
        labels.push(slot);
        distances.push(matrix[(row, medoids[slot])]);
    }
    MedoidPrediction {
        labels,
        inertia: distances.iter().sum(),
        distances,
    }
}

fn assert_prediction(actual: &MedoidPrediction, expected: &MedoidPrediction) {
    assert_eq!(actual.labels, expected.labels);
    assert_eq!(
        actual
            .distances
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        expected
            .distances
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(actual.inertia.to_bits(), expected.inertia.to_bits());
}

#[test]
fn all_metrics_preserve_original_ids_in_training_new_rows_and_file_batches() {
    let dir = Directory::new();
    let train_path = dir.path("train.fvs");
    let query_path = dir.path("queries.fvs");
    let medoids = [6, 1, 4];
    for metric in SimilarityMeasure::ALL {
        let dimensions = if metric == SimilarityMeasure::ApproximateDistanceCorrelation {
            1027
        } else {
            47
        };
        let raw = fixture(10, dimensions);
        let train = SimilarityIndex::new(raw.slice(s![..7, ..]).to_owned(), metric);
        let queries = SimilarityIndex::new(raw.slice(s![7.., ..]).to_owned(), metric);
        let full = train.with_appended_index(&queries).unwrap();
        train.save(&train_path).unwrap();
        queries.save(&query_path).unwrap();
        let seed = 713;
        let distances = full.pairwise_distances(Some(seed));
        assert!(distances.iter().all(|x| x.is_finite()), "{metric:?}");
        let expected_train = oracle(&distances, &medoids, 0..7);
        let expected_new = oracle(&distances, &medoids, 7..10);
        for block_rows in [1, 3, 20] {
            let model =
                MedoidModel::from_file(&train_path, &medoids, Some(seed), block_rows).unwrap();
            assert_eq!(model.medoids(), medoids);
            assert_eq!(model.training_rows(), 7);
            assert_eq!(model.dimensions(), dimensions);
            assert_eq!(model.measure(), metric);
            assert_eq!(model.seed(), seed);
            assert_prediction(
                &model.predict_index(&train, Some(0)).unwrap(),
                &expected_train,
            );
            assert_prediction(&model.predict_index(&queries, None).unwrap(), &expected_new);
            assert_prediction(
                &model
                    .predict(raw.slice(s![7.., ..]).to_owned(), None)
                    .unwrap(),
                &expected_new,
            );

            let mut stream = model.predict_file(&query_path, None, block_rows).unwrap();
            assert_eq!(stream.row_offset(), 7);
            assert_eq!(stream.total_rows(), 3);
            assert_eq!(stream.block_rows(), block_rows);
            assert!(!stream.is_validated());
            assert_eq!(stream.size_hint(), (0, None));
            let mut labels = Vec::new();
            let mut values = Vec::new();
            while let Some(batch) = stream.next() {
                let (offset, prediction) = batch.unwrap();
                assert_eq!(offset, labels.len());
                assert!(prediction.labels.len() <= block_rows);
                assert_eq!(prediction.inertia, prediction.distances.iter().sum::<f64>());
                labels.extend(prediction.labels);
                values.extend(prediction.distances);
            }
            assert!(stream.is_validated());
            assert!(stream.is_closed());
            assert_eq!(stream.rows_read(), 3);
            assert_prediction(
                &MedoidPrediction {
                    labels,
                    inertia: values.iter().sum(),
                    distances: values,
                },
                &expected_new,
            );
            stream.finish().unwrap();
            assert!(stream.next().is_none());

            let mut labels = Vec::new();
            let mut values = Vec::new();
            for local in 0..3 {
                let one = SimilarityIndex::new(
                    raw.slice(s![7 + local..8 + local, ..]).to_owned(),
                    metric,
                );
                let prediction = model.predict_index(&one, Some(7 + local)).unwrap();
                labels.extend(prediction.labels);
                values.extend(prediction.distances);
            }
            assert_prediction(
                &MedoidPrediction {
                    labels,
                    inertia: values.iter().sum(),
                    distances: values,
                },
                &expected_new,
            );
        }
    }
}

#[test]
fn fitted_alternating_pam_and_clara_models_reproduce_their_training_assignment() {
    let dir = Directory::new();
    let path = dir.path("train.fvs");
    let index = SimilarityIndex::new(fixture(13, 43), SimilarityMeasure::CosineSimilarity);
    index.save(&path).unwrap();
    let alternating = k_medoids_file(&path, &[8, 0, 5], 20, Some(41), 3).unwrap();
    let pam = k_medoids_pam_file(&path, &alternating.medoids, 20, Some(41), 3).unwrap();
    let clara = k_medoids_clara_file(&path, 3, 7, 3, 20, Some(41), 3).unwrap();
    for (medoids, labels, inertia, seed) in [
        (
            alternating.medoids,
            alternating.labels,
            alternating.inertia,
            alternating.seed,
        ),
        (pam.medoids, pam.labels, pam.inertia, pam.seed),
        (clara.medoids, clara.labels, clara.inertia, clara.seed),
    ] {
        let model = MedoidModel::from_file(&path, &medoids, Some(seed), 2).unwrap();
        let prediction = model.predict_index(&index, Some(0)).unwrap();
        assert_eq!(prediction.labels, labels);
        assert_eq!(prediction.inertia.to_bits(), inertia.to_bits());
    }
}

#[test]
fn original_ownership_and_id_ties_are_distinct_from_unrelated_new_rows() {
    let dir = Directory::new();
    let path = dir.path("train.fvs");
    let index = SimilarityIndex::new(
        array![[1., 0.], [1., 0.], [1., 0.], [0., 1.]],
        SimilarityMeasure::CosineSimilarity,
    );
    index.save(&path).unwrap();
    let model = MedoidModel::from_file(&path, &[1, 0], Some(7), 1).unwrap();
    assert_eq!(
        model.predict_index(&index, Some(0)).unwrap().labels,
        [1, 0, 1, 1]
    );
    let one = array![[1., 0.]];
    assert_eq!(model.predict(one.clone(), None).unwrap().labels, [1]);
    assert_eq!(model.predict(one, Some(1)).unwrap().labels, [0]);

    let undefined = SimilarityIndex::new(array![[0., 0.]], SimilarityMeasure::CosineSimilarity);
    undefined.save(&path).unwrap();
    let singleton = MedoidModel::from_file(&path, &[0], Some(1), 1).unwrap();
    assert_eq!(
        singleton
            .predict_index(&undefined, Some(0))
            .unwrap()
            .distances,
        [0.]
    );
    let error = singleton.predict_index(&undefined, None).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert!(error.to_string().contains("rows 0 and 1"));
}

#[test]
fn models_do_not_hold_the_source_and_streams_pin_query_paths() {
    let dir = Directory::new();
    let train_path = dir.path("train.fvs");
    let queries_path = dir.path("queries.fvs");
    let original = dir.path("original.fvs");
    SimilarityIndex::new(
        array![[1., 0.], [0., 1.]],
        SimilarityMeasure::CosineSimilarity,
    )
    .save(&train_path)
    .unwrap();
    let model = MedoidModel::from_file(&train_path, &[1, 0], Some(13), 1).unwrap();
    let retained = model.clone();
    fs::remove_file(&train_path).unwrap();
    drop(model);
    SimilarityIndex::new(
        array![[1., 0.], [0., 1.], [1., 0.]],
        SimilarityMeasure::CosineSimilarity,
    )
    .save(&queries_path)
    .unwrap();
    let mut stream = retained.predict_file(&queries_path, None, 1).unwrap();
    drop(retained);
    fs::rename(&queries_path, &original).unwrap();
    SimilarityIndex::new(
        array![[0., 1.], [0., 1.], [0., 1.]],
        SimilarityMeasure::CosineSimilarity,
    )
    .save(&queries_path)
    .unwrap();
    let labels: Vec<_> = stream
        .by_ref()
        .flat_map(|batch| batch.unwrap().1.labels)
        .collect();
    assert_eq!(labels, [1, 0, 1]);
    assert!(stream.is_validated());
}

#[test]
fn schema_ids_offsets_and_empty_queries_validate_before_scoring() {
    let dir = Directory::new();
    let path = dir.path("train.fvs");
    let index = SimilarityIndex::new(
        array![[1., 0.], [0., 1.]],
        SimilarityMeasure::CosineSimilarity,
    );
    index.save(&path).unwrap();
    for ids in [vec![], vec![2], vec![0, 0]] {
        assert_eq!(
            MedoidModel::from_file(&path, &ids, None, 1)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        MedoidModel::from_file(dir.path("missing"), &[0], None, 0)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::InvalidInput
    );
    let model = MedoidModel::from_file(&path, &[0], None, 1).unwrap();
    let repeat = MedoidModel::from_file(&path, &[0], Some(model.seed()), 1).unwrap();
    assert_prediction(
        &model.predict_index(&index, None).unwrap(),
        &repeat.predict_index(&index, None).unwrap(),
    );
    let empty = SimilarityIndex::new(Array2::zeros((0, 2)), SimilarityMeasure::CosineSimilarity);
    assert_prediction(
        &model.predict_index(&empty, None).unwrap(),
        &MedoidPrediction {
            labels: vec![],
            distances: vec![],
            inertia: 0.,
        },
    );
    for wrong in [
        SimilarityIndex::new(Array2::zeros((0, 3)), SimilarityMeasure::CosineSimilarity),
        SimilarityIndex::new(Array2::zeros((0, 2)), SimilarityMeasure::PearsonCorrelation),
    ] {
        assert_eq!(
            model.predict_index(&wrong, None).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        wrong.save(&path).unwrap();
        assert_eq!(
            model.predict_file(&path, None, 1).err().unwrap().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        model
            .predict_index(&index, Some(usize::MAX))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    index.save(&path).unwrap();
    assert_eq!(
        model
            .predict_file(&path, Some(usize::MAX), 1)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        model
            .predict_file(dir.path("missing"), None, 0)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::InvalidInput
    );
    empty.save(&path).unwrap();
    let mut stream = model.predict_file(&path, None, 1).unwrap();
    assert!(!stream.is_validated());
    assert!(stream.next().is_none());
    assert!(stream.is_validated());
}

#[test]
fn full_training_validation_and_late_query_corruption_cannot_publish_final_batches() {
    let dir = Directory::new();
    let path = dir.path("train.fvs");
    let query_path = dir.path("queries.fvs");
    let index = SimilarityIndex::new(fixture(6, 23), SimilarityMeasure::CosineSimilarity);
    index.save(&path).unwrap();
    let model = MedoidModel::from_file(&path, &[0, 5], Some(8), 1).unwrap();
    let good = fs::read(&path).unwrap();
    let mut bad_hash = good.clone();
    *bad_hash.last_mut().unwrap() ^= 1;
    for damaged in [
        good[..good.len() - 1].to_vec(),
        [good.as_slice(), b"extra"].concat(),
        bad_hash,
    ] {
        fs::write(&path, &damaged).unwrap();
        assert!(MedoidModel::from_file(&path, &[0], None, 1).is_err());
        fs::write(&query_path, &damaged).unwrap();
        let mut stream = model.predict_file(&query_path, None, 1).unwrap();
        let mut successful = 0;
        loop {
            match stream.next() {
                Some(Ok(_)) => successful += 1,
                Some(Err(_)) => break,
                None => panic!("corruption was not reported"),
            }
        }
        assert_eq!(successful, 5);
        assert!(stream.is_closed());
        assert!(!stream.is_validated());
        assert!(stream.next().is_none());
        assert!(stream.finish().is_err());
        let mut one = model.predict_file(&query_path, None, 20).unwrap();
        assert!(one.next().unwrap().is_err());
    }
}

#[test]
fn finish_close_and_prediction_errors_have_distinct_lifecycle_states() {
    let dir = Directory::new();
    let path = dir.path("train.fvs");
    let query_path = dir.path("queries.fvs");
    SimilarityIndex::new(array![[1., 0.]], SimilarityMeasure::CosineSimilarity)
        .save(&path)
        .unwrap();
    let model = MedoidModel::from_file(&path, &[0], None, 1).unwrap();
    SimilarityIndex::new(
        array![[1., 0.], [0., 0.]],
        SimilarityMeasure::CosineSimilarity,
    )
    .save(&query_path)
    .unwrap();
    let mut skip = model.predict_file(&query_path, None, 1).unwrap();
    assert!(skip.next().unwrap().is_ok());
    skip.finish().unwrap(); // Validation does not compute omitted predictions.
    assert!(skip.is_validated());
    skip.close();
    skip.finish().unwrap();

    let mut closed = model.predict_file(&query_path, None, 1).unwrap();
    closed.close();
    closed.close();
    assert!(closed.is_closed());
    assert!(!closed.is_validated());
    assert!(closed.next().is_none());
    assert_eq!(closed.finish().unwrap_err().kind(), ErrorKind::InvalidInput);

    let mut failed = model.predict_file(&query_path, None, 1).unwrap();
    assert!(failed.next().unwrap().is_ok());
    assert_eq!(
        failed.next().unwrap().unwrap_err().kind(),
        ErrorKind::InvalidData
    );
    assert!(failed.is_closed());
    assert!(!failed.is_validated());
    assert!(failed.next().is_none());
    assert!(failed.finish().is_err());
}

#[test]
fn an_in_place_query_rewrite_is_rejected_when_the_read_contains_both_versions() {
    let dir = Directory::new();
    let train_path = dir.path("train.fvs");
    let query_path = dir.path("queries.fvs");
    SimilarityIndex::new(Array2::ones((1, 17)), SimilarityMeasure::CosineSimilarity)
        .save(&train_path)
        .unwrap();
    let model = MedoidModel::from_file(&train_path, &[0], Some(7), 1).unwrap();
    SimilarityIndex::new(Array2::ones((200, 17)), SimilarityMeasure::CosineSimilarity)
        .save(&query_path)
        .unwrap();
    let mut stream = model.predict_file(&query_path, None, 1).unwrap();
    assert!(stream.next().unwrap().is_ok());
    SimilarityIndex::new(
        Array2::from_elem((200, 17), -1.),
        SimilarityMeasure::CosineSimilarity,
    )
    .write_to(fs::File::create(&query_path).unwrap())
    .unwrap();
    let mut failed = false;
    for result in stream.by_ref() {
        if result.is_err() {
            failed = true;
            break;
        }
    }
    assert!(failed);
    assert!(!stream.is_validated());
    assert!(stream.next().is_none());
}

#[test]
fn zero_dimension_singletons_keep_ownership_for_every_metric() {
    let dir = Directory::new();
    let path = dir.path("train.fvs");
    for metric in SimilarityMeasure::ALL {
        let index = SimilarityIndex::new(Array2::zeros((3, 0)), metric);
        index.save(&path).unwrap();
        let model = MedoidModel::from_file(&path, &[2, 0, 1], Some(3), 1).unwrap();
        let result = model.predict_index(&index, Some(0)).unwrap();
        assert_eq!(result.labels, [1, 2, 0]);
        assert_eq!(result.distances, [0., 0., 0.]);
        assert_eq!(result.inertia, 0.);
        assert!(model.predict_index(&index, None).is_err());
    }
}
