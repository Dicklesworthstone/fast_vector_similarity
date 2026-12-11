"""Reusable medoids retain training identities across saved and incoming data."""

import gc
from pathlib import Path
import tempfile
import unittest

import numpy as np
import fast_vector_similarity as fvs


MEASURES = (
    "cosine_similarity", "pearson_correlation", "spearman_rho", "kendall_tau",
    "approximate_distance_correlation", "distance_correlation", "hoeffding_d",
    "normalized_mutual_information", "jensen_shannon_dependency_measure",
)


def fixture(count, dimensions):
    return [[float((c * c + (r + 5) * c + 29 * r + c // (r + 1)) % 157)
             for c in range(dimensions)] for r in range(count)]


def oracle(distances, medoids, start, stop):
    ownership = {row: slot for slot, row in enumerate(medoids)}
    labels = []
    values = []
    for row in range(start, stop):
        slot = ownership.get(row)
        if slot is None:
            slot = min(range(len(medoids)),
                       key=lambda position: (distances[row][medoids[position]], medoids[position]))
        labels.append(slot)
        values.append(distances[row][medoids[slot]])
    return {"labels": labels, "distances": values, "inertia": sum(values)}


class MedoidModelTests(unittest.TestCase):
    def test_all_measures_preserve_training_and_incoming_pair_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            train_path = Path(directory) / "train.fvs"
            queries_path = Path(directory) / "queries.fvs"
            medoids = [5, 1, 3]
            for measure in MEASURES:
                with self.subTest(measure=measure):
                    dimensions = 1027 if measure == "approximate_distance_correlation" else 31
                    raw = fixture(9, dimensions)
                    train = fvs.SimilarityIndex(raw[:6], measure)
                    queries = fvs.SimilarityIndex(raw[6:], measure)
                    full = train.with_appended_index(queries)
                    train.save(train_path)
                    queries.save(queries_path)
                    model = fvs.MedoidModel.from_file(train_path, medoids, seed=71, block_rows=2)
                    distances = full.pairwise_distances(seed=71)
                    expected_old = oracle(distances, medoids, 0, 6)
                    expected_new = oracle(distances, medoids, 6, 9)
                    self.assertEqual(model.predict_index(train, row_offset=0), expected_old)
                    self.assertEqual(model.predict_index(queries), expected_new)
                    self.assertEqual(model.predict(raw[6:]), expected_new)
                    self.assertEqual(model.predict([], row_offset=100),
                                     {"labels": [], "distances": [], "inertia": 0.})
                    self.assertEqual((len(model), model.medoids, model.training_rows,
                                      model.dimensions, model.similarity_measure, model.seed),
                                     (3, medoids, 6, dimensions, measure, 71))
                    self.assertIn("MedoidModel", repr(model))
                    for block_rows in (1, 2, 20):
                        with self.subTest(block_rows=block_rows):
                            with model.predict_file(queries_path, block_rows=block_rows) as batches:
                                self.assertIs(iter(batches), batches)
                                self.assertEqual(batches.row_offset, 6)
                                self.assertEqual(batches.total_rows, 3)
                                self.assertEqual(batches.dimensions, dimensions)
                                self.assertEqual(batches.similarity_measure, measure)
                                labels, values = [], []
                                for offset, prediction in batches:
                                    self.assertEqual(offset, len(labels))
                                    self.assertLessEqual(len(prediction["labels"]), block_rows)
                                    labels.extend(prediction["labels"])
                                    values.extend(prediction["distances"])
                            self.assertTrue(batches.closed)
                            self.assertTrue(batches.validated)
                            self.assertEqual(batches.rows_read, 3)
                            self.assertEqual({"labels": labels, "distances": values,
                                              "inertia": sum(values)}, expected_new)
                    for local, row in enumerate(raw[6:]):
                        self.assertEqual(model.predict([row], row_offset=6 + local),
                                         {"labels": expected_new["labels"][local:local + 1],
                                          "distances": expected_new["distances"][local:local + 1],
                                          "inertia": expected_new["distances"][local]})

    def test_fit_save_load_predict_survives_removing_training_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.fvs"
            saved = Path(directory) / "medoids.fvsmodel"
            for measure in MEASURES:
                with self.subTest(measure=measure):
                    dimensions = 1027 if measure == "approximate_distance_correlation" else 31
                    raw = fixture(7, dimensions)
                    index = fvs.SimilarityIndex(raw, measure)
                    index.save(source)
                    fit = fvs.k_medoids_file(source, [5, 1], max_iterations=2, seed=417)
                    model = fvs.MedoidModel(source, fit["medoids"], seed=fit["seed"])
                    expected = model.predict_index(index, row_offset=0)
                    self.assertEqual(expected["labels"], fit["labels"])
                    self.assertEqual(expected["inertia"], fit["inertia"])
                    data = model.to_bytes()
                    model.save(saved)
                    source.unlink()
                    del model
                    gc.collect()
                    for restored in (fvs.MedoidModel.load(saved), fvs.MedoidModel.from_bytes(data)):
                        self.assertEqual(restored.medoids, fit["medoids"])
                        self.assertEqual(restored.seed, fit["seed"])
                        self.assertEqual(restored.to_bytes(), data)
                        self.assertEqual(restored.predict_index(index, row_offset=0), expected)
                    for corrupt in (data[:-1], data + b"trailing", data[:-1] + bytes([data[-1] ^ 1])):
                        with self.assertRaises(ValueError):
                            fvs.MedoidModel.from_bytes(corrupt)

    def test_default_new_ids_avoid_medoid_self_matches_and_explicit_ids_keep_ownership(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.fvs"
            index = fvs.CosineIndex([[1., 0.], [1., 0.], [0., 1.]])
            index.save(source)
            model = fvs.MedoidModel(source, [1, 0], seed=7)
            self.assertEqual(model.predict_index(index, row_offset=0)["labels"], [1, 0, 1])
            self.assertEqual(model.predict([[1., 0.]])["labels"], [1])
            self.assertEqual(model.predict([[1., 0.]], row_offset=1)["labels"], [0])
            undefined = fvs.CosineIndex([[0., 0.]])
            undefined.save(source)
            singleton = fvs.MedoidModel(source, [0])
            self.assertEqual(singleton.predict_index(undefined, row_offset=0),
                             {"labels": [0], "distances": [0.], "inertia": 0.})
            with self.assertRaisesRegex(ValueError, "rows 0 and 1"):
                singleton.predict_index(undefined)

    def test_stream_lifecycle_pinned_paths_and_model_lifetime(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.fvs"
            query = Path(directory) / "queries.fvs"
            moved = Path(directory) / "original.fvs"
            fvs.CosineIndex([[1., 0.], [0., 1.]]).save(source)
            fvs.CosineIndex([[1., 0.], [0., 1.], [1., 0.]]).save(query)
            model = fvs.MedoidModel(source, [1, 0])
            batches = model.predict_file(query, block_rows=1)
            del model
            source.unlink()
            query.rename(moved)
            fvs.CosineIndex([[0., 1.]] * 3).save(query)
            gc.collect()
            self.assertEqual([prediction["labels"][0] for _, prediction in batches], [1, 0, 1])
            self.assertTrue(batches.validated)
            batches.finish()
            batches.close()
            self.assertTrue(batches.validated)
            with self.assertRaises(ValueError):
                with batches:
                    pass

            fvs.CosineIndex([[1., 0.]]).save(source)
            model = fvs.MedoidModel(source, [0])
            batches = model.predict_file(query)
            batches.close()
            self.assertFalse(batches.validated)
            self.assertEqual(list(batches), [])
            with self.assertRaises(ValueError):
                batches.finish()

            with self.assertRaisesRegex(RuntimeError, "abort output"):
                with model.predict_file(query, block_rows=1) as batches:
                    next(batches)
                    raise RuntimeError("abort output")
            self.assertTrue(batches.closed)
            self.assertFalse(batches.validated)

    def test_late_corruption_and_undefined_prediction_errors_fuse_streams(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.fvs"
            query = Path(directory) / "queries.fvs"
            fvs.CosineIndex([[1., 0.]]).save(source)
            model = fvs.MedoidModel(source, [0])
            fvs.CosineIndex([[1., 0.]] * 3).save(query)
            good = query.read_bytes()
            query.write_bytes(good + b"trailing")
            batches = model.predict_file(query, block_rows=1)
            next(batches)
            next(batches)
            with self.assertRaises(ValueError):
                next(batches)
            self.assertTrue(batches.closed)
            self.assertFalse(batches.validated)
            self.assertEqual(list(batches), [])
            with self.assertRaises(ValueError):
                batches.finish()
            with self.assertRaises(ValueError):
                with model.predict_file(query, block_rows=1) as batches:
                    next(batches)

            fvs.CosineIndex([[1., 0.], [0., 0.]]).save(query)
            batches = model.predict_file(query, block_rows=1)
            next(batches)
            with self.assertRaises(ValueError):
                next(batches)
            self.assertFalse(batches.validated)
            with model.predict_file(query, block_rows=1) as skipped:
                next(skipped)
            self.assertTrue(skipped.validated)  # finish validates without predicting skipped rows.

    def test_numeric_schema_corruption_and_array_layout_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.fvs"
            fvs.CosineIndex([[1., 0.], [0., 1.]]).save(source)
            for ids in ([], [0, 0], [2], [-1], [True], [0.5]):
                with self.subTest(ids=ids), self.assertRaises(ValueError):
                    fvs.MedoidModel(source, ids)
            for key, values in (("seed", (-1, True, 2 ** 64)),
                                ("block_rows", (0, -1, True, 1.5))):
                for value in values:
                    with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                        fvs.MedoidModel(source, [0], **{key: value})
            model = fvs.MedoidModel(source, [1, 0], seed=7)
            for value in (-1, True, 0.5, 2 ** 64):
                with self.subTest(offset=value), self.assertRaises(ValueError):
                    model.predict([[1., 0.]], row_offset=value)
            for invalid in (np.ones((0, 3)), [[float("nan"), 0.]], [[1 + 1j, 0.]],
                            np.zeros((0, 2, 1))):
                with self.subTest(invalid=repr(invalid)), self.assertRaises(ValueError):
                    model.predict(invalid)
            for wrong in (fvs.SimilarityIndex([], "pearson_correlation", dimensions=2),
                          fvs.CosineIndex([], dimensions=3)):
                with self.assertRaises(ValueError):
                    model.predict_index(wrong)
            raw = np.array([[1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32)
            self.assertEqual(model.predict(raw[::-1]), model.predict(raw[::-1].tolist()))
            fvs.CosineIndex([], dimensions=2).save(source)
            with model.predict_file(source) as empty:
                self.assertEqual(list(empty), [])
            self.assertTrue(empty.validated)
            source.write_bytes(source.read_bytes() + b"extra")
            with self.assertRaises(ValueError):
                fvs.MedoidModel(source, [0])


if __name__ == "__main__":
    unittest.main()
