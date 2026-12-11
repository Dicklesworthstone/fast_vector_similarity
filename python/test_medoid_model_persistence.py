"""Portable fitted medoids survive training-file removal and preserve predictions."""

from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


MEASURES = (
    "cosine_similarity", "pearson_correlation", "spearman_rho", "kendall_tau",
    "approximate_distance_correlation", "distance_correlation", "hoeffding_d",
    "normalized_mutual_information", "jensen_shannon_dependency_measure",
)


class MedoidModelPersistenceTests(unittest.TestCase):
    def test_portable_models_predict_without_original_training_files(self):
        with tempfile.TemporaryDirectory() as directory:
            training = Path(directory) / "training.fvs"
            destination = Path(directory) / "portable.fvsm"
            incoming = Path(directory) / "incoming.fvs"
            for measure in MEASURES:
                with self.subTest(measure=measure):
                    dimensions = 1031 if measure == "approximate_distance_correlation" else 37
                    rows = [[float((column * (row + 5) + column * column + row * 7) % 97)
                             for column in range(dimensions)] for row in range(7)]
                    index = fvs.SimilarityIndex(rows, measure)
                    index.save(training)
                    model = fvs.MedoidModel.from_file(
                        training, [5, 1, 3], seed=188, block_rows=2)
                    expected_training = model.predict_index(index, row_offset=0)
                    expected_new = model.predict(rows)
                    encoded = model.to_bytes()
                    self.assertIsInstance(encoded, bytes)
                    model.save(destination)
                    training.unlink()
                    del model

                    for restored in (fvs.MedoidModel.load(destination),
                                     fvs.MedoidModel.from_bytes(encoded)):
                        self.assertEqual(restored.to_bytes(), encoded)
                        self.assertEqual(restored.medoids, [5, 1, 3])
                        self.assertEqual(restored.training_rows, 7)
                        self.assertEqual(restored.seed, 188)
                        self.assertEqual(restored.dimensions, dimensions)
                        self.assertEqual(restored.similarity_measure, measure)
                        self.assertEqual(restored.predict_index(index, row_offset=0),
                                         expected_training)
                        self.assertEqual(restored.predict(rows), expected_new)

                    index.save(incoming)
                    streamed = restored.predict_file(incoming, block_rows=2)
                    del restored
                    labels, distances = [], []
                    with streamed:
                        for offset, prediction in streamed:
                            self.assertEqual(offset, len(labels))
                            labels.extend(prediction["labels"])
                            distances.extend(prediction["distances"])
                    self.assertTrue(streamed.validated)
                    self.assertEqual(labels, expected_new["labels"])
                    self.assertEqual(distances, expected_new["distances"])

    def test_corruption_and_invalid_inputs_fail_at_the_python_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            training = Path(directory) / "training.fvs"
            fvs.CosineIndex([[1., 0.], [0., 1.]]).save(training)
            model = fvs.MedoidModel(training, [1, 0], seed=9)
            encoded = model.to_bytes()
            for invalid in (b"", encoded[:-1], encoded + b"trailing",
                            encoded[:16] + bytes([encoded[16] ^ 1]) + encoded[17:]):
                with self.subTest(length=len(invalid)):
                    with self.assertRaises(ValueError):
                        fvs.MedoidModel.from_bytes(invalid)
            for invalid_type in ("model", bytearray(encoded), memoryview(encoded)):
                with self.assertRaises(TypeError):
                    fvs.MedoidModel.from_bytes(invalid_type)
            with self.assertRaises(FileNotFoundError):
                fvs.MedoidModel.load(Path(directory) / "missing.fvsm")
            corrupt = Path(directory) / "corrupt.fvsm"
            corrupt.write_bytes(encoded[:-1])
            with self.assertRaises(ValueError):
                fvs.MedoidModel.load(corrupt)

    def test_atomic_replacement_keeps_existing_models_usable(self):
        with tempfile.TemporaryDirectory() as directory:
            training = Path(directory) / "training.fvs"
            destination = Path(directory) / "model.fvsm"
            fvs.CosineIndex([[1., 0.], [0., 1.], [-1., 0.]]).save(training)
            original = fvs.MedoidModel(training, [0], seed=17)
            replacement = fvs.MedoidModel(training, [2, 1], seed=18)
            original.save(destination)
            existing = fvs.MedoidModel.load(destination)
            replacement.save(destination)
            self.assertEqual(existing.to_bytes(), original.to_bytes())
            self.assertEqual(fvs.MedoidModel.load(destination).to_bytes(),
                             replacement.to_bytes())
            blocked = Path(directory) / "blocked.fvsm"
            blocked.mkdir()
            (blocked / "keep").write_text("untouched")
            with self.assertRaises(OSError):
                replacement.save(blocked)
            self.assertEqual((blocked / "keep").read_text(), "untouched")
            self.assertFalse(list(Path(directory).glob(".fvs-index-*.tmp")))


if __name__ == "__main__":
    unittest.main()
