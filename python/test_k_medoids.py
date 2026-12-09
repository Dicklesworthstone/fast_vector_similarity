from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


class KMedoidsTests(unittest.TestCase):
    def test_slots_ownership_and_reproducible_results(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fit.fvs"
            fvs.SimilarityIndex([[1., 0.]] * 4).save(path)
            fit = fvs.k_medoids_file(path, [3, 1], block_rows=1)
            self.assertEqual(fit["labels"], [1, 1, 1, 0])
            self.assertEqual(fit["medoids"], [3, 1])
            self.assertEqual(fit["inertia"], 0.)
            self.assertEqual(fit["iterations"], 1)
            self.assertTrue(fit["converged"])
            self.assertEqual(fit, fvs.k_medoids_file(path, [3, 1], seed=fit["seed"], block_rows=3))
            initial = fvs.k_medoids_file(path, [3, 1], max_iterations=0)
            self.assertFalse(initial["converged"])
            self.assertEqual(initial["iterations"], 0)
            self.assertEqual(initial["labels"], fit["labels"])

    def test_validation_of_centers_limit_and_undefined_distances(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fit.fvs"
            fvs.SimilarityIndex([[0., 0.], [1., 0.], [1., 1.]]).save(path)
            for ids in ([], [1, 1], [-1], [3], [True], [1.5]):
                with self.assertRaises(ValueError):
                    fvs.k_medoids_file(path, ids)
            for limit in (True, -1, 0.5):
                with self.assertRaises(ValueError):
                    fvs.k_medoids_file(path, [0, 1], max_iterations=limit)
            with self.assertRaisesRegex(ValueError, "rows 0 and 2"):
                fvs.k_medoids_file(path, [0, 1], max_iterations=0)
            self.assertEqual(fvs.k_medoids_file(path, [2, 0, 1])["labels"], [1, 2, 0])

    def test_seeded_count_initialization_and_exclusive_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fit.fvs"
            fvs.SimilarityIndex([[1., 0.], [1., 1.], [0., 1.], [-1., 1.]]).save(path)
            initial = fvs.k_medoids_file(path, k=2, max_iterations=0)
            self.assertEqual(len(set(initial["medoids"])), 2)
            expected = fvs.k_medoids_file(path, initial["medoids"], seed=initial["seed"])
            self.assertEqual(fvs.k_medoids_file(path, k=2, seed=initial["seed"]), expected)
            for options in [{}, {"k": 0}, {"k": 5}, {"k": True}, {"k": 2, "initial_medoids": [0, 1]}]:
                with self.assertRaises(ValueError):
                    fvs.k_medoids_file(path, **options)
