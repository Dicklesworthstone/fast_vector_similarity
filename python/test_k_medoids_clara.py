"""Sampled medoid fits retain original IDs and are chosen by full-data cost."""

from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


def assignment(distances, medoids):
    ownership = {row: slot for slot, row in enumerate(medoids)}
    labels = []
    inertia = 0.0
    for row, values in enumerate(distances):
        slot = ownership.get(row)
        if slot is None:
            slot = min(range(len(medoids)),
                       key=lambda position: (values[medoids[position]], medoids[position]))
        labels.append(slot)
        inertia += values[medoids[slot]]
    return labels, inertia


def fixture(count, dimensions):
    return [[float((column * column + (row + 7) * column + 19 * row
                    + column // (row + 1)) % 151)
             for column in range(dimensions)] for row in range(count)]


class ClaraTests(unittest.TestCase):
    def test_full_corpus_cost_original_ids_and_block_size_reproducibility(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sampled.fvs"
            for measure in ("cosine_similarity", "spearman_rho",
                            "approximate_distance_correlation"):
                with self.subTest(measure=measure):
                    dimensions = 1031 if measure == "approximate_distance_correlation" else 43
                    index = fvs.SimilarityIndex(fixture(17, dimensions), measure)
                    index.save(path)
                    fits = [fvs.k_medoids_clara_file(
                        path, 2, 6, sampling_rounds=3, seed=717, block_rows=block)
                        for block in (1, 4, 30)]
                    self.assertEqual(fits[0], fits[1])
                    self.assertEqual(fits[0], fits[2])
                    fit = fits[0]
                    self.assertEqual(fit["medoids"], sorted(set(fit["medoids"])))
                    self.assertEqual(len(fit["medoids"]), 2)
                    self.assertEqual(fit["sample_size"], 6)
                    self.assertEqual(fit["sampling_rounds"], 3)
                    self.assertIn(fit["best_round"], range(3))
                    self.assertNotIn("converged", fit)
                    distances = index.pairwise_distances(seed=717)
                    labels, inertia = assignment(distances, fit["medoids"])
                    self.assertEqual((fit["labels"], fit["inertia"]), (labels, inertia))
                    for slot, medoid in enumerate(fit["medoids"]):
                        self.assertEqual(fit["labels"][medoid], slot)

    def test_more_samples_keep_the_best_full_corpus_cost_and_seed_replays(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.fvs"
            fvs.SimilarityIndex(fixture(23, 37)).save(path)
            first = fvs.k_medoids_clara_file(path, 3, 8, sampling_rounds=1)
            seed = first["seed"]
            self.assertEqual(first, fvs.k_medoids_clara_file(
                path, 3, 8, sampling_rounds=1, seed=seed))
            more = fvs.k_medoids_clara_file(path, 3, 8, sampling_rounds=5, seed=seed)
            self.assertLessEqual(more["inertia"], first["inertia"])
            self.assertEqual(more, fvs.k_medoids_clara_file(path, 3, 8, seed=seed))
            initial = fvs.k_medoids_clara_file(path, 3, 8, max_iterations=0, seed=seed)
            self.assertEqual(initial["sample_iterations"], 0)
            self.assertFalse(initial["sample_converged"])
            evaluated = fvs.k_medoids_file(path, initial["medoids"],
                                          max_iterations=0, seed=seed)
            self.assertEqual(initial["labels"], evaluated["labels"])
            self.assertEqual(initial["inertia"], evaluated["inertia"])

    def test_full_sample_matches_exact_pam_and_singleton_samples_skip_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "full_sample.fvs"
            fvs.SimilarityIndex(fixture(9, 37)).save(path)
            initial = fvs.k_medoids_clara_file(
                path, 3, 9, sampling_rounds=1, max_iterations=0, seed=28)
            sampled = fvs.k_medoids_clara_file(path, 3, 9, sampling_rounds=1, seed=28)
            exact = fvs.k_medoids_pam_file(path, initial["medoids"], seed=28)
            self.assertEqual(sampled["medoids"], sorted(exact["medoids"]))
            self.assertEqual(sampled["inertia"], exact["inertia"])
            self.assertEqual(sampled["sample_inertia"], exact["inertia"])
            self.assertEqual(sampled["sample_converged"], exact["converged"])
            self.assertEqual(sampled["sample_iterations"], exact["iterations"])
            fvs.SimilarityIndex([[0., 0.]] * 3).save(path)
            fit = fvs.k_medoids_clara_file(path, 3, 3, sampling_rounds=2)
            self.assertEqual(fit["medoids"], [0, 1, 2])
            self.assertEqual(fit["labels"], [0, 1, 2])
            self.assertEqual(fit["inertia"], 0.)
            self.assertEqual(fit["sample_inertia"], 0.)
            self.assertTrue(fit["sample_converged"])
            self.assertEqual(fit["best_round"], 0)

    def test_validation_and_corruption_before_early_returns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.fvs"
            fvs.SimilarityIndex([[1., 0.], [1., 1.], [0., 1.]]).save(path)
            for k, count in ((0, 2), (2, 1), (1, 4), (True, 2), (1, False),
                             (-1, 2), (1, -2), (1.5, 2), (1, 2.5)):
                with self.subTest(k=k, sample_size=count), self.assertRaises(ValueError):
                    fvs.k_medoids_clara_file(path, k, count)
            for keyword, values in (("sampling_rounds", (0, -1, True, 0.5)),
                                    ("max_iterations", (-1, True, 0.5)),
                                    ("block_rows", (0, -1, True, 0.5)),
                                    ("seed", (-1, True, 2 ** 64))):
                for value in values:
                    with self.subTest(keyword=keyword, value=value), self.assertRaises(ValueError):
                        fvs.k_medoids_clara_file(path, 1, 2, **{keyword: value})
            good = path.read_bytes()
            for corrupt in (good[:-1], good + b"trailing"):
                path.write_bytes(corrupt)
                with self.assertRaises(ValueError):
                    fvs.k_medoids_clara_file(path, 3, 3, max_iterations=0)
            fvs.SimilarityIndex([[0., 0.], [1., 0.], [0., 1.]]).save(path)
            with self.assertRaisesRegex(ValueError, "rows 0 and"):
                fvs.k_medoids_clara_file(path, 2, 3)


if __name__ == "__main__":
    unittest.main()
