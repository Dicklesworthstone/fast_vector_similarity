"""PAM refinement against exhaustive dense swap objectives and saved snapshots."""

import math
from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


MEASURES = (
    "cosine_similarity", "pearson_correlation", "spearman_rho", "kendall_tau",
    "approximate_distance_correlation", "distance_correlation", "hoeffding_d",
    "normalized_mutual_information", "jensen_shannon_dependency_measure",
)


def assignment(distances, medoids):
    ownership = {row: slot for slot, row in enumerate(medoids)}
    labels = [
        ownership[row] if row in ownership else min(
            range(len(medoids)), key=lambda slot: (values[medoids[slot]], medoids[slot]))
        for row, values in enumerate(distances)
    ]
    # Python 3.12's sum uses a different reduction; match the public contract
    # of adding each original row's selected distance in row order.
    inertia = 0.0
    for row, slot in enumerate(labels):
        inertia += distances[row][medoids[slot]]
    return labels, inertia


def best_swap(distances, medoids):
    incumbent = assignment(distances, medoids)[1]
    choices = []
    for incoming in range(len(distances)):
        if incoming in medoids:
            continue
        for slot, outgoing in enumerate(medoids):
            trial = list(medoids)
            trial[slot] = incoming
            inertia = assignment(distances, trial)[1]
            if inertia < incumbent:
                choices.append((inertia, incoming, outgoing, trial))
    return min(choices)[3] if choices else list(medoids)


class KMedoidsPamTests(unittest.TestCase):
    def test_refinement_escapes_an_alternating_fixed_point(self):
        angles = [2.6172832741544996, 2.178637219651373, -0.42635410144057984,
                  -1.1272808860648236, 1.9616803591833483, 0.7714574325563817,
                  -3.0872582556189694, -2.0484970885219993]
        rows = [[math.cos(angle), math.sin(angle)] for angle in angles]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "topics.fvs"
            index = fvs.SimilarityIndex(rows)
            index.save(path)
            alternating = fvs.k_medoids_file(path, [7, 5], seed=71)
            self.assertEqual(alternating["medoids"], [7, 5])
            self.assertTrue(alternating["converged"])
            fit = fvs.k_medoids_pam_file(path, alternating["medoids"],
                                        seed=alternating["seed"], block_rows=3)
            self.assertLess(fit["inertia"], alternating["inertia"] - 1.0)
            self.assertTrue(fit["converged"])
            distances = index.pairwise_distances(seed=71)
            labels, inertia = assignment(distances, fit["medoids"])
            self.assertEqual((fit["labels"], fit["inertia"]), (labels, inertia))
            self.assertEqual(best_swap(distances, fit["medoids"]), fit["medoids"])

    def test_one_round_matches_exhaustive_swaps_for_every_metric(self):
        rows = [[float((column * column + (row + 3) * column + 7 * row) % 29)
                 for column in range(43)] for row in range(9)]
        initial = [8, 1, 5]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.fvs"
            for measure in MEASURES:
                with self.subTest(measure=measure):
                    index = fvs.SimilarityIndex(rows, measure)
                    index.save(path)
                    distances = index.pairwise_distances(seed=719)
                    expected = best_swap(distances, initial)
                    labels, inertia = assignment(distances, expected)
                    fits = [fvs.k_medoids_pam_file(path, initial, max_iterations=1,
                                                  seed=719, block_rows=block)
                            for block in (1, 4, 20)]
                    self.assertEqual(fits[0], fits[1])
                    self.assertEqual(fits[0], fits[2])
                    self.assertEqual(fits[0]["medoids"], expected)
                    self.assertEqual(fits[0]["labels"], labels)
                    self.assertEqual(fits[0]["inertia"], inertia)
                    self.assertEqual(fits[0]["iterations"], 1)
                    self.assertEqual(fits[0]["converged"], expected == initial)

    def test_count_initialization_zero_rounds_and_owned_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicates.fvs"
            fvs.SimilarityIndex([[1., 0.]] * 5).save(path)
            fit = fvs.k_medoids_pam_file(path, [4, 1], seed=123, block_rows=1)
            self.assertEqual(fit["medoids"], [4, 1])
            self.assertEqual(fit["labels"], [1, 1, 1, 1, 0])
            self.assertEqual(fit["inertia"], 0.)
            self.assertTrue(fit["converged"])
            initial = fvs.k_medoids_pam_file(path, k=2, max_iterations=0)
            self.assertFalse(initial["converged"])
            self.assertEqual(initial["iterations"], 0)
            replay = fvs.k_medoids_pam_file(path, k=2, max_iterations=0,
                                           seed=initial["seed"])
            self.assertEqual(initial, replay)
            self.assertEqual(initial, fvs.k_medoids_file(
                path, k=2, max_iterations=0, seed=initial["seed"]))
            self.assertEqual(fvs.k_medoids_pam_file(path, k=2, seed=initial["seed"]),
                             fvs.k_medoids_pam_file(path, initial["medoids"],
                                                   seed=initial["seed"]))
            fvs.SimilarityIndex([[0., 0.]] * 3).save(path)
            singleton_groups = fvs.k_medoids_pam_file(path, [2, 0, 1])
            self.assertEqual(singleton_groups["labels"], [1, 2, 0])
            self.assertEqual(singleton_groups["inertia"], 0.)
            self.assertTrue(singleton_groups["converged"])

    def test_invalid_parameters_undefined_distances_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.fvs"
            fvs.SimilarityIndex([[1., 0.], [1., 1.], [0., 1.]]).save(path)
            for options in ({}, {"k": 0}, {"k": 4}, {"k": True},
                            {"k": 2, "initial_medoids": [0, 1]},
                            {"initial_medoids": []}, {"initial_medoids": [1, 1]},
                            {"initial_medoids": [True]}, {"initial_medoids": [-1]},
                            {"initial_medoids": [3]}, {"initial_medoids": [1.5]}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    fvs.k_medoids_pam_file(path, **options)
            for keyword, values in (("max_iterations", (-1, True, 0.5)),
                                    ("block_rows", (0, -1, True, 0.5)),
                                    ("seed", (-1, True, 2 ** 64))):
                for value in values:
                    with self.subTest(keyword=keyword, value=value), self.assertRaises(ValueError):
                        fvs.k_medoids_pam_file(path, [0, 1], **{keyword: value})
            original = path.read_bytes()
            for corrupt in (original[:-1], original + b"trailing",
                            original[:-8] + bytes([original[-8] ^ 1]) + original[-7:]):
                path.write_bytes(corrupt)
                with self.assertRaises((ValueError, OSError)):
                    fvs.k_medoids_pam_file(path, [0, 1, 2], max_iterations=0)
            fvs.SimilarityIndex([[0., 0.], [1., 0.], [0., 1.]]).save(path)
            with self.assertRaisesRegex(ValueError, "rows 0 and"):
                fvs.k_medoids_pam_file(path, [1], block_rows=1)


if __name__ == "__main__":
    unittest.main()
