"""Greedy initialization preserves exact objectives, original IDs, and fit semantics."""

from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


def fixture(count, dimensions):
    return [[float((column * column + (row + 3) * column + 19 * row
                    + column // (row + 1)) % 151)
             for column in range(dimensions)] for row in range(count)]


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


def greedy_reference(distances, k):
    if k == len(distances):
        return list(range(k))
    medoids = []
    for _ in range(k):
        medoids.append(min((row for row in range(len(distances)) if row not in medoids),
                           key=lambda row: (assignment(distances, medoids + [row])[1], row)))
    return medoids


class BuildTests(unittest.TestCase):
    def test_standalone_matches_dense_greedy_costs_and_original_metric_seeds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "build.fvs"
            for measure in ("cosine_similarity", "spearman_rho",
                            "approximate_distance_correlation"):
                with self.subTest(measure=measure):
                    dimensions = 1037 if measure == "approximate_distance_correlation" else 43
                    index = fvs.SimilarityIndex(fixture(7, dimensions), measure)
                    index.save(path)
                    distances = index.pairwise_distances(seed=371)
                    medoids = greedy_reference(distances, 3)
                    labels, inertia = assignment(distances, medoids)
                    expected = {"medoids": medoids, "labels": labels,
                                "inertia": inertia, "seed": 371}
                    for block in (1, 3, 20):
                        self.assertEqual(fvs.k_medoids_build_file(
                            path, 3, block_rows=block, seed=371), expected)

    def test_build_fits_replay_explicit_medoids_and_feed_a_reusable_model(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fit.fvs"
            index = fvs.SimilarityIndex(fixture(9, 37), "spearman_rho")
            index.save(path)
            initial = fvs.k_medoids_build_file(path, 3, block_rows=2)
            seed = initial["seed"]
            self.assertEqual(set(initial), {"medoids", "labels", "inertia", "seed"})
            self.assertEqual(initial, fvs.k_medoids_build_file(path, 3, block_rows=4, seed=seed))
            for fit in (fvs.k_medoids_file, fvs.k_medoids_pam_file):
                for limit in (0, 1, 10):
                    with self.subTest(fit=fit.__name__, limit=limit):
                        actual = fit(path, k=3, init="build", max_iterations=limit,
                                     block_rows=3, seed=seed)
                        expected = fit(path, initial["medoids"], max_iterations=limit,
                                       block_rows=2, seed=seed)
                        self.assertEqual(actual, expected)
                        if limit == 0:
                            self.assertEqual({key: actual[key] for key in initial}, initial)
                            self.assertEqual(actual["iterations"], 0)
                            self.assertFalse(actual["converged"])
            model = fvs.MedoidModel.from_file(path, initial["medoids"], seed=seed)
            prediction = model.predict_index(index, row_offset=0)
            self.assertEqual(prediction["labels"], initial["labels"])
            self.assertEqual(prediction["inertia"], initial["inertia"])
            row_order_cost = 0.0
            for distance in prediction["distances"]:
                row_order_cost += distance
            self.assertEqual(row_order_cost, initial["inertia"])

    def test_build_escapes_duplicate_majority_initialization_and_keeps_ties(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "duplicates.fvs"
            fvs.SimilarityIndex([[1., 0.]] * 10 + [[-1., 0.]] * 2).save(path)
            stuck = fvs.k_medoids_file(path, [0, 1], seed=4)
            self.assertTrue(stuck["converged"])
            self.assertEqual(stuck["inertia"], 4.0)
            informed = fvs.k_medoids_file(path, k=2, init="build", max_iterations=0, seed=4)
            self.assertEqual(informed["medoids"], [0, 10])
            self.assertEqual(informed["inertia"], 0.0)
            fvs.SimilarityIndex([[1., 0.]] * 4).save(path)
            fit = fvs.k_medoids_build_file(path, 3, seed=7, block_rows=1)
            self.assertEqual(fit["medoids"], [0, 1, 2])
            self.assertEqual(fit["labels"], [0, 1, 2, 0])
            self.assertEqual(fit["inertia"], 0.0)

    def test_random_defaults_and_existing_explicit_initialization_are_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "random.fvs"
            fvs.SimilarityIndex(fixture(9, 37), "spearman_rho").save(path)
            for fit in (fvs.k_medoids_file, fvs.k_medoids_pam_file):
                for limit in (0, 10):
                    with self.subTest(fit=fit.__name__, limit=limit):
                        options = dict(k=3, max_iterations=limit, seed=79, block_rows=2)
                        self.assertEqual(fit(path, **options), fit(path, init="random", **options))
                        self.assertEqual(fit(path, [5, 1, 3], seed=79),
                                         fit(path, [5, 1, 3], seed=79, init="random"))
            options = dict(sampling_rounds=3, max_iterations=10, seed=79, block_rows=2)
            self.assertEqual(fvs.k_medoids_clara_file(path, 3, 5, **options),
                             fvs.k_medoids_clara_file(path, 3, 5, init="random", **options))

    def test_clara_build_reuses_full_sample_and_keeps_best_candidate_prefix(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clara.fvs"
            fvs.SimilarityIndex(fixture(9, 37), "spearman_rho").save(path)
            initial = fvs.k_medoids_build_file(path, 3, seed=91)
            for limit in (0, 10):
                exact = fvs.k_medoids_pam_file(path, initial["medoids"], max_iterations=limit, seed=91)
                expected = fvs.k_medoids_file(path, sorted(exact["medoids"]), max_iterations=0, seed=91)
                sampled = fvs.k_medoids_clara_file(path, 3, 9, init="build", sampling_rounds=1,
                                                  max_iterations=limit, seed=91)
                self.assertEqual(sampled["medoids"], expected["medoids"])
                self.assertEqual(sampled["labels"], expected["labels"])
                self.assertEqual(sampled["inertia"], expected["inertia"])
                self.assertEqual(sampled["sample_inertia"], expected["inertia"])
                self.assertEqual(sampled["sample_iterations"], exact["iterations"])
                self.assertEqual(sampled["sample_converged"], exact["converged"])
            previous = float("inf")
            for rounds in (1, 2, 3):
                options = dict(init="build", sampling_rounds=rounds, max_iterations=0, seed=19)
                fit = fvs.k_medoids_clara_file(path, 2, 5, block_rows=1, **options)
                self.assertEqual(fit, fvs.k_medoids_clara_file(path, 2, 5, block_rows=4, **options))
                self.assertLessEqual(fit["inertia"], previous)
                self.assertEqual(fit["sample_iterations"], 0)
                self.assertFalse(fit["sample_converged"])
                previous = fit["inertia"]

    def test_initialization_controls_reject_conflicts_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "validation.fvs"
            fvs.SimilarityIndex([[1., 0.], [1., 1.], [0., 1.]]).save(path)
            for fit in (fvs.k_medoids_file, fvs.k_medoids_pam_file):
                with self.assertRaisesRegex(ValueError, "requires k"):
                    fit(path, [0, 1], init="build")
                for options in ({}, {"k": True}, {"k": 0}, {"k": 4}, {"k": 1, "initial_medoids": [0]}):
                    with self.subTest(fit=fit.__name__, options=options), self.assertRaises(ValueError):
                        fit(path, init="build", **options)
            calls = (
                lambda value: fvs.k_medoids_file(path, k=2, init=value),
                lambda value: fvs.k_medoids_pam_file(path, k=2, init=value),
                lambda value: fvs.k_medoids_clara_file(path, 2, 3, init=value),
            )
            for call in calls:
                for init in ("", "BUILD", "unknown"):
                    with self.subTest(init=init), self.assertRaisesRegex(ValueError, "init must be"):
                        call(init)
                for init in (None, True, 7, ["build"]):
                    with self.subTest(init=init), self.assertRaises(TypeError):
                        call(init)
            for k in (0, 4, -1, True, 1.5, "2"):
                with self.subTest(k=k), self.assertRaises(ValueError):
                    fvs.k_medoids_build_file(path, k)
            for keyword, values in (("block_rows", (0, -1, True, 1.5)),
                                    ("seed", (-1, True, 2 ** 64))):
                for value in values:
                    with self.subTest(keyword=keyword, value=value), self.assertRaises(ValueError):
                        fvs.k_medoids_build_file(path, 2, **{keyword: value})

    def test_undefined_singletons_and_complete_snapshot_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "singletons.fvs"
            fvs.SimilarityIndex([[0., 0.]] * 3).save(path)
            fit = fvs.k_medoids_build_file(path, 3, seed=7)
            self.assertEqual(fit, {"medoids": [0, 1, 2], "labels": [0, 1, 2],
                                   "inertia": 0.0, "seed": 7})
            for fit_function in (fvs.k_medoids_file, fvs.k_medoids_pam_file):
                result = fit_function(path, k=3, init="build", seed=7)
                self.assertEqual(result["labels"], [0, 1, 2])
                self.assertTrue(result["converged"])
                with self.assertRaisesRegex(ValueError, "rows 0 and"):
                    fit_function(path, k=2, init="build")
            sampled = fvs.k_medoids_clara_file(path, 3, 3, init="build", seed=7)
            self.assertEqual(sampled["labels"], [0, 1, 2])
            self.assertEqual(sampled["inertia"], 0.0)
            with self.assertRaisesRegex(ValueError, "rows 0 and"):
                fvs.k_medoids_build_file(path, 2, block_rows=1)
            good = path.read_bytes()
            for corrupt in (good[:-1], good + b"trailing"):
                path.write_bytes(corrupt)
                with self.assertRaises(ValueError):
                    fvs.k_medoids_build_file(path, 3)
                for fit_function in (fvs.k_medoids_file, fvs.k_medoids_pam_file):
                    with self.assertRaises(ValueError):
                        fit_function(path, k=3, init="build", max_iterations=0)
                with self.assertRaises(ValueError):
                    fvs.k_medoids_clara_file(path, 3, 3, init="build", max_iterations=0)


if __name__ == "__main__":
    unittest.main()
