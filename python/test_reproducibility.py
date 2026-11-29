"""End-to-end random-stream and input-contract tests for the built extension."""

import concurrent.futures
import json
import unittest

import fast_vector_similarity as fvs


class ReproducibilityTests(unittest.TestCase):
    @staticmethod
    def vectors(n):
        return (
            [float((i * 37 + i // 7) % 101) for i in range(n)],
            [float((i * 19 + i // 3) % 83) for i in range(n)],
        )

    def requests(self, n=127):
        x, y = self.vectors(n)
        return [
            (
                fvs.py_compute_vector_similarity_stats,
                {"vector_1": x, "vector_2": y, "seed": 42},
            ),
            (
                fvs.py_compute_bootstrapped_similarity_stats,
                {
                    "x": x,
                    "y": y,
                    "sample_size": 65,
                    "number_of_bootstraps": 7,
                    "seed": 42,
                },
            ),
        ]

    def test_seeded_calls_replay_all_random_operations(self):
        # Both outer data and bootstrap samples exceed the distance sample cap,
        # so controlling only bootstrap indices cannot make this test pass.
        for function, params in self.requests(n=1103):
            if "sample_size" in params:
                params.update(sample_size=1031, number_of_bootstraps=3)
            payload = json.dumps(params)
            with self.subTest(function=function.__name__):
                first = function(payload)
                self.assertEqual(first, function(payload))
                self.assertIsNotNone(json.loads(first)["jensen_shannon_dependency_measure"])

    def test_selected_metric_matches_all(self):
        for function, params in self.requests():
            all_scores = json.loads(function(json.dumps(params)))
            for name in [
                "spearman_rho",
                "kendall_tau",
                "approximate_distance_correlation",
                "jensen_shannon_dependency_measure",
                "hoeffding_d",
                "normalized_mutual_information",
                "cosine_similarity",
                "distance_correlation",
            ]:
                with self.subTest(function=function.__name__, measure=name):
                    selected = json.loads(function(json.dumps(dict(params, similarity_measure=name))))
                    self.assertEqual(selected[name], all_scores[name])
                    if "sample_size" in params:
                        self.assertEqual(selected["stdev_" + name], all_scores["stdev_" + name])

    def test_seeded_calls_are_independent_across_python_threads(self):
        for function, params in self.requests():
            payload = json.dumps(params)
            expected = function(payload)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(function, [payload] * 8))
            self.assertEqual(results, [expected] * 8)

    def test_invalid_selectors_raise_value_error(self):
        for function, base in self.requests():
            for selector in ["", "spearman", "ALL", "missing", 7, True, [], {}]:
                with self.subTest(function=function.__name__, selector=selector):
                    with self.assertRaisesRegex(ValueError, "(?i)(measure|unknown)"):
                        function(json.dumps(dict(base, similarity_measure=selector)))

    def test_invalid_seeds_raise_value_error(self):
        for function, base in self.requests():
            for seed in [-1, 2**64, 1.0, 1.5, "42", True, [], {}]:
                with self.subTest(function=function.__name__, seed=seed):
                    with self.assertRaisesRegex(ValueError, "seed"):
                        function(json.dumps(dict(base, seed=seed)))

    def test_zero_and_maximum_seed_are_valid(self):
        for function, base in self.requests():
            for seed in [0, 2**64 - 1]:
                payload = json.dumps(dict(base, seed=seed))
                with self.subTest(function=function.__name__, seed=seed):
                    self.assertEqual(function(payload), function(payload))

    def test_optional_null_fields_preserve_defaults(self):
        # NMI has no random baseline, so absent/null options can be compared.
        for function, base in self.requests():
            params = dict(base, similarity_measure="normalized_mutual_information")
            if "sample_size" not in params:
                params.pop("seed")
                expected = function(json.dumps(params))
                self.assertEqual(expected, function(json.dumps(dict(params, seed=None))))
            all_scores = function(json.dumps(base))
            self.assertEqual(all_scores, function(json.dumps(dict(base, similarity_measure=None))))

    def test_non_object_parameters_are_rejected(self):
        for function, _ in self.requests():
            for params in [None, [], "all", 42, True]:
                with self.subTest(function=function.__name__, params=params):
                    with self.assertRaisesRegex(ValueError, "object"):
                        function(json.dumps(params))


if __name__ == "__main__":
    unittest.main()
