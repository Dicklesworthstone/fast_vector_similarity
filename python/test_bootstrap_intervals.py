"""Opt-in paired-bootstrap interval semantics through the public JSON API."""

import concurrent.futures
import json
import unittest

import fast_vector_similarity as fvs


MEASURES = ["spearman_rho", "kendall_tau", "approximate_distance_correlation",
            "jensen_shannon_dependency_measure", "hoeffding_d",
            "normalized_mutual_information", "cosine_similarity", "distance_correlation",
            "pearson_correlation"]


def bootstrap(**options):
    params = dict(x=[float(i + 1) for i in range(73)],
                  y=[float(i // 3 + (i * i + 11 * i) % 43 + 1) for i in range(73)],
                  sample_size=73, number_of_bootstraps=19, seed=91)
    params.update(options)
    return json.loads(fvs.py_compute_bootstrapped_similarity_stats(json.dumps(params)))


class BootstrapIntervalTests(unittest.TestCase):
    def test_opt_in_preserves_legacy_fields_and_seeded_measure_streams(self):
        legacy = bootstrap()
        self.assertNotIn("confidence_level", legacy)
        self.assertNotIn("bootstrap_intervals", legacy)
        self.assertEqual(bootstrap(confidence_level=None), legacy)
        result = bootstrap(confidence_level=0.95)
        self.assertEqual(result["confidence_level"], 0.95)
        intervals = result.pop("bootstrap_intervals")
        result.pop("confidence_level")
        self.assertEqual(result, legacy)
        self.assertEqual(set(intervals), set(MEASURES))
        for name in MEASURES:
            with self.subTest(measure=name):
                selected = bootstrap(confidence_level=0.95, similarity_measure=name)
                self.assertEqual(selected[name], legacy[name])
                self.assertEqual(selected["stdev_" + name], legacy["stdev_" + name])
                self.assertEqual(selected["bootstrap_intervals"], {name: intervals[name]})
                self.assertEqual(intervals[name]["finite_replicates"], 19)
                self.assertEqual(intervals[name]["undefined_replicates"], 0)
                self.assertLessEqual(intervals[name]["lower"], intervals[name]["upper"])

    def test_bounds_use_untrimmed_distribution(self):
        # Singleton cosine samples are exactly +/-1. Negative scores occupy
        # fewer than 25% of this reproducible distribution, so trimming removes
        # all of them while the full percentile interval still includes them.
        result = bootstrap(x=[1.0] * 20, y=[-1.0] * 2 + [1.0] * 18,
                           sample_size=1, number_of_bootstraps=100, seed=42,
                           similarity_measure="cosine_similarity", confidence_level=0.95)
        self.assertEqual(result["cosine_similarity"], 1.0)
        self.assertEqual(result["stdev_cosine_similarity"], 0.0)
        self.assertEqual(result["bootstrap_intervals"]["cosine_similarity"], {
            "lower": -1.0, "upper": 1.0,
            "finite_replicates": 100, "undefined_replicates": 0,
        })

    def test_wider_confidence_bounds_preserve_the_same_scores(self):
        narrow = bootstrap(confidence_level=0.5)
        wide = bootstrap(confidence_level=0.99)
        for name in MEASURES:
            self.assertEqual(narrow[name], wide[name])
            self.assertEqual(narrow["stdev_" + name], wide["stdev_" + name])
            self.assertLessEqual(wide["bootstrap_intervals"][name]["lower"],
                                 narrow["bootstrap_intervals"][name]["lower"])
            self.assertGreaterEqual(wide["bootstrap_intervals"][name]["upper"],
                                    narrow["bootstrap_intervals"][name]["upper"])

    def test_undefined_replicates_are_reported_without_filtering(self):
        result = bootstrap(x=[1.0, 2.0], y=[2.0, 1.0], sample_size=2,
                           number_of_bootstraps=32, seed=5, confidence_level=0.95)
        for name in ["spearman_rho", "kendall_tau", "normalized_mutual_information"]:
            interval = result["bootstrap_intervals"][name]
            self.assertGreater(interval["finite_replicates"], 0)
            self.assertGreater(interval["undefined_replicates"], 0)
            self.assertEqual(interval["finite_replicates"] + interval["undefined_replicates"], 32)
            self.assertIsNone(interval["lower"])
            self.assertIsNone(interval["upper"])
            self.assertIsNone(result[name])
            self.assertIsNone(result["stdev_" + name])
        self.assertEqual(result["bootstrap_intervals"]["hoeffding_d"], {
            "lower": None, "upper": None, "finite_replicates": 0, "undefined_replicates": 32,
        })
        self.assertEqual(result["bootstrap_intervals"]["cosine_similarity"]["finite_replicates"], 32)

    def test_one_replicate_and_empty_sources_have_explicit_counts(self):
        for name, finite, undefined in [("cosine_similarity", 1, 0), ("spearman_rho", 0, 1)]:
            result = bootstrap(sample_size=1, number_of_bootstraps=1,
                               confidence_level=0.95, similarity_measure=name)
            self.assertIsNone(result[name])
            self.assertIsNone(result["stdev_" + name])
            self.assertEqual(result["bootstrap_intervals"][name], {
                "lower": None, "upper": None,
                "finite_replicates": finite, "undefined_replicates": undefined,
            })
        empty = bootstrap(x=[], y=[], number_of_bootstraps=7, confidence_level=0.9)
        for interval in empty["bootstrap_intervals"].values():
            self.assertEqual(interval, {
                "lower": None, "upper": None,
                "finite_replicates": 0, "undefined_replicates": 7,
            })

    def test_invalid_confidence_levels_raise_value_error(self):
        for confidence in [0, -0.0, 1, -0.1, 1.1, True, False, "0.95", [], {},
                           float("nan"), float("inf"), float("-inf")]:
            with self.subTest(confidence=confidence):
                with self.assertRaises(ValueError):
                    bootstrap(confidence_level=confidence)
        for confidence in [1e-15, 0.5, 0.9999999999999999]:
            self.assertEqual(bootstrap(confidence_level=confidence)["confidence_level"], confidence)

    def test_concurrent_interval_requests_replay_exactly(self):
        params = dict(confidence_level=0.9, number_of_bootstraps=13)
        expected = bootstrap(**params)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            actual = list(executor.map(lambda _: bootstrap(**params), range(6)))
        self.assertEqual(actual, [expected] * 6)


if __name__ == "__main__":
    unittest.main()
