"""Native statistics preserve the JSON contract without encoding observations."""

import array
import concurrent.futures
import json
import math
import sys
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


MEASURES = [
    "spearman_rho",
    "kendall_tau",
    "approximate_distance_correlation",
    "jensen_shannon_dependency_measure",
    "hoeffding_d",
    "normalized_mutual_information",
    "cosine_similarity",
    "distance_correlation",
    "pearson_correlation",
]
X = [float(i + 1) for i in range(47)]
Y = [float(i // 3 + (i * i + 11 * i) % 31 + 1) for i in range(47)]


def values(vector):
    return [float(value) for value in vector]


def json_pair(x, y, **options):
    params = dict(vector_1=values(x), vector_2=values(y))
    params.update(options)
    return json.loads(fvs.py_compute_vector_similarity_stats(json.dumps(params)))


def json_bootstrap(x, y, sample_size, number_of_bootstraps, **options):
    params = dict(x=values(x), y=values(y), sample_size=sample_size,
                  number_of_bootstraps=number_of_bootstraps)
    params.update(options)
    return json.loads(fvs.py_compute_bootstrapped_similarity_stats(json.dumps(params)))


class NativeStatsAssertions:
    def assert_pair_matches_json(self, x, y, **options):
        actual = fvs.compute_vector_similarity_stats(x, y, **options)
        self.assertIsInstance(actual, dict)
        self.assertEqual(actual, json_pair(x, y, **options))
        self.assertIs(type(actual["input_vector_dimensions"]), int)
        for name in MEASURES:
            if name in actual and actual[name] is not None:
                self.assertIs(type(actual[name]), float)
        return actual

    def assert_bootstrap_matches_json(self, x, y, sample_size=31,
                                      number_of_bootstraps=7, **options):
        actual = fvs.compute_bootstrapped_similarity_stats(
            x, y, sample_size, number_of_bootstraps, **options)
        expected = json_bootstrap(x, y, sample_size, number_of_bootstraps, **options)
        self.assertIsInstance(actual, dict)
        self.assertEqual(actual, expected)
        self.assertIs(type(actual["sample_size"]), int)
        self.assertIs(type(actual["number_of_bootstraps"]), int)
        if "bootstrap_intervals" in actual:
            self.assertIs(type(actual["confidence_level"]), float)
            for interval in actual["bootstrap_intervals"].values():
                self.assertIsInstance(interval, dict)
                self.assertIs(type(interval["finite_replicates"]), int)
                self.assertIs(type(interval["undefined_replicates"]), int)
                for key in ["lower", "upper"]:
                    if interval[key] is not None:
                        self.assertIs(type(interval[key]), float)
        return actual

class NativeStatsTests(NativeStatsAssertions, unittest.TestCase):
    def test_all_pair_measures_match_json_and_selected_streams(self):
        for seed in [0, 2**64 - 1]:
            all_scores = self.assert_pair_matches_json(X, Y, seed=seed)
            self.assertEqual(all_scores, self.assert_pair_matches_json(
                X, Y, similarity_measure="all", seed=seed))
            self.assertEqual(set(all_scores), set(MEASURES) | {"input_vector_dimensions"})
            for name in MEASURES:
                with self.subTest(seed=seed, measure=name):
                    selected = self.assert_pair_matches_json(
                        tuple(X), tuple(Y), similarity_measure=name, seed=seed)
                    self.assertEqual(selected, {
                        "input_vector_dimensions": len(X), name: all_scores[name],
                    })

    def test_bootstrap_and_intervals_match_json_for_every_measure(self):
        all_scores = self.assert_bootstrap_matches_json(X, Y, seed=91)
        intervals = self.assert_bootstrap_matches_json(
            X, Y, seed=91, similarity_measure="all", confidence_level=0.9)
        without_intervals = {key: value for key, value in intervals.items()
                             if key not in ["confidence_level", "bootstrap_intervals"]}
        self.assertEqual(without_intervals, all_scores)
        self.assertEqual(set(intervals["bootstrap_intervals"]), set(MEASURES))
        for name in MEASURES:
            with self.subTest(measure=name):
                selected = self.assert_bootstrap_matches_json(
                    X, Y, seed=91, similarity_measure=name, confidence_level=0.9)
                self.assertEqual(selected[name], all_scores[name])
                self.assertEqual(selected["stdev_" + name], all_scores["stdev_" + name])
                self.assertEqual(selected["bootstrap_intervals"],
                                 {name: intervals["bootstrap_intervals"][name]})
        self.assert_bootstrap_matches_json(X, Y, seed=2**64 - 1)

    def test_none_options_and_keyword_vector_arguments(self):
        # Use a deterministic measure when the seed is intentionally absent.
        expected = json_pair(X, Y, similarity_measure="cosine_similarity")
        actual = fvs.compute_vector_similarity_stats(
            vector_1=X, vector_2=Y, similarity_measure="cosine_similarity", seed=None)
        self.assertEqual(actual, expected)
        self.assertEqual(
            fvs.compute_vector_similarity_stats(X, Y, None, seed=42),
            fvs.compute_vector_similarity_stats(X, Y, "all", seed=42))
        expected = self.assert_bootstrap_matches_json(X, Y, seed=42)
        actual = fvs.compute_bootstrapped_similarity_stats(
            x=X, y=Y, sample_size=31, number_of_bootstraps=7,
            similarity_measure=None, seed=42, confidence_level=None)
        self.assertEqual(actual, expected)

    def test_python_arrays_and_memoryviews_follow_logical_order(self):
        for typecode in ["f", "d"]:
            x = array.array(typecode, (value / 7.0 for value in X))
            y = array.array(typecode, (value / 11.0 for value in Y))
            for left, right in [(x, y), (memoryview(x), memoryview(y)),
                                (memoryview(x)[::-2], memoryview(y)[::-2])]:
                with self.subTest(typecode=typecode, length=len(left)):
                    self.assert_pair_matches_json(left, right, seed=42)
                    self.assert_bootstrap_matches_json(
                        left, right, seed=42, confidence_level=0.95)

    def test_extreme_finite_coordinates_preserve_native_json_parity(self):
        largest = sys.float_info.max
        smallest = float.fromhex("0x0.0000000000001p-1022")
        fixtures = [
            ([largest, -largest, largest / 2, -largest / 2, 0.0, largest / 4, 1.0],
             [-largest / 2, largest, -largest, largest / 4, 1.0, 0.0, largest / 2]),
            ([smallest * i for i in range(1, 12)],
             [smallest * ((i * i) % 13 + 1) for i in range(1, 12)]),
        ]
        for x, y in fixtures:
            self.assert_pair_matches_json(x, y, seed=42)
            self.assert_bootstrap_matches_json(
                x, y, sample_size=17, seed=42, confidence_level=0.9)

    def test_undefined_statistics_are_native_none(self):
        fixtures = [([], []), ([1.0], [2.0]), ([1.0] * 7, [2.0] * 7),
                    ([0.0] * 7, [0.0] * 7)]
        for x, y in fixtures:
            with self.subTest(length=len(x), x=x):
                pair = self.assert_pair_matches_json(x, y, seed=42)
                result = self.assert_bootstrap_matches_json(
                    x, y, seed=42, confidence_level=0.95)
                if not x:
                    for name in MEASURES:
                        self.assertIsNone(pair[name])
                        self.assertIsNone(result[name])
                        self.assertEqual(result["bootstrap_intervals"][name], {
                            "lower": None, "upper": None,
                            "finite_replicates": 0, "undefined_replicates": 7,
                        })
                if x and not any(x):
                    self.assertIsNone(pair["cosine_similarity"])

    def test_one_replicate_reports_counts_but_no_summary_or_bounds(self):
        legacy = self.assert_bootstrap_matches_json(
            X, Y, sample_size=1, number_of_bootstraps=1, seed=42)
        result = self.assert_bootstrap_matches_json(
            X, Y, sample_size=1, number_of_bootstraps=1,
            seed=42, confidence_level=0.95)
        for name in MEASURES:
            self.assertIsNone(legacy[name])
            self.assertIsNone(result[name])
            self.assertIsNone(result["stdev_" + name])
            interval = result["bootstrap_intervals"][name]
            self.assertIsNone(interval["lower"])
            self.assertIsNone(interval["upper"])
            self.assertEqual(interval["finite_replicates"] + interval["undefined_replicates"], 1)
        self.assertEqual(result["bootstrap_intervals"]["cosine_similarity"]["finite_replicates"], 1)
        self.assertEqual(result["bootstrap_intervals"]["spearman_rho"]["undefined_replicates"], 1)

    def test_rejects_invalid_vectors_and_unequal_lengths(self):
        invalid = [None, 2.0, "12", {}, [[1.0], [2.0]], [True, False],
                   [1.0, complex(2.0, 0.0)], ["1", "2"],
                   [1.0, math.nan], [1.0, math.inf], [1.0, -math.inf]]
        for vector in invalid:
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    fvs.compute_vector_similarity_stats(vector, vector)
                with self.assertRaises(ValueError):
                    fvs.compute_bootstrapped_similarity_stats(vector, vector, 2, 3)
        for x, y in [([], [1.0]), ([1.0, 2.0], [1.0])]:
            with self.assertRaisesRegex(ValueError, "equal lengths"):
                fvs.compute_vector_similarity_stats(x, y)
            with self.assertRaisesRegex(ValueError, "equal lengths"):
                fvs.compute_bootstrapped_similarity_stats(x, y, 2, 3)

    def test_rejects_unknown_or_nonstring_measure_names(self):
        for measure in ["", "pearson", "ALL", True, 1, [], {}]:
            with self.subTest(measure=measure):
                with self.assertRaises(ValueError):
                    fvs.compute_vector_similarity_stats(X, Y, measure)
                with self.assertRaises(ValueError):
                    fvs.compute_bootstrapped_similarity_stats(X, Y, 31, 7, measure)

    def test_rejects_invalid_seeds(self):
        for seed in [-1, 1.0, 2**64, True, False, "1", [], {}, complex(1, 0)]:
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, "seed"):
                    fvs.compute_vector_similarity_stats(X, Y, seed=seed)
                with self.assertRaisesRegex(ValueError, "seed"):
                    fvs.compute_bootstrapped_similarity_stats(X, Y, 31, 7, seed=seed)

    def test_rejects_nonpositive_or_noninteger_bootstrap_sizes(self):
        for name in ["sample_size", "number_of_bootstraps"]:
            for value in [None, 0, -1, 1.0, 2**100, True, False, "2", [], complex(2, 0)]:
                with self.subTest(name=name, value=value):
                    options = dict(sample_size=31, number_of_bootstraps=7)
                    options[name] = value
                    with self.assertRaisesRegex(ValueError, name):
                        fvs.compute_bootstrapped_similarity_stats(X, Y, **options)

    def test_confidence_level_must_be_finite_real_and_strictly_between_zero_and_one(self):
        invalid = [0, -0.0, 1, -0.1, 1.1, True, False, "0.95", [], {},
                   math.nan, math.inf, -math.inf, complex(0.95, 0)]
        for confidence in invalid:
            with self.subTest(confidence=confidence):
                with self.assertRaisesRegex(ValueError, "confidence_level"):
                    fvs.compute_bootstrapped_similarity_stats(
                        X, Y, 31, 7, confidence_level=confidence)
        for confidence in [float.fromhex("0x0.0000000000001p-1022"), 0.5,
                           0.9999999999999999]:
            self.assert_bootstrap_matches_json(
                X, Y, seed=42, confidence_level=confidence)

    def test_concurrent_native_calls_replay_exactly(self):
        def evaluate(_):
            return (
                fvs.compute_vector_similarity_stats(X, Y, seed=91),
                fvs.compute_bootstrapped_similarity_stats(
                    X, Y, 31, 7, seed=91, confidence_level=0.9),
            )

        expected = evaluate(0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            actual = list(executor.map(evaluate, range(6)))
        self.assertEqual(actual, [expected] * 6)


@unittest.skipIf(np is None, "NumPy is optional")
class NativeNumpyStatsTests(NativeStatsAssertions, unittest.TestCase):
    def test_numpy_layouts_dtypes_and_unused_nonfinite_storage(self):
        for dtype in [np.float32, np.float64]:
            x = np.asarray(X, dtype=dtype) / 7
            y = np.asarray(Y, dtype=dtype) / 11
            backing_x = np.full(2 * len(x), np.nan, dtype=dtype)
            backing_y = np.full(2 * len(y), np.inf, dtype=dtype)
            backing_x[::2] = x
            backing_y[::2] = y
            other_endian = ">" if sys.byteorder == "little" else "<"
            endian_dtype = np.dtype(dtype).newbyteorder(other_endian)
            fixtures = [
                (x, y), (x[::-1], y[::-1]), (x[::3], y[::3]),
                (backing_x[::2], backing_y[::2]),
                (x.astype(endian_dtype), y.astype(endian_dtype)),
            ]
            for left, right in fixtures:
                with self.subTest(dtype=left.dtype, strides=left.strides):
                    self.assert_pair_matches_json(left, right, seed=42)
                    self.assert_bootstrap_matches_json(
                        left, right, seed=42, confidence_level=0.9)

    def test_numpy_integer_options_and_float_confidence(self):
        expected = fvs.compute_vector_similarity_stats(X, Y, seed=2**64 - 1)
        self.assertEqual(fvs.compute_vector_similarity_stats(
            X, Y, seed=np.uint64(2**64 - 1)), expected)
        expected = fvs.compute_bootstrapped_similarity_stats(
            X, Y, 31, 7, seed=91, confidence_level=float(np.float32(0.9)))
        self.assertEqual(fvs.compute_bootstrapped_similarity_stats(
            X, Y, np.int64(31), np.uint32(7),
            seed=np.int64(91), confidence_level=np.float32(0.9)), expected)

    def test_numpy_rejects_boolean_complex_and_wrong_rank_inputs(self):
        other_endian = ">" if sys.byteorder == "little" else "<"
        invalid = [
            np.asarray([True, False]), np.asarray([1 + 0j, 2 + 0j]),
            np.asarray(["1", "2"]), np.asarray([[1.0], [2.0]]),
            np.asarray(1.0), np.empty((0, 2)),
            np.empty((0, 2), dtype=other_endian + "f8"),
            [np.bool_(True), 1.0], [np.complex128(1), 2.0],
            np.asarray([np.bool_(True), 1.0], dtype=object),
            np.asarray([np.complex128(1), 2.0], dtype=object),
        ]
        for vector in invalid:
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    fvs.compute_vector_similarity_stats(vector, vector)
                with self.assertRaises(ValueError):
                    fvs.compute_bootstrapped_similarity_stats(vector, vector, 2, 3)
        for option in [np.bool_(True), np.complex128(1), np.float64(1.0)]:
            with self.subTest(option=option):
                with self.assertRaises(ValueError):
                    fvs.compute_vector_similarity_stats(X, Y, seed=option)
                with self.assertRaises(ValueError):
                    fvs.compute_bootstrapped_similarity_stats(
                        X, Y, option, 7, seed=42)
        for confidence in [np.bool_(True), np.complex128(0.9)]:
            with self.assertRaises(ValueError):
                fvs.compute_bootstrapped_similarity_stats(
                    X, Y, 31, 7, confidence_level=confidence)

    def test_empty_numpy_vectors_keep_one_dimensional_schema(self):
        other_endian = ">" if sys.byteorder == "little" else "<"
        for dtype in ["f4", "f8", other_endian + "f4", other_endian + "f8"]:
            empty = np.empty((0,), dtype=dtype)
            self.assert_pair_matches_json(empty, empty, seed=42)
            self.assert_bootstrap_matches_json(
                empty, empty, seed=42, confidence_level=0.9)


if __name__ == "__main__":
    unittest.main()
