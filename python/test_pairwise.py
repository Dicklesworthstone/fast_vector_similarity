"""Square native matrices against scalar scores and independent distances."""

import concurrent.futures
import math
import unittest
from array import array

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


MEASURES = (
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d",
    "normalized_mutual_information", "cosine_similarity", "distance_correlation",
)


def fixture(count=5, dimensions=43):
    return [[float((col * col + (row + 3) * col + 7 * row) % 29)
             for col in range(dimensions)] for row in range(count)]


def stream_seed(seed, stream, index):
    mask = (1 << 64) - 1

    def mix(value):
        value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & mask
        value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & mask
        return value ^ (value >> 31)

    return mix(mix(seed ^ stream) ^ ((index + 0x9e3779b97f4a7c15) & mask))


def pair_seed(seed, smaller, larger):
    return stream_seed(stream_seed(seed, 0x7061697277697365, smaller),
                       0x42415443485f524f, larger)


def cosine_reference(x, y):
    scale_x = max(map(abs, x), default=0.0)
    scale_y = max(map(abs, y), default=0.0)
    if not scale_x or not scale_y:
        return math.nan
    x = [value / scale_x for value in x]
    y = [value / scale_y for value in y]
    return min(1.0, max(-1.0, math.fsum(a * b for a, b in zip(x, y))
                       / math.sqrt(math.fsum(a * a for a in x))
                       / math.sqrt(math.fsum(b * b for b in y))))


class PairwiseTests(unittest.TestCase):
    def assert_score(self, actual, expected):
        if expected is None or math.isnan(expected):
            self.assertTrue(math.isnan(actual))
        else:
            self.assertAlmostEqual(actual, expected, delta=3e-14)

    def assert_matrix(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for row, reference in zip(actual, expected):
            self.assertEqual(len(row), len(reference))
            for value, expected_value in zip(row, reference):
                self.assert_score(value, expected_value)

    def test_all_measures_match_scalar_upper_pairs_and_preserve_exact_symmetry(self):
        rows = fixture()
        before = [row[:] for row in rows]
        seed = 0x76543210fedcba98
        for measure in MEASURES:
            with self.subTest(measure=measure):
                similarities = fvs.pairwise_similarity(rows, measure, seed=seed)
                distances = fvs.pairwise_distances(rows, measure, seed=seed)
                self.assertEqual(len(similarities), len(rows))
                self.assertTrue(all(len(row) == len(rows) for row in similarities))
                for i in range(len(rows)):
                    self.assertEqual(distances[i][i], 0.0)
                    self.assertEqual(math.copysign(1.0, distances[i][i]), 1.0)
                    for j in range(i, len(rows)):
                        score = fvs.compute_vector_similarity_stats(
                            rows[i], rows[j], measure, seed=pair_seed(seed, i, j))[measure]
                        self.assert_score(similarities[i][j], score)
                        self.assertEqual(similarities[i][j], similarities[j][i])
                        if i != j:
                            expected = None if score is None else max(0.0, 1.0 - score)
                            self.assert_score(distances[i][j], expected)
                            self.assertEqual(distances[i][j], distances[j][i])
                            self.assertGreaterEqual(distances[i][j], 0.0)
        self.assertEqual(rows, before)

    def test_known_cosine_and_rank_distances(self):
        rows = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 1.0]]
        expected = [[0.0 if i == j else max(0.0, 1.0 - cosine_reference(x, y))
                     for j, y in enumerate(rows)] for i, x in enumerate(rows)]
        self.assert_matrix(fvs.pairwise_distances(rows), expected)
        ranks = [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [1.0, 3.0, 2.0, 4.0]]
        for measure, a, b in [("kendall_tau", 1.0 / 3.0, 5.0 / 3.0),
                               ("spearman_rho", 0.2, 1.8)]:
            self.assert_matrix(fvs.pairwise_distances(ranks, measure),
                               [[0.0, 2.0, a], [2.0, 0.0, b], [a, b, 0.0]])

    def test_actual_self_statistics_and_undefined_pairs_are_not_fabricated(self):
        rows = [[0.0] * 6, [1.0] * 6, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]
        for measure in MEASURES:
            similarities = fvs.pairwise_similarity(rows, measure, seed=19)
            distances = fvs.pairwise_distances(rows, measure, seed=19)
            for i, row in enumerate(rows):
                score = fvs.compute_vector_similarity_stats(
                    row, row, measure, seed=pair_seed(19, i, i))[measure]
                self.assert_score(similarities[i][i], score)
                self.assertEqual(distances[i][i], 0.0)
                for j in range(i + 1, len(rows)):
                    expected = math.nan if math.isnan(similarities[i][j]) else max(0.0, 1.0 - similarities[i][j])
                    self.assert_score(distances[i][j], expected)
        self.assertTrue(math.isnan(fvs.pairwise_distances(rows)[0][1]))
        self.assertEqual(fvs.pairwise_similarity(rows, "distance_correlation")[0][0], 0.0)

    def test_empty_singleton_and_zero_coordinate_inputs(self):
        for measure in MEASURES:
            self.assertEqual(fvs.pairwise_similarity([], measure), [])
            self.assertEqual(fvs.pairwise_distances([], measure), [])
            self.assertEqual(fvs.pairwise_distances([[7.0]], measure), [[0.0]])
            for count in [1, 3]:
                similarities = fvs.pairwise_similarity([[]] * count, measure)
                distances = fvs.pairwise_distances([[]] * count, measure)
                self.assertTrue(all(math.isnan(value) for row in similarities for value in row))
                for i in range(count):
                    for j in range(count):
                        self.assert_score(distances[i][j], 0.0 if i == j else math.nan)

    def test_rejects_bad_arrays_and_options_before_empty_shortcuts(self):
        for function in [fvs.pairwise_similarity, fvs.pairwise_distances]:
            for rows in [None, [1.0, 2.0], [[1.0], [2.0, 3.0]],
                         [[math.nan]], [[math.inf]], [[-math.inf]],
                         [[True]], [[1 + 0j]], [["1"]]]:
                with self.subTest(function=function.__name__, rows=rows):
                    with self.assertRaises(ValueError):
                        function(rows)
            for measure in ["all", "unknown", "Cosine_Similarity"]:
                with self.assertRaises(ValueError):
                    function([], measure)
            for seed in [-1, 2 ** 64, True, 1.5, "1", 1 + 0j]:
                with self.assertRaises(ValueError):
                    function([], seed=seed)
            self.assertEqual(function([], seed=0), [])
            self.assertEqual(function([], seed=2 ** 64 - 1), [])

    def test_seeded_random_measures_replay_and_are_safe_for_concurrent_calls(self):
        rows = fixture(3, 1013)
        for measure in ["approximate_distance_correlation", "jensen_shannon_dependency_measure"]:
            expected = fvs.pairwise_similarity(rows, measure, seed=719)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(fvs.pairwise_similarity, rows, measure, seed=719)
                           for _ in range(2)]
                for future in futures:
                    self.assertEqual(future.result(), expected)
            for i in range(3):
                for j in range(i, 3):
                    score = fvs.compute_vector_similarity_stats(
                        rows[i], rows[j], measure, seed=pair_seed(719, i, j))[measure]
                    self.assert_score(expected[i][j], score)
                    self.assertEqual(expected[i][j], expected[j][i])
            different = fvs.pairwise_similarity(rows, measure, seed=720)
            self.assertTrue(any(expected[i][j] != different[i][j]
                                for i in range(3) for j in range(i + 1, 3)))
            unseeded = fvs.pairwise_similarity(rows, measure)
            self.assertEqual(unseeded, list(map(list, zip(*unseeded))))

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_numpy_layouts_types_and_source_ownership(self):
        rows = np.array(fixture(4, 31))
        padded = np.full((8, 62), np.nan)
        padded[::2, ::2] = rows
        for measure in MEASURES:
            expected = fvs.pairwise_similarity(rows.tolist(), measure, seed=381)
            for values in [rows, rows.astype(np.float32), np.asfortranarray(rows),
                           padded[::2, ::2], rows[::-1, ::-1].copy()[::-1, ::-1],
                           rows.astype(">f8"), rows.astype(np.int64)]:
                before = values.copy()
                self.assert_matrix(fvs.pairwise_similarity(values, measure, seed=381), expected)
                np.testing.assert_array_equal(values, before)
        for function in [fvs.pairwise_similarity, fvs.pairwise_distances]:
            for invalid in [np.ones(3), np.ones((1, 1, 1)), np.array([[True]]),
                            np.array([[1 + 0j]]), [[np.bool_(True)]], [[np.complex128(1)]],
                            np.array([[True]], dtype=object)]:
                with self.assertRaises(ValueError):
                    function(invalid)
            for seed in [np.bool_(True), np.float64(1.5), np.complex128(1)]:
                with self.assertRaises(ValueError):
                    function([], seed=seed)
            self.assertEqual(function(np.empty((0, 7))), [])
        # Native standard-library floating buffers need no NumPy dependency.
        self.assert_matrix(fvs.pairwise_distances([array("f", [1.0, 0.0]), array("d", [0.0, 1.0])]),
                           [[0.0, 1.0], [1.0, 0.0]])

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_precomputed_clustering_matrix_and_independent_silhouette(self):
        rows = [[1.0, 0.0], [1.0, 0.1], [-1.0, 0.0], [-1.0, -0.1]]
        distances = np.asarray(fvs.pairwise_distances(rows), dtype=float)
        self.assertEqual(distances.shape, (4, 4))
        np.testing.assert_array_equal(distances, distances.T)
        np.testing.assert_array_equal(np.diag(distances), np.zeros(4))
        self.assertTrue(np.isfinite(distances).all())
        self.assertTrue((distances >= 0.0).all())
        # Independent silhouette definition for two two-point clusters.
        silhouettes = []
        for i in range(4):
            a = distances[i, i ^ 1]
            others = [j for j in range(4) if j // 2 != i // 2]
            b = sum(distances[i, j] for j in others) / len(others)
            silhouettes.append((b - a) / max(a, b))
        expected = sum(silhouettes) / 4
        self.assertGreater(expected, 0.99)
        try:
            from sklearn.metrics import silhouette_score
        except ImportError:
            return  # The structural and independent oracle checks still run.
        self.assertAlmostEqual(silhouette_score(distances, [0, 0, 1, 1], metric="precomputed"),
                               expected, delta=1e-14)


if __name__ == "__main__":
    unittest.main()
