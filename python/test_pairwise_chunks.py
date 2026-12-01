"""Bounded pairwise traversal can feed disk-backed consumers incrementally."""

import concurrent.futures
import inspect
import math
import os
import struct
import tempfile
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


MEASURES = (
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d",
    "normalized_mutual_information", "cosine_similarity", "distance_correlation",
    "pearson_correlation",
)


def fixture(rows=7, dimensions=31):
    return [[float((c * c + (r + 3) * c + 7 * r) % 29 - 14)
             for c in range(dimensions)] for r in range(rows)]


def upper_triangle(matrix):
    return [matrix[i][j] for i in range(len(matrix)) for j in range(i + 1, len(matrix))]


class PairwiseChunksTests(unittest.TestCase):
    def assert_bits(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            if math.isnan(b):
                self.assertTrue(math.isnan(a))
            else:
                self.assertEqual(struct.pack("<d", a), struct.pack("<d", b))

    def consume(self, stream, expected, chunk_size):
        self.assertIsInstance(stream, fvs.PairwiseChunks)
        self.assertIs(iter(stream), stream)
        self.assertEqual(stream.total_pairs, len(expected))
        self.assertEqual(stream.chunk_size, chunk_size)
        offset = 0
        for start, values in stream:
            self.assertEqual(start, offset)
            self.assertIsInstance(values, list)
            self.assertEqual(len(values), min(chunk_size, len(expected) - start))
            self.assert_bits(values, expected[start:start + len(values)])
            offset += len(values)
            self.assertEqual(stream.offset, offset)
        self.assertEqual(offset, len(expected))
        self.assertEqual(stream.offset, len(expected))
        for _ in range(2):
            with self.assertRaises(StopIteration):
                next(stream)

    def test_known_order_default_size_and_empty_results(self):
        rows = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
        self.consume(fvs.pairwise_similarity_chunks(rows, chunk_size=2),
                     [0.0, -1.0, 0.0], 2)
        self.consume(fvs.pairwise_distances_chunks(rows), [1.0, 2.0, 1.0], 65536)
        for function in (fvs.pairwise_similarity_chunks, fvs.pairwise_distances_chunks):
            self.assertEqual(inspect.signature(function).parameters["chunk_size"].default, 65536)
            for measure in MEASURES:
                for rows in ([], [[]], [[1.0] * 6]):
                    self.consume(function(rows, measure, chunk_size=3), [], 3)

    def test_all_metrics_and_irregular_chunks_match_square_outputs_bit_for_bit(self):
        rows = fixture()
        for measure in MEASURES:
            for square, chunks in [
                (fvs.pairwise_similarity, fvs.pairwise_similarity_chunks),
                (fvs.pairwise_distances, fvs.pairwise_distances_chunks),
            ]:
                expected = upper_triangle(square(rows, measure, seed=42))
                for size in (1, 4, 16, 64):
                    with self.subTest(measure=measure, size=size, function=chunks.__name__):
                        self.consume(chunks(rows, measure, seed=42, chunk_size=size), expected, size)
        for rows in ([[], [], []], [[0.0] * 6] * 3):
            for measure in MEASURES:
                expected = upper_triangle(fvs.pairwise_similarity(rows, measure, seed=7))
                self.consume(fvs.pairwise_similarity_chunks(rows, measure, seed=7, chunk_size=2),
                             expected, 2)

    def test_inputs_are_snapshotted_and_returned_lists_are_independent(self):
        rows = fixture()
        expected = fvs.pairwise_similarity_condensed(rows, "spearman_rho", seed=17)
        stream = fvs.pairwise_similarity_chunks(rows, "spearman_rho", seed=17, chunk_size=4)
        for row in rows:
            row[:] = [math.nan] * len(row)
        offset, first = next(stream)
        self.assertEqual(offset, 0)
        self.assert_bits(first, expected[:4])
        first[:] = [123.0] * len(first)
        remainder = []
        for offset, values in stream:
            self.assertEqual(offset, 4 + len(remainder))
            remainder.extend(values)
        self.assert_bits(remainder, expected[4:])

    def test_random_metrics_replay_large_samples_in_concurrent_iterators(self):
        rows = fixture(5, 1013)
        for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
            for seed in (0, 17, 2**64 - 1):
                expected = upper_triangle(fvs.pairwise_similarity(rows, measure, seed=seed))

                def evaluate(size):
                    return [value for _, values in fvs.pairwise_similarity_chunks(
                        rows, measure, seed=seed, chunk_size=size) for value in values]

                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                    results = list(executor.map(evaluate, (1, 3, 7)))
                for result in results:
                    self.assert_bits(result, expected)

    def test_invalid_inputs_fail_at_creation_before_iteration(self):
        for function in (fvs.pairwise_similarity_chunks, fvs.pairwise_distances_chunks):
            for rows in ([[1.0, math.nan]], [[math.inf]], [[True]], [[1 + 0j]],
                         [[1.0, 2.0], [1.0]], [1.0, 2.0], "12"):
                with self.subTest(function=function.__name__, rows=rows):
                    with self.assertRaises(ValueError):
                        function(rows)
            for size in (0, -1, True, False, 1.0, 1.5, 1 + 0j, None, "2", 2**63, 2**100):
                with self.subTest(function=function.__name__, size=size):
                    with self.assertRaises(ValueError):
                        function([], chunk_size=size)
            for seed in (-1, True, 1.5, 2**64, "1"):
                with self.assertRaises(ValueError):
                    function([], seed=seed)
            for measure in ("all", "unknown"):
                with self.assertRaises(ValueError):
                    function([], measure)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_array_layouts_and_caller_mutation_preserve_owned_results(self):
        rows = np.asarray(fixture())
        padded = np.full((14, 62), np.nan)
        padded[::2, ::2] = rows
        layouts = [np.asfortranarray(rows), rows.astype(np.float32),
                   rows[::-1, ::-1].copy()[::-1, ::-1], padded[::2, ::2],
                   rows.astype(">f8")]
        for measure in MEASURES:
            expected = fvs.pairwise_similarity_condensed(rows, measure, seed=31)
            for layout in layouts:
                stream = fvs.pairwise_similarity_chunks(layout, measure, seed=31, chunk_size=np.int64(4))
                self.consume(stream, expected, 4)
        owned = rows.copy()
        stream = fvs.pairwise_similarity_chunks(owned, "spearman_rho", chunk_size=4)
        expected = fvs.pairwise_similarity_condensed(owned, "spearman_rho")
        owned.fill(np.nan)
        self.consume(stream, expected, 4)
        for size in (np.bool_(True), np.float64(2.0), np.complex128(2.0)):
            with self.assertRaises(ValueError):
                fvs.pairwise_similarity_chunks([], chunk_size=size)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_chunks_can_write_and_reopen_a_disk_backed_condensed_result(self):
        rows = np.asarray(fixture(17, 13))
        expected = np.asarray(fvs.pairwise_distances_condensed(rows, seed=71))
        stream = fvs.pairwise_distances_chunks(rows, seed=71, chunk_size=11)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "pairwise.f64")
            output = np.memmap(path, mode="w+", dtype=np.float64, shape=(stream.total_pairs,))
            for offset, values in stream:
                self.assertLessEqual(len(values), 11)
                output[offset:offset + len(values)] = values
            output.flush()
            del output
            restored = np.memmap(path, mode="r", dtype=np.float64, shape=expected.shape)
            np.testing.assert_array_equal(restored, expected)
            del restored


if __name__ == "__main__":
    unittest.main()
