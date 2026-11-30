"""Batched streaming search against independent full-score ranking oracles."""

from array import array
import concurrent.futures
import json
import math
import random
import sys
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
)


def fixture(dimensions=31):
    queries = [[float((i * i + (row + 3) * i + 7 * row) % 19 - 9)
                for i in range(dimensions)] for row in range(3)]
    queries.append([0.0] * dimensions)
    rows = [[float((i * (row + 7) + i * i + 5 * row) % 29 - 14)
             for i in range(dimensions)] for row in range(11)]
    rows[0] = queries[0][:]
    rows[2] = [0.0] * dimensions
    rows[4] = [3.0] * dimensions
    rows[8] = queries[0][:]
    return queries, rows


def batch_matches(queries, rows, k, measure, seed):
    result = []
    for query in queries:
        params = dict(query=query, candidates=rows, similarity_measure=measure, seed=seed)
        scores = json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(params)))["scores"]
        finite = [(index, score) for index, score in enumerate(scores)
                  if score is not None and math.isfinite(score)]
        result.append(sorted(finite, key=lambda match: (-match[1], match[0]))[:k])
    return result


class StreamingManyTests(unittest.TestCase):
    def test_every_measure_matches_independently_sorted_scores_after_each_block(self):
        queries, rows = fixture()
        for measure in MEASURES:
            for seed in [0, 2**64 - 1]:
                for partition in [[11], [0, 1, 0, 3, 2, 0, 5, 0]]:
                    with self.subTest(measure=measure, seed=seed, partition=partition):
                        stream = fvs.StreamingTopKMany(queries, 5, measure, seed=seed)
                        self.assertEqual(len(stream), len(queries))
                        self.assertEqual(stream.matches(), [[] for _ in queries])
                        self.assertEqual(stream.rows_seen, 0)
                        offset = 0
                        for count in partition:
                            self.assertIsNone(stream.add_block(rows[offset:offset + count]))
                            offset += count
                            self.assertEqual(stream.rows_seen, offset)
                            self.assertEqual(stream.matches(), batch_matches(
                                queries, rows[:offset], 5, measure, seed))
                        self.assertEqual(offset, len(rows))
                        self.assertEqual(stream.dimensions, len(queries[0]))
                        self.assertEqual(stream.k, 5)
                        self.assertEqual(stream.similarity_measure, measure)

    def test_query_order_grouping_and_single_query_path_keep_seeded_results(self):
        queries, rows = fixture()
        for measure in ["cosine_similarity", "spearman_rho",
                        "normalized_mutual_information", "jensen_shannon_dependency_measure"]:
            for k in [0, 1, 7, sys.maxsize]:
                expected = batch_matches(queries, rows, k, measure, 17)

                def search(group):
                    stream = fvs.StreamingTopKMany(group, k, measure, seed=17)
                    for block in [rows[:2], [], rows[2:7], rows[7:]]:
                        stream.add_block(block)
                    return stream.matches()

                with self.subTest(measure=measure, k=k):
                    self.assertEqual(search(queries), expected)
                    self.assertEqual(search(queries[::-1]), expected[::-1])
                    self.assertEqual(search(queries[:1]) + search(queries[1:]), expected)
                    for i, query in enumerate(queries):
                        single = fvs.StreamingTopK(query, k, measure, seed=17)
                        single.add_block(rows)
                        self.assertEqual(single.matches(), expected[i])

    def test_ties_undefined_rows_and_results_keep_original_ids_and_query_order(self):
        queries = [[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]]
        stream = fvs.StreamingTopKMany(queries, 2)
        self.assertEqual(stream.similarity_measure, "cosine_similarity")
        stream.add_block([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
        first = stream.matches()
        self.assertEqual(first, [[(1, 1.0), (2, -1.0)], [(2, 1.0), (1, -1.0)], []])
        stream.add_block([[2.0, 0.0], [0.0, 0.0], [-2.0, 0.0]])
        expected = [[(1, 1.0), (3, 1.0)], [(2, 1.0), (5, 1.0)], []]
        self.assertEqual(stream.rows_seen, 6)
        self.assertEqual(stream.matches(), expected)
        self.assertEqual(first, [[(1, 1.0), (2, -1.0)], [(2, 1.0), (1, -1.0)], []])
        returned = stream.matches()
        returned[0].clear()
        returned.append([(999, 99.0)])
        self.assertEqual(stream.matches(), expected)

    def test_queries_are_snapshots_and_each_block_is_converted_once(self):
        queries, rows = fixture()
        logical_queries = [row[:] for row in queries]
        stream = fvs.StreamingTopKMany(queries, 7, "spearman_rho", seed=42)
        for query in queries:
            query[:] = [93.0] * len(query)
        conversions = [0]

        class CountingReal:
            def __init__(self, value):
                self.value = value

            def __float__(self):
                conversions[0] += 1
                return self.value

        block = [[CountingReal(value) for value in row] for row in rows[:5]]
        stream.add_block(block)
        self.assertEqual(conversions[0], 5 * len(rows[0]))
        for row in block:
            for item in row:
                item.value = 0.0
        stream.add_block(rows[5:])
        self.assertEqual(stream.matches(), batch_matches(
            logical_queries, rows, 7, "spearman_rho", 42))

    def test_builtin_float_buffers_keep_logical_matrix_shapes(self):
        queries = [[3.0, 2.0, 1.0], [1.0, 3.0, 2.0]]
        rows = [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [3.0, 2.0, 1.0]]
        query_data = array("f", [value for row in queries for value in row])
        row_data = array("d", [value for row in rows for value in row])
        query_buffer = memoryview(query_data).cast("B").cast("f", shape=(2, 3))
        row_buffer = memoryview(row_data).cast("B").cast("d", shape=(3, 3))
        stream = fvs.StreamingTopKMany(query_buffer, 3, None, seed=0)
        stream.add_block(row_buffer)
        self.assertEqual(stream.matches(), batch_matches(
            queries, rows, 3, "cosine_similarity", 0))

    def test_invalid_blocks_are_transactional_including_empty_queries_and_zero_k(self):
        query_sets = [[[1.0, 2.0], [2.0, 1.0]], []]
        invalid = [
            None, "bad", {}, [1.0, 2.0], [[1.0]], [[1.0, 2.0, 3.0]],
            [[1.0, 2.0], [2.0]], [[True, 2.0]], [[1.0, complex(2, 0)]],
            [[1.0, math.nan]], [[1.0, math.inf]],
            [[1.0, 2.0], [1.0, -math.inf]],
        ]
        for queries in query_sets:
            for k in [0, 3]:
                stream = fvs.StreamingTopKMany(queries, k, dimensions=2)
                stream.add_block([[1.0, 2.0]])
                expected = stream.matches()
                for block in invalid:
                    with self.subTest(queries=len(queries), k=k, block=block):
                        with self.assertRaises(ValueError):
                            stream.add_block(block)
                        self.assertEqual(stream.rows_seen, 1)
                        self.assertEqual(stream.matches(), expected)
                stream.add_block([])
                stream.add_block([[2.0, 4.0]])
                self.assertEqual(stream.rows_seen, 2)
                self.assertEqual(stream.matches(), batch_matches(
                    queries, [[1.0, 2.0], [2.0, 4.0]], k, "cosine_similarity", None))

    def test_empty_query_schema_and_zero_dimensional_queries(self):
        empty = fvs.StreamingTopKMany([], 3, dimensions=7)
        self.assertEqual(len(empty), 0)
        self.assertFalse(empty)
        self.assertEqual(empty.dimensions, 7)
        empty.add_block([[1.0] * 7, [2.0] * 7])
        self.assertEqual(empty.rows_seen, 2)
        self.assertEqual(empty.matches(), [])
        for measure in MEASURES:
            for queries in [[], [[], [], []]]:
                stream = fvs.StreamingTopKMany(queries, 5, measure)
                self.assertEqual(stream.dimensions, 0)
                stream.add_block([])
                stream.add_block([[], []])
                self.assertEqual(stream.rows_seen, 2)
                self.assertEqual(stream.matches(), [[] for _ in queries])

    def test_invalid_queries_and_options_are_rejected_before_searching(self):
        for queries in [None, 1.0, "12", {}, [1.0, 2.0], [[True, False]],
                        [[1.0], [1.0, 2.0]], [[1.0, math.nan]],
                        [[1.0, math.inf]], [[1.0, complex(2, 0)]]]:
            with self.subTest(queries=queries):
                with self.assertRaises(ValueError):
                    fvs.StreamingTopKMany(queries, 0)
        for value in [None, -1, 1.0, True, False, 2**100, "2", [], complex(2, 0)]:
            with self.subTest(k=value):
                with self.assertRaises(ValueError):
                    fvs.StreamingTopKMany([], value)
            if value is not None:
                with self.subTest(dimensions=value):
                    with self.assertRaises(ValueError):
                        fvs.StreamingTopKMany([], 0, dimensions=value)
        for seed in [-1, 1.0, True, False, 2**64, "1", [], complex(1, 0)]:
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    fvs.StreamingTopKMany([], 0, seed=seed)
        for measure in ["all", "unknown", ""]:
            with self.assertRaises(ValueError):
                fvs.StreamingTopKMany([], 0, measure)
        with self.assertRaises(ValueError):
            fvs.StreamingTopKMany([[1.0, 2.0]], 0, dimensions=3)

    def test_configuration_and_progress_are_read_only(self):
        stream = fvs.StreamingTopKMany([[1.0, 2.0]], 3)
        for name, value in [("rows_seen", 5), ("dimensions", 4),
                            ("k", 1), ("similarity_measure", "spearman_rho")]:
            with self.subTest(name=name):
                with self.assertRaises(AttributeError):
                    setattr(stream, name, value)

    def test_seeded_random_sampling_keeps_global_ids_and_query_streams(self):
        rng = random.Random(102901)
        queries = [[rng.uniform(-3.0, 3.0) for _ in range(1007)] for _ in range(2)]
        rows = [[0.0] * 1007]
        rows += [[rng.uniform(-2.0, 2.0) for _ in range(1007)] for _ in range(3)]
        for measure in ["approximate_distance_correlation", "jensen_shannon_dependency_measure"]:
            expected = batch_matches(queries, rows, 5, measure, 2**64 - 1)
            for partition in [[4], [1, 0, 2, 1]]:
                stream = fvs.StreamingTopKMany(queries, 5, measure, seed=2**64 - 1)
                offset = 0
                for count in partition:
                    stream.add_block(rows[offset:offset + count])
                    offset += count
                with self.subTest(measure=measure, partition=partition):
                    self.assertEqual(stream.rows_seen, len(rows))
                    self.assertEqual(stream.matches(), expected)

    def test_independent_instances_can_search_concurrently(self):
        queries, rows = fixture()
        measure = "jensen_shannon_dependency_measure"
        expected = batch_matches(queries, rows, 5, measure, 91)

        def search(_):
            stream = fvs.StreamingTopKMany(queries, 5, measure, seed=91)
            for block in [rows[:1], [], rows[1:5], rows[5:]]:
                stream.add_block(block)
            return stream.rows_seen, stream.matches()

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            actual = list(executor.map(search, range(6)))
        self.assertEqual(actual, [(len(rows), expected)] * 6)


@unittest.skipIf(np is None, "NumPy is optional")
class StreamingManyNumpyTests(unittest.TestCase):
    def test_layouts_byte_order_and_released_source_storage(self):
        queries, rows = fixture()

        def reversed_strided(values, dtype):
            dense = np.asarray(values, dtype=dtype) / 7
            backing = np.full((2 * dense.shape[0], 2 * dense.shape[1]), np.nan, dtype=dtype)
            backing[::2, ::2] = dense
            return backing[::2, ::2][::-1, ::-1]

        endian = ">" if sys.byteorder == "little" else "<"
        layouts = [
            lambda values, dtype: np.asarray(values, dtype=dtype) / 7,
            lambda values, dtype: np.asfortranarray(np.asarray(values, dtype=dtype) / 7),
            reversed_strided,
            lambda values, dtype: (np.asarray(values, dtype=dtype) / 7).astype(
                np.dtype(dtype).newbyteorder(endian)),
        ]
        for dtype in [np.float32, np.float64]:
            for layout in layouts:
                for measure in ["cosine_similarity", "spearman_rho",
                                "normalized_mutual_information"]:
                    source_queries = layout(queries, dtype)
                    source_rows = layout(rows, dtype)
                    expected = batch_matches(
                        source_queries.tolist(), source_rows.tolist(), 5, measure, 42)
                    stream = fvs.StreamingTopKMany(source_queries, 5, measure, seed=42)
                    source_queries[:] = 99.0
                    stream.add_block(source_rows[:0])
                    stream.add_block(source_rows[:5])
                    source_rows[:5] = 77.0
                    stream.add_block(source_rows[5:])
                    source_rows[:] = 13.0
                    with self.subTest(dtype=dtype, strides=source_rows.strides, measure=measure):
                        self.assertEqual(stream.rows_seen, len(rows))
                        self.assertEqual(stream.matches(), expected)

    def test_empty_shapes_and_array_schema_are_preserved(self):
        endian = ">" if sys.byteorder == "little" else "<"
        for dtype in ["f4", "f8", endian + "f4", endian + "f8", "i4"]:
            stream = fvs.StreamingTopKMany(np.empty((0, 3), dtype=dtype), 4)
            self.assertEqual(stream.dimensions, 3)
            stream.add_block(np.ones((2, 3), dtype=dtype))
            self.assertEqual(stream.rows_seen, 2)
            self.assertEqual(stream.matches(), [])
            with self.assertRaises(ValueError):
                stream.add_block(np.empty((0, 2), dtype=dtype))
            with self.assertRaises(ValueError):
                fvs.StreamingTopKMany(np.empty((0, 3), dtype=dtype), 4, dimensions=2)
            with self.assertRaises(ValueError):
                fvs.StreamingTopKMany(np.empty((0,), dtype=dtype), 4)
            zero = fvs.StreamingTopKMany(np.empty((3, 0), dtype=dtype), 4)
            zero.add_block(np.empty((2, 0), dtype=dtype))
            self.assertEqual(len(zero), 3)
            self.assertEqual(zero.rows_seen, 2)
            self.assertEqual(zero.matches(), [[], [], []])

    def test_numpy_invalid_types_never_mutate_state(self):
        stream = fvs.StreamingTopKMany([[1.0, 2.0], [2.0, 1.0]], 2)
        stream.add_block([[1.0, 2.0]])
        expected = stream.matches()
        for block in [np.array([[True, False]]), np.array([[1 + 0j, 2 + 0j]]),
                      np.array([[1.0, math.nan]]), np.array([[1.0, math.inf]]),
                      np.array([[np.bool_(True), 2.0]], dtype=object),
                      np.array([[1.0, np.complex128(2)]], dtype=object)]:
            with self.subTest(dtype=block.dtype):
                with self.assertRaises(ValueError):
                    stream.add_block(block)
                self.assertEqual(stream.rows_seen, 1)
                self.assertEqual(stream.matches(), expected)
                with self.assertRaises(ValueError):
                    fvs.StreamingTopKMany(block, 0)
        for value in [np.bool_(True), np.complex128(1), np.float64(1.0)]:
            with self.subTest(value=value):
                for options in [dict(k=value), dict(k=0, seed=value),
                                dict(k=0, dimensions=value)]:
                    with self.assertRaises(ValueError):
                        fvs.StreamingTopKMany([], **options)
        valid = fvs.StreamingTopKMany(
            [[1.0, 2.0]], np.int64(2), seed=np.uint64(2**64 - 1), dimensions=np.int64(2))
        valid.add_block([[1.0, 2.0]])
        self.assertEqual([index for index, _ in valid.matches()[0]], [0])


if __name__ == "__main__":
    unittest.main()
