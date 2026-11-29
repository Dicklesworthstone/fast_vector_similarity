"""Streaming top-k agrees with a full-score, independently sorted batch oracle."""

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


MEASURES = [
    "spearman_rho",
    "kendall_tau",
    "approximate_distance_correlation",
    "jensen_shannon_dependency_measure",
    "hoeffding_d",
    "normalized_mutual_information",
    "cosine_similarity",
    "distance_correlation",
]


def fixture(dimensions=23, count=13):
    query = [float((i * i + 7 * i) % 17 - 8) for i in range(dimensions)]
    rows = [[float((i * i + (row + 3) * i + 11 * row) % 29 - 14)
             for i in range(dimensions)] for row in range(count)]
    rows[0] = query[:]
    rows[2] = [0.0] * dimensions
    rows[4] = [3.0] * dimensions
    rows[9] = query[:]
    return query, rows


def batch_matches(query, rows, k, measure, seed):
    # Request every score, then sort independently in Python. The expected
    # result does not use either the streaming merger or the library's top-k.
    params = dict(query=query, candidates=rows, similarity_measure=measure, seed=seed)
    scores = json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(params)))["scores"]
    finite = [(index, score) for index, score in enumerate(scores)
              if score is not None and math.isfinite(score)]
    return sorted(finite, key=lambda entry: (-entry[1], entry[0]))[:k]


class StreamingSearchTests(unittest.TestCase):
    def test_every_measure_matches_full_batch_after_each_block(self):
        query, rows = fixture()
        partitions = [[13], [0, 1, 0, 4, 3, 0, 5, 0], [1] * len(rows)]
        for measure in MEASURES:
            for seed in [0, 2**64 - 1]:
                for partition in partitions:
                    with self.subTest(measure=measure, seed=seed, partition=partition):
                        stream = fvs.StreamingTopK(query, 5, measure, seed=seed)
                        self.assertEqual(stream.matches(), [])
                        self.assertEqual(stream.rows_seen, 0)
                        offset = 0
                        for count in partition:
                            block = rows[offset:offset + count]
                            self.assertIsNone(stream.add_block(block))
                            offset += count
                            self.assertEqual(stream.rows_seen, offset)
                            self.assertEqual(
                                stream.matches(),
                                batch_matches(query, rows[:offset], 5, measure, seed),
                            )
                        self.assertEqual(offset, len(rows))
                        self.assertEqual(stream.dimensions, len(query))
                        self.assertEqual(stream.k, 5)
                        self.assertEqual(stream.similarity_measure, measure)

    def test_ties_and_undefined_rows_keep_global_original_ids(self):
        stream = fvs.StreamingTopK([1.0, 0.0], 2)
        stream.add_block([[0.0, 0.0], [1.0, 0.0]])
        self.assertEqual(stream.matches(), [(1, 1.0)])
        stream.add_block([])
        stream.add_block([[-1.0, 0.0], [2.0, 0.0]])
        self.assertEqual(stream.rows_seen, 4)
        self.assertEqual(stream.matches(), [(1, 1.0), (3, 1.0)])
        stream.add_block([[0.0, 0.0], [3.0, 0.0]])
        self.assertEqual(stream.rows_seen, 6)
        self.assertEqual(stream.matches(), [(1, 1.0), (3, 1.0)])
        returned = stream.matches()
        returned.append((999, 999.0))
        self.assertEqual(stream.matches(), [(1, 1.0), (3, 1.0)])

    def test_query_and_block_storage_are_owned_snapshots(self):
        query, rows = fixture()
        source_query = query[:]
        block = [row[:] for row in rows[:5]]
        stream = fvs.StreamingTopK(source_query, 7, "spearman_rho", seed=42)
        source_query[:] = [19.0] * len(query)
        stream.add_block(block)
        for row in block:
            row[:] = [71.0] * len(query)
        stream.add_block(rows[5:])
        self.assertEqual(stream.matches(), batch_matches(query, rows, 7, "spearman_rho", 42))
        self.assertEqual(stream.rows_seen, len(rows))

    def test_zero_k_counts_rows_and_validates_rejected_blocks(self):
        stream = fvs.StreamingTopK([1.0, 2.0], 0, seed=0)
        stream.add_block([[1.0, 2.0], [0.0, 0.0]])
        self.assertEqual(stream.rows_seen, 2)
        self.assertEqual(stream.matches(), [])
        for block in [[[1.0]], [[1.0, math.nan]], [[True, 2.0]]]:
            with self.assertRaises(ValueError):
                stream.add_block(block)
            self.assertEqual(stream.rows_seen, 2)
            self.assertEqual(stream.matches(), [])
        stream.add_block([[4.0, 5.0]])
        self.assertEqual(stream.rows_seen, 3)

    def test_empty_and_undefined_queries_still_advance_row_ids(self):
        for measure in MEASURES:
            stream = fvs.StreamingTopK([], 5, measure, seed=42)
            stream.add_block([])
            stream.add_block([[], [], []])
            self.assertEqual(stream.rows_seen, 3)
            self.assertEqual(stream.dimensions, 0)
            self.assertEqual(stream.matches(), [])
        for query in [[1.0], [7.0] * 6]:
            stream = fvs.StreamingTopK(query, 5, "spearman_rho", seed=42)
            stream.add_block([[float(i)] * len(query) for i in range(3)])
            self.assertEqual(stream.rows_seen, 3)
            self.assertEqual(stream.matches(), [])

    def test_rejected_blocks_leave_state_unchanged_and_do_not_consume_ids(self):
        query = [1.0, 3.0, 2.0, 4.0, 5.0]
        rows = [query[:], [5.0, 4.0, 3.0, 2.0, 1.0]]
        stream = fvs.StreamingTopK(query, 4, "spearman_rho", seed=42)
        stream.add_block(rows)
        expected = stream.matches()
        invalid = [
            None, "bad", {}, [1.0, 2.0, 3.0, 4.0, 5.0],
            [[1.0] * 4], [[1.0] * 6], [[1.0] * 5, [2.0] * 4],
            [[True, 2.0, 3.0, 4.0, 5.0]],
            [[complex(1, 0), 2.0, 3.0, 4.0, 5.0]],
            [[1.0, 2.0, 3.0, 4.0, math.nan]],
            [[1.0, 2.0, 3.0, 4.0, math.inf]],
            [[1.0] * 5, [1.0, 2.0, 3.0, 4.0, -math.inf]],
        ]
        for block in invalid:
            with self.subTest(block=block):
                with self.assertRaises(ValueError):
                    stream.add_block(block)
                self.assertEqual(stream.rows_seen, 2)
                self.assertEqual(stream.matches(), expected)
        following = [2.0, 6.0, 4.0, 8.0, 10.0]
        stream.add_block([following])
        self.assertEqual(stream.rows_seen, 3)
        self.assertEqual(stream.matches(),
                         batch_matches(query, rows + [following], 4, "spearman_rho", 42))

    def test_constructor_rejects_invalid_queries_sizes_seeds_and_measures(self):
        for query in [None, 1.0, "12", {}, [[1.0, 2.0]], [True, False],
                      [1.0, math.nan], [1.0, math.inf], [1.0, complex(2, 0)]]:
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    fvs.StreamingTopK(query, 2)
        for k in [None, -1, 1.0, True, False, 2**100, "2", [], complex(2, 0)]:
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    fvs.StreamingTopK([1.0, 2.0], k)
        for seed in [-1, 1.0, True, False, 2**64, "1", [], complex(1, 0)]:
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    fvs.StreamingTopK([1.0, 2.0], 2, seed=seed)
        for measure in ["all", "unknown", ""]:
            with self.assertRaises(ValueError):
                fvs.StreamingTopK([1.0, 2.0], 2, measure)

    def test_configuration_and_progress_properties_are_read_only(self):
        stream = fvs.StreamingTopK([1.0, 2.0], 3)
        for name, value in [("rows_seen", 5), ("dimensions", 4),
                            ("k", 1), ("similarity_measure", "spearman_rho")]:
            with self.subTest(name=name):
                with self.assertRaises(AttributeError):
                    setattr(stream, name, value)

    def test_randomized_measures_keep_seed_offsets_above_the_sampling_cap(self):
        rng = random.Random(314159)
        query = [rng.uniform(-3.0, 3.0) for _ in range(1051)]
        rows = [[0.0] * len(query)]
        rows += [[rng.uniform(-2.0, 2.0) + 0.07 * (row + 1) * value for value in query]
                 for row in range(5)]
        for measure in ["approximate_distance_correlation", "jensen_shannon_dependency_measure"]:
            for seed in [0, 2**64 - 1]:
                expected = batch_matches(query, rows, 10, measure, seed)
                for partition in [[6], [1, 0, 2, 3]]:
                    stream = fvs.StreamingTopK(query, 10, measure, seed=seed)
                    offset = 0
                    for count in partition:
                        stream.add_block(rows[offset:offset + count])
                        offset += count
                    self.assertEqual(stream.rows_seen, len(rows))
                    self.assertEqual(stream.matches(), expected)

    def test_independent_instances_can_run_concurrently(self):
        query, rows = fixture()
        measure = "jensen_shannon_dependency_measure"
        expected = batch_matches(query, rows, 5, measure, 91)

        def search(_):
            stream = fvs.StreamingTopK(query, 5, measure, seed=91)
            for block in [rows[:1], [], rows[1:5], rows[5:]]:
                stream.add_block(block)
            return stream.rows_seen, stream.matches()

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            actual = list(executor.map(search, range(6)))
        self.assertEqual(actual, [(len(rows), expected)] * 6)


@unittest.skipIf(np is None, "NumPy is optional")
class StreamingNumpyTests(unittest.TestCase):
    def test_native_layouts_endianness_and_released_source_storage(self):
        query, rows = fixture()

        def reversed_strided(values, dtype):
            dense = np.asarray(values, dtype=dtype) / 7
            backing = np.full((dense.shape[0] * 2, dense.shape[1] * 2), np.nan, dtype=dtype)
            backing[::2, ::2] = dense
            return backing[::2, ::2][::-1, ::-1]

        endian = ">" if sys.byteorder == "little" else "<"
        constructors = [
            lambda values, dtype: np.asarray(values, dtype=dtype) / 7,
            lambda values, dtype: np.asfortranarray(np.asarray(values, dtype=dtype) / 7),
            reversed_strided,
            lambda values, dtype: (np.asarray(values, dtype=dtype) / 7).astype(
                np.dtype(dtype).newbyteorder(endian)),
        ]
        for dtype in [np.float32, np.float64]:
            for make in constructors:
                for measure in ["cosine_similarity", "spearman_rho"]:
                    source = make(rows, dtype)
                    logical_rows = source.tolist()
                    source_query = np.asarray(query, dtype=dtype)[::-1]
                    logical_query = source_query.tolist()
                    expected = batch_matches(logical_query, logical_rows, 5, measure, 42)
                    stream = fvs.StreamingTopK(source_query, 5, measure, seed=42)
                    source_query[:] = 99.0
                    stream.add_block(source[:0])
                    stream.add_block(source[:5])
                    source[:5] = 77.0
                    stream.add_block(source[5:])
                    source[:] = 12.0
                    with self.subTest(dtype=dtype, strides=source.strides, measure=measure):
                        self.assertEqual(stream.rows_seen, len(rows))
                        self.assertEqual(stream.matches(), expected)

    def test_numpy_scalar_integer_options_accept_integers_and_reject_booleans(self):
        query, rows = fixture()
        stream = fvs.StreamingTopK(
            query, np.int64(3), "cosine_similarity", seed=np.uint64(2**64 - 1))
        stream.add_block(rows)
        self.assertEqual(stream.matches(),
                         batch_matches(query, rows, 3, "cosine_similarity", 2**64 - 1))
        for value in [np.bool_(True), np.complex128(1), np.float64(1.0)]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    fvs.StreamingTopK(query, value)
                with self.assertRaises(ValueError):
                    fvs.StreamingTopK(query, 3, seed=value)

    def test_numpy_invalid_shapes_and_values_do_not_mutate_the_accumulator(self):
        endian = ">" if sys.byteorder == "little" else "<"
        stream = fvs.StreamingTopK([1.0, 2.0], 2)
        stream.add_block(np.asarray([[1.0, 2.0]]))
        expected = stream.matches()
        invalid = [
            np.asarray(1.0), np.asarray([1.0, 2.0]), np.empty((0,)),
            np.empty((0, 3)), np.empty((0, 3), dtype=endian + "f8"),
            np.asarray([[True, False]]), np.asarray([[1 + 0j, 2 + 0j]]),
            np.asarray([[1.0, np.nan]]), np.asarray([[1.0, np.inf]]),
            np.asarray([[np.bool_(True), 2.0]], dtype=object),
        ]
        for block in invalid:
            with self.subTest(shape=block.shape, dtype=block.dtype):
                with self.assertRaises(ValueError):
                    stream.add_block(block)
                self.assertEqual(stream.rows_seen, 1)
                self.assertEqual(stream.matches(), expected)
        for dtype in ["f4", "f8", endian + "f4", endian + "f8"]:
            stream.add_block(np.empty((0, 2), dtype=dtype))
            self.assertEqual(stream.rows_seen, 1)
            self.assertEqual(stream.matches(), expected)
        stream.add_block(np.asarray([[2.0, 4.0]]))
        self.assertEqual(stream.rows_seen, 2)
        self.assertEqual([index for index, _ in stream.matches()], [0, 1])


if __name__ == "__main__":
    unittest.main()
