"""Native Python corpus reuse, buffer-layout, and ranking regressions."""

import array
import concurrent.futures
import json
import math
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


def one_shot(query, candidates, k=None):
    params = dict(query=list(query), candidates=[list(row) for row in candidates])
    if k is not None:
        params["top_k"] = k
    result = json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(params)))
    if k is None:
        return result["scores"]
    return [(entry["index"], entry["score"]) for entry in result["matches"]]


class CosineIndexTests(unittest.TestCase):
    def test_native_scores_and_stable_top_k_match_existing_api(self):
        candidates = [[2.0, 0.0], [0.0, 1.0], [1.0, 0.0],
                      [-1.0, 0.0], [0.0, 0.0]]
        index = fvs.CosineIndex(candidates)
        self.assertEqual(len(index), 5)
        self.assertEqual(index.dimensions, 2)
        self.assertEqual(repr(index), "CosineIndex(rows=5, dimensions=2)")
        self.assertEqual(index.scores([1.0, 0.0]), [1.0, 0.0, 1.0, -1.0, None])
        for query in [[1.0, 0.0], [1.0, -2.0], [0.0, 0.0]]:
            self.assertEqual(index.scores(query), one_shot(query, candidates))
            for k in [0, 1, 2, 5, 20]:
                self.assertEqual(index.top_k(query, k), one_shot(query, candidates, k))
        self.assertEqual(index.top_k([1.0, 0.0]), index.top_k([1.0, 0.0], 10))

    def test_source_mutations_do_not_change_the_index(self):
        candidates = [[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [0.0, 0.0, 0.0]]
        index = fvs.CosineIndex(candidates)
        self.assertEqual(candidates, [[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
        query = [1.0, 2.0, 3.0]
        expected = index.scores(query)
        candidates[0][0] = float("nan")
        candidates.pop()
        self.assertEqual(index.scores(query), expected)
        self.assertEqual(len(index), 3)
        with self.assertRaises(AttributeError):
            index.dimensions = 4

    def test_many_queries_match_single_calls_and_keep_order(self):
        candidates = [[float((row * 7 + col * col) % 17) - 8.0
                       for col in range(31)] for row in range(19)]
        queries = [candidates[7], [0.0] * 31, candidates[2], candidates[7]]
        index = fvs.CosineIndex(candidates)
        self.assertEqual(index.scores_many(queries), [index.scores(q) for q in queries])
        for k in [0, 1, 7, 30]:
            self.assertEqual(index.top_k_many(queries, k),
                             [index.top_k(q, k) for q in queries])
            self.assertEqual(index.top_k_many(queries[:1], k),
                             [index.top_k(queries[0], k)])
        self.assertEqual(index.top_k_many(queries), index.top_k_many(queries, 10))

    def test_empty_and_zero_dimensional_corpora(self):
        index = fvs.CosineIndex([], dimensions=3)
        self.assertEqual((len(index), index.dimensions), (0, 3))
        self.assertEqual(index.scores([1.0, 2.0, 3.0]), [])
        self.assertEqual(index.top_k([1.0, 2.0, 3.0]), [])
        self.assertEqual(index.scores_many([]), [])
        self.assertEqual(index.top_k_many([]), [])
        self.assertEqual(index.scores_many([[1.0, 2.0, 3.0]]), [[]])
        zero = fvs.CosineIndex([[], []])
        self.assertEqual((len(zero), zero.dimensions), (2, 0))
        self.assertEqual(zero.scores([]), [None, None])
        self.assertEqual(zero.top_k([]), [])
        self.assertEqual(zero.scores_many([[], []]), [[None, None], [None, None]])
        self.assertEqual(fvs.CosineIndex([]).dimensions, 0)

    def test_shapes_and_full_inputs_validated_even_with_zero_k(self):
        index = fvs.CosineIndex([[1.0, 2.0]])
        for query in [[], [1.0], [1.0, 2.0, 3.0], [[1.0], [2.0]], None, "12"]:
            for operation in [index.scores, lambda q: index.top_k(q, 0)]:
                with self.subTest(query=query):
                    with self.assertRaises(ValueError):
                        operation(query)
        for queries in [[[1.0, 2.0], [1.0]], [[1.0, 2.0], [float("nan"), 1.0]],
                        [1.0, 2.0], [None], None]:
            for operation in [index.scores_many, lambda q: index.top_k_many(q, 0)]:
                with self.subTest(queries=queries):
                    with self.assertRaises(ValueError):
                        operation(queries)
        for candidates in [[[1.0, 2.0], [1.0]], [None], None, [1.0, 2.0]]:
            with self.assertRaises(ValueError):
                fvs.CosineIndex(candidates)
        with self.assertRaises(ValueError):
            fvs.CosineIndex([[1.0, 2.0]], dimensions=3)
        with self.assertRaises(ValueError):
            fvs.CosineIndex([], dimensions=2).top_k([], 0)
        for k in [-1, 1.5, "2", None, 2**100]:
            with self.assertRaises((TypeError, ValueError, OverflowError)):
                index.top_k([1.0, 2.0], k)

    def test_invalid_coordinates_are_not_coerced_or_dropped(self):
        index = fvs.CosineIndex([[1.0, 2.0]])
        for invalid in [float("nan"), float("inf"), float("-inf"), None, True, "1"]:
            with self.subTest(value=invalid):
                with self.assertRaises(ValueError):
                    fvs.CosineIndex([[1.0, 2.0], [invalid, 2.0]])
                with self.assertRaises(ValueError):
                    index.scores([1.0, invalid])
                with self.assertRaises(ValueError):
                    index.top_k([1.0, invalid], 0)

    def test_extreme_subnormal_and_cancellation_scores_are_identical(self):
        tiny = math.ulp(0.0)
        largest = float.fromhex("0x1.fffffffffffffp+1023")
        candidates = [[largest, -largest, largest], [tiny, 2 * tiny, 3 * tiny],
                      [1.0, 1e-30, -1.0], [0.0, 0.0, 0.0]]
        index = fvs.CosineIndex(candidates)
        for query in candidates:
            self.assertEqual(index.scores(query), one_shot(query, candidates))
            self.assertEqual(index.top_k(query), one_shot(query, candidates, 10))

    def test_standard_library_buffers_need_no_numpy(self):
        # A 2D buffer made without NumPy exercises the Python buffer protocol.
        raw = array.array("d", [1.0, 2.0, 3.0, 4.0, -1.0, -2.0])
        corpus = memoryview(raw).cast("B").cast("d", shape=(3, 2))
        index = fvs.CosineIndex(corpus)
        self.assertEqual(raw.tolist(), [1.0, 2.0, 3.0, 4.0, -1.0, -2.0])
        query = array.array("f", [1.0, 2.0])
        expected = one_shot(query, [[1.0, 2.0], [3.0, 4.0], [-1.0, -2.0]])
        self.assertEqual(index.scores(query), expected)
        raw[0] = float("nan")
        self.assertEqual(index.scores(memoryview(query)), expected)

    def test_concurrent_queries_share_an_immutable_corpus(self):
        candidates = [[float((row * 13 + col * col) % 31) - 15.0
                       for col in range(257)] for row in range(47)]
        index = fvs.CosineIndex(candidates)
        queries = [candidates[i] for i in [7, 9, 2, 31, 7, 9]]
        expected = [index.top_k(query, 5) for query in queries]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            actual = list(executor.map(lambda q: index.top_k(q, 5), queries))
        self.assertEqual(actual, expected)


@unittest.skipIf(np is None, "NumPy is optional; native sequences remain supported")
class CosineIndexNumpyTests(unittest.TestCase):
    def test_large_native_snapshot_preparation_leaves_python_storage_unchanged(self):
        # Preparation can reuse its Rust-owned copy, but must never normalize
        # the Python exporter in place or retain a reference to mutable input.
        source = np.arange(1024 * 257, dtype=np.float64).reshape(1024, 257) % 97 - 48
        original = source.copy()
        query = original[17].copy()
        index = fvs.CosineIndex(source)
        np.testing.assert_array_equal(source, original)
        expected = index.top_k(query, 10)
        source[:] = np.nan
        del source
        self.assertEqual(index.top_k(query, 10), expected)
        self.assertEqual((len(index), index.dimensions), (1024, 257))

    def test_complex_and_boolean_inputs_cannot_lose_type_information(self):
        index = fvs.CosineIndex([[1.0, 2.0]])
        wrappers = [list, np.array, lambda values: np.array(values, dtype=object)]
        for invalid in [np.complex64(1 + 4j), np.complex128(2 + 0j),
                        np.bool_(True), complex(1, 0)]:
            for wrap in wrappers:
                # Both coordinates retain the invalid type: mixing a NumPy
                # boolean with a float would promote it before the API sees it.
                query = wrap([invalid, invalid])
                queries = wrap([[invalid, invalid]])
                with self.subTest(value=invalid, wrapper=wrap):
                    with self.assertRaises(ValueError):
                        fvs.CosineIndex(queries)
                    with self.assertRaises(ValueError):
                        index.scores(query)
                    with self.assertRaises(ValueError):
                        index.top_k(query, 0)
                    with self.assertRaises(ValueError):
                        index.scores_many(queries)
                    with self.assertRaises(ValueError):
                        index.top_k_many(queries, 0)
        for dtype in [np.complex64, np.complex128, np.bool_]:
            with self.subTest(empty_dtype=dtype):
                with self.assertRaises(ValueError):
                    fvs.CosineIndex(np.empty((0, 2), dtype=dtype))
                with self.assertRaises(ValueError):
                    index.top_k_many(np.empty((0, 2), dtype=dtype), 0)

    def test_numpy_layouts_dtypes_and_readonly_buffers(self):
        corpus = np.array([[float((row * 3 + col * col) % 13) - 6.0
                            for col in range(18)] for row in range(11)])
        for dtype in [np.float32, np.float64]:
            source = corpus.astype(dtype)
            layouts = [source, np.asfortranarray(source), source[::-1, ::-1],
                       source[::2, 1::2], source.T]
            for candidates in layouts:
                with self.subTest(dtype=dtype, shape=candidates.shape,
                                  strides=candidates.strides):
                    candidates.setflags(write=False)
                    index = fvs.CosineIndex(candidates)
                    queries = candidates[::-2]
                    expected = [one_shot(query.tolist(), candidates.tolist(), 4)
                                for query in queries]
                    self.assertEqual(index.top_k_many(queries, 4), expected)
                    self.assertEqual(index.scores_many(queries),
                                     [one_shot(q.tolist(), candidates.tolist()) for q in queries])
                    self.assertEqual(index.top_k(queries[0], 4), expected[0])

    def test_numpy_data_is_owned_and_unused_storage_is_ignored(self):
        source = np.array([[1.0, np.nan, 2.0], [3.0, np.nan, 4.0]])
        candidates = source[:, ::2]
        index = fvs.CosineIndex(candidates)
        query = np.array([1.0, np.nan, 2.0])[::2]
        expected = index.scores(query)
        source[:] = np.nan
        self.assertEqual(index.scores(query), expected)
        with self.assertRaises(ValueError):
            fvs.CosineIndex(source)

    def test_numpy_empty_shapes_are_retained_and_validated(self):
        index = fvs.CosineIndex(np.empty((0, 5), dtype=np.float32))
        self.assertEqual(index.dimensions, 5)
        self.assertEqual(index.scores(np.ones(5)), [])
        self.assertEqual(index.top_k_many(np.empty((0, 5))), [])
        self.assertEqual(index.scores_many(np.ones((3, 5))), [[], [], []])
        with self.assertRaises(ValueError):
            index.top_k_many(np.empty((0, 4)), 0)
        with self.assertRaises(ValueError):
            index.top_k(np.empty((1, 5)), 0)
        for shape in [(3,), (1, 2, 3), ()]:
            with self.assertRaises(ValueError):
                fvs.CosineIndex(np.ones(shape))
        zero = fvs.CosineIndex(np.empty((3, 0)))
        self.assertEqual(zero.scores(np.empty(0)), [None] * 3)

    def test_nonnative_endian_arrays_use_numeric_conversion(self):
        # PyO3 0.19's raw-buffer format check alone is insufficient for endian
        # safety. Scalar fallback must preserve the actual numbers.
        for dtype in [">f8", "<f8", ">f4", "<f4"]:
            candidates = np.array([[1.0, 2.0, -3.0], [5.0, -2.0, 1.0]], dtype=dtype)
            query = np.array([2.0, -4.0, 0.5], dtype=dtype)
            index = fvs.CosineIndex(candidates)
            self.assertEqual(index.scores(query), one_shot(query.tolist(), candidates.tolist()))

    def test_fallback_arrays_preserve_empty_shapes_and_reject_wrong_ranks(self):
        for dtype in [">f8", "<f8", ">f4", "<f4", "int64"]:
            index = fvs.CosineIndex(np.empty((0, 3), dtype=dtype))
            self.assertEqual(index.dimensions, 3)
            self.assertEqual(index.top_k_many(np.empty((0, 3), dtype=dtype)), [])
            with self.assertRaises(ValueError):
                index.top_k_many(np.empty((0, 4), dtype=dtype), 0)
            with self.assertRaises(ValueError):
                fvs.CosineIndex(np.empty((0, 3, 1), dtype=dtype))
            with self.assertRaises(ValueError):
                index.top_k(np.empty((0, 3), dtype=dtype), 0)


if __name__ == "__main__":
    unittest.main()
