"""Saved prepared corpora can serve pairwise consumers without raw vectors."""

import concurrent.futures
import gc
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


def fixture(rows=7, dimensions=37):
    values = [[float((c * c + (r + 3) * c + 7 * r) % 29 - 14)
               for c in range(dimensions)] for r in range(rows)]
    if rows >= 7:
        values[1] = [3.0] * dimensions
        values[2] = [-0.0 if c % 2 else 0.0 for c in range(dimensions)]
        values[-1] = values[0][:]
    return values


def upper(matrix):
    return [matrix[i][j] for i in range(len(matrix)) for j in range(i + 1, len(matrix))]


def ranked(matrix, k, minimum=-math.inf):
    return [sorted(((j, score) for j, score in enumerate(row)
                    if j != i and math.isfinite(score) and score >= minimum),
                   key=lambda pair: (-pair[1], pair[0]))[:k]
            for i, row in enumerate(matrix)]


class PreparedPairwiseTests(unittest.TestCase):
    def assert_bits(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            if math.isnan(b):
                self.assertTrue(math.isnan(a))
            else:
                self.assertEqual(struct.pack("<d", a), struct.pack("<d", b))

    def assert_matrix(self, actual, expected):
        self.assertIsInstance(actual, list)
        self.assertEqual(len(actual), len(expected))
        for row, reference in zip(actual, expected):
            self.assertIsInstance(row, list)
            self.assert_bits(row, reference)

    def collect(self, stream):
        values = []
        self.assertIs(iter(stream), stream)
        for offset, chunk in stream:
            self.assertEqual(offset, len(values))
            self.assertLessEqual(len(chunk), stream.chunk_size)
            values.extend(chunk)
        self.assertEqual(stream.offset, stream.total_pairs)
        with self.assertRaises(StopIteration):
            next(stream)
        return values

    def test_all_metrics_and_saved_indexes_match_raw_pairwise_contracts(self):
        rows = fixture()
        for measure in MEASURES:
            expected = fvs.pairwise_similarity(rows, measure, seed=41)
            distances = fvs.pairwise_distances(rows, measure, seed=41)
            original = fvs.SimilarityIndex(rows, measure)
            encoded = original.to_bytes()
            for index in (original, fvs.SimilarityIndex.from_bytes(encoded)):
                with self.subTest(measure=measure):
                    self.assert_matrix(index.pairwise_similarity(seed=41), expected)
                    self.assert_matrix(index.pairwise_distances(seed=41), distances)
                    self.assert_bits(index.pairwise_similarity_condensed(seed=41), upper(expected))
                    self.assert_bits(index.pairwise_distances_condensed(seed=41), upper(distances))
                    for k in (0, 3, 100):
                        self.assertEqual(index.pairwise_top_k(k, seed=41), ranked(expected, k))
                        self.assertEqual(index.pairwise_top_k(k, seed=41, min_score=0.0),
                                         ranked(expected, k, 0.0))
                    self.assertEqual(index.to_bytes(), encoded)

    def test_both_cosine_classes_load_files_and_expose_all_pairwise_methods(self):
        rows = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, 0.0]]
        expected = fvs.pairwise_similarity(rows)
        distances = fvs.pairwise_distances(rows)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "cosine.fvs")
            fvs.CosineIndex(rows).save(path)
            for factory in (fvs.CosineIndex, fvs.SimilarityIndex):
                index = factory.load(path)
                self.assert_matrix(index.pairwise_similarity(), expected)
                self.assert_matrix(index.pairwise_distances(), distances)
                self.assert_bits(index.pairwise_similarity_condensed(), upper(expected))
                self.assert_bits(index.pairwise_distances_condensed(), upper(distances))
                self.assertEqual(index.pairwise_top_k(2, min_score=0), [
                    [(1, 1.0), (2, 0.0)], [(0, 1.0), (2, 0.0)],
                    [(0, 0.0), (1, 0.0)], [(2, 0.0)], [],
                ])
                for method, reference in ((index.pairwise_similarity_chunks, expected),
                                          (index.pairwise_distances_chunks, distances)):
                    self.assertEqual(inspect.signature(method).parameters["chunk_size"].default,
                                     65536)
                    self.assert_bits(self.collect(method()), upper(reference))

    def test_iterators_survive_source_release_and_keep_independent_cursors(self):
        rows = fixture()
        for measure in MEASURES:
            encoded = fvs.SimilarityIndex(rows, measure).to_bytes()
            index = fvs.SimilarityIndex.from_bytes(encoded)
            expected = fvs.pairwise_similarity_condensed(rows, measure, seed=19)
            distances = fvs.pairwise_distances_condensed(rows, measure, seed=19)
            first = index.pairwise_similarity_chunks(seed=19, chunk_size=4)
            second = index.pairwise_similarity_chunks(seed=19, chunk_size=7)
            distance = index.pairwise_distances_chunks(seed=19, chunk_size=5)
            self.assertEqual(index.to_bytes(), encoded)
            del index
            gc.collect()
            self.assert_bits(first.read_range(6, 10), expected[6:10])
            self.assertEqual(first.offset, 0)
            with self.assertRaises(ValueError):
                first.read_range(0, 5)
            with self.assertRaises(ValueError):
                first.seek(first.total_pairs + 1)
            self.assertEqual(first.offset, 0)
            first.seek(6)
            offset, values = next(first)
            self.assertEqual(offset, 6)
            self.assert_bits(values, expected[6:10])
            self.assertEqual(second.offset, 0)
            first.seek(0)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(self.collect, (first, second)))
            for result in results:
                self.assert_bits(result, expected)
            self.assert_bits(self.collect(distance), distances)
            distance.seek(0)
            self.assert_bits(next(distance)[1], distances[:5])

    def test_sampled_metrics_preserve_pair_streams_and_unseeded_replays(self):
        rows = fixture(5, 1013)
        for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
            index = fvs.SimilarityIndex.from_bytes(fvs.SimilarityIndex(rows, measure).to_bytes())
            encoded = index.to_bytes()
            for seed in (0, 17, 2**64 - 1):
                expected = fvs.pairwise_similarity(rows, measure, seed=seed)

                def scan(size):
                    return self.collect(index.pairwise_similarity_chunks(seed=seed, chunk_size=size))

                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                    results = list(executor.map(scan, (1, 4, 20)))
                for result in results:
                    self.assert_bits(result, upper(expected))
                self.assert_matrix(index.pairwise_similarity(seed=seed), expected)
                self.assertEqual(index.pairwise_top_k(3, seed=seed), ranked(expected, 3))
            stream = index.pairwise_similarity_chunks(chunk_size=4)
            repeated = stream.read_range(0, 4)
            self.assert_bits(next(stream)[1], repeated)
            stream.seek(0)
            self.assert_bits(next(stream)[1], repeated)
            self.assertEqual(index.to_bytes(), encoded)

    def test_empty_singleton_and_zero_width_corpora_preserve_shapes(self):
        for measure in MEASURES:
            for rows, dimensions in (([], 17), ([[]], 0), ([[], [], []], 0), ([[3.0] * 7], 7)):
                with self.subTest(measure=measure, rows=rows):
                    index = fvs.SimilarityIndex(rows, measure, dimensions=dimensions)
                    expected = fvs.pairwise_similarity(rows, measure, seed=7)
                    distances = fvs.pairwise_distances(rows, measure, seed=7)
                    self.assert_matrix(index.pairwise_similarity(seed=7), expected)
                    self.assert_matrix(index.pairwise_distances(seed=7), distances)
                    self.assert_bits(index.pairwise_similarity_condensed(seed=7), upper(expected))
                    self.assert_bits(self.collect(index.pairwise_distances_chunks(seed=7, chunk_size=2)),
                                     upper(distances))
                    self.assertEqual(index.pairwise_top_k(10, seed=7), [[] for _ in rows])

    def test_invalid_parameters_fail_even_without_pairs_or_neighbors(self):
        names = ("pairwise_similarity", "pairwise_distances", "pairwise_similarity_condensed",
                 "pairwise_distances_condensed", "pairwise_similarity_chunks", "pairwise_distances_chunks")
        for factory in (fvs.CosineIndex, fvs.SimilarityIndex):
            index = factory([], dimensions=3)
            for name in names:
                method = getattr(index, name)
                for seed in (-1, True, 1.5, 2**64, "1"):
                    with self.subTest(factory=factory.__name__, method=name, seed=seed):
                        with self.assertRaises(ValueError):
                            method(seed=seed)
            for method in (index.pairwise_similarity_chunks, index.pairwise_distances_chunks):
                for size in (0, -1, True, False, 1.0, 1 + 0j, None, "2", 2**63, 2**100):
                    with self.assertRaises(ValueError):
                        method(chunk_size=size)
            for k in (True, -1, 1.5, "2", 2**100):
                with self.assertRaises(ValueError):
                    index.pairwise_top_k(k)
            for options in ({"seed": -1}, {"seed": True}, {"seed": 2**64},
                            {"min_score": math.nan}, {"min_score": math.inf},
                            {"min_score": -math.inf}, {"min_score": True}):
                with self.assertRaises(ValueError):
                    index.pairwise_top_k(0, **options)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_numpy_layouts_and_mutation_preserve_prepared_row_identity(self):
        rows = np.asarray(fixture())
        padded = np.full((14, 74), np.nan)
        padded[::2, ::2] = rows
        readonly = rows.copy()
        readonly.flags.writeable = False
        layouts = (np.asfortranarray(rows), rows.astype(np.float32), rows[::-1, ::-1],
                   padded[::2, ::2], rows.astype(">f8"), readonly)
        for measure in MEASURES:
            for layout in layouts:
                expected = fvs.pairwise_similarity_condensed(layout.tolist(), measure, seed=29)
                index = fvs.SimilarityIndex.from_bytes(fvs.SimilarityIndex(layout, measure).to_bytes())
                stream = index.pairwise_similarity_chunks(seed=np.uint64(29), chunk_size=np.int64(4))
                self.assert_bits(self.collect(stream), expected)
                self.assert_bits(index.pairwise_similarity_condensed(seed=29), expected)
        owned = rows.copy()
        index = fvs.CosineIndex(owned)
        expected = fvs.pairwise_similarity_condensed(owned)
        stream = index.pairwise_similarity_chunks(chunk_size=4)
        owned.fill(np.nan)
        del index, owned
        gc.collect()
        self.assert_bits(self.collect(stream), expected)
        index = fvs.SimilarityIndex([])
        for invalid in (np.bool_(True), np.float64(2.0), np.complex128(2.0)):
            with self.assertRaises(ValueError):
                index.pairwise_similarity_chunks(chunk_size=invalid)
            with self.assertRaises(ValueError):
                index.pairwise_top_k(invalid)

    def test_reader_blocks_support_pairwise_work_after_reader_closes(self):
        rows = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "corpus.fvs")
            for measure in MEASURES:
                fvs.SimilarityIndex(rows, measure).save(path)
                with fvs.SimilarityIndexReader(path, chunk_rows=3) as reader:
                    blocks = list(reader)
                self.assertTrue(reader.validated)
                for offset, block in blocks:
                    # Pairs are local to this block, not global cross-block pairs.
                    expected = fvs.pairwise_similarity_condensed(rows[offset:offset + len(block)],
                                                                measure, seed=11)
                    self.assert_bits(block.pairwise_similarity_condensed(seed=11), expected)


if __name__ == "__main__":
    unittest.main()
