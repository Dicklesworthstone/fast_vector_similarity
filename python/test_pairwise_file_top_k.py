"""Saved corpora produce complete, validated exact neighbor graphs."""

from concurrent.futures import ThreadPoolExecutor
import inspect
import math
import os
from pathlib import Path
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
    "jensen_shannon_dependency_measure", "hoeffding_d", "normalized_mutual_information",
    "cosine_similarity", "distance_correlation", "pearson_correlation",
)


def fixture(count=7, width=29):
    return [[float((column * column + (row + 2) * column + 7 * row) % 31 - 15)
             for column in range(width)] for row in range(count)]


def ranked(matrix, k, minimum=None):
    return [sorted(((j, score) for j, score in enumerate(values)
                    if j != i and math.isfinite(score)
                    and (minimum is None or score >= minimum)),
                   key=lambda match: (-match[1], match[0]))[:k]
            for i, values in enumerate(matrix)]


class PairwiseFileTopKTests(unittest.TestCase):
    def assert_graph(self, actual, expected):
        self.assertIsInstance(actual, list)
        self.assertEqual(len(actual), len(expected))
        for matches, reference in zip(actual, expected):
            self.assertIsInstance(matches, list)
            self.assertEqual(len(matches), len(reference))
            for match, original in zip(matches, reference):
                self.assertIsInstance(match, tuple)
                self.assertEqual(match[0], original[0])
                self.assertEqual(struct.pack("<d", match[1]), struct.pack("<d", original[1]))

    def test_every_metric_ranks_complete_saved_corpus_across_block_boundaries(self):
        rows = fixture()
        rows[1] = rows[0][:]  # Duplicate rows must remain eligible neighbors.
        rows[-1] = [0.0] * len(rows[-1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corpus.fvs"
            for measure in MEASURES:
                index = fvs.SimilarityIndex(rows, measure)
                index.save(path)
                saved = path.read_bytes()
                matrix = fvs.pairwise_similarity(rows, measure, seed=91)
                for k, minimum in ((0, None), (2, 0.0), (len(rows) + 7, None), (3, 2.0)):
                    expected = ranked(matrix, k, minimum)
                    for block_rows in (1, 3, 100):
                        with self.subTest(measure=measure, k=k, minimum=minimum,
                                          block_rows=block_rows):
                            actual = fvs.pairwise_top_k_file(
                                path, k, seed=91, block_rows=block_rows, min_score=minimum)
                            self.assert_graph(actual, expected)
                self.assertEqual(path.read_bytes(), saved)

    def test_sampled_pair_streams_are_stable_across_parallel_file_reads(self):
        rows = fixture(5, 1019)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sampled.fvs"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                fvs.SimilarityIndex(rows, measure).save(path)
                for seed in (0, 2**64 - 1):
                    expected = ranked(fvs.pairwise_similarity(rows, measure, seed=seed), 3)

                    def search(size):
                        return fvs.pairwise_top_k_file(path, 3, seed=seed, block_rows=size)

                    with ThreadPoolExecutor(max_workers=3) as executor:
                        for actual in executor.map(search, (1, 2, 20)):
                            self.assert_graph(actual, expected)

    def test_ties_threshold_self_exclusion_and_path_protocols(self):
        rows = [[1, 0], [1, 0], [0, 1], [-1, 0], [0, 0]]
        expected = [[(1, 1.0), (2, 0.0)], [(0, 1.0), (2, 0.0)],
                    [(0, 0.0), (1, 0.0)], [(2, 0.0)], []]

        class CustomPath:
            def __init__(self, path):
                self.path = path

            def __fspath__(self):
                return self.path

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "neighbors.fvs"
            fvs.CosineIndex(rows).save(path)
            for form in (path, str(path), os.fsencode(path), CustomPath(str(path)),
                         CustomPath(os.fsencode(path))):
                self.assert_graph(fvs.pairwise_top_k_file(form, 2, min_score=0.0), expected)
            signature = inspect.signature(fvs.pairwise_top_k_file)
            self.assertEqual(signature.parameters["block_rows"].default, 128)
            self.assertEqual(signature.parameters["seed"].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_empty_singleton_zero_width_and_incrementally_written_indexes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corpus.fvs"
            for measure in MEASURES:
                for rows, width in (([], 19), ([[1.0] * 7], 7), ([[], [], []], 0)):
                    fvs.SimilarityIndex(rows, measure, dimensions=width).save(path)
                    for k in (0, 5):
                        self.assertEqual(fvs.pairwise_top_k_file(path, k, block_rows=1),
                                         [[] for _ in rows])
                rows = fixture(6)
                with fvs.SimilarityIndexWriter(path, len(rows[0]), measure) as writer:
                    writer.add_block(rows[:2])
                    writer.add_index(fvs.SimilarityIndex(rows[2:5], measure))
                    writer.add_block(rows[5:])
                expected = fvs.pairwise_top_k(rows, 3, measure, seed=31)
                self.assert_graph(fvs.pairwise_top_k_file(path, 3, seed=31, block_rows=2), expected)

    def test_no_graph_is_returned_from_corruption_even_when_no_scores_are_needed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.fvs"
            for rows, width in ((fixture(5), 29), ([], 29), ([[], [], []], 0), ([[1.0] * 7], 7)):
                saved = fvs.SimilarityIndex(rows, "kendall_tau", dimensions=width).to_bytes()
                corrupt = bytearray(saved)
                corrupt[-1] ^= 1
                for broken in (bytes(corrupt), saved[:-3], saved + b"trailing"):
                    path.write_bytes(broken)
                    for k in (0, 3):
                        with self.subTest(rows=len(rows), width=width, k=k):
                            with self.assertRaises(ValueError):
                                fvs.pairwise_top_k_file(path, k, block_rows=2)

    def test_options_are_validated_before_opening_and_io_errors_remain_specific(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.fvs"
            for k in (True, -1, 2.5, 2**96, 1 + 0j):
                with self.subTest(k=k), self.assertRaises(ValueError):
                    fvs.pairwise_top_k_file(missing, k)
            for options in ({"block_rows": 0}, {"block_rows": -1}, {"block_rows": True},
                            {"block_rows": 2.5}, {"block_rows": 2**63},
                            {"min_score": math.nan}, {"min_score": math.inf},
                            {"min_score": -math.inf}, {"min_score": True},
                            {"min_score": 1 + 0j}, {"seed": -1}, {"seed": True},
                            {"seed": 2**64}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    fvs.pairwise_top_k_file(missing, 0, **options)
            with self.assertRaises(FileNotFoundError):
                fvs.pairwise_top_k_file(missing, 0)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_numpy_integer_options_and_finite_numeric_thresholds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corpus.fvs"
            rows = np.asarray(fixture(), dtype=np.float32)[::-1, ::-2]
            fvs.SimilarityIndex(rows).save(path)
            expected = fvs.pairwise_top_k(rows, 2, min_score=0.0)
            self.assert_graph(fvs.pairwise_top_k_file(
                path, np.int64(2), block_rows=np.int64(3), min_score=np.float32(0)), expected)
            for options in ({"block_rows": np.bool_(True)}, {"min_score": np.bool_(False)},
                            {"min_score": np.complex128(1)}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    fvs.pairwise_top_k_file(path, 2, **options)


if __name__ == "__main__":
    unittest.main()
