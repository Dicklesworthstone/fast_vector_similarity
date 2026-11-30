"""Prepared snapshots retain native search behavior and reject malformed data."""

import concurrent.futures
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
    "jensen_shannon_dependency_measure", "hoeffding_d",
    "normalized_mutual_information", "cosine_similarity", "distance_correlation",
)


class IndexPersistenceTests(unittest.TestCase):
    def assert_scores(self, left, right):
        self.assertEqual(len(left), len(right))
        for actual, expected in zip(left, right):
            if math.isnan(expected):
                self.assertTrue(math.isnan(actual))
            else:
                self.assertEqual(struct.pack("<d", actual), struct.pack("<d", expected))

    def test_every_metric_preserves_native_scores_filters_and_many_queries(self):
        rows = [[float((r * 19 + c * c + c * (r + 3)) % 29) for c in range(53)] for r in range(9)]
        queries = [[float((r * 7 + c * 13) % 31) for c in range(53)] for r in range(3)]
        selection = fvs.CandidateSelection([8, 0, 4, 7, 4], corpus_size=9)
        for measure in MEASURES:
            with self.subTest(measure=measure):
                index = fvs.SimilarityIndex(rows, measure)
                data = index.to_bytes()
                self.assertIsInstance(data, bytes)
                loaded = fvs.SimilarityIndex.from_bytes(data)
                self.assertEqual((len(loaded), loaded.dimensions, loaded.similarity_measure), (9, 53, measure))
                self.assertEqual(data, loaded.to_bytes())
                for query in queries:
                    self.assert_scores(loaded.scores(query, seed=42), index.scores(query, seed=42))
                    options = dict(seed=42, candidate_indices=selection, exclude_index=4, min_score=-0.1)
                    self.assertEqual(loaded.top_k(query, 4, **options), index.top_k(query, 4, **options))
                options = dict(seed=19, candidate_indices=selection, exclude_indices=[None, 0, 8])
                self.assertEqual(loaded.top_k_many(queries, 7, **options), index.top_k_many(queries, 7, **options))
                for actual, expected in zip(loaded.scores_many(queries, seed=19), index.scores_many(queries, seed=19)):
                    self.assert_scores(actual, expected)

    def test_empty_shapes_and_undefined_rows_remain_usable(self):
        for measure in MEASURES:
            for rows, dimensions in [([], 768), ([], 0), ([[], [], []], 0), ([[0.0], [1.0], [1.0]], 1)]:
                with self.subTest(measure=measure, dimensions=dimensions, rows=len(rows)):
                    index = fvs.SimilarityIndex(rows, measure, dimensions=dimensions)
                    loaded = fvs.SimilarityIndex.from_bytes(index.to_bytes())
                    self.assertEqual((len(loaded), loaded.dimensions), (len(rows), dimensions))
                    query = [0.0] * dimensions
                    self.assert_scores(loaded.scores(query, seed=3), index.scores(query, seed=3))
                    self.assertEqual(loaded.top_k(query, 8, seed=3), index.top_k(query, 8, seed=3))

    def test_cosine_convenience_interoperates_and_rejects_other_metrics(self):
        cosine = fvs.CosineIndex([[2.0, 0.0], [0.0, 0.0], [-2.0, 1.0]])
        generic = fvs.SimilarityIndex.from_bytes(cosine.to_bytes())
        loaded = fvs.CosineIndex.from_bytes(generic.to_bytes())
        self.assertEqual(cosine.scores([1.0, 0.0]), loaded.scores([1.0, 0.0]))
        self.assertIsNone(loaded.scores([1.0, 0.0])[1])
        self.assertTrue(math.isnan(generic.scores([1.0, 0.0])[1]))
        self.assertEqual(cosine.top_k([1.0, 0.0]), loaded.top_k([1.0, 0.0]))
        other = fvs.SimilarityIndex([[1.0, 2.0]], "spearman_rho")
        with self.assertRaises(ValueError):
            fvs.CosineIndex.from_bytes(other.to_bytes())

    def test_path_protocol_atomic_replacement_and_filesystem_errors(self):
        class CustomPath:
            def __init__(self, path):
                self.path = path
            def __fspath__(self):
                return self.path

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prepared é.fvs"
            index = fvs.SimilarityIndex([[1.0, 2.0], [2.0, 1.0]], "spearman_rho")
            for supplied_path in [path, str(path), os.fsencode(path), CustomPath(str(path)), CustomPath(os.fsencode(path))]:
                index.save(supplied_path)
                loaded = fvs.SimilarityIndex.load(supplied_path)
                self.assertEqual(loaded.to_bytes(), index.to_bytes())
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                path.chmod(0o640)
            replacement = fvs.CosineIndex([[0.0, 1.0]])
            replacement.save(path)
            self.assertEqual(len(fvs.CosineIndex.load(path)), 1)
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o777, 0o640)
            self.assertEqual(fvs.SimilarityIndex.load(path).similarity_measure, "cosine_similarity")
            with self.assertRaises(OSError):
                replacement.save(folder)
            self.assertEqual(list(Path(folder).iterdir()), [path])
            self.assertEqual(fvs.CosineIndex.load(path).to_bytes(), replacement.to_bytes())
            with self.assertRaises(FileNotFoundError):
                fvs.SimilarityIndex.load(Path(folder) / "missing")
            with self.assertRaises(FileNotFoundError):
                index.save(Path(folder) / "missing" / "index.fvs")
            path.write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                fvs.SimilarityIndex.load(path)
            for invalid in [None, 123, object()]:
                with self.assertRaises(TypeError):
                    index.save(invalid)

    def test_corruption_truncation_and_trailing_bytes_are_value_errors(self):
        for measure in ("cosine_similarity", "normalized_mutual_information", "kendall_tau"):
            saved = fvs.SimilarityIndex([[1.0, 2.0, 3.0]], measure).to_bytes()
            for offset in range(len(saved)):
                with self.assertRaises(ValueError):
                    fvs.SimilarityIndex.from_bytes(saved[:offset])
                changed = bytearray(saved)
                changed[offset] ^= 1
                with self.assertRaises(ValueError):
                    fvs.SimilarityIndex.from_bytes(bytes(changed))
            with self.assertRaises(ValueError):
                fvs.SimilarityIndex.from_bytes(saved + b"extra")
            with self.assertRaises(TypeError):
                fvs.SimilarityIndex.from_bytes(bytearray(saved))

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_array_layouts_source_ownership_and_concurrent_restored_searches(self):
        original = np.arange(7 * 103, dtype=np.float64).reshape(7, 103)
        original = (original * original + 3 * original) % 23
        for values in [original, np.asfortranarray(original), original[::-1, ::-1], original[:, ::2].astype(np.float32)]:
            for measure in ("cosine_similarity", "spearman_rho", "normalized_mutual_information", "jensen_shannon_dependency_measure"):
                index = fvs.SimilarityIndex(values, measure)
                saved = index.to_bytes()
                query = values[2].copy()
                expected = index.top_k(query, 4, seed=27)
                loaded = fvs.SimilarityIndex.from_bytes(saved)
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(pool.map(lambda _: loaded.top_k(query, 4, seed=27), range(8)))
                self.assertEqual(results, [expected] * 8)
                self.assertEqual(loaded.to_bytes(), saved)
        source = [[2.0, 0.0], [0.0, 1.0]]
        index = fvs.SimilarityIndex(source)
        saved = index.to_bytes()
        source[0][0] = -100.0
        self.assertEqual(fvs.SimilarityIndex.from_bytes(saved).top_k([1.0, 0.0], 1), [(0, 1.0)])


if __name__ == "__main__":
    unittest.main()
