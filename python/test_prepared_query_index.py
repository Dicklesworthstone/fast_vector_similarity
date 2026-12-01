"""Prepared query corpora retain search contracts without original raw queries."""

import concurrent.futures
import gc
import json
import math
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
    "pearson_correlation",
)


def fixture(dimensions=37):
    rows = [[float((c * c + (r + 3) * c + 7 * r) % 31 - 15)
             for c in range(dimensions)] for r in range(11)]
    rows[4] = [0.0] * dimensions
    rows[9] = rows[0][:]
    return [rows[0][:], rows[8][:], [0.0] * dimensions], rows


def oracle(queries, rows, measure, seed=42):
    return [json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(dict(
        query=query, candidates=rows, similarity_measure=measure, seed=seed,
    ))))["scores"] for query in queries]


def ranked(scores, k, indices=None, exclude=None, self_ids=None, minimum=None):
    return [sorted(
        [(i, score) for i, score in enumerate(row)
         if score is not None and math.isfinite(score)
         and (indices is None or i in indices) and i != exclude
         and (self_ids is None or i != self_ids[q])
         and (minimum is None or score >= minimum)],
        key=lambda item: (-item[1], item[0]),
    )[:k] for q, row in enumerate(scores)]


class PreparedQueryIndexTests(unittest.TestCase):
    def assert_scores(self, actual, expected, optional=False):
        self.assertEqual(len(actual), len(expected))
        for row, reference in zip(actual, expected):
            self.assertEqual(len(row), len(reference))
            for value, original in zip(row, reference):
                if original is None:
                    if optional:
                        self.assertIsNone(value)
                    else:
                        self.assertTrue(math.isnan(value))
                else:
                    self.assertEqual(struct.pack("<d", value), struct.pack("<d", original))

    def test_all_metrics_restored_queries_match_independent_raw_oracle(self):
        for measure in MEASURES:
            for count in (0, 1, 3):
                queries, rows = fixture()
                queries = queries[:count]
                expected = oracle(queries, rows, measure)
                target = fvs.SimilarityIndex.from_bytes(
                    fvs.SimilarityIndex(rows, measure).to_bytes())
                source = fvs.SimilarityIndex.from_bytes(
                    fvs.SimilarityIndex(queries, measure, dimensions=37).to_bytes())
                target_before, source_before = target.to_bytes(), source.to_bytes()
                del queries, rows
                gc.collect()
                with self.subTest(measure=measure, count=count):
                    self.assert_scores(target.scores_index(source, seed=42), expected)
                    for k in (0, 1, 5, 100):
                        self.assertEqual(target.top_k_index(source, k, seed=42),
                                         ranked(expected, k))
                    self.assertEqual(target.to_bytes(), target_before)
                    self.assertEqual(source.to_bytes(), source_before)

    def test_self_queries_combine_candidate_filters_and_per_query_exclusions(self):
        _, rows = fixture()
        indices = [0, 2, 5, 7, 9, 10]
        self_ids = list(range(len(rows)))
        selection = fvs.CandidateSelection(indices + indices, corpus_size=len(rows))
        for measure in MEASURES:
            with self.subTest(measure=measure):
                index = fvs.SimilarityIndex.from_bytes(
                    fvs.SimilarityIndex(rows, measure).to_bytes())
                expected = oracle(rows, rows, measure)
                result = index.top_k_index(
                    index, 4, seed=42, candidate_indices=selection, exclude_index=5,
                    exclude_indices=self_ids, min_score=0.0,
                )
                self.assertEqual(result, ranked(expected, 4, indices, 5, self_ids, 0.0))
                no_self = index.top_k_index(index, len(rows), seed=42, exclude_indices=self_ids)
                self.assertNotIn(0, [i for i, _ in no_self[0]])
                self.assertIn(9, [i for i, _ in no_self[0]])  # Equal-valued distinct row remains.
                self.assertEqual(index.top_k_index(index, 4, candidate_indices=[]),
                                 [[] for _ in rows])

    def test_cosine_classes_interoperate_in_both_directions_and_preserve_none(self):
        rows = [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
        queries = [[1.0, 0.0], [0.0, 0.0]]
        expected = oracle(queries, rows, "cosine_similarity")
        for target_type in (fvs.CosineIndex, fvs.SimilarityIndex):
            for query_type in (fvs.CosineIndex, fvs.SimilarityIndex):
                with self.subTest(target=target_type.__name__, query=query_type.__name__):
                    target = target_type.from_bytes(target_type(rows).to_bytes())
                    source = query_type.from_bytes(query_type(queries).to_bytes())
                    self.assert_scores(target.scores_index(source), expected,
                                       optional=target_type is fvs.CosineIndex)
                    self.assertEqual(target.top_k_index(source, 3), ranked(expected, 3))
                    result = target.top_k_index(
                        source, 3, exclude_index=0, exclude_indices=[3, None],
                    )
                    self.assertEqual(result, [[(2, 0.0)], []])
                    if target_type is fvs.CosineIndex:
                        self.assertEqual(target.top_k_index(source), ranked(expected, 10))
                    self_expected = oracle(rows, rows, "cosine_similarity")
                    self.assertEqual(
                        target.top_k_index(target, 4, exclude_indices=list(range(4))),
                        ranked(self_expected, 4, self_ids=list(range(4))),
                    )

    def test_schema_filters_and_argument_errors_are_validated_before_empty_paths(self):
        rows = [[1.0, 0.0], [0.0, 1.0]]
        for factory in (fvs.CosineIndex, fvs.SimilarityIndex):
            target = factory(rows)
            for count in (0, 1):
                wrong_dim = fvs.SimilarityIndex([[1.0] * 3] * count, dimensions=3)
                wrong_metric = fvs.SimilarityIndex(rows[:count], "pearson_correlation", dimensions=2)
                for invalid in (wrong_dim, wrong_metric):
                    with self.assertRaises(ValueError):
                        target.scores_index(invalid)
                    with self.assertRaises(ValueError):
                        target.top_k_index(invalid, 0)
            for invalid in (rows, [], object(), "index.fvs"):
                with self.assertRaises(TypeError):
                    target.scores_index(invalid)
                with self.assertRaises(TypeError):
                    target.top_k_index(invalid, 0)
            source = factory(rows)
            for options in (
                dict(candidate_indices=[2]), dict(exclude_index=2),
                dict(exclude_indices=[None]), dict(exclude_indices=[None, 2]),
                dict(min_score=float("nan")),
                dict(candidate_indices=fvs.CandidateSelection([0], corpus_size=1)),
            ):
                with self.assertRaises(ValueError):
                    target.top_k_index(source, 0, **options)
            empty = factory([], dimensions=2)
            self.assertEqual(target.scores_index(empty), [])
            self.assertEqual(empty.scores_index(source), [[], []])
            self.assertEqual(empty.top_k_index(source, 0), [[], []])
            with self.assertRaises(ValueError):
                empty.top_k_index(source, 0, exclude_indices=[0, None])
        generic = fvs.SimilarityIndex(rows)
        for k in (-1, True, 1.5, "2"):
            with self.assertRaises(ValueError):
                generic.top_k_index(generic, k)
        for seed in (-1, True, 1.5, 2**64):
            with self.assertRaises(ValueError):
                generic.scores_index(generic, seed=seed)
            with self.assertRaises(ValueError):
                generic.top_k_index(generic, 0, seed=seed)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_saved_array_layouts_and_mutated_callers_preserve_prepared_queries(self):
        queries, rows = fixture()
        base = np.asarray(queries)
        padded = np.full((6, 74), np.nan)
        padded[::2, ::2] = base
        layouts = [np.asfortranarray(base), base.astype(np.float32),
                   base[::-1, ::-1], padded[::2, ::2], base.astype(">f8")]
        with tempfile.TemporaryDirectory() as folder:
            target_path, query_path = Path(folder) / "candidates.fvs", Path(folder) / "queries.fvs"
            for measure in MEASURES:
                fvs.SimilarityIndex(rows, measure).save(target_path)
                target = fvs.SimilarityIndex.load(target_path)
                for layout in layouts:
                    expected = oracle(layout.tolist(), rows, measure)
                    fvs.SimilarityIndex(layout, measure).save(query_path)
                    source = fvs.SimilarityIndex.load(query_path)
                    self.assert_scores(target.scores_index(source, seed=42), expected)
                mutable = base.copy()
                expected = oracle(mutable.tolist(), rows, measure)
                source = fvs.SimilarityIndex(mutable, measure)
                mutable.fill(np.nan)
                self.assert_scores(target.scores_index(source, seed=42), expected)

    def test_sampled_metrics_keep_candidate_seeds_when_queries_are_regrouped(self):
        queries, rows = fixture(1103)
        queries, rows = queries[:2], rows[:5]
        for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
            target = fvs.SimilarityIndex(rows, measure)
            for seed in (0, 17, 2**64 - 1):
                expected = oracle(queries, rows, measure, seed)
                source = fvs.SimilarityIndex(list(reversed(queries)), measure)
                self.assert_scores(target.scores_index(source, seed=seed), list(reversed(expected)))
                for query, scores in zip(queries, expected):
                    source = fvs.SimilarityIndex([query], measure)
                    self.assert_scores(target.scores_index(source, seed=seed), [scores])

    def test_concurrent_frozen_indexes_and_returned_results_are_independent(self):
        queries, rows = fixture()
        for measure in MEASURES:
            target = fvs.SimilarityIndex(rows, measure)
            source = fvs.SimilarityIndex(queries, measure)
            expected = ranked(oracle(queries, rows, measure), 4)
            before = (target.to_bytes(), source.to_bytes())

            def search(_):
                return target.top_k_index(source, 4, seed=42)

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                results = list(executor.map(search, range(6)))
            self.assertEqual(results, [expected] * 6)
            results[0][0].clear()
            self.assertEqual(target.top_k_index(source, 4, seed=42), expected)
            self.assertEqual((target.to_bytes(), source.to_bytes()), before)


if __name__ == "__main__":
    unittest.main()
