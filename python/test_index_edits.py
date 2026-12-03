"""Prepared lifecycle updates preserve all metrics, IDs, and saved state."""

import concurrent.futures
import math
from pathlib import Path
import random
import struct
import tempfile
import unittest

import fast_vector_similarity as fvs
import numpy as np


MEASURES = (
    "cosine_similarity", "pearson_correlation", "spearman_rho", "kendall_tau",
    "hoeffding_d", "normalized_mutual_information",
    "jensen_shannon_dependency_measure", "distance_correlation",
    "approximate_distance_correlation",
)


def fixture(dimensions=43):
    rows = [[float((j * j + (i + 3) * j + 7 * i) % 37 - 18)
             for j in range(dimensions)] for i in range(11)]
    rows[4] = [0.] * dimensions
    rows[9] = rows[0].copy()
    return rows


def bits(value):
    return None if value is None or math.isnan(value) else struct.pack("<d", value)


def ranked_bits(rows):
    return [[(row, bits(score)) for row, score in matches] for matches in rows]


class PreparedIndexEditTests(unittest.TestCase):
    def test_all_metrics_raw_and_prepared_updates_match_full_rebuild(self):
        rows = fixture()
        added = np.asarray(rows[7:], dtype=np.float64)
        replacements = [rows[8][::-1], rows[3], rows[2]]
        ids = [9, 1, 7]
        updated_rows = [row.copy() for row in rows]
        for row_id, replacement in zip(ids, replacements):
            updated_rows[row_id] = replacement.copy()
        queries = [rows[0], rows[6], [0.] * 43]
        for measure in MEASURES:
            with self.subTest(measure=measure):
                original = fvs.SimilarityIndex.from_bytes(
                    fvs.SimilarityIndex(rows[:7], measure).to_bytes())
                before = original.to_bytes()
                appended = fvs.SimilarityIndex(rows, measure)
                rebuilt = fvs.SimilarityIndex(updated_rows, measure)
                incoming = fvs.SimilarityIndex.from_bytes(
                    fvs.SimilarityIndex(added, measure).to_bytes())
                prepared = fvs.SimilarityIndex.from_bytes(
                    fvs.SimilarityIndex(replacements, measure).to_bytes())
                for joined in (original.with_appended(added),
                               original.with_appended_index(incoming)):
                    self.assertEqual(joined.to_bytes(), appended.to_bytes())
                    for edited in (joined.with_replaced(ids, replacements),
                                   joined.with_replaced_index(ids, prepared)):
                        self.assertEqual(edited.to_bytes(), rebuilt.to_bytes())
                        self.assertEqual((len(edited), edited.dimensions,
                                          edited.similarity_measure), (11, 43, measure))
                        options = dict(seed=42, candidate_indices=[0, 1, 2, 6, 7, 9, 10],
                                       exclude_index=2, exclude_indices=[0, 6, None])
                        self.assertEqual(ranked_bits(edited.top_k_many(queries, 5, **options)),
                                         ranked_bits(rebuilt.top_k_many(queries, 5, **options)))
                        actual = edited.scores_many(queries, seed=42)
                        expected = rebuilt.scores_many(queries, seed=42)
                        self.assertEqual([[bits(v) for v in row] for row in actual],
                                         [[bits(v) for v in row] for row in expected])
                self.assertEqual(original.to_bytes(), before)

    def test_removals_are_undefined_for_every_metric_and_persist_and_revive(self):
        rows = fixture()
        removed_ids = {1, 6, 10}
        with tempfile.TemporaryDirectory() as directory:
            for measure in MEASURES:
                with self.subTest(measure=measure):
                    original = fvs.SimilarityIndex(rows, measure)
                    before = original.to_bytes()
                    selection = fvs.CandidateSelection(range(11), corpus_size=11)
                    removed = original.without_rows([6, 1, 6, 10])
                    self.assertEqual(len(removed), 11)
                    self.assertEqual(removed.without_rows([10, 6, 1]).to_bytes(),
                                     removed.to_bytes())
                    path = Path(directory) / (measure + ".fvs")
                    removed.save(path)
                    restored = fvs.SimilarityIndex.load(path)
                    self.assertEqual(restored.to_bytes(), removed.to_bytes())
                    for query in (rows[0], rows[4], rows[8]):
                        scores = original.scores(query, seed=71)
                        actual = restored.scores(query, seed=71)
                        self.assertEqual([bits(v) for v in actual],
                                         [None if i in removed_ids else bits(v)
                                          for i, v in enumerate(scores)])
                        expected = [(i, v) for i, v in original.top_k(query, 11, seed=71)
                                    if i not in removed_ids]
                        self.assertEqual(restored.top_k(query, 11, seed=71,
                                                       candidate_indices=selection), expected)
                    prepared_results = original.top_k_index(restored, 5, seed=71)
                    graph = restored.pairwise_top_k(5, seed=71)
                    for row_id in removed_ids:
                        self.assertEqual(prepared_results[row_id], [])
                        self.assertEqual(graph[row_id], [])
                    self.assertFalse(any(i in removed_ids for neighbors in graph
                                         for i, _ in neighbors))
                    stream = fvs.StreamingTopKMany([rows[0], rows[8]], 5, measure, seed=71)
                    stream.add_index(restored)
                    self.assertEqual(stream.rows_seen, 11)
                    self.assertEqual(stream.matches(), restored.top_k_many(
                        [rows[0], rows[8]], 5, seed=71))
                    revived = restored.with_replaced_index(
                        [10, 1, 6], fvs.SimilarityIndex([rows[10], rows[1], rows[6]], measure))
                    self.assertEqual(revived.to_bytes(), before)
                    self.assertEqual(original.to_bytes(), before)

    def test_mutations_keep_angular_and_cross_metric_reranking_aligned(self):
        rows = fixture()
        additions = [rows[2][::-1], rows[7]]
        replacements = [rows[3][::-1], rows[8]]
        query = rows[0]
        for measure in MEASURES:
            with self.subTest(measure=measure):
                angular = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=3, bits=3, seed=9)
                target = fvs.SimilarityIndex(rows, measure)
                angular = angular.with_appended(additions).with_replaced([7, 1], replacements)
                target = target.with_appended(additions).with_replaced([7, 1], replacements)
                angular = angular.without_rows([3, 9])
                target = target.without_rows([3, 9])
                eligible = angular.candidates(query, probes_per_table=8)
                expected = target.top_k(query, 7, seed=901, candidate_indices=eligible)
                self.assertEqual(angular.top_k_reranked(
                    query, target, 7, seed=901, probes_per_table=8), expected)
                self.assertEqual((len(angular), len(target)), (13, 13))

    def test_sampled_distance_updates_preserve_original_seeded_row_streams(self):
        rng = random.Random(3127)
        rows = [[rng.uniform(-2, 2) for _ in range(1_037)] for _ in range(8)]
        replacements = [[rng.uniform(-2, 2) for _ in range(1_037)] for _ in range(2)]
        measure = "approximate_distance_correlation"
        edited = fvs.SimilarityIndex(rows[:4], measure).with_appended_index(
            fvs.SimilarityIndex(rows[4:], measure)).with_replaced([7, 1], replacements)
        expected_rows = [row.copy() for row in rows]
        expected_rows[7], expected_rows[1] = replacements
        expected = fvs.SimilarityIndex(expected_rows, measure)
        queries = [rows[0], rows[3], replacements[0]]
        reference = expected.top_k_many(queries, 8, seed=793)
        self.assertEqual(ranked_bits(edited.top_k_many(queries, 8, seed=793)),
                         ranked_bits(reference))
        self.assertEqual(edited.top_k_many(queries[::-1], 8, seed=793), reference[::-1])
        self.assertEqual(edited.top_k_many(queries[:1], 8, seed=793)
                         + edited.top_k_many(queries[1:], 8, seed=793), reference)
        self.assertNotEqual(ranked_bits(reference), ranked_bits(
            edited.top_k_many(queries, 8, seed=794)))

    def test_cosine_convenience_interoperates_and_retains_none(self):
        rows = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        for incoming_type in (fvs.CosineIndex, fvs.SimilarityIndex):
            with self.subTest(incoming_type=incoming_type.__name__):
                original = fvs.CosineIndex(rows)
                extended = original.with_appended_index(incoming_type([rows[0]]))
                edited = extended.with_replaced_index([3, 0], incoming_type([rows[2], rows[1]]))
                removed = edited.without_rows([1, 3, 1])
                self.assertIsInstance(removed, fvs.CosineIndex)
                self.assertEqual(removed.scores(rows[0]), [0., None, 0., None])
                self.assertEqual(removed.top_k(rows[0], 9), [(0, 0.), (2, 0.)])
                restored = fvs.CosineIndex.from_bytes(removed.to_bytes())
                self.assertEqual(restored.scores_index(restored),
                                 [[1., None, 0., None], [None] * 4,
                                  [0., None, 1., None], [None] * 4])
                revived = restored.with_replaced([1, 3], [rows[1], rows[2]])
                self.assertEqual(revived.to_bytes(), edited.to_bytes())
                self.assertEqual(original.to_bytes(), fvs.CosineIndex(rows).to_bytes())
                self.assertEqual(original.with_appended([]).to_bytes(), original.to_bytes())

    def test_strided_inputs_concurrent_generations_and_owned_iterators(self):
        storage = np.arange(18 * 14, dtype=np.float64).reshape(18, 14) - 77.
        rows = storage[:7, ::2]
        additions = storage[8:16:2, ::-2]
        replacements = np.asfortranarray(additions[:2])
        original = fvs.SimilarityIndex(rows, "spearman_rho")
        before = original.to_bytes()
        chunks = original.pairwise_similarity_chunks(chunk_size=3)
        expected_pairs = original.pairwise_similarity_condensed()
        expected_rows = rows.copy()
        expected_rows[[6, 1]] = replacements
        expected = fvs.SimilarityIndex(expected_rows, "spearman_rho").to_bytes()
        expected_joined = fvs.SimilarityIndex(np.concatenate([rows, additions]),
                                            "spearman_rho").to_bytes()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            replacement = pool.submit(original.with_replaced, [6, 1], replacements)
            addition = pool.submit(original.with_appended, additions)
            deletion = pool.submit(original.without_rows, [2, 5])
            replaced, appended, removed = replacement.result(), addition.result(), deletion.result()
        storage[:] = 0.
        replacements[:] = 0.
        self.assertEqual(replaced.to_bytes(), expected)
        self.assertEqual(appended.to_bytes(), expected_joined)
        self.assertEqual(original.to_bytes(), before)
        self.assertEqual(removed.top_k_index(removed, 3)[2], [])
        del original
        actual = [score for _, chunk in chunks for score in chunk]
        self.assertEqual([bits(v) for v in actual], [bits(v) for v in expected_pairs])

    def test_invalid_inputs_and_empty_edits_validate_the_complete_schema(self):
        rows = [[1., 2., 3.], [3., 1., 2.]]
        for factory in (fvs.CosineIndex, fvs.SimilarityIndex):
            original = factory(rows)
            before = original.to_bytes()
            for invalid in (None, 0, True, "0", [-1], [2], [True], [1.5],
                            [1 + 0j], [10 ** 100], [[0]], np.empty((0, 2), dtype=int)):
                with self.subTest(factory=factory.__name__, invalid=invalid):
                    with self.assertRaises(ValueError):
                        original.with_replaced(invalid, [rows[0]])
                    with self.assertRaises(ValueError):
                        original.with_replaced_index(invalid, factory([rows[0]]))
                    with self.assertRaises(ValueError):
                        original.without_rows(invalid)
            for ids, incoming in (([1, 1], rows), ([], rows), ([0], []), ([0, 1], rows[:1])):
                with self.assertRaises(ValueError):
                    original.with_replaced(ids, incoming)
                with self.assertRaises(ValueError):
                    original.with_replaced_index(ids, factory(incoming, dimensions=3))
            for incoming in ([[1., 2.]], [[1., 2., float("nan")]], [[True, 2., 3.]],
                             [[1j, 2., 3.]], [[1., 2., float("inf")]]):
                with self.assertRaises(ValueError):
                    original.with_appended(incoming)
                with self.assertRaises(ValueError):
                    original.with_replaced([0], incoming)
            for incoming in (fvs.SimilarityIndex([], dimensions=2),
                             fvs.SimilarityIndex([], "pearson_correlation", dimensions=3)):
                with self.assertRaises(ValueError):
                    original.with_appended_index(incoming)
                with self.assertRaises(ValueError):
                    original.with_replaced_index([], incoming)
            with self.assertRaises(TypeError):
                original.with_appended_index(rows)
            with self.assertRaises(TypeError):
                original.with_replaced_index([0], rows[:1])
            for edited in (original.with_appended([]), original.without_rows([]),
                           original.with_replaced([], []), original.with_appended_index(
                               factory([], dimensions=3)), original.with_replaced_index(
                                   [], factory([], dimensions=3))):
                self.assertEqual(edited.to_bytes(), before)
            self.assertEqual(original.to_bytes(), before)

    def test_zero_width_and_small_hoeffding_generations_remain_roundtrippable(self):
        for measure in MEASURES:
            with self.subTest(measure=measure):
                original = fvs.SimilarityIndex([[], []], measure)
                edited = original.with_appended([[]]).without_rows([0, 2]).with_replaced([1], [[]])
                self.assertEqual((len(edited), edited.dimensions), (3, 0))
                restored = fvs.SimilarityIndex.from_bytes(edited.to_bytes())
                self.assertEqual(restored.top_k([], 3, seed=4), [])
                self.assertEqual(restored.top_k_index(restored, 3, seed=4), [[], [], []])
        for dimensions in range(1, 6):
            rows = fixture(dimensions)
            original = fvs.SimilarityIndex(rows, "hoeffding_d")
            removed = original.without_rows([0, 6, 10])
            restored = fvs.SimilarityIndex.from_bytes(removed.to_bytes())
            self.assertEqual(restored.to_bytes(), removed.to_bytes())
            self.assertEqual(restored.top_k_index(restored, 3)[0], [])


if __name__ == "__main__":
    unittest.main()
