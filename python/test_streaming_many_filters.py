"""Batched stream filters against independently ranked full-corpus scores."""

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
    "pearson_correlation",
)


def fixture():
    rows = [[float((i * i + (row + 3) * i + 7 * row) % 29 - 14)
             for i in range(31)] for row in range(11)]
    rows[4] = [0.0] * 31
    rows[9] = rows[0][:]
    queries = [rows[0][:], rows[8][:],
               [float((i * i + 11 * i) % 19 - 9) for i in range(31)],
               [0.0] * 31]
    return queries, rows


def full_scores(queries, rows, measure, seed=42):
    return [json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(dict(
        query=query, candidates=rows, similarity_measure=measure, seed=seed,
    ))))["scores"] for query in queries]


def ranked(scores, eligible, excluded, threshold, k):
    return sorted(
        [(index, score) for index, score in enumerate(scores)
         if eligible[index] and index != excluded and score is not None
         and math.isfinite(score) and (threshold is None or score >= threshold)],
        key=lambda match: (-match[1], match[0]),
    )[:k]


class StreamingManyFilterTests(unittest.TestCase):
    def test_every_metric_filters_before_ranking_across_block_boundaries(self):
        queries, rows = fixture()
        excluded = [0, 8, None, 999]
        eligible = [index % 3 != 1 and index != 6 for index in range(len(rows))]
        for measure in MEASURES:
            scores = full_scores(queries, rows, measure)
            for partition in [[11], [0, 1, 0, 3, 2, 0, 5, 0]]:
                for k in [0, 1, 5, 20]:
                    with self.subTest(measure=measure, partition=partition, k=k):
                        stream = fvs.StreamingTopKMany(queries, k, measure, seed=42)
                        start = 0
                        for count in partition:
                            end = start + count
                            indices = [index - start for index in reversed(range(start, end))
                                       if index % 3 != 1]
                            if start % 2:
                                indices += indices
                            else:
                                indices = fvs.CandidateSelection(indices, corpus_size=count)
                            stream.add_block(
                                rows[start:end], candidate_indices=indices,
                                exclude_index=6 - start if start <= 6 < end else None,
                                exclude_indices=excluded, min_score=0.0,
                            )
                            self.assertEqual(stream.rows_seen, end)
                            self.assertEqual(stream.matches(), [
                                ranked(values[:end], eligible, skip, 0.0, k)
                                for values, skip in zip(scores, excluded)
                            ])
                            start = end

    def test_global_self_ids_survive_empty_blocks_and_keep_duplicate_vectors(self):
        queries = [[1.0, 0.0], [-1.0, 0.0]]
        excluded = [0, 3]
        stream = fvs.StreamingTopKMany(queries, 2)
        stream.add_block([[1.0, 0.0], [0.0, 1.0]],
                         exclude_indices=excluded, min_score=0.0)
        self.assertEqual(stream.matches(), [[(1, 0.0)], [(1, 0.0)]])
        stream.add_block([], exclude_indices=excluded)
        stream.add_block([[2.0, 0.0], [-1.0, 0.0], [0.0, 0.0]],
                         candidate_indices=[0, 1], exclude_indices=excluded, min_score=0.0)
        self.assertEqual(stream.rows_seen, 5)
        self.assertEqual(stream.matches(), [[(2, 1.0), (1, 0.0)], [(1, 0.0)]])
        before = stream.matches()
        stream.add_block([], exclude_indices=[sys.maxsize, sys.maxsize])
        self.assertEqual(stream.matches(), before)

    def test_common_and_per_query_filters_combine_before_truncation(self):
        rows = [[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
        stream = fvs.StreamingTopKMany([[1.0, 0.0], [-1.0, 0.0]], 1)
        stream.add_block(rows, candidate_indices=[2, 3], exclude_index=3, min_score=0.0)
        self.assertEqual(stream.matches(), [[(2, 0.0)], [(2, 0.0)]])
        stream.add_block(rows, candidate_indices=[1, 0, 1],
                         exclude_indices=[4, 5], min_score=1.0)
        self.assertEqual(stream.matches(), [[(5, 1.0)], [(2, 0.0)]])
        self.assertEqual(stream.rows_seen, 8)
        # New filters affect this append, never retroactively remove earlier hits.
        stream.add_block(rows, candidate_indices=[], exclude_indices=[5, 2], min_score=2.0)
        self.assertEqual(stream.matches(), [[(5, 1.0)], [(2, 0.0)]])
        self.assertEqual(stream.rows_seen, 12)

    def test_invalid_filters_are_transactional_even_when_no_scores_are_needed(self):
        rows = [[1.0, 0.0], [0.0, 1.0]]
        for queries in [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 0.0]] * 2, []]:
            for k in [0, 3]:
                stream = fvs.StreamingTopKMany(queries, k, dimensions=2)
                stream.add_block(rows)
                before = stream.matches()
                invalid = [
                    dict(candidate_indices=[2]), dict(candidate_indices=[-1]),
                    dict(candidate_indices=[True]), dict(candidate_indices=[0.5]),
                    dict(candidate_indices=[[0]]), dict(candidate_indices="0"),
                    dict(candidate_indices=fvs.CandidateSelection([0], corpus_size=3)),
                    dict(exclude_index=2), dict(exclude_index=-1),
                    dict(exclude_index=True), dict(exclude_index=0.5),
                    dict(exclude_indices=[None] * (len(queries) + 1)),
                    dict(exclude_indices=3), dict(exclude_indices="0"),
                    dict(min_score=math.nan), dict(min_score=math.inf),
                    dict(min_score=-math.inf), dict(min_score=True),
                    dict(min_score=1 + 0j), dict(candidate_indices=[], min_score=math.nan),
                ]
                invalid.extend(dict(exclude_indices=[value] + [None] * max(0, len(queries) - 1))
                               for value in [-1, True, 0.5, 2**100, "0", [0], 1 + 0j])
                for options in invalid:
                    with self.subTest(queries=len(queries), k=k, options=options):
                        with self.assertRaises(ValueError):
                            stream.add_block(rows, **options)
                        self.assertEqual(stream.rows_seen, 2)
                        self.assertEqual(stream.matches(), before)
                with self.assertRaises(ValueError):
                    stream.add_block([], exclude_index=0)
                with self.assertRaises(ValueError):
                    stream.add_block([[math.nan, 0.0]], candidate_indices=[],
                                     exclude_indices=[None] * len(queries))
                self.assertEqual(stream.rows_seen, 2)
                self.assertEqual(stream.matches(), before)
                stream.add_block([], exclude_indices=[999] * len(queries))
                stream.add_block(rows, exclude_indices=[999] * len(queries))
                self.assertEqual(stream.rows_seen, 4)

    def test_seeded_sampled_metrics_keep_global_streams_after_sparse_filtering(self):
        rng = random.Random(92801)
        queries = [[rng.uniform(-3, 3) for _ in range(1007)] for _ in range(2)]
        rows = [[rng.uniform(-2, 2) for _ in range(1007)] for _ in range(6)]
        excluded = [2, 5]
        eligible = [True, False, True, False, False, True]
        for measure in ["approximate_distance_correlation", "jensen_shannon_dependency_measure"]:
            scores = full_scores(queries, rows, measure, 17)
            expected = [ranked(values, eligible, skip, None, 5)
                        for values, skip in zip(scores, excluded)]
            for partition in [[6], [0, 2, 0, 1, 3]]:
                stream = fvs.StreamingTopKMany(queries, 5, measure, seed=17)
                start = 0
                for count in partition:
                    end = start + count
                    stream.add_block(
                        rows[start:end],
                        candidate_indices=[index - start for index in range(start, end)
                                           if index in [0, 2, 3, 5]],
                        exclude_index=3 - start if start <= 3 < end else None,
                        exclude_indices=excluded,
                    )
                    start = end
                with self.subTest(measure=measure, partition=partition):
                    self.assertEqual(stream.matches(), expected)

    def test_query_reordering_and_single_query_groups_keep_aligned_exclusions(self):
        queries, rows = fixture()
        excluded = [0, 8, None, 10]
        eligible = [index != 6 for index in range(len(rows))]
        for measure in MEASURES:
            scores = full_scores(queries, rows, measure)
            expected = [ranked(values, eligible, skip, None, 5)
                        for values, skip in zip(scores, excluded)]

            def search(group, self_ids):
                stream = fvs.StreamingTopKMany(group, 5, measure, seed=42)
                stream.add_block(rows[:4], exclude_indices=self_ids)
                stream.add_block(rows[4:], exclude_index=2, exclude_indices=self_ids)
                return stream.matches()

            with self.subTest(measure=measure):
                self.assertEqual(search(queries, excluded), expected)
                self.assertEqual(search(queries[::-1], excluded[::-1]), expected[::-1])
                self.assertEqual(search(queries[:1], excluded[:1]) +
                                 search(queries[1:], excluded[1:]), expected)

    def test_filtered_blocks_are_converted_once_and_results_are_snapshots(self):
        queries, rows = fixture()
        conversions = [0]

        class CountingReal:
            def __init__(self, value):
                self.value = value

            def __float__(self):
                conversions[0] += 1
                return self.value

        block = [[CountingReal(value) for value in row] for row in rows]
        stream = fvs.StreamingTopKMany(queries, 5, "spearman_rho", seed=42)
        excluded = [0, 8, None, 99]
        indices = [8, 2, 0, 8]
        stream.add_block(block, candidate_indices=indices, exclude_indices=excluded)
        self.assertEqual(conversions[0], len(rows) * len(rows[0]))
        expected = [ranked(values, [index in indices for index in range(len(rows))], skip, None, 5)
                    for values, skip in zip(full_scores(queries, rows, "spearman_rho"), excluded)]
        self.assertEqual(stream.matches(), expected)
        snapshot = stream.matches()
        indices.clear()
        excluded[:] = [None] * len(queries)
        for row in block:
            for value in row:
                value.value = 0.0
        snapshot[0].clear()
        self.assertEqual(stream.matches(), expected)

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_numpy_filter_layouts_types_and_empty_query_validation(self):
        queries, rows = fixture()
        queries = queries[:2]
        excluded = [0, 8]
        eligible = [index in [0, 2, 8] for index in range(len(rows))]
        expected = [ranked(values, eligible, skip, None, 5)
                    for values, skip in zip(full_scores(queries, rows, "cosine_similarity"), excluded)]
        padded = np.zeros((len(rows) * 2, len(rows[0]) * 2))
        padded[::2, ::2] = rows
        for block in [np.asarray(rows), np.asfortranarray(rows), padded[::2, ::2]]:
            stream = fvs.StreamingTopKMany(np.asarray(queries), 5, seed=42)
            stream.add_block(block, candidate_indices=np.array([8, 2, 0, 2], dtype=np.int64)[::-1],
                             exclude_indices=np.array(excluded, dtype=np.int64))
            self.assertEqual(stream.matches(), expected)
            before = stream.matches()
            for value in [np.array([True, False]), np.array([0.0, 8.0]),
                          np.array([[0, 8]]), np.array([0 + 0j, 8 + 0j]),
                          np.array([np.bool_(True), None], dtype=object)]:
                with self.assertRaises(ValueError):
                    stream.add_block(block, exclude_indices=value)
                self.assertEqual(stream.rows_seen, len(rows))
                self.assertEqual(stream.matches(), before)
        empty = fvs.StreamingTopKMany(np.empty((0, 31)), 0)
        empty.add_block(np.asarray(rows), exclude_indices=np.empty((0,), dtype=np.int64))
        self.assertEqual(empty.rows_seen, len(rows))
        with self.assertRaises(ValueError):
            empty.add_block(np.asarray(rows), exclude_indices=np.empty((0, 1), dtype=np.int64))
        self.assertEqual(empty.rows_seen, len(rows))


if __name__ == "__main__":
    unittest.main()
