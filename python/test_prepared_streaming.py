"""Prepared shards compose with raw blocks without changing global retrieval."""

import concurrent.futures
import gc
import json
import math
from pathlib import Path
import random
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


def fixture():
    rows = [[float((i * i + (row + 3) * i + 7 * row) % 29 - 14)
             for i in range(31)] for row in range(11)]
    rows[4] = [0.0] * 31
    rows[9] = rows[0][:]
    return [rows[0][:], rows[8][:], [0.0] * 31], rows


def full_scores(queries, rows, measure, seed=42):
    # The one-shot JSON path receives original coordinates and global row
    # positions. It does not use any prepared index or streaming accumulator.
    return [json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(dict(
        query=query, candidates=rows, similarity_measure=measure, seed=seed,
    ))))["scores"] for query in queries]


def ranked(scores, k, eligible=None, excluded=None, minimum=None):
    return sorted(
        [(row, score) for row, score in enumerate(scores)
         if score is not None and math.isfinite(score)
         and (eligible is None or row in eligible) and row != excluded
         and (minimum is None or score >= minimum)],
        key=lambda item: (-item[1], item[0]),
    )[:k]


class PreparedStreamingTests(unittest.TestCase):
    def test_all_metrics_mix_raw_and_restored_shards_against_full_score_oracle(self):
        queries, rows = fixture()
        for measure in MEASURES:
            scores = full_scores(queries, rows, measure)
            for k in [0, 1, 5, 20]:
                with self.subTest(measure=measure, k=k):
                    many = fvs.StreamingTopKMany(queries, k, measure, seed=42)
                    singles = [fvs.StreamingTopK(query, k, measure, seed=42)
                               for query in queries]
                    start = 0
                    for part, count in enumerate([0, 2, 3, 0, 6]):
                        end = start + count
                        if part == 1:
                            many.add_block(rows[start:end])
                            for stream in singles:
                                stream.add_block(rows[start:end])
                        else:
                            original = fvs.SimilarityIndex(
                                rows[start:end], measure, dimensions=31)
                            snapshot = original.to_bytes()
                            shard = fvs.SimilarityIndex.from_bytes(snapshot)
                            many.add_index(shard)
                            for stream in singles:
                                stream.add_index(shard)
                            self.assertEqual(shard.to_bytes(), snapshot)
                            del original, shard
                        self.assertEqual(many.rows_seen, end)
                        expected = [ranked(values[:end], k) for values in scores]
                        self.assertEqual(many.matches(), expected)
                        for stream, result in zip(singles, expected):
                            self.assertEqual(stream.rows_seen, end)
                            self.assertEqual(stream.matches(), result)
                        start = end

    def test_filters_use_local_shard_rows_and_global_per_query_self_ids(self):
        queries, rows = fixture()
        excluded = [0, 8, 1000]
        eligible = {i for i in range(len(rows)) if i % 3 != 1 and i != 6}
        for measure in MEASURES:
            with self.subTest(measure=measure):
                scores = full_scores(queries, rows, measure)
                many = fvs.StreamingTopKMany(queries, 5, measure, seed=42)
                single = fvs.StreamingTopK(queries[0], 5, measure, seed=42)
                for start, end in [(0, 2), (2, 2), (2, 7), (7, 11)]:
                    shard = fvs.SimilarityIndex(rows[start:end], measure, dimensions=31)
                    indices = [i - start for i in range(start, end) if i % 3 != 1]
                    selection = fvs.CandidateSelection(indices + indices,
                                                       corpus_size=end - start)
                    options = dict(candidate_indices=selection, min_score=0.0,
                                   exclude_index=6 - start if start <= 6 < end else None)
                    many.add_index(shard, exclude_indices=excluded, **options)
                    single.add_index(shard, **options)
                    self.assertEqual(many.matches(), [
                        ranked(values[:end], 5, eligible, skip, 0.0)
                        for values, skip in zip(scores, excluded)
                    ])
                    self.assertEqual(single.matches(),
                                     ranked(scores[0][:end], 5, eligible, minimum=0.0))
                before = many.matches()
                many.add_index(shard, candidate_indices=[],
                               exclude_indices=[0, 0, 0], min_score=2.0)
                self.assertEqual(many.matches(), before,
                                 "new filters must not remove earlier matches")
                self.assertEqual(many.rows_seen, 15)

    def test_sampled_metrics_keep_global_seeds_above_sampling_limit(self):
        rng = random.Random(92301)
        queries = [[rng.uniform(-3, 3) for _ in range(1007)] for _ in range(2)]
        rows = [[rng.uniform(-2, 2) for _ in range(1007)] for _ in range(7)]
        for measure in ("approximate_distance_correlation",
                        "jensen_shannon_dependency_measure"):
            for seed in (0, 17, 2**64 - 1):
                with self.subTest(measure=measure, seed=seed):
                    scores = full_scores(queries, rows, measure, seed)
                    many = fvs.StreamingTopKMany(queries, 6, measure, seed=seed)
                    many.add_block(rows[:2])
                    for start, end in [(2, 3), (3, 3), (3, 7)]:
                        shard = fvs.SimilarityIndex(rows[start:end], measure, dimensions=1007)
                        many.add_index(fvs.SimilarityIndex.from_bytes(shard.to_bytes()),
                                       exclude_indices=[2, 5])
                    self.assertEqual(many.matches(), [
                        ranked(values, 6, excluded=skip)
                        for values, skip in zip(scores, [2, 5])
                    ])

    def test_metric_shape_type_and_filter_errors_do_not_mutate_streams(self):
        rows = [[1.0, 0.0], [0.0, 1.0]]
        shard = fvs.SimilarityIndex(rows)
        incompatible = [
            fvs.SimilarityIndex(rows, "spearman_rho"),
            fvs.SimilarityIndex([], "spearman_rho", dimensions=2),
            fvs.SimilarityIndex([[1.0, 0.0, 2.0]]),
            fvs.SimilarityIndex([], dimensions=3),
        ]
        invalid_options = [
            dict(candidate_indices=[2]), dict(candidate_indices=[-1]),
            dict(candidate_indices=[True]), dict(candidate_indices=[0.5]),
            dict(candidate_indices=fvs.CandidateSelection([0], corpus_size=3)),
            dict(exclude_index=2), dict(exclude_index=True),
            dict(min_score=math.nan), dict(min_score=math.inf),
            dict(min_score=True), dict(min_score=1 + 0j),
            dict(candidate_indices=[], min_score=math.nan),
        ]
        for k in (0, 3):
            for queries in (rows, [[0.0, 0.0]], []):
                many = fvs.StreamingTopKMany(queries, k, dimensions=2)
                single = fvs.StreamingTopK([0.0, 0.0], k)
                for stream in (single, many):
                    stream.add_index(shard)
                    before = stream.matches()
                    for index in incompatible:
                        with self.assertRaises(ValueError):
                            stream.add_index(index, candidate_indices=[])
                    for invalid in (None, rows, shard.to_bytes(), object()):
                        with self.assertRaises(TypeError):
                            stream.add_index(invalid)
                    for options in invalid_options:
                        with self.assertRaises(ValueError):
                            stream.add_index(shard, **options)
                    self.assertEqual(stream.rows_seen, 2)
                    self.assertEqual(stream.matches(), before)
                before = many.matches()
                for invalid in ([None] * (len(queries) + 1), "0", 3,
                                [True] * max(1, len(queries)),
                                [-1] * max(1, len(queries))):
                    with self.assertRaises(ValueError):
                        many.add_index(shard, exclude_indices=invalid)
                self.assertEqual(many.rows_seen, 2)
                self.assertEqual(many.matches(), before)
                many.add_index(shard, exclude_indices=[999] * len(queries))
                single.add_index(shard)
                self.assertEqual((single.rows_seen, many.rows_seen), (4, 4))

    def test_cosine_shards_load_from_files_and_can_be_released_after_each_append(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"shard-{i}.fvs" for i in range(2)]
            fvs.CosineIndex([[1.0, 0.0], [0.0, 0.0]]).save(paths[0])
            fvs.CosineIndex([[2.0, 0.0], [-1.0, 0.0]]).save(paths[1])
            many = fvs.StreamingTopKMany([[1.0, 0.0], [-1.0, 0.0]], 2)
            single = fvs.StreamingTopK([1.0, 0.0], 2)
            for path in paths:
                index = fvs.CosineIndex.load(path)
                many.add_index(index)
                single.add_index(index)
                del index
                gc.collect()
            self.assertEqual(single.matches(), [(0, 1.0), (2, 1.0)])
            self.assertEqual(many.matches(), [
                [(0, 1.0), (2, 1.0)], [(3, 1.0), (0, -1.0)],
            ])
            self.assertEqual((single.rows_seen, many.rows_seen), (4, 4))
            other = fvs.StreamingTopK([1.0, 2.0], 0, "spearman_rho")
            with self.assertRaises(ValueError):
                other.add_index(fvs.CosineIndex([], dimensions=2))

    def test_prepared_index_is_shareable_between_concurrent_independent_streams(self):
        queries, rows = fixture()
        for measure in ("cosine_similarity", "spearman_rho",
                        "normalized_mutual_information", "jensen_shannon_dependency_measure"):
            shard = fvs.SimilarityIndex(rows, measure)
            before = shard.to_bytes()
            expected = [ranked(values, 4) for values in full_scores(queries, rows, measure)]

            def search(_):
                stream = fvs.StreamingTopKMany(queries, 4, measure, seed=42)
                stream.add_index(shard)
                return stream.matches()

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                self.assertEqual(list(executor.map(search, range(6))), [expected] * 6)
            self.assertEqual(shard.to_bytes(), before)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_shards_keep_logical_array_layout_and_snapshot_ownership(self):
        queries, rows = fixture()
        candidates = np.asarray(rows)
        padded = np.full((22, 62), np.nan)
        padded[::2, ::2] = candidates
        layouts = [np.asfortranarray(candidates),
                   candidates[::-1, ::-1].copy()[::-1, ::-1], padded[::2, ::2]]
        for measure in ("cosine_similarity", "spearman_rho", "normalized_mutual_information"):
            expected = [ranked(values, 5) for values in full_scores(queries, rows, measure)]
            for layout in layouts:
                source = layout.copy(order="K")
                shard = fvs.SimilarityIndex(layout, measure)
                snapshot = shard.to_bytes()
                stream = fvs.StreamingTopKMany(queries, 5, measure, seed=42)
                stream.add_index(shard)
                np.testing.assert_array_equal(layout, source)
                self.assertEqual(stream.matches(), expected)
                self.assertEqual(shard.to_bytes(), snapshot)
            source = candidates.copy()
            shard = fvs.SimilarityIndex(source, measure)
            source.fill(0)
            stream = fvs.StreamingTopKMany(queries, 5, measure, seed=42)
            stream.add_index(shard)
            self.assertEqual(stream.matches(), expected)


if __name__ == "__main__":
    unittest.main()
