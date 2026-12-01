"""Streaming retrieval can own saved query preparation without raw queries."""

from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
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


def fixture(dimensions=37):
    rows = [[float((c * c + (r + 3) * c + r * 7) % 29 - 14)
             for c in range(dimensions)] for r in range(8)]
    rows[1] = [3.] * dimensions
    rows[7] = rows[0][:]
    return [rows[0][:], rows[1][:], rows[3][:]], rows


def oracle(queries, rows, measure, seed=191):
    return [json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(dict(
        query=query, candidates=rows, similarity_measure=measure, seed=seed,
    ))))["scores"] for query in queries]


def ranked(scores, k, eligible=None, self_ids=None, minimum=None):
    return [sorted(
        [(i, score) for i, score in enumerate(row)
         if score is not None and (eligible is None or i in eligible)
         and (self_ids is None or i != self_ids[q])
         and (minimum is None or score >= minimum)],
        key=lambda item: (-item[1], item[0]),
    )[:k] for q, row in enumerate(scores)]


class PreparedQueryStreamingTests(unittest.TestCase):
    def test_all_metrics_own_saved_queries_across_raw_index_and_file_blocks(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "candidates.fvs"
            for measure in MEASURES:
                queries, rows = fixture()
                expected = ranked(oracle(queries, rows, measure), 4)
                source = fvs.SimilarityIndex.from_bytes(fvs.SimilarityIndex(queries, measure).to_bytes())
                before = source.to_bytes()
                many = fvs.StreamingTopKMany.from_index(source, 4, seed=191)
                singles = [fvs.StreamingTopK.from_index(source, 4, query_row=i, seed=191)
                           for i in range(len(queries))]
                self.assertEqual(source.to_bytes(), before)
                self.assertEqual((len(many), many.dimensions, many.similarity_measure, many.k),
                                 (3, 37, measure, 4))
                queries[0][0] = 1e100
                del source, queries
                gc.collect()
                prepared = fvs.SimilarityIndex(rows[3:5], measure)
                fvs.SimilarityIndex(rows[5:], measure).save(path)
                for stream in [many] + singles:
                    stream.add_block(rows[:3])
                    stream.add_index(prepared)
                    stream.add_file(path, chunk_rows=1)
                    self.assertEqual(stream.rows_seen, len(rows))
                with self.subTest(measure=measure):
                    self.assertEqual(many.matches(), expected)
                    self.assertEqual([stream.matches() for stream in singles], expected)

    def test_global_self_ids_and_block_filters_match_raw_query_scores(self):
        queries, rows = fixture(31)
        self_ids = [0, 1, 3]
        for measure in MEASURES:
            scores = oracle(queries, rows, measure)
            source = fvs.SimilarityIndex.from_bytes(fvs.SimilarityIndex(queries, measure).to_bytes())
            stream = fvs.StreamingTopKMany.from_index(source, 4, seed=191)
            eligible = set()
            for part, (start, end) in enumerate(((0, 3), (3, 5), (5, 8))):
                count = end - start
                options = dict(candidate_indices=[count - 1, 0, 0], exclude_index=1,
                               exclude_indices=self_ids, min_score=-0.5)
                if part == 0:
                    stream.add_block(rows[start:end], **options)
                else:
                    stream.add_index(fvs.SimilarityIndex(rows[start:end], measure), **options)
                eligible.update(start + i for i in (0, count - 1) if i != 1)
                expected = ranked([row[:end] for row in scores], 4, eligible, self_ids, -0.5)
                self.assertEqual(stream.matches(), expected, measure)
            before = stream.matches()
            with self.assertRaises(ValueError):
                stream.add_index(fvs.SimilarityIndex(rows, measure), exclude_indices=[None])
            self.assertEqual(stream.matches(), before)
            self.assertEqual(stream.rows_seen, len(rows))

    def test_sampled_queries_above_cap_keep_global_ids_and_corrupt_files_roll_back(self):
        queries, rows = fixture(1031)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "candidates.fvs"
            bad = Path(folder) / "bad.fvs"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                source = fvs.SimilarityIndex.from_bytes(fvs.SimilarityIndex(queries, measure).to_bytes())
                expected = ranked(oracle(queries, rows, measure, seed=2**64-1), 4)
                many = fvs.StreamingTopKMany.from_index(source, 4, seed=2**64-1)
                single = fvs.StreamingTopK.from_index(source, 4, 2, seed=2**64-1)
                fvs.SimilarityIndex(rows[2:], measure).save(path)
                corrupt = bytearray(path.read_bytes())
                corrupt[-1] ^= 1
                bad.write_bytes(corrupt)
                for stream in (many, single):
                    stream.add_block(rows[:2])
                    before = stream.matches()
                    with self.assertRaises(ValueError):
                        stream.add_file(bad, chunk_rows=1)
                    self.assertEqual(stream.matches(), before)
                    self.assertEqual(stream.rows_seen, 2)
                    stream.add_file(path, chunk_rows=2)
                self.assertEqual(many.matches(), expected)
                self.assertEqual(single.matches(), expected[2])

    def test_cosine_convenience_inputs_defaults_and_empty_query_shapes(self):
        rows = [[1., 0.], [0., 1.], [0., 0.]]
        for factory in (fvs.CosineIndex, fvs.SimilarityIndex):
            source = factory.from_bytes(factory(rows).to_bytes())
            default = fvs.StreamingTopK.from_index(source, 3)
            selected = fvs.StreamingTopK.from_index(source, 3, query_row=1)
            many = fvs.StreamingTopKMany.from_index(source, 3)
            for stream in (default, selected, many):
                stream.add_index(source)
            self.assertEqual(default.matches(), [(0, 1.), (1, 0.)])
            self.assertEqual(selected.matches(), [(1, 1.), (0, 0.)])
            self.assertEqual(many.matches(), [default.matches(), selected.matches(), []])
            empty = factory([], dimensions=7)
            stream = fvs.StreamingTopKMany.from_index(empty, 0)
            self.assertEqual((len(stream), stream.dimensions), (0, 7))
            stream.add_block([[0.] * 7])
            self.assertEqual((stream.rows_seen, stream.matches()), (1, []))
            with self.assertRaises(ValueError):
                stream.add_block([[0.] * 6])
            with self.assertRaises(ValueError):
                fvs.StreamingTopK.from_index(empty, 0)

    def test_constructor_argument_errors_and_rejected_blocks_preserve_state(self):
        source = fvs.SimilarityIndex([[1., 2.], [3., 4.]])
        for value in (-1, True, 1.5, 2**100):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    fvs.StreamingTopK.from_index(source, 0, query_row=value)
                for cls in (fvs.StreamingTopK, fvs.StreamingTopKMany):
                    with self.assertRaises(ValueError):
                        cls.from_index(source, value)
                    with self.assertRaises(ValueError):
                        cls.from_index(source, 0, seed=value)
        for value in ([], b"FVSIDX", None, object()):
            for cls in (fvs.StreamingTopK, fvs.StreamingTopKMany):
                with self.assertRaises(TypeError):
                    cls.from_index(value, 0)
        with self.assertRaises(ValueError):
            fvs.StreamingTopK.from_index(source, 0, query_row=2)
        mismatch = fvs.SimilarityIndex([[1., 2.]], "spearman_rho")
        for cls in (fvs.StreamingTopK, fvs.StreamingTopKMany):
            stream = cls.from_index(source, 0)
            stream.add_block([[1., 2.]])
            with self.assertRaises(ValueError):
                stream.add_index(mismatch)
            self.assertEqual(stream.rows_seen, 1)

    @unittest.skipUnless(np is not None, "NumPy is required for buffer layout tests")
    def test_numpy_layouts_and_concurrent_constructors_keep_prepared_sources_immutable(self):
        values = np.arange(9 * 37, dtype=np.float64).reshape(9, 37) % 17
        layouts = (values.astype(np.float32), np.asfortranarray(values), values[::-2, ::-2])
        for measure in MEASURES:
            for rows in layouts:
                source = fvs.SimilarityIndex.from_bytes(fvs.SimilarityIndex(rows, measure).to_bytes())
                before = source.to_bytes()
                expected = source.top_k_index(source, 3, seed=191)

                def search(_):
                    stream = fvs.StreamingTopKMany.from_index(source, 3, seed=191)
                    stream.add_index(source)
                    return stream.matches()

                with ThreadPoolExecutor(max_workers=3) as pool:
                    actual = list(pool.map(search, range(6)))
                self.assertEqual(actual, [expected] * 6)
                self.assertEqual(source.to_bytes(), before)
        for row in (np.int32(0), np.int64(1)):
            stream = fvs.StreamingTopK.from_index(fvs.CosineIndex([[1., 0.], [0., 1.]]), np.int64(1), row)
            self.assertEqual(stream.k, 1)


if __name__ == "__main__":
    unittest.main()
