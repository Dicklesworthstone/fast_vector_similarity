"""Saved prepared corpora stream transactionally through bounded row chunks."""

import concurrent.futures
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


MEASURES = (
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d",
    "normalized_mutual_information", "cosine_similarity", "distance_correlation",
    "pearson_correlation",
)


def fixture(dimensions=37):
    rows = [[float((i * i + (r + 3) * i + 7 * r) % 31 - 15)
             for i in range(dimensions)] for r in range(11)]
    rows[4] = [0.0] * dimensions
    rows[9] = rows[0][:]
    return [rows[0][:], rows[8][:], [0.0] * dimensions], rows


def oracle(queries, rows, measure, k, eligible=None, excluded=None, minimum=None):
    results = []
    for q, query in enumerate(queries):
        scores = json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(dict(
            query=query, candidates=rows, similarity_measure=measure, seed=42,
        ))))["scores"]
        skip = None if excluded is None else excluded[q]
        results.append(sorted(
            [(i, score) for i, score in enumerate(scores)
             if score is not None and math.isfinite(score)
             and (eligible is None or i in eligible) and i != skip
             and (minimum is None or score >= minimum)],
            key=lambda item: (-item[1], item[0]),
        )[:k])
    return results


class StreamingPersistenceTests(unittest.TestCase):
    def test_all_metrics_and_chunks_match_independent_global_score_oracle(self):
        queries, rows = fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prepared.fvs"
            for measure in MEASURES:
                expected = oracle(queries, rows, measure, 6)
                fvs.SimilarityIndex(rows[2:9], measure).save(path)
                for chunk_rows in (1, 3, 1000):
                    with self.subTest(measure=measure, chunk_rows=chunk_rows):
                        many = fvs.StreamingTopKMany(queries, 6, measure, seed=42)
                        single = fvs.StreamingTopK(queries[0], 6, measure, seed=42)
                        for stream in (many, single):
                            stream.add_block(rows[:2])
                            stream.add_file(path, chunk_rows=chunk_rows)
                            stream.add_index(fvs.SimilarityIndex(rows[9:], measure))
                            self.assertEqual(stream.rows_seen, len(rows))
                        self.assertEqual(many.matches(), expected)
                        self.assertEqual(single.matches(), expected[0])

    def test_filters_address_whole_file_and_self_ids_address_whole_stream(self):
        queries, rows = fixture()
        self_ids = [0, 8, 999]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "filtered.fvs"
            for measure in MEASURES:
                fvs.SimilarityIndex(rows[2:], measure).save(path)
                selection = fvs.CandidateSelection([0, 2, 4, 6, 8, 2], corpus_size=9)
                # Prefix rows have no threshold; file rows are filtered before
                # each chunk's selection, not after its top-k has been chosen.
                eligible = {0, 1, 2, 4, 8, 10}
                for chunk_rows in (1, 4, 99):
                    with self.subTest(measure=measure, chunk_rows=chunk_rows):
                        many = fvs.StreamingTopKMany(queries, 3, measure, seed=42)
                        many.add_block(rows[:2], exclude_indices=self_ids, min_score=0.0)
                        many.add_file(path, chunk_rows=chunk_rows,
                                      candidate_indices=selection, exclude_index=4,
                                      exclude_indices=self_ids, min_score=0.0)
                        self.assertEqual(many.matches(), oracle(
                            queries, rows, measure, 3, eligible, self_ids, 0.0))
                        self.assertEqual(many.rows_seen, 11)
                        single = fvs.StreamingTopK(queries[0], 3, measure, seed=42)
                        single.add_block(rows[:2], min_score=0.0)
                        single.add_file(path, chunk_rows=chunk_rows,
                                        candidate_indices=selection, exclude_index=4,
                                        min_score=0.0)
                        self.assertEqual(single.matches(), oracle(
                            queries[:1], rows, measure, 3, eligible, minimum=0.0)[0])

    def test_corruption_truncation_and_trailer_roll_back_even_after_scoring(self):
        queries, rows = fixture()
        for measure in MEASURES:
            data = fvs.SimilarityIndex(rows, measure).to_bytes()
            damaged = bytearray(data)
            damaged[-1] ^= 1  # Checksum failure occurs after every row was read.
            variants = (bytes(damaged), data[:-1], data[:-9], data + b"trailing")
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "bad.fvs"
                for k in (0, 5):
                    streams = [
                        fvs.StreamingTopK(queries[0], k, measure, seed=42),
                        fvs.StreamingTopKMany(queries, k, measure, seed=42),
                        fvs.StreamingTopKMany([], k, measure, dimensions=37, seed=42),
                    ]
                    for stream in streams:
                        stream.add_block(rows[:2])
                        before = (stream.rows_seen, stream.matches())
                        for payload in variants:
                            with self.subTest(measure=measure, k=k, size=len(payload)):
                                path.write_bytes(payload)
                                with self.assertRaises(ValueError):
                                    stream.add_file(path, chunk_rows=2)
                                self.assertEqual((stream.rows_seen, stream.matches()), before)
                        path.write_bytes(data)
                        stream.add_file(path, chunk_rows=2)
                        self.assertEqual(stream.rows_seen, 13)

    def test_validation_errors_leave_existing_results_and_progress_unchanged(self):
        queries, rows = fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "good.fvs"
            fvs.CosineIndex(rows).save(path)
            for stream in (fvs.StreamingTopK(queries[0], 4, seed=42),
                           fvs.StreamingTopKMany(queries, 4, seed=42)):
                stream.add_block(rows[:2])
                before = (stream.rows_seen, stream.matches())
                options = [
                    dict(chunk_rows=0), dict(chunk_rows=-1), dict(chunk_rows=True),
                    dict(chunk_rows=1.5), dict(chunk_rows="2"),
                    dict(candidate_indices=[11]), dict(exclude_index=11),
                    dict(min_score=float("nan")),
                    dict(candidate_indices=fvs.CandidateSelection([0], corpus_size=1)),
                ]
                if isinstance(stream, fvs.StreamingTopKMany):
                    options.append(dict(exclude_indices=[0]))
                for option in options:
                    with self.subTest(option=option):
                        with self.assertRaises(ValueError):
                            stream.add_file(path, **option)
                        self.assertEqual((stream.rows_seen, stream.matches()), before)
                wrong = Path(folder) / "wrong.fvs"
                for index in (fvs.SimilarityIndex(rows, "spearman_rho"),
                              fvs.CosineIndex([[1.0, 2.0]])):
                    index.save(wrong)
                    with self.assertRaises(ValueError):
                        stream.add_file(wrong)
                    self.assertEqual((stream.rows_seen, stream.matches()), before)
                with self.assertRaises(FileNotFoundError):
                    stream.add_file(Path(folder) / "missing")
                self.assertEqual((stream.rows_seen, stream.matches()), before)

    def test_empty_files_zero_dimensions_and_skipped_rows_still_advance(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.fvs"
            for measure in MEASURES:
                for dimensions, rows in ((3, []), (0, []), (0, [[], [], []])):
                    with self.subTest(measure=measure, dimensions=dimensions, rows=len(rows)):
                        fvs.SimilarityIndex(rows, measure, dimensions=dimensions).save(path)
                        streams = (
                            fvs.StreamingTopK([0.0] * dimensions, 3, measure, seed=42),
                            fvs.StreamingTopKMany([], 3, measure,
                                                dimensions=dimensions, seed=42),
                        )
                        for stream in streams:
                            stream.add_file(path, chunk_rows=1)
                            self.assertEqual(stream.rows_seen, len(rows))
                            self.assertEqual(stream.matches(), [])
            rows = [[1.0, 0.0], [0.0, 1.0]]
            fvs.CosineIndex(rows).save(path)
            stream = fvs.StreamingTopK([1.0, 0.0], 2, seed=42)
            stream.add_file(path, candidate_indices=[])
            self.assertEqual((stream.rows_seen, stream.matches()), (2, []))
            stream.add_file(path)
            self.assertEqual(stream.matches(), [(2, 1.0), (3, 0.0)])

    def test_pathlike_bytes_and_concurrent_readers(self):
        class CustomPath:
            def __init__(self, path):
                self.path = path
            def __fspath__(self):
                return self.path

        queries, rows = fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prepared é.fvs"
            fvs.CosineIndex(rows).save(path)
            expected = oracle(queries, rows, "cosine_similarity", 5)

            def search(supplied):
                stream = fvs.StreamingTopKMany(queries, 5, seed=42)
                stream.add_file(supplied, chunk_rows=2)
                return stream.matches()

            paths = [path, str(path), os.fsencode(path), CustomPath(str(path)),
                     CustomPath(os.fsencode(path))]
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                results = list(executor.map(search, paths))
            self.assertEqual(results, [expected] * len(paths))
            # No stream keeps a live file handle after the call.
            path.unlink()
            self.assertFalse(path.exists())

    def test_sampled_metric_above_sampling_cap_keeps_global_seeded_stream(self):
        queries, rows = fixture(1103)
        rows = rows[:5]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sampled.fvs"
            measure = "approximate_distance_correlation"
            fvs.SimilarityIndex(rows[1:], measure).save(path)
            expected = oracle(queries[:2], rows, measure, 4)
            for size in (1, 3, 99):
                stream = fvs.StreamingTopKMany(queries[:2], 4, measure, seed=42)
                stream.add_block(rows[:1])
                stream.add_file(path, chunk_rows=size)
                self.assertEqual(stream.matches(), expected)


if __name__ == "__main__":
    unittest.main()

