"""Prepared and saved query corpora use bounded disk-backed ANN retrieval."""

import concurrent.futures
import os
from pathlib import Path
import struct
import tempfile
import unittest

import fast_vector_similarity as fvs
import numpy as np


def fixture(rows, dimensions=7):
    return [[float((r * 19 + c * c + r * c * 7) % 43 - 21)
             for c in range(dimensions)] for r in range(rows)]


def bits(rows):
    return [[(row, struct.pack("<d", score)) for row, score in matches] for matches in rows]


class CosineLshFileQueryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.query_path = Path(self.directory.name) / "queries.fvs"
        self.candidate_path = Path(self.directory.name) / "candidates.fvslsh"
        self.raw = np.asarray(fixture(17), dtype=np.float64)
        self.raw[5] = [0.] * 7
        self.raw[6] = [1.e300 * (column + 1) for column in range(7)]
        self.raw[7] = [5.e-324 * (column + 1) for column in range(7)]
        self.queries = fvs.CosineIndex(self.raw)
        self.queries.save(self.query_path)
        self.memory = fvs.CosineLshIndex(fvs.CosineIndex(fixture(13)), tables=3, bits=3, seed=31)
        self.memory.save(self.candidate_path)

    def open(self, k=5, **options):
        return fvs.CosineLshFileTopK(self.query_path, self.candidate_path, k, **options)

    def collect(self, search):
        rows = []
        offset = search.start_row
        for start, batch in search:
            self.assertEqual(start, offset)
            self.assertTrue(0 < len(batch) <= search.query_block_rows)
            offset += len(batch)
            self.assertEqual(search.validated, offset == search.stop_row)
            rows.extend(batch)
        self.assertEqual(offset, search.stop_row)
        self.assertTrue(search.closed and search.validated)
        search.finish()
        search.close()
        self.assertTrue(search.validated)
        self.assertEqual(list(search), [])
        return rows

    def test_prepared_queries_and_reader_chunks_match_raw_and_resident_score_bits(self):
        shared = fvs.CandidateSelection([0, 2, 4, 7, 9, 12], corpus_size=13)
        excluded = [r % 13 if r % 2 else None for r in range(17)]
        per_query = [None if r % 3 == 0 else ([] if r % 3 == 1 else shared) for r in range(17)]
        with fvs.CosineLshFileIndex(self.candidate_path) as disk:
            for cls in (fvs.CosineIndex, fvs.SimilarityIndex):
                query = cls.load(self.query_path)
                for probes in (1, 5, 8):
                    self.assertEqual(
                        [ids.indices for ids in disk.candidates_index(query, probes_per_table=probes)],
                        [ids.indices for ids in self.memory.candidates_many(self.raw, probes_per_table=probes)],
                    )
                    for selection in (dict(candidate_indices=shared), dict(candidate_indices_by_query=per_query)):
                        for k in (0, 1, 5, 100):
                            options = dict(k=k, probes_per_table=probes, min_score=-0.2,
                                           exclude_index=2, exclude_indices=excluded, **selection)
                            actual = disk.top_k_index(query, **options)
                            self.assertEqual(bits(actual), bits(self.memory.top_k_many(self.raw, **options)))
                            self.assertEqual(bits(actual), bits(self.memory.top_k_index(query, **options)))
            chunked = []
            with fvs.SimilarityIndexReader(self.query_path, chunk_rows=3) as reader:
                for offset, chunk in reader:
                    self.assertEqual(offset, len(chunked))
                    chunked.extend(disk.top_k_index(chunk, 5, probes_per_table=5))
            self.assertEqual(bits(chunked), bits(self.memory.top_k_index(self.queries, 5, probes_per_table=5)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(lambda _: disk.top_k_index(self.queries, 5), range(6)))
            self.assertTrue(all(bits(result) == bits(results[0]) for result in results))
        with self.assertRaises(ValueError):
            disk.top_k_index(self.queries)

    def test_saved_query_ranges_and_shared_filters_match_prepared_retrieval(self):
        for probes in (1, 5, 8):
            for k in (0, 1, 7, 99):
                options = dict(probes_per_table=probes, candidate_indices=[0, 1, 4, 6, 9, 12],
                               exclude_index=4, min_score=0.)
                expected = self.memory.top_k_index(self.queries, k, **options)
                for block in (1, 4, 30):
                    with self.subTest(probes=probes, k=k, block=block):
                        with self.open(k, query_block_rows=block, start_row=2, stop_row=15, **options) as search:
                            self.assertEqual((search.query_rows, search.candidate_rows, search.dimensions), (17, 13, 7))
                            self.assertEqual(search.similarity_measure, "cosine_similarity")
                            self.assertEqual((search.k, search.probes_per_table, search.query_block_rows), (k, probes, block))
                            self.assertEqual((search.start_row, search.stop_row), (2, 15))
                            self.assertEqual((search.min_score, search.exclude_index, search.exclude_self), (0., 4, False))
                            self.assertEqual(bits(self.collect(search)), bits(expected[2:15]))

    def test_per_query_filters_combine_shared_individual_and_self_exclusions(self):
        selected = [0, 1, 2, 4, 7, 9, 12]
        filters = [None if r % 3 == 0 else ([] if r % 3 == 1 else selected) for r in range(2, 17)]
        excluded = [(r + 4) % 13 for r in range(2, 17)]
        for probes in (1, 5, 8):
            full = self.memory.top_k_index(self.queries, 100, probes_per_table=probes)
            for block in (1, 4):
                expected = [[(candidate, score) for candidate, score in full[row]
                             if candidate != 1 and candidate != row and candidate != excluded[row - 2]
                             and score >= -0.1
                             and (filters[row - 2] is None or candidate in filters[row - 2])][:3]
                            for row in range(2, 17)]
                search = self.open(3, probes_per_table=probes, query_block_rows=block, start_row=2,
                                   exclude_index=1, exclude_indices=excluded, exclude_self=True,
                                   min_score=-0.1, candidate_indices_by_query=filters)
                self.assertEqual(bits(self.collect(search)), bits(expected))

    def test_bad_suffix_withholds_final_selected_batch_and_no_op_paths_validate(self):
        original = self.query_path.read_bytes()
        checksum_bad = bytearray(original)
        checksum_bad[-1] ^= 1
        for damaged in (checksum_bad, original[:-1], original + b"x"):
            self.query_path.write_bytes(damaged)
            search = self.open(query_block_rows=2, start_row=1, stop_row=5)
            self.assertEqual(next(search)[0], 1)
            with self.assertRaises(ValueError):
                next(search)
            self.assertTrue(search.closed and not search.validated)
            self.assertEqual(list(search), [])
            with self.assertRaises(ValueError):
                search.finish()
            for options in (dict(k=0, start_row=3, stop_row=4), dict(start_row=0, stop_row=0),
                            dict(start_row=1, stop_row=2, candidate_indices=[])):
                with self.subTest(options=options):
                    empty = self.open(**options)
                    with self.assertRaises(ValueError):
                        next(empty)
                    self.assertTrue(empty.closed and not empty.validated)
            with self.assertRaises(ValueError):
                with self.open(query_block_rows=2) as contextual:
                    next(contextual)
            self.assertTrue(contextual.closed and not contextual.validated)

    def test_finish_close_and_context_exit_distinguish_validation(self):
        search = self.open(query_block_rows=2)
        self.assertFalse(search.closed or search.validated)
        next(search)
        search.finish()
        search.finish()
        self.assertTrue(search.closed and search.validated)
        search.close()
        self.assertTrue(search.validated)
        with self.assertRaises(ValueError):
            search.__enter__()
        aborted = self.open()
        aborted.close()
        aborted.close()
        self.assertTrue(aborted.closed and not aborted.validated)
        self.assertEqual(list(aborted), [])
        with self.assertRaises(ValueError):
            aborted.finish()
        with self.open(query_block_rows=2) as normal:
            next(normal)
        self.assertTrue(normal.closed and normal.validated)
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            with self.open() as exceptional:
                raise RuntimeError("cancel")
        self.assertTrue(exceptional.closed and not exceptional.validated)

    def test_validation_applies_to_empty_prepared_queries_and_zero_k_iterators(self):
        empty = fvs.CosineIndex([], dimensions=7)
        with fvs.CosineLshFileIndex(self.candidate_path) as disk:
            self.assertEqual(disk.top_k_index(empty, 0), [])
            for query in (fvs.CosineIndex([], dimensions=6),
                          fvs.SimilarityIndex([], "pearson_correlation", dimensions=7)):
                with self.assertRaises(ValueError):
                    disk.top_k_index(query, 0)
            with self.assertRaises(TypeError):
                disk.top_k_index([], 0)
            for options in (dict(probes_per_table=0), dict(probes_per_table=9),
                            dict(exclude_indices=[None]), dict(candidate_indices=[13]),
                            dict(candidate_indices_by_query=[None]), dict(min_score=float("nan"))):
                with self.assertRaises(ValueError):
                    disk.top_k_index(empty, 0, **options)
        for options in (dict(query_block_rows=0), dict(query_block_rows=True),
                        dict(probes_per_table=0), dict(probes_per_table=9),
                        dict(start_row=4, stop_row=3), dict(stop_row=18),
                        dict(min_score=float("inf")), dict(exclude_index=13),
                        dict(exclude_indices=[]), dict(exclude_indices=[13] * 17),
                        dict(candidate_indices_by_query=[]),
                        dict(candidate_indices=[], candidate_indices_by_query=[None] * 17)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.open(0, **options)
        with self.open(0, start_row=3, stop_row=3, candidate_indices_by_query=[], exclude_index=4) as empty_scan:
            self.assertEqual(empty_scan.exclude_index, 4)
            self.assertEqual(self.collect(empty_scan), [])
        empty.save(self.query_path)
        with self.open(0) as empty_scan:
            self.assertEqual(self.collect(empty_scan), [])
        data = bytearray(self.candidate_path.read_bytes())
        data[-1] ^= 1
        self.candidate_path.write_bytes(data)
        with self.assertRaises(ValueError):
            self.open(0)

    @unittest.skipIf(os.name == "nt", "open files cannot be replaced on Windows")
    def test_paths_stay_pinned_and_in_place_candidate_changes_fail(self):
        search = fvs.CosineLshFileTopK(os.fsencode(self.query_path), self.candidate_path, 5,
                                     probes_per_table=5, query_block_rows=2)
        fvs.CosineIndex([[1., 0.]]).save(self.query_path)
        fvs.CosineLshIndex(fvs.CosineIndex([[0., 1.]]), tables=1, bits=1).save(self.candidate_path)
        self.assertEqual(bits(self.collect(search)),
                         bits(self.memory.top_k_index(self.queries, 5, probes_per_table=5)))
        self.queries.save(self.query_path)
        self.memory.save(self.candidate_path)
        changed = self.open(query_block_rows=2)
        next(changed)
        with self.candidate_path.open("r+b") as file:
            file.truncate(20)
        with self.assertRaises(ValueError):
            next(changed)
        self.assertTrue(changed.closed and not changed.validated)
        self.assertEqual(list(changed), [])


if __name__ == "__main__":
    unittest.main()
