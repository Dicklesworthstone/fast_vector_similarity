"""Immutable LSH edits preserve row IDs, snapshots, and actual hyperplanes."""

import concurrent.futures
import struct
import tempfile
import unittest
from pathlib import Path

import fast_vector_similarity as fvs
import numpy as np


def score_bits(rows):
    return [[(row, struct.pack("<d", score)) for row, score in neighbors]
            for neighbors in rows]


def repair_checksum(data):
    result = bytearray(data)
    checksum = 0xcbf29ce484222325
    for byte in result[:-8]:
        checksum = ((checksum ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    struct.pack_into("<Q", result, len(result) - 8, checksum)
    return bytes(result)


class CosineLshEditTests(unittest.TestCase):
    def lookup(self, rows, *, seed=17, dimensions=None):
        exact = (fvs.CosineIndex(rows) if dimensions is None else
                 fvs.CosineIndex(rows, dimensions=dimensions))
        return fvs.CosineLshIndex(exact, tables=3, bits=4, seed=seed)

    def rows(self):
        rows = [[float((i * 17 + j * j + i * j * 3) % 43 - 21) for j in range(7)]
                for i in range(37)]
        return rows + [rows[5].copy(), [0.] * 7]

    def assert_searches_equal(self, actual, expected, queries, selection=None):
        prepared = fvs.CosineIndex(queries)
        for probes in (1, 5, 16):
            with self.subTest(probes=probes):
                options = dict(probes_per_table=probes, candidate_indices=selection,
                               min_score=-0.5)
                self.assertEqual([s.indices for s in actual.candidates_many(
                    queries, probes_per_table=probes)],
                    [s.indices for s in expected.candidates_many(
                        queries, probes_per_table=probes)])
                self.assertEqual(score_bits(actual.top_k_many(queries, 7, **options)),
                                 score_bits(expected.top_k_many(queries, 7, **options)))
                self.assertEqual(score_bits(actual.top_k_index(prepared, 7, **options)),
                                 score_bits(expected.top_k_index(prepared, 7, **options)))
                self.assertEqual(score_bits(actual.pairwise_top_k(5, probes_per_table=probes)),
                                 score_bits(expected.pairwise_top_k(5, probes_per_table=probes)))

    def test_unsorted_raw_and_prepared_replacements_match_full_rebuild(self):
        rows = self.rows()
        original = self.lookup(rows)
        before = original.to_bytes()
        row_ids = [35, 2, 38]
        replacements = [[1., -2., 3., -4., 5., -6., 7.], [0.] * 7, rows[7]]
        edited_rows = [row.copy() for row in rows]
        for row_id, replacement in zip(row_ids, replacements):
            edited_rows[row_id] = list(replacement)
        rebuilt = self.lookup(edited_rows)
        selection = fvs.CandidateSelection([0, 2, 5, 7, 18, 35, 37, 38],
                                          corpus_size=len(rows))
        queries = [rows[5], replacements[0], rows[18], [0.] * 7]
        variants = [original.with_replaced(tuple(row_ids), replacements),
                    original.with_replaced_index(row_ids, fvs.CosineIndex(replacements)),
                    original.with_replaced_index(
                        row_ids, fvs.SimilarityIndex(replacements, "cosine_similarity"))]
        for edited in variants:
            self.assertEqual(edited.to_bytes(), rebuilt.to_bytes())
            self.assertEqual(struct.unpack_from("<I", edited.to_bytes(), 8)[0], 1)
            self.assertEqual((len(edited), edited.dimensions, edited.tables, edited.bits, edited.seed),
                             (39, 7, 3, 4, 17))
            self.assert_searches_equal(edited, rebuilt, queries, selection)
            self.assertEqual(score_bits(edited.top_k_many(
                queries, 7, probes_per_table=16, candidate_indices=selection)),
                score_bits(fvs.CosineIndex(edited_rows).top_k_many(
                    queries, 7, candidate_indices=selection)))
            self.assertEqual(original.to_bytes(), before)

    def test_strided_replacements_and_ids_are_owned_snapshots(self):
        storage = np.arange(18 * 12, dtype=np.float64).reshape(18, 12) - 70.
        old = storage[:7, ::3]
        added = storage[9:16:2, ::-3]
        ids_storage = np.asarray([6, -1, 1, -1, 4, -1, 0, -1], dtype=np.int64)
        ids = ids_storage[::2]
        original = self.lookup(old)
        before = original.to_bytes()
        expected_rows = old.copy()
        expected_rows[ids] = added
        expected = self.lookup(expected_rows).to_bytes()
        variants = [original.with_replaced(ids, added),
                    original.with_replaced_index(ids, fvs.CosineIndex(np.asfortranarray(added))),
                    original.with_replaced_index(ids, fvs.SimilarityIndex(added))]
        storage[:] = 0.
        ids_storage[:] = 0
        for edited in variants:
            self.assertEqual(edited.to_bytes(), expected)
        self.assertEqual(original.to_bytes(), before)

    def test_deletion_is_idempotent_keeps_filters_and_revives_original_ids(self):
        rows = [[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.],
                [1., 0., 0.], [0., 0., 1.], [0., 0., 0.]]
        original = self.lookup(rows)
        before = original.to_bytes()
        selection = fvs.CandidateSelection([0, 1, 3, 4], corpus_size=len(rows))
        removed = original.without_rows(np.asarray([3, 1, 3], dtype=np.int64))
        expected_rows = [row.copy() for row in rows]
        for row_id in (1, 3):
            expected_rows[row_id] = [0.] * 3
        self.assertEqual(removed.to_bytes(), self.lookup(expected_rows).to_bytes())
        self.assertEqual(removed.without_rows([1, 3, 1]).to_bytes(), removed.to_bytes())
        self.assertEqual(len(removed), len(original))
        self.assertEqual(removed.top_k(rows[0], 6, probes_per_table=16,
                                      candidate_indices=selection), [(0, 1.), (4, 0.)])
        graph = removed.pairwise_top_k(6, probes_per_table=16)
        self.assertEqual((graph[1], graph[3], graph[5]), ([], [], []))
        self.assertFalse(any(row_id in (1, 3, 5) for neighbors in graph
                             for row_id, _ in neighbors))
        revived = removed.with_replaced_index([3, 1], fvs.CosineIndex([rows[3], rows[1]]))
        self.assertEqual(revived.to_bytes(), before)
        self.assertEqual(revived.top_k(rows[0], 2, probes_per_table=16,
                                      candidate_indices=selection, exclude_index=0),
                         [(3, 1.), (1, 0.)])
        self.assertEqual(original.to_bytes(), before)

    def test_independent_edits_and_old_graph_iterator_retain_their_generations(self):
        rows = self.rows()[:9]
        original = self.lookup(rows)
        before = original.to_bytes()
        expected_graph = original.pairwise_top_k(4, probes_per_table=16)
        batches = original.pairwise_top_k_batches(4, probes_per_table=16, batch_rows=2)
        offset, prefix = next(batches)
        self.assertEqual(offset, 0)
        jobs = [(row_id, [float(row_id + j + 1) for j in range(7)]) for row_id in (2, 6, 0, 8)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(original.with_replaced, [row_id], [replacement])
                       for row_id, replacement in jobs]
            deletion = pool.submit(original.without_rows, [1, 7, 1])
            edited = [future.result() for future in futures]
            removed = deletion.result()
        for result, (row_id, replacement) in zip(edited, jobs):
            expected = [row.copy() for row in rows]
            expected[row_id] = replacement
            self.assertEqual(result.to_bytes(), self.lookup(expected).to_bytes())
        self.assertEqual(original.to_bytes(), before)
        self.assertEqual(removed.candidates(rows[0], probes_per_table=16).indices,
                         [0, 2, 3, 4, 5, 6, 8])
        del original
        actual_graph = prefix + [neighbors for _, chunk in batches for neighbors in chunk]
        self.assertEqual(score_bits(actual_graph), score_bits(expected_graph))
        self.assertTrue(batches.closed)

    def test_invalid_ids_counts_and_raw_schemas_leave_original_unchanged(self):
        original = self.lookup([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        before = original.to_bytes()
        replacement = [[1., 2., 3.]]
        prepared = fvs.CosineIndex(replacement)
        invalid_ids = (None, 0, True, "0", [-1], [3], [True], [1.5], [1 + 0j],
                       [10 ** 100], [[0]], np.zeros((0, 2), dtype=np.int64),
                       np.asarray([True], dtype=bool))
        for ids in invalid_ids:
            with self.subTest(ids=ids):
                with self.assertRaises(ValueError):
                    original.with_replaced(ids, replacement)
                with self.assertRaises(ValueError):
                    original.with_replaced_index(ids, prepared)
                with self.assertRaises(ValueError):
                    original.without_rows(ids)
        for ids, replacements in (([1, 1], replacement * 2), ([0, 1], replacement),
                                  ([], replacement), ([0], [])):
            with self.subTest(ids=ids, replacements=replacements):
                with self.assertRaises(ValueError):
                    original.with_replaced(ids, replacements)
                with self.assertRaises(ValueError):
                    original.with_replaced_index(ids, fvs.CosineIndex(replacements, dimensions=3))
        invalid_rows = ([1., 2., 3.], [[1., 2.]], [[1., 2., 3., 4.]],
                        [[True, 0., 0.]], [[1 + 0j, 0., 0.]], [["1", 0., 0.]],
                        [[float("nan"), 0., 0.]], [[0., float("inf"), 0.]],
                        [[0., 0., -float("inf")]])
        for rows in invalid_rows:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                original.with_replaced([0], rows)
        for prepared in (fvs.CosineIndex([[1., 2.]]),
                         fvs.SimilarityIndex([[1., 2., 3.]], "pearson_correlation")):
            with self.assertRaises(ValueError):
                original.with_replaced_index([0], prepared)
        with self.assertRaises(TypeError):
            original.with_replaced_index([0], replacement)
        self.assertEqual(original.to_bytes(), before)

    def test_empty_edit_validation_and_zero_width_corpora(self):
        for original in (self.lookup([], dimensions=3), self.lookup([[1., 0., 0.]])):
            before = original.to_bytes()
            self.assertEqual(original.with_replaced([], []).to_bytes(), before)
            self.assertEqual(original.with_replaced_index(
                [], fvs.CosineIndex([], dimensions=3)).to_bytes(), before)
            self.assertEqual(original.without_rows([]).to_bytes(), before)
            with self.assertRaises(ValueError):
                original.with_replaced([], np.empty((0, 4)))
            for prepared in (fvs.CosineIndex([], dimensions=4),
                             fvs.SimilarityIndex([], "pearson_correlation", dimensions=3)):
                with self.assertRaises(ValueError):
                    original.with_replaced_index([], prepared)
            with self.assertRaises(ValueError):
                original.without_rows([len(original)])
        zero_width = self.lookup([[], [], []])
        edited = zero_width.with_replaced([2, 0], [[], []]).without_rows([1, 1])
        self.assertEqual((len(edited), edited.dimensions), (3, 0))
        self.assertEqual(edited.pairwise_top_k(3), [[], [], []])
        self.assertEqual(edited.to_bytes(), zero_width.to_bytes())
        fresh_empty = self.lookup([[0., 0., 0.]] * 4)
        filled = fresh_empty.with_replaced([3], [[0., 1., 0.]])
        self.assertEqual(filled.to_bytes(), self.lookup(
            [[0., 0., 0.]] * 3 + [[0., 1., 0.]]).to_bytes())

    def test_deleted_generations_still_validate_query_options_when_k_is_zero(self):
        deleted = self.lookup([[1., 0., 0.], [0., 1., 0.]]).without_rows([0, 1])
        wrong = fvs.CandidateSelection([], corpus_size=3)
        for k in (0, 3):
            self.assertEqual(deleted.top_k([1., 0., 0.], k), [])
            for options in (dict(candidate_indices=[2]), dict(candidate_indices=wrong),
                            dict(exclude_index=2), dict(probes_per_table=0),
                            dict(probes_per_table=17), dict(min_score=float("nan"))):
                with self.subTest(k=k, options=options), self.assertRaises(ValueError):
                    deleted.top_k([1., 0., 0.], k, **options)
            with self.assertRaises(ValueError):
                deleted.top_k([1., 0.], k)
            with self.assertRaises(ValueError):
                deleted.top_k_many([], k, candidate_indices=wrong)
            with self.assertRaises(ValueError):
                deleted.pairwise_top_k_batches(k, start_row=0, stop_row=0,
                                              probes_per_table=0)

    def test_delete_all_persistence_and_refills_preserve_actual_plane_provenance(self):
        rows = self.rows()
        original = self.lookup(rows, seed=7)
        changed = bytearray(original.to_bytes())
        self.assertEqual(struct.unpack_from("<I", changed, 8)[0], 1)
        # The seed field is provenance, not a recipe for restoring the stored
        # planes. A valid snapshot can deliberately retain different planes.
        struct.pack_into("<Q", changed, 32, (1 << 64) - 1)
        stored = fvs.CosineLshIndex.from_bytes(repair_checksum(changed))
        regenerated = self.lookup(rows, seed=stored.seed)
        queries = rows[:12]
        self.assertTrue(any(stored.candidates(query).indices != regenerated.candidates(query).indices
                            for query in queries), "fixture must distinguish regenerated planes")
        deleted = stored.without_rows(range(len(rows)))
        saved = deleted.to_bytes()
        self.assertEqual(struct.unpack_from("<II", saved, 8), (2, 1))
        self.assertEqual((len(deleted), deleted.dimensions, deleted.seed),
                         (len(rows), 7, (1 << 64) - 1))
        self.assertEqual(deleted.with_replaced([], []).to_bytes(), saved)
        self.assertEqual(deleted.without_rows(range(len(rows))).to_bytes(), saved)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "retained-planes.fvslsh"
            deleted.save(path)
            restored_indexes = (fvs.CosineLshIndex.from_bytes(saved), fvs.CosineLshIndex.load(path))
        for restored in restored_indexes:
            self.assertEqual(restored.to_bytes(), saved)
            self.assertEqual(restored.top_k_many(queries, 7, probes_per_table=16), [[]] * len(queries))
            for refilled in (restored.with_replaced(range(len(rows)), rows),
                             restored.with_replaced_index(range(len(rows)), fvs.CosineIndex(rows))):
                self.assertEqual(refilled.to_bytes(), stored.to_bytes())
                self.assertEqual(struct.unpack_from("<I", refilled.to_bytes(), 8)[0], 1)
                self.assert_searches_equal(refilled, stored, queries)
        appended = restored_indexes[0].with_appended(rows)
        for probes in (1, 5, 16):
            for query in queries:
                expected = [(row_id + len(rows), score) for row_id, score in stored.top_k(
                    query, 7, probes_per_table=probes)]
                self.assertEqual(score_bits([appended.top_k(query, 7, probes_per_table=probes)]),
                                 score_bits([expected]))
                self.assertEqual(appended.candidates(query, probes_per_table=probes).indices,
                                 [row_id + len(rows) for row_id in stored.candidates(
                                     query, probes_per_table=probes).indices])
        for flags in (0, 2):
            corrupt = bytearray(saved)
            struct.pack_into("<I", corrupt, 12, flags)
            with self.assertRaises(ValueError):
                fvs.CosineLshIndex.from_bytes(repair_checksum(corrupt))
        for corrupt in (saved[:-1], saved + b"\0"):
            with self.assertRaises(ValueError):
                fvs.CosineLshIndex.from_bytes(corrupt)


if __name__ == "__main__":
    unittest.main()
