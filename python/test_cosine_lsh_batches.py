"""Bounded ANN graph output preserves canonical scores and resume positions."""

import concurrent.futures
import gc
import struct
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


def score_bits(rows):
    return [[(row, struct.pack("d", score)) for row, score in neighbors]
            for neighbors in rows]


class CosineLshBatchTests(unittest.TestCase):
    def setUp(self):
        self.rows = [[float((i * 17 + j * j + i * j * 3) % 43 - 21) for j in range(7)]
                     for i in range(37)]
        self.rows += [self.rows[5], [0.] * 7]
        self.exact = fvs.CosineIndex(self.rows)
        self.lookup = fvs.CosineLshIndex(self.exact, tables=3, bits=4, seed=51)

    def test_bounded_rows_match_whole_graph_and_exhaustive_reference(self):
        for probes in (1, 5, 16):
            for k in (0, 1, 8, 1000):
                for minimum in (None, 0., 1., 1.1):
                    options = dict(probes_per_table=probes, min_score=minimum)
                    expected = self.lookup.pairwise_top_k(k, **options)
                    if probes == 16:
                        self.assertEqual(score_bits(expected), score_bits(
                            self.exact.pairwise_top_k(k, min_score=minimum)))
                    for start, stop, batch in ((0, 39, 8), (3, 29, 7), (37, 39, 1), (9, 9, 4)):
                        actual = []
                        with self.lookup.pairwise_top_k_batches(
                            k, batch_rows=batch, start_row=start, stop_row=stop, **options,
                        ) as batches:
                            self.assertIsInstance(batches, fvs.CosineLshTopKRows)
                            cursor = start
                            for offset, rows in batches:
                                self.assertEqual(offset, cursor)
                                self.assertGreater(len(rows), 0)
                                self.assertLessEqual(len(rows), batch)
                                actual.extend(rows)
                                cursor += len(rows)
                                self.assertEqual(batches.row_offset, cursor)
                            self.assertEqual(cursor, stop)
                        self.assertTrue(batches.closed)
                        self.assertEqual(score_bits(actual), score_bits(expected[start:stop]))

    def test_seek_resume_and_global_candidate_ids(self):
        expected = self.lookup.pairwise_top_k(7, probes_per_table=9, min_score=-0.5)
        batches = self.lookup.pairwise_top_k_batches(
            7, probes_per_table=9, min_score=-0.5, batch_rows=3, start_row=2, stop_row=38)
        self.assertEqual((batches.total_rows, batches.dimensions, batches.start_row,
                          batches.stop_row, batches.row_offset), (39, 7, 2, 38, 2))
        self.assertEqual((batches.k, batches.probes_per_table, batches.batch_rows,
                          batches.min_score, batches.seed), (7, 9, 3, -0.5, 51))
        offset, rows = next(batches)
        self.assertEqual(offset, 2)
        self.assertEqual(score_bits(rows), score_bits(expected[2:5]))
        for invalid in (-1, True, 1.5, 0, 1, 39, 10 ** 100):
            with self.assertRaises(ValueError):
                batches.seek_rows(invalid)
            self.assertEqual(batches.row_offset, 5)
            self.assertFalse(batches.closed)
        batches.seek_rows(30)
        offset, rows = next(batches)
        self.assertEqual(offset, 30)
        self.assertEqual(score_bits(rows), score_bits(expected[30:33]))
        batches.seek_rows(3)
        offset, rows = next(batches)
        self.assertEqual(offset, 3)
        self.assertEqual(score_bits(rows), score_bits(expected[3:6]))
        resume = batches.row_offset
        batches.close()
        batches.close()
        self.assertEqual(list(batches), [])
        self.assertEqual(batches.row_offset, resume)
        with self.assertRaises(ValueError):
            batches.seek_rows(resume)
        with self.assertRaises(ValueError):
            batches.__enter__()
        rest = fvs.CosineLshTopKRows(self.lookup, 7, probes_per_table=9,
                                    min_score=-0.5, batch_rows=4, start_row=resume, stop_row=38)
        actual = [neighbors for _, rows in rest for neighbors in rows]
        self.assertEqual(score_bits(actual), score_bits(expected[resume:38]))
        self.assertTrue(rest.closed)

    def test_iterator_survives_index_drop_and_saved_snapshot_reload(self):
        expected = self.lookup.pairwise_top_k(5, probes_per_table=7)
        lookup = fvs.CosineLshIndex.from_bytes(self.lookup.to_bytes())
        batches = lookup.pairwise_top_k_batches(5, probes_per_table=7, batch_rows=4)
        del lookup
        gc.collect()
        actual = [neighbors for _, rows in batches for neighbors in rows]
        self.assertEqual(score_bits(actual), score_bits(expected))
        self.assertTrue(batches.closed)
        self.assertEqual(list(batches), [])

    def test_context_exit_closes_without_scoring_or_suppressing_errors(self):
        with self.lookup.pairwise_top_k_batches(batch_rows=2) as batches:
            next(batches)
            cursor = batches.row_offset
        self.assertTrue(batches.closed)
        self.assertEqual(batches.row_offset, cursor)
        with self.assertRaisesRegex(RuntimeError, "consumer failed"):
            with self.lookup.pairwise_top_k_batches(batch_rows=2) as failed:
                raise RuntimeError("consumer failed")
        self.assertTrue(failed.closed)
        self.assertEqual(failed.row_offset, 0)
        skipped = self.lookup.pairwise_top_k_batches(start_row=3, stop_row=8)
        skipped.seek_rows(8)
        self.assertEqual(list(skipped), [])
        self.assertTrue(skipped.closed)
        self.assertEqual(skipped.row_offset, 8)

    def test_empty_shapes_and_all_argument_checks_apply_before_shortcuts(self):
        for corpus in (fvs.CosineIndex([], dimensions=7),
                       fvs.CosineIndex([[]] * 3), self.exact):
            lookup = fvs.CosineLshIndex(corpus, tables=2, bits=3)
            for k in (0, 1):
                for bad in (dict(batch_rows=0), dict(batch_rows=-1), dict(batch_rows=True),
                            dict(batch_rows=1.5), dict(batch_rows=10 ** 100),
                            dict(probes_per_table=0), dict(probes_per_table=9),
                            dict(min_score=float("nan")), dict(min_score=float("inf")),
                            dict(start_row=True), dict(start_row=-1),
                            dict(start_row=1, stop_row=0), dict(stop_row=len(lookup) + 1)):
                    options = dict(k=k, start_row=0, stop_row=0)
                    options.update(bad)
                    with self.assertRaises(ValueError, msg=str(options)):
                        lookup.pairwise_top_k_batches(**options)
                with lookup.pairwise_top_k_batches(k, start_row=len(lookup)) as empty:
                    self.assertEqual(list(empty), [])
                self.assertTrue(empty.closed)
                self.assertEqual(empty.row_offset, len(lookup))
            with self.assertRaises(ValueError):
                lookup.pairwise_top_k_batches(True)

    def test_independent_parallel_partitions_preserve_original_ids(self):
        expected = self.lookup.pairwise_top_k(7, probes_per_table=7)
        def partition(bounds):
            start, stop = bounds
            with self.lookup.pairwise_top_k_batches(
                7, probes_per_table=7, batch_rows=3, start_row=start, stop_row=stop,
            ) as batches:
                return [neighbors for _, rows in batches for neighbors in rows]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            parts = list(pool.map(partition, [(0, 11), (11, 29), (29, 39)]))
        self.assertEqual(score_bits(sum(parts, [])), score_bits(expected))

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_strided_and_fortran_corpora_keep_bounded_graph_scores(self):
        for rows in (np.asfortranarray(self.rows), np.asarray(self.rows)[::-1, ::-1]):
            lookup = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=2, bits=3, seed=17)
            expected = lookup.pairwise_top_k(8, probes_per_table=7)
            actual = [neighbors for _, chunk in lookup.pairwise_top_k_batches(
                8, probes_per_table=7, batch_rows=2) for neighbors in chunk]
            self.assertEqual(score_bits(actual), score_bits(expected))


if __name__ == "__main__":
    unittest.main()
