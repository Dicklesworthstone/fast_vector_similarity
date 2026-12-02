import concurrent.futures
import tempfile
import unittest
from pathlib import Path

import fast_vector_similarity as fvs
import numpy as np


class CosineLshAppendTests(unittest.TestCase):
    def lookup(self, rows, **kwargs):
        return fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=3, bits=5, seed=17, **kwargs)

    def test_raw_and_prepared_appends_match_rebuild_and_keep_old_index_usable(self):
        old = [[1., -2., 3.], [0., 0., 0.], [3., 1., -2.]]
        new = [[1., -2., 3.], [0., 1., 0.], [-1., 0., 3.]]
        original = self.lookup(old)
        before = original.to_bytes()
        rebuilt = self.lookup(old + new)
        for added in (original.with_appended(new),
                      original.with_appended_index(fvs.CosineIndex(new)),
                      original.with_appended_index(fvs.SimilarityIndex(new))):
            self.assertEqual(added.to_bytes(), rebuilt.to_bytes())
            self.assertEqual(original.to_bytes(), before)
            self.assertEqual((len(added), added.dimensions, added.tables, added.bits, added.seed),
                             (6, 3, 3, 5, 17))
            for probes in (1, 4, 32):
                opts = dict(probes_per_table=probes, exclude_index=0,
                            candidate_indices=[0, 2, 3, 4, 5], min_score=-0.5)
                self.assertEqual(added.top_k(old[0], 6, **opts), rebuilt.top_k(old[0], 6, **opts))
                self.assertEqual(added.pairwise_top_k(6, probes_per_table=probes),
                                 rebuilt.pairwise_top_k(6, probes_per_table=probes))
            self.assertEqual(added.top_k(old[0], 1, exclude_index=0)[0][0], 3)
            self.assertEqual(fvs.CosineLshIndex.from_bytes(added.to_bytes()).to_bytes(), added.to_bytes())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "extended.fvslsh"
            original.with_appended(new).save(path)
            self.assertEqual(fvs.CosineLshIndex.load(path).to_bytes(), rebuilt.to_bytes())

    def test_append_snapshots_mutable_and_noncontiguous_arrays(self):
        raw = np.arange(80, dtype=np.float64).reshape(10, 8) - 33.
        old = raw[:3, ::-2]
        added = raw[3:8:2, ::-2]
        original = self.lookup(old)
        expected = self.lookup(np.concatenate((old, added)))
        extended = original.with_appended(added)
        prepared = original.with_appended_index(fvs.CosineIndex(np.asfortranarray(added)))
        self.assertEqual(extended.to_bytes(), expected.to_bytes())
        self.assertEqual(prepared.to_bytes(), expected.to_bytes())
        raw[:] = 0.
        self.assertEqual(extended.to_bytes(), expected.to_bytes())

    def test_empty_undefined_and_successive_appends_keep_original_ids(self):
        original = fvs.CosineLshIndex(fvs.CosineIndex([], dimensions=2), tables=3, bits=5, seed=17)
        a = original.with_appended([[0., 0.], [0., 0.]])
        a = fvs.CosineLshIndex.from_bytes(a.to_bytes())
        b = a.with_appended([[1., 0.], [0., 1.]])
        c = b.with_appended_index(fvs.CosineIndex([[0., 0.], [1., 0.]]))
        rebuilt = self.lookup([[0., 0.], [0., 0.], [1., 0.], [0., 1.], [0., 0.], [1., 0.]])
        self.assertEqual(c.to_bytes(), rebuilt.to_bytes())
        self.assertEqual(c.candidates([1., 0.], probes_per_table=32).indices, [2, 3, 5])
        self.assertEqual(c.with_appended([]).to_bytes(), c.to_bytes())
        self.assertEqual([len(index) for index in (original, a, b, c)], [0, 2, 4, 6])
        zero = self.lookup([[], []])
        zero = zero.with_appended([[], [], []])
        self.assertEqual((len(zero), zero.dimensions), (5, 0))
        self.assertEqual(zero.pairwise_top_k(3), [[], [], [], [], []])

    def test_validation_also_applies_to_empty_appends_and_does_not_change_original(self):
        original = self.lookup([[1., 2.]])
        before = original.to_bytes()
        for rows in ([[1.]], [[1., 2., 3.]], [1., 2.], [[1., float("nan")]],
                     [[1., float("inf")]], [[True, 2.]], np.zeros((0, 3))):
            with self.assertRaises(ValueError):
                original.with_appended(rows)
        for index in (fvs.CosineIndex([], dimensions=3),
                      fvs.SimilarityIndex([], "pearson_correlation", dimensions=2)):
            with self.assertRaises(ValueError):
                original.with_appended_index(index)
        self.assertEqual(original.to_bytes(), before)
        old_selection = fvs.CandidateSelection([0], corpus_size=1)
        extended = original.with_appended([[2., 1.]])
        with self.assertRaises(ValueError):
            extended.top_k([1., 2.], candidate_indices=old_selection)

    def test_old_iterators_and_parallel_readers_keep_their_original_snapshot(self):
        old = [[1., 0.], [0., 1.], [-1., 0.]]
        original = self.lookup(old)
        expected = original.pairwise_top_k(2, probes_per_table=32)
        batches = original.pairwise_top_k_batches(2, probes_per_table=32, batch_rows=1)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(original.with_appended, [[float(i + 1), 1.]]) for i in range(4)]
            self.assertEqual(original.pairwise_top_k(2, probes_per_table=32), expected)
            extended = [task.result() for task in futures]
        del original
        self.assertEqual([row for _, batch in batches for row in batch], expected)
        self.assertEqual([len(index) for index in extended], [4, 4, 4, 4])


if __name__ == "__main__":
    unittest.main()
