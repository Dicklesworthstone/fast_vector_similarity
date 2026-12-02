import tempfile
import unittest
from pathlib import Path

import fast_vector_similarity as fvs


class CosineLshTests(unittest.TestCase):
    def test_cross_metric_and_streaming_reranking(self):
        rows = [[3, 1, -1], [3, 1, -1], [-3, -1, 1], [1, 0, 2], [0, 0, 0]]
        queries = [rows[0], rows[2], rows[4]]
        corpus = fvs.CosineIndex(rows)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cosine.fvs"
            corpus.save(path)
            lookup = fvs.CosineLshIndex(fvs.SimilarityIndex.load(path), tables=3, bits=4, seed=8)
            self.assertEqual((len(lookup), lookup.dimensions, lookup.tables, lookup.bits, lookup.seed),
                             (5, 3, 3, 4, 8))
            ids = lookup.candidates_many(queries, probes_per_table=3)
            self.assertEqual([x.indices for x in ids],
                             [lookup.candidates(q, probes_per_table=3).indices for q in queries])
            expected = [lookup.top_k(q, 5, probes_per_table=3, min_score=0.) for q in queries]
            self.assertEqual([i for i, _ in expected[0][:2]], [0, 1])
            self.assertEqual(expected[-1], [])
            self.assertEqual(expected, corpus.top_k_many(queries, 5, candidate_indices_by_query=ids, min_score=0.))
            stream = fvs.StreamingTopKMany(queries, 5, "cosine_similarity")
            stream.add_file(path, candidate_indices_by_query=ids, chunk_rows=1, min_score=0.)
            self.assertEqual(stream.matches(), expected)
            self.assertEqual(lookup.top_k(queries[0], 1, exclude_index=0)[0][0], 1)
            target = fvs.SimilarityIndex(rows, "spearman_rho")
            self.assertEqual(target.top_k_many(queries, 5, candidate_indices_by_query=ids),
                             [target.top_k(q, 5, candidate_indices=sel) for q, sel in zip(queries, ids)])

    def test_replay_and_monotonic_multi_probe(self):
        rows = [[(i*j + j*j) % (i+7) - 3 for j in range(8)] for i in range(100)]
        ix = fvs.CosineIndex(rows)
        a = fvs.CosineLshIndex(ix)
        b = fvs.CosineLshIndex(ix)
        self.assertEqual(a.seed, 0)
        self.assertEqual(a.candidates(rows[20]).indices, b.candidates(rows[20]).indices)
        seen = set()
        for probes in (1, 3, 10, 13):
            ids = set(a.candidates(rows[20], probes_per_table=probes).indices)
            self.assertTrue(seen <= ids)
            self.assertIn(20, ids)
            seen = ids
        for kw in (dict(tables=0), dict(bits=65), dict(bits=True), dict(seed=-1)):
            with self.assertRaises(ValueError):
                fvs.CosineLshIndex(ix, **kw)
        for fn in (lambda: a.top_k([1], 0), lambda: a.candidates_many([], probes_per_table=0),
                   lambda: fvs.CosineLshIndex(fvs.SimilarityIndex(rows, "kendall_tau"))):
            with self.assertRaises(ValueError):
                fn()

    def test_multi_bit_probes_reach_exact_results_and_preserve_prefixes(self):
        rows = [[(i * j + j * j) % (i + 7) - 3 for j in range(8)] for i in range(100)]
        rows += [rows[20], [0] * 8]
        corpus = fvs.CosineIndex(rows)
        lookup = fvs.CosineLshIndex(corpus, tables=2, bits=6, seed=17)
        self.assertEqual(lookup.max_probes_per_table, 64)
        for query in (rows[20], rows[31], [-x for x in rows[12]], rows[-1]):
            previous = set()
            for probes in (1, 3, 7, 8, 16, 32, 64):
                current = set(lookup.candidates(query, probes_per_table=probes).indices)
                self.assertLessEqual(previous, current)
                previous = current
            for minimum in (None, 0., 1., 1.1):
                self.assertEqual(
                    lookup.top_k(query, 101, probes_per_table=64,
                                 min_score=minimum, exclude_index=20),
                    corpus.top_k(query, 101, min_score=minimum, exclude_index=20),
                )

    def test_probe_limits_are_validated_before_empty_shortcuts(self):
        for bits, maximum in ((1, 2), (16, 65536), (64, 65536)):
            lookup = fvs.CosineLshIndex(fvs.CosineIndex([[0., 0.]]), tables=1, bits=bits)
            self.assertEqual(lookup.max_probes_per_table, maximum)
            self.assertEqual(lookup.top_k([1., 0.], 0, probes_per_table=maximum), [])
            for probes in (0, maximum + 1, True, 1.5):
                for invoke in (
                    lambda: lookup.top_k([1., 0.], 0, probes_per_table=probes),
                    lambda: lookup.candidates_many([], probes_per_table=probes),
                ):
                    with self.assertRaises(ValueError):
                        invoke()
