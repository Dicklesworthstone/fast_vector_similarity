"""Independent streaming shortlists preserve shard-local filters and global row IDs."""
from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


class StreamingQueryShortlists(unittest.TestCase):
    def test_each_append_type_reranks_its_own_shortlists(self):
        prefix = [[1., 0.], [0., 1.]]
        block = [[1., 0.], [0., 1.], [1., 1.], [1., 0.], [-1., 0.]]
        queries = [[1., 0.], [0., 1.], [-1., 0.]]
        index = fvs.CosineIndex(block)
        lists = [fvs.CandidateSelection([3, 2, 1, 0, 3], corpus_size=5), None, []]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "shard"
            index.save(path)
            for kind in ("add_file", "add_block", "add_index"):
                stream = fvs.StreamingTopKMany(queries, 5, "cosine_similarity")
                stream.add_block(prefix, candidate_indices_by_query=[[], [], []])
                kwargs = dict(candidate_indices_by_query=lists, exclude_indices=[2, 999, None],
                              exclude_index=2, min_score=0.)
                if kind == "add_file":
                    stream.add_file(path, chunk_rows=1, **kwargs)
                elif kind == "add_index":
                    stream.add_index(index, **kwargs)
                else:
                    stream.add_block(block, **kwargs)
                self.assertEqual(stream.rows_seen, 7)
                expected_lists = [[1, 3], [0, 1, 3, 4], []]
                expected = [[(2 + i, s) for i, s in index.top_k(q, 5, candidate_indices=ids, min_score=0.)]
                            for q, ids in zip(queries, expected_lists)]
                self.assertEqual(stream.matches(), expected)

    def test_filters_and_corrupt_file_are_transactional_even_for_empty_shortlists(self):
        rows = [[1., 0.], [0., 1.]]
        index = fvs.CosineIndex(rows)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "shard"
            index.save(path)
            path.write_bytes(path.read_bytes() + b"trailer")
            for k in (0, 2):
                stream = fvs.StreamingTopKMany.from_index(index, k)
                stream.add_index(index)
                before = stream.matches()
                for fn, value in ((stream.add_block, rows), (stream.add_index, index), (stream.add_file, path)):
                    for kwargs in (dict(candidate_indices_by_query=[None]),
                                   dict(candidate_indices_by_query=[[], [2]]),
                                   dict(candidate_indices_by_query=[[True], []]),
                                   dict(candidate_indices_by_query=[[], []], candidate_indices=[])):
                        with self.assertRaises(ValueError):
                            fn(value, **kwargs)
                with self.assertRaises(ValueError):
                    stream.add_file(path, chunk_rows=1, candidate_indices_by_query=[[], []])
                self.assertEqual(stream.rows_seen, 2)
                self.assertEqual(stream.matches(), before)
