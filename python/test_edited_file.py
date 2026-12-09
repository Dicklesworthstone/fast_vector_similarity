"""Bounded edits must use shard-local IDs and leave files intact on failures."""
from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


class EditedFileTests(unittest.TestCase):
    def test_raw_and_prepared_edits_match_immutable_edits(self):
        rows = [[1, 2, 3, 4, 5], [4, 3, 1, 7, 0], [3, 2, 1, 0, 3], [8, 1, 2, 5, 8]]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.fvs"
            for metric in ("cosine_similarity", "spearman_rho", "hoeffding_d", "jensen_shannon_dependency_measure"):
                index = fvs.SimilarityIndex(rows, metric)
                prepared = fvs.SimilarityIndex([rows[1], rows[2]], metric)
                options = [prepared, [rows[1], rows[2]]]
                if metric == "cosine_similarity":
                    options.append(fvs.CosineIndex([rows[1], rows[2]]))
                for replacements in options:
                    index.save(path)
                    with fvs.SimilarityIndexWriter(path, 5, metric) as writer:
                        writer.add_file_edited(path, replacement_ids=[3, 0], replacements=replacements,
                                               remove_ids=[2, 2], chunk_rows=1)
                        writer.add_block([rows[1]])
                        self.assertEqual(path.read_bytes(), index.to_bytes())
                    expected = index.with_replaced_index([3, 0], prepared).without_rows([2]).with_appended([rows[1]])
                    self.assertEqual(path.read_bytes(), expected.to_bytes())
                    restored = fvs.SimilarityIndex.load(path)
                    self.assertEqual(restored.top_k(rows[1], 8, seed=42), expected.top_k(rows[1], 8, seed=42))

    def test_invalid_inputs_and_late_source_failures_are_recoverable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.fvs"
            corrupt = Path(folder) / "corrupt.fvs"
            out = Path(folder) / "merged.fvs"
            src = fvs.SimilarityIndex([[1, 2], [2, 1], [3, 5], [2, 4]])
            src.save(path)
            corrupt.write_bytes(path.read_bytes() + b"extra")
            with fvs.SimilarityIndexWriter(out, 2) as writer:
                writer.add_block([[1, 0]])
                for kwargs in [
                    dict(replacement_ids=[1], replacements=[]),
                    dict(replacement_ids=[2, 2], replacements=[[0, 1], [1, 0]]),
                    dict(replacement_ids=[1], replacements=[[2, 1]], remove_ids=[1]),
                    dict(replacement_ids=[1], replacements=[[float("nan"), 1]]),
                    dict(replacement_ids=[True], replacements=[[1, 1]]),
                    dict(remove_ids=[-1]), dict(remove_ids=[4]), dict(chunk_rows=0),
                    dict(replacements=fvs.SimilarityIndex([], "spearman_rho", dimensions=2)),
                ]:
                    with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                        writer.add_file_edited(path, **kwargs)
                with self.assertRaises(ValueError):
                    writer.add_file_edited(corrupt, remove_ids=[2], chunk_rows=1)
                self.assertEqual(writer.rows_written, 1)
                self.assertFalse(out.exists())
                writer.add_file_edited(path, remove_ids=[2], chunk_rows=1)
            expected = fvs.SimilarityIndex([[1, 0]]).with_appended_index(src.without_rows([2]))
            self.assertEqual(out.read_bytes(), expected.to_bytes())
