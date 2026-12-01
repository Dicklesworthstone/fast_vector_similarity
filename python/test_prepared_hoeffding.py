"""Hoeffding ranks are reusable through native queries and saved snapshots."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import tempfile
import unittest

import fast_vector_similarity as fvs
from test_hoeffding import pairwise_hoeffding_reference


MEASURE = "hoeffding_d"


def with_checksum(body):
    value = 0xcbf29ce484222325
    for byte in body:
        value = ((value ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    return bytes(body) + struct.pack("<Q", value)


def legacy(rows):
    width = len(rows[0]) if rows else 0
    body = struct.pack("<8sI4BQQQ", b"FVSIDX\0\0", 1, 5, 0, 0, 0,
                       len(rows), width, len(rows) * width * 8)
    body += b"".join(struct.pack("<d", value) for row in rows for value in row)
    return with_checksum(body)


class PreparedHoeffdingTests(unittest.TestCase):
    def test_rank_indexes_and_legacy_queries_match_independent_tie_oracle(self):
        rows = [[10., 10., -4., 2., 99., 2.], [3.] * 6,
                [6., 5., 4., 3., 2., 1.], [0., -0., 4., 4., 2., 2.]]
        queries = [rows[0], rows[1], [1., 3., 2., 2., 4., 5.]]
        expected = [[pairwise_hoeffding_reference(q, r) for r in rows] for q in queries]
        index = fvs.SimilarityIndex.from_bytes(legacy(rows))
        source = fvs.SimilarityIndex.from_bytes(legacy(queries))
        saved = index.to_bytes()
        self.assertEqual(saved[8:16], bytes([2, 0, 0, 0, 5, 3, 0, 0]))
        self.assertEqual(saved, fvs.SimilarityIndex(rows, MEASURE).to_bytes())
        self.assertEqual(index.scores_index(source), expected)
        self.assertEqual(index.scores_many(queries), expected)
        ranked = [sorted(enumerate(row), key=lambda entry: (-entry[1], entry[0]))[:3]
                  for row in expected]
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda _: index.top_k_index(source, 3), range(6)))
        self.assertEqual(results, [ranked] * 6)
        self.assertEqual(index.to_bytes(), saved)

    def test_incremental_writer_and_streaming_files_upgrade_legacy_rows(self):
        rows = [[float((c * c + r * c + 3 * r) % 17) for c in range(19)]
                for r in range(7)]
        index = fvs.SimilarityIndex(rows, MEASURE)
        query = rows[2]
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder) / "old.fvs"
            new = Path(folder) / "new.fvs"
            old.write_bytes(legacy(rows))
            with fvs.SimilarityIndexWriter(new, 19, MEASURE) as writer:
                writer.add_block(rows[:3])
                writer.add_index(fvs.SimilarityIndex.from_bytes(legacy(rows[3:])))
            self.assertEqual(new.read_bytes(), index.to_bytes())
            for path in (old, new):
                for chunk in (1, 3, 20):
                    stream = fvs.StreamingTopK(query, 4, MEASURE)
                    stream.add_file(path, chunk_rows=chunk)
                    self.assertEqual(stream.matches(), index.top_k(query, 4))
                    self.assertEqual(stream.rows_seen, len(rows))

    def test_invalid_prepared_ranks_raise_value_error_before_scoring(self):
        saved = fvs.SimilarityIndex([[10., 10., -4., 2., 99., 2.]], MEASURE).to_bytes()
        for value in (0., 7., 4.25, 4., 1.5, float("nan"), float("inf")):
            body = bytearray(saved[:-8])
            body[41:49] = struct.pack("<d", value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                fvs.SimilarityIndex.from_bytes(with_checksum(body))
        body = bytearray(saved[:-8])
        body[40] = 0
        with self.assertRaises(ValueError):
            fvs.SimilarityIndex.from_bytes(with_checksum(body))


if __name__ == "__main__":
    unittest.main()
