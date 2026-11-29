#!/usr/bin/env python3
"""Compare reusable cosine search with the existing JSON API on the same data.

Run after building/installing this checkout's extension. This is a local,
reproducible experiment, not a broad performance claim or an automated gate.
Corpus loading, list preparation, and query preparation are excluded from all
timings. Index construction is measured separately. The pre-encoded baseline
also excludes JSON serialization, giving the existing API its best case.
"""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--queries", type=int, default=8)
    args = parser.parse_args()
    if min(args.repeats, args.threads, args.queries) < 1:
        parser.error("repeats, threads, and queries must be positive")

    # Set the pool size before importing/initializing the Rust extension.
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    import fast_vector_similarity as fvs
    import numpy as np

    if not hasattr(fvs, "CosineIndex"):
        raise RuntimeError("Build/install the new extension before running this benchmark")

    repo = Path(__file__).resolve().parents[1]
    records = json.loads((repo / "sample_input_files/Shakespeare_Sonnets_small.json").read_text())
    sample = np.asarray([item["embedding"] for item in records], dtype=np.float64)
    rng = np.random.default_rng(20261128)
    fixtures = [
        (
            "Shakespeare embeddings",
            np.ascontiguousarray(sample[1:129]),
            np.ascontiguousarray(sample[np.arange(args.queries) % len(sample)]),
            "Repository sample: candidate rows 1..128; queries start at row 0",
        ),
        (
            "Synthetic dense embeddings",
            rng.normal(size=(1000, 768)),
            rng.normal(size=(args.queries, 768)),
            "NumPy PCG64 seed 20261128; independent standard-normal coordinates",
        ),
    ]

    def matches(value):
        if isinstance(value, dict):
            value = value["matches"]
        return [(int(item["index"]), float(item["score"])) if isinstance(item, dict)
                else (int(item[0]), float(item[1])) for item in value]

    def assert_equivalent(actual, expected):
        actual, expected = matches(actual), matches(expected)
        assert [entry[0] for entry in actual] == [entry[0] for entry in expected], (actual, expected)
        for (_, got), (_, want) in zip(actual, expected):
            assert math.isclose(got, want, rel_tol=5e-12, abs_tol=5e-12), (got, want)

    def measure(function):
        for _ in range(2):
            function()
        times_ms = []
        for _ in range(args.repeats):
            start = time.perf_counter_ns()
            result = function()
            elapsed = time.perf_counter_ns() - start
            times_ms.append(elapsed / 1e6)
            # Retain the result through the end timestamp, then let Python
            # destroy it outside the measurement for each implementation.
            del result
        return {
            "median_ms": statistics.median(times_ms),
            "min_ms": min(times_ms),
            "max_ms": max(times_ms),
            "samples_ms": times_ms,
        }

    scenarios = []
    gc.collect()
    for label, corpus, queries, description in fixtures:
        k = 10
        query = queries[0]
        corpus_list = corpus.tolist()
        requests = [
            {"query": row.tolist(), "candidates": corpus_list, "top_k": k,
             "similarity_measure": "cosine_similarity"}
            for row in queries
        ]
        encoded = [json.dumps(request) for request in requests]
        index = fvs.CosineIndex(corpus)

        def old_preencoded():
            return json.loads(fvs.py_compute_batch_similarity_stats(encoded[0]))

        def old_encode_each_call():
            return json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(requests[0])))

        def new_top_k():
            return index.top_k(query, k)

        expected = [json.loads(fvs.py_compute_batch_similarity_stats(request)) for request in encoded]
        assert_equivalent(new_top_k(), expected[0])
        many = index.top_k_many(queries, k)
        assert len(many) == len(queries)
        for got, want in zip(many, expected):
            assert_equivalent(got, want)

        # Independent dense-dot oracle on these moderate finite fixtures.
        unit_corpus = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
        oracle_scores = unit_corpus @ (query / np.linalg.norm(query))
        oracle_indices = np.lexsort((np.arange(len(corpus)), -oracle_scores))[:k]
        oracle = [(int(i), float(oracle_scores[i])) for i in oracle_indices]
        assert_equivalent(new_top_k(), oracle)
        scores = np.asarray(index.scores(query), dtype=np.float64)
        np.testing.assert_allclose(scores, oracle_scores, rtol=5e-12, atol=5e-12)

        timings = {
            "index_build": measure(lambda: fvs.CosineIndex(corpus)),
            "legacy_json_preencoded_top_k": measure(old_preencoded),
            "legacy_json_encode_and_top_k": measure(old_encode_each_call),
            "index_top_k": measure(new_top_k),
            "legacy_json_preencoded_many": measure(lambda: [
                json.loads(fvs.py_compute_batch_similarity_stats(request)) for request in encoded
            ]),
            "index_top_k_many": measure(lambda: index.top_k_many(queries, k)),
        }
        old_ms = timings["legacy_json_preencoded_top_k"]["median_ms"]
        old_pipeline_ms = timings["legacy_json_encode_and_top_k"]["median_ms"]
        new_ms = timings["index_top_k"]["median_ms"]
        build_ms = timings["index_build"]["median_ms"]
        scenarios.append({
            "fixture": label,
            "description": description,
            "rows": len(corpus),
            "dimensions": corpus.shape[1],
            "query_count": len(queries),
            "dtype": str(corpus.dtype),
            "top_k": k,
            "correctness": "Identical ranked indices; scores agree within 5e-12 with legacy and NumPy",
            "timings": timings,
            "query_speedup_vs_preencoded_json": old_ms / new_ms,
            "query_speedup_vs_encoded_each_call": old_pipeline_ms / new_ms,
            "build_amortization_queries_vs_preencoded_json": (
                math.ceil(build_ms / (old_ms - new_ms)) if old_ms > new_ms else None
            ),
        })

    report = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "rayon_threads": args.threads,
        "repeats": args.repeats,
        "extension_path": fvs.__file__,
        "repository_head": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "timing_scope": (
            "Median wall time per call after two warmups. Data loading/list conversion excluded. "
            "Index build measured separately. Preencoded JSON baseline excludes json.dumps, "
            "but includes Rust JSON parsing and Python result decoding. Same process, corpus, "
            "queries, and Rayon pool. No claim about approximate-neighbor indexes or other hosts."
        ),
        "scenarios": scenarios,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
