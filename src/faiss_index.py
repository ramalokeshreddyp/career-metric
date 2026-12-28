"""
faiss_index.py
--------------
FAISS vector similarity index for DeepCareerMatch (Review 4).

Provides:
- FaissProfileIndex: L2-normalized inner-product (exact cosine) retrieval index
  backed by faiss.IndexFlatIP, with transparent NumPy fallback if faiss is absent.
- benchmark_latency(): Measures query latency across 800 to 50,000 corpus sizes
  comparing linear NumPy scan, FAISS IndexFlatIP, and FAISS IndexIVFFlat.

Usage:
    python -u src/faiss_index.py
"""

import json
import os
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False

RESULTS_DIR = r"C:\Users\lokes\Desktop\4-2PROJECT\results"


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr)) + 1e-10
        return arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-10
    return (arr / norms).astype(np.float32)


class FaissProfileIndex:
    """
    Fast cosine similarity retrieval index using FAISS IndexFlatIP
    over L2-normalized profile embeddings (falls back to NumPy if needed).
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        self.embedding_dim = embedding_dim
        self.use_faiss = FAISS_AVAILABLE
        self._embeddings: Optional[np.ndarray] = None
        self._index = None
        if self.use_faiss:
            self._index = faiss.IndexFlatIP(embedding_dim)

    @property
    def size(self) -> int:
        if self._embeddings is None:
            return 0
        return int(self._embeddings.shape[0])

    def build(self, embeddings: np.ndarray) -> None:
        normed = _l2_normalize(embeddings)
        self._embeddings = np.ascontiguousarray(normed, dtype=np.float32)
        if self.use_faiss:
            self._index = faiss.IndexFlatIP(self.embedding_dim)
            self._index.add(self._embeddings)

    def add(self, new_embeddings: np.ndarray) -> None:
        arr = _l2_normalize(new_embeddings)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if self._embeddings is None:
            self.build(arr)
            return
        self._embeddings = np.vstack([self._embeddings, arr])
        if self.use_faiss and self._index is not None:
            self._index.add(arr)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Return (scores, indices) of top-K matches sorted descending."""
        if self._embeddings is None or self.size == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.int64)

        k = min(int(top_k), self.size)
        q = _l2_normalize(query_embedding).reshape(1, -1)
        q = np.ascontiguousarray(q, dtype=np.float32)

        if self.use_faiss and self._index is not None:
            scores, indices = self._index.search(q, k)
            return scores[0], indices[0]

        sims = (self._embeddings @ q[0]).astype(np.float32)
        idx = np.argsort(sims)[::-1][:k]
        return sims[idx], idx


def benchmark_latency(
    dim: int = 64,
    corpus_sizes: Optional[List[int]] = None,
    n_queries: int = 100,
    top_k: int = 5,
    seed: int = 42,
) -> List[Dict]:
    """
    Benchmark exact single-query retrieval latency (ms/query) across corpus sizes
    for NumPy cosine scan, FAISS IndexFlatIP, and FAISS IndexIVFFlat.
    """
    if corpus_sizes is None:
        corpus_sizes = [800, 5000, 20000, 50000]

    rng = np.random.default_rng(seed)
    queries = _l2_normalize(rng.standard_normal((n_queries, dim)).astype(np.float32))
    rows: List[Dict] = []

    print("=" * 72)
    print("  FAISS RETRIEVAL LATENCY BENCHMARK (dim=%d, top_k=%d, queries=%d)" % (dim, top_k, n_queries))
    print("=" * 72)
    print(f"{'Corpus Size':>12} | {'NumPy (ms)':>12} | {'FAISS FlatIP (ms)':>18} | {'FAISS IVFFlat (ms)':>19} | {'Parity':>8}")
    print("-" * 72)

    for n in corpus_sizes:
        corpus = np.ascontiguousarray(_l2_normalize(rng.standard_normal((n, dim)).astype(np.float32)))

        # 1. NumPy exact scan
        t0 = time.perf_counter()
        np_top0 = []
        for q in queries:
            sims = corpus @ q
            idx = np.argsort(sims)[::-1][:top_k]
            np_top0.append(int(idx[0]))
        numpy_ms = (time.perf_counter() - t0) * 1000.0 / n_queries

        flat_ms = float("nan")
        ivf_ms = float("nan")
        parity_pct = 100.0

        if FAISS_AVAILABLE:
            # 2. FAISS IndexFlatIP
            flat_idx = faiss.IndexFlatIP(dim)
            flat_idx.add(corpus)
            flat_top0 = []
            t0 = time.perf_counter()
            for q in queries:
                _, idx = flat_idx.search(q.reshape(1, -1), top_k)
                flat_top0.append(int(idx[0][0]))
            flat_ms = (time.perf_counter() - t0) * 1000.0 / n_queries
            parity_pct = 100.0 * sum(a == b for a, b in zip(np_top0, flat_top0)) / n_queries

            # 3. FAISS IndexIVFFlat
            nlist = max(16, min(128, int(np.sqrt(n))))
            quantizer = faiss.IndexFlatIP(dim)
            ivf_idx = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            ivf_idx.train(corpus)
            ivf_idx.add(corpus)
            ivf_idx.nprobe = min(16, nlist)
            t0 = time.perf_counter()
            for q in queries:
                ivf_idx.search(q.reshape(1, -1), top_k)
            ivf_ms = (time.perf_counter() - t0) * 1000.0 / n_queries

        speedup = numpy_ms / flat_ms if (FAISS_AVAILABLE and flat_ms > 0) else 1.0
        rows.append({
            "corpus_size": n,
            "numpy_ms": round(numpy_ms, 4),
            "faiss_flat_ms": round(flat_ms, 4) if FAISS_AVAILABLE else None,
            "faiss_ivf_ms": round(ivf_ms, 4) if FAISS_AVAILABLE else None,
            "flat_speedup": round(speedup, 2),
            "exact_top1_parity_pct": round(parity_pct, 2),
        })
        print(
            f"{n:>12,} | {numpy_ms:>12.4f} | {flat_ms:>18.4f} | {ivf_ms:>19.4f} | {parity_pct:>7.1f}%"
        )

    print("=" * 72)
    return rows


def save_latency_artifacts(rows: List[Dict]) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, "latency_benchmark.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved latency benchmark -> {json_path}")

    sizes = [r["corpus_size"] for r in rows]
    np_ms = [r["numpy_ms"] for r in rows]
    flat_ms = [r["faiss_flat_ms"] for r in rows if r["faiss_flat_ms"] is not None]
    ivf_ms = [r["faiss_ivf_ms"] for r in rows if r["faiss_ivf_ms"] is not None]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(sizes))
    w = 0.25
    ax.bar(x - w, np_ms, w, label="NumPy Exact Cosine", color="#94a3b8")
    if len(flat_ms) == len(sizes):
        ax.bar(x, flat_ms, w, label="FAISS IndexFlatIP", color="#6366f1")
    if len(ivf_ms) == len(sizes):
        ax.bar(x + w, ivf_ms, w, label="FAISS IndexIVFFlat", color="#22d3ee")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s:,}" for s in sizes])
    ax.set_xlabel("Corpus Size (Student Profiles)")
    ax.set_ylabel("Single-Query Latency (ms)")
    ax.set_title("Retrieval Latency Scaling: NumPy vs. FAISS (dim=64)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    chart_path = os.path.join(RESULTS_DIR, "latency_chart.png")
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)
    print(f"Saved latency chart -> {chart_path}")


if __name__ == "__main__":
    results = benchmark_latency()
    save_latency_artifacts(results)
