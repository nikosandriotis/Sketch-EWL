"""Across-graph parallel encoding for the deterministic sketch encoders.

The count-sketch encoders (StaticESWLEncoder / SketchWL) embed graphs
independently, so encoding can be split across processes.
Results are ORDER-PRESERVING and byte-identical to a serial ``encode_many`` --
only wall-clock changes (the per-graph computation is unchanged). Each worker
pins BLAS to 1 thread so N processes don't oversubscribe the cores.

Usage:
    emb = parallel_encode(lambda: StaticESWLEncoder(...), graphs, n_jobs=16)
"""

from __future__ import annotations

import os

import numpy as np


def _encode_chunk(make_encoder, graphs):
    """Build a fresh encoder and encode one contiguous chunk of graphs."""
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            return make_encoder().encode_many(list(graphs))
    except ImportError:
        return make_encoder().encode_many(list(graphs))


def parallel_encode(make_encoder, graphs, n_jobs: int = 1) -> np.ndarray:
    """Encode ``graphs`` with ``make_encoder()`` across ``n_jobs`` processes.

    ``make_encoder`` is a zero-arg factory returning a fresh encoder exposing
    ``encode_many`` (so each worker builds its own; the factory is cloudpickled
    by joblib's loky backend). n_jobs==1 runs serially; n_jobs<0 uses all cores.
    Contiguous chunks + in-order vstack => identical to serial encode_many.
    """
    graphs = list(graphs)
    if n_jobs == 1 or len(graphs) <= 1:
        return make_encoder().encode_many(graphs)

    try:
        from joblib import Parallel, delayed
    except ImportError:
        print("  [sketch] joblib unavailable; encoding serially")
        return make_encoder().encode_many(graphs)

    n = len(graphs)
    workers = n_jobs if (n_jobs and n_jobs > 0) else (os.cpu_count() or 1)
    # A few chunks per worker => better load balance when graph sizes vary,
    # while rebuilding the (cheap) encoder only once per chunk.
    n_chunks = min(n, max(workers * 4, workers))
    bounds = np.linspace(0, n, n_chunks + 1).astype(int)
    chunks = [graphs[bounds[i]:bounds[i + 1]]
              for i in range(n_chunks) if bounds[i + 1] > bounds[i]]
    print(f"  [sketch] parallel encode: {n} graphs, n_jobs={workers}, "
          f"{len(chunks)} chunks (1 BLAS thread/worker)", flush=True)
    parts = Parallel(n_jobs=workers, backend="loky", verbose=5)(
        delayed(_encode_chunk)(make_encoder, ch) for ch in chunks)
    return np.vstack(parts)
