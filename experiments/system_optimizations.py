#!/usr/bin/env python3
"""
System optimizations: measure the contribution of each systems optimization.

Experiments (paper Appendix E)
------------------------------
A. E-WL feature-extraction scaling (CSR + sparse COO vs NetworkX + dense):
   BA graphs with edges up to ~200K.  Three variants (nx_dense, csr_dense,
   csr_sparse) + parallel worker sweep.  Uses tracemalloc for memory.
   -> Figs. 6-7 (q4_ewl_time.pdf, q4_ewl_memory.pdf).

D. Parallel label-building (Phase 5) worker scaling on a single large graph.
   -> Fig. 8 (q4_parallel_scaling.pdf).
"""

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT as REPO_ROOT, DATA_DIR


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def peak_rss_kb():
    """Peak RSS of current process in KiB (Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def current_rss_mb():
    """Current RSS in MiB (Linux, reads /proc/self/statm)."""
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])  # resident pages
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except Exception:
        return peak_rss_kb() / 1024  # fallback


def generate_uncertain_ba_csr(n_nodes, m=10, seed=0):
    """Generate an uncertain BA graph directly as CSRGraph (no NetworkX)."""
    from sketch_ewl import from_edge_index
    G = generate_uncertain_ba_networkx(n_nodes, m, seed)
    src, dst, probs = [], [], []
    for u, v, data in G.edges(data=True):
        src.append(u)
        dst.append(v)
        probs.append(data.get("prob", 1.0))
    return from_edge_index(
        n_nodes=G.number_of_nodes(),
        src=np.array(src, dtype=np.int64),
        dst=np.array(dst, dtype=np.int64),
        edge_attributes={"prob": np.array(probs)},
    )


def generate_uncertain_ba_networkx(n_nodes, m=10, seed=0):
    """Generate an uncertain BA graph as NetworkX."""
    import networkx as nx
    rng = np.random.RandomState(seed)
    G = nx.barabasi_albert_graph(n_nodes, m, seed=seed)
    G = nx.Graph(G)
    for u, v in G.edges():
        G[u][v]["prob"] = float(rng.uniform(0.1, 0.9))
    for v in G.nodes():
        if not G.has_edge(v, v):
            G.add_edge(v, v, prob=1.0)
    return G


def nx_to_csr(G):
    from sketch_ewl import from_edge_index
    n_nodes = G.number_of_nodes()
    src, dst, probs = [], [], []
    for u, v, data in G.edges(data=True):
        src.append(u)
        dst.append(v)
        probs.append(data.get("prob", 1.0))
    return from_edge_index(
        n_nodes=n_nodes,
        src=np.array(src, dtype=np.int64),
        dst=np.array(dst, dtype=np.int64),
        edge_attributes={"prob": np.array(probs)},
    )


# ---------------------------------------------------------------------------
# Section A: E-WL scaling (in-process with tracemalloc)
# ---------------------------------------------------------------------------

def _run_variant(variant, graph_nx, graph_csr, wl_iterations, num_bins, workers):
    """Run a single E-WL variant, return (time_s, peak_alloc_mb, n_tokens)."""
    import tracemalloc
    import sys as _sys
    _sys.path.insert(0, str(REPO_ROOT / "baselines"))

    gc.collect()
    tracemalloc.start()

    if variant == "nx_dense":
        from nx_expected_wl import expected_wl_documents
        t0 = time.perf_counter()
        docs, *_ = expected_wl_documents(
            [graph_nx], wl_iterations=wl_iterations,
            use_node_attribute=None, erase_base_features=False,
            num_bins=num_bins, use_variance=True, degree_bins="log",
        )
        elapsed = time.perf_counter() - t0

    elif variant in ("csr_dense", "csr_sparse"):
        from sketch_ewl.wl import ExpectedWLHashing, make_bin_edges
        deg_mu, deg_unc, mass_mu, mass_unc = make_bin_edges(
            wl_iterations=wl_iterations, num_bins=num_bins, degree_bins="log")
        is_sparse = variant == "csr_sparse"
        t0 = time.perf_counter()
        ext = ExpectedWLHashing(
            graph=graph_csr, wl_iterations=wl_iterations,
            num_bins=num_bins, use_variance=True,
            degree_mu_edges=deg_mu, degree_unc_edges=deg_unc,
            mass_mu_edges=mass_mu, mass_unc_edges=mass_unc,
            use_sparse=is_sparse,
            phase5_workers=workers if is_sparse else 1,
            phase5_min_nodes=5000, phase5_min_nnz=10000,
        )
        docs = [ext.get_graph_features()]
        elapsed = time.perf_counter() - t0
    else:
        raise ValueError(f"Unknown variant: {variant}")

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    n_tokens = sum(len(d) for d in docs)

    return elapsed, peak_bytes / (1024 * 1024), n_tokens


def section_a(graph_specs, worker_counts, reps, outdir):
    """E-WL scaling: compare nx_dense, csr_dense, csr_sparse across graph sizes."""
    print("=" * 70)
    print("Section A: E-WL Feature Extraction Scaling")
    print("=" * 70)

    base_variants = [
        ("nx_dense", 1),
        ("csr_dense", 1),
        ("csr_sparse", 1),
    ]
    parallel_variants = [("csr_sparse", w) for w in worker_counts]
    all_variants = base_variants + parallel_variants
    rows = []

    for n_nodes, m_ba in graph_specs:
        approx_edges = n_nodes * m_ba
        print(f"\n--- |V|={n_nodes:,}, m={m_ba}, ~{approx_edges:,} edges ---")

        for rep in range(reps):
            # Generate graph once per (spec, rep)
            G_nx = generate_uncertain_ba_networkx(n_nodes, m_ba, seed=rep)
            G_csr = nx_to_csr(G_nx)
            n_edges = G_nx.number_of_edges()

            for variant, workers in all_variants:
                label = variant if workers <= 1 else f"csr_sparse_{workers}w"
                print(f"  rep {rep}: {label} ... ", end="", flush=True)

                try:
                    elapsed, peak_mb, n_tokens = _run_variant(
                        variant, G_nx, G_csr, wl_iterations=3, num_bins=8,
                        workers=workers,
                    )
                    r = dict(
                        n_nodes=n_nodes, m_ba=m_ba, n_edges=n_edges, rep=rep,
                        variant=label, workers=workers,
                        time_s=elapsed, peak_alloc_mb=peak_mb, n_tokens=n_tokens,
                    )
                    rows.append(r)
                    print(f"{elapsed:.2f}s, mem={peak_mb:.0f}MiB")
                except Exception as e:
                    print(f"FAILED: {e}")

            del G_nx, G_csr
            gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "ewl_scaling.csv", index=False)
    print(f"\nSaved {outdir / 'ewl_scaling.csv'}")
    return df




# ---------------------------------------------------------------------------
# Section D: Phase-5 parallel worker scaling on a single large graph
# ---------------------------------------------------------------------------

def section_d(n_nodes, m_ba, worker_counts, reps, outdir,
              wl_iterations=2, num_bins=16):
    """Phase-5 parallel worker scaling on a single large graph.

    Uses tracemalloc during E-WL to match the paper's measurement methodology.
    """
    import tracemalloc
    from sketch_ewl.wl import ExpectedWLHashing, make_bin_edges

    print("\n" + "=" * 70)
    print("Section D: Phase-5 Parallel Worker Scaling")
    print(f"  |V|={n_nodes:,}, m={m_ba}, wl={wl_iterations}, bins={num_bins}")
    print(f"  workers={worker_counts}")
    print("=" * 70)

    deg_mu, deg_unc, mass_mu, mass_unc = make_bin_edges(
        wl_iterations=wl_iterations, num_bins=num_bins, degree_bins="log")

    rows = []
    for rep in range(reps):
        csr_g = generate_uncertain_ba_csr(n_nodes, m=m_ba, seed=42 + rep)
        n_edges = csr_g.adjacency_entries // 2

        for w in worker_counts:
            print(f"  rep {rep}: workers={w} ... ", end="", flush=True)
            gc.collect(); gc.collect()
            tracemalloc.start()

            t0 = time.perf_counter()
            ext = ExpectedWLHashing(
                graph=csr_g, wl_iterations=wl_iterations,
                num_bins=num_bins, use_variance=True,
                degree_mu_edges=deg_mu, degree_unc_edges=deg_unc,
                mass_mu_edges=mass_mu, mass_unc_edges=mass_unc,
                use_sparse=True,
                phase5_workers=w, phase5_min_nodes=1000, phase5_min_nnz=1000,
                enable_timing=True,
            )
            _ = ext.get_graph_features()
            elapsed = time.perf_counter() - t0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            ts = ext.get_timing()
            phase_pcts = {}
            if "phases" in ts:
                for pname, pdata in ts["phases"].items():
                    phase_pcts[f"{pname}_pct"] = pdata["pct"]
                    phase_pcts[f"{pname}_s"] = pdata["time_s"]

            r = dict(time_s=elapsed, n_nodes=n_nodes, m_ba=m_ba,
                     n_edges=n_edges, rep=rep, workers=w, variant=f"w={w}",
                     peak_alloc_mb=peak_bytes / (1024 * 1024),
                     **phase_pcts)
            rows.append(r)

            phases = "  ".join(
                f"P{i+1}:{r.get(f'phase{i+1}_{n}_pct', 0):.0f}%"
                for i, n in enumerate([
                    "label_mapping", "mass_aggregation", "bin_edges",
                    "vectorized_ops", "label_building",
                ])
            )
            print(f"{elapsed:.2f}s  [{phases}]")

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "parallel_scaling.csv", index=False)
    print(f"\nSaved {outdir / 'parallel_scaling.csv'}")

    # Summary
    serial = df[df["workers"] == 1]["time_s"].mean()
    print(f"\n  Serial (1 worker): {serial:.2f}s")
    for w in sorted(df["workers"].unique()):
        if w == 1:
            continue
        t = df[df["workers"] == w]["time_s"].mean()
        print(f"  {w} workers: {t:.2f}s  (speedup: {serial/t:.2f}x)")

    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Q4 Engineering Benchmark")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--workers", type=str, default="4,8,12,16",
                        help="Comma-separated worker counts for Section A parallel variants")
    parser.add_argument("--output-dir", type=str,
                        default="results/engineering_benchmark")
    parser.add_argument("--skip-a", action="store_true")
    parser.add_argument("--skip-d", action="store_true")

    # Section D
    parser.add_argument("--parallel-n-nodes", type=int, default=20000)
    parser.add_argument("--parallel-m-ba", type=int, default=10)
    parser.add_argument("--parallel-workers", type=str, default="1,2,4,8,16",
                        help="Worker counts for Section D")
    parser.add_argument("--parallel-wl-iterations", type=int, default=2)
    parser.add_argument("--parallel-num-bins", type=int, default=16)

    args = parser.parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    worker_counts = [int(w) for w in args.workers.split(",")]

    if not args.skip_a:
        # Graph specs: (n_nodes, m_ba) tuples → increasing edge counts
        # BA(n, m) ≈ n*m edges (plus self-loops)
        graph_specs = [
            (1000,  50),   # ~10K edges
            (2000,  50),   # ~20K edges
            (5000,  50),   # ~50K edges
            (10000, 50),   # ~100K edges
            (20000, 50),   # ~200K edges
        ]
        section_a(graph_specs, worker_counts, args.reps, outdir)
        gc.collect()

    if not args.skip_d:
        par_workers = [int(w) for w in args.parallel_workers.split(",")]
        section_d(args.parallel_n_nodes, args.parallel_m_ba,
                  par_workers, args.reps, outdir,
                  wl_iterations=args.parallel_wl_iterations,
                  num_bins=args.parallel_num_bins)

    print("\nDone.")


if __name__ == "__main__":
    main()
