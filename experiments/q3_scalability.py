"""
Real-world scalability analysis on the Network Repository uncertain graphs.

Runs E-WL and WL on each graph in the dataset, measuring per-graph runtime,
memory, vocabulary size, and phase breakdown.  Produces scatter plots of
runtime and slowdown vs. graph size, plus a summary table of representative
graphs.

Requires the CSR memmap cache to be built first (from the repo root):
    python data/build_csr_cache.py \
        --dataset data/netrepo/uncertain_graphs_dataset --skip-existing

Usage:
    python experiments/q3_scalability.py              # run + plot (paper Fig. 3)
    python experiments/q3_scalability.py --plot-only  # re-plot from saved CSV
"""

import argparse
import csv
import gc
import json
import os
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import psutil

from common import ROOT, DATA_DIR

from sketch_ewl import (
    ExpectedWLHashing,
    DeterministicWLHashing,
    CSRGraph,
    from_edge_index,
    make_bin_edges,
)

from csr_io import (
    cache_exists,
    cache_prefix_for_record,
    load_csr_graph_cache,
    load_csr_graph_from_txt,
)

DATASET_DIR = DATA_DIR / "netrepo" / "uncertain_graphs_dataset"
RESULTS_DIR = Path(__file__).parent / "results"
PLOTS_DIR = Path(__file__).parent / "plots"

N_CPUS = os.cpu_count() or 4

def load_graph_index(
    dataset_dir: Path,
    cache_dir: Optional[Path] = None,
    max_edges: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Read labels.csv and return sorted list of graph records."""
    if cache_dir is None:
        cache_dir = dataset_dir / "_csr_memmap_cache"

    labels_file = dataset_dir / "labels.csv"
    records = []
    with labels_file.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_edges = int(row["n_edges"])
            if max_edges and n_edges > max_edges:
                continue
            txt_path = dataset_dir / row["file_path"]
            if not txt_path.exists():
                continue
            cp = cache_prefix_for_record(cache_dir, row["file_path"])
            records.append({
                "name": row["base_graph"],
                "domain": row.get("original_domain", "unknown"),
                "n_nodes": int(row["n_nodes"]),
                "n_edges": n_edges,
                "txt_path": txt_path,
                "cache_prefix": cp,
                "has_cache": cache_exists(cp),
                "file_mb": txt_path.stat().st_size / (1024 * 1024),
            })

    records.sort(key=lambda r: r["n_edges"])
    return records


def load_graph(record: Dict[str, Any]) -> CSRGraph:
    """Load a graph from cache (mmap) or fall back to text."""
    if record["has_cache"]:
        return load_csr_graph_cache(record["cache_prefix"], mmap_mode="r")
    else:
        return load_csr_graph_from_txt(
            record["txt_path"], n_nodes=record["n_nodes"], builder="direct")

def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def binarize_csr(graph: CSRGraph) -> CSRGraph:
    """Strip edge probabilities to create a deterministic CSRGraph for WL."""
    return CSRGraph(
        n_nodes=graph.n_nodes,
        indptr=graph.indptr,
        indices=graph.indices,
        node_attributes=graph.node_attributes,
        edge_attributes=None,  # drop probabilities
    )


def _adaptive_workers(n_nodes: int, n_adj: int, max_workers: int) -> int:
    if n_nodes < 5_000:
        return 1
    if n_nodes < 20_000:
        return min(4, max_workers)
    if n_nodes < 100_000:
        return min(8, max_workers)
    return min(16, max_workers)


def run_ewl_on_graph(
    graph,
    wl_iterations: int,
    num_bins: int,
    max_phase5_workers: int,
) -> Dict[str, Any]:
    "Run E-WL on a loaded CSRGraph, return metrics."
    deg_mu, deg_unc, mass_mu, mass_unc = make_bin_edges(
        wl_iterations=wl_iterations, num_bins=num_bins, degree_bins="log")

    workers = _adaptive_workers(graph.n_nodes, graph.adjacency_entries,
                                max_phase5_workers)

    gc.collect(); gc.collect()
    tracemalloc.start()

    t0 = time.perf_counter()
    ext = ExpectedWLHashing(
        graph=graph,
        wl_iterations=wl_iterations,
        use_node_attribute=None,
        erase_base_features=False,
        num_bins=num_bins,
        degree_mu_bin_edges=deg_mu,
        degree_unc_bin_edges=deg_unc,
        mass_mu_bin_edges=mass_mu,
        mass_unc_bin_edges=mass_unc,
        use_sparse=True,
        use_variance=True,
        enable_timing=True,
        phase5_workers=workers,
        phase5_min_nodes=5000,
        phase5_min_nnz=10000,
    )
    features = ext.get_graph_features()
    elapsed = time.perf_counter() - t0

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    timing = ext.get_timing_summary()
    phase_pcts = {}
    if "by_phase" in timing:
        for phase, info in timing["by_phase"].items():
            phase_pcts[phase + "_pct"] = info.get("percentage", 0.0)

    return {
        "time_s": elapsed,
        "peak_mb": peak_bytes / (1024 * 1024),
        "total_tokens": len(features),
        "unique_vocab": len(set(features)),
        **phase_pcts,
    }


def run_wl_on_graph(graph, wl_iterations: int) -> Dict[str, Any]:
    "Run standard WL on a deterministic CSRGraph."
    gc.collect(); gc.collect()
    tracemalloc.start()

    t0 = time.perf_counter()
    ext = DeterministicWLHashing(
        graph=graph,
        wl_iterations=wl_iterations,
        use_node_attribute=None,
        erase_base_features=False,
    )
    features = ext.get_graph_features()
    elapsed = time.perf_counter() - t0

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "time_s": elapsed,
        "peak_mb": peak_bytes / (1024 * 1024),
        "total_tokens": len(features),
        "unique_vocab": len(set(features)),
    }

def run_experiment(
    max_edges: Optional[int] = None,
    timeout: float = 600,
    wl_iterations: int = 3,
    num_bins: int = 16,
    phase5_workers: Optional[int] = None,
) -> pd.DataFrame:
    if phase5_workers is None:
        phase5_workers = max(N_CPUS - 2, 1)

    # Load graph index from labels.csv
    print(f"Loading graph index from {DATASET_DIR / 'labels.csv'}...")
    graph_info = load_graph_index(DATASET_DIR, max_edges=max_edges)
    n_cached = sum(1 for g in graph_info if g["has_cache"])
    print(f"  {len(graph_info)} graphs (sorted by |E|), {n_cached} with CSR cache")
    print(f"  Size range: {graph_info[0]['n_edges']:,} to {graph_info[-1]['n_edges']:,} edges")
    print(f"  Node range: {graph_info[0]['n_nodes']:,} to {graph_info[-1]['n_nodes']:,} nodes")
    print(f"Settings: K={wl_iterations}, bins={num_bins}, workers={phase5_workers}")
    if max_edges:
        print(f"Max edges filter: {max_edges:,}")
    print()

    # Run E-WL and WL on each graph
    results = []
    for i, info in enumerate(graph_info):
        name = info["name"]
        n_nodes = info["n_nodes"]
        n_edges = info["n_edges"]
        source = "mmap-cache" if info["has_cache"] else "text-file"

        print(f"[{i+1}/{len(graph_info)}] {name} ({info['domain']}): "
              f"{n_nodes:,} nodes, {n_edges:,} edges "
              f"({info['file_mb']:.1f} MB, {source})")

        try:
            # Stage 1: Load graph
            print(f"  [stage 1/5] Loading graph ({source})...")
            t_load = time.perf_counter()
            graph = load_graph(info)
            load_time = time.perf_counter() - t_load
            print(f"  [stage 1/5] Loaded in {load_time:.2f}s  "
                  f"(CSR: {graph.n_nodes:,} nodes, {graph.adjacency_entries:,} adj entries)")

            # Stage 2: E-WL
            eff_workers = _adaptive_workers(graph.n_nodes, graph.adjacency_entries,
                                            phase5_workers)
            print(f"  [stage 2/5] Running E-WL (K={wl_iterations}, bins={num_bins}, "
                  f"workers={eff_workers}/{phase5_workers})...")
            ewl = run_ewl_on_graph(graph, wl_iterations, num_bins, phase5_workers)
            print(f"  [stage 2/5] E-WL done: {ewl['time_s']:.2f}s, {ewl['peak_mb']:.1f}MB, "
                  f"vocab={ewl['unique_vocab']:,}")

            # Stage 3: Binarize (just strip prob attribute, reuse CSR arrays)
            print(f"  [stage 3/5] Binarizing graph (stripping probabilities)...")
            t_bin = time.perf_counter()
            graph_det = binarize_csr(graph)
            bin_time = time.perf_counter() - t_bin
            print(f"  [stage 3/5] Binarized in {bin_time:.2f}s")

            # Stage 4: WL
            print(f"  [stage 4/5] Running WL (K={wl_iterations})...")
            wl = run_wl_on_graph(graph_det, wl_iterations)
            slowdown = ewl["time_s"] / max(wl["time_s"], 1e-12)
            print(f"  [stage 4/5] WL done: {wl['time_s']:.2f}s, {wl['peak_mb']:.1f}MB, "
                  f"vocab={wl['unique_vocab']:,}")
            print(f"  Slowdown: {slowdown:.2f}x")

            # Stage 5: Cleanup
            print(f"  [stage 5/5] Freeing memory...")
            del graph, graph_det
            gc.collect()
            print(f"  [stage 5/5] RSS after cleanup: {get_rss_mb():.0f} MB")

            row = {
                "name": name,
                "domain": info["domain"],
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "n_adj_entries": ewl["total_tokens"] // (wl_iterations + 1)
                    if wl_iterations > 0 else n_nodes,
                "file_mb": info["file_mb"],
                "load_source": source,
                "phase5_workers_used": eff_workers,
                "load_time_s": load_time,
                "ewl_time_s": ewl["time_s"],
                "wl_time_s": wl["time_s"],
                "slowdown": slowdown,
                "ewl_peak_mb": ewl["peak_mb"],
                "wl_peak_mb": wl["peak_mb"],
                "memory_ratio": ewl["peak_mb"] / max(wl["peak_mb"], 1e-6),
                "ewl_vocab": ewl["unique_vocab"],
                "wl_vocab": wl["unique_vocab"],
                "vocab_ratio": ewl["unique_vocab"] / max(wl["unique_vocab"], 1),
                "ewl_tokens": ewl["total_tokens"],
                "wl_tokens": wl["total_tokens"],
            }
            # Phase breakdown
            for k in ["phase1_label_mapping_pct", "phase2_mass_aggregation_pct",
                       "phase3_bin_edges_pct", "phase4_vectorized_ops_pct",
                       "phase5_label_building_pct"]:
                row[k] = ewl.get(k, 0.0)

            results.append(row)

            # Save incrementally
            pd.DataFrame(results).to_csv(
                RESULTS_DIR / "realworld_scalability.csv", index=False)

        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                "name": name, "n_nodes": n_nodes, "n_edges": n_edges,
                "error": str(e),
            })
            gc.collect()
            continue

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_DIR / "realworld_scalability.csv", index=False)
    print(f"\nResults saved to {RESULTS_DIR / 'realworld_scalability.csv'}")
    return df

def plot_results(df: pd.DataFrame) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
        from matplotlib.lines import Line2D
        from matplotlib.patches import FancyBboxPatch
    except ImportError:
        print("matplotlib not available, skipping plots")
        return

    plt.style.use("seaborn-whitegrid")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "axes.titleweight": "bold", "legend.fontsize": 7,
        "legend.frameon": True, "legend.framealpha": 0.9,
        "legend.edgecolor": "#CCCCCC", "legend.fancybox": False,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "axes.grid": True, "grid.alpha": 0.20, "grid.linewidth": 0.4,
        "axes.linewidth": 0.7, "lines.linewidth": 1.6, "lines.markersize": 5,
        "figure.dpi": 300, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
    })

    C_EWL   = "#4477AA"
    C_WL    = "#EE6677"
    C_FILL  = "#4477AA"
    C_SLOW  = "#AA3377"
    C_GRAY  = "#BBBBBB"

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = df.dropna(subset=["ewl_time_s"]).copy()
    df = df.sort_values("n_edges").reset_index(drop=True)

    def _fmt(x, _):
        if x >= 1e9: return f"{x/1e9:.0f}B"
        if x >= 1e6: return f"{x/1e6:.1f}M" if x < 1e7 else f"{x/1e6:.0f}M"
        if x >= 1e3: return f"{x/1e3:.0f}K"
        return f"{int(x)}"

    def _fit_loglog(x, y):
        lx, ly = np.log10(x), np.log10(y)
        m = np.isfinite(lx) & np.isfinite(ly)
        if m.sum() < 3:
            return None
        z = np.polyfit(lx[m], ly[m], 1)
        xf = np.logspace(lx[m].min(), lx[m].max(), 80)
        return z[0], z[1], xf, 10 ** np.polyval(z, np.log10(xf))

    def _rolling_median(x, y, n_bins=10):
        """Compute rolling median and IQR in log-spaced bins."""
        lx = np.log10(x)
        edges = np.linspace(lx.min() - 0.01, lx.max() + 0.01, n_bins + 1)
        cx, med, q1, q3 = [], [], [], []
        for i in range(n_bins):
            mask = (lx >= edges[i]) & (lx < edges[i + 1])
            if mask.sum() >= 2:
                vals = y[mask]
                cx.append(10 ** ((edges[i] + edges[i + 1]) / 2))
                med.append(np.median(vals))
                q1.append(np.percentile(vals, 25))
                q3.append(np.percentile(vals, 75))
        return np.array(cx), np.array(med), np.array(q1), np.array(q3)

    edges_arr = df["n_edges"].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))

    C_MEM = "#228833"  # green

    slowdowns = df["slowdown"].values
    mem_ratios = df["ewl_peak_mb"].values / np.where(
        df["wl_peak_mb"].values > 0, df["wl_peak_mb"].values, 1e-6)
    n_bins_roll = max(6, len(df) // 8)

    # --- (a) Slowdown ---
    ax1.scatter(edges_arr, slowdowns, s=12, alpha=0.25, color=C_SLOW,
                edgecolors="none", zorder=1)

    cx, med, q1, q3 = _rolling_median(edges_arr, slowdowns, n_bins=n_bins_roll)
    if len(cx) >= 2:
        ax1.fill_between(cx, q1, q3, alpha=0.18, color=C_SLOW, zorder=2,
                         label="IQR")
        ax1.plot(cx, med, color=C_SLOW, linewidth=1.8, zorder=3,
                 marker="o", markersize=3.5, markerfacecolor="white",
                 markeredgecolor=C_SLOW, markeredgewidth=0.8,
                 label="Median")

    ax1.axhline(y=1.0, color=C_GRAY, linestyle="--", linewidth=0.7, zorder=0)

    med_all = np.median(slowdowns)
    ax1.annotate(
        "Median: %.1fx" % med_all,
        xy=(0.97, 0.95), xycoords="axes fraction",
        ha="right", va="top", fontsize=7, color=C_SLOW,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_SLOW,
                  alpha=0.85, lw=0.6),
    )

    ax1.set_xscale("log")
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt))
    ax1.set_xlabel("Number of edges $|E|$")
    ax1.set_ylabel("Slowdown (E-WL / WL)")
    ax1.legend(loc="upper left", fontsize=6)
    ax1.set_title("(a) Runtime overhead", fontweight="normal")

    # --- (b) Memory ratio ---
    ax2.scatter(edges_arr, mem_ratios, s=12, alpha=0.25, color=C_MEM,
                edgecolors="none", zorder=1)

    cx, med, q1, q3 = _rolling_median(edges_arr, mem_ratios, n_bins=n_bins_roll)
    if len(cx) >= 2:
        ax2.fill_between(cx, q1, q3, alpha=0.18, color=C_MEM, zorder=2,
                         label="IQR")
        ax2.plot(cx, med, color=C_MEM, linewidth=1.8, zorder=3,
                 marker="o", markersize=3.5, markerfacecolor="white",
                 markeredgecolor=C_MEM, markeredgewidth=0.8,
                 label="Median")

    ax2.axhline(y=1.0, color=C_GRAY, linestyle="--", linewidth=0.7, zorder=0)

    med_mem = np.median(mem_ratios)
    ax2.annotate(
        "Median: %.1fx" % med_mem,
        xy=(0.97, 0.95), xycoords="axes fraction",
        ha="right", va="top", fontsize=7, color=C_MEM,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_MEM,
                  alpha=0.85, lw=0.6),
    )

    ax2.set_xscale("log")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt))
    ax2.set_xlabel("Number of edges $|E|$")
    ax2.set_ylabel("Memory ratio (E-WL / WL)")
    ax2.legend(loc="upper left", fontsize=6)
    ax2.set_ylim(bottom=0, top=40)
    ax2.set_title("(b) Memory overhead", fontweight="normal")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(PLOTS_DIR / "realworld_overhead.pdf")
    fig.savefig(PLOTS_DIR / "realworld_overhead.png")
    plt.close(fig)
    print(f"  realworld_overhead.pdf")

    phase_cols = [
        ("phase2_mass_aggregation_pct", "P2: mass aggregation", "#EE6677"),
        ("phase5_label_building_pct",   "P5: label building",   "#AA3377"),
        ("phase1_label_mapping_pct",    "P1: label mapping",    "#4477AA"),
        ("phase4_vectorized_ops_pct",   "P4: vectorize + bin",  "#CCBB44"),
        ("phase3_bin_edges_pct",        "P3: bin edges",        "#228833"),
    ]
    # Check all columns exist
    avail_phases = [(c, l, clr) for c, l, clr in phase_cols if c in df.columns]

    if avail_phases:
        fig, ax = plt.subplots(figsize=(3.4, 2.08))

        # Compute rolling median for each phase in log-spaced bins
        n_area_bins = max(8, len(df) // 6)
        lx = np.log10(edges_arr)
        bin_edges_arr = np.linspace(lx.min() - 0.01, lx.max() + 0.01, n_area_bins + 1)
        bin_centers = []
        phase_medians = {c: [] for c, _, _ in avail_phases}

        for bi in range(n_area_bins):
            mask = (lx >= bin_edges_arr[bi]) & (lx < bin_edges_arr[bi + 1])
            if mask.sum() < 2:
                continue
            bin_centers.append(10 ** ((bin_edges_arr[bi] + bin_edges_arr[bi + 1]) / 2))
            for col, _, _ in avail_phases:
                phase_medians[col].append(np.median(df.loc[mask, col].values))

        if len(bin_centers) >= 3:
            bin_centers = np.array(bin_centers)
            # Normalize so each bin sums to 100
            raw = np.array([phase_medians[c] for c, _, _ in avail_phases])
            totals = raw.sum(axis=0)
            totals = np.where(totals > 0, totals, 1.0)
            normed = raw / totals * 100.0

            # Stacked area
            bottom = np.zeros(len(bin_centers))
            for i, (col, label, color) in enumerate(avail_phases):
                ax.fill_between(bin_centers, bottom, bottom + normed[i],
                                alpha=0.75, color=color, label=label,
                                linewidth=0, zorder=2)
                # Thin white separator line
                ax.plot(bin_centers, bottom + normed[i], color="white",
                        linewidth=0.5, zorder=3)
                bottom = bottom + normed[i]

            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt))
            ax.set_xlabel("Number of edges $|E|$")
            ax.set_ylabel("Share of E-WL runtime (%)")
            ax.set_ylim(0, 102)
            ax.legend(loc="center left", fontsize=5.5)

            # Annotate the crossover
            p2_vals = normed[0]  # mass aggregation
            p5_vals = normed[1]  # label building
            cross_idx = None
            for j in range(1, len(p2_vals)):
                if p2_vals[j] >= p5_vals[j] and p2_vals[j - 1] < p5_vals[j - 1]:
                    cross_idx = j
                    break
            if cross_idx is not None:
                cross_x = bin_centers[cross_idx]
                ax.axvline(x=cross_x, color="#666666", linestyle=":",
                           linewidth=0.8, zorder=1)
                # ax.annotate(
                #     "P2 overtakes P5",
                #     xy=(cross_x, 50), xytext=(8, 0),
                #     textcoords="offset points",
                #     fontsize=7.5, color="#444444", fontstyle="italic",
                #     arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5),
                # )

        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "realworld_phase_breakdown.pdf")
        fig.savefig(PLOTS_DIR / "realworld_phase_breakdown.png")
        plt.close(fig)
        print(f"  realworld_phase_breakdown.pdf")

    print(f"\nPlots saved to {PLOTS_DIR}/")


def generate_representative_table(df: pd.DataFrame) -> None:
    """Pick ~6 representative graphs across the size spectrum for a LaTeX table."""
    df = df.dropna(subset=["ewl_time_s"]).copy()
    df = df.sort_values("n_edges").reset_index(drop=True)

    # Pick graphs at roughly equal log-spacing
    n = len(df)
    if n <= 8:
        picks = df
    else:
        log_edges = np.log10(df["n_edges"].values)
        targets = np.linspace(log_edges.min(), log_edges.max(), 8)
        indices = []
        for t in targets:
            idx = np.argmin(np.abs(log_edges - t))
            if idx not in indices:
                indices.append(idx)
        picks = df.iloc[indices]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{E-WL vs.\ WL on representative real-world uncertain graphs "
        r"from the Network Repository ($K{=}3$, $B{=}16$).}",
        r"\label{tab:realworld_scalability}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{l r r r r r r}",
        r"\toprule",
        r"\textbf{Graph} & $|V|$ & $|E|$ & WL (s) & E-WL (s) & Slow. & Mem (MB) \\",
        r"\midrule",
    ]
    for _, row in picks.iterrows():
        name = row["name"].replace("_", r"\_")
        # Truncate long names
        if len(name) > 22:
            name = name[:20] + ".."
        lines.append(
            f"  {name} & {int(row['n_nodes']):,} & {int(row['n_edges']):,} & "
            f"{row['wl_time_s']:.2f} & {row['ewl_time_s']:.2f} & "
            f"{row['slowdown']:.1f}$\\times$ & {row['ewl_peak_mb']:.0f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    path = RESULTS_DIR / "realworld_scalability_table.tex"
    path.write_text("\n".join(lines))
    print(f"LaTeX table saved to {path}")

def print_summary(df: pd.DataFrame) -> None:
    df = df.dropna(subset=["ewl_time_s"])
    print(f"\n{'='*70}")
    print(f"REAL-WORLD SCALABILITY SUMMARY ({len(df)} graphs)")
    print(f"{'='*70}")
    print(f"  Edge range: {df['n_edges'].min():,.0f} to {df['n_edges'].max():,.0f}")
    print(f"  Node range: {df['n_nodes'].min():,.0f} to {df['n_nodes'].max():,.0f}")
    print(f"\n  Slowdown:")
    print(f"    Mean:   {df['slowdown'].mean():.2f}x")
    print(f"    Median: {df['slowdown'].median():.2f}x")
    print(f"    Min:    {df['slowdown'].min():.2f}x (at {df.loc[df['slowdown'].idxmin(), 'name']})")
    print(f"    Max:    {df['slowdown'].max():.2f}x (at {df.loc[df['slowdown'].idxmax(), 'name']})")
    print(f"\n  E-WL peak memory:")
    print(f"    Max:    {df['ewl_peak_mb'].max():.0f} MB (at {df.loc[df['ewl_peak_mb'].idxmax(), 'name']})")
    print(f"\n  Largest graph processed:")
    largest = df.loc[df['n_edges'].idxmax()]
    print(f"    {largest['name']}: {largest['n_nodes']:,.0f} nodes, "
          f"{largest['n_edges']:,.0f} edges")
    print(f"    E-WL: {largest['ewl_time_s']:.1f}s, {largest['ewl_peak_mb']:.0f} MB")
    print(f"\n  Total E-WL time (all graphs): {df['ewl_time_s'].sum():.1f}s "
          f"({df['ewl_time_s'].sum()/60:.1f} min)")
    print(f"  Total WL time  (all graphs): {df['wl_time_s'].sum():.1f}s "
          f"({df['wl_time_s'].sum()/60:.1f} min)")

def main():
    parser = argparse.ArgumentParser(description="Real-world scalability analysis")
    parser.add_argument("--max-edges", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--wl-iters", type=int, default=3)
    parser.add_argument("--num-bins", type=int, default=16)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--plot-only", action="store_true",
                        help="Skip experiment, just replot from existing CSV")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        csv_path = RESULTS_DIR / "realworld_scalability.csv"
        if not csv_path.exists():
            print(f"No results found at {csv_path}")
            return
        df = pd.read_csv(csv_path)
    else:
        print("=" * 70)
        print("REAL-WORLD SCALABILITY EXPERIMENT")
        print(f"Dataset: {DATASET_DIR}")
        print("=" * 70)

        df = run_experiment(
            max_edges=args.max_edges,
            timeout=args.timeout,
            wl_iterations=args.wl_iters,
            num_bins=args.num_bins,
            phase5_workers=args.workers,
        )

    print_summary(df)
    plot_results(df)
    generate_representative_table(df)


if __name__ == "__main__":
    main()
