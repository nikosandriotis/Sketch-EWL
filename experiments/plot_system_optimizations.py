#!/usr/bin/env python3
"""
Plot Q4 engineering benchmark results.

Reads:  results/engineering_benchmark/ewl_scaling.csv
        results/engineering_benchmark/parallel_scaling.csv
Writes: figures/q4_ewl_time.pdf
        figures/q4_ewl_memory.pdf
        figures/q4_parallel_scaling.pdf
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})
os.makedirs("figures", exist_ok=True)

MKW = dict(markersize=7, capsize=4, capthick=1.0, linewidth=2, elinewidth=1.0)

# =====================================================================
# Load Section A data
# =====================================================================
df = pd.read_csv("results/engineering_benchmark/ewl_scaling.csv")
df["n_edges_approx"] = df["n_nodes"] * df["m_ba"]

agg = df.groupby(["n_edges_approx", "variant"]).agg(
    time_mean=("time_s", "mean"),
    time_std=("time_s", "std"),
    mem_mean=("peak_alloc_mb", "mean"),
    mem_std=("peak_alloc_mb", "std"),
).reset_index()

edge_vals = sorted(agg["n_edges_approx"].unique())
x_pos = np.arange(len(edge_vals))
x_labels = [f"{e // 1000}K" for e in edge_vals]

# =====================================================================
# Figure 1: E-WL time — NetworkX+dense vs CSR+sparse (serial only)
# =====================================================================
fig, ax = plt.subplots(figsize=(7, 4.5))

for variant, color, marker, label in [
    ("nx_dense",   "#D62828", "o", "Dense aggregation (NetworkX)"),
    ("csr_sparse", "#2176AE", "D", "Sparse aggregation (CSR)"),
]:
    sub = agg[agg["variant"] == variant].sort_values("n_edges_approx")
    if sub.empty:
        continue
    idx = [list(edge_vals).index(e) for e in sub["n_edges_approx"]]
    ax.errorbar(idx, sub["time_mean"].values, yerr=sub["time_std"].fillna(0).values,
                marker=marker, color=color, label=label, **MKW)

# Annotate speedup at the largest size
nx_t = agg[(agg["variant"] == "nx_dense") &
           (agg["n_edges_approx"] == max(edge_vals))]["time_mean"].values[0]
sp_t = agg[(agg["variant"] == "csr_sparse") &
           (agg["n_edges_approx"] == max(edge_vals))]["time_mean"].values[0]
ax.annotate(f"{nx_t/sp_t:.1f}x", xy=(len(edge_vals)-1, sp_t),
            xytext=(len(edge_vals)-1.8, sp_t * 1.8),
            fontsize=12, fontweight="bold", color="#2176AE",
            arrowprops=dict(arrowstyle="->", color="#2176AE", lw=1.5))

ax.set_xticks(x_pos)
ax.set_xticklabels(x_labels)
ax.set_xlabel("Number of edges", fontsize=12)
ax.set_ylabel("E-WL extraction time (s)", fontsize=12)
ax.set_yscale("log")
ax.legend(fontsize=10, loc="upper left")
ax.grid(axis="y", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("figures/q4_ewl_time.pdf", bbox_inches="tight", dpi=300)
plt.savefig("figures/q4_ewl_time.png", bbox_inches="tight", dpi=300)
print("Saved figures/q4_ewl_time.pdf")
plt.close()

# =====================================================================
# Figure 2: E-WL memory — NetworkX+dense vs CSR+sparse
# =====================================================================
fig, ax = plt.subplots(figsize=(7, 4.5))

for variant, color, marker, label in [
    ("nx_dense",   "#D62828", "o", "Dense aggregation (NetworkX)"),
    ("csr_sparse", "#2176AE", "D", "Sparse aggregation (CSR)"),
]:
    sub = agg[agg["variant"] == variant].sort_values("n_edges_approx")
    if sub.empty:
        continue
    idx = [list(edge_vals).index(e) for e in sub["n_edges_approx"]]
    ax.errorbar(idx, sub["mem_mean"].values, yerr=sub["mem_std"].fillna(0).values,
                marker=marker, color=color, label=label, **MKW)

# Annotate memory ratio at largest size
nx_mem = agg[(agg["variant"] == "nx_dense") &
             (agg["n_edges_approx"] == max(edge_vals))]["mem_mean"].values[0]
sp_mem = agg[(agg["variant"] == "csr_sparse") &
             (agg["n_edges_approx"] == max(edge_vals))]["mem_mean"].values[0]
ax.annotate(f"{nx_mem/sp_mem:.0f}x", xy=(len(edge_vals)-1, sp_mem),
            xytext=(len(edge_vals)-1.6, sp_mem + (nx_mem - sp_mem) * 0.45),
            fontsize=12, fontweight="bold", color="#2176AE",
            arrowprops=dict(arrowstyle="->", color="#2176AE", lw=1.5))

ax.set_xticks(x_pos)
ax.set_xticklabels(x_labels)
ax.set_xlabel("Number of edges", fontsize=12)
ax.set_ylabel("Peak allocation (MiB)", fontsize=12)
ax.legend(fontsize=10, loc="upper left")
ax.grid(axis="y", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("figures/q4_ewl_memory.pdf", bbox_inches="tight", dpi=300)
plt.savefig("figures/q4_ewl_memory.png", bbox_inches="tight", dpi=300)
print("Saved figures/q4_ewl_memory.pdf")
plt.close()

# =====================================================================
# Figure 3: Parallel scaling — stacked bar with phase breakdown
# =====================================================================
par_path = "results/engineering_benchmark/parallel_scaling.csv"
if os.path.exists(par_path):
    pdf = pd.read_csv(par_path)

    # Aggregate per worker count
    phase_cols_s = [
        "phase1_label_mapping_s", "phase2_mass_aggregation_s",
        "phase3_bin_edges_s", "phase4_vectorized_ops_s",
        "phase5_label_building_s",
    ]
    agg_cols = {"time_s": "mean"}
    for c in phase_cols_s:
        if c in pdf.columns:
            agg_cols[c] = "mean"
    agg_cols["phase5_label_building_pct"] = "mean"

    pagg = pdf.groupby("workers").agg(agg_cols).reset_index().sort_values("workers")

    serial_t = pagg[pagg["workers"] == 1]["time_s"].values[0]
    pagg["speedup"] = serial_t / pagg["time_s"]

    n_nodes = int(pdf["n_nodes"].iloc[0])
    n_edges = int(pdf["n_edges"].iloc[0])

    workers = pagg["workers"].values
    total = pagg["time_s"].values
    p5_pct = pagg["phase5_label_building_pct"].values

    fig, ax = plt.subplots(figsize=(6, 4.5))

    ax.plot(workers, pagg["speedup"].values, marker="o", color="#2176AE",
            linewidth=2, markersize=8, zorder=5)

    # Annotate phase-5 % next to each point (offset right and slightly below)
    for w, spd, pct in zip(workers, pagg["speedup"].values, p5_pct):
        ax.annotate(f"{pct:.0f}%", xy=(w, spd),
                    xytext=(8, -4), textcoords="offset points",
                    ha="left", va="top", fontsize=8.5, color="#555555")

    ax.set_xlabel("Phase-5 workers", fontsize=12)
    ax.set_ylabel("Speedup over serial", fontsize=12)
    ax.set_xticks(workers)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig("figures_engineering/q4_parallel_scaling.pdf", bbox_inches="tight", dpi=300)
    plt.savefig("figures_engineering/q4_parallel_scaling.png", bbox_inches="tight", dpi=300)
    print("Saved figures_engineering/q4_parallel_scaling.pdf")
    plt.close()

print("Done.")
