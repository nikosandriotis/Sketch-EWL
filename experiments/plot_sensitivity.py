#!/usr/bin/env python3
r"""
plot_sensitivity_sketch.py — one-column A* appendix figure for the Sketch-EWL
hyperparameter ablation (N_bin, d).

Two panels, each using the encoding that best fits its story:
  (a) Synthetic (clustering): ARI heatmap over N_bin x d for Sketch-EWL — the
      controlled monotone ramp showing both knobs are meaningful and trade off.
  (b) Brain (classification): mean +/- std over D1-D4 of macro-F1 vs N_bin at the
      operating d, Sketch-EWL (solid) vs Sketch-EWL_mu (dashed) — the variance
      benefit on real data plus robustness around the default N_bin.

Reads the pivot CSVs written by Q4_sensitivity_sketch.py:
  synthetic: <synth-dir>/clustering_pivot_ari_Sketch-EWL.csv
  brain:     <brain-dir>/classification_pivot_f1_macro_Sketch-EWL{,_mu}.csv
Emits a PDF sized to \columnwidth. Run on the VM (needs matplotlib/pandas).

Usage:
  python plot_sensitivity_sketch.py
  python plot_sensitivity_sketch.py --out sensitivity_sketch.pdf --brain-d 256
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_pivot(path: Path):
    """Read a *_pivot_*.csv -> (nbins asc, ds asc, matrix[nbin, d])."""
    df = pd.read_csv(path, index_col=0)          # index = num_bins, cols = d (str)
    df.columns = [int(c) for c in df.columns]
    df = df.sort_index().reindex(sorted(df.columns), axis=1)
    return df.index.to_numpy(), np.asarray(df.columns), df.to_numpy()


def _brain_slice(brain_dirs, method, d):
    """Stack the d-column of `method`'s F1 pivot across datasets -> [n_ds, n_nbin]."""
    cols, nb = [], None
    for bd in brain_dirs:
        n, ds, m = _read_pivot(Path(bd) / f"classification_pivot_f1_macro_{method}.csv")
        cols.append(m[:, list(ds).index(d)])
        nb = n
    return nb, np.vstack(cols)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--synth-dir", default="Q4_sensitivity_synthetic_results")
    ap.add_argument("--brain-dirs", nargs="+",
                    default=[f"Q4_sensitivity_brain_D{i}" for i in (1, 2, 3, 4)])
    ap.add_argument("--brain-d", type=int, default=256,
                    help="operating d for the brain N_bin slice")
    ap.add_argument("--default-nbin", type=int, default=32)
    ap.add_argument("--colwidth", type=float, default=3.33, help="\\columnwidth (in)")
    ap.add_argument("--height", type=float, default=1.65)
    ap.add_argument("--out", default="sensitivity_sketch.pdf")
    a = ap.parse_args()

    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(a.colwidth, a.height),
                                   constrained_layout=True)

    # ---- (a) synthetic ARI heatmap ------------------------------------------
    nb, ds, M = _read_pivot(Path(a.synth_dir) / "clustering_pivot_ari_Sketch-EWL.csv")
    im = axL.imshow(M, origin="lower", aspect="auto", cmap="viridis",
                    vmin=0.0, vmax=1.0)
    axL.set_xticks(range(len(ds)))
    axL.set_xticklabels(ds, rotation=45, ha="right", rotation_mode="anchor")
    axL.set_yticks(range(len(nb))); axL.set_yticklabels(nb)
    axL.set_xlabel(r"$d$"); axL.set_ylabel(r"$N_{\mathrm{bin}}$")
    axL.set_title("(a) Synthetic (ARI)")
    cb = fig.colorbar(im, ax=axL, fraction=0.046, pad=0.03)
    cb.set_label("ARI", labelpad=1); cb.ax.tick_params(labelsize=5)

    # ---- (b) brain F1 vs N_bin at operating d, EWL vs EWL_mu -----------------
    nbb, ewl = _brain_slice(a.brain_dirs, "Sketch-EWL", a.brain_d)
    _,   mu = _brain_slice(a.brain_dirs, "Sketch-EWL_mu", a.brain_d)
    x = np.arange(len(nbb))
    for arr, lab, ls, col in [(ewl, "Sketch-EWL", "-", "C0"),
                              (mu, r"Sketch-EWL$_\mu$", "--", "0.45")]:
        mean, sd = arr.mean(0), arr.std(0, ddof=1)
        axR.plot(x, mean, ls, color=col, lw=1.3, label=lab)
        axR.fill_between(x, mean - sd, mean + sd, color=col, alpha=0.15, linewidth=0)
    if a.default_nbin in list(nbb):
        xd = list(nbb).index(a.default_nbin)
        axR.axvline(xd, color="k", ls=":", lw=0.8)
        axR.annotate("default", xy=(xd, 1.0), xycoords=("data", "axes fraction"),
                     xytext=(2, -2), textcoords="offset points",
                     fontsize=5, va="top", ha="left")
    axR.set_xticks(x); axR.set_xticklabels(nbb)
    axR.set_xlabel(r"$N_{\mathrm{bin}}$"); axR.set_ylabel("F1 (macro)")
    axR.set_title(rf"(b) Brain, $d={a.brain_d}$")
    axR.legend(loc="lower right", frameon=False, handlelength=1.4, borderaxespad=0.2)
    axR.margins(x=0.03)

    fig.savefig(a.out, bbox_inches="tight")
    print(f"wrote {a.out}  (synthetic ARI heatmap | brain F1 mean±std over "
          f"{len(a.brain_dirs)} datasets @ d={a.brain_d})")


if __name__ == "__main__":
    main()
