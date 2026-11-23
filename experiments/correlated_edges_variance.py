#!/usr/bin/env python3
"""
How far is E-WL's variance channel from the true variance when edges are correlated?

E-WL is a deterministic function of the edge marginals p, so correlation never
changes its tokens or downstream results; it changes only how sigma^2 relates to
the true possible-world variance. This measures that gap on the real brain
graphs (D1-D4, their own marginals), under a Gaussian-copula model in which
edges sharing a node are correlated:

    Z_uv = sqrt(r) W_u + sqrt(r) W_v + sqrt(1 - 2r) eps_uv,   X_uv = 1[Z_uv < Phi^-1(p_uv)]

W (one per node) and eps (one per edge) are i.i.d. N(0,1), so each X_uv keeps its
marginal p_uv exactly and two edges sharing a node have latent correlation r
(r in [0, 0.5]). For each node v we Monte-Carlo the true Var[deg_w(v)] and compare
it with E-WL's sigma_v^2 = sum p(1-p) and with the bound (sum sigma_u)^2.
The full neighbourhood (iteration 0) is the largest label class, so this is the
worst case for the label-conditional counts as well.

Usage (from the repo root):
  python experiments/correlated_edges_variance.py --graphs-per-dataset 10 --worlds 2000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR  # noqa: E402  (also sets up sys.path)
from q1_brain_classification import load_d1, load_d2, load_d3_d4  # noqa: E402


def node_variances(g, r, n_worlds, batch, rng):
    """Monte-Carlo Var[deg(v)] under the node-factor copula, plus sigma^2 and bound."""
    n, s, d, p = g["n_nodes"], g["src"], g["dst"], g["prob"]
    a = norm.ppf(np.clip(p, 1e-12, 1 - 1e-12))
    sigma2 = np.bincount(s, p * (1 - p), n) + np.bincount(d, p * (1 - p), n)
    sd = np.sqrt(p * (1 - p))
    bound = (np.bincount(s, sd, n) + np.bincount(d, sd, n)) ** 2

    tot, tot2, done = np.zeros(n), np.zeros(n), 0
    while done < n_worlds:
        b = min(batch, n_worlds - done)
        W = rng.standard_normal((b, n))
        Z = np.sqrt(r) * (W[:, s] + W[:, d]) + np.sqrt(1 - 2 * r) * rng.standard_normal((b, len(p)))
        X = (Z < a).astype(np.float64)
        deg = np.stack([np.bincount(s, x, n) + np.bincount(d, x, n) for x in X])
        tot += deg.sum(0); tot2 += (deg ** 2).sum(0); done += b
    mean = tot / n_worlds
    var = tot2 / n_worlds - mean ** 2
    return var, sigma2, bound


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.25, 0.5])
    ap.add_argument("--graphs-per-dataset", type=int, default=10)
    ap.add_argument("--worlds", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="experiments/results/correlated_edges")
    a = ap.parse_args()

    root = DATA_DIR / "brain" / "data"
    d1, _ = load_d1(root)
    d2, _ = load_d2(root)
    d3, _, d4, _ = load_d3_d4(root)
    data = {"D1": d1, "D2": d2, "D3": d3, "D4": d4}

    rng = np.random.default_rng(a.seed)
    rows = []
    for ds, graphs in data.items():
        for gi in range(min(a.graphs_per_dataset, len(graphs))):
            g = graphs[gi]
            for r in a.r:
                var, sigma2, bound = node_variances(g, r, a.worlds, a.batch, rng)
                ok = sigma2 > 0
                ratio = var[ok] / sigma2[ok]
                rows.append(dict(
                    dataset=ds, graph=gi, r=r,
                    ratio_median=np.median(ratio), ratio_p90=np.quantile(ratio, 0.9),
                    ratio_max=ratio.max(),
                    below_sigma2=float(np.mean(var[ok] < 0.97 * sigma2[ok])),
                    above_bound=float(np.mean(var[ok] > 1.03 * bound[ok]))))
            print(f"  {ds} graph {gi} done", flush=True)

    df = pd.DataFrame(rows)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_graph.csv", index=False)
    summary = df.groupby(["dataset", "r"])[["ratio_median", "ratio_p90", "ratio_max",
                                            "below_sigma2", "above_bound"]].mean().round(3)
    summary.to_csv(out / "summary.csv")
    print("\nTrue Var / E-WL sigma^2 per node (mean over graphs). r = latent correlation "
          "of edges sharing a node.\nbelow_sigma2 / above_bound: fraction of nodes "
          "violating sigma^2 <= Var <= (sum sigma)^2 beyond 3% MC noise (should be ~0).")
    print(summary.to_string())


if __name__ == "__main__":
    main()
