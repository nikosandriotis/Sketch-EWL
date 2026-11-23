#!/usr/bin/env python3
"""
Corrected paired significance tests for the brain classification folds (Table 4).

Reads a fold_results.csv written by q1_brain_classification.py and compares the
target method (default Sketch-EWL) with
  * the mean-only ablation (default Sketch-EWL-mu): the variance-channel gain, and
  * every GNN baseline present in the file,
on accuracy and AUC, per dataset.

Test: Nadeau & Bengio (2003) corrected resampled paired t-test over the J shared
CV folds. Per-fold differences d_j are paired on (dataset, repeat, fold); the
variance of their mean is inflated to (1/J + n_test/n_train) * s^2, with
n_test/n_train = 1/(k-1) for k-fold CV, and t has J-1 degrees of freedom.
The 95% interval uses the same variance.

Multiple comparisons: Benjamini-Hochberg (and Holm, reported alongside) within
each family = one comparison x one metric across the datasets in the file
(the four datasets D1-D4 for the paper).

This script only reads results; it never changes them. By default it writes
stats_nadeau_bengio.csv next to the input and refuses to overwrite an existing
file unless --force is given.

Usage (from the repo root):
  python experiments/brain_stats.py \
      --folds results/q1_brain_classification/fold_results.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_GNNS = ["GINE", "GINE-PNA", "GINE-moment", "InfoGraph", "IG-moment"]
METRICS = ["accuracy", "auc"]
KEYS = ["dataset", "repeat", "fold"]


def nadeau_bengio(diff: np.ndarray, k: int):
    """Corrected resampled t-test on per-fold differences (target - baseline)."""
    J = len(diff)
    mean = float(diff.mean())
    s2 = float(diff.var(ddof=1)) if J > 1 else 0.0
    se = np.sqrt((1.0 / J + 1.0 / (k - 1)) * s2)
    df = J - 1
    if se == 0.0:
        t = np.inf if mean > 0 else (-np.inf if mean < 0 else 0.0)
        p_two = 0.0 if mean != 0 else 1.0
        p_base_ahead = 0.0 if mean > 0 else 1.0
        half = 0.0
    else:
        t = mean / se
        p_two = float(2 * stats.t.sf(abs(t), df))
        p_base_ahead = float(stats.t.cdf(t, df))   # one-sided: baseline better
        half = float(stats.t.ppf(0.975, df) * se)
    return dict(n_folds=J, delta=mean, ci_low=mean - half, ci_high=mean + half,
                t=float(t), p=p_two, p_one_sided_baseline_ahead=p_base_ahead)


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (n - np.arange(n)))
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


def paired(df: pd.DataFrame, target: str, baseline: str, metric: str) -> pd.DataFrame:
    """Per-fold (target, baseline) pairs on (dataset, repeat, fold); fail loudly on gaps."""
    a = df[df.method == target][KEYS + [metric]].rename(columns={metric: "a"})
    b = df[df.method == baseline][KEYS + [metric]].rename(columns={metric: "b"})
    for name, x in ((target, a), (baseline, b)):
        if x.duplicated(KEYS).any():
            sys.exit(f"error: duplicate (dataset, repeat, fold) rows for {name}")
    m = a.merge(b, on=KEYS, how="outer", indicator=True)
    if (m["_merge"] != "both").any():
        bad = m[m["_merge"] != "both"][KEYS].head().to_dict("records")
        sys.exit(f"error: {target} and {baseline} do not share the same folds, e.g. {bad}")
    if m[["a", "b"]].isna().any().any():
        sys.exit(f"error: missing {metric} values for {target} vs {baseline}")
    return m


def fmt(x: float, sign: bool, digits: int = 2) -> str:
    """'.26' style without the leading zero and with a LaTeX minus; '+' only if
    sign=True. A negative value that rounds to zero keeps its minus ($-$.00),
    so an interval that crosses zero never looks as if it stops at zero."""
    s = f"{abs(x):.{digits}f}"
    s = s[1:] if s.startswith("0") else s          # 0.26 -> .26, 1.00 stays
    if x < 0:
        return "$-$" + s
    return ("+" + s) if sign else s


def latex_cell(r, digits: int = 2) -> str:
    return (f"{fmt(r.delta, True, digits)} "
            f"[{fmt(r.ci_low, False, digits)}, {fmt(r.ci_high, False, digits)}]")


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--folds", required=True, help="fold_results.csv from q1_brain_classification.py")
    ap.add_argument("--output", default=None,
                    help="CSV to write (default: stats_nadeau_bengio.csv next to --folds)")
    ap.add_argument("--force", action="store_true", help="overwrite --output if it exists")
    ap.add_argument("--k", type=int, default=5, help="k of the k-fold CV (n_test/n_train = 1/(k-1))")
    ap.add_argument("--target", default="Sketch-EWL")
    ap.add_argument("--ablation", default="Sketch-EWL-mu")
    ap.add_argument("--gnns", nargs="+", default=DEFAULT_GNNS)
    ap.add_argument("--strongest", default="GINE-PNA",
                    help="GNN whose intervals are printed as the Table 4 row")
    ap.add_argument("--digits", type=int, default=2, help="decimals in the printed LaTeX cells")
    a = ap.parse_args()

    folds_path = Path(a.folds)
    df = pd.read_csv(folds_path)
    missing = [c for c in KEYS + ["method"] + METRICS if c not in df.columns]
    if missing:
        sys.exit(f"error: {folds_path} lacks columns {missing}")
    present = set(df.method.unique())
    if a.target not in present:
        sys.exit(f"error: target {a.target} not in {sorted(present)}")
    baselines = [b for b in [a.ablation] + a.gnns if b in present]
    skipped = [b for b in [a.ablation] + a.gnns if b not in present]
    datasets = sorted(df.dataset.unique())

    rows = []
    for bl in baselines:
        for metric in METRICS:
            m = paired(df, a.target, bl, metric)
            for ds in datasets:
                x = m[m.dataset == ds]
                r = nadeau_bengio((x.a - x.b).to_numpy(), a.k)
                rows.append(dict(comparison="variance channel" if bl == a.ablation else "vs GNN",
                                 target=a.target, baseline=bl, metric=metric, dataset=ds,
                                 mean_target=x.a.mean(), mean_baseline=x.b.mean(), **r))
    res = pd.DataFrame(rows)
    fam = ["baseline", "metric"]
    res["q_bh"] = res.groupby(fam)["p"].transform(lambda s: benjamini_hochberg(s.to_numpy()))
    res["p_holm"] = res.groupby(fam)["p"].transform(lambda s: holm(s.to_numpy()))

    out = Path(a.output) if a.output else folds_path.parent / "stats_nadeau_bengio.csv"
    if out.exists() and not a.force:
        sys.exit(f"error: {out} exists; pass --force to overwrite or choose --output")
    out.parent.mkdir(parents=True, exist_ok=True)
    res.round(6).to_csv(out, index=False)

    # ── printed summary ──
    pd.set_option("display.width", 200)
    print(f"Input: {folds_path}  ({len(datasets)} datasets, k={a.k})")
    if skipped:
        print(f"Not in file, skipped: {skipped}")
    cols = ["dataset", "n_folds", "delta", "ci_low", "ci_high", "p", "q_bh", "p_holm"]
    for metric in METRICS:
        v = res[(res.baseline == a.ablation) & (res.metric == metric)]
        print(f"\nVariance channel ({a.target} - {a.ablation}), {metric}:")
        print(v[cols].round(3).to_string(index=False))

    g = res[res.comparison == "vs GNN"]
    if len(g):
        lo = g.loc[g.delta.idxmin()]
        print(f"\n{a.target} vs GNNs ({len(g)} dataset x metric x GNN comparisons):")
        print(f"  positive mean difference: {(g.delta > 0).sum()}/{len(g)}"
              f"  (smallest {lo.delta:+.3f}: {lo.metric} vs {lo.baseline} on {lo.dataset})")
        print(f"  two-sided p < .05: {(g.p < .05).sum()}   BH q < .05: {(g.q_bh < .05).sum()}")
        print(f"  smallest one-sided p that the GNN is ahead: {g.p_one_sided_baseline_ahead.min():.2f}")

    print("\nLaTeX cells, delta [95% CI]  (* = BH q < .05):")
    for bl in [a.ablation, a.strongest]:
        if bl not in present:
            continue
        for metric in METRICS:
            v = res[(res.baseline == bl) & (res.metric == metric)].set_index("dataset").loc[datasets]
            cells = [latex_cell(r, a.digits) + ("*" if r.q_bh < .05 else "") for r in v.itertuples()]
            print(f"  vs {bl:<14} {metric:<8} " + " & ".join(cells))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
