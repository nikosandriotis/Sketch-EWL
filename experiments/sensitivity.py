#!/usr/bin/env python3
"""
Hyperparameter sensitivity of Sketch-EWL (paper Fig. 4): Sketch-EWL vs Sketch-EWL_mu
over the number of bins (N_bin) and the embedding dimension (d).

Outputs (under --output-dir):
  classification_grid_folds.csv      one row per (method, N_bin, d, cv_seed, fold)
  classification_grid_summary.csv    mean +/- std over folds per (method, N_bin, d)
  classification_variance_benefit.csv per-cell EWL-EWL_mu delta + Wilcoxon p
  classification_pivot_<metric>_<method>.csv   N_bin x d heatmap tables
  classification_pivot_delta_<metric>.csv      N_bin x d heatmap of the delta
  clustering_*.csv                    same, when --task includes clustering
  best.json, config.json

Usage:
  python experiments/sensitivity.py --dataset data/synthetic/unc_patterns_10K
  python experiments/sensitivity.py --brain-dataset D1 --wl-iterations 1
  python experiments/sensitivity.py --dataset <dir> --task classification \
      --num-bin-candidates 2,4,8,16,32,64 --dimension-candidates 8,16,32,64,128,256,512
  python experiments/sensitivity.py --dataset <dir> --sketch-jobs -1   # all cores
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

try:
    from scipy.stats import wilcoxon
    _SCIPY = True
except Exception:  # pragma: no cover
    _SCIPY = False

warnings.filterwarnings("ignore")

from common import (
    ROOT, DATA_DIR,
    evaluate_fold, spherical_kmeans, eval_clustering,
)
from csr_io import load_dataset_index, load_graph_batch
from sketch_ewl.wl import make_bin_edges
from sketch_ewl.encoder import StaticESWLEncoder
from sketch_ewl.parallel import parallel_encode


DEFAULT_DATASET = DATA_DIR / "synthetic" / "unc_patterns_10K"

# Final framework: 2nd-moment (variance) vs mean-only ablation. name -> use_variance.
METHODS: Dict[str, bool] = {
    "Sketch-EWL":    True,    # Expected-WL tokens + possible-world variance
    "Sketch-EWL_mu": False,   # Expected-WL tokens, expected (mean) degree only
}
PAIR_HI, PAIR_LO = "Sketch-EWL", "Sketch-EWL_mu"   # delta = HI - LO


def _std(s: pd.Series) -> float:
    return float(s.std(ddof=1)) if len(s) > 1 else 0.0

def _encode(graphs, *, num_bins: int, dims: int, use_variance: bool,
            wl: int, seed: int, jobs: int) -> np.ndarray:
    """Encode every graph with the Expected-WL count-sketch for one grid cell."""
    deg_mu, deg_unc, mass_mu, mass_unc = make_bin_edges(wl, num_bins, "log")

    def _make():
        return StaticESWLEncoder(
            wl_iterations=wl,
            num_bins=num_bins,
            use_variance=use_variance,
            degree_mu_edges=deg_mu,
            degree_unc_edges=deg_unc,
            mass_mu_edges=mass_mu,
            mass_unc_edges=mass_unc,
            dimensions=dims,
            hash_seed=seed,
            use_sparse=True,
        )
    return parallel_encode(_make, list(graphs), n_jobs=jobs)

def _summarise(df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    """mean +/- std over the evaluator dimension, per (method, N_bin, d)."""
    rows = []
    for (method, nb, d), g in df.groupby(["method", "num_bins", "dimensions"]):
        rec = {"method": method, "num_bins": int(nb), "dimensions": int(d),
               "n_evals": len(g)}
        for m in metrics:
            rec[f"{m}_mean"] = float(g[m].mean())
            rec[f"{m}_std"] = _std(g[m])
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["method", "num_bins", "dimensions"])


def _variance_benefit(df: pd.DataFrame, match_cols: List[str],
                      metrics: List[str]) -> pd.DataFrame:
    """Per (N_bin, d) paired delta HI-LO with a paired Wilcoxon p-value.

    Pairs the two methods on ``match_cols`` (the evaluator dimension: cv_seed+fold
    for classification, seed for clustering) so every EWL sample is matched to the
    EWL_mu sample on the identical split — a genuine paired test."""
    rows = []
    for (nb, d), g in df.groupby(["num_bins", "dimensions"]):
        hi = g[g.method == PAIR_HI].set_index(match_cols)
        lo = g[g.method == PAIR_LO].set_index(match_cols)
        common = hi.index.intersection(lo.index)
        rec = {"num_bins": int(nb), "dimensions": int(d), "n_pairs": len(common)}
        for m in metrics:
            de = (hi.loc[common, m].to_numpy() - lo.loc[common, m].to_numpy()
                  if len(common) else np.array([]))
            rec[f"delta_{m}_mean"] = float(np.mean(de)) if de.size else float("nan")
            rec[f"delta_{m}_std"] = _std(pd.Series(de))
            if _SCIPY and de.size and np.any(de != 0):
                try:
                    rec[f"p_{m}"] = float(wilcoxon(de).pvalue)
                except Exception:
                    rec[f"p_{m}"] = float("nan")
            else:
                rec[f"p_{m}"] = float("nan")
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["num_bins", "dimensions"])


def _save_pivots(summary: pd.DataFrame, benefit: pd.DataFrame,
                 metrics: List[str], prefix: str, out: Path) -> None:
    """N_bin (rows) x d (cols) heatmap tables for direct figure plotting."""
    for m in metrics:
        for method in METHODS:
            sub = summary[summary.method == method]
            if sub.empty:
                continue
            piv = sub.pivot(index="num_bins", columns="dimensions",
                            values=f"{m}_mean")
            piv.to_csv(out / f"{prefix}_pivot_{m}_{method}.csv")
        piv_d = benefit.pivot(index="num_bins", columns="dimensions",
                              values=f"delta_{m}_mean")
        piv_d.to_csv(out / f"{prefix}_pivot_delta_{m}.csv")


def _best_per_method(summary: pd.DataFrame, metric: str) -> Dict[str, Any]:
    best = {}
    for method in METHODS:
        sub = summary[summary.method == method]
        if sub.empty:
            continue
        row = sub.loc[sub[f"{metric}_mean"].idxmax()]
        best[method] = {
            "num_bins": int(row["num_bins"]),
            "dimensions": int(row["dimensions"]),
            f"{metric}_mean": float(row[f"{metric}_mean"]),
            f"{metric}_std": float(row[f"{metric}_std"]),
        }
    return best

def _make_splits(records, y, groups, n_folds, cv_seeds):
    """Precompute folds once — identical splits for every cell and both methods."""
    return {s: list(StratifiedGroupKFold(
        n_splits=n_folds, shuffle=True, random_state=s).split(records, y, groups))
        for s in cv_seeds}


def _fit_eval(X_train, X_test, y_train, y_test, classifier, n_classes):
    """Fit + score one fold. linear_svm/logistic go through eval_helpers; rf
    (RandomForest, 300 trees) matches the brain sketch experiment's --classifier rf
    so the brain sensitivity numbers stay comparable (RF is scale-invariant, so no
    StandardScaler is needed)."""
    if classifier in ("linear_svm", "logistic"):
        metrics, _, _, _ = evaluate_fold(
            X_train, X_test, y_train, y_test, classifier, n_classes)
        return metrics
    if classifier == "rf":
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import (
            accuracy_score, balanced_accuracy_score, f1_score)
        clf = RandomForestClassifier(n_estimators=300, random_state=42)
        clf.fit(X_train, y_train)
        yp = clf.predict(X_test)
        return {
            "accuracy": accuracy_score(y_test, yp),
            "balanced_accuracy": balanced_accuracy_score(y_test, yp),
            "f1_macro": f1_score(y_test, yp, average="macro", zero_division=0),
            "f1_weighted": f1_score(y_test, yp, average="weighted", zero_division=0),
        }
    raise ValueError(f"Unknown classifier: {classifier}")


def _load_brain(which):
    """Load one brain dataset (D1-D4) as CSR graphs + labels for the sweep.

    Brain graphs are dict graphs; convert with to_csr_graph (carries `prob`),
    exactly like q1_brain_classification.py. Groups are unique
    per graph, so StratifiedGroupKFold reduces to stratified K-fold."""
    from q1_brain_classification import load_d1, load_d2, load_d3_d4
    from sketch_ewl.graph import to_csr_graph
    data_root = DATA_DIR / "brain" / "data"
    if which == "D1":
        graphs, labels = load_d1(data_root)
    elif which == "D2":
        graphs, labels = load_d2(data_root)
    else:
        d3g, d3l, d4g, d4l = load_d3_d4(data_root)
        graphs, labels = (d3g, d3l) if which == "D3" else (d4g, d4l)
    csr = [to_csr_graph(g) for g in graphs]
    return csr, np.asarray(labels), np.arange(len(labels))


def _run_cell(method, use_var, nb, d, all_graphs, splits, y, n_classes,
              args, do_clf, do_clu, enc_jobs, progress):
    """Encode + evaluate one grid cell (one (method, N_bin, d) configuration).

    Module-level so it is picklable for joblib's loky backend when cells are run
    in parallel. ``enc_jobs`` is the WITHIN-cell encode parallelism: it is forced
    to 1 under --cell-jobs so the two process pools never nest."""

    warnings.filterwarnings("ignore")
    t0 = time.time()
    X = _encode(all_graphs, num_bins=nb, dims=d, use_variance=use_var,
                wl=args.wl_iterations, seed=args.seed, jobs=enc_jobs)
    enc_t = time.time() - t0

    clf_rows: List[Dict[str, Any]] = []
    clu_rows: List[Dict[str, Any]] = []

    if do_clf:
        n_evals = args.n_folds * len(args.cv_seeds)
        done = 0
        for cv_seed, folds in splits.items():
            for fold_idx, (tr, te) in enumerate(folds):
                metrics = _fit_eval(
                    X[tr], X[te], y[tr], y[te],
                    args.classifier, n_classes)
                clf_rows.append({
                    "method": method, "num_bins": nb, "dimensions": d,
                    "cv_seed": cv_seed, "fold": fold_idx,
                    **metrics, "encode_time_s": enc_t})
                done += 1
                if progress:
                    print(f"      CV {done}/{n_evals} folds  "
                          f"(last f1={metrics['f1_macro']:.3f})", flush=True)

    if do_clu:
        for cseed in args.clustering_seeds:
            y_pred = spherical_kmeans(X, n_classes, cseed)
            clu_rows.append({
                "method": method, "num_bins": nb, "dimensions": d,
                "seed": cseed, **eval_clustering(X, y, y_pred),
                "encode_time_s": enc_t})

    return clf_rows, clu_rows, enc_t


def run_grid(args, all_graphs, records, y, groups, n_classes, output_dir: Path):
    do_clf = args.task in ("classification", "both")
    do_clu = args.task in ("clustering", "both")

    splits = _make_splits(records, y, groups, args.n_folds, args.cv_seeds) if do_clf else {}

    clf_rows: List[Dict[str, Any]] = []
    clu_rows: List[Dict[str, Any]] = []

    # Each (method, N_bin, d) is an independent configuration.
    cells = [(method, use_var, nb, d)
             for nb in args.num_bin_candidates
             for d in args.dimension_candidates
             for method, use_var in METHODS.items()]

    parallel = args.cell_jobs is not None and args.cell_jobs != 1
    if parallel:
        try:
            from joblib import Parallel, delayed
        except ImportError:
            print("  joblib unavailable; running cells serially", flush=True)
            parallel = False

    if parallel:
        # Parallelize whole configs (encode + eval). Encode serially inside each
        # worker (enc_jobs=1) so the process pools don't nest; --sketch-jobs is
        # ignored here. joblib's verbose output is the progress signal.
        if args.sketch_jobs not in (0, 1):
            print("  note: --sketch-jobs ignored under --cell-jobs "
                  "(each cell encodes serially inside its worker)", flush=True)
        print(f"Running {len(cells)} cells across cell-jobs={args.cell_jobs} "
              f"(graph set copied per worker)", flush=True)
        out = Parallel(n_jobs=args.cell_jobs, backend="loky", verbose=10)(
            delayed(_run_cell)(method, use_var, nb, d, all_graphs, splits, y,
                               n_classes, args, do_clf, do_clu, 1, False)
            for (method, use_var, nb, d) in cells)
        for cr, ur, _ in out:
            clf_rows.extend(cr)
            clu_rows.extend(ur)
    else:
        for i, (method, use_var, nb, d) in enumerate(cells, 1):
            print(f"[{i}/{len(cells)}] {method:14s} N_bin={nb:3d} d={d:4d}", flush=True)
            cr, ur, enc_t = _run_cell(
                method, use_var, nb, d, all_graphs, splits, y, n_classes,
                args, do_clf, do_clu, args.sketch_jobs, True)
            clf_rows.extend(cr)
            clu_rows.extend(ur)
            print(f"      encoded {len(all_graphs)} graphs in {enc_t:.1f}s", flush=True)

    results = {}
    if do_clf:
        clf_df = pd.DataFrame(clf_rows)
        clf_metrics = ["accuracy", "f1_macro"]
        clf_summary = _summarise(clf_df, clf_metrics)
        clf_benefit = _variance_benefit(clf_df, ["cv_seed", "fold"], clf_metrics)
        clf_df.to_csv(output_dir / "classification_grid_folds.csv", index=False)
        clf_summary.to_csv(output_dir / "classification_grid_summary.csv", index=False)
        clf_benefit.to_csv(output_dir / "classification_variance_benefit.csv", index=False)
        _save_pivots(clf_summary, clf_benefit, clf_metrics, "classification", output_dir)
        results["classification"] = (clf_summary, clf_benefit,
                                     _best_per_method(clf_summary, "f1_macro"))

    if do_clu:
        clu_df = pd.DataFrame(clu_rows)
        clu_metrics = ["ari", "nmi", "v_measure"]
        clu_summary = _summarise(clu_df, clu_metrics)
        clu_benefit = _variance_benefit(clu_df, ["seed"], clu_metrics)
        clu_df.to_csv(output_dir / "clustering_grid_seeds.csv", index=False)
        clu_summary.to_csv(output_dir / "clustering_grid_summary.csv", index=False)
        clu_benefit.to_csv(output_dir / "clustering_variance_benefit.csv", index=False)
        _save_pivots(clu_summary, clu_benefit, clu_metrics, "clustering", output_dir)
        results["clustering"] = (clu_summary, clu_benefit,
                                 _best_per_method(clu_summary, "ari"))

    return results

def _print_task(name: str, summary: pd.DataFrame, benefit: pd.DataFrame,
                metric: str, best: Dict[str, Any]) -> None:
    print(f"\n{'='*72}\n{name}: {metric} over (N_bin, d)\n{'='*72}")
    for method in METHODS:
        sub = summary[summary.method == method]
        if sub.empty:
            continue
        print(f"\n  {method}")
        for _, r in sub.iterrows():
            print(f"    N_bin={int(r['num_bins']):3d} d={int(r['dimensions']):4d}  "
                  f"{metric}={r[f'{metric}_mean']:.3f} ± {r[f'{metric}_std']:.3f}")
    print(f"\n  Variance benefit ({PAIR_HI} - {PAIR_LO}), per cell:")
    for _, r in benefit.iterrows():
        p = r.get(f"p_{metric}", float("nan"))
        star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        print(f"    N_bin={int(r['num_bins']):3d} d={int(r['dimensions']):4d}  "
              f"Δ{metric}={r[f'delta_{metric}_mean']:+.3f}  p={p:.4f} {star}")
    for method, b in best.items():
        print(f"  best {method}: N_bin={b['num_bins']}, d={b['dimensions']} "
              f"({metric}={b[f'{metric}_mean']:.3f})")

def parse_args():
    p = argparse.ArgumentParser(
        description="Sketch-EWL vs Sketch-EWL_mu sensitivity over N_bin and d.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    p.add_argument("--brain-dataset", choices=["D1", "D2", "D3", "D4"], default=None,
                   help="Run the sweep on a brain classification dataset instead of "
                        "a --dataset directory. Loads dict graphs via the brain "
                        "loaders and evaluates classification (default task) with "
                        "RandomForest (default classifier), matching the brain "
                        "sketch experiment.")
    p.add_argument("--output-dir", type=str, default="results_sensitivity_sketch")
    p.add_argument("--graph-format", choices=["txt", "csr_memmap"], default="txt")
    p.add_argument("--task", choices=["classification", "clustering", "both"],
                   default=None,
                   help="Default: 'both' for --dataset, 'classification' for --brain-dataset.")

    # Classification CV
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--cv-seeds", type=str, default="0,1,2,3,4")
    p.add_argument("--classifier", choices=["linear_svm", "logistic", "rf"],
                   default=None,
                   help="Default: 'linear_svm' for --dataset, 'rf' for --brain-dataset.")
    # Clustering
    p.add_argument("--clustering-seeds", type=str, default="0,1,2,3,4")

    # Fixed WL depth (synthetic default T=3; the paper's brain sweep uses T=1)
    p.add_argument("--wl-iterations", type=int, default=3)

    # Grid candidates
    p.add_argument("--num-bin-candidates", type=str, default="2,4,8,16,32,64")
    p.add_argument("--dimension-candidates", type=str, default="8,16,32,64,128,256,512")

    # Sketch encoder
    p.add_argument("--seed", type=int, default=42,
                   help="Fixed hash seed for the (deterministic) count-sketch.")
    p.add_argument("--sketch-jobs", type=int, default=1,
                   help="Parallel processes for per-graph sketch encoding within a "
                        "serial sweep (-1 = all cores). Ignored when --cell-jobs > 1.")
    p.add_argument("--cell-jobs", type=int, default=1,
                   help="Parallel processes ACROSS grid cells / configurations "
                        "(-1 = all cores). Parallelizes both encoding AND the SVM "
                        "eval, so it usually beats --sketch-jobs. Use EITHER "
                        "--cell-jobs OR --sketch-jobs, not both. Trade-off: each "
                        "worker holds a copy of the graph set (more memory).")

    args = p.parse_args()
    args.cv_seeds = [int(x) for x in args.cv_seeds.split(",") if x.strip() != ""]
    args.clustering_seeds = [int(x) for x in args.clustering_seeds.split(",") if x.strip() != ""]
    args.num_bin_candidates = [int(x) for x in args.num_bin_candidates.split(",")]
    args.dimension_candidates = [int(x) for x in args.dimension_candidates.split(",")]
    # Resolve brain-vs-synthetic defaults.
    if args.task is None:
        args.task = "classification" if args.brain_dataset else "both"
    if args.classifier is None:
        args.classifier = "rf" if args.brain_dataset else "linear_svm"
    return args


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not _SCIPY:
        print("WARNING: scipy not available — Wilcoxon p-values will be NaN.", flush=True)

    if args.brain_dataset:
        # Brain graphs are already in memory as CSR; records is only used by
        # StratifiedGroupKFold.split for its length, so all_graphs doubles as it.
        all_graphs, y, groups = _load_brain(args.brain_dataset)
        records = all_graphs
        n_classes = int(len(np.unique(y)))
        print(f"Brain dataset: {args.brain_dataset}")
        print(f"  {len(all_graphs)} graphs, {n_classes} classes "
              f"(classifier={args.classifier})")
    else:
        dataset_dir = Path(args.dataset).resolve()
        records, y, groups, _, _ = load_dataset_index(
            dataset_dir, graph_format=args.graph_format, cache_dir=None)
        n_classes = int(len(np.unique(y)))
        print(f"Dataset: {dataset_dir}")
        print(f"  {len(records)} graphs, {n_classes} classes, {len(set(groups))} groups")
        # Load all graphs once (encoders re-run per cell, graphs reused).
        all_graphs = load_graph_batch(
            records, list(range(len(records))),
            build_cache_if_missing=True, txt_builder="direct")
        print(f"  Loaded {len(all_graphs)} graphs.", flush=True)

    print(f"  Task={args.task}  grid: N_bin={args.num_bin_candidates} "
          f"x d={args.dimension_candidates}  (T={args.wl_iterations})")

    results = run_grid(args, all_graphs, records, y, groups, n_classes, output_dir)

    best_out: Dict[str, Any] = {}
    if "classification" in results:
        summ, ben, best = results["classification"]
        _print_task("CLASSIFICATION", summ, ben, "f1_macro", best)
        best_out["classification"] = best
    if "clustering" in results:
        summ, ben, best = results["clustering"]
        _print_task("CLUSTERING", summ, ben, "ari", best)
        best_out["clustering"] = best

    with open(output_dir / "best.json", "w") as f:
        json.dump(best_out, f, indent=2)

    config = {
        "dataset": (f"brain:{args.brain_dataset}" if args.brain_dataset
                    else str(Path(args.dataset).resolve())),
        "methods": list(METHODS),
        "task": args.task,
        "wl_iterations": args.wl_iterations,
        "num_bin_candidates": args.num_bin_candidates,
        "dimension_candidates": args.dimension_candidates,
        "n_folds": args.n_folds,
        "cv_seeds": args.cv_seeds,
        "clustering_seeds": args.clustering_seeds,
        "classifier": args.classifier,
        "seed": args.seed,
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    main()
