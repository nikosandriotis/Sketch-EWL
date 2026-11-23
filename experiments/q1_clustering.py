#!/usr/bin/env python3
"""
Q1 — Unsupervised clustering (paper Table 3).

Embeds every graph of a synthetic clustering benchmark (Unc_Patterns /
Struct_Prob), runs spherical K-Means (L2-normalise + K-Means, n_init=10) and
reports ARI / V-Measure / NMI / Silhouette over ``--n-seeds`` seeds.

Usage:
  python q1_clustering.py --dataset data/synthetic/unc_patterns_10K
  python q1_clustering.py --dataset <dir> --methods Sketch-EWL,Sketch-EWL-mu
  # 100K-node graphs: use --gine-batch-size 16 (paper Sec. 4.2.1)
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from common import (
    load_dataset_from_dir,
    spherical_kmeans,
    eval_clustering,
)

from sketch_ewl.wl import make_bin_edges
from sketch_ewl.encoder import StaticESWLEncoder
from sketch_ewl.sketch_wl import SketchWL
from sketch_ewl.parallel import parallel_encode

from graph2vec import Graph2Vec  # deterministic-WL + Doc2Vec baseline

try:
    from gine import GINEEmbedder
    GINE_AVAILABLE = True
except ImportError:
    GINE_AVAILABLE = False

try:
    from infograph import InfoGraphGINEEmbedder
    INFOGRAPH_AVAILABLE = True
except ImportError:
    INFOGRAPH_AVAILABLE = False

try:
    from gine_moment import GINEMomentEmbedder
    GINE_MOMENT_AVAILABLE = True
except ImportError:
    GINE_MOMENT_AVAILABLE = False

try:
    from infograph_moment import InfoGraphGINEMomentEmbedder
    INFOGRAPH_MOMENT_AVAILABLE = True
except ImportError:
    INFOGRAPH_MOMENT_AVAILABLE = False

try:
    from pna import PNAEmbedder
    PNA_AVAILABLE = True
except ImportError:
    PNA_AVAILABLE = False


# Paper method names.
WL_METHODS = ["Graph2Vec", "Sketch-WL", "Sketch-EWL-mu", "Sketch-EWL"]
GNN_METHODS = ["GINE", "GINE-moment", "InfoGraph", "IG-moment", "GINE-PNA"]
ALL_METHODS = WL_METHODS + GNN_METHODS

# Count-sketch on Expected-WL tokens: method name -> use_variance.
SKETCH_EWL_CONFIGS = {
    "Sketch-EWL":    True,
    "Sketch-EWL-mu": False,
}


def _cluster_and_pack(emb, n_classes, labels_true, seed, t0):
    "Spherical K-Means + metrics for the training-free sketch methods."
    train_time = time.time() - t0
    y_pred = spherical_kmeans(emb, n_classes, seed)
    metrics = eval_clustering(emb, labels_true, y_pred)
    # No PyG conversion for sketch methods: convert_time=0, total==train.
    return dict(train_time=train_time, convert_time=0.0,
                total_time=train_time, **metrics)


def run_method(method, csr_graphs, nx_graphs, n_classes, labels_true,
               seed=42, device="cpu", **kw):
    "Embed graphs with the given method, cluster, and return metrics."
    common = dict(
        wl_iterations=kw.get("wl_iterations", 3),
        dimensions=kw.get("dimensions", 128),
        min_count=kw.get("min_count", 2),
        epochs=kw.get("epochs", 100),
        workers=kw.get("workers", 4),
        seed=seed,
    )
    t0 = time.time()

    if method == "Sketch-WL":
        # Deterministic WL + count-sketch: the count-sketch analogue of
        # Graph2Vec (isolates the pooler from the WL front-end).
        wl = kw.get("wl_iterations", 3)
        dims = kw.get("dimensions", 128)
        def _make_sketch_wl():
            return SketchWL(wl_iterations=wl, dimensions=dims, hash_seed=seed)
        emb = parallel_encode(_make_sketch_wl, list(csr_graphs),
                              n_jobs=kw.get("sketch_jobs", 1))
        return _cluster_and_pack(emb, n_classes, labels_true, seed, t0)

    if method in SKETCH_EWL_CONFIGS:
        use_variance = SKETCH_EWL_CONFIGS[method]
        wl = kw.get("wl_iterations", 3)
        nb = kw.get("num_bins", 16)
        dims = kw.get("dimensions", 128)
        use_sparse = kw.get("use_sparse", True)
        deg_mu, deg_unc, mass_mu, mass_unc = make_bin_edges(wl, nb, "log")
        def _make_ewl():
            return StaticESWLEncoder(
                wl_iterations=wl,
                num_bins=nb,
                use_variance=use_variance,
                degree_mu_edges=deg_mu,
                degree_unc_edges=deg_unc,
                mass_mu_edges=mass_mu,
                mass_unc_edges=mass_unc,
                dimensions=dims,
                hash_seed=seed,
                use_sparse=use_sparse,
            )
        emb = parallel_encode(_make_ewl, list(csr_graphs),
                              n_jobs=kw.get("sketch_jobs", 1))
        return _cluster_and_pack(emb, n_classes, labels_true, seed, t0)

    if method == "Graph2Vec":
        m = Graph2Vec(show_progress=False, **common)
        m.fit(csr_graphs)
    elif method == "GINE":
        if not GINE_AVAILABLE:
            return None
        m = GINEEmbedder(
            hidden_dim=kw.get("gine_hidden", 32),
            num_layers=kw.get("gine_layers", 4),
            num_edge_features=1,
            epochs=kw.get("gine_epochs", 100),
            lr=kw.get("gine_lr", 0.001), batch_size=kw.get("gine_batch_size", 64),
            device=device, seed=seed)
        m.fit(csr_graphs)  
    elif method == "GINE-moment":
        if not GINE_MOMENT_AVAILABLE:
            return None
        m = GINEMomentEmbedder(
            hidden_dim=kw.get("gine_hidden", 32),
            num_layers=kw.get("gine_layers", 4),
            epochs=kw.get("gine_epochs", 100),
            lr=kw.get("gine_lr", 0.001), batch_size=kw.get("gine_batch_size", 64),
            device=device, seed=seed)
        m.fit(csr_graphs)
    elif method == "InfoGraph":
        if not INFOGRAPH_AVAILABLE:
            return None
        m = InfoGraphGINEEmbedder(
            hidden_dim=kw.get("gine_hidden", 32),
            num_gc_layers=kw.get("gine_layers", 4),
            epochs=kw.get("gine_epochs", 100),
            lr=kw.get("gine_lr", 0.001), batch_size=kw.get("gine_batch_size", 64),
            device=device, seed=seed,
            measure="JSD", temperature=kw.get("gine_temperature", 0.1))
        m.fit(csr_graphs)
    elif method == "IG-moment":
        if not INFOGRAPH_MOMENT_AVAILABLE:
            return None
        m = InfoGraphGINEMomentEmbedder(
            hidden_dim=kw.get("gine_hidden", 32),
            num_gc_layers=kw.get("gine_layers", 4),
            epochs=kw.get("gine_epochs", 100),
            lr=kw.get("gine_lr", 0.001), batch_size=kw.get("gine_batch_size", 64),
            device=device, seed=seed,
            measure="JSD", temperature=kw.get("gine_temperature", 0.1))
        m.fit(csr_graphs)
    elif method == "GINE-PNA":
        if not PNA_AVAILABLE:
            return None
        m = PNAEmbedder(
            hidden_dim=kw.get("gine_hidden", 64),
            num_layers=kw.get("gine_layers", 4),
            num_edge_features=2,
            epochs=kw.get("gine_epochs", 100),
            lr=kw.get("gine_lr", 0.001), batch_size=kw.get("pna_batch_size", 64),
            device=device, seed=seed)
        m.fit(csr_graphs)
    else:
        raise ValueError(f"Unknown method: {method}")

    emb = m.get_embedding()
    total_time = time.time() - t0

    convert_time = float(getattr(m, "convert_time_", 0.0))
    train_time = total_time - convert_time
    y_pred = spherical_kmeans(emb, n_classes, seed)
    metrics = eval_clustering(emb, labels_true, y_pred)
    return dict(train_time=train_time, convert_time=convert_time,
                total_time=total_time, **metrics)

def run_experiment(dataset_path, output_dir="./results/q1_clustering",
                   n_seeds=5, device="cpu", methods=None, **model_kw):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = methods or ALL_METHODS

    config = dict(dataset=dataset_path, n_seeds=n_seeds, device=device,
                  methods=methods, **model_kw)
    (output_dir / "experiment_config.json").write_text(json.dumps(config, indent=2))

    nx_graphs, csr_graphs, labels, metadata = load_dataset_from_dir(dataset_path)
    n_classes = metadata["n_classes"]

    rows = []
    for seed in range(n_seeds):
        print(f"\n--- Seed {seed+1}/{n_seeds} ---")
        for method in methods:
            print(f"  {method}...", end=" ", flush=True)
            try:
                result = run_method(
                    method, csr_graphs, nx_graphs, n_classes, labels,
                    seed=seed, device=device, **model_kw)
                if result is None:
                    print("skipped")
                    continue
                rows.append(dict(seed=seed, method=method, **result))
                print(f"ARI={result['ari']:.3f} V={result['v_measure']:.3f} "
                      f"(train={result['train_time']:.1f}s, "
                      f"total={result.get('total_time', result['train_time']):.1f}s)")
            except Exception as e:
                print(f"ERROR: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "clustering_results.csv", index=False)

    # summary
    print("\n" + "=" * 70)
    print("SUMMARY (mean ± std)")
    print("=" * 70)
    for method in methods:
        sub = df[df["method"] == method]
        if sub.empty:
            continue
        print(f"  {method:18s}: ARI={sub['ari'].mean():.3f}±{sub['ari'].std():.3f}  "
              f"V={sub['v_measure'].mean():.3f}±{sub['v_measure'].std():.3f}")

    print(f"\nResults saved to {output_dir}/")
    return df


def main():
    p = argparse.ArgumentParser(
        description="Q1 unsupervised clustering (paper Table 3).")
    p.add_argument("--dataset", required=True)
    p.add_argument("--output-dir", default="./results/q1_clustering")
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--wl-iterations", type=int, default=3)
    p.add_argument("--num-bins", type=int, default=16)
    p.add_argument("--dimensions", type=int, default=128)
    p.add_argument("--min-count", type=int, default=2)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--gine-epochs", type=int, default=100)
    p.add_argument("--gine-hidden", type=int, default=32)
    p.add_argument("--gine-layers", type=int, default=4)
    p.add_argument("--gine-temperature", type=float, default=0.1)
    p.add_argument("--gine-batch-size", type=int, default=64,
                   help="Graphs per GNN batch for GINE / InfoGraph. Lower it "
                        "for huge graphs (paper uses 16 at the 100K scale; the "
                        "default 64 batches 64x100K nodes and OOMs).")
    p.add_argument("--pna-batch-size", type=int, default=64)
    p.add_argument("--gine-lr", type=float, default=0.001,
                   help="Learning rate for all GNN baselines (default 0.001, as in "
                        "the paper). Table 3 reports the better of 0.001 and 0.004 "
                        "by ARI (200 epochs, 3 seeds).")
    p.add_argument("--methods", type=str, default=",".join(ALL_METHODS),
                   help="Comma-separated subset of: " + ", ".join(ALL_METHODS))
    p.add_argument("--use-sparse", action="store_true", default=True)
    p.add_argument("--sketch-jobs", type=int, default=1,
                   help="Parallel processes for the sketch encoders' per-graph "
                        "encoding (-1 = all cores). Order-preserving and "
                        "identical to serial; only wall-clock changes.")
    args = p.parse_args()

    run_experiment(
        dataset_path=args.dataset, output_dir=args.output_dir,
        n_seeds=args.n_seeds, device=args.device,
        methods=[m.strip() for m in args.methods.split(",")],
        workers=args.workers,
        wl_iterations=args.wl_iterations, num_bins=args.num_bins,
        dimensions=args.dimensions, min_count=args.min_count,
        epochs=args.epochs, gine_epochs=args.gine_epochs,
        gine_hidden=args.gine_hidden, gine_layers=args.gine_layers,
        gine_temperature=args.gine_temperature,
        gine_batch_size=args.gine_batch_size,
        pna_batch_size=args.pna_batch_size,
        gine_lr=args.gine_lr,
        use_sparse=args.use_sparse,
        sketch_jobs=args.sketch_jobs,
    )


if __name__ == "__main__":
    main()
