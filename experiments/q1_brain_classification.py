#!/usr/bin/env python3
"""
Q1 — Supervised brain-network classification (paper Table 4).

Fully inductive protocol (fit on train fold, infer held-out): each method embeds
every graph with no class information, evaluated by 5-fold stratified CV repeated
10x (50 folds). Edge probabilities are read directly from the imaging — FC:
p=|Pearson r|; SC: p=gFA/max(gFA) — and edges with p<threshold (default 0.2)
are dropped; p=0 entries are never edges (threshold 0 keeps every p>0 edge).

Usage:
  python q1_brain_classification.py                       # paper defaults (RF-300)
  python q1_brain_classification.py --datasets D1 --n-repeats 2   # quick test
  python q1_brain_classification.py --methods Sketch-EWL Graph2Vec
  # Edge-threshold sweep (appendix Table 7); tau=0.2 is the default run above
  python q1_brain_classification.py --threshold 0.1 \
      --methods Graph2Vec Sketch-WL Sketch-EWL-mu Sketch-EWL
  # Leave-one-subject-out (LOSO) on D1 (26 subjects) and D2 (23 subjects)
  python q1_brain_classification.py --group-by-subject --datasets D1 \
      --n-splits 26 --n-repeats 1 --methods Sketch-WL Sketch-EWL-mu Sketch-EWL
  python q1_brain_classification.py --group-by-subject --datasets D2 \
      --n-splits 23 --n-repeats 1 --methods Sketch-WL Sketch-EWL-mu Sketch-EWL
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np
import networkx as nx
import pandas as pd
from scipy import stats as sp_stats
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, normalize, label_binarize
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, balanced_accuracy_score,
)
import torch

warnings.filterwarnings("ignore")

from common import DATA_DIR

from sketch_ewl.graph import to_csr_graph
from sketch_ewl.wl import make_bin_edges
from sketch_ewl.encoder import StaticESWLEncoder
from sketch_ewl.sketch_wl import SketchWL
from sketch_ewl.parallel import parallel_encode

from graph2vec import Graph2Vec  # deterministic-WL + Doc2Vec baseline
from gine import GINEEmbedder
from infograph import InfoGraphGINEEmbedder
from gine_moment import GINEMomentEmbedder
from infograph_moment import InfoGraphGINEMomentEmbedder
from pna import PNAEmbedder

# ── Hyperparameters (paper Sec. 4.1.3) ───────────────────────────────────────
# Doc2Vec width; the count-sketch dimension matches this for a fair pooler swap.
DOC2VEC_PARAMS = dict(dimensions=256, epochs=100, min_count=3)
# Doc2Vec learning rate for Graph2Vec on the brain corpora (Table 4).
GRAPH2VEC_LR = 0.02
# Expected-WL: brain operating point.
EWL_PARAMS = dict(wl_iterations=1, num_bins=32)

# Paper Table 4 method set.
WL_METHODS = ["Graph2Vec", "Sketch-WL", "Sketch-EWL-mu", "Sketch-EWL"]
GNN_METHODS = ["GINE", "GINE-moment", "InfoGraph", "IG-moment", "GINE-PNA"]
ALL_METHODS = WL_METHODS + GNN_METHODS

NX_METHODS = {"GINE", "InfoGraph", "GINE-PNA"}

SKETCH_EWL_CONFIGS = {"Sketch-EWL": True, "Sketch-EWL-mu": False}

def fc_matrix_to_graph(matrix: np.ndarray, threshold: float = 0.2) -> dict:
    """FC (Pearson correlation) matrix -> uncertain graph; prob=|r|, drop <thr."""
    N = matrix.shape[0]
    mat = (matrix + matrix.T) / 2.0
    np.fill_diagonal(mat, 0.0)
    probs = np.clip(np.abs(mat), 0.0, 1.0)
    rows, cols = np.triu_indices(N, k=1)
    edge_probs = probs[rows, cols]
    keep = (edge_probs >= threshold) & (edge_probs > 0)
    return {
        "n_nodes": int(N),
        "src": rows[keep].astype(np.int64),
        "dst": cols[keep].astype(np.int64),
        "prob": edge_probs[keep].astype(np.float64),
    }


def sc_matrix_to_graph(matrix: np.ndarray, threshold: float = 0.2) -> dict:
    "SC (non-negative weights) matrix -> uncertain graph; prob=w/max(w), drop <thr."
    N = matrix.shape[0]
    mat = (matrix + matrix.T) / 2.0
    np.fill_diagonal(mat, 0.0)
    mat_nn = np.maximum(mat, 0.0)
    mx = mat_nn.max()
    probs = np.clip(mat_nn / mx if mx > 0 else mat_nn, 0.0, 1.0)
    rows, cols = np.triu_indices(N, k=1)
    edge_probs = probs[rows, cols]
    keep = (edge_probs >= threshold) & (edge_probs > 0)
    return {
        "n_nodes": int(N),
        "src": rows[keep].astype(np.int64),
        "dst": cols[keep].astype(np.int64),
        "prob": edge_probs[keep].astype(np.float64),
    }


def load_d1(data_root: Path, threshold: float = 0.2) -> Tuple[list, np.ndarray]:
    "D1: propofol deep sedation. base (0) vs LOR (1)."
    d = data_root / "D1_propofol_sedation"
    graphs, labels = [], []
    for f in sorted(d.glob("*_FC.1D")):
        mat = np.loadtxt(f, delimiter=",")
        graphs.append(fc_matrix_to_graph(mat, threshold=threshold))
        labels.append(1 if "_LOR_" in f.name else 0)
    return graphs, np.array(labels)


def load_d2(data_root: Path, threshold: float = 0.2) -> Tuple[list, np.ndarray]:
    "D2: propofol general anesthesia. base (0) vs LOR (1)."
    d = data_root / "D2_propofol_anesthesia"
    graphs, labels = [], []
    for f in sorted(d.glob("*_FC.1D")):
        mat = np.loadtxt(f, delimiter=",")
        graphs.append(fc_matrix_to_graph(mat, threshold=threshold))
        labels.append(1 if "_LOR_" in f.name else 0)
    return graphs, np.array(labels)


def propofol_subject_ids(data_root: Path, folder: str) -> np.ndarray:
    """Subject id of each D1/D2 graph, in the same order as load_d1 / load_d2.

    Files are <subject>_{base,LOR}_FC.1D, so every subject contributes one awake
    and one LOR graph. Used only by --group-by-subject.
    """
    files = sorted((data_root / folder).glob("*_FC.1D"))
    return np.array([f.name.split("_")[0] for f in files])


def load_d3_d4(data_root: Path, threshold: float = 0.2) -> Tuple[list, np.ndarray, list, np.ndarray]:
    "D3: FC_correlation at 234 ROIs; D4: SC_gFA at 463 ROIs. ctrl (0) vs schz (1)."
    import h5py

    mat_path = data_root / "D3_D4_schizophrenia" / "27_SCHZ_CTRL_dataset.mat"
    PARCELLATIONS = [83, 129, 234, 463, 1015]
    GROUPS = ["ctrl", "schz"]

    with h5py.File(mat_path, "r") as f:
        root = f["SC_FC_Connectomes"]

        def _load(modality, parcellation):
            graphs, labels = [], []
            mod_grp = root[modality]
            for label, group in enumerate(GROUPS):
                ref_ds = mod_grp[group]
                flat_refs = ref_ds[:, 0] if ref_ds.ndim == 2 else ref_ds[()]
                arrays = [np.array(f[ref]) for ref in np.ravel(flat_refs)]
                parcel_to_arr = dict(zip(PARCELLATIONS, arrays))
                matrices_3d = parcel_to_arr[parcellation]
                for i in range(matrices_3d.shape[0]):
                    if modality.startswith("FC"):
                        g = fc_matrix_to_graph(matrices_3d[i], threshold=threshold)
                    else:
                        g = sc_matrix_to_graph(matrices_3d[i], threshold=threshold)
                    graphs.append(g)
                    labels.append(label)
            return graphs, np.array(labels)

        d3_graphs, d3_labels = _load("FC_correlation", 234)
        d4_graphs, d4_labels = _load("SC_gFA", 463)

    return d3_graphs, d3_labels, d4_graphs, d4_labels


def dicts_to_networkx(graphs: list) -> List[nx.Graph]:
    "Dict graphs -> NetworkX (for the edge-prob-only GNN baselines)."
    nx_graphs = []
    for g in graphs:
        G = nx.Graph()
        G.add_nodes_from(range(g["n_nodes"]))
        for s, d, p in zip(g["src"], g["dst"], g["prob"]):
            G.add_edge(int(s), int(d), prob=float(p))
        nx_graphs.append(G)
    return nx_graphs


def _to_binary(graphs):
    "Strip edge probabilities for the deterministic Graph2Vec baseline."
    return [{"n_nodes": g["n_nodes"], "src": g["src"], "dst": g["dst"]} for g in graphs]

CLASSIFIER_CHOICES = [
    "rf", "rbf_svm", "linear_svm", "poly_svm", "sigmoid_svm", "logreg", "gb", "knn",
]


def make_classifier(kind, random_state, *, svm_c=1.0, svm_gamma="scale",
                    rf_estimators=300, knn_k=5):
    """Build the downstream classifier. Every option supports predict_proba
    (needed for the AUC column)."""
    if kind == "rf":
        return RandomForestClassifier(n_estimators=rf_estimators,
                                      random_state=random_state)
    if kind == "rbf_svm":
        return SVC(kernel="rbf", C=svm_c, gamma=svm_gamma,
                   probability=True, random_state=random_state)
    if kind == "linear_svm":
        return SVC(kernel="linear", C=svm_c, probability=True,
                   random_state=random_state)
    if kind == "poly_svm":
        return SVC(kernel="poly", C=svm_c, gamma=svm_gamma,
                   probability=True, random_state=random_state)
    if kind == "sigmoid_svm":
        return SVC(kernel="sigmoid", C=svm_c, gamma=svm_gamma,
                   probability=True, random_state=random_state)
    if kind == "logreg":
        return LogisticRegression(C=svm_c, max_iter=5000, random_state=random_state)
    if kind == "gb":
        return GradientBoostingClassifier(random_state=random_state)
    if kind == "knn":
        return KNeighborsClassifier(n_neighbors=knn_k)
    raise ValueError(f"Unknown classifier: {kind}")

def _pick_gnn_device_and_batch(nx_graphs, batch_size=64):
    max_edges = max(G.number_of_edges() for G in nx_graphs)
    if not torch.cuda.is_available():
        return "cpu", batch_size
    safe_bs = max(1, 2_000_000 // max(max_edges, 1))
    bs = min(batch_size, safe_bs)
    if max_edges > 400_000:
        return "cpu", min(bs, 8)
    return "cuda", bs


def _make_ewl_factory(use_variance, seed, sketch_jobs, num_bins=None, dims=None):
    """num_bins / dims override the paper defaults (used by --sketch-config)."""
    wl = EWL_PARAMS["wl_iterations"]
    nb = num_bins if num_bins is not None else EWL_PARAMS["num_bins"]
    dims = dims if dims is not None else DOC2VEC_PARAMS["dimensions"]
    deg_mu, deg_unc, mass_mu, mass_unc = make_bin_edges(wl, nb, "log")

    def _make():
        return StaticESWLEncoder(
            wl_iterations=wl, num_bins=nb, use_variance=use_variance,
            degree_mu_edges=deg_mu, degree_unc_edges=deg_unc,
            mass_mu_edges=mass_mu, mass_unc_edges=mass_unc,
            dimensions=dims, hash_seed=seed, use_sparse=True)

    return _make


def embed_fold(method, train_graphs, test_graphs, train_nx, test_nx,
               workers, seed, gine_hidden, gine_layers, gine_epochs,
               sketch_jobs=1, sketch_kw=None):
    """Fit `method` on the training split; return (X_train, X_test).

    The count-sketch encoders are deterministic and training-free, so the same
    fixed map embeds train and test (fit == infer). The learned baselines fit on
    the training fold only and infer held-out graphs — no held-out graph
    influences any embedding.

    sketch_kw (optional, sketch methods only): num_bins / dims overrides and
    l2=True to L2-normalise each sketch before the scaler, as the paper-era
    runs (--l2-normalize in the old harness) did. None = paper defaults.
    """
    sketch_kw = sketch_kw or {}
    l2 = sketch_kw.get("l2", False)

    # ── Expected-WL count-sketch: Sketch-EWL / Sketch-EWL-mu ──
    if method in SKETCH_EWL_CONFIGS:
        make = _make_ewl_factory(SKETCH_EWL_CONFIGS[method], seed, sketch_jobs,
                                 sketch_kw.get("num_bins"), sketch_kw.get("dims"))
        X_train = parallel_encode(make, [to_csr_graph(g) for g in train_graphs],
                                  n_jobs=sketch_jobs)
        X_test = parallel_encode(make, [to_csr_graph(g) for g in test_graphs],
                                 n_jobs=sketch_jobs)
        if l2:
            X_train, X_test = normalize(X_train, norm="l2"), normalize(X_test, norm="l2")
        return X_train, X_test

    # ── Deterministic-WL count-sketch: Sketch-WL ──
    if method == "Sketch-WL":
        wl = EWL_PARAMS["wl_iterations"]
        dims = sketch_kw.get("dims") or DOC2VEC_PARAMS["dimensions"]

        def _make_sketch_wl():
            return SketchWL(wl_iterations=wl, dimensions=dims, hash_seed=seed)

        X_train = parallel_encode(_make_sketch_wl, [to_csr_graph(g) for g in train_graphs],
                                  n_jobs=sketch_jobs)
        X_test = parallel_encode(_make_sketch_wl, [to_csr_graph(g) for g in test_graphs],
                                 n_jobs=sketch_jobs)
        if l2:
            X_train, X_test = normalize(X_train, norm="l2"), normalize(X_test, norm="l2")
        return X_train, X_test

    # ── Graph2Vec (Doc2Vec on deterministic-WL tokens; probability-blind) ──
    if method == "Graph2Vec":
        model = Graph2Vec(
            wl_iterations=EWL_PARAMS["wl_iterations"],
            **DOC2VEC_PARAMS, learning_rate=GRAPH2VEC_LR,
            workers=workers, seed=seed, show_progress=False)
        model.fit(_to_binary(train_graphs))
        return model.get_embedding(), model.infer(_to_binary(test_graphs))

    # ── GNN baselines consuming edge probability only ──
    if method in ("GINE", "InfoGraph"):
        device, bs = _pick_gnn_device_and_batch(train_nx)
        for attempt_device in (device, "cpu"):
            try:
                if method == "GINE":
                    emb = GINEEmbedder(
                        hidden_dim=gine_hidden, num_layers=gine_layers,
                        num_edge_features=1, epochs=gine_epochs,
                        lr=0.001, batch_size=bs, device=attempt_device, seed=seed)
                else:
                    emb = InfoGraphGINEEmbedder(
                        hidden_dim=gine_hidden, num_gc_layers=gine_layers,
                        epochs=gine_epochs, lr=0.001, batch_size=bs,
                        measure="JSD", temperature=0.1,
                        device=attempt_device, seed=seed)
                emb.fit(train_nx)
                return emb.get_embedding(), emb.infer(test_nx)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                continue
        raise RuntimeError(f"{method}: exhausted device fallbacks")

    if method == "GINE-PNA":
        # Multi-aggregator GNN fed both p and the edge-existence variance p(1-p)
        # (num_edge_features=2) — the most favourable continuous baseline.
        device, bs = _pick_gnn_device_and_batch(train_nx)
        for attempt_device in (device, "cpu"):
            try:
                emb = PNAEmbedder(
                    hidden_dim=gine_hidden, num_layers=gine_layers,
                    num_edge_features=2, epochs=gine_epochs,
                    lr=0.001, batch_size=bs, device=attempt_device, seed=seed)
                emb.fit(train_nx)
                return emb.get_embedding(), emb.infer(test_nx)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                continue
        raise RuntimeError("GINE-PNA: exhausted device fallbacks")

    if method in ("GINE-moment", "IG-moment"):
        device, bs = _pick_gnn_device_and_batch(train_nx)
        train_csr = [to_csr_graph(g) for g in train_graphs]
        test_csr = [to_csr_graph(g) for g in test_graphs]
        for attempt_device in (device, "cpu"):
            try:
                if method == "GINE-moment":
                    emb = GINEMomentEmbedder(
                        hidden_dim=gine_hidden, num_layers=gine_layers,
                        epochs=gine_epochs, lr=0.001, batch_size=bs,
                        device=attempt_device, seed=seed)
                else:
                    emb = InfoGraphGINEMomentEmbedder(
                        hidden_dim=gine_hidden, num_gc_layers=gine_layers,
                        epochs=gine_epochs, lr=0.001, batch_size=bs,
                        measure="JSD", temperature=0.1,
                        device=attempt_device, seed=seed)
                emb.fit(train_csr)
                return emb.get_embedding(), emb.infer(test_csr)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                continue
        raise RuntimeError(f"{method}: exhausted device fallbacks")

    raise ValueError(f"Unknown method: {method}")

def wilcoxon_test(a, b):
    diff = a - b
    if np.all(diff == 0):
        return 0.0, 1.0
    try:
        stat, p = sp_stats.wilcoxon(a, b, alternative="two-sided")
    except ValueError:
        stat, p = 0.0, 1.0
    return float(stat), float(p)


def _subject_grouped_splits(labels, groups, n_splits, n_repeats, base_seed):
    """Subject-level analogue of RepeatedStratifiedKFold: one StratifiedGroupKFold
    per repeat (seed base_seed + r), so a subject's graphs never straddle
    train/test. Same n_splits x n_repeats fold count as the paper protocol."""
    X = np.zeros(len(labels))
    for r in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                    random_state=base_seed + r)
        for train_idx, test_idx in sgkf.split(X, labels, groups):
            assert not set(groups[train_idx]) & set(groups[test_idx])
            yield train_idx, test_idx


def evaluate_inductive_cv(methods, graphs, nx_graphs, labels, n_classes,
                          classifier_kind, classifier_kw,
                          n_splits=5, n_repeats=10, base_seed=42,
                          workers=4, gine_hidden=64, gine_layers=4,
                          gine_epochs=100, sketch_jobs=1, groups=None, sketch_kw=None):
    """Embed inside each fold (fit on train, infer on test), then classify.

    groups=None is the paper protocol; passing subject ids splits by subject."""
    if groups is None:
        rskf = RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=base_seed)
        splits = rskf.split(np.zeros(len(labels)), labels)
    else:
        splits = _subject_grouped_splits(labels, groups, n_splits, n_repeats, base_seed)

    rows = []
    n_folds_total = n_splits * n_repeats
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_graphs = [graphs[i] for i in train_idx]
        test_graphs = [graphs[i] for i in test_idx]
        train_nx = [nx_graphs[i] for i in train_idx]
        test_nx = [nx_graphs[i] for i in test_idx]
        y_tr, y_te = labels[train_idx], labels[test_idx]

        for method in methods:
            X_train, X_test = embed_fold(
                method, train_graphs, test_graphs, train_nx, test_nx,
                workers, base_seed, gine_hidden, gine_layers, gine_epochs,
                sketch_jobs=sketch_jobs, sketch_kw=sketch_kw)

            scaler = StandardScaler().fit(X_train)
            X_tr = scaler.transform(X_train)
            X_te = scaler.transform(X_test)

            clf = make_classifier(classifier_kind, base_seed, **classifier_kw)
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_te)
            y_proba = clf.predict_proba(X_te)

            acc = accuracy_score(y_te, y_pred)
            bal = balanced_accuracy_score(y_te, y_pred)
            f1 = f1_score(y_te, y_pred, average="macro", zero_division=0)
            try:
                auc = (roc_auc_score(y_te, y_proba[:, 1]) if n_classes == 2
                       else roc_auc_score(
                           label_binarize(y_te, classes=list(range(n_classes))),
                           y_proba, multi_class="ovr", average="macro"))
            except Exception:
                auc = float("nan")

            rows.append({
                "method": method,
                "repeat": fold_idx // n_splits,
                "fold": fold_idx % n_splits,
                "accuracy": acc, "balanced_accuracy": bal,
                "macro_f1": f1, "auc": auc,
            })

        print(f"    fold {fold_idx + 1}/{n_folds_total} done "
              f"(train={len(train_idx)}, test={len(test_idx)})", flush=True)

    return pd.DataFrame(rows)

def _sketch_kw_for(ds_name, sketch_config, l2_normalize):
    """Sketch overrides for one dataset; None when nothing is overridden."""
    kw = {}
    if ds_name in sketch_config:
        kw["num_bins"], kw["dims"] = sketch_config[ds_name]
    if l2_normalize:
        kw["l2"] = True
    return kw or None


def _parse_sketch_config(items):
    """['D2=64:512', ...] -> {'D2': (64, 512), ...}"""
    out = {}
    for item in items or []:
        ds, nb_d = item.split("=")
        nb, d = nb_d.split(":")
        out[ds] = (int(nb), int(d))
    return out


def main(output_dir="results/q1_brain_classification", seed=42, n_splits=5,
         n_repeats=10, workers=4, gine_hidden=64, gine_layers=4, gine_epochs=100,
         methods=None, which_datasets=None, classifier="rf", classifier_kw=None,
         sketch_jobs=1, threshold=0.2, group_by_subject=False,
         l2_normalize=False, sketch_config=None):
    methods = methods or ALL_METHODS
    classifier_kw = classifier_kw or {}
    data_root = DATA_DIR / "brain" / "data"
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Q1 Brain Network Classification — inductive (paper Table 4)")
    print("=" * 70)
    print(f"Protocol: fit on train fold, infer held-out, {n_repeats}x{n_splits}-fold CV")
    print(f"Methods: {methods}")
    print(f"EWL params: {EWL_PARAMS}, Doc2Vec params: {DOC2VEC_PARAMS}")
    print(f"Downstream classifier: {classifier} {classifier_kw}")
    print(f"Edge-probability threshold: keep p >= {threshold} (and p > 0)")
    # Optional sketch overrides (WL-sketch methods only): per-dataset
    # (num_bins, dims) from --sketch-config, and --l2-normalize.
    sketch_config = sketch_config or {}
    if l2_normalize or sketch_config:
        print(f"Sketch overrides: l2_normalize={l2_normalize}, per-dataset "
              f"(num_bins, dims)={sketch_config or 'defaults'}")

    print("\nLoading datasets ...")
    d1_graphs, d1_labels = load_d1(data_root, threshold)
    d2_graphs, d2_labels = load_d2(data_root, threshold)
    d3_graphs, d3_labels, d4_graphs, d4_labels = load_d3_d4(data_root, threshold)
    datasets = {
        "D1": (d1_graphs, d1_labels),
        "D2": (d2_graphs, d2_labels),
        "D3": (d3_graphs, d3_labels),
        "D4": (d4_graphs, d4_labels),
    }
    if which_datasets:
        datasets = {k: v for k, v in datasets.items() if k in set(which_datasets)}

    # --group-by-subject: D1/D2 hold an awake + LOR scan per subject. D3/D4 have
    # one graph per subject, so they keep the paper protocol either way.
    subject_groups = {}
    if group_by_subject:
        subject_groups = {
            "D1": propofol_subject_ids(data_root, "D1_propofol_sedation"),
            "D2": propofol_subject_ids(data_root, "D2_propofol_anesthesia"),
        }
        for name, s in subject_groups.items():
            print(f"  {name}: splitting by subject ({len(set(s.tolist()))} subjects)")
    for name, (g, l) in datasets.items():
        n_edges = [len(x["src"]) for x in g]
        print(f"  {name}: {len(g)} graphs, {g[0]['n_nodes']} nodes, "
              f"edges={np.mean(n_edges):.0f} avg, classes={len(set(l.tolist()))}")

    all_summary, all_folds, all_sig = [], [], []

    for ds_name, (graphs, labels) in datasets.items():
        n_classes = len(set(labels.tolist()))
        nx_graphs = dicts_to_networkx(graphs)

        print(f"\n{'─'*60}\n  {ds_name}  (inductive)\n{'─'*60}")
        t0 = time.time()
        df = evaluate_inductive_cv(
            methods, graphs, nx_graphs, labels, n_classes,
            classifier, classifier_kw,
            n_splits, n_repeats, seed,
            workers, gine_hidden, gine_layers, gine_epochs, sketch_jobs,
            groups=subject_groups.get(ds_name),
            sketch_kw=_sketch_kw_for(ds_name, sketch_config, l2_normalize))
        df["dataset"] = ds_name
        all_folds.append(df)
        print(f"  [{ds_name}] embedded+evaluated in {time.time()-t0:.1f}s")

        print(f"\n  {'Method':<15} {'Accuracy':<18} {'AUC':<18}")
        per_method_acc = {}
        for mname in methods:
            sub = df[df["method"] == mname]
            per_method_acc[mname] = sub["accuracy"].values
            m, s = sub["accuracy"].mean(), sub["accuracy"].std()
            am, a_s = sub["auc"].mean(), sub["auc"].std()
            all_summary.append({
                "threshold": threshold, "dataset": ds_name, "method": mname,
                "accuracy_mean": round(m, 3), "accuracy_std": round(s, 3),
                "auc_mean": round(am, 3), "auc_std": round(a_s, 3)})
            print(f"  {mname:<15} {m:.3f} +/- {s:.3f}    {am:.3f} +/- {a_s:.3f}")

        # Significance anchored on Sketch-EWL (the paper's method).
        if "Sketch-EWL" in methods:
            ours = per_method_acc["Sketch-EWL"]
            for bl in methods:
                if bl == "Sketch-EWL":
                    continue
                stat, p = wilcoxon_test(ours, per_method_acc[bl])
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
                delta = ours.mean() - per_method_acc[bl].mean()
                print(f"    vs {bl:<15} delta={delta:+.3f}  p={p:.4f}  {sig}")
                all_sig.append({"dataset": ds_name, "baseline": bl,
                                "delta": round(delta, 4), "p": round(p, 6), "sig": sig})

    pd.DataFrame(all_summary).to_csv(out_path / "summary.csv", index=False)
    pd.concat(all_folds, ignore_index=True).to_csv(out_path / "fold_results.csv", index=False)
    pd.DataFrame(all_sig).to_csv(out_path / "significance.csv", index=False)
    with open(out_path / "summary.json", "w") as f:
        json.dump(all_summary, f, indent=2)

    print(f"\nResults saved to {out_path}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--output", default="results/q1_brain_classification")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--n-repeats", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gine-hidden", type=int, default=64)
    p.add_argument("--gine-layers", type=int, default=4)
    p.add_argument("--gine-epochs", type=int, default=100)
    p.add_argument("--methods", nargs="+", default=None, choices=ALL_METHODS,
                   help="Subset of methods (default: all nine paper methods).")
    p.add_argument("--datasets", nargs="+", default=None,
                   choices=["D1", "D2", "D3", "D4"],
                   help="Subset of brain datasets (default: all four).")
    p.add_argument("--sketch-jobs", type=int, default=1,
                   help="Parallel processes for the sketch encoders (-1 = all "
                        "cores). Order-preserving and identical to serial.")
    # Downstream classifier (applies to ALL methods in a run — fair head-to-head).
    p.add_argument("--classifier", default="rf", choices=CLASSIFIER_CHOICES,
                   help="Downstream classifier. Paper Table 4 uses 'rf' (random "
                        "forest, 300 trees) — the default here.")
    p.add_argument("--svm-c", type=float, default=1.0,
                   help="C for SVM variants / logreg.")
    p.add_argument("--svm-gamma", default="scale",
                   help="gamma for rbf/poly/sigmoid SVM ('scale', 'auto', or float).")
    p.add_argument("--rf-estimators", type=int, default=300,
                   help="n_estimators for --classifier rf (paper: 300).")
    p.add_argument("--knn-k", type=int, default=5,
                   help="n_neighbors for --classifier knn.")
    p.add_argument("--threshold", type=float, default=0.2,
                   help="Drop edges with probability below this (paper: 0.2). "
                        "0 keeps every edge with p > 0.")
    p.add_argument("--group-by-subject", action="store_true",
                   help="Split D1/D2 CV folds by subject (StratifiedGroupKFold "
                        "per repeat). Off (default) = paper protocol. D3/D4 unaffected.")
    p.add_argument("--l2-normalize", action="store_true",
                   help="L2-normalise WL-sketch vectors (Sketch-WL/-EWL/-EWL-mu) "
                        "before the scaler, as the paper-era runs did. Off by default.")
    p.add_argument("--sketch-config", nargs="+", default=None, metavar="DS=NBIN:DIM",
                   help="Per-dataset (num_bins, sketch dim) for the WL-sketch "
                        "methods, e.g. D2=64:512 D4=16:512. Unlisted datasets keep "
                        "the defaults (32:256).")
    a = p.parse_args()

    try:
        svm_gamma = float(a.svm_gamma)
    except (TypeError, ValueError):
        svm_gamma = a.svm_gamma

    classifier_kw = dict(svm_c=a.svm_c, svm_gamma=svm_gamma,
                         rf_estimators=a.rf_estimators, knn_k=a.knn_k)

    main(a.output, a.seed, a.n_splits, a.n_repeats, a.workers,
         a.gine_hidden, a.gine_layers, a.gine_epochs, a.methods, a.datasets,
         a.classifier, classifier_kw, a.sketch_jobs, a.threshold,
         a.group_by_subject, a.l2_normalize, _parse_sketch_config(a.sketch_config))
