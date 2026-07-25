"""
Shared evaluation helpers used across all experiment scripts.

Centralises path setup, graph conversion, clustering metrics, and
supervised-classification fold evaluation so that experiment scripts
stay focused on their own logic.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # Sketch-EWL/
DATA_DIR = ROOT / "data"
EXPERIMENTS_DIR = Path(__file__).resolve().parent
BASELINES_DIR = ROOT / "baselines"

for _p in (ROOT, DATA_DIR, EXPERIMENTS_DIR, BASELINES_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import networkx as nx
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

from sketch_ewl import from_probabilistic_edgelist_file


def load_graph_from_txt(filepath) -> nx.Graph:
    "Load an uncertain graph from a ``src dst prob`` text file into NetworkX."
    G = nx.Graph()
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                u, v = int(parts[0]), int(parts[1])
                prob = float(parts[2]) if len(parts) >= 3 else 1.0
                G.add_edge(u, v, prob=prob)
    return G


class _LazyNxGraphs:
    "List-like wrapper that loads NetworkX graphs from text files on demand."

    def __init__(self, paths: List[Path]) -> None:
        self._paths = paths
        self._cache: Dict[int, nx.Graph] = {}

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        if idx not in self._cache:
            self._cache[idx] = load_graph_from_txt(self._paths[idx])
        return self._cache[idx]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def materialize(self) -> List[nx.Graph]:
        """Force-load all graphs into memory. Call once before GNN baselines."""
        print(f"  Loading {len(self)} NetworkX graphs for GNN baselines...")
        return [self[i] for i in range(len(self))]


def load_dataset_from_dir(graphs_dir):
    """Load a dataset of uncertain graphs from a directory.

    Supports two layouts:
    1. ``labels.txt`` index file (``rel_path  class_id  [class_name]``)
    2. ``class_*/`` subdirectories with ``.txt`` graph files

    Loads directly into CSR format (fast). NetworkX graphs are built
    lazily only when ``nx_graphs`` are actually iterated — callers that
    only need CSR pay no conversion cost.

    Returns ``(nx_graphs, csr_graphs, labels, metadata)``.
    ``nx_graphs`` is a list of NetworkX graphs (lazy-converted from CSR
    file paths on first access via indexing).
    """
    graphs_dir = Path(graphs_dir)
    csr_graphs, labels_list = [], []
    txt_paths: List[Path] = []
    class_names: Dict[int, str] = {}

    labels_file = graphs_dir / "labels.txt"
    if labels_file.exists():
        with open(labels_file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                rel_path, cid = parts[0], int(parts[1])
                cname = parts[2] if len(parts) > 2 else f"class_{cid}"
                fpath = graphs_dir / rel_path
                if not fpath.exists():
                    continue
                csr_graphs.append(from_probabilistic_edgelist_file(fpath))
                txt_paths.append(fpath)
                labels_list.append(cid)
                class_names[cid] = cname
                if len(csr_graphs) % 25 == 0:
                    print(f"  loaded {len(csr_graphs)} graphs ...", flush=True)
    else:
        cid = 0
        for class_dir in sorted(graphs_dir.glob("class_*")):
            if not class_dir.is_dir():
                continue
            cname = class_dir.name
            class_names[cid] = cname
            for gf in sorted(class_dir.glob("*.txt")):
                csr_graphs.append(from_probabilistic_edgelist_file(gf))
                txt_paths.append(gf)
                labels_list.append(cid)
                if len(csr_graphs) % 25 == 0:
                    print(f"  loaded {len(csr_graphs)} graphs ...", flush=True)
            cid += 1

    # NetworkX graphs are built lazily — only when actually indexed
    nx_graphs = _LazyNxGraphs(txt_paths)

    labels = np.array(labels_list)
    metadata = dict(
        n_graphs=len(csr_graphs),
        n_classes=len(set(labels_list)),
        class_names=class_names,
    )
    if (metadata['n_graphs'] % 100) != 0: print(f"Loaded {metadata['n_graphs']} graphs, {metadata['n_classes']} classes")
    for cid, cname in sorted(class_names.items()):
        print(f"  {cid}: {cname} ({(labels == cid).sum()} graphs)")
    return nx_graphs, csr_graphs, labels, metadata

def spherical_kmeans(X, n_clusters, seed=42):
    "L2-normalise then K-Means."
    X_norm = normalize(X, norm="l2", axis=1)
    return KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(X_norm)

def eval_clustering(X, y_true, y_pred):
    "Compute ARI, V-measure, NMI, and silhouette."
    return dict(
        ari=adjusted_rand_score(y_true, y_pred),
        v_measure=v_measure_score(y_true, y_pred),
        nmi=normalized_mutual_info_score(y_true, y_pred),
        silhouette=silhouette_score(X, y_pred) if len(set(y_pred)) > 1 else 0.0,
    )

def _method_slug(method_name: str) -> str:
    return method_name.strip().lower().replace(" ", "_")

def fold_embedding_path(
    output_dir: Path,
    method_name: str,
    cv_seed: int,
    fold_idx: int,
) -> Path:
    return (
        output_dir
        / "embeddings"
        / _method_slug(method_name)
        / f"seed_{cv_seed}_fold_{fold_idx + 1}.npz"
    )

def save_fold_embeddings(
    output_dir: Path,
    method_name: str,
    cv_seed: int,
    fold_idx: int,
    *,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups_train: np.ndarray,
    groups_test: np.ndarray,
) -> Path:
    target = fold_embedding_path(output_dir, method_name, cv_seed, fold_idx)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        method=np.array(method_name),
        cv_seed=np.int64(cv_seed),
        fold=np.int64(fold_idx),
        X_train=X_train,
        X_test=X_test,
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test),
        train_idx=np.asarray(train_idx, dtype=np.int64),
        test_idx=np.asarray(test_idx, dtype=np.int64),
        groups_train=np.asarray(groups_train),
        groups_test=np.asarray(groups_test),
    )
    return target

def evaluate_fold(X_train, X_test, y_train, y_test, classifier: str, n_classes: int):
    if classifier == "linear_svm":
        clf = make_pipeline(
            StandardScaler(),
            LinearSVC(C=1.0, max_iter=10000, random_state=42, dual="auto"),
        )
    elif classifier == "logistic":
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=42,
                multi_class="multinomial",
            ),
        )
    else:
        raise ValueError(f"Unknown classifier: {classifier}")

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    all_labels = list(range(n_classes))
    report = classification_report(
        y_test,
        y_pred,
        labels=all_labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=all_labels)
    return metrics, report, cm, all_labels
