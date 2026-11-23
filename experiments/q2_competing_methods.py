#!/usr/bin/env python3
"""
Q2 — comparison with alternative uncertain-graph strategies (paper Table 5).

Methods:
1. Sketch-WL         – deterministic WL tokens  -> count-sketch (probability-blind)
2. Sketch-EWL        – Expected-WL tokens        -> count-sketch (variance)
3. Sketch-Mean       – Expected-WL tokens        -> count-sketch (no variance) = Sketch-EWL_mu
4. Possible Worlds   – Sample k worlds, Graph2Vec/Doc2Vec each, average (PW_k)
5. PW-Sketch-WL      – Sample k worlds, Sketch-WL each, average (no Doc2Vec):
                       Monte-Carlo estimate of the sketched per-world WL histogram
6. URGE + mean/sum pool – URGE node embeddings aggregated by mean / sum

Evaluation:
- Supervised classification (StratifiedGroupKFold, linear SVM)
- Unsupervised clustering (spherical KMeans → ARI, V-measure, NMI, silhouette)
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")

from common import (
    ROOT, DATA_DIR, EXPERIMENTS_DIR,
    evaluate_fold,
    save_fold_embeddings,
)

from sketch_ewl import CSRGraph, from_edge_index
from csr_io import (
    load_dataset_index,
    load_graph_batch,
    CSRRecordGraphSource,
)

from sketch_ewl.wl import make_bin_edges
from sketch_ewl.encoder import StaticESWLEncoder
from sketch_ewl.sketch_wl import SketchWL
from sketch_ewl.parallel import parallel_encode

from graph2vec import Graph2Vec

# Q2 uses Unc_Patterns at 1K nodes (BA, m=2), 50 graphs/class, 5 classes,
# shipped in data/synthetic/unc_patterns_1K (see the README for its index/cache).
DEFAULT_DATASET = DATA_DIR / "synthetic" / "unc_patterns_1K"
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "competing_methods" / "results"
DEFAULT_URGE_DIR = ROOT / "third_party" / "URGE"

def _sample_possible_world(graph: CSRGraph, rng: np.random.RandomState) -> CSRGraph:
    "Sample one deterministic graph by flipping each edge with its probability."
    probs = None
    if graph.edge_attributes is not None:
        probs = graph.edge_attributes.get("prob")

    src_list = []
    dst_list = []

    for node in range(graph.n_nodes):
        start = int(graph.indptr[node])
        end = int(graph.indptr[node + 1])
        neighbors = graph.indices[start:end]

        if probs is not None:
            edge_probs = probs[start:end]
        else:
            edge_probs = np.ones(end - start)

        for local_idx, neighbor in enumerate(neighbors):
            neighbor = int(neighbor)
            if neighbor == node:
                # keep self-loops
                src_list.append(node)
                dst_list.append(node)
            elif neighbor > node:
                # only process upper triangle to avoid double-counting
                p = float(edge_probs[local_idx])
                if np.isnan(p):
                    p = 0.0
                if rng.random() < p:
                    src_list.append(node)
                    dst_list.append(neighbor)

    if not src_list:
        # empty graph – just self-loops
        return from_edge_index(
            n_nodes=graph.n_nodes,
            src=np.arange(graph.n_nodes, dtype=np.int64),
            dst=np.arange(graph.n_nodes, dtype=np.int64),
        )

    return from_edge_index(
        n_nodes=graph.n_nodes,
        src=np.asarray(src_list, dtype=np.int64),
        dst=np.asarray(dst_list, dtype=np.int64),
    )


def possible_worlds_embeddings(
    graphs: List[CSRGraph],
    *,
    n_worlds: int,
    wl_iterations: int,
    dimensions: int,
    min_count: int,
    epochs: int,
    workers: int,
    seed: int,
    show_progress: bool = False,
    progress_every: int = 25,
) -> np.ndarray:
    """
    For each graph, sample n_worlds deterministic worlds.
    Fit a single Graph2Vec on ALL worlds, then average per original graph.
    """
    rng = np.random.RandomState(seed)
    all_worlds = []
    world_to_graph = []

    t0 = time.time()
    for graph_idx, graph in enumerate(graphs):
        for w in range(n_worlds):
            world = _sample_possible_world(graph, rng)
            all_worlds.append(world)
            world_to_graph.append(graph_idx)
        if show_progress and (graph_idx + 1) % progress_every == 0:
            print(
                f"  [PW] sampled worlds for {graph_idx + 1}/{len(graphs)} graphs "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    if show_progress:
        print(
            f"  [PW] Total worlds: {len(all_worlds)}, fitting Graph2Vec...",
            flush=True,
        )

    model = Graph2Vec(
        wl_iterations=wl_iterations,
        dimensions=dimensions,
        min_count=min_count,
        epochs=epochs,
        workers=workers,
        seed=seed,
        show_progress=show_progress,
        progress_every=progress_every,
    )
    model.fit(all_worlds)
    world_embeddings = model.get_embedding()

    # Average per original graph
    n_graphs = len(graphs)
    graph_embeddings = np.zeros((n_graphs, dimensions), dtype=np.float64)
    world_to_graph_arr = np.asarray(world_to_graph, dtype=np.int64)
    for g_idx in range(n_graphs):
        mask = world_to_graph_arr == g_idx
        graph_embeddings[g_idx] = world_embeddings[mask].mean(axis=0)

    return graph_embeddings


def possible_worlds_infer(
    model_worlds_embeddings: None,
    graphs: List[CSRGraph],
    *,
    fit_model: Graph2Vec,
    n_worlds: int,
    dimensions: int,
    seed: int,
    show_progress: bool = False,
    progress_every: int = 25,
) -> np.ndarray:
    "Infer embeddings for test graphs using a fitted Graph2Vec + possible worlds."
    rng = np.random.RandomState(seed + 999)
    n_graphs = len(graphs)
    graph_embeddings = np.zeros((n_graphs, dimensions), dtype=np.float64)

    t0 = time.time()
    for g_idx, graph in enumerate(graphs):
        world_embs = []
        for w in range(n_worlds):
            world = _sample_possible_world(graph, rng)
            doc = fit_model._document_from_graph(world)
            vec = fit_model.model.infer_vector(
                doc,
                alpha=fit_model.learning_rate,
                min_alpha=0.00001,
                epochs=fit_model.epochs,
            )
            world_embs.append(vec)
        graph_embeddings[g_idx] = np.mean(world_embs, axis=0)
        if show_progress and (g_idx + 1) % progress_every == 0:
            print(
                f"  [PW] inferred {g_idx + 1}/{n_graphs} graphs "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    return graph_embeddings


# ---------------------------------------------------------------------------
# Possible-Worlds + Sketch-WL (training-free sampling baseline)
# ---------------------------------------------------------------------------

def _upper_edges(graph: CSRGraph) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    "Non-loop edges (u < v) with their probabilities, read once from the CSR."
    rows = np.repeat(np.arange(graph.n_nodes, dtype=np.int64), np.diff(graph.indptr))
    cols = np.asarray(graph.indices, dtype=np.int64)
    mask = cols > rows
    probs = None
    if graph.edge_attributes is not None:
        probs = graph.edge_attributes.get("prob")
    if probs is None:
        p = np.ones(int(mask.sum()), dtype=np.float64)
    else:
        p = np.nan_to_num(np.asarray(probs, dtype=np.float64)[mask], nan=0.0)
    return rows[mask], cols[mask], p


class PossibleWorldsSketchWL:
    """Average the Sketch-WL embedding over k sampled possible worlds.

    Unbiased Monte-Carlo estimate of S E_w[c_WL(G_w)], the count-sketch of the
    expected per-world WL token histogram. It uses the same deterministic WL
    tokens and the same count-sketch as Sketch-WL, with no Doc2Vec, so it
    isolates sampling quality from Graph2Vec training effects.

    Worlds come from a per-graph RNG keyed on (sample_seed, graph id), so each
    embedding is independent of the split and of processing order: fit == infer.
    Sampling matches _sample_possible_world (independent Bernoulli per edge),
    vectorised over edges. encode_many takes (graph_id, graph) pairs.
    """

    def __init__(self, *, n_worlds: int, wl_iterations: int, dimensions: int,
                 hash_seed: int, sample_seed: int) -> None:
        self.n_worlds = int(n_worlds)
        self.sample_seed = int(sample_seed)
        self.sketch = SketchWL(
            wl_iterations=wl_iterations, dimensions=dimensions, hash_seed=hash_seed,
        )

    def encode_many(self, items: List[Tuple[int, CSRGraph]]) -> np.ndarray:
        out = np.zeros((len(items), self.sketch.dimensions), dtype=np.float64)
        for i, (gid, graph) in enumerate(items):
            rng = np.random.default_rng([self.sample_seed, int(gid)])
            src, dst, p = _upper_edges(graph)
            for _ in range(self.n_worlds):
                keep = rng.random(p.shape[0]) < p
                # from_edge_index symmetrises and re-adds one self-loop per node.
                world = from_edge_index(n_nodes=graph.n_nodes, src=src[keep], dst=dst[keep])
                out[i] += self.sketch.encode_many([world])[0]
            out[i] /= self.n_worlds
        return out


# Training-free and per-graph seeded, so the corpus is embedded once per k and
# reused by every CV fold and clustering seed. Value: (embeddings, seconds).
_PW_SKETCH_CACHE: Dict[int, Tuple[np.ndarray, float]] = {}


def _pw_sketch_embeddings(all_graphs: Sequence[CSRGraph], n_worlds: int, args,
                          output_dir: Path) -> Tuple[np.ndarray, float]:
    "Embed the whole corpus with PW-Sketch-WL (cached per k; saved as .npy)."
    if n_worlds not in _PW_SKETCH_CACHE:
        dims = args.sketch_dim if args.sketch_dim is not None else args.dimensions

        def _make():
            return PossibleWorldsSketchWL(
                n_worlds=n_worlds, wl_iterations=args.wl_iterations,
                dimensions=dims, hash_seed=args.seed, sample_seed=args.seed,
            )

        t0 = time.time()
        X = parallel_encode(_make, list(enumerate(all_graphs)), n_jobs=args.sketch_jobs)
        _PW_SKETCH_CACHE[n_worlds] = (X, time.time() - t0)

        emb_dir = output_dir / "pw_sketch_wl"
        emb_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_dir / f"k{n_worlds}.npy", X)
        print(f"    [PW-Sketch-WL-{n_worlds}] corpus embedded in "
              f"{_PW_SKETCH_CACHE[n_worlds][1]:.1f}s", flush=True)
    return _PW_SKETCH_CACHE[n_worlds]


# ---------------------------------------------------------------------------
# URGE helpers
# ---------------------------------------------------------------------------

def _export_graph_for_urge(graph: CSRGraph, output_path: Path) -> None:
    "Export CSR graph to URGE text format: src dst prob."
    probs = None
    if graph.edge_attributes is not None:
        probs = graph.edge_attributes.get("prob")

    with open(output_path, "w") as f:
        for node in range(graph.n_nodes):
            start = int(graph.indptr[node])
            end = int(graph.indptr[node + 1])
            for local_idx in range(start, end):
                neighbor = int(graph.indices[local_idx])
                if neighbor >= node:
                    p = float(probs[local_idx]) if probs is not None else 0.5
                    if np.isnan(p):
                        p = 0.0
                    f.write(f"{node} {neighbor} {p:.6f}\n")


def _urge_runnable(urge_dir: Path):
    """Return (ok, reason). Preflight: the ejs/urge binaries must both EXIST and
    actually EXECUTE. A missing shared library makes an ELF binary exit 127 from
    the dynamic loader before main() runs, so an existence check alone (which is
    what we used to do) wrongly reports URGE as available and then fires one
    doomed subprocess per graph per fold. We run each binary once with stdin
    closed and flag exit 127 / loader errors."""
    for name in ("ejs", "urge"):
        p = urge_dir / name
        if not p.exists():
            return False, f"{p} does not exist"
        try:
            res = subprocess.run(
                [str(p)], capture_output=True, timeout=20,
                stdin=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            return False, f"{p} is not executable"
        except PermissionError:
            return False, f"{p} is not executable (permission denied)"
        except subprocess.TimeoutExpired:
            # It ran long enough to block on input => it loaded fine.
            continue
        out = (res.stdout + res.stderr).decode("utf-8", "replace").lower()
        if res.returncode == 127 or "loading shared libraries" in out \
                or "cannot open shared object" in out:
            snippet = out.strip().splitlines()[-1][:200] if out.strip() else "missing shared library"
            return False, f"{p} fails to load (exit {res.returncode}): {snippet}"
    return True, "ok"


def _run_urge_for_graph(
    graph: CSRGraph,
    graph_dir: Path,
    *,
    urge_dir: Path,
    dim: int,
    timeout: int,
    threads: int = 16,
    samples: int = 100,
) -> Optional[np.ndarray]:
    "Run URGE pipeline on a single graph, return node embeddings or None."
    graph_dir.mkdir(parents=True, exist_ok=True)
    graph_file = graph_dir / "graph.txt"
    _export_graph_for_urge(graph, graph_file)

    ejs_file = graph_dir / "ejs.txt"
    try:
        subprocess.run(
            [str(urge_dir / "ejs"), "-input", str(graph_file), "-output", str(ejs_file)],
            check=True,
            capture_output=True,
            timeout=timeout,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        print(f"    WARNING: EJS generation failed: {e}", flush=True)
        return None

    embed_file = graph_dir / "embed.txt"
    try:
        subprocess.run(
            [
                str(urge_dir / "urge"),
                "-train", str(ejs_file),
                "-output", str(embed_file),
                "-binary", "0",
                "-size", str(dim),
                "-negative", "3",
                "-samples", str(samples),
                "-threads", str(threads),
                "-lambda", "0.001",
            ],
            check=True,
            capture_output=True,
            timeout=timeout,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        print(f"    WARNING: URGE failed: {e}", flush=True)
        return None

    node_embeddings = []
    with open(embed_file, "r") as f:
        first_line = True
        for line in f:
            if first_line:
                first_line = False
                continue
            parts = line.strip().split()
            if len(parts) > 1:
                emb = [float(x) for x in parts[1:]]
                node_embeddings.append(emb)

    if not node_embeddings:
        return None

    return np.array(node_embeddings)


def urge_node_embeddings(
    graphs: List[CSRGraph],
    *,
    urge_dir: Path,
    dim: int,
    timeout: int = 300,
    threads: int = 16,
    samples: int = 100,
    show_progress: bool = False,
    progress_every: int = 25,
) -> List[Optional[np.ndarray]]:
    """Run URGE on each graph, return list of per-graph node embedding matrices (or None)."""
    all_node_embeddings: List[Optional[np.ndarray]] = []

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="urge_") as tmpdir:
        for g_idx, graph in enumerate(graphs):
            graph_dir = Path(tmpdir) / f"graph_{g_idx:06d}"
            node_emb = _run_urge_for_graph(
                graph, graph_dir, urge_dir=urge_dir, dim=dim, timeout=timeout,
                threads=threads, samples=samples,
            )
            all_node_embeddings.append(node_emb)

            if show_progress and (g_idx + 1) % progress_every == 0:
                elapsed = time.time() - t0
                print(
                    f"  [URGE] {g_idx + 1}/{len(graphs)} graphs "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

    return all_node_embeddings


def aggregate_node_embeddings(
    node_embeddings_list: List[Optional[np.ndarray]],
    dim: int,
    aggregation: str,
) -> np.ndarray:
    """Aggregate per-graph node embeddings to graph-level vectors."""
    agg_fn = np.mean if aggregation == "mean" else np.sum
    result = []
    for node_emb in node_embeddings_list:
        if node_emb is not None:
            result.append(agg_fn(node_emb, axis=0))
        else:
            result.append(np.zeros(dim))
    return np.array(result)

def evaluate_clustering(
    X: np.ndarray, y_true: np.ndarray, n_clusters: int, seed: int = 42,
) -> Dict[str, float]:
    """Spherical KMeans clustering + standard metrics."""
    X_norm = normalize(X, norm="l2", axis=1)
    y_pred = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(X_norm)
    return {
        "ari": adjusted_rand_score(y_true, y_pred),
        "v_measure": v_measure_score(y_true, y_pred),
        "nmi": normalized_mutual_info_score(y_true, y_pred),
        "silhouette": silhouette_score(X_norm, y_pred) if len(set(y_pred)) > 1 else 0.0,
    }


def _load_dataset(args):
    dataset_dir = Path(args.dataset).resolve()
    cache_dir = None
    if args.graph_format == "csr_memmap":
        cache_dir = (
            Path(args.cache_dir).resolve()
            if args.cache_dir
            else dataset_dir / "_csr_memmap_cache"
        )

    records, y, groups, _, filtering_summary = load_dataset_index(
        dataset_dir,
        graph_format=args.graph_format,
        cache_dir=cache_dir,
    )
    n_classes = int(len(np.unique(y)))
    return dataset_dir, cache_dir, records, y, groups, n_classes, filtering_summary


def _std(series: pd.Series) -> float:
    return float(series.std(ddof=1)) if len(series) > 1 else 0.0


def _make_graph2vec(args) -> Graph2Vec:
    return Graph2Vec(
        wl_iterations=args.wl_iterations,
        dimensions=args.dimensions,
        min_count=args.min_count,
        epochs=args.epochs,
        workers=args.workers,
        seed=args.seed,
        show_progress=args.progress,
        progress_every=args.progress_every,
    )

SKETCH_ES_CONFIGS = {
    "Sketch-EWL":  True,    # Expected-WL tokens + variance
    "Sketch-Mean": False,   # Expected-WL tokens, mean only (no variance)
}
ALL_SKETCH_METHODS = ["Sketch-WL", "Sketch-EWL", "Sketch-Mean"]


def _method_enabled(name: str, methods: Sequence[str]) -> bool:
    """Case-insensitive membership test for the --methods selector."""
    lname = name.lower()
    return any(m.lower() == lname for m in methods)


def _encode_sketch(name: str, graphs: Sequence[CSRGraph], args, seed: int) -> np.ndarray:
    """Encode CSR graphs with a deterministic count-sketch pooler.

    Training-free: the same fixed hash map applies to any graph set, so calling
    this on a train split and then a test split is inductive with no leakage
    (fit == infer). Graphs are already CSR here, so no conversion is needed.
    """
    dims = args.sketch_dim if args.sketch_dim is not None else args.dimensions
    nb = args.sketch_num_bins if args.sketch_num_bins is not None else args.num_bins

    if name == "Sketch-WL":
        # Deterministic WL + count-sketch: the count-sketch analogue of Graph2Vec
        # (probability-blind pooler; isolates the pooler from the WL front-end).
        # No degree/mass bins here — only the sketch width applies.
        def _make():
            return SketchWL(
                wl_iterations=args.wl_iterations,
                dimensions=dims,
                hash_seed=seed,
            )
        return parallel_encode(_make, list(graphs), n_jobs=args.sketch_jobs)

    use_variance = SKETCH_ES_CONFIGS[name]
    wl = args.wl_iterations
    deg_mu, deg_unc, mass_mu, mass_unc = make_bin_edges(wl, nb, "log")

    def _make():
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
            use_sparse=True,
        )
    return parallel_encode(_make, list(graphs), n_jobs=args.sketch_jobs)


def run_classification(args, records, y, groups, n_classes, all_graphs,
                       urge_dir, urge_available, output_dir):
    "Classification via StratifiedGroupKFold CV — no clustering here."

    clf_dir = output_dir / "classification"
    clf_dir.mkdir(parents=True, exist_ok=True)

    all_fold_results: List[Dict[str, Any]] = []
    fold_membership: List[Dict[str, Any]] = []

    print("\n" + "#" * 70)
    print("# PHASE 1: SUPERVISED CLASSIFICATION")
    print("#" * 70)
    print(f"CV: {args.n_folds}-fold StratifiedGroupKFold x {len(args.cv_seeds)} seeds")
    print(f"Classifier: {args.classifier}")

    for cv_seed in args.cv_seeds:
        print(f"\n{'=' * 70}")
        print(f"CV Seed {cv_seed}")
        print(f"{'=' * 70}")

        splitter = StratifiedGroupKFold(
            n_splits=args.n_folds, shuffle=True, random_state=cv_seed,
        )

        for fold_idx, (train_idx, test_idx) in enumerate(
            splitter.split(records, y, groups)
        ):
            print(f"\n  Fold {fold_idx + 1}/{args.n_folds}")
            groups_train = groups[train_idx]
            groups_test = groups[test_idx]
            print(f"    Train: {len(train_idx)}, Test: {len(test_idx)}")
            overlap = set(groups_train) & set(groups_test)
            if overlap:
                print(f"    WARNING: Group overlap: {sorted(overlap)}")

            for gid in sorted(set(groups_train)):
                fold_membership.append({"cv_seed": cv_seed, "fold": fold_idx, "split": "train", "group_id": gid})
            for gid in sorted(set(groups_test)):
                fold_membership.append({"cv_seed": cv_seed, "fold": fold_idx, "split": "test", "group_id": gid})

            y_train = y[train_idx]
            y_test = y[test_idx]

            train_graphs = load_graph_batch(
                records, train_idx,
                build_cache_if_missing=args.build_cache_if_missing,
                txt_builder=args.txt_builder, mmap_mode=args.mmap_mode,
            )
            test_graphs = load_graph_batch(
                records, test_idx,
                build_cache_if_missing=args.build_cache_if_missing,
                txt_builder=args.txt_builder, mmap_mode=args.mmap_mode,
            )

            # --- Sketch poolers (deterministic count-sketch; training-free) ---
            for sk_name in ALL_SKETCH_METHODS:
                if not _method_enabled(sk_name, args.methods):
                    continue
                print(f"\n    Running {sk_name}...", flush=True)
                try:
                    t0 = time.time()
                    X_train = _encode_sketch(sk_name, train_graphs, args, cv_seed)
                    X_test = _encode_sketch(sk_name, test_graphs, args, cv_seed)
                    embed_time = time.time() - t0

                    t0 = time.time()
                    metrics, _, _, _ = evaluate_fold(X_train, X_test, y_train, y_test, args.classifier, n_classes)
                    clf_time = time.time() - t0

                    all_fold_results.append({
                        "cv_seed": cv_seed, "fold": fold_idx, "method": sk_name,
                        **metrics, "embedding_time_s": embed_time, "classifier_time_s": clf_time,
                    })
                    print(f"      Acc={metrics['accuracy']:.3f}, F1={metrics['f1_macro']:.3f}, Time={embed_time + clf_time:.1f}s")
                except Exception as e:
                    print(f"      FAILED: {e}", flush=True)
                finally:
                    gc.collect()

            # --- PW-Sketch-WL (training-free; corpus embedded once per k) ---
            # embedding_time_s is the whole-corpus time, i.e. the same train+test
            # coverage as the Sketch-* rows above.
            if _method_enabled("PW-Sketch-WL", args.methods):
                for n_worlds in args.n_worlds_list:
                    pw_method = f"PW-Sketch-WL-{n_worlds}"
                    print(f"\n    Running {pw_method}...", flush=True)
                    try:
                        X_all, embed_time = _pw_sketch_embeddings(
                            all_graphs, n_worlds, args, output_dir)

                        t0 = time.time()
                        metrics, _, _, _ = evaluate_fold(
                            X_all[train_idx], X_all[test_idx],
                            y_train, y_test, args.classifier, n_classes)
                        clf_time = time.time() - t0

                        all_fold_results.append({
                            "cv_seed": cv_seed, "fold": fold_idx, "method": pw_method,
                            **metrics, "embedding_time_s": embed_time, "classifier_time_s": clf_time,
                        })
                        print(f"      Acc={metrics['accuracy']:.3f}, F1={metrics['f1_macro']:.3f}, "
                              f"EmbedTime(corpus)={embed_time:.1f}s")
                    except Exception as e:
                        print(f"      FAILED: {e}", flush=True)

            # --- Possible Worlds ---
            for n_worlds in args.n_worlds_list:
                if not _method_enabled("Possible-Worlds", args.methods):
                    continue
                pw_method = f"Possible-Worlds-{n_worlds}"
                print(f"\n    Running {pw_method}...", flush=True)
                pw_model = None
                try:
                    t0 = time.time()

                    # Fit on train worlds
                    rng = np.random.RandomState(args.seed)
                    all_worlds = []
                    world_to_graph = []
                    for g_idx, graph in enumerate(train_graphs):
                        for _ in range(n_worlds):
                            all_worlds.append(_sample_possible_world(graph, rng))
                            world_to_graph.append(g_idx)
                        if args.progress and (g_idx + 1) % args.progress_every == 0:
                            print(f"      [PW-{n_worlds}] sampled train: {g_idx + 1}/{len(train_graphs)}", flush=True)

                    print(f"      [PW-{n_worlds}] Fitting Graph2Vec on {len(all_worlds)} worlds...", flush=True)
                    pw_model = _make_graph2vec(args)
                    pw_model.fit(all_worlds)
                    world_embs = pw_model.get_embedding()

                    # Average per train graph
                    wtg = np.asarray(world_to_graph, dtype=np.int64)
                    X_train = np.zeros((len(train_graphs), args.dimensions), dtype=np.float64)
                    for g_idx in range(len(train_graphs)):
                        X_train[g_idx] = world_embs[wtg == g_idx].mean(axis=0)
                    del all_worlds, world_embs, world_to_graph, wtg
                    gc.collect()

                    # Infer test worlds
                    rng_test = np.random.RandomState(args.seed + 999)
                    X_test = np.zeros((len(test_graphs), args.dimensions), dtype=np.float64)
                    for g_idx, graph in enumerate(test_graphs):
                        w_embs = []
                        for _ in range(n_worlds):
                            world = _sample_possible_world(graph, rng_test)
                            doc = pw_model._document_from_graph(world)
                            vec = pw_model.model.infer_vector(
                                doc, alpha=pw_model.learning_rate,
                                min_alpha=0.00001, epochs=pw_model.epochs,
                            )
                            w_embs.append(vec)
                        X_test[g_idx] = np.mean(w_embs, axis=0)
                        if args.progress and (g_idx + 1) % args.progress_every == 0:
                            print(f"      [PW-{n_worlds}] inferred {g_idx + 1}/{len(test_graphs)} test graphs", flush=True)

                    embed_time = time.time() - t0

                    t0 = time.time()
                    metrics, _, _, _ = evaluate_fold(X_train, X_test, y_train, y_test, args.classifier, n_classes)
                    clf_time = time.time() - t0

                    all_fold_results.append({
                        "cv_seed": cv_seed, "fold": fold_idx, "method": pw_method,
                        **metrics, "embedding_time_s": embed_time, "classifier_time_s": clf_time,
                    })
                    print(f"      Acc={metrics['accuracy']:.3f}, F1={metrics['f1_macro']:.3f}, Time={embed_time + clf_time:.1f}s")
                except Exception as e:
                    print(f"      FAILED: {e}", flush=True)
                finally:
                    if pw_model is not None:
                        del pw_model
                    gc.collect()

            # --- URGE ---
            if urge_available and _method_enabled("URGE", args.methods):
                print("\n    Running URGE (node embeddings)...", flush=True)
                try:
                    t0 = time.time()
                    train_node_embs = urge_node_embeddings(
                        train_graphs, urge_dir=urge_dir, dim=args.dimensions,
                        timeout=args.urge_timeout, threads=args.urge_threads,
                        samples=args.urge_samples, show_progress=args.progress,
                        progress_every=args.progress_every,
                    )
                    test_node_embs = urge_node_embeddings(
                        test_graphs, urge_dir=urge_dir, dim=args.dimensions,
                        timeout=args.urge_timeout, threads=args.urge_threads,
                        samples=args.urge_samples, show_progress=args.progress,
                        progress_every=args.progress_every,
                    )
                    embed_time = time.time() - t0

                    for aggregation in ["mean", "sum"]:
                        method_name = f"URGE-{aggregation}"
                        X_train = aggregate_node_embeddings(train_node_embs, args.dimensions, aggregation)
                        X_test = aggregate_node_embeddings(test_node_embs, args.dimensions, aggregation)

                        t0 = time.time()
                        metrics, _, _, _ = evaluate_fold(X_train, X_test, y_train, y_test, args.classifier, n_classes)
                        clf_time = time.time() - t0

                        all_fold_results.append({
                            "cv_seed": cv_seed, "fold": fold_idx, "method": method_name,
                            **metrics, "embedding_time_s": embed_time, "classifier_time_s": clf_time,
                        })
                        print(f"      {method_name}: Acc={metrics['accuracy']:.3f}, F1={metrics['f1_macro']:.3f}")

                    del train_node_embs, test_node_embs
                except Exception as e:
                    print(f"      FAILED: {e}", flush=True)
                finally:
                    gc.collect()

            del train_graphs, test_graphs
            gc.collect()

    # Save classification results
    clf_df = pd.DataFrame(all_fold_results)
    clf_df.to_csv(clf_dir / "fold_results.csv", index=False)

    clf_summary_rows = []
    for method in clf_df["method"].unique():
        mdf = clf_df[clf_df["method"] == method]
        clf_summary_rows.append({
            "method": method, "n_folds": len(mdf),
            "accuracy_mean": mdf["accuracy"].mean(), "accuracy_std": _std(mdf["accuracy"]),
            "balanced_accuracy_mean": mdf["balanced_accuracy"].mean(), "balanced_accuracy_std": _std(mdf["balanced_accuracy"]),
            "f1_macro_mean": mdf["f1_macro"].mean(), "f1_macro_std": _std(mdf["f1_macro"]),
            "f1_weighted_mean": mdf["f1_weighted"].mean(), "f1_weighted_std": _std(mdf["f1_weighted"]),
            "embedding_time_mean": mdf["embedding_time_s"].mean(),
        })
    clf_summary = pd.DataFrame(clf_summary_rows)
    clf_summary.to_csv(clf_dir / "summary.csv", index=False)

    pd.DataFrame(fold_membership).to_csv(clf_dir / "fold_membership.csv", index=False)

    print("\n  Classification summary:")
    for _, row in clf_summary.iterrows():
        print(f"    {row['method']}: Acc={row['accuracy_mean']:.3f}±{row['accuracy_std']:.3f}, "
              f"F1={row['f1_macro_mean']:.3f}±{row['f1_macro_std']:.3f}")

    return clf_df, clf_summary

def run_clustering(args, records, y, groups, n_classes, all_graphs,
                   urge_dir, urge_available, output_dir):
    "Embed ALL graphs at once (no train/test split), then cluster."

    clust_dir = output_dir / "clustering"
    clust_dir.mkdir(parents=True, exist_ok=True)

    all_results: List[Dict[str, Any]] = []

    print("\n" + "#" * 70)
    print("# PHASE 2: UNSUPERVISED CLUSTERING")
    print("#" * 70)
    print(f"Embedding all {len(all_graphs)} graphs per method, then KMeans (n_clusters={n_classes})")
    print(f"Seeds: {args.clustering_seeds}")

    for seed in args.clustering_seeds:
        print(f"\n{'=' * 70}")
        print(f"Clustering seed {seed}")
        print(f"{'=' * 70}")

        # --- Sketch poolers (deterministic count-sketch; training-free) ---
        for sk_name in ALL_SKETCH_METHODS:
            if not _method_enabled(sk_name, args.methods):
                continue
            print(f"\n  Running {sk_name}...", flush=True)
            try:
                t0 = time.time()
                X = _encode_sketch(sk_name, all_graphs, args, seed)
                embed_time = time.time() - t0

                clust = evaluate_clustering(X, y, n_classes, seed=seed)
                all_results.append({
                    "seed": seed, "method": sk_name,
                    **clust, "embedding_time_s": embed_time,
                })
                print(f"    ARI={clust['ari']:.3f}, NMI={clust['nmi']:.3f}, V={clust['v_measure']:.3f}, Time={embed_time:.1f}s")
            except Exception as e:
                print(f"    FAILED: {e}", flush=True)
            finally:
                gc.collect()

    for n_worlds in args.n_worlds_list:
        if not _method_enabled("Possible-Worlds", args.methods):
            continue
        pw_method = f"Possible-Worlds-{n_worlds}"
        if n_worlds > args.pw_clustering_max_worlds:
            print(f"\n  Skipping {pw_method} clustering "
                  f"(k={n_worlds} > --pw-clustering-max-worlds="
                  f"{args.pw_clustering_max_worlds}).", flush=True)
            continue
        print(f"\n  Running {pw_method} (clustering)...", flush=True)
        pw_model = None
        try:
            t0 = time.time()
            rng = np.random.RandomState(args.seed)
            pw_all_worlds, pw_wtg = [], []
            for g_idx, graph in enumerate(all_graphs):
                for _ in range(n_worlds):
                    pw_all_worlds.append(_sample_possible_world(graph, rng))
                    pw_wtg.append(g_idx)
                if args.progress and (g_idx + 1) % args.progress_every == 0:
                    print(f"    [PW-{n_worlds}] sampled: {g_idx + 1}/{len(all_graphs)}", flush=True)

            print(f"    [PW-{n_worlds}] Fitting Graph2Vec on {len(pw_all_worlds)} worlds...", flush=True)
            pw_model = _make_graph2vec(args)
            pw_model.fit(pw_all_worlds)
            world_embs = pw_model.get_embedding()

            pw_wtg = np.asarray(pw_wtg, dtype=np.int64)
            X = np.zeros((len(all_graphs), args.dimensions), dtype=np.float64)
            for g_idx in range(len(all_graphs)):
                X[g_idx] = world_embs[pw_wtg == g_idx].mean(axis=0)
            embed_time = time.time() - t0

            aris = []
            for kseed in args.clustering_seeds:
                clust = evaluate_clustering(X, y, n_classes, seed=kseed)
                all_results.append({
                    "seed": kseed, "method": pw_method,
                    **clust, "embedding_time_s": embed_time,
                })
                aris.append(clust["ari"])
            print(f"    ARI={np.mean(aris):.3f} (mean over {len(aris)} KMeans seeds), "
                  f"embed_time={embed_time:.1f}s")
            del pw_all_worlds, world_embs, pw_wtg
        except Exception as e:
            print(f"    FAILED: {e}", flush=True)
        finally:
            if pw_model is not None:
                del pw_model
            gc.collect()

    if _method_enabled("PW-Sketch-WL", args.methods):
        for n_worlds in args.n_worlds_list:
            pw_method = f"PW-Sketch-WL-{n_worlds}"
            print(f"\n  Running {pw_method} (clustering)...", flush=True)
            try:
                X, embed_time = _pw_sketch_embeddings(all_graphs, n_worlds, args, output_dir)
                aris = []
                for kseed in args.clustering_seeds:
                    clust = evaluate_clustering(X, y, n_classes, seed=kseed)
                    all_results.append({
                        "seed": kseed, "method": pw_method,
                        **clust, "embedding_time_s": embed_time,
                    })
                    aris.append(clust["ari"])
                print(f"    ARI={np.mean(aris):.3f} (mean over {len(aris)} KMeans seeds), "
                      f"embed_time={embed_time:.1f}s")
            except Exception as e:
                print(f"    FAILED: {e}", flush=True)

    if urge_available and _method_enabled("URGE", args.methods):
        print("\n  Running URGE (node embeddings on all graphs)...", flush=True)
        try:
            t0 = time.time()
            all_node_embs = urge_node_embeddings(
                all_graphs, urge_dir=urge_dir, dim=args.dimensions,
                timeout=args.urge_timeout, threads=args.urge_threads,
                samples=args.urge_samples, show_progress=args.progress,
                progress_every=args.progress_every,
            )
            embed_time = time.time() - t0

            for aggregation in ["mean", "sum"]:
                method_name = f"URGE-{aggregation}"
                X = aggregate_node_embeddings(all_node_embs, args.dimensions, aggregation)
                aris = []
                for kseed in args.clustering_seeds:
                    clust = evaluate_clustering(X, y, n_classes, seed=kseed)
                    all_results.append({
                        "seed": kseed, "method": method_name,
                        **clust, "embedding_time_s": embed_time,
                    })
                    aris.append(clust["ari"])
                print(f"    {method_name}: ARI={np.mean(aris):.3f} "
                      f"(mean over {len(aris)} KMeans seeds)")
            del all_node_embs
        except Exception as e:
            print(f"    FAILED: {e}", flush=True)
        finally:
            gc.collect()

    # Save clustering results
    clust_df = pd.DataFrame(all_results)
    clust_df.to_csv(clust_dir / "seed_results.csv", index=False)

    clust_summary_rows = []
    for method in clust_df["method"].unique():
        mdf = clust_df[clust_df["method"] == method]
        clust_summary_rows.append({
            "method": method, "n_seeds": len(mdf),
            "ari_mean": mdf["ari"].mean(), "ari_std": _std(mdf["ari"]),
            "nmi_mean": mdf["nmi"].mean(), "nmi_std": _std(mdf["nmi"]),
            "v_measure_mean": mdf["v_measure"].mean(), "v_measure_std": _std(mdf["v_measure"]),
            "silhouette_mean": mdf["silhouette"].mean(), "silhouette_std": _std(mdf["silhouette"]),
            "embedding_time_mean": mdf["embedding_time_s"].mean(),
        })
    clust_summary = pd.DataFrame(clust_summary_rows)
    clust_summary.to_csv(clust_dir / "summary.csv", index=False)

    print("\n  Clustering summary (ranked by ARI):")
    for _, row in clust_summary.sort_values("ari_mean", ascending=False).iterrows():
        print(f"    {row['method']}: ARI={row['ari_mean']:.3f}±{row['ari_std']:.3f}, "
              f"NMI={row['nmi_mean']:.3f}±{row['nmi_std']:.3f}")

    return clust_df, clust_summary

def run_benchmark(args) -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir, cache_dir, records, y, groups, n_classes, filtering_summary = _load_dataset(args)

    print("=" * 70)
    print("Competing Methods Comparison")
    print("=" * 70)
    print(f"Dataset: {dataset_dir}")
    print(f"Graphs: {len(records)}, Classes: {n_classes}, Groups: {len(set(groups))}")
    print(f"Methods: {', '.join(args.methods)}")
    print("=" * 70)

    urge_dir = Path(args.urge_dir).resolve()
    if _method_enabled("URGE", args.methods):
        urge_available, urge_reason = _urge_runnable(urge_dir)
        if not urge_available:
            print("!" * 70)
            print(f"WARNING: URGE requested but not runnable -> ALL URGE rows will "
                  f"be SKIPPED (not run as chance).\n  reason: {urge_reason}\n"
                  f"  Fix the binary (see: ldd {urge_dir}/urge), then rerun.")
            print("!" * 70, flush=True)
    else:
        urge_available = False

    # Load ALL graphs once (used by clustering; classification loads per fold)
    print("Loading all graphs...", flush=True)
    all_graphs = load_graph_batch(
        records, list(range(len(records))),
        build_cache_if_missing=args.build_cache_if_missing,
        txt_builder=args.txt_builder, mmap_mode=args.mmap_mode,
    )
    print(f"Loaded {len(all_graphs)} graphs.", flush=True)

    # Phase 1: Classification
    clf_df, clf_summary = None, None
    if not args.skip_classification:
        clf_df, clf_summary = run_classification(
            args, records, y, groups, n_classes, all_graphs,
            urge_dir, urge_available, output_dir,
        )
    else:
        print("\nSkipping Phase 1 (classification) by request.")

    # Phase 2: Clustering
    clust_df, clust_summary = None, None
    if not args.skip_clustering:
        clust_df, clust_summary = run_clustering(
            args, records, y, groups, n_classes, all_graphs,
            urge_dir, urge_available, output_dir,
        )
    else:
        print("\nSkipping Phase 2 (clustering) by request.")

    # Save run config
    config = {
        "dataset": str(dataset_dir),
        "graph_format": args.graph_format,
        "n_graphs": len(records),
        "n_classes": n_classes,
        "methods": list(args.methods),
        "sketch_dim": args.sketch_dim,
        "sketch_num_bins": args.sketch_num_bins,
        "sketch_jobs": args.sketch_jobs,
        "n_folds": args.n_folds,
        "cv_seeds": list(args.cv_seeds),
        "clustering_seeds": list(args.clustering_seeds),
        "classifier": args.classifier,
        "wl_iterations": args.wl_iterations,
        "num_bins": args.num_bins,
        "dimensions": args.dimensions,
        "min_count": args.min_count,
        "epochs": args.epochs,
        "n_worlds": args.n_worlds_list,
        "pw_clustering_max_worlds": args.pw_clustering_max_worlds,
        "urge_dir": str(urge_dir),
        "urge_threads": args.urge_threads,
        "urge_samples": args.urge_samples,
        "degree_bins": args.degree_bins,
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    if clf_summary is not None:
        print("\n" + "=" * 70)
        print("CLASSIFICATION SUMMARY")
        print("=" * 70)
        print(clf_summary.to_string(index=False))
    if clust_summary is not None:
        print("\n" + "=" * 70)
        print("CLUSTERING SUMMARY")
        print("=" * 70)
        print(clust_summary.to_string(index=False))
    print(f"\nResults saved to: {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Q2: compare Sketch-EWL vs Possible-Worlds sampling and URGE.",
    )
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--graph-format", choices=["txt", "csr_memmap"], default="csr_memmap",
    )
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--build-cache-if-missing", action="store_true")
    parser.add_argument("--txt-builder", choices=["direct", "generic"], default="direct")
    parser.add_argument("--mmap-mode", type=str, default=None,
                        help="NumPy mmap mode for cached arrays (None=load into RAM, 'r'=memory-map). "
                        "Use None for small datasets, 'r' for very large graphs.")
    parser.add_argument("--save-embeddings", action="store_true")
    parser.add_argument("--skip-classification", action="store_true",
                        help="Skip Phase 1 (supervised classification).")
    parser.add_argument("--skip-clustering", action="store_true",
                        help="Skip Phase 2 (unsupervised clustering).")

    # CV
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--cv-seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--classifier", choices=["linear_svm", "logistic"], default="linear_svm")
    parser.add_argument("--clustering-seeds", type=str, default="0,1,2,3,4",
                        help="Comma-separated seeds for KMeans in clustering phase.")

    # WL / Doc2Vec params (shared by the sketch poolers and Possible Worlds)
    parser.add_argument("--wl-iterations", type=int, default=3)
    parser.add_argument("--num-bins", type=int, default=16)
    parser.add_argument("--dimensions", type=int, default=128)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--degree-bins", choices=["log", "uniform"], default="log")

    # Method selection
    parser.add_argument("--methods", type=str, default=None,
                        help="Comma-separated methods to run (case-insensitive). "
                             "Choices: Sketch-WL, Sketch-EWL, Sketch-Mean, "
                             "Possible-Worlds, PW-Sketch-WL, URGE. Default (paper Table 5): "
                             "Sketch-WL,Sketch-Mean,Sketch-EWL,Possible-Worlds,PW-Sketch-WL,URGE. "
                             "Sketch-Mean is the paper's Sketch-EWL_mu ablation. "
                             "PW-Sketch-WL uses the --n-worlds list and --sketch-jobs.")
    parser.add_argument("--sketch-jobs", type=int, default=1,
                        help="Parallel processes for the Sketch encoders' per-graph "
                             "encoding (-1 = all cores). Order-preserving and identical "
                             "to serial; only wall-clock changes.")
    parser.add_argument("--sketch-dim", type=int, default=None,
                        help="Count-sketch width (#buckets) for the Sketch-* methods "
                             "only (default: match --dimensions). More buckets = fewer "
                             "hash collisions; training-free, so cheap to raise.")
    parser.add_argument("--sketch-num-bins", type=int, default=None,
                        help="num_bins (degree/mass-bin granularity) for the Expected-WL "
                             "sketch methods only (Sketch-EWL/Sketch-Mean; default: match "
                             "--num-bins). Sketch-WL has no bins, so this does not affect it.")

    # Possible Worlds
    parser.add_argument("--n-worlds", type=str, default="10",
                        help="Comma-separated world counts for Possible-Worlds "
                             "(e.g. 10,50,100,1000).")
    parser.add_argument("--pw-clustering-max-worlds", type=int, default=100,
                        help="Skip Possible-Worlds CLUSTERING for k above this "
                             "(default 100). PW-1000 clustering is a multi-hour "
                             "Doc2Vec fit the paper reports as '---'; PW "
                             "classification is unaffected and runs for every k.")

    # URGE
    parser.add_argument("--urge-dir", type=str, default=str(DEFAULT_URGE_DIR))
    parser.add_argument("--urge-timeout", type=int, default=300,
                        help="Timeout in seconds per graph for URGE binaries.")
    parser.add_argument("--urge-threads", type=int, default=16,
                        help="Number of threads for URGE embedding.")
    parser.add_argument("--urge-samples", type=int, default=100,
                        help="Number of samples (in millions) for URGE training.")

    # Progress
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)

    args = parser.parse_args()

    args.cv_seeds = [int(s.strip()) for s in args.cv_seeds.split(",") if s.strip()]
    args.clustering_seeds = [int(s.strip()) for s in args.clustering_seeds.split(",") if s.strip()]
    args.n_worlds_list = [int(s.strip()) for s in args.n_worlds.split(",") if s.strip()]
    if args.methods:
        args.methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    else:
        # Paper Table 5: the WL sketch ladder vs Possible-Worlds and URGE.
        args.methods = ["Sketch-WL", "Sketch-Mean", "Sketch-EWL",
                        "Possible-Worlds", "PW-Sketch-WL", "URGE"]
    return args


if __name__ == "__main__":
    run_benchmark(parse_args())
