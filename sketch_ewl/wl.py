"""Expected Weisfeiler-Lehman hashing for uncertain graphs."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .graph import CSRGraph

try:
    from scipy import sparse
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

def uniform_01_edges(num_bins: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, num_bins + 1)


def fixed_log01_edges(num_bins: int, min_pos: float = 1e-6) -> np.ndarray:
    if num_bins <= 1:
        return np.array([0.0, 1.0])
    return np.concatenate(([0.0], np.geomspace(min_pos, 1.0, num_bins)))

def make_bin_edges(
    wl_iterations: int, num_bins: int, degree_bins: str,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
    deg_mu = fixed_log01_edges(num_bins) if degree_bins != "uniform" else uniform_01_edges(num_bins)
    deg_unc = uniform_01_edges(num_bins)
    mass_mu = [uniform_01_edges(num_bins) for _ in range(wl_iterations)]
    mass_unc = [uniform_01_edges(num_bins) for _ in range(wl_iterations)]
    return deg_mu, deg_unc, mass_mu, mass_unc


def _quantize(value: float, edges: np.ndarray) -> int:
    return int(np.searchsorted(edges[1:-1], value, side="right"))

_PHASE5_STATE: Dict[str, Any] = {}

def _phase5_worker_init() -> None:
    if not _PHASE5_STATE:
        raise RuntimeError("Phase-5 worker state not initialised.")

def _phase5_build_range(
    *, features: List[str], unique_labels: List[str],
    node_ptr: np.ndarray, sorted_cols: np.ndarray,
    sorted_fb: np.ndarray, sorted_rb: Optional[np.ndarray],
    use_variance: bool, node_start: int, node_end: int,
) -> List[str]:
    labels: List[str] = []
    for node in range(node_start, node_end):
        s, e = int(node_ptr[node]), int(node_ptr[node + 1])
        if s == e:
            concat = features[node]
        else:
            if use_variance:
                pairs = [
                    f"{unique_labels[int(sorted_cols[i])]}:{int(sorted_fb[i])}:{int(sorted_rb[i])}"
                    for i in range(s, e)
                ]
            else:
                pairs = [
                    f"{unique_labels[int(sorted_cols[i])]}:{int(sorted_fb[i])}"
                    for i in range(s, e)
                ]
            concat = "_".join([features[node], *pairs])
        labels.append(hashlib.md5(concat.encode()).hexdigest())
    return labels


def _phase5_worker_chunk(chunk: Tuple[int, int, int]) -> Tuple[int, List[str]]:
    cid, ns, ne = chunk
    st = _PHASE5_STATE
    return cid, _phase5_build_range(
        features=st["features"], unique_labels=st["unique_labels"],
        node_ptr=st["node_ptr"], sorted_cols=st["sorted_cols"],
        sorted_fb=st["sorted_fb"], sorted_rb=st["sorted_rb"],
        use_variance=st["use_variance"], node_start=ns, node_end=ne,
    )

def _edge_probabilities(graph: CSRGraph) -> np.ndarray:
    if graph.edge_attributes is None or "prob" not in graph.edge_attributes:
        return np.full(graph.indices.shape[0], 0.0, dtype=float)
    p = np.asarray(graph.edge_attributes["prob"], dtype=float).copy()
    p[np.isnan(p)] = 0.0
    return p

class ExpectedWLHashing:
    """Extract Expected-WL graph features from a single CSRGraph."""

    def __init__(
        self,
        graph: CSRGraph,
        wl_iterations: int,
        num_bins: int,
        use_variance: bool,
        degree_mu_edges: np.ndarray,
        degree_unc_edges: Optional[np.ndarray],
        mass_mu_edges: List[np.ndarray],
        mass_unc_edges: Optional[List[np.ndarray]],
        use_sparse: bool = False,
        phase5_workers: int = 1,
        phase5_min_nodes: int = 50000,
        phase5_min_nnz: int = 50000,
        eps: float = 1e-12,
        enable_timing: bool = False,
    ) -> None:
        self.graph = graph
        self.wl_iterations = wl_iterations
        self.num_bins = num_bins
        self.use_variance = use_variance
        self.degree_mu_edges = degree_mu_edges
        self.degree_unc_edges = degree_unc_edges
        self.mass_mu_edges = mass_mu_edges
        self.mass_unc_edges = mass_unc_edges
        self.use_sparse = bool(use_sparse) and _HAS_SCIPY
        self.phase5_workers = max(phase5_workers, 1)
        self.phase5_min_nodes = phase5_min_nodes
        self.phase5_min_nnz = phase5_min_nnz
        self.eps = eps
        self.enable_timing = bool(enable_timing)
        self._timing: Dict[str, Any] = {}

        # precompute degree stats
        self.edge_probs = _edge_probabilities(graph)
        n = graph.n_nodes
        self.deg_mu = np.zeros(n)
        self.deg_var = np.zeros(n)
        for node in range(n):
            s, e = int(graph.indptr[node]), int(graph.indptr[node + 1])
            p = self.edge_probs[s:e]
            p = p[p != 0.0]
            self.deg_mu[node] = p.sum()
            if use_variance:
                self.deg_var[node] = (p * (1.0 - p)).sum()

        if self.use_sparse:
            self._prepare_sparse_cache()

        self._set_base_features()
        self._do_recursions()

    # -- sparse cache

    def _prepare_sparse_cache(self) -> None:
        row_lengths = np.diff(self.graph.indptr)
        self._sp_rows = np.repeat(
            np.arange(self.graph.n_nodes, dtype=np.int32),
            row_lengths.astype(np.int64),
        )
        nz = self.edge_probs != 0.0
        self._sp_rows_nz = self._sp_rows[nz]
        self._sp_cols_nz = self.graph.indices[nz]
        self._sp_probs_nz = self.edge_probs[nz]

    # -- phase-5 parallel

    @staticmethod
    def _fork_context() -> Optional[mp.context.BaseContext]:
        if os.name != "posix" or not sys.platform.startswith("linux"):
            return None
        try:
            return mp.get_context("fork")
        except (AttributeError, ValueError):
            return None

    def _should_parallelize(self, n_nodes: int, nnz: int) -> bool:
        return (
            self.use_sparse
            and self.phase5_workers > 1
            and n_nodes >= self.phase5_min_nodes
            and nnz >= self.phase5_min_nnz
            and self._fork_context() is not None
        )

    def _phase5_chunks(self, n: int) -> List[Tuple[int, int, int]]:
        k = min(self.phase5_workers, n)
        bounds = np.linspace(0, n, k + 1, dtype=np.int64)
        return [
            (i, int(bounds[i]), int(bounds[i + 1]))
            for i in range(k) if bounds[i] < bounds[i + 1]
        ]

    @staticmethod
    def _sort_coo(m: sparse.coo_matrix) -> sparse.coo_matrix:
        m = m.tocoo(copy=False)
        if m.nnz <= 1:
            return m
        order = np.lexsort((m.col, m.row))
        if np.array_equal(order, np.arange(m.nnz)):
            return m
        return sparse.coo_matrix(
            (m.data[order], (m.row[order], m.col[order])),
            shape=m.shape, dtype=m.dtype,
        )

    # -- base features

    def _set_base_features(self) -> None:
        n = self.graph.n_nodes
        denom = max(n - 1, 1)
        deg_mu_norm = self.deg_mu / denom
        deg_r = self.deg_var / (self.deg_mu + self.eps)

        if self.use_variance:
            base = [
                "d{}:{}".format(
                    _quantize(deg_mu_norm[i], self.degree_mu_edges),
                    _quantize(deg_r[i], self.degree_unc_edges),
                )
                for i in range(n)
            ]
        else:
            base = [
                "d{}".format(_quantize(deg_mu_norm[i], self.degree_mu_edges))
                for i in range(n)
            ]

        self.features = base
        self.extracted: List[List[str]] = [[label] for label in base]

    # -- wl-iterations 

    def _do_recursions(self) -> None:
        for it in range(self.wl_iterations):
            self.features = self._recursion(it)
            for node, label in enumerate(self.features):
                self.extracted[node].append(label)

    def _recursion(self, iteration: int) -> List[str]:
        import time as _time
        _t = _time.perf_counter if self.enable_timing else None
        _it_key = f"iteration_{iteration}"
        if _t:
            self._timing[_it_key] = {}
            _it_start = _t()
            _phase_start = _t()

        n = self.graph.n_nodes

        # phase 1: label → index
        unique_labels = sorted(set(self.features))
        label_to_idx = {l: i for i, l in enumerate(unique_labels)}
        n_labels = len(unique_labels)
        feat_idx = np.array([label_to_idx[l] for l in self.features], dtype=np.int64)

        if _t:
            self._timing[_it_key]["phase1_label_mapping"] = _t() - _phase_start
            _phase_start = _t()

        # phase 2: mass aggregation
        if self.use_sparse:
            col_idx = feat_idx[self._sp_cols_nz]
            mass_mu = sparse.coo_matrix(
                (self._sp_probs_nz, (self._sp_rows_nz, col_idx)),
                shape=(n, n_labels), dtype=np.float64,
            )
            mass_mu.sum_duplicates()
            mass_mu = self._sort_coo(mass_mu)

            if self.use_variance:
                var_data = self._sp_probs_nz * (1.0 - self._sp_probs_nz)
                mass_var = sparse.coo_matrix(
                    (var_data, (self._sp_rows_nz, col_idx)),
                    shape=(n, n_labels), dtype=np.float64,
                )
                mass_var.sum_duplicates()
                mass_var = self._sort_coo(mass_var)
            else:
                mass_var = None
            is_sparse = True
        else:
            mass_mu = np.zeros((n, n_labels))
            mass_var = np.zeros((n, n_labels)) if self.use_variance else None
            for node in range(n):
                s, e = int(self.graph.indptr[node]), int(self.graph.indptr[node + 1])
                for j in range(s, e):
                    p = self.edge_probs[j]
                    if p == 0.0:
                        continue
                    li = feat_idx[int(self.graph.indices[j])]
                    mass_mu[node, li] += p
                    if self.use_variance:
                        mass_var[node, li] += p * (1.0 - p)
            is_sparse = False

        if _t:
            self._timing[_it_key]["phase2_mass_aggregation"] = _t() - _phase_start
            _phase_start = _t()

        # phase 3: bin edges
        mu_edges = self.mass_mu_edges[iteration]
        unc_edges = self.mass_unc_edges[iteration] if self.use_variance else None

        if _t:
            self._timing[_it_key]["phase3_bin_edges"] = _t() - _phase_start
            _phase_start = _t()

        # phase 4: normalise + quantise
        deg_v = self.deg_mu + self.eps

        if is_sparse:
            rows = mass_mu.row
            cols = mass_mu.col
            f_data = mass_mu.data / deg_v[rows]
            f_bins = np.clip(np.searchsorted(mu_edges[1:-1], f_data, side="right"), 0, self.num_bins - 1)
            if self.use_variance:
                r_data = mass_var.data / (mass_mu.data + self.eps)
                r_bins = np.clip(np.searchsorted(unc_edges[1:-1], r_data, side="right"), 0, self.num_bins - 1)
            else:
                r_bins = None
        else:
            f = mass_mu / deg_v[:, np.newaxis]
            f_bins = np.clip(np.searchsorted(mu_edges[1:-1], f, side="right"), 0, self.num_bins - 1)
            if self.use_variance:
                r = mass_var / (mass_mu + self.eps)
                r_bins = np.clip(np.searchsorted(unc_edges[1:-1], r, side="right"), 0, self.num_bins - 1)
            else:
                r_bins = None

        if _t:
            self._timing[_it_key]["phase4_vectorized_ops"] = _t() - _phase_start
            _phase_start = _t()

        # phase 5: build labels
        new_labels: List[str] = []

        if is_sparse:
            counts = np.bincount(rows, minlength=n).astype(np.int64) if len(rows) else np.zeros(n, dtype=np.int64)
            node_ptr = np.empty(n + 1, dtype=np.int64)
            node_ptr[0] = 0
            node_ptr[1:] = np.cumsum(counts)

            if self._should_parallelize(n, len(rows)):
                chunks = self._phase5_chunks(n)
                ctx = self._fork_context()
                if ctx is not None and len(chunks) > 1:
                    global _PHASE5_STATE
                    prev = _PHASE5_STATE
                    _PHASE5_STATE = {
                        "features": self.features, "unique_labels": unique_labels,
                        "node_ptr": node_ptr, "sorted_cols": cols,
                        "sorted_fb": f_bins, "sorted_rb": r_bins,
                        "use_variance": self.use_variance,
                    }
                    try:
                        with ctx.Pool(min(self.phase5_workers, len(chunks)), initializer=_phase5_worker_init) as pool:
                            results = pool.map(_phase5_worker_chunk, chunks)
                        results.sort(key=lambda x: x[0])
                        new_labels = [l for _, chunk in results for l in chunk]
                    except Exception:
                        new_labels = []
                    finally:
                        _PHASE5_STATE = prev

            if not new_labels:
                new_labels = _phase5_build_range(
                    features=self.features, unique_labels=unique_labels,
                    node_ptr=node_ptr, sorted_cols=cols,
                    sorted_fb=f_bins, sorted_rb=r_bins,
                    use_variance=self.use_variance, node_start=0, node_end=n,
                )
        else:
            for node in range(n):
                nz = np.where(mass_mu[node] > 0)[0]
                if self.use_variance:
                    pairs = sorted(
                        (unique_labels[li], int(f_bins[node, li]), int(r_bins[node, li]))
                        for li in nz
                    )
                    parts = [self.features[node]] + [f"{l}:{fb}:{rb}" for l, fb, rb in pairs]
                else:
                    pairs = sorted(
                        (unique_labels[li], int(f_bins[node, li])) for li in nz
                    )
                    parts = [self.features[node]] + [f"{l}:{fb}" for l, fb in pairs]
                new_labels.append(hashlib.md5("_".join(parts).encode()).hexdigest())

        if _t:
            self._timing[_it_key]["phase5_label_building"] = _t() - _phase_start
            self._timing[_it_key]["total"] = _t() - _it_start
            self._timing[_it_key]["n_nodes"] = n
            self._timing[_it_key]["n_labels"] = n_labels

        return new_labels

    def get_graph_features(self) -> List[str]:
        return [feat for node_feats in self.extracted for feat in node_feats]

    def get_timing(self) -> Dict[str, Any]:
        """Return per-phase timing breakdown (requires enable_timing=True)."""
        if not self._timing:
            return {}
        phase_names = [
            "phase1_label_mapping", "phase2_mass_aggregation",
            "phase3_bin_edges", "phase4_vectorized_ops", "phase5_label_building",
        ]
        totals = {p: 0.0 for p in phase_names}
        total_time = 0.0
        for key, data in self._timing.items():
            if not key.startswith("iteration_"):
                continue
            for p in phase_names:
                totals[p] += data.get(p, 0.0)
            total_time += data.get("total", 0.0)
        return {
            "total_s": total_time,
            "phases": {
                p: {"time_s": t, "pct": (t / total_time * 100) if total_time > 0 else 0}
                for p, t in totals.items()
            },
        }


# ---------------------------------------------------------------------------
# Deterministic Weisfeiler-Lehman hashing (standard Graph2Vec baseline)
# ---------------------------------------------------------------------------

def _graph2vec_degrees(graph: CSRGraph) -> np.ndarray:
    """Node degrees matching NetworkX convention (self-loop counted twice)."""
    row_lengths = np.diff(graph.indptr).astype(np.int64, copy=False)
    return row_lengths + 1


class DeterministicWLHashing:
    """Standard WL hashing that ignores edge probabilities (binary edges)."""

    def __init__(
        self,
        graph: CSRGraph,
        wl_iterations: int,
    ) -> None:
        self.graph = graph
        self.wl_iterations = int(wl_iterations)
        self._set_features()
        self._do_recursions()

    def _set_features(self) -> None:
        base_labels = [str(v) for v in _graph2vec_degrees(self.graph)]
        self.features = list(base_labels)
        self._labels_per_iteration: List[List[str]] = [list(base_labels)]

    def _do_a_recursion(self) -> List[str]:
        new_features: List[str] = []
        indices = self.graph.indices
        indptr = self.graph.indptr
        for node in range(self.graph.n_nodes):
            start = int(indptr[node])
            end = int(indptr[node + 1])
            neighbor_labels = sorted(
                self.features[neighbor] for neighbor in indices[start:end]
            )
            concatenated = "_".join([self.features[node], *neighbor_labels])
            new_features.append(hashlib.md5(concatenated.encode()).hexdigest())
        self._labels_per_iteration.append(new_features)
        return new_features

    def _do_recursions(self) -> None:
        for _ in range(self.wl_iterations):
            self.features = self._do_a_recursion()

    def get_graph_features(self) -> List[str]:
        graph_features: List[str] = []
        for node in range(self.graph.n_nodes):
            for labels in self._labels_per_iteration:
                graph_features.append(labels[node])
        return graph_features
