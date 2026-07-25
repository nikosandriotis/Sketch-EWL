"""
NetworkX-based Expected Weisfeiler-Lehman hashing for uncertain graphs.

This is the (pre-CSR) implementation used as a baseline in the
engineering benchmarks.  It operates on NetworkX graph objects and uses
dense NumPy arrays for mass aggregation.
"""

import hashlib
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np


class ExpectedWeisfeilerLehmanHashing:
    """Expected-WL feature extractor operating on a NetworkX graph."""

    def __init__(
        self,
        graph: nx.Graph,
        wl_iterations: int,
        use_node_attribute: Optional[str] = None,
        erase_base_features: bool = False,
        edge_probability_attribute: str = "prob",
        missing_probability: float = 0.0,
        num_bins: int = 16,
        degree_mu_bin_edges: Optional[np.ndarray] = None,
        degree_unc_bin_edges: Optional[np.ndarray] = None,
        mass_mu_bin_edges: Optional[List[np.ndarray]] = None,
        mass_unc_bin_edges: Optional[List[np.ndarray]] = None,
        eps: float = 1e-12,
        use_variance: bool = True,
        use_sparse: bool = False,
    ):
        self.graph = graph
        self.wl_iterations = wl_iterations
        self.use_node_attribute = use_node_attribute
        self.erase_base_features = erase_base_features
        self.edge_probability_attribute = edge_probability_attribute
        self.missing_probability = missing_probability
        self.num_bins = num_bins
        self.degree_mu_bin_edges = degree_mu_bin_edges
        self.degree_unc_bin_edges = degree_unc_bin_edges
        self.mass_mu_bin_edges = mass_mu_bin_edges
        self.mass_unc_bin_edges = mass_unc_bin_edges
        self.eps = float(eps)
        self.use_variance = use_variance

        self._prepare_adjacency()
        self._prepare_degree_stats()
        self._set_base_features()
        self._do_recursions()

    @staticmethod
    def uniform_01_edges(num_bins: int) -> np.ndarray:
        return np.linspace(0.0, 1.0, int(num_bins) + 1, dtype=float)

    @staticmethod
    def fixed_log01_edges(num_bins: int, min_pos: float = 1e-6) -> np.ndarray:
        num_bins = int(num_bins)
        if num_bins <= 1:
            return np.array([0.0, 1.0], dtype=float)
        inner = np.geomspace(float(min_pos), 1.0, num_bins, dtype=float)
        return np.concatenate(([0.0], inner))

    @staticmethod
    def quantize_value(value: float, bin_edges: np.ndarray) -> int:
        if bin_edges is None or len(bin_edges) <= 2:
            return 0
        return int(np.searchsorted(bin_edges[1:-1], value, side="right"))

    def _prepare_adjacency(self):
        n = self.graph.number_of_nodes()
        self.adjacency: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
        for u, v, data in self.graph.edges(data=True):
            p = float(data.get(self.edge_probability_attribute, self.missing_probability))
            if p == 0.0:
                continue
            self.adjacency[u].append((v, p))
            if u != v:
                self.adjacency[v].append((u, p))

    def _prepare_degree_stats(self):
        n = self.graph.number_of_nodes()
        self.deg_mu = np.zeros(n, dtype=float)
        self.deg_var = np.zeros(n, dtype=float)
        for v in range(n):
            for _, p in self.adjacency[v]:
                self.deg_mu[v] += p
                if self.use_variance:
                    self.deg_var[v] += p * (1.0 - p)

    def _set_base_features(self):
        if self.use_node_attribute is not None:
            features = nx.get_node_attributes(self.graph, self.use_node_attribute)
            if len(features) != self.graph.number_of_nodes():
                raise ValueError(
                    f"Not all nodes have attribute '{self.use_node_attribute}'."
                )
            base_labels = [str(features[i]) for i in range(self.graph.number_of_nodes())]
        else:
            n = self.graph.number_of_nodes()
            denom = max(n - 1, 1)
            deg_mu_norm = self.deg_mu / float(denom)
            deg_r = self.deg_var / (self.deg_mu + self.eps)

            if self.degree_mu_bin_edges is None:
                self.degree_mu_bin_edges = self.fixed_log01_edges(self.num_bins)
            if self.degree_unc_bin_edges is None:
                self.degree_unc_bin_edges = self.uniform_01_edges(self.num_bins)

            if self.use_variance:
                base_labels = [
                    "d{}:{}".format(
                        self.quantize_value(float(deg_mu_norm[i]), self.degree_mu_bin_edges),
                        self.quantize_value(float(deg_r[i]), self.degree_unc_bin_edges),
                    )
                    for i in range(n)
                ]
            else:
                base_labels = [
                    "d{}".format(
                        self.quantize_value(float(deg_mu_norm[i]), self.degree_mu_bin_edges),
                    )
                    for i in range(n)
                ]

        self.features = base_labels
        self.extracted_features: List[List[str]] = [[lbl] for lbl in base_labels]

    def _do_a_recursion(self, iteration_index: int) -> List[str]:
        n = self.graph.number_of_nodes()

        unique_labels = sorted(set(self.features))
        label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}
        n_labels = len(unique_labels)
        feature_idx = np.array([label_to_idx[f] for f in self.features])

        mass_mu = np.zeros((n, n_labels), dtype=float)
        mass_var = np.zeros((n, n_labels), dtype=float) if self.use_variance else None

        for v in range(n):
            for u, p in self.adjacency[v]:
                lbl_idx = feature_idx[u]
                mass_mu[v, lbl_idx] += p
                if self.use_variance:
                    mass_var[v, lbl_idx] += p * (1.0 - p)

        if self.mass_mu_bin_edges is not None and iteration_index < len(self.mass_mu_bin_edges):
            mass_mu_edges = self.mass_mu_bin_edges[iteration_index]
        else:
            mass_mu_edges = self.uniform_01_edges(self.num_bins)

        if self.use_variance:
            if self.mass_unc_bin_edges is not None and iteration_index < len(self.mass_unc_bin_edges):
                mass_unc_edges = self.mass_unc_bin_edges[iteration_index]
            else:
                mass_unc_edges = self.uniform_01_edges(self.num_bins)
        else:
            mass_unc_edges = None

        deg_mu_v = self.deg_mu + self.eps
        f = mass_mu / deg_mu_v[:, np.newaxis]
        f_bins = np.clip(np.searchsorted(mass_mu_edges[1:-1], f, side="right"), 0, self.num_bins - 1)

        if self.use_variance:
            r = mass_var / (mass_mu + self.eps)
            r_bins = np.clip(np.searchsorted(mass_unc_edges[1:-1], r, side="right"), 0, self.num_bins - 1)
        else:
            r_bins = None

        new_labels: List[str] = []
        for v in range(n):
            nonzero_indices = np.where(mass_mu[v] > 0)[0]
            if self.use_variance:
                pairs = sorted(
                    (unique_labels[li], int(f_bins[v, li]), int(r_bins[v, li]))
                    for li in nonzero_indices
                )
                parts = [self.features[v]] + [
                    f"{lbl}:{fb}:{rb}" for lbl, fb, rb in pairs
                ]
            else:
                pairs = sorted(
                    (unique_labels[li], int(f_bins[v, li])) for li in nonzero_indices
                )
                parts = [self.features[v]] + [
                    f"{lbl}:{fb}" for lbl, fb in pairs
                ]
            new_labels.append(hashlib.md5("_".join(parts).encode()).hexdigest())

        return new_labels

    def _do_recursions(self):
        for it in range(self.wl_iterations):
            self.features = self._do_a_recursion(it)
            for v, lbl in enumerate(self.features):
                self.extracted_features[v].append(lbl)
        if self.erase_base_features:
            for v in range(len(self.extracted_features)):
                if self.extracted_features[v]:
                    self.extracted_features[v] = self.extracted_features[v][1:]

    def get_graph_features(self) -> List[str]:
        return [feat for feats in self.extracted_features for feat in feats]


def expected_wl_documents(
    graphs,
    *,
    wl_iterations: int,
    use_node_attribute: Optional[str] = None,
    erase_base_features: bool = False,
    edge_probability_attribute: str = "prob",
    missing_probability: float = 0.0,
    num_bins: int = 16,
    use_sparse: bool = False,
    use_variance: bool = True,
    degree_bins: str = "log",
) -> Tuple[List[List[str]], np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """Build Expected-WL documents for a collection of NetworkX graphs."""
    if degree_bins == "uniform":
        degree_mu_bin_edges = ExpectedWeisfeilerLehmanHashing.uniform_01_edges(num_bins)
    else:
        degree_mu_bin_edges = ExpectedWeisfeilerLehmanHashing.fixed_log01_edges(num_bins)

    degree_unc_bin_edges = ExpectedWeisfeilerLehmanHashing.uniform_01_edges(num_bins)
    mass_mu_edges = ExpectedWeisfeilerLehmanHashing.uniform_01_edges(num_bins)
    mass_unc_edges = ExpectedWeisfeilerLehmanHashing.uniform_01_edges(num_bins)
    mass_mu_bin_edges = [mass_mu_edges.copy() for _ in range(int(wl_iterations))]
    mass_unc_bin_edges = [mass_unc_edges.copy() for _ in range(int(wl_iterations))]

    if not graphs:
        return [], degree_mu_bin_edges, degree_unc_bin_edges, mass_mu_bin_edges, mass_unc_bin_edges

    documents = [
        ExpectedWeisfeilerLehmanHashing(
            graph=graph,
            wl_iterations=wl_iterations,
            use_node_attribute=use_node_attribute,
            erase_base_features=erase_base_features,
            edge_probability_attribute=edge_probability_attribute,
            missing_probability=missing_probability,
            num_bins=num_bins,
            degree_mu_bin_edges=degree_mu_bin_edges,
            degree_unc_bin_edges=degree_unc_bin_edges if use_variance else None,
            mass_mu_bin_edges=mass_mu_bin_edges,
            mass_unc_bin_edges=mass_unc_bin_edges if use_variance else None,
            use_variance=use_variance,
        ).get_graph_features()
        for graph in graphs
    ]

    return (
        documents,
        degree_mu_bin_edges,
        degree_unc_bin_edges,
        mass_mu_bin_edges,
        mass_unc_bin_edges,
    )
