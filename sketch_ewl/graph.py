from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np


GraphInput = Union["CSRGraph", Mapping[str, Any]]


@dataclass(frozen=True)
class CSRGraph:
    """
    Compact undirected simple-graph view in CSR format.

    Every node has exactly one self-loop in the normalized representation.
    Edge probabilities are stored in ``edge_attributes["prob"]``.
    """

    n_nodes: int
    indptr: np.ndarray
    indices: np.ndarray
    node_attributes: Optional[Dict[str, np.ndarray]] = None
    edge_attributes: Optional[Dict[str, np.ndarray]] = None

    def __post_init__(self) -> None:
        n_nodes = int(self.n_nodes)
        if n_nodes < 0:
            raise ValueError("`n_nodes` must be non-negative.")

        indptr = np.asarray(self.indptr, dtype=np.int64)
        indices = np.asarray(self.indices, dtype=np.int32)

        if indptr.ndim != 1:
            raise ValueError("`indptr` must be a 1D array.")
        if indices.ndim != 1:
            raise ValueError("`indices` must be a 1D array.")
        if indptr.shape[0] != n_nodes + 1:
            raise ValueError(
                f"`indptr` must have length n_nodes + 1 ({n_nodes + 1}), "
                f"got {indptr.shape[0]}."
            )
        if indptr[0] != 0:
            raise ValueError("`indptr[0]` must be 0.")
        if indptr[-1] != indices.shape[0]:
            raise ValueError(
                "`indptr[-1]` must equal the number of adjacency entries."
            )
        if np.any(indptr[1:] < indptr[:-1]):
            raise ValueError("`indptr` must be non-decreasing.")
        if indices.shape[0] and (
            np.any(indices < 0) or np.any(indices >= n_nodes)
        ):
            raise ValueError("`indices` contains node ids outside [0, n_nodes).")

        normalized_node_attrs = _normalize_node_attributes(n_nodes, self.node_attributes)
        normalized_edge_attrs = _normalize_edge_attributes(
            indices.shape[0], self.edge_attributes
        )

        object.__setattr__(self, "n_nodes", n_nodes)
        object.__setattr__(self, "indptr", indptr)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "node_attributes", normalized_node_attrs)
        object.__setattr__(self, "edge_attributes", normalized_edge_attrs)

    @property
    def adjacency_entries(self) -> int:
        return int(self.indices.shape[0])

    def row(self, node: int) -> np.ndarray:
        start = int(self.indptr[node])
        end = int(self.indptr[node + 1])
        return self.indices[start:end]

    def row_edge_attribute(self, node: int, name: str) -> Optional[np.ndarray]:
        if self.edge_attributes is None or name not in self.edge_attributes:
            return None
        start = int(self.indptr[node])
        end = int(self.indptr[node + 1])
        return self.edge_attributes[name][start:end]

    def memory_bytes(self) -> int:
        total = int(self.indptr.nbytes + self.indices.nbytes)
        if self.node_attributes:
            for values in self.node_attributes.values():
                total += int(values.nbytes)
        if self.edge_attributes:
            for values in self.edge_attributes.values():
                total += int(values.nbytes)
        return total


def to_csr_graph(graph: GraphInput) -> CSRGraph:
    """Coerce a CSRGraph or a mapping to a normalized CSRGraph."""
    if isinstance(graph, CSRGraph):
        if _has_exactly_one_self_loop_per_node(graph):
            return graph
        return _normalize_csr_graph(graph)

    if not isinstance(graph, Mapping):
        raise TypeError(
            "Each graph must be either a CSRGraph or a mapping with "
            "`n_nodes`, `src`, and `dst` arrays."
        )

    required = {"n_nodes", "src", "dst"}
    missing = sorted(required.difference(graph))
    if missing:
        raise ValueError(
            "Graph mappings must contain `n_nodes`, `src`, and `dst`. "
            f"Missing: {missing}"
        )

    edge_attributes = graph.get("edge_attributes")
    if "prob" in graph:
        edge_attributes = dict(edge_attributes or {})
        edge_attributes.setdefault("prob", graph["prob"])

    return from_edge_index(
        n_nodes=int(graph["n_nodes"]),
        src=graph["src"],
        dst=graph["dst"],
        node_attributes=graph.get("node_attributes"),
        edge_attributes=edge_attributes,
    )


def from_edge_index(
    n_nodes: int,
    src: Union[np.ndarray, Sequence[int]],
    dst: Union[np.ndarray, Sequence[int]],
    *,
    node_attributes: Optional[Mapping[str, Sequence[Any]]] = None,
    edge_attributes: Optional[Mapping[str, Sequence[Any]]] = None,
) -> CSRGraph:
    """Build a normalized CSR graph from an undirected edge list.

    Deduplicates edges, symmetrises, and adds one self-loop per node.
    """
    n_nodes = int(n_nodes)
    if n_nodes < 0:
        raise ValueError("`n_nodes` must be non-negative.")

    src_arr = np.asarray(src, dtype=np.int64).reshape(-1)
    dst_arr = np.asarray(dst, dtype=np.int64).reshape(-1)

    if src_arr.shape != dst_arr.shape:
        raise ValueError("`src` and `dst` must have the same shape.")
    if src_arr.size and (
        np.any(src_arr < 0)
        or np.any(src_arr >= n_nodes)
        or np.any(dst_arr < 0)
        or np.any(dst_arr >= n_nodes)
    ):
        raise ValueError("Edge endpoints must lie inside [0, n_nodes).")

    node_attrs = _normalize_node_attributes(n_nodes, node_attributes)
    edge_attrs = _normalize_edge_attributes(src_arr.shape[0], edge_attributes)

    if src_arr.size == 0:
        loop_nodes = np.arange(n_nodes, dtype=np.int64)
        if edge_attrs is not None:
            edge_attrs = {
                name: np.full(n_nodes, np.nan, dtype=np.float64)
                for name in edge_attrs
            }
        return _build_csr_from_unique_undirected_edges(
            n_nodes=n_nodes,
            edge_u=loop_nodes,
            edge_v=loop_nodes,
            node_attributes=node_attrs,
            edge_attributes=edge_attrs,
        )

    edge_u = np.minimum(src_arr, dst_arr)
    edge_v = np.maximum(src_arr, dst_arr)

    order = np.lexsort((edge_v, edge_u))
    edge_u = edge_u[order]
    edge_v = edge_v[order]
    if edge_attrs is not None:
        edge_attrs = {
            name: values[order] for name, values in edge_attrs.items()
        }

    unique_mask = np.ones(edge_u.shape[0], dtype=bool)
    unique_mask[1:] = (edge_u[1:] != edge_u[:-1]) | (edge_v[1:] != edge_v[:-1])
    edge_u = edge_u[unique_mask]
    edge_v = edge_v[unique_mask]
    if edge_attrs is not None:
        edge_attrs = {
            name: values[unique_mask] for name, values in edge_attrs.items()
        }

    has_self_loop = np.zeros(n_nodes, dtype=bool)
    self_mask = edge_u == edge_v
    if np.any(self_mask):
        has_self_loop[edge_u[self_mask]] = True
    missing_loops = np.flatnonzero(~has_self_loop).astype(np.int64, copy=False)

    if missing_loops.size:
        edge_u = np.concatenate((edge_u, missing_loops))
        edge_v = np.concatenate((edge_v, missing_loops))
        if edge_attrs is not None:
            edge_attrs = {
                name: np.concatenate(
                    (
                        values,
                        np.full(missing_loops.shape[0], np.nan, dtype=np.float64),
                    )
                )
                for name, values in edge_attrs.items()
            }

    return _build_csr_from_unique_undirected_edges(
        n_nodes=n_nodes,
        edge_u=edge_u,
        edge_v=edge_v,
        node_attributes=node_attrs,
        edge_attributes=edge_attrs,
    )


def _build_csr_from_unique_undirected_edges(
    *,
    n_nodes: int,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    node_attributes: Optional[Dict[str, np.ndarray]],
    edge_attributes: Optional[Dict[str, np.ndarray]],
) -> CSRGraph:
    non_self_mask = edge_u != edge_v

    adj_src = np.concatenate((edge_u, edge_v[non_self_mask])).astype(
        np.int64, copy=False
    )
    adj_dst = np.concatenate((edge_v, edge_u[non_self_mask])).astype(
        np.int64, copy=False
    )

    if adj_src.size:
        order = np.lexsort((adj_dst, adj_src))
        adj_src = adj_src[order]
        adj_dst = adj_dst[order]
        counts = np.bincount(adj_src, minlength=n_nodes).astype(np.int64, copy=False)
    else:
        counts = np.zeros(n_nodes, dtype=np.int64)

    adj_edge_attributes = None
    if edge_attributes is not None:
        adj_edge_attributes = {}
        for name, values in edge_attributes.items():
            adj_values = np.concatenate((values, values[non_self_mask])).astype(
                np.float64, copy=False
            )
            if adj_src.size:
                adj_values = adj_values[order]
            adj_edge_attributes[name] = adj_values

    indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(counts)

    return CSRGraph(
        n_nodes=n_nodes,
        indptr=indptr,
        indices=adj_dst.astype(np.int32, copy=False),
        node_attributes=node_attributes,
        edge_attributes=adj_edge_attributes,
    )


def _normalize_node_attributes(
    n_nodes: int,
    node_attributes: Optional[Mapping[str, Sequence[Any]]],
) -> Optional[Dict[str, np.ndarray]]:
    if node_attributes is None:
        return None
    normalized: Dict[str, np.ndarray] = {}
    for name, values in node_attributes.items():
        array = np.asarray(values)
        if array.ndim != 1 or array.shape[0] != n_nodes:
            raise ValueError(
                f"Node attribute `{name}` must be a 1D array with {n_nodes} values."
            )
        normalized[str(name)] = array
    return normalized


def _normalize_edge_attributes(
    expected_edges: int,
    edge_attributes: Optional[Mapping[str, Sequence[Any]]],
) -> Optional[Dict[str, np.ndarray]]:
    if edge_attributes is None:
        return None
    normalized: Dict[str, np.ndarray] = {}
    for name, values in edge_attributes.items():
        array = np.asarray(values)
        if array.ndim != 1 or array.shape[0] != expected_edges:
            raise ValueError(
                f"Edge attribute `{name}` must be a 1D array with {expected_edges} values."
            )
        normalized[str(name)] = array
    return normalized


def _has_exactly_one_self_loop_per_node(graph: CSRGraph) -> bool:
    for node in range(graph.n_nodes):
        row = graph.row(node)
        if np.count_nonzero(row == node) != 1:
            return False
    return True


def _normalize_csr_graph(graph: CSRGraph) -> CSRGraph:
    src, dst = [], []
    edge_attributes = None
    if graph.edge_attributes is not None:
        edge_attributes = {name: [] for name in graph.edge_attributes}
    for node in range(graph.n_nodes):
        start = int(graph.indptr[node])
        end = int(graph.indptr[node + 1])
        row = graph.indices[start:end]
        for local_idx, neighbor in enumerate(row.tolist()):
            if node <= neighbor:
                src.append(node)
                dst.append(int(neighbor))
                if edge_attributes is not None:
                    edge_index = start + local_idx
                    for name, values in edge_attributes.items():
                        values.append(float(graph.edge_attributes[name][edge_index]))

    normalized_edge_attributes = None
    if edge_attributes is not None:
        normalized_edge_attributes = {
            name: np.asarray(values, dtype=np.float64)
            for name, values in edge_attributes.items()
        }

    return from_edge_index(
        n_nodes=graph.n_nodes,
        src=np.asarray(src, dtype=np.int64),
        dst=np.asarray(dst, dtype=np.int64),
        node_attributes=graph.node_attributes,
        edge_attributes=normalized_edge_attributes,
    )
