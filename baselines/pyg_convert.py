"""Fast CSR -> PyG Data conversion for the GNN baselines.

Builds a torch_geometric ``Data`` directly from a ``CSRGraph`` with vectorized
numpy/torch ops, bypassing the slow per-edge networkx path in each embedder's
``_convert_graphs`` (which loops ``G.edges(data=True)`` and calls ``G.degree(i)``
n times -> hundreds of millions of Python-level ops on 100K-node graphs). The
graph data is already in CSR form, so this is essentially a relabel-free,
loop-free repack -> typically 100-1000x faster.

Matches the networkx path's SEMANTICS so the GNN inputs stay equivalent:
  * self-loops dropped. ``sketch_ewl.from_edge_index`` symmetrises AND adds one
    self-loop per node to the CSR, but the nx graph the GNNs used has none and
    ``_convert_graphs`` skips ``u==v`` -- so we mask ``row==col``.
  * undirected edges emitted as CONSECUTIVE ``[u,v],[v,u]`` pairs. The GINE/PNA
    contrastive augmentation samples one decision per undirected edge via
    ``probs.view(-1, 2)``, which assumes this exact pairing.
  * node feature = degree EXCLUDING self-loops (== nx ``G.degree`` on the
    loop-free graph) -> ``bincount`` over non-self-loop rows.
  * edge_attr = ``[prob]`` (1 feature) or ``[prob, prob*(1-prob)]`` (2, for PNA).

NOTE: the edge ORDER differs from the nx path (CSR upper-triangle order vs
``G.edges()`` order). Message aggregation is permutation-invariant, so embeddings
are unaffected in expectation; but the stochastic per-edge augmentation draws a
random number per edge, so trained GNN embeddings are STATISTICALLY EQUIVALENT,
not byte-identical, to an old nx-path run. Fresh, consistently-run experiments
are unaffected.
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from sketch_ewl.graph import CSRGraph


def is_csr_list(graphs) -> bool:
    """True if ``graphs`` is a non-empty sequence of CSRGraphs."""
    return len(graphs) > 0 and isinstance(graphs[0], CSRGraph)


def csr_to_pyg(g: CSRGraph, num_edge_features: int = 1) -> Data:
    indptr = np.asarray(g.indptr, dtype=np.int64)
    indices = np.asarray(g.indices, dtype=np.int64)
    n = int(g.n_nodes)

    row = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    col = indices
    # float64 (like the nx path's Python floats) so p(1-p) rounds identically;
    # cast to float32 only when building the tensors.
    if g.edge_attributes is not None and "prob" in g.edge_attributes:
        prob_all = np.asarray(g.edge_attributes["prob"], dtype=np.float64)
    else:
        prob_all = np.ones(col.shape[0], dtype=np.float64)

    selfmask = row == col
    nonself = ~selfmask
    r, c, p = row[nonself], col[nonself], prob_all[nonself]

    # Degree feature: match nx G.degree, which counts each self-loop as +2.
    # from_edge_index adds one self-loop per node; the CSR stores it as ONE
    # entry, so nx_degree = diff(indptr) [= real_neighbors + #self_loops]
    # + #self_loops = real_neighbors + 2*#self_loops.
    selfloop_count = np.bincount(row[selfmask], minlength=n)
    deg = (np.diff(indptr) + selfloop_count).astype(np.float32)
    x = torch.from_numpy(deg).unsqueeze(1)

    # Unique undirected edges (upper triangle), emitted as consecutive
    # [u,v],[v,u] pairs so the augmentation's view(-1, 2) pairing is correct.
    up = r < c
    uu, vv, puv = r[up], c[up], p[up]
    m = int(uu.shape[0])
    if m == 0:
        return Data(
            x=x,
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, num_edge_features), dtype=torch.float),
            num_nodes=n,
        )

    row2 = np.empty(2 * m, dtype=np.int64); row2[0::2] = uu; row2[1::2] = vv
    col2 = np.empty(2 * m, dtype=np.int64); col2[0::2] = vv; col2[1::2] = uu
    edge_index = torch.from_numpy(np.vstack([row2, col2])).long()

    prob2 = np.repeat(puv, 2)                          # float64
    if num_edge_features == 1:
        edge_attr = torch.from_numpy(
            np.ascontiguousarray(prob2.astype(np.float32))).unsqueeze(1)
    else:
        var2 = prob2 * (1.0 - prob2)                   # float64, like nx
        edge_attr = torch.from_numpy(np.ascontiguousarray(
            np.stack([prob2, var2], axis=1).astype(np.float32)))

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=n)


def csr_to_pyg_moment(g: CSRGraph) -> Data:
    """CSR -> PyG for the ``*-moment`` GNN variants (GINE-moment / InfoGraph-moment).

    Same semantics as :func:`csr_to_pyg` (self-loops dropped, undirected edges
    emitted as consecutive ``[u,v],[v,u]`` pairs, degree counts self-loops as +2
    to match nx) but adds the possible-world node moments at layer 0 and a
    fixed 2-d edge attribute:

      * ``edge_attr = [p, p*(1-p)]``  (existence prob + per-edge existence variance)
      * ``x = [degree, mu_v, var_v]`` where, over incident neighbours u of v,
            mu_v  = sum_u p_uv            (expected degree, 1st moment)
            var_v = sum_u p_uv*(1-p_uv)   (possible-world degree variance, 2nd moment)

    The per-edge existence variance p(1-p) is MAXIMISED at p=0.5 and collapses
    to 0 as p->0 or p->1; var_v is its node-wise sum. Isolated nodes (no incident
    edges) get mu_v = var_v = 0 by construction (zero-init accumulators), no NaNs.

    Only the two sufficient statistics [mu_v, var_v] enter the node features:
    the raw per-edge p is NOT leaked into x beyond these moments, so the ablation
    tests exactly the moment hypothesis.
    """
    indptr = np.asarray(g.indptr, dtype=np.int64)
    indices = np.asarray(g.indices, dtype=np.int64)
    n = int(g.n_nodes)

    row = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    col = indices
    if g.edge_attributes is not None and "prob" in g.edge_attributes:
        prob_all = np.asarray(g.edge_attributes["prob"], dtype=np.float64)
    else:
        prob_all = np.ones(col.shape[0], dtype=np.float64)

    selfmask = row == col
    nonself = ~selfmask
    r, c, p = row[nonself], col[nonself], prob_all[nonself]

    # Degree feature: identical to csr_to_pyg (self-loops count as +2).
    selfloop_count = np.bincount(row[selfmask], minlength=n)
    deg = (np.diff(indptr) + selfloop_count).astype(np.float64)

    # Node moments over incident directed edges (both [u,v] and [v,u] present in
    # the symmetric CSR, so grouping p by source row gives each node the sum over
    # its neighbours). Self-loops excluded above.
    mu = np.zeros(n, dtype=np.float64)
    var = np.zeros(n, dtype=np.float64)
    np.add.at(mu, r, p)
    np.add.at(var, r, p * (1.0 - p))

    x = torch.from_numpy(
        np.stack([deg, mu, var], axis=1).astype(np.float32))  # [N, 3]

    up = r < c
    uu, vv, puv = r[up], c[up], p[up]
    m = int(uu.shape[0])
    if m == 0:
        return Data(
            x=x,
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, 2), dtype=torch.float),
            num_nodes=n,
        )

    row2 = np.empty(2 * m, dtype=np.int64); row2[0::2] = uu; row2[1::2] = vv
    col2 = np.empty(2 * m, dtype=np.int64); col2[0::2] = vv; col2[1::2] = uu
    edge_index = torch.from_numpy(np.vstack([row2, col2])).long()

    prob2 = np.repeat(puv, 2)                           # float64
    var2 = prob2 * (1.0 - prob2)
    edge_attr = torch.from_numpy(np.ascontiguousarray(
        np.stack([prob2, var2], axis=1).astype(np.float32)))  # [E, 2]

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=n)
