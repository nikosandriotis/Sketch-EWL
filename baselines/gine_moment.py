"""
GINE-moment: second-moment-aware variant of the GINE contrastive baseline.

  (a) the per-edge attribute becomes 2-dimensional ``[p, p*(1-p)]`` (existence
      probability + per-edge existence variance), fed through the same edge
      encoder GINEConv already uses; and
  (b) each node's initial feature ``degree`` is concatenated with its precomputed
      possible-world moments, giving ``x = [degree, mu_v, var_v]`` where
          mu_v  = sum_u p_uv            (expected degree, 1st moment)
          var_v = sum_u p_uv*(1-p_uv)   (PWS degree variance, 2nd moment).

The original ``GINEEmbedder`` is untouched and remains runnable for comparison.
"""

from typing import List

import torch
from torch_geometric.data import Data

from gine import GINEEmbedder


class GINEMomentEmbedder(GINEEmbedder):
    """GINE contrastive baseline + explicit possible-world node moments.

    Node features are ``[degree, mu_v, var_v]`` (num_node_features=3) and edge
    features are ``[p, p*(1-p)]`` (num_edge_features=2). Everything else — the
    encoder, projection head, NT-Xent loss, training loop — is inherited
    unchanged from :class:`GINEEmbedder`.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 3,
        epochs: int = 100,
        lr: float = 0.001,
        batch_size: int = 64,
        temperature: float = 0.5,
        device: str = 'cpu',
        seed: int = 42,
    ):
        super().__init__(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_edge_features=2,   # [p, p*(1-p)]
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            temperature=temperature,
            device=device,
            seed=seed,
            num_node_features=3,   # [degree, mu_v, var_v]
        )

    def _convert_graphs(self, graphs) -> List[Data]:
        """Convert to PyG with 2-d edge attrs and layer-0 node moments.

        Fast CSR path only (the experiment suite always passes CSRGraphs to the
        GNN baselines). Falls back to the base networkx path otherwise, which
        already emits ``[prob, var]`` edge attrs when num_edge_features==2 — but
        that path lacks node moments, so we require CSR here for correctness."""
        from pyg_convert import csr_to_pyg_moment, is_csr_list
        if is_csr_list(graphs):
            return [csr_to_pyg_moment(g) for g in graphs]
        raise NotImplementedError(
            "GINEMomentEmbedder needs CSRGraph inputs to precompute node moments; "
            "the networkx path does not carry [mu_v, var_v].")

    def _augment_graph(self, data: Data) -> Data:
        """Probability-aware edge drop, then recompute node moments on the view.

        The base augmentation samples one keep/drop decision per undirected edge
        and returns the surviving edges with x = data.x (the FULL-graph features).
        Because edges were dropped, mu_v/var_v computed on the full graph no
        longer match this view, so we recompute columns 1 and 2 from the
        surviving edges. The degree column (0) is left as-is, matching how the
        base view treats its synthetic degree feature under augmentation.

        Consistency note: var_v = sum p(1-p) is maximised at p=0.5 and -> 0 as
        p -> 0/1; isolated nodes (all incident edges dropped) get mu_v = var_v = 0.
        """
        aug = super()._augment_graph(data)

        x = aug.x.clone()
        n = x.size(0)
        mu = x.new_zeros(n)
        var = x.new_zeros(n)

        ea = aug.edge_attr
        if ea is not None and ea.numel() > 0:
            src = aug.edge_index[0]
            p = ea[:, 0]
            mu.index_add_(0, src, p)
            var.index_add_(0, src, p * (1.0 - p))

        x[:, 1] = mu
        x[:, 2] = var

        return Data(
            x=x,
            edge_index=aug.edge_index,
            edge_attr=aug.edge_attr,
            num_nodes=aug.num_nodes,
        )
