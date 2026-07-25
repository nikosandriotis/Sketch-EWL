"""
InfoGraph-moment: second-moment-aware variant of the InfoGraph-GINE baseline.

  (a) the per-edge attribute becomes 2-dimensional ``[p, p*(1-p)]``, fed through
      the existing GINEConv edge encoder; and
  (b) each node's initial ``degree`` feature is concatenated with its precomputed
      possible-world moments ``x = [degree, mu_v, var_v]`` where
          mu_v  = sum_u p_uv            (expected degree, 1st moment)
          var_v = sum_u p_uv*(1-p_uv)   (PWS degree variance, 2nd moment).

The bilinear MI scoring and the local-global objective are unchanged. Because the
moments live in the node features (x), they flow naturally into BOTH the patch
(node) representations M and the pooled global representation y — no change to the
loss is needed. InfoGraph uses the graph as-is (no edge-drop augmentation), so
there is no augmented view to recompute moments on.

The original ``InfoGraphGINEEmbedder`` is untouched and remains runnable.
"""

from typing import List

from torch_geometric.data import Data

from infograph import InfoGraphGINEEmbedder


class InfoGraphGINEMomentEmbedder(InfoGraphGINEEmbedder):
    """InfoGraph-GINE + explicit possible-world node moments.

    Node features ``[degree, mu_v, var_v]`` (num_node_features=3) and edge
    features ``[p, p*(1-p)]`` (num_edge_features=2). The encoder, bilinear
    scorer, local-global MI loss, and training loop are inherited unchanged.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_gc_layers: int = 3,
        epochs: int = 100,
        lr: float = 0.001,
        batch_size: int = 64,
        device: str = 'cpu',
        seed: int = 42,
        measure: str = 'JSD',
        use_prior: bool = False,
        temperature: float = 0.1,
    ):
        super().__init__(
            hidden_dim=hidden_dim,
            num_gc_layers=num_gc_layers,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            device=device,
            seed=seed,
            measure=measure,
            use_prior=use_prior,
            temperature=temperature,
            num_node_features=3,   # [degree, mu_v, var_v]
            num_edge_features=2,   # [p, p*(1-p)]
        )

    def _convert_graphs(self, graphs) -> List[Data]:
        """Convert to PyG with 2-d edge attrs and layer-0 node moments (CSR only)."""
        from pyg_convert import csr_to_pyg_moment, is_csr_list
        if is_csr_list(graphs):
            return [csr_to_pyg_moment(g) for g in graphs]
        raise NotImplementedError(
            "InfoGraphGINEMomentEmbedder needs CSRGraph inputs to precompute node "
            "moments; the networkx path does not carry [mu_v, var_v].")
