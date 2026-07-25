"""
PNA (Principal Neighbourhood Aggregation) baseline for Uncertain Graphs.

PNA's aggregators are {mean, min, max, std}
(Corso et al., NeurIPS 2020) — the std aggregator computes the dispersion of the
neighbour *message vectors*, not Sum p(1-p); we therefore hand the GNN E-WL's
variance statistic explicitly as an edge feature, the most favourable setting.

Design: identical to gine.GINEEmbedder (same unsupervised NT-Xent
contrastive objective, same probability-aware edge augmentation, same degree node
feature, same fit/get_embedding/infer interface, same global_add_pool readout of
concatenated per-layer node embeddings). The ONLY differences are:
  (1) PNAConv (multi-aggregator) replaces GINEConv, and
  (2) PNAConv needs an in-degree histogram computed from the TRAINING graphs
      (inductive-safe: computed in fit() on train graphs only).
"""

import os
import sys
import importlib
import numpy as np
import networkx as nx
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.utils import degree

# Reuse the exact contrastive loss used by the GINE baseline so the objective is
# byte-identical across the two GNN baselines.
from gine import nt_xent_loss


# ── PNAConv import: cloned reference repo first, PyG built-in fallback ─────────
def _load_pnaconv():
    """Return (PNAConv class, source string). Try the cloned repo, then PyG."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.normpath(
        os.path.join(here, "..", "third_party", "pna"))  # Sketch-EWL/third_party/pna
    if os.path.isdir(os.path.join(repo_root, "models", "pytorch_geometric")):
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        try:
            mod = importlib.import_module("models.pytorch_geometric.pna")
            return mod.PNAConv, f"cloned reference repo ({repo_root})"
        except Exception as e:  # torch_scatter missing, etc.
            print(f"  [PNA] cloned repo import failed ({e}); falling back to PyG built-in")
    from torch_geometric.nn import PNAConv as PyGPNAConv
    return PyGPNAConv, "torch_geometric.nn.PNAConv (built-in)"


PNAConv, _PNA_SOURCE = _load_pnaconv()

# PNA defaults (the canonical configuration from Corso et al. / the PyG example).
DEFAULT_AGGREGATORS = ["mean", "min", "max", "std"]
DEFAULT_SCALERS = ["identity", "amplification", "attenuation"]


class PNAEncoder(nn.Module):
    """PNA encoder: degree node feature -> L PNAConv layers -> concat -> add-pool."""

    def __init__(self, deg: torch.Tensor, num_node_features: int = 1,
                 num_edge_features: int = 2, hidden_dim: int = 64, num_layers: int = 3,
                 aggregators=None, scalers=None):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        aggregators = aggregators or DEFAULT_AGGREGATORS
        scalers = scalers or DEFAULT_SCALERS

        self.node_encoder = nn.Linear(num_node_features, hidden_dim)
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers):
            conv = PNAConv(
                in_channels=hidden_dim, out_channels=hidden_dim,
                aggregators=aggregators, scalers=scalers, deg=deg,
                edge_dim=num_edge_features, towers=1, pre_layers=1, post_layers=1,
                divide_input=False)
            self.convs.append(conv)
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

    def forward(self, x, edge_index, edge_attr, batch=None):
        x = self.node_encoder(x)
        layer_outputs = []
        for conv, bn in zip(self.convs, self.batch_norms):
            x = conv(x, edge_index, edge_attr)
            x = bn(x)
            x = F.relu(x)
            layer_outputs.append(x)
        x = torch.cat(layer_outputs, dim=-1)
        if batch is not None:
            x = global_add_pool(x, batch)
        return x


class BaselinePNA(nn.Module):
    """PNA encoder + projection head for contrastive learning (mirrors BaselineGINE)."""

    def __init__(self, deg, num_node_features=1, num_edge_features=2,
                 hidden_dim=64, num_layers=3, projection_dim=64,
                 aggregators=None, scalers=None):
        super().__init__()
        self.encoder = PNAEncoder(
            deg, num_node_features, num_edge_features, hidden_dim, num_layers,
            aggregators, scalers)
        encoder_dim = hidden_dim * num_layers
        self.projector = nn.Sequential(
            nn.Linear(encoder_dim, projection_dim), nn.ReLU(),
            nn.Linear(projection_dim, projection_dim))

    def forward(self, x, edge_index, edge_attr, batch=None):
        return self.encoder(x, edge_index, edge_attr, batch)

    def forward_project(self, x, edge_index, edge_attr, batch=None):
        h = self.encoder(x, edge_index, edge_attr, batch)
        return F.normalize(self.projector(h), dim=1)


class PNAEmbedder:
    """Contrastive PNA baseline for uncertain graphs. API-compatible with GINEEmbedder."""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 3,
                 num_edge_features: int = 2, epochs: int = 100, lr: float = 0.001,
                 batch_size: int = 64, temperature: float = 0.5, device: str = "cpu",
                 seed: int = 42, aggregators=None, scalers=None):
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_edge_features = num_edge_features  # 2 => feed [p, p(1-p)]
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.temperature = temperature
        self.device = torch.device(device)
        self.seed = seed
        self.aggregators = aggregators or DEFAULT_AGGREGATORS
        self.scalers = scalers or DEFAULT_SCALERS
        self.model = None
        self.data_list = None
        self._deg = None

    # ── graph conversion (mirrors GINEEmbedder._convert_graphs) ───────────────
    def _convert_graphs(self, graphs) -> List[Data]:
        from pyg_convert import csr_to_pyg, is_csr_list
        if is_csr_list(graphs):
            return [csr_to_pyg(g, self.num_edge_features) for g in graphs]
        data_list = []
        for G in graphs:
            G = nx.convert_node_labels_to_integers(G, ordering="sorted")
            edges, edge_attrs = [], []
            for u, v, data in G.edges(data=True):
                if u == v:
                    continue
                prob = float(data.get("prob", 1.0))
                if self.num_edge_features == 1:
                    feat = [prob]
                else:
                    var = float(data.get("var", prob * (1.0 - prob)))  # p(1-p)
                    feat = [prob, var]
                edges.append([u, v]); edge_attrs.append(feat)
                edges.append([v, u]); edge_attrs.append(feat)
            num_nodes = G.number_of_nodes()
            if num_nodes == 0:
                continue
            if len(edges) == 0:
                edge_index = torch.zeros((2, 0), dtype=torch.long)
                edge_attr = torch.zeros((0, self.num_edge_features), dtype=torch.float)
            else:
                edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
                edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
            degrees = [G.degree(i) for i in range(num_nodes)]
            x = torch.tensor(degrees, dtype=torch.float).unsqueeze(1)
            data_list.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                                   num_nodes=num_nodes))
        return data_list

    # ── in-degree histogram over TRAINING graphs (PNA scalers; inductive-safe) ─
    @staticmethod
    def _compute_deg(data_list: List[Data]) -> torch.Tensor:
        max_deg = 0
        degs = []
        for d in data_list:
            if d.edge_index.numel() == 0:
                deg = torch.zeros(d.num_nodes, dtype=torch.long)
            else:
                deg = degree(d.edge_index[1], num_nodes=d.num_nodes, dtype=torch.long)
            degs.append(deg)
            if deg.numel():
                max_deg = max(max_deg, int(deg.max()))
        hist = torch.zeros(max_deg + 1, dtype=torch.long)
        for deg in degs:
            hist += torch.bincount(deg, minlength=max_deg + 1)
        return hist

    # ── probability-aware augmentation (identical to GINEEmbedder) ────────────
    def _augment_graph(self, data: Data) -> Data:
        if data.edge_attr is None or data.edge_attr.numel() == 0:
            return data
        num_edges = data.edge_attr.size(0)
        probs = data.edge_attr[:, 0].clamp(0.0, 1.0)
        probs_pairs = probs.view(-1, 2)
        edge_probs = probs_pairs[:, 0]
        pair_mask = torch.rand_like(edge_probs) < edge_probs
        mask = pair_mask.repeat_interleave(2)
        if mask.sum() == 0 and num_edges > 0:
            j = torch.argmax(edge_probs)
            mask[j * 2] = True; mask[j * 2 + 1] = True
        return Data(x=data.x, edge_index=data.edge_index[:, mask],
                    edge_attr=data.edge_attr[mask], num_nodes=data.num_nodes)

    def fit(self, graphs: List[nx.Graph]):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        import time as _time
        _t_conv = _time.time()
        self.data_list = self._convert_graphs(graphs)
        self.convert_time_ = _time.time() - _t_conv   # nx -> PyG, excl. training
        self._deg = self._compute_deg(self.data_list)
        print(f"  [PNA] using {_PNA_SOURCE}; aggregators={self.aggregators}; "
              f"edge_features={self.num_edge_features}; deg_hist_size={self._deg.numel()}")

        self.model = BaselinePNA(
            deg=self._deg, num_node_features=1, num_edge_features=self.num_edge_features,
            hidden_dim=self.hidden_dim, num_layers=self.num_layers,
            aggregators=self.aggregators, scalers=self.scalers).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        for epoch in range(self.epochs):
            self.model.train()
            loader = DataLoader(self.data_list, batch_size=self.batch_size, shuffle=True)
            epoch_loss, n_batches = 0.0, 0
            for batch in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                z1 = self.model.forward_project(batch.x, batch.edge_index,
                                                batch.edge_attr, batch.batch)
                aug_list = [self._augment_graph(d) for d in batch.to_data_list()]
                aug_batch = Batch.from_data_list(aug_list).to(self.device)
                z2 = self.model.forward_project(aug_batch.x, aug_batch.edge_index,
                                                aug_batch.edge_attr, aug_batch.batch)
                loss = nt_xent_loss(z1, z2, self.temperature)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item(); n_batches += 1
            if (epoch + 1) % 20 == 0 or epoch == 0:
                print(f"    [PNA] epoch {epoch+1}/{self.epochs} loss={epoch_loss/max(n_batches,1):.4f}")

    def get_embedding(self) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self.infer_from_data_list(self.data_list)

    def infer_from_data_list(self, data_list: List[Data]) -> np.ndarray:
        self.model.eval()
        loader = DataLoader(data_list, batch_size=self.batch_size, shuffle=False)
        out = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                h = self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                out.append(h.cpu())
        return torch.cat(out, dim=0).numpy()

    def infer(self, graphs: List[nx.Graph]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self.infer_from_data_list(self._convert_graphs(graphs))
