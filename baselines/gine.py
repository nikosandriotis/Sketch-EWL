"""
GINE (Graph Isomorphism Network with Edge features) for Uncertain Graphs

Contrastive GNN baseline for undirected uncertain graphs.
- Uses degree as synthetic node features
- Uses edge probability as edge features
- Uses GINEConv with raw edge features
- Trains with NT-Xent contrastive loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
import numpy as np
import networkx as nx
from typing import List, Optional


class GINEEncoder(nn.Module):
    """
    GINE encoder for uncertain graphs.
    
    Uses raw edge probabilities as edge features in GINEConv.
    Projects node features once, then applies GINE layers.
    """
    
    def __init__(
        self,
        num_node_features: int = 1,
        num_edge_features: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 3
    ):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        
        # Node encoder: project input features to hidden dimension
        self.node_encoder = nn.Linear(num_node_features, hidden_dim)
        
        # GINE layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(num_layers):
            # MLP for GINEConv (all layers use hidden-space MLP)
            nn_module = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            # GINEConv with raw edge features
            conv = GINEConv(nn_module, edge_dim=num_edge_features)
            bn = nn.BatchNorm1d(hidden_dim)
            
            self.convs.append(conv)
            self.batch_norms.append(bn)
    
    def forward(self, x, edge_index, edge_attr, batch=None):
        """
        Forward pass.
        
        Args:
            x: Node features [N, num_node_features]
            edge_index: Edge indices [2, E]
            edge_attr: Edge features [E, num_edge_features]
            batch: Batch assignment [N]
        
        Returns:
            h: Graph embeddings [num_graphs, num_layers * hidden_dim] if batch is not None
               else node embeddings [N, num_layers * hidden_dim]
        """
        # Encode node features to hidden dimension
        x = self.node_encoder(x)
        
        # Store embeddings from each layer
        layer_outputs = []
        
        for conv, bn in zip(self.convs, self.batch_norms):
            x = conv(x, edge_index, edge_attr)
            x = bn(x)
            x = F.relu(x)
            layer_outputs.append(x)
        
        # Concatenate multi-scale features
        x = torch.cat(layer_outputs, dim=-1)  # [N, num_layers * hidden_dim]
        
        # Global pooling to graph-level representation
        if batch is not None:
            x = global_add_pool(x, batch)
        
        return x


class BaselineGINE(nn.Module):
    """Complete GINE model with projection head for contrastive learning."""
    
    def __init__(
        self,
        num_node_features: int = 1,
        num_edge_features: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 3,
        projection_dim: int = 64
    ):
        super().__init__()
        
        self.encoder = GINEEncoder(
            num_node_features,
            num_edge_features,
            hidden_dim,
            num_layers
        )
        
        encoder_dim = hidden_dim * num_layers
        
        # Projection head for contrastive learning
        self.projector = nn.Sequential(
            nn.Linear(encoder_dim, projection_dim),
            nn.ReLU(),
            nn.Linear(projection_dim, projection_dim)
        )
    
    def forward(self, x, edge_index, edge_attr, batch=None):
        """Get graph embedding."""
        return self.encoder(x, edge_index, edge_attr, batch)
    
    def forward_project(self, x, edge_index, edge_attr, batch=None):
        """Get projected embedding for contrastive loss."""
        h = self.encoder(x, edge_index, edge_attr, batch)
        z = self.projector(h)
        return F.normalize(z, dim=1)


def nt_xent_loss(z1, z2, temperature=0.5):
    """NT-Xent contrastive loss (normalized temperature-scaled cross entropy)."""
    batch_size = z1.size(0)
    
    # Concatenate both views
    z = torch.cat([z1, z2], dim=0)  # [2*batch_size, projection_dim]
    
    # Compute similarity matrix
    sim = torch.mm(z, z.t()) / temperature  # [2*batch_size, 2*batch_size]
    
    # Mask out self-similarity
    mask = torch.eye(2 * batch_size, device=z.device).bool()
    sim = sim.masked_fill(mask, -9e15)
    
    # Positive pairs: (i, i+batch_size) and (i+batch_size, i)
    pos_sim = torch.cat([
        torch.diag(sim, batch_size),
        torch.diag(sim, -batch_size)
    ])  # [2*batch_size]
    
    # Denominator: sum over all negatives
    denom = torch.exp(sim).sum(dim=1)
    
    # Loss
    loss = -torch.log(torch.exp(pos_sim) / denom)
    return loss.mean()


class GINEEmbedder:
    """
    Contrastive GINE baseline for uncertain graphs.
    
    Uses stochastic probability-aware augmentation for contrastive learning.
    """
    
    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_edge_features: int = 1,
        epochs: int = 100,
        lr: float = 0.001,
        batch_size: int = 64,
        temperature: float = 0.5,
        device: str = 'cpu',
        seed: int = 42,
        num_node_features: int = 1
    ):
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_edge_features = num_edge_features
        # 1 = degree only (default baseline). Subclasses (GINE-moment) raise this
        # to feed extra precomputed node features; the base behaviour is unchanged.
        self.num_node_features = num_node_features
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.temperature = temperature
        self.device = torch.device(device)
        self.seed = seed
        
        self.model = None
        self.data_list = None
    
    def _convert_graphs(self, graphs) -> List[Data]:
        """Convert uncertain graphs to PyG Data with edge features.

        Fast path: build directly from CSRGraphs (vectorized). Slow path:
        per-edge networkx loop (kept for nx.Graph inputs / back-compat)."""
        from pyg_convert import csr_to_pyg, is_csr_list
        if is_csr_list(graphs):
            return [csr_to_pyg(g, self.num_edge_features) for g in graphs]

        data_list = []

        for G in graphs:
            # Relabel nodes to contiguous integers starting from 0
            G = nx.convert_node_labels_to_integers(G, ordering='sorted')
            
            edges = []
            edge_attrs = []
            
            # For each undirected edge, add both directions
            for u, v, data in G.edges(data=True):
                if u != v:  # Exclude self-loops
                    prob = float(data.get('prob', 1.0))
                    
                    if self.num_edge_features == 1:
                        feat = [prob]
                    else:
                        # Include variance as second feature
                        var = float(data.get('var', prob * (1 - prob)))
                        feat = [prob, var]
                    
                    # Add both directions for undirected edge
                    edges.append([u, v])
                    edge_attrs.append(feat)
                    edges.append([v, u])
                    edge_attrs.append(feat)
            
            num_nodes = G.number_of_nodes()
            if num_nodes == 0:
                continue
            
            if len(edges) == 0:
                edge_index = torch.zeros((2, 0), dtype=torch.long)
                edge_attr = torch.zeros((0, self.num_edge_features), dtype=torch.float)
            else:
                edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
                edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
            
            # Node features: degree
            degrees = [G.degree(i) for i in range(num_nodes)]
            x = torch.tensor(degrees, dtype=torch.float).unsqueeze(1)
            
            data = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                num_nodes=num_nodes
            )
            data_list.append(data)
        
        return data_list
    
    def _augment_graph(self, data: Data) -> Data:
        """
        Stochastic probability-aware edge augmentation.
        
        Samples undirected edge pairs together based on their probabilities.
        Since edges are stored as consecutive bidirectional pairs, we sample
        one decision per undirected edge and apply it to both directions.
        """
        if data.edge_attr is None or data.edge_attr.numel() == 0:
            return data
        
        num_edges = data.edge_attr.size(0)
        
        # Get probabilities (first edge feature)
        probs = data.edge_attr[:, 0].clamp(0.0, 1.0)
        
        # Sample per undirected edge pair (consecutive pairs in edge list)
        # Reshape to [num_undirected_edges, 2] to sample per pair
        probs_pairs = probs.view(-1, 2)  # Each row is [prob_uv, prob_vu]
        
        # Use the first edge's probability for sampling decision
        edge_probs = probs_pairs[:, 0]
        
        # Sample one decision per undirected edge
        pair_mask = torch.rand_like(edge_probs) < edge_probs
        
        # Expand mask to both directions
        mask = pair_mask.repeat_interleave(2)  # [True, True, False, False, ...]
        
        # If no edges survived but we had edges, keep the highest probability edge pair
        if mask.sum() == 0 and num_edges > 0:
            max_pair_idx = torch.argmax(edge_probs)
            mask[max_pair_idx * 2] = True
            mask[max_pair_idx * 2 + 1] = True
        
        # Create augmented data
        return Data(
            x=data.x,
            edge_index=data.edge_index[:, mask],
            edge_attr=data.edge_attr[mask],
            num_nodes=data.num_nodes
        )
    
    def fit(self, graphs: List[nx.Graph]):
        """Train GINE with contrastive learning."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        
        print(f"  Converting {len(graphs)} graphs to PyG format...")
        import time as _time
        _t_conv = _time.time()
        self.data_list = self._convert_graphs(graphs)
        self.convert_time_ = _time.time() - _t_conv   # nx -> PyG, excl. training
        print(f"  Converted {len(self.data_list)} graphs in {self.convert_time_:.1f}s")
        
        # Initialize model
        self.model = BaselineGINE(
            num_node_features=self.num_node_features,
            num_edge_features=self.num_edge_features,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers
        ).to(self.device)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        
        print(f"  Training GINE for {self.epochs} epochs...")
        
        for epoch in range(self.epochs):
            self.model.train()
            loader = DataLoader(
                self.data_list,
                batch_size=self.batch_size,
                shuffle=True
            )
            epoch_loss = 0
            num_batches = 0
            
            for batch in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                
                # View 1: Original graph with edge features
                z1 = self.model.forward_project(
                    batch.x,
                    batch.edge_index,
                    batch.edge_attr,
                    batch.batch
                )
                
                # View 2: Augmented with stochastic edge sampling
                data_list = batch.to_data_list()
                aug_list = [self._augment_graph(d) for d in data_list]
                aug_batch = Batch.from_data_list(aug_list).to(self.device)
                
                z2 = self.model.forward_project(
                    aug_batch.x,
                    aug_batch.edge_index,
                    aug_batch.edge_attr,
                    aug_batch.batch
                )
                
                # Contrastive loss
                loss = nt_xent_loss(z1, z2, self.temperature)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            if (epoch + 1) % 20 == 0 or epoch == 0:
                print(f"    Epoch {epoch+1}/{self.epochs}, Loss: {epoch_loss/max(num_batches,1):.4f}")
    
    def get_embedding(self) -> np.ndarray:
        """Get graph-level embeddings from fitted model."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        
        return self.infer_from_data_list(self.data_list)
    
    def infer_from_data_list(self, data_list: List[Data]) -> np.ndarray:
        """Internal method to get embeddings from a data list."""
        self.model.eval()
        loader = DataLoader(data_list, batch_size=self.batch_size, shuffle=False)
        
        embeddings = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                h = self.model(
                    batch.x,
                    batch.edge_index,
                    batch.edge_attr,
                    batch.batch
                )
                embeddings.append(h.cpu())
        
        return torch.cat(embeddings, dim=0).numpy()
    
    def infer(self, graphs: List[nx.Graph]) -> np.ndarray:
        """
        Compute embeddings for new graphs using the trained model.
        
        Args:
            graphs: List of NetworkX graphs to embed
            
        Returns:
            embeddings: NumPy array of shape [num_graphs, embedding_dim]
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        
        # Convert graphs to PyG format
        data_list = self._convert_graphs(graphs)
        
        # Get embeddings
        return self.infer_from_data_list(data_list)


# Backward compatibility alias
BaselineGINContrastive = GINEEmbedder
