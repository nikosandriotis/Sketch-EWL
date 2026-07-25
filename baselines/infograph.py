"""
InfoGraph-GINE: InfoGraph with GINE Encoder for Uncertain Graphs

Adapts the InfoGraph unsupervised learning framework to work with uncertain graphs
by using GINEConv which handles edge probabilities as features.

Key differences from standard InfoGraph:
- Uses GINEConv instead of GINConv (edge-aware message passing)
- Uses degree as synthetic node features
- Uses edge probability as edge features
- Uses bilinear scoring for local-global mutual information (faithful to original)

Local-Global MI Loss:
- Computes score matrix between all node-graph pairs: scores = M @ W @ y.T
- Positive pairs: nodes paired with their own graph (from batch assignment)
- Negative pairs: nodes paired with other graphs
- Supports JSD, DV, and KL divergence measures
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
import numpy as np
import networkx as nx
from typing import List, Optional, Tuple


class GINEEncoder(nn.Module):
    """
    GINE-based encoder for InfoGraph.
    
    Uses edge probabilities as edge features in message passing.
    Returns both graph-level and node-level embeddings for local-global MI.
    
    Args:
        num_node_features: Input node feature dimension (1 for degree)
        num_edge_features: Input edge feature dimension (1 for probability)
        hidden_dim: Hidden dimension for GINE layers
        num_gc_layers: Number of GINE convolution layers
    """
    
    def __init__(
        self,
        num_node_features: int = 1,
        num_edge_features: int = 1,
        hidden_dim: int = 32,
        num_gc_layers: int = 5
    ):
        super().__init__()
        self.num_gc_layers = num_gc_layers
        self.hidden_dim = hidden_dim
        
        # Node encoder to project input features to hidden dimension
        self.node_encoder = nn.Linear(num_node_features, hidden_dim)
        
        # GINE layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        for i in range(num_gc_layers):
            # 2-layer MLP for GINEConv (all layers use hidden-space MLP)
            nn_module = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            
            # GINEConv with raw edge features
            conv = GINEConv(nn_module, edge_dim=num_edge_features)
            bn = nn.BatchNorm1d(hidden_dim)
            
            self.convs.append(conv)
            self.bns.append(bn)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Node features [N, num_node_features]
            edge_index: Edge indices [2, E]
            edge_attr: Edge features [E, num_edge_features]
            batch: Batch assignment [N]
        
        Returns:
            y: Graph embeddings [num_graphs, hidden_dim * num_gc_layers]
            M: Node embeddings [N, hidden_dim * num_gc_layers]
        """
        # Encode node features to hidden dimension
        x = self.node_encoder(x)
        
        xs = []  # Store node embeddings from each layer
        
        for i in range(self.num_gc_layers):
            x = self.convs[i](x, edge_index, edge_attr)
            x = self.bns[i](x)
            x = F.relu(x)
            xs.append(x)
        
        # Concatenate node embeddings from all layers
        M = torch.cat(xs, dim=-1)  # [N, hidden_dim * num_gc_layers]
        
        # Global pooling for each layer, then concatenate
        xpool = [global_add_pool(x_layer, batch) for x_layer in xs]
        y = torch.cat(xpool, dim=-1)  # [num_graphs, hidden_dim * num_gc_layers]
        
        return y, M
    
    def get_embeddings(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get embeddings for all graphs in a DataLoader.
        
        Args:
            loader: DataLoader with graph batches
        
        Returns:
            ret: Graph embeddings [num_graphs, hidden_dim * num_gc_layers]
            y: Graph labels (for downstream evaluation)
        """
        device = next(self.parameters()).device
        ret = []
        labels = []
        
        with torch.no_grad():
            for data in loader:
                data = data.to(device)
                x, edge_index = data.x, data.edge_index
                edge_attr = data.edge_attr
                batch = data.batch
                
                # Forward pass
                y_graph, _ = self.forward(x, edge_index, edge_attr, batch)
                
                ret.append(y_graph.cpu().numpy())
                if hasattr(data, 'y') and data.y is not None:
                    labels.append(data.y.cpu().numpy())
        
        ret = np.concatenate(ret, axis=0)
        if labels:
            labels = np.concatenate(labels, axis=0)
        else:
            labels = np.zeros(len(ret))
        
        return ret, labels

class PriorDiscriminator(nn.Module):
    """
    Prior discriminator for InfoGraph.
    Ensures graph embeddings match a prior distribution (standard Gaussian).
    """
    
    def __init__(self, input_dim: int):
        super().__init__()
        self.l0 = nn.Linear(input_dim, input_dim)
        self.l1 = nn.Linear(input_dim, input_dim)
        self.l2 = nn.Linear(input_dim, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input embeddings [batch_size, input_dim]
        
        Returns:
            scores: Discriminator scores [batch_size, 1]
        """
        h = F.relu(self.l0(x))
        h = F.relu(self.l1(h))
        return torch.sigmoid(self.l2(h))


class BilinearScore(nn.Module):
    """
    Bilinear scoring module for local-global MI.
    Computes scores between all node-graph pairs.
    """
    
    def __init__(self, input_dim: int, temperature: float = 0.1):
        super().__init__()
        # Bilinear weight matrix
        self.W = nn.Parameter(torch.Tensor(input_dim, input_dim))
        nn.init.xavier_uniform_(self.W, gain=0.01)  # Smaller initialization
        self.temperature = temperature
    
    def forward(self, M: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute bilinear scores between nodes and graphs.
        
        Args:
            M: Node embeddings [N, input_dim]
            y: Graph embeddings [B, input_dim]
        
        Returns:
            scores: Score matrix [N, B]
        """
        # L2 normalize embeddings for stable scores
        M_norm = F.normalize(M, p=2, dim=1)
        y_norm = F.normalize(y, p=2, dim=1)
        
        # scores = M @ W @ y.T
        scores = torch.matmul(M_norm, self.W)
        scores = torch.matmul(scores, y_norm.t())
        
        # Scale by temperature to control score magnitudes
        return scores / self.temperature


class InfoGraphGINEModel(nn.Module):
    """
    Complete InfoGraph-GINE model for unsupervised graph representation learning.
    
    Uses local-global mutual information maximization with GINE encoder.
    """
    
    def __init__(
        self,
        hidden_dim: int = 64,
        num_gc_layers: int = 3,
        num_node_features: int = 1,
        num_edge_features: int = 1,
        temperature: float = 0.1
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_gc_layers = num_gc_layers
        self.embedding_dim = hidden_dim * num_gc_layers
        
        # GINE encoder
        self.encoder = GINEEncoder(
            num_node_features=num_node_features,
            num_edge_features=num_edge_features,
            hidden_dim=hidden_dim,
            num_gc_layers=num_gc_layers
        )
        
        # Bilinear scoring for local-global MI (with temperature scaling)
        self.score = BilinearScore(self.embedding_dim, temperature=temperature)
        
        # Prior discriminator
        self.prior_d = PriorDiscriminator(self.embedding_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Node features [N, num_node_features]
            edge_index: Edge indices [2, E]
            edge_attr: Edge features [E, num_edge_features]
            batch: Batch assignment [N]
        
        Returns:
            y: Graph embeddings [num_graphs, embedding_dim]
            M: Node embeddings [N, embedding_dim]
        """
        return self.encoder(x, edge_index, edge_attr, batch)


def get_positive_expectation(p_samples, measure, average=True):
    """
    Computes the positive part of a divergence / difference.
    From original InfoGraph/cortex_DIM.
    """
    import math
    log_2 = math.log(2.)

    if measure == 'GAN':
        Ep = - F.softplus(-p_samples)
    elif measure == 'JSD':
        Ep = log_2 - F.softplus(-p_samples)
    elif measure == 'KL':
        Ep = p_samples + 1.
    elif measure == 'DV':
        Ep = p_samples
    elif measure == 'H2':
        Ep = 1. - torch.exp(-p_samples)
    elif measure == 'W1':
        Ep = p_samples
    else:
        raise ValueError(f'Measure {measure} not supported.')

    if average:
        return Ep.mean()
    else:
        return Ep


def get_negative_expectation(q_samples, measure, average=True):
    """
    Computes the negative part of a divergence / difference.
    From original InfoGraph/cortex_DIM.
    """
    import math
    log_2 = math.log(2.)

    if measure == 'GAN':
        Eq = F.softplus(-q_samples) + q_samples
    elif measure == 'JSD':
        Eq = F.softplus(-q_samples) + q_samples - log_2
    elif measure == 'KL':
        Eq = torch.exp(q_samples)
    elif measure == 'DV':
        # Log-sum-exp for numerical stability
        Eq = torch.logsumexp(q_samples, dim=0) - math.log(q_samples.size(0))
    elif measure == 'H2':
        Eq = torch.exp(q_samples) - 1.
    elif measure == 'W1':
        Eq = q_samples
    else:
        raise ValueError(f'Measure {measure} not supported.')

    if average:
        return Eq.mean()
    else:
        return Eq


def local_global_loss(
    model: InfoGraphGINEModel,
    y: torch.Tensor,
    M: torch.Tensor,
    batch: torch.Tensor,
    measure: str = 'JSD'
) -> torch.Tensor:
    """
    Compute local-global mutual information loss.
    
    Faithful to original InfoGraph implementation:
    - Computes score matrix [N, B] using bilinear scoring
    - Creates positive/negative masks from batch assignment
    - Selects entries explicitly and computes expectations
    - Returns E_neg - E_pos
    
    Args:
        model: InfoGraph-GINE model
        y: Graph embeddings [num_graphs, embedding_dim]
        M: Node embeddings [N, embedding_dim]
        batch: Batch assignment [N]
        measure: Divergence measure ('GAN', 'JSD', 'KL', 'DV', 'H2', 'W1')
    
    Returns:
        loss: Local-global MI loss (E_neg - E_pos)
    """
    num_graphs = y.size(0)
    num_nodes = M.size(0)
    
    # Create masks [N, B]
    # pos_mask[i, j] = 1 if node i belongs to graph j
    pos_mask = F.one_hot(batch, num_classes=num_graphs).bool()
    neg_mask = ~pos_mask
    
    # Compute score matrix: res[i, j] = score(node_i, graph_j)
    # Using bilinear scoring: res = M @ W @ y.T
    res = model.score(M, y)
    
    # Select entries explicitly using boolean indexing
    pos_scores = res[pos_mask]
    neg_scores = res[neg_mask]
    
    # Compute expectations (average=True computes mean directly)
    E_pos = get_positive_expectation(pos_scores, measure, average=True)
    E_neg = get_negative_expectation(neg_scores, measure, average=True)
    
    return E_neg - E_pos


def prior_loss(model: InfoGraphGINEModel, y: torch.Tensor) -> torch.Tensor:
    """
    Compute prior matching loss.
    Ensures graph embeddings follow a standard Gaussian distribution.
    
    Args:
        model: InfoGraph-GINE model
        y: Graph embeddings [num_graphs, embedding_dim]
    
    Returns:
        loss: Prior matching loss
    """
    # Sample from prior
    prior = torch.randn_like(y)
    
    # Discriminator scores
    d_real = model.prior_d(prior)
    d_fake = model.prior_d(y)
    
    # Binary cross-entropy
    real_loss = -torch.log(d_real + 1e-8).mean()
    fake_loss = -torch.log(1 - d_fake + 1e-8).mean()
    
    return (real_loss + fake_loss) / 2


class InfoGraphGINEEmbedder:
    """
    Wrapper for training InfoGraph-GINE on uncertain graphs.
    
    Similar to GINEEmbedder but uses InfoGraph's local-global MI objective.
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
        num_node_features: int = 1,
        num_edge_features: int = 1
    ):
        self.hidden_dim = hidden_dim
        self.num_gc_layers = num_gc_layers
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.seed = seed
        self.measure = measure
        self.use_prior = use_prior
        self.temperature = temperature
        # Defaults (1 node feat = degree, 1 edge feat = prob) reproduce the
        # original InfoGraph-GINE baseline exactly. The InfoGraph-moment subclass
        # raises these to (3, 2) for [deg, mu_v, var_v] / [p, p(1-p)].
        self.num_node_features = num_node_features
        self.num_edge_features = num_edge_features
        
        self.model = None
        self.data_list = None
    
    def _convert_graphs(self, graphs) -> List[Data]:
        """Convert uncertain graphs to PyG Data with edge features.

        Fast path: build directly from CSRGraphs (vectorized). InfoGraph uses a
        single edge feature (prob). Slow path: per-edge networkx loop."""
        from pyg_convert import csr_to_pyg, is_csr_list
        if is_csr_list(graphs):
            return [csr_to_pyg(g, 1) for g in graphs]

        data_list = []

        for G in graphs:
            # Relabel nodes to integers starting from 0
            G = nx.convert_node_labels_to_integers(G, ordering='sorted')
            
            edges = []
            edge_attrs = []
            
            # For each undirected edge, add both directions
            for u, v, data in G.edges(data=True):
                if u != v:
                    prob = float(data.get('prob', 1.0))
                    # Add both directions for undirected edge
                    edges.append([u, v])
                    edge_attrs.append([prob])
                    edges.append([v, u])
                    edge_attrs.append([prob])
            
            num_nodes = G.number_of_nodes()
            if num_nodes == 0:
                continue
            
            if len(edges) == 0:
                edge_index = torch.zeros((2, 0), dtype=torch.long)
                edge_attr = torch.zeros((0, 1), dtype=torch.float)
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
    
    def fit(self, graphs: List[nx.Graph]):
        """Train InfoGraph-GINE with local-global MI objective."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        
        print(f"  Converting {len(graphs)} graphs to PyG format...")
        import time as _time
        _t_conv = _time.time()
        self.data_list = self._convert_graphs(graphs)
        self.convert_time_ = _time.time() - _t_conv   # nx -> PyG, excl. training
        print(f"  Converted {len(self.data_list)} graphs in {self.convert_time_:.1f}s")
        
        # Initialize model
        self.model = InfoGraphGINEModel(
            hidden_dim=self.hidden_dim,
            num_gc_layers=self.num_gc_layers,
            num_node_features=self.num_node_features,  # degree (+ moments)
            num_edge_features=self.num_edge_features,  # probability (+ variance)
            temperature=self.temperature
        ).to(self.device)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        
        print(f"  Training InfoGraph-GINE for {self.epochs} epochs...")
        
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
                
                # Forward pass
                y, M = self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                
                # Local-global MI loss
                loss = local_global_loss(
                    self.model, y, M, batch.batch, measure=self.measure
                )
                
                # Prior matching loss (optional)
                if self.use_prior:
                    p_loss = prior_loss(self.model, y)
                    loss = loss + 0.5 * p_loss
                
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            if (epoch + 1) % 20 == 0 or epoch == 0:
                print(f"    Epoch {epoch+1}/{self.epochs}, Loss: {epoch_loss/num_batches:.4f}")
    
    def get_embedding(self) -> np.ndarray:
        """Get graph-level embeddings from fitted model."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        
        return self.infer_from_data_list(self.data_list)
    
    def infer_from_data_list(self, data_list: List[Data]) -> np.ndarray:
        """Internal method to get embeddings from a data list."""
        self.model.eval()
        loader = DataLoader(data_list, batch_size=self.batch_size, shuffle=False)
        
        embeddings, _ = self.model.encoder.get_embeddings(loader)
        return embeddings
    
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


# For compatibility with existing code
BaselineInfoGraphGINE = InfoGraphGINEEmbedder
