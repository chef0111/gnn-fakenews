import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, BatchNorm


class GATLiteEncoder(nn.Module):
    """
    Enhanced Graph Attention Network encoder for cascade graphs.
    
    Design:
        - Single-head attention with 4 GAT layers (deeper architecture)
        - Batch normalization for training stability
        - Global mean pooling to graph-level representation
        - Skip connections for better gradient flow
    
    Improvements:
        - More layers (4 instead of 2) for better feature extraction
        - Batch normalization reduces internal covariate shift
        - Dropout for regularization
        - Residual connections in wider layers
    
    Args:
        in_dim: Input node feature dimension (11D for augmented features)
        hidden_dim: Hidden/output dimension
        dropout: Dropout rate
    """
    
    def __init__(self, in_dim, hidden_dim, dropout=0.3):
        super().__init__()
        
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        
        # GAT Layer 1: in_dim → hidden_dim
        self.gat1 = GATConv(
            in_channels=in_dim,
            out_channels=hidden_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.bn1 = BatchNorm(hidden_dim)
        
        # GAT Layer 2: hidden_dim → hidden_dim
        self.gat2 = GATConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.bn2 = BatchNorm(hidden_dim)
        
        # GAT Layer 3: hidden_dim → hidden_dim (deeper network)
        self.gat3 = GATConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.bn3 = BatchNorm(hidden_dim)
        
        # GAT Layer 4: hidden_dim → hidden_dim (even deeper)
        self.gat4 = GATConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.bn4 = BatchNorm(hidden_dim)
    
    def forward(self, x, edge_index, batch):
        """
        Encode graph cascade to fixed-size representation.
        
        Args:
            x: Node features (num_nodes, in_dim)
            edge_index: Edge indices (2, num_edges)
            batch: Batch indices for pooling (num_nodes,)
        
        Returns:
            graph_emb: Graph-level embedding (batch_size, hidden_dim)
        """
        # Layer 1
        x = self.gat1(x, edge_index)  # (num_nodes, hidden_dim)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Layer 2 with residual connection
        x_res = x
        x = self.gat2(x, edge_index)  # (num_nodes, hidden_dim)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = x + x_res  # Residual connection
        
        # Layer 3 with residual connection
        x_res = x
        x = self.gat3(x, edge_index)  # (num_nodes, hidden_dim)
        x = self.bn3(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = x + x_res  # Residual connection
        
        # Layer 4 with residual connection
        x_res = x
        x = self.gat4(x, edge_index)  # (num_nodes, hidden_dim)
        x = self.bn4(x)
        x = F.relu(x)
        x = x + x_res  # Residual connection (final)
        
        # Global mean pooling: all nodes → single graph representation
        graph_emb = global_mean_pool(x, batch)  # (batch_size, hidden_dim)
        
        return graph_emb
