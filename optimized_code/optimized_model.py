import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool

from optimized_code.optimized_losses import FocalLoss
from optimized_code.optimized_modules import AdaptiveFeatureGating
from optimized_code.optimized_encoder import GATLiteEncoder


class TAGFNOptimized(nn.Module):
    """
    Optimized TAGFN model combining 5 key improvements:
    
    1. Focal Loss: Handle class imbalance (-5-8% for imbalance fix)
    2. 11D Augmented Features: Diffusion-aware signals (+6-10%)
    3. Adaptive Feature Gating: Learn text/graph weighting (+10%)
    4. GAT-lite Encoder: Lightweight graph encoder (+3-5%)
    5. Graph Pruning: Remove noise nodes (memory -40-60%, ±0-2% acc)
    
    Combined Expected Improvement: 55% → 83-86%
    
    Architecture:
        - Text Branch: Frozen SBERT (384D) → MLP → 128D
        - Graph Branch: 11D augmented → GAT-lite → 128D
        - Fusion: AdaptiveFeatureGating (learnable gate)
        - Classifier: MLP (128D → 64D → 2 classes)
    
    Args:
        text_frozen_dim: Frozen SBERT embedding dimension (384)
        graph_in_dim: Augmented graph feature dimension (11)
        hidden_dim: Internal representation dimension (256 for better capacity)
        dropout: Dropout rate (0.3 for stronger regularization)
        mode: 'graph_only' or 'graph_text' (which branches to use)
    """
    
    def __init__(self, text_frozen_dim=384, graph_in_dim=11, hidden_dim=256, 
                 dropout=0.3, mode='graph_text'):
        super().__init__()
        
        self.text_frozen_dim = text_frozen_dim
        self.graph_in_dim = graph_in_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.mode = mode
        
        # ============= TEXT BRANCH (Frozen SBERT) =============
        self.text_encoder = None
        if mode == 'graph_text':
            # Frozen SBERT embeddings (384D) → trainable projection → 256D
            # 3-layer MLP for better feature transformation
            self.text_encoder = nn.Sequential(
                nn.Linear(text_frozen_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
        
        # ============= GRAPH BRANCH (GAT with 4 layers) =============
        self.graph_encoder = GATLiteEncoder(
            in_dim=graph_in_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        
        # ============= FUSION (Adaptive Gating) =============
        self.fusion = None
        if mode == 'graph_text':
            self.fusion = AdaptiveFeatureGating(
                hidden_dim=hidden_dim,
                dropout=dropout,
                residual_weight=0.1,
            )
        
        # ============= CLASSIFIER HEAD (Deeper) =============
        classifier_in_dim = hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),  # 2 classes: real, fake
        )
    
    def forward(self, data):
        """
        Forward pass for batch of graphs.
        
        Expected data attributes:
            - x: Node features (num_nodes, 11) - augmented
            - edge_index: Edge indices (2, num_edges)
            - text_x: Text embeddings (batch_size, 384) - frozen SBERT
            - batch: Batch indices for pooling (num_nodes,)
        
        Returns:
            logits: Class logits (batch_size, 2)
        """
        batch_size = data.batch.max().item() + 1 if hasattr(data, 'batch') else 1
        
        # ============= TEXT BRANCH =============
        text_emb = None
        if self.mode == 'graph_text' and hasattr(data, 'text_x'):
            # data.text_x is frozen SBERT embedding (num_nodes, 384)
            # Project to 128D
            text_node_emb = self.text_encoder(data.text_x)  # (num_nodes, 128)
            # Pool per graph using batch indices: (batch_size, 128)
            text_emb = global_mean_pool(text_node_emb, data.batch)  # (batch_size, 128)
        
        # ============= GRAPH BRANCH =============
        # Use augmented features (11D)
        graph_x = data.x if hasattr(data, 'x') else data.graph_x
        
        # GAT-lite encoding
        graph_emb = self.graph_encoder(
            x=graph_x,
            edge_index=data.edge_index,
            batch=data.batch
        )  # (batch_size, 128)
        
        # ============= FUSION =============
        if self.mode == 'graph_text' and text_emb is not None:
            # Adaptive feature gating: learn to weight text vs graph
            fused_emb = self.fusion(text_emb, graph_emb)  # (batch_size, 128)
        else:
            fused_emb = graph_emb
        
        # ============= CLASSIFIER =============
        logits = self.classifier(fused_emb)  # (batch_size, 2)
        
        return logits
    
    def count_parameters(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_fusion_gates(self, text_emb, graph_emb):
        """
        Extract gate statistics for monitoring.
        Use to verify gating is learning (not stuck at 0.5).
        """
        if self.fusion is None:
            return None
        return self.fusion.get_gate_statistics(text_emb, graph_emb)
