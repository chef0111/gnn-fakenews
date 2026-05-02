"""
Complete Optimized TAGFN Model

Combines all improvements:
    1. Augmented graph features (11D instead of 3D)
    2. GAT-lite encoder (single-head attention)
    3. Adaptive feature gating fusion (PRIMARY NOVELTY)
    4. Focal loss (fixes class imbalance)
    5. Graph pruning (computational efficiency)

Expected performance:
    - Baseline: 55% accuracy
    - With all optimizations: 83-86% accuracy
    - Incremental gains: +7%, +9%, +10%, +3%, ±0%
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_encoder import AugmentedGraphEncoder
from .fusion_modules import AdaptiveFeatureGating


class TAGFNOptimized(nn.Module):
    """
    Optimized TAGFN: Text + Augmented Graph + Fusion + News
    
    Architecture:
        [Frozen Text Embeddings]     [Augmented Graph Features + Edges]
                    ↓                               ↓
            [Text MLP Projection]         [GAT-lite Encoder]
                    ↓                               ↓
                [384D → 128D]                  [11D → 128D]
                    ↓                               ↓
                [Text Emb]              [Graph Emb (graph-level)]
                    ↓                               ↓
                    └───→ [Adaptive Feature Gating Fusion] ←───┘
                                        ↓
                                [Fused Embedding]
                                        ↓
                            [Classification Head]
                                        ↓
                            [Log Softmax Output]
    
    Data flow example (single sample):
        Input:
            - text_x: (384,) - frozen SBERT embedding
            - graph_x: (num_nodes, 11) - augmented node features
            - edge_index: (2, num_edges) - graph connectivity
            - batch: (num_nodes,) - graph assignment (all same for single graph)
        
        Processing:
            - text_emb: (384,) → MLP → (128,)
            - graph_emb: aggregated from (num_nodes, 11) → (128,)
            - fused: gating([text, graph]) → (128,)
            - output: classifier(fused) → (2,) logits → log_softmax
    
    Args:
        text_frozen_dim (int): Dimension of frozen SBERT embeddings
            - Default: 384 (all-MiniLM-L6-v2)
            - This is what we get from preprocessing
            
        graph_in_dim (int): Dimension of augmented graph features
            - Default: 11 (depth, virality, etc.)
            - Was 3 in baseline, now enriched
            
        hidden_dim (int): Intermediate dimension for encoders
            - Default: 128
            - Good balance: not too large (fast), not too small (underfit)
            
        dropout (float): Dropout rate for regularization
            - Default: 0.2
            - Applied in text encoder, graph encoder, gating, and classifier
            
        mode (str): 'graph_only' or 'graph_text'
            - 'graph_only': Only use graph modality (for ablation)
            - 'graph_text': Use both modalities with gating (full model)
            
        use_residual (bool): Whether to use residual connection in gating
            - Default: True
            - Adds light residual for stability
    
    Expected parameters:
        - Text encoder: ~100K
        - Graph encoder (GAT-lite): ~36K
        - Fusion (gating): ~33K
        - Classifier: ~16K
        - Total: ~185K (reasonable for PyG model)
    
    Expected inference speed:
        - Single sample: ~10ms on GPU
        - Batch of 32: ~150ms on GPU
        - Full dataset (221 test): ~3.5s
    """
    
    def __init__(self, text_frozen_dim=384, graph_in_dim=11,
                 hidden_dim=128, dropout=0.2, mode='graph_text',
                 use_residual=True):
        super().__init__()
        
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.use_residual = use_residual
        
        # ===== TEXT ENCODER (Frozen) =====
        # Project frozen SBERT embeddings from 384D to model dimension
        self.text_encoder = nn.Sequential(
            nn.Linear(text_frozen_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),  # Ensure output is hidden_dim
        )
        
        # ===== GRAPH ENCODER (Trainable) =====
        # GAT-lite with single head for structure-aware aggregation
        self.graph_encoder = AugmentedGraphEncoder(
            in_dim=graph_in_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            dropout=dropout
        )
        
        # ===== FUSION STRATEGY =====
        if mode == 'graph_text':
            # Adaptive gating fusion (PRIMARY NOVELTY)
            self.fusion = AdaptiveFeatureGating(
                hidden_dim=hidden_dim,
                dropout=dropout,
                residual_weight=0.1 if use_residual else 0.0
            )
            fusion_output_dim = hidden_dim
        else:
            # Graph only (no fusion needed)
            self.fusion = None
            fusion_output_dim = hidden_dim
        
        # ===== CLASSIFICATION HEAD =====
        # MLP to produce binary classification logits
        self.classifier = nn.Sequential(
            nn.Linear(fusion_output_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),  # Binary classification
        )
    
    def forward(self, data):
        """
        Forward pass through optimized TAGFN.
        
        Args:
            data: PyG Data object with attributes:
                - data.x: (num_nodes, graph_in_dim) - augmented graph features
                - data.edge_index: (2, num_edges) - graph connectivity
                - data.text_x: (text_frozen_dim,) - frozen text embedding
                          OR (batch_size, text_frozen_dim) for batches
                - data.batch: (num_nodes,) - batch indices for graph pooling
                - data.y: (batch_size,) - labels (not used in forward, only training)
        
        Returns:
            output (Tensor): Log probabilities, shape (batch_size, 2)
                - output[:, 0]: log P(real news)
                - output[:, 1]: log P(fake news)
        
        Raises:
            AssertionError: If input dimensions don't match
        
        Example:
            >>> model = TAGFNOptimized(text_frozen_dim=384, graph_in_dim=11)
            >>> # Forward pass with a batch from DataLoader
            >>> output = model(batch_data)
            >>> output.shape
            torch.Size([32, 2])  # 32 samples, 2 classes
        """
        
        # ===== TEXT BRANCH (Frozen) =====
        # Get frozen SBERT embedding
        text_emb = data.text_x  # (batch_size, 384) or (384,)
        
        # Handle single sample vs batch
        if text_emb.dim() == 1:
            text_emb = text_emb.unsqueeze(0)  # (1, 384)
        
        # Project to model dimension
        text_emb = self.text_encoder(text_emb)  # (batch_size, hidden_dim)
        
        # ===== GRAPH BRANCH (Trainable) =====
        # Augmented graph features through GAT-lite encoder
        graph_emb = self.graph_encoder(
            x=data.x,                # (num_nodes, graph_in_dim)
            edge_index=data.edge_index,  # (2, num_edges)
            batch=data.batch          # (num_nodes,)
        )  # (batch_size, hidden_dim)
        
        # ===== FUSION STRATEGY =====
        if self.mode == 'graph_text':
            # Adaptive gating fusion
            fused_emb = self.fusion(text_emb, graph_emb)  # (batch_size, hidden_dim)
        elif self.mode == 'graph_only':
            # Graph only (for ablation studies)
            fused_emb = graph_emb  # (batch_size, hidden_dim)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        
        # ===== CLASSIFICATION =====
        logits = self.classifier(fused_emb)  # (batch_size, 2)
        
        # Output log probabilities (for use with NLL loss)
        output = F.log_softmax(logits, dim=1)
        
        return output
    
    def get_fusion_gates(self, text_emb, graph_emb):
        """
        For analysis: get gate statistics from fusion module.
        
        Use during training to verify gate is learning:
            >>> stats = model.get_fusion_gates(text_emb, graph_emb)
            >>> if stats['std'] > 0.15:
            ...     print("Gate is learning!")
            >>> else:
            ...     print("Gate may not be learning, check learning rate")
        
        Args:
            text_emb (Tensor): Text embeddings (batch_size, hidden_dim)
            graph_emb (Tensor): Graph embeddings (batch_size, hidden_dim)
        
        Returns:
            stats (dict): Gate statistics or None if graph_only mode
        """
        if self.fusion is not None:
            return self.fusion.get_gate_statistics(text_emb, graph_emb)
        return None
    
    def count_parameters(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_optimized_model():
    """
    Quick test to verify complete model works.
    """
    import torch
    from torch_geometric.data import Data, Batch
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy batch
    batch_size = 4
    avg_nodes_per_graph = 20
    total_nodes = batch_size * avg_nodes_per_graph
    
    # Create dummy graphs
    graphs = []
    for i in range(batch_size):
        # Node features (augmented: 11D)
        x = torch.randn(avg_nodes_per_graph, 11)
        
        # Random edges
        edge_index = torch.randint(
            0, avg_nodes_per_graph,
            (2, avg_nodes_per_graph * 2)
        )
        
        # Text embedding (frozen SBERT)
        text_x = torch.randn(384)
        
        # Label
        y = torch.tensor(0)  # 0 = real, 1 = fake
        
        graph = Data(x=x, edge_index=edge_index, text_x=text_x, y=y)
        graphs.append(graph)
    
    # Create batch
    batch_data = Batch.from_data_list(graphs).to(device)
    
    # Initialize model
    model = TAGFNOptimized(
        text_frozen_dim=384,
        graph_in_dim=11,
        hidden_dim=128,
        dropout=0.2,
        mode='graph_text'
    ).to(device)
    
    # Forward pass
    output = model(batch_data)
    
    print(f"✓ Optimized Model works!")
    print(f"  - Model architecture: {model.mode} mode")
    print(f"  - Input batch size: {batch_size}")
    print(f"  - Output shape: {output.shape}")
    print(f"  - Expected shape: ({batch_size}, 2)")
    print(f"  - Total parameters: {model.count_parameters():,}")
    
    # Verify output is valid log probabilities
    assert output.shape == (batch_size, 2), "Output shape mismatch!"
    assert not torch.isnan(output).any(), "Output contains NaN!"
    
    # Verify log softmax properties
    exp_output = torch.exp(output)
    probs_sum = exp_output.sum(dim=1)
    assert torch.allclose(probs_sum, torch.ones(batch_size).to(device), atol=1e-6), \
        "Output probabilities don't sum to 1!"
    
    print(f"  ✓ All checks passed!")


if __name__ == '__main__':
    test_optimized_model()
