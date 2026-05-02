import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveFeatureGating(nn.Module):
    """
    Adaptive Feature Gating module for learnable text/graph modality fusion.
    
    PRIMARY NOVELTY: Learn per-sample weighting of text vs graph modalities.
    
    Core Idea:
        gate = sigmoid(MLP([text_emb, graph_emb]))
        fused = gate * text_emb + (1-gate) * graph_emb
        + residual connection for stability
    
    This allows the model to learn WHEN to trust text vs graph structure
    for each individual sample.
    
    Args:
        hidden_dim: Dimension of both text and graph embeddings
        dropout: Dropout rate in gate network
        residual_weight: Weight for residual connection (0.0-1.0)
    """
    
    def __init__(self, hidden_dim, dropout=0.2, residual_weight=0.1):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.residual_weight = residual_weight
        
        # Gate network: [text_emb, graph_emb] → scalar gate
        self.gate_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Output ∈ [0, 1]
        )
    
    def forward(self, text_emb, graph_emb):
        """
        Learn weighted fusion of text and graph embeddings.
        
        Args:
            text_emb: Text branch embeddings (batch, hidden_dim)
            graph_emb: Graph branch embeddings (batch, hidden_dim)
        
        Returns:
            fused: Gated fusion (batch, hidden_dim)
        """
        # Concatenate both modalities
        combined = torch.cat([text_emb, graph_emb], dim=1)  # (B, 2*hidden_dim)
        
        # Compute gate weight per sample (learned)
        gate = self.gate_network(combined)  # (B, 1) ∈ [0, 1]
        gate = gate.squeeze(1)  # (B,)
        
        # Adaptive weighted fusion
        # When gate ≈ 1: favor text_emb
        # When gate ≈ 0: favor graph_emb
        fused = gate.unsqueeze(1) * text_emb + (1 - gate.unsqueeze(1)) * graph_emb
        
        # Add light residual connection for training stability
        residual = (text_emb + graph_emb) / 2
        fused = fused + self.residual_weight * residual
        
        return fused
    
    def get_gate_statistics(self, text_emb, graph_emb):
        """
        Extract gate distribution for analysis.
        Use to verify gate is learning properly (not stuck at 0.5).
        
        Returns:
            dict with gate statistics (mean, std, min, max, median)
        """
        combined = torch.cat([text_emb, graph_emb], dim=1)
        gate = self.gate_network(combined).squeeze(1)
        
        return {
            'mean': gate.mean().item(),
            'std': gate.std().item(),
            'min': gate.min().item(),
            'max': gate.max().item(),
            'median': torch.median(gate).item(),
        }
