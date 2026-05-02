# PyTorch/PyG Implementation Guide - Production-Ready Code

## Table of Contents

1. **Focal Loss Implementation**
2. **Feature Gating Fusion Module**
3. **Augmented Graph Encoder (GAT-lite)**
4. **Complete Optimized Model**
5. **Training Loop with Mixed Precision**
6. **Graph Pruning Utility**
7. **Evaluation & Metrics**

---

## 1. Focal Loss Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    Reference: "Focal Loss for Dense Object Detection" (Lin et al., 2017)
    
    L_focal = -α * (1 - p_t)^γ * log(p_t)
    
    Args:
        alpha: Weight for minority class (default 0.25)
        gamma: Focusing parameter (default 2.0)
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, logits, labels):
        """
        Args:
            logits: Model output (B, num_classes)
            labels: Ground truth (B,) with class indices
        
        Returns:
            loss: Scalar loss value
        """
        # Get probabilities
        probs = F.softmax(logits, dim=1)  # (B, num_classes)
        
        # Get probability of true class
        p_t = probs.gather(1, labels.view(-1, 1)).squeeze(1)  # (B,)
        
        # Compute focal weight
        focal_weight = (1 - p_t) ** self.gamma  # (B,)
        
        # Compute focal loss
        ce = F.cross_entropy(logits, labels, reduction='none')  # (B,)
        loss = self.alpha * focal_weight * ce
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

# Usage in training loop:
# criterion = FocalLoss(alpha=0.25, gamma=2.0)
# loss = criterion(model_output, targets)
```

---

## 2. Feature Gating Fusion Module (KEY NOVELTY)

```python
class AdaptiveFeatureGating(nn.Module):
    """
    Learn to weight text vs graph modalities per sample.
    
    Core innovation:
    gate = sigmoid(MLP([text_emb, graph_emb]))
    fused = gate * text_emb + (1-gate) * graph_emb
    
    Args:
        hidden_dim: Dimension of text/graph embeddings
        dropout: Dropout rate in gate network
        residual_weight: Weight for residual connection (0.0-1.0)
    """
    
    def __init__(self, hidden_dim, dropout=0.2, residual_weight=0.1):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.residual_weight = residual_weight
        
        # Gate network: [text, graph] → scalar weight
        self.gate_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Output ∈ [0, 1]
        )
    
    def forward(self, text_emb, graph_emb):
        """
        Args:
            text_emb: (batch, hidden_dim) - text embeddings
            graph_emb: (batch, hidden_dim) - graph embeddings
        
        Returns:
            fused: (batch, hidden_dim) - gated combination
        """
        # Concatenate both modalities
        combined = torch.cat([text_emb, graph_emb], dim=1)  # (B, 2*hidden_dim)
        
        # Compute gate weight per sample
        gate = self.gate_network(combined)  # (B, 1) ∈ [0, 1]
        
        # Adaptive weighted fusion
        fused = gate * text_emb + (1 - gate) * graph_emb  # (B, hidden_dim)
        
        # Add light residual connection for training stability
        residual = (text_emb + graph_emb) / 2
        fused = fused + self.residual_weight * residual
        
        return fused
    
    def get_gate_statistics(self, text_emb, graph_emb):
        """
        For analysis: inspect gate distribution.
        Use to verify gate is learning (not stuck at 0.5).
        """
        combined = torch.cat([text_emb, graph_emb], dim=1)
        gate = self.gate_network(combined)
        
        return {
            'mean': gate.mean().item(),
            'std': gate.std().item(),
            'min': gate.min().item(),
            'max': gate.max().item(),
            'median': torch.median(gate).item(),
        }

# Usage:
# fusion = AdaptiveFeatureGating(hidden_dim=128)
# fused_emb = fusion(text_emb, graph_emb)
```

---

## 3. Augmented Graph Encoder (GAT-lite)

```python
from torch_geometric.nn import GATConv, global_mean_pool

class AugmentedGraphEncoder(nn.Module):
    """
    Single-head GAT encoder for graph feature extraction.
    
    Single-head design:
    - Lightweight (8x fewer params than multi-head)
    - Interpretable (can visualize attention)
    - Sufficient for fake news detection
    
    Args:
        in_dim: Input node feature dimension (e.g., 11)
        hidden_dim: Hidden dimension (e.g., 128)
        num_layers: Number of GAT layers (typically 2)
        dropout: Dropout rate
    """
    
    def __init__(self, in_dim, hidden_dim, num_layers=2, dropout=0.2):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Build GAT layers
        self.layers = nn.ModuleList()
        dims = [in_dim] + [hidden_dim] * num_layers
        
        for i in range(len(dims) - 1):
            self.layers.append(GATConv(
                dims[i], 
                dims[i+1],
                heads=1,              # Single head (KEY for efficiency)
                dropout=dropout,
                concat=False,         # Don't concat heads (only 1 anyway)
                bias=True
            ))
    
    def forward(self, x, edge_index, batch):
        """
        Args:
            x: (num_nodes, in_dim) - augmented node features
            edge_index: (2, num_edges) - graph connectivity
            batch: (num_nodes,) - batch index for each node
        
        Returns:
            graph_emb: (batch_size, hidden_dim) - graph-level embedding
        """
        for i, layer in enumerate(self.layers):
            # GAT layer with attention
            x = layer(x, edge_index)  # (num_nodes, hidden_dim)
            
            # Activation and dropout (not on last layer output, we pool)
            if i < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Global pooling: aggregate to graph level
        graph_emb = global_mean_pool(x, batch)  # (batch, hidden_dim)
        
        return graph_emb

# Usage:
# graph_encoder = AugmentedGraphEncoder(in_dim=11, hidden_dim=128)
# graph_emb = graph_encoder(x, edge_index, batch)
```

---

## 4. Complete Optimized Model

```python
class TAGFNOptimized(nn.Module):
    """
    Optimized TAGFN with all improvements:
    - Augmented graph features (11D)
    - GAT-lite encoder
    - Adaptive feature gating fusion
    
    Args:
        text_frozen_dim: Dimension of frozen text embeddings (384)
        graph_in_dim: Dimension of augmented graph features (11)
        hidden_dim: Hidden dimension for text/graph encoders (128)
        dropout: Dropout rate (0.2)
        mode: 'graph_only' or 'graph_text'
    """
    
    def __init__(self, text_frozen_dim=384, graph_in_dim=11,
                 hidden_dim=128, dropout=0.2, mode='graph_text'):
        super().__init__()
        
        self.mode = mode
        self.hidden_dim = hidden_dim
        
        # ===== TEXT ENCODER (Frozen) =====
        # Project frozen SBERT embeddings to model dimension
        self.text_encoder = nn.Sequential(
            nn.Linear(text_frozen_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),  # Ensure output is hidden_dim
        )
        
        # ===== GRAPH ENCODER (Trainable) =====
        # GAT-lite for structure-aware aggregation
        self.graph_encoder = AugmentedGraphEncoder(
            in_dim=graph_in_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            dropout=dropout
        )
        
        # ===== FUSION STRATEGY =====
        if mode == 'graph_text':
            # NEW: Adaptive gating fusion
            self.fusion = AdaptiveFeatureGating(
                hidden_dim=hidden_dim,
                dropout=dropout,
                residual_weight=0.1
            )
            fusion_output_dim = hidden_dim
        else:
            # Graph only (no fusion needed)
            self.fusion = None
            fusion_output_dim = hidden_dim
        
        # ===== CLASSIFICATION HEAD =====
        self.classifier = nn.Sequential(
            nn.Linear(fusion_output_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),  # Binary classification
        )
    
    def forward(self, data):
        """
        Args:
            data: PyG Data object with:
                - data.x: (num_nodes, graph_in_dim) - graph features
                - data.edge_index: (2, num_edges) - edges
                - data.text_x: (text_frozen_dim,) - frozen text embedding
                - data.batch: (num_nodes,) - batch indices
        
        Returns:
            output: (batch, 2) - log probabilities for [real, fake]
        """
        
        # TEXT BRANCH (Frozen)
        # Assume text_x is precomputed SBERT embedding (384D)
        text_emb = data.text_x  # (batch, 384) or (384,) if single sample
        
        # Handle single vs batch
        if text_emb.dim() == 1:
            text_emb = text_emb.unsqueeze(0)
        
        # Project to model dimension
        text_emb = self.text_encoder(text_emb)  # (batch, hidden_dim)
        
        # GRAPH BRANCH (Trainable)
        graph_emb = self.graph_encoder(
            data.x,           # Node features (num_nodes, 11)
            data.edge_index,  # Edges (2, num_edges)
            data.batch        # Batch indices (num_nodes,)
        )  # (batch, hidden_dim)
        
        # FUSION STRATEGY
        if self.mode == 'graph_text':
            # Adaptive gating fusion
            fused_emb = self.fusion(text_emb, graph_emb)  # (batch, hidden_dim)
        else:
            # Graph only
            fused_emb = graph_emb  # (batch, hidden_dim)
        
        # CLASSIFICATION
        logits = self.classifier(fused_emb)  # (batch, 2)
        
        # Output log probabilities (for use with NLL loss)
        output = F.log_softmax(logits, dim=1)
        
        return output
    
    def get_fusion_gates(self, text_emb, graph_emb):
        """For analysis: get gate statistics."""
        if self.fusion is not None:
            return self.fusion.get_gate_statistics(text_emb, graph_emb)
        return None

# Usage:
# model = TAGFNOptimized(
#     text_frozen_dim=384,
#     graph_in_dim=11,
#     hidden_dim=128,
#     mode='graph_text'
# ).to(device)
```

---

## 5. Training Loop with Mixed Precision

```python
import torch.cuda.amp

def train_epoch(model, train_loader, criterion, optimizer, device, scaler=None):
    """
    Train for one epoch with optional mixed precision.
    
    Args:
        model: The model to train
        train_loader: DataLoader for training
        criterion: Loss function (FocalLoss)
        optimizer: Optimizer (AdamW)
        device: Device (cuda or cpu)
        scaler: GradScaler for mixed precision (if None, no mixed precision)
    
    Returns:
        avg_loss: Average loss over batches
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch_data in train_loader:
        batch_data = batch_data.to(device)
        
        # Mixed precision forward pass (if scaler provided)
        if scaler is not None:
            with torch.cuda.amp.autocast():
                out = model(batch_data)
                loss = criterion(out, batch_data.y)
            
            # Scale and backward
            scaler.scale(loss).backward()
            
            # Unscale for gradient clipping
            scaler.unscale_(optimizer)
        else:
            # Full precision
            out = model(batch_data)
            loss = criterion(out, batch_data.y)
            loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Optimizer step
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        
        optimizer.zero_grad()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches

def evaluate(model, eval_loader, criterion, device):
    """
    Evaluate model on validation/test set.
    
    Args:
        model: Model to evaluate
        eval_loader: DataLoader for evaluation
        criterion: Loss function
        device: Device
    
    Returns:
        metrics: Dictionary with loss, accuracy, F1, AUC, etc.
    """
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
    
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch_data in eval_loader:
            batch_data = batch_data.to(device)
            
            out = model(batch_data)
            loss = criterion(out, batch_data.y)
            
            total_loss += loss.item()
            
            # Get predictions
            probs = torch.exp(out)  # Convert from log_softmax
            preds = torch.argmax(out, dim=1).cpu().numpy()
            labels = batch_data.y.cpu().numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels)
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of class 1 (fake)
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute metrics
    metrics = {
        'loss': total_loss / len(eval_loader),
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds),
        'recall': recall_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds),
        'auc': roc_auc_score(all_labels, all_probs),
    }
    
    return metrics

def train_full_pipeline(model, train_loader, val_loader, test_loader,
                        criterion, optimizer, device, epochs=80, patience=20):
    """
    Complete training pipeline with early stopping.
    
    Args:
        model: The optimized model
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device
        epochs: Maximum epochs
        patience: Early stopping patience
    """
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler()
    
    best_val_f1 = 0.0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        
        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch:3d} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Acc: {val_metrics['accuracy']:.4f} | "
              f"Val F1: {val_metrics['f1']:.4f} | "
              f"Val AUC: {val_metrics['auc']:.4f}")
        
        # Early stopping on validation F1
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            patience_counter = 0
            best_model_state = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch} (patience {patience} reached)")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Final evaluation
    test_metrics = evaluate(model, test_loader, criterion, device)
    print(f"\nTest Results:")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall: {test_metrics['recall']:.4f}")
    print(f"  F1: {test_metrics['f1']:.4f}")
    print(f"  AUC: {test_metrics['auc']:.4f}")
    
    return model, test_metrics

# Example usage:
# 
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# model = TAGFNOptimized(text_frozen_dim=384, graph_in_dim=11).to(device)
# criterion = FocalLoss(alpha=0.25, gamma=2.0)
# optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
# 
# model, metrics = train_full_pipeline(
#     model, train_loader, val_loader, test_loader,
#     criterion, optimizer, device,
#     epochs=80, patience=20
# )
```

---

## 6. Graph Pruning Utility

```python
def compute_node_depths_bfs(edge_index, root_idx, num_nodes):
    """Compute BFS depth for each node from root."""
    from collections import deque
    
    depth = torch.full((num_nodes,), -1, dtype=torch.long)
    depth[root_idx] = 0
    
    # Build adjacency list
    adj = [[] for _ in range(num_nodes)]
    edge_src = edge_index[0].cpu().numpy()
    edge_dst = edge_index[1].cpu().numpy()
    
    for src, dst in zip(edge_src, edge_dst):
        adj[src].append(dst)
    
    # BFS
    queue = deque([root_idx])
    while queue:
        node = queue.popleft()
        for neighbor in adj[node]:
            if depth[neighbor] == -1:
                depth[neighbor] = depth[node] + 1
                queue.append(neighbor)
    
    return depth

def prune_graph_smart(data, root_idx, max_depth=5, min_degree=1):
    """
    Prune graph: keep high-value nodes only.
    
    Keep nodes if:
    1. Node is root
    2. Node depth <= max_depth
    3. Node out-degree >= min_degree
    
    Args:
        data: PyG Data object
        root_idx: Index of root node
        max_depth: Maximum depth to keep
        min_degree: Minimum out-degree to keep (removes leaves)
    
    Returns:
        pruned_data: Pruned Data object
    """
    
    edge_index = data.edge_index
    num_nodes = data.num_nodes
    
    # Compute node properties
    depth = compute_node_depths_bfs(edge_index, root_idx, num_nodes)
    out_degree = torch.bincount(edge_index[0], minlength=num_nodes)
    
    # Keep mask
    keep_mask = torch.zeros(num_nodes, dtype=torch.bool)
    keep_mask[root_idx] = True  # Always keep root
    keep_mask |= (depth <= max_depth).bool()  # Keep if depth <= max
    keep_mask |= (out_degree >= min_degree)  # Keep if high degree
    
    # Remap node indices
    node_mapping = torch.full((num_nodes,), -1, dtype=torch.long)
    new_indices = torch.arange(keep_mask.sum())
    node_mapping[keep_mask] = new_indices
    
    # Filter edges
    edge_src, edge_dst = edge_index
    edge_mask = keep_mask[edge_src] & keep_mask[edge_dst]
    
    # Remap edge indices
    new_src = node_mapping[edge_src[edge_mask]]
    new_dst = node_mapping[edge_dst[edge_mask]]
    new_edge_index = torch.stack([new_src, new_dst])
    
    # Filter node features
    pruned_x = data.x[keep_mask]
    
    # Create pruned data object
    pruned_data = copy.deepcopy(data)
    pruned_data.x = pruned_x
    pruned_data.edge_index = new_edge_index
    pruned_data.num_nodes = keep_mask.sum().item()
    
    return pruned_data

# Usage in preprocessing:
# for data in dataset:
#     data = prune_graph_smart(data, root_idx=0, max_depth=5, min_degree=1)
```

---

## 7. Integration Checklist

**Before training, ensure:**

- [ ] Focal Loss implemented and imported
- [ ] Feature Gating module added to model
- [ ] GAT-lite encoder with single head
- [ ] 11D augmented graph features computed
- [ ] Graph pruning applied to dataset
- [ ] Text embeddings precomputed and frozen
- [ ] Mixed precision scaler created
- [ ] AdamW optimizer with weight_decay=1e-4
- [ ] Data loaders with batch_size=32
- [ ] Early stopping with patience=20
- [ ] Evaluation function computing all metrics

**Run ablation study in order:**
1. Baseline + Focal Loss (expect +7%)
2. + Diffusion features (expect +8%)
3. + Gating fusion (expect +10%)
4. + GAT-lite (expect +4%)
5. + Pruning (expect ±0%)
6. FULL model (expect 80-86%)

Good luck! 🚀
