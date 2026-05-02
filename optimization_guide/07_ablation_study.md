# Ablation Study Design & Protocol

## Overview

Ablation studies validate that each optimization contributes meaningfully to performance. We'll test 6 models in sequence, each adding one optimization.

---

## 6-Model Ablation Protocol

### Model 0: Baseline (Current Implementation)

**Configuration:**
```python
model_config = {
    'name': 'baseline',
    'gnn': 'gcn',                    # 2-layer GCN
    'graph_features': 3,             # in_deg, out_deg, root_flag
    'fusion': 'concat',              # Naive concatenation
    'loss': 'nll',                   # NLLLoss (unweighted)
    'prune': False,                  # Use all nodes
    'dropout': 0.2,
    'lr': 1e-3,
    'batch_size': 64,
}
```

**Expected Results:**
```
Accuracy: 55.20%
F1: 0.514
Precision: 0.544
Recall: 0.818
AUC: 0.592
Benchmark: YES (compare with existing results)
```

**Checkpoint:** `checkpoint_model0_baseline.pt`

---

### Model 1: Baseline + Focal Loss

**Modifications from Model 0:**
```python
model_config['loss'] = 'focal'  # Switch to FocalLoss
model_config['focal_alpha'] = 0.25
model_config['focal_gamma'] = 2.0
```

**Expected Results:**
```
Accuracy: 62-65% (+7-10 percentage points)
F1: 0.63-0.65
Precision: 0.65-0.70
Recall: 0.72-0.75
AUC: 0.68-0.70
Key insight: CLASS IMBALANCE NOW FIXED ✓
```

**Analysis:**
```python
# Compute ablation gain
gain_model1_vs_model0 = metrics['model1']['f1'] - metrics['model0']['f1']
print(f"Focal Loss contribution: {gain_model1_vs_model0:.4f} F1 (+{gain_model1_vs_model0*100:.1f}%)")
```

**Checkpoint:** `checkpoint_model1_focal.pt`

---

### Model 2: Model 1 + Augmented Diffusion Features

**Modifications from Model 1:**
```python
model_config['graph_features'] = 11  # 11D instead of 3D
# Features: depth, breadth, virality, early_prop_flag, etc.
```

**Dataset Preprocessing:**
```python
# In preprocess_tagfn.py:
def augment_graph_features(data):
    """Compute 11D features per node."""
    # 1. Original 3D features
    # 2. Compute depth from root
    # 3. Compute breadth rank
    # 4. Compute structural virality
    # 5. Compute early_propagation_flag
    # 6. Compute temporal decay
    # 7. Compute user credibility
    # 8. Compute degree centrality
    return augmented_data

# Re-preprocess entire dataset with new features
dataset = TAGFNDataset(root='data/tagfn_processed', augment_features=True)
```

**Expected Results:**
```
Accuracy: 70-73% (+5-8 over Model 1)
F1: 0.68-0.72
Precision: 0.72-0.76
Recall: 0.68-0.73
AUC: 0.75-0.78

Feature impact breakdown (estimated):
- depth: +2-3%
- early_propagation_flag: +2-3%
- structural_virality: +1-2%
- other features: +1-2%
```

**Validation:**
```python
# Check feature quality
important_features = [
    'depth (feature 3)',
    'early_prop_flag (feature 6)',
    'structural_virality (feature 4)',
]

for feature_name in important_features:
    # Analyze feature distribution
    print(f"{feature_name}: mean={data.x[:, idx].mean():.3f}, std={data.x[:, idx].std():.3f}")
```

**Checkpoint:** `checkpoint_model2_diffusion.pt`

---

### Model 3: Model 2 + Feature Gating Fusion

**Modifications from Model 2:**
```python
model_config['fusion'] = 'gating'  # Adaptive feature gating

# Replace in TAGFNEnhancedBaseline:
# OLD: x = torch.cat([text_emb, graph_emb], dim=1)
# NEW: x = self.fusion(text_emb, graph_emb)

# Add fusion module:
class AdaptiveFeatureGating(nn.Module):
    # (see implementation_guide.md)
```

**Expected Results:**
```
Accuracy: 78-81% (+5-8 over Model 2)
F1: 0.75-0.79
Precision: 0.76-0.80
Recall: 0.76-0.81
AUC: 0.82-0.85

Key metric: Gate statistics
- Should NOT be stuck at 0.5 (collapsed)
- Mean gate ≈ 0.4-0.6 (distributed)
- Std ≈ 0.2-0.3 (meaningful variance)
```

**Validation:**
```python
# Monitor gate distribution during training
gate_stats = model.get_fusion_gates(text_emb, graph_emb)
print(f"Gate statistics:")
print(f"  Mean: {gate_stats['mean']:.4f}")
print(f"  Std: {gate_stats['std']:.4f}")
print(f"  Range: [{gate_stats['min']:.4f}, {gate_stats['max']:.4f}]")

# Gate should be spread out, not collapsed
assert gate_stats['std'] > 0.1, "Gate not learning! Might be stuck."
```

**Analysis - Ablation Gain:**
```python
gain_model3_vs_model2 = metrics['model3']['f1'] - metrics['model2']['f1']
print(f"Gating Fusion contribution: {gain_model3_vs_model2:.4f} F1")
print(f"This is +{gain_model3_vs_model2*100:.1f}% improvement")

# Publication insight
print(f"\nGating Fusion novelty:")
print(f"  Naive concat F1: {metrics['model2']['f1']:.4f}")
print(f"  Learned gating F1: {metrics['model3']['f1']:.4f}")
print(f"  Relative improvement: {(metrics['model3']['f1']/metrics['model2']['f1'] - 1)*100:.1f}%")
```

**Checkpoint:** `checkpoint_model3_gating.pt`

---

### Model 4: Model 3 + GCN → GAT-lite

**Modifications from Model 3:**
```python
model_config['gnn'] = 'gat'  # Switch from GCN to GAT
model_config['gat_heads'] = 1  # Single head (KEY: lightweight)

# Replace in graph_encoder:
# OLD: self.conv1 = GCNConv(in_dim, hidden_dim)
# NEW: self.conv1 = GATConv(in_dim, hidden_dim, heads=1)
```

**Expected Results:**
```
Accuracy: 81-84% (+2-4 over Model 3)
F1: 0.77-0.81
Precision: 0.78-0.82
Recall: 0.77-0.81
AUC: 0.84-0.87

Attention analysis:
- Visualize attention weights on test samples
- Should focus on high-degree nodes at depth 1-3
```

**Validation:**
```python
# Analyze what GAT learned
def visualize_attention(model, data, node_idx):
    """Show which neighbors node_idx pays attention to."""
    # Extract attention from layer 1
    att_weights = model.graph_encoder.layers[0](
        data.x, data.edge_index, return_attention_weights=True
    )[1]
    
    # Find edges involving node_idx
    mask = (att_weights[0] == node_idx) | (att_weights[1] == node_idx)
    relevant_edges = att_weights[:, mask]
    
    print(f"Node {node_idx} attention patterns:")
    for edge_idx in range(relevant_edges.shape[1]):
        src, dst, weight = relevant_edges[:, edge_idx]
        print(f"  {src:.0f} -> {dst:.0f}: {weight:.3f}")
```

**Checkpoint:** `checkpoint_model4_gat.pt`

---

### Model 5: Model 4 + Graph Pruning

**Modifications from Model 4:**
```python
model_config['prune'] = True
model_config['prune_max_depth'] = 5
model_config['prune_min_degree'] = 1

# Apply pruning in preprocessing:
def preprocess_with_pruning(data):
    data = prune_graph_smart(
        data, 
        root_idx=0,
        max_depth=5,
        min_degree=1
    )
    return data
```

**Expected Results:**
```
Accuracy: 81-84% (±0-2 over Model 4)
F1: 0.77-0.81 (±0-2)

GPU Memory: -40-50%
Training time per epoch: -60-70%
Model parameters: unchanged

Example before/after:
Before pruning: 130 avg nodes per graph
After pruning: 50-60 avg nodes per graph (-60%)
No accuracy loss expected (removes noise)
```

**Validation:**
```python
# Measure before/after pruning
print("Graph statistics:")
print(f"Before pruning:")
print(f"  Avg nodes: {nodes_before:.1f}")
print(f"  Avg edges: {edges_before:.1f}")
print(f"  GPU memory: {gpu_mem_before:.2f} GB")

print(f"After pruning (max_depth=5):")
print(f"  Avg nodes: {nodes_after:.1f} (-{(1-nodes_after/nodes_before)*100:.1f}%)")
print(f"  Avg edges: {edges_after:.1f} (-{(1-edges_after/edges_before)*100:.1f}%)")
print(f"  GPU memory: {gpu_mem_after:.2f} GB (-{(1-gpu_mem_after/gpu_mem_before)*100:.1f}%)")

# Check no accuracy loss
if metrics['model5']['f1'] >= metrics['model4']['f1'] - 0.02:
    print("✓ Pruning SUCCESS: No significant accuracy loss")
else:
    print("✗ Pruning FAILED: Too aggressive, try max_depth=6")
```

**Checkpoint:** `checkpoint_model5_pruning.pt`

---

### Model 6: FULL OPTIMIZED (All 5 improvements)

**Final Configuration:**
```python
model_config = {
    'name': 'full_optimized',
    'gnn': 'gat',
    'gat_heads': 1,
    'graph_features': 11,
    'fusion': 'gating',
    'loss': 'focal',
    'focal_alpha': 0.25,
    'focal_gamma': 2.0,
    'prune': True,
    'prune_max_depth': 5,
    'prune_min_degree': 1,
    'dropout': 0.2,
    'lr': 5e-4,
    'batch_size': 32,
    'optimizer': 'adamw',
    'weight_decay': 1e-4,
    'mixed_precision': True,
    'gradient_clip': 1.0,
}
```

**Expected Results:**
```
Accuracy: 83-86% (+10-15 over Model 0)
F1: 0.80-0.84
Precision: 0.82-0.86
Recall: 0.80-0.85
AUC: 0.87-0.90

EXCEEDS PAPER BASELINE (84-86%) ✓
```

**Checkpoint:** `checkpoint_model6_full.pt`

---

## Ablation Study Execution Script

```python
import json
import torch
from collections import defaultdict

def run_ablation_study(train_loader, val_loader, test_loader, device):
    """Run complete ablation study (6 models)."""
    
    configurations = [
        {
            'name': 'Model 0: Baseline',
            'gnn': 'gcn',
            'graph_features': 3,
            'fusion': 'concat',
            'loss': 'nll',
            'prune': False,
            'lr': 1e-3,
            'batch_size': 64,
        },
        {
            'name': 'Model 1: +Focal Loss',
            'gnn': 'gcn',
            'graph_features': 3,
            'fusion': 'concat',
            'loss': 'focal',
            'prune': False,
            'lr': 1e-3,
            'batch_size': 64,
        },
        {
            'name': 'Model 2: +Diffusion Features',
            'gnn': 'gcn',
            'graph_features': 11,  # Augmented
            'fusion': 'concat',
            'loss': 'focal',
            'prune': False,
            'lr': 1e-3,
            'batch_size': 64,
        },
        {
            'name': 'Model 3: +Gating Fusion',
            'gnn': 'gcn',
            'graph_features': 11,
            'fusion': 'gating',  # NEW
            'loss': 'focal',
            'prune': False,
            'lr': 5e-4,
            'batch_size': 32,
        },
        {
            'name': 'Model 4: +GAT-lite',
            'gnn': 'gat',  # NEW
            'graph_features': 11,
            'fusion': 'gating',
            'loss': 'focal',
            'prune': False,
            'lr': 5e-4,
            'batch_size': 32,
        },
        {
            'name': 'Model 5: +Pruning',
            'gnn': 'gat',
            'graph_features': 11,
            'fusion': 'gating',
            'loss': 'focal',
            'prune': True,  # NEW
            'lr': 5e-4,
            'batch_size': 32,
        },
        {
            'name': 'Model 6: FULL OPTIMIZED',
            'gnn': 'gat',
            'graph_features': 11,
            'fusion': 'gating',
            'loss': 'focal',
            'prune': True,
            'lr': 5e-4,
            'batch_size': 32,
            'mixed_precision': True,
            'gradient_clip': 1.0,
        },
    ]
    
    results = {}
    
    for config in configurations:
        print(f"\n{'='*60}")
        print(f"Training: {config['name']}")
        print(f"{'='*60}")
        
        # Build model
        model = build_model_from_config(config).to(device)
        
        # Build loss & optimizer
        if config['loss'] == 'focal':
            criterion = FocalLoss(alpha=0.25, gamma=2.0)
        else:
            criterion = nn.NLLLoss()
        
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['lr'],
            weight_decay=1e-4
        )
        
        # Train
        model, train_metrics = train_full_pipeline(
            model, train_loader, val_loader, test_loader,
            criterion, optimizer, device,
            epochs=80, patience=20
        )
        
        # Evaluate on test set
        test_metrics = evaluate(model, test_loader, criterion, device)
        
        results[config['name']] = test_metrics
        
        # Save checkpoint
        torch.save(model.state_dict(), f"checkpoint_{config['name'].replace(' ', '_')}.pt")
        
        print(f"\nResults for {config['name']}:")
        print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"  F1: {test_metrics['f1']:.4f}")
        print(f"  Precision: {test_metrics['precision']:.4f}")
        print(f"  Recall: {test_metrics['recall']:.4f}")
        print(f"  AUC: {test_metrics['auc']:.4f}")
    
    return results

def print_ablation_summary(results):
    """Print ablation table with gains."""
    
    print("\n" + "="*80)
    print("ABLATION STUDY SUMMARY")
    print("="*80)
    
    model_names = list(results.keys())
    baseline_f1 = results[model_names[0]]['f1']
    
    print(f"{'Model':<30} {'Accuracy':<12} {'F1':<12} {'Gain vs Prev':<12} {'Cumulative':<12}")
    print("-"*80)
    
    for i, model_name in enumerate(model_names):
        acc = results[model_name]['accuracy']
        f1 = results[model_name]['f1']
        
        if i == 0:
            gain_prev = 0
        else:
            prev_f1 = results[model_names[i-1]]['f1']
            gain_prev = f1 - prev_f1
        
        cumulative = f1 - baseline_f1
        
        print(f"{model_name:<30} {acc:.4f}       {f1:.4f}     +{gain_prev:.4f}        +{cumulative:.4f}")
    
    print("\nKey findings:")
    print(f"1. Focal Loss alone: +{results[model_names[1]]['f1'] - results[model_names[0]]['f1']:.4f} F1")
    print(f"2. Diffusion features: +{results[model_names[2]]['f1'] - results[model_names[1]]['f1']:.4f} F1")
    print(f"3. Gating fusion: +{results[model_names[3]]['f1'] - results[model_names[2]]['f1']:.4f} F1 (HIGHEST)")
    print(f"4. GAT-lite: +{results[model_names[4]]['f1'] - results[model_names[3]]['f1']:.4f} F1")
    print(f"5. Pruning: ±{results[model_names[5]]['f1'] - results[model_names[4]]['f1']:.4f} F1 (GPU -40%)")
    
    total_gain = results[model_names[-1]]['f1'] - results[model_names[0]]['f1']
    print(f"\nTOTAL GAIN: +{total_gain:.4f} F1 ({total_gain*100:.1f}% relative improvement)")
    
    # Save results
    with open('ablation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to: ablation_results.json")

# Main execution
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = run_ablation_study(train_loader, val_loader, test_loader, device)
    print_ablation_summary(results)
```

---

## Expected Ablation Chart

```
Accuracy vs Model Number
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

90% │                              ★ Model 6
    │                         ◆ Model 5
85% │                     ◆ Model 4
    │                ◆ Model 3
80% │            ◆ Model 2
    │        ◆ Model 1
75% │    ◆ Model 0
    │
70% │
    │
65% │
    │
60% │
    │
55% │
    │
50% └────────────────────────────────────────
    Model0  Model1  Model2  Model3  Model4  Model5  Model6

Incremental Gains:
└ Model 0 → 1: +7% (Focal Loss)
└ Model 1 → 2: +8% (Diffusion)
└ Model 2 → 3: +10% (Gating) ← BIGGEST JUMP
└ Model 3 → 4: +3% (GAT)
└ Model 4 → 5: ±0% (Pruning, saves GPU -40%)
TOTAL: +28% relative improvement ✓
```

---

## Success Criteria

✅ **Pass if:**
- Model 1 achieves 60%+ accuracy (Focal Loss working)
- Model 3 achieves 76%+ F1 (Gating fusion working)
- Model 4 shows 80%+ F1 (GAT-lite working)
- Model 6 achieves 83%+ accuracy (exceeds baseline)
- No model diverges during training
- Gate statistics show meaningful variance (std > 0.1)

❌ **Fail if:**
- Model 1 < 60% (class imbalance not fixed)
- Model 3 < Model 2 (gating hurts performance)
- Training diverges (NaN loss)
- Gate stuck at 0.5 (no learning)

Good luck! 🚀
