# Quick Start Guide - Optimized Models

## Installation

```bash
# Navigate to optimized_models directory
cd optimized_models

# Install dependencies
pip install -r requirements_optimized.txt
```

## 1️⃣ Test Individual Modules

Run tests directly from Python to verify installation:

```bash
# Test Focal Loss
python -c "from focal_loss import test_focal_loss; test_focal_loss()"

# Test Adaptive Gating Fusion (PRIMARY NOVELTY)
python -c "from fusion_modules import test_adaptive_gating; test_adaptive_gating()"

# Test Graph Encoder (GAT-lite)
python -c "from graph_encoder import test_graph_encoder; test_graph_encoder()"

# Test Optimized Model
python -c "from optimized_model import test_optimized_model; test_optimized_model()"

# Test Graph Pruning
python -c "from graph_pruning import test_pruning; test_pruning()"

# Test Feature Augmentation (11D)
python -c "from feature_augmentation import test_feature_augmentation; test_feature_augmentation()"
```

## 2️⃣ Check All Modules Import Successfully

```bash
python -c "from optimized_models import *; print('✓ All imports successful!')"
```

## 3️⃣ Use in Your Code

### Basic Usage: Train Full Model

```python
import torch
from torch_geometric.loader import DataLoader
from optimized_models import (
    TAGFNOptimized, FocalLoss, train_full_pipeline,
    augment_dataset, prune_dataset, build_optimizer
)

# 1. Augment features (3D → 11D)
train_data = augment_dataset(train_dataset)
val_data = augment_dataset(val_dataset)
test_data = augment_dataset(test_dataset)

# 2. Optional: Prune graphs (-40% GPU memory)
train_data = prune_dataset(train_data)
val_data = prune_dataset(val_data)
test_data = prune_dataset(test_data)

# 3. Create dataloaders
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32)
test_loader = DataLoader(test_data, batch_size=32)

# 4. Build model and loss
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TAGFNOptimized(text_frozen_dim=384, graph_in_dim=11).to(device)
criterion = FocalLoss(alpha=0.25, gamma=2.0).to(device)
optimizer = build_optimizer(model, lr=5e-4, weight_decay=1e-4)

# 5. Train
model, metrics = train_full_pipeline(
    model, train_loader, val_loader, test_loader,
    criterion, optimizer, device,
    epochs=80, patience=20
)

print(f"Test Accuracy: {metrics['accuracy']:.4f}")
```

### Augment Features Only

```python
from optimized_models import augment_dataset

# Extend 3D features to 11D
augmented = augment_dataset(train_dataset)
# New features: depth, virality, early_propagation_flag, etc.
```

### Prune Graphs (GPU Savings)

```python
from optimized_models import prune_dataset, estimate_gpu_memory_savings

# Estimate savings before pruning
stats = estimate_gpu_memory_savings(train_dataset)
print(f"GPU memory savings: {stats['memory_savings_percent']:.1f}%")
print(f"Node reduction: {stats['node_reduction']:.1f}%")

# Apply pruning
pruned = prune_dataset(train_dataset, max_depth=5, min_degree=1)
```

### Ablation Study (6 Models)

```python
from optimized_models import get_ablation_model_config

# See configurations for each model
for i in range(6):
    config = get_ablation_model_config(i)
    print(f"Model {i}: {config['description']}")
    print(f"  Expected accuracy: {config['expected_accuracy']:.2%}")
    print(f"  Expected gain: +{config.get('expected_gain', 0):.2%}\n")
```

## 4️⃣ Main Components

### Modules

| Module | Purpose | Key Class |
|--------|---------|-----------|
| `focal_loss.py` | Fix class imbalance | `FocalLoss` |
| `fusion_modules.py` | Learn modality weights (PRIMARY) | `AdaptiveFeatureGating` |
| `graph_encoder.py` | GAT-lite encoder | `AugmentedGraphEncoder` |
| `optimized_model.py` | Complete model | `TAGFNOptimized` |
| `training.py` | Training pipeline | `train_full_pipeline()` |
| `graph_pruning.py` | Remove low-value nodes | `prune_graph_smart()` |
| `feature_augmentation.py` | 3D → 11D features | `augment_node_features()` |
| `config.py` | Hyperparameters | `OptimizationConfig` |

### Key Functions

```python
# Training
from optimized_models import (
    train_epoch,              # Single epoch
    evaluate,                 # Metrics computation
    train_full_pipeline,      # Complete training with early stop
    build_optimizer           # Create AdamW optimizer
)

# Data processing
from optimized_models import (
    augment_node_features,    # Add 11D features to single graph
    augment_dataset,          # Augment entire dataset
    prune_graph_smart,        # Prune single graph
    prune_dataset,            # Prune entire dataset
    estimate_gpu_memory_savings  # Analyze savings
)

# Model building
from optimized_models import (
    FocalLoss,                # Loss function
    AdaptiveFeatureGating,    # Gating module
    AugmentedGraphEncoder,    # Graph encoder
    TAGFNOptimized            # Complete model
)

# Configuration
from optimized_models import (
    get_config,               # Default config
    get_ablation_model_config # Ablation model config
)
```

## 5️⃣ Expected Performance

```
Model 0: Baseline              55% (3D + GCN + concat + NLLLoss)
Model 1: +Focal Loss           62% (+7%)
Model 2: +11D Features         71% (+9%)
Model 3: +Gating Fusion        80% (+10%) ⭐ PRIMARY NOVELTY
Model 4: +GAT-lite             83% (+3%)
Model 5: +Pruning              83% (±0% + GPU -40%)
```

## 6️⃣ File Structure

```
optimized_models/
├── focal_loss.py                  # FocalLoss implementation
├── fusion_modules.py              # AdaptiveFeatureGating
├── graph_encoder.py               # AugmentedGraphEncoder
├── optimized_model.py             # TAGFNOptimized model
├── training.py                    # Training functions
├── graph_pruning.py               # Pruning utilities
├── feature_augmentation.py        # Feature engineering
├── config.py                      # Configurations
├── __init__.py                    # Package init
├── main_training.py               # Training script
├── run_all_tests.py               # Test runner
├── README.md                      # Detailed docs
├── QUICK_START.md                 # This file
└── requirements_optimized.txt     # Dependencies
```

## 7️⃣ Common Commands

### Train Full Model (Model 5)
```bash
python main_training.py --model_num 5 --epochs 80 --batch_size 32
```

### Train Baseline Only (Model 0)
```bash
python main_training.py --model_num 0 --epochs 80
```

### Train Without Augmentation
```bash
python main_training.py --model_num 5 --no_augment
```

### Train Without Pruning
```bash
python main_training.py --model_num 5 --no_prune
```

## 8️⃣ Hyperparameters

Default recommended settings in `config.py`:

```python
from optimized_models import OptimizationConfig

config = OptimizationConfig()

# Key settings:
config.LEARNING_RATE = 5e-4       # Lower for gating stability
config.BATCH_SIZE = 32            # Quality over quantity
config.FOCAL_ALPHA = 0.25         # Weight minority class
config.FOCAL_GAMMA = 2.0          # Focusing parameter
config.EARLY_STOPPING_PATIENCE = 20
config.MAX_EPOCHS = 80
config.USE_MIXED_PRECISION = True
```

## 9️⃣ Troubleshooting

### Issue: GPU Out of Memory
```python
# Enable graph pruning
pruned = prune_dataset(dataset)

# Or reduce batch size
loader = DataLoader(dataset, batch_size=16)

# Or reduce hidden dimension
model = TAGFNOptimized(hidden_dim=64)
```

### Issue: Gate Not Learning
```python
# Check gate statistics
stats = model.get_fusion_gates(text_emb, graph_emb)
if stats['std'] < 0.1:
    print("Gate not learning - reduce learning rate")
    
# Solution: Use lower learning rate
config.LEARNING_RATE = 2.5e-4
```

### Issue: Loss is NaN
```python
# Check gradient clipping
# Already enabled in training.py with max_norm=1.0

# Try lower learning rate
optimizer = build_optimizer(model, lr=2.5e-4)
```

## 🔟 Next Steps

1. **Read documentation**: See `README.md` for detailed API
2. **Run tests**: Verify all modules work with test functions
3. **Prepare data**: Augment features, optionally prune
4. **Train model**: Use `train_full_pipeline()` or `main_training.py`
5. **Analyze results**: Compare ablation models 0-5
6. **Publish**: See `optimization_guide/08_novelty_points.md`

## 📊 References

- **Focal Loss**: Lin et al. 2017 "Focal Loss for Dense Object Detection"
- **GAT**: Veličković et al. 2018 "Graph Attention Networks"
- **Full guide**: See `optimization_guide/` directory
- **Code reference**: See `optimization_guide/05_implementation_guide.md`

## ✅ Quick Verification

Check everything works:

```bash
# 1. Import all modules
python -c "from optimized_models import *; print('✓ All imports OK')"

# 2. Run a test
python -c "from optimized_model import test_optimized_model; test_optimized_model()"

# 3. Check config
python -c "from config import get_config; c=get_config(); print(f'LR: {c.LEARNING_RATE}, BS: {c.BATCH_SIZE}')"
```

---

**Ready to train!** 🚀

Expected improvement: 55% → 83-86% accuracy
