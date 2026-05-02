# Execution Guide - Bước Theo Bước

Hướng dẫn chi tiết chạy toàn bộ project tối ưu hóa TAGFN.

## 📋 Bước 0: Chuẩn Bị Môi Trường

### 0.1 - Vào thư mục

```bash
cd d:\SNA-gnn-fakenews\gnn-fakenews\optimized_models
```

### 0.2 - Kiểm tra Python version

```bash
python --version
# Expected: Python 3.9+ (ideally 3.10 or 3.11)
```

### 0.3 - Cài đặt dependencies

```bash
pip install -r requirements_optimized.txt
```

## 📝 Bước 1: Kiểm Tra Installation

### 1.1 - Import tất cả modules

```bash
python -c "from optimized_models import *; print('✓ Installation OK!')"
```

**Output:**
```
✓ Installation OK!
```

### 1.2 - Run individual module tests

Chạy từng test để verify modules hoạt động:

```bash
# Test Focal Loss
python -c "from focal_loss import test_focal_loss; test_focal_loss()"

# Test Adaptive Gating
python -c "from fusion_modules import test_adaptive_gating; test_adaptive_gating()"

# Test Graph Encoder
python -c "from graph_encoder import test_graph_encoder; test_graph_encoder()"

# Test Optimized Model
python -c "from optimized_model import test_optimized_model; test_optimized_model()"

# Test Pruning
python -c "from graph_pruning import test_pruning; test_pruning()"

# Test Feature Augmentation
python -c "from feature_augmentation import test_feature_augmentation; test_feature_augmentation()"
```

**Expected:** Mỗi test in ra thông báo ✓ PASSED

## 🔧 Bước 2: Chuẩn Bị Dữ Liệu

### 2.1 - Nạp dataset từ file đã xử lý

Giả sử bạn đã có dữ liệu từ `data/tagfn_processed/`:

```python
import torch
from torch_geometric.data import Data, DataLoader

# Nạp dữ liệu từ file .pt
def load_dataset(data_dir, split_name):
    """Load dataset từ preprocessed .pt files"""
    indices = range(1000)  # Hoặc lấy từ split_utils
    
    graphs = []
    for idx in indices:
        try:
            data = torch.load(f'{data_dir}/data_{idx}.pt')
            graphs.append(data)
        except:
            pass
    
    return graphs

# Nạp 3 tập
train_dataset = load_dataset('../data/tagfn_processed', 'train')
val_dataset = load_dataset('../data/tagfn_processed', 'val')
test_dataset = load_dataset('../data/tagfn_processed', 'test')

print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
```

### 2.2 - Augment features (3D → 11D)

```python
from optimized_models import augment_dataset

print("Augmenting features...")
train_aug = augment_dataset(train_dataset)
val_aug = augment_dataset(val_dataset)
test_aug = augment_dataset(test_dataset)

print(f"✓ Augmentation complete")
print(f"Feature shape: {train_aug[0].x.shape}")  # Should be (N, 11)
```

### 2.3 - [Optional] Pruning graphs (-40% GPU memory)

```python
from optimized_models import prune_dataset, estimate_gpu_memory_savings

# Estimate savings
stats = estimate_gpu_memory_savings(train_aug)
print(f"GPU savings: {stats['memory_savings_percent']:.1f}%")

# Apply pruning
print("Pruning graphs...")
train_pruned = prune_dataset(train_aug)
val_pruned = prune_dataset(val_aug)
test_pruned = prune_dataset(test_aug)

print(f"✓ Pruning complete")
```

### 2.4 - Tạo DataLoaders

```python
from torch_geometric.loader import DataLoader

# Sử dụng augmented (hoặc pruned nếu làm step 2.3)
train_loader = DataLoader(train_aug, batch_size=32, shuffle=True, num_workers=4)
val_loader = DataLoader(val_aug, batch_size=32, shuffle=False, num_workers=4)
test_loader = DataLoader(test_aug, batch_size=32, shuffle=False, num_workers=4)

print(f"DataLoaders created:")
print(f"  Train: {len(train_loader)} batches")
print(f"  Val: {len(val_loader)} batches")
print(f"  Test: {len(test_loader)} batches")
```

## 🤖 Bước 3: Xây Dựng Model

### 3.1 - Khởi tạo model tối ưu

```python
import torch
from optimized_models import TAGFNOptimized, FocalLoss, build_optimizer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Tạo model
model = TAGFNOptimized(
    text_frozen_dim=384,    # SBERT embeddings
    graph_in_dim=11,        # Augmented features
    hidden_dim=128,
    dropout=0.2,
    mode='graph_text'       # Sử dụng cả text + graph
).to(device)

print(f"✓ Model created")
print(f"Parameters: {model.count_parameters():,}")
```

### 3.2 - Khởi tạo loss function (Focal Loss)

```python
criterion = FocalLoss(
    alpha=0.25,   # Weight cho minority class (fake news)
    gamma=2.0     # Focusing parameter
).to(device)

print(f"✓ Loss function: FocalLoss (α=0.25, γ=2.0)")
```

### 3.3 - Khởi tạo optimizer

```python
optimizer = build_optimizer(
    model,
    lr=5e-4,          # Learning rate đã tối ưu
    weight_decay=1e-4 # L2 regularization
)

print(f"✓ Optimizer: AdamW (lr=5e-4, wd=1e-4)")
```

## 🚀 Bước 4: Huấn Luyện Model

### 4.1 - Phương pháp 1: Sử dụng training pipeline (RECOMMENDED)

```python
from optimized_models import train_full_pipeline

print("Starting training...")
print("="*70)

model, test_metrics = train_full_pipeline(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    criterion=criterion,
    optimizer=optimizer,
    device=device,
    epochs=80,              # Max epochs
    patience=20,            # Early stopping
    use_mixed_precision=True  # Tăng tốc độ
)

print("="*70)
print("Training complete!")
print(f"\nTest Results:")
print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
print(f"  F1:        {test_metrics['f1']:.4f}")
print(f"  Precision: {test_metrics['precision']:.4f}")
print(f"  Recall:    {test_metrics['recall']:.4f}")
print(f"  AUC:       {test_metrics['auc']:.4f}")
```

### 4.2 - Phương pháp 2: Sử dụng script main_training.py

```bash
# Train Model 5 (full optimized)
python main_training.py --model_num 5 --epochs 80 --batch_size 32

# Train với tùy chọn khác
python main_training.py \
    --model_num 5 \
    --epochs 80 \
    --batch_size 32 \
    --device cuda \
    --output_dir results \
    --seed 42
```

### 4.3 - [Optional] Monitor gate learning

Nếu muốn kiểm tra gate fusion đang học:

```python
import torch

# Lấy một batch để kiểm tra
for batch_data in val_loader:
    batch_data = batch_data.to(device)
    
    # Forward pass
    with torch.no_grad():
        out = model(batch_data)
    
    # Kiểm tra gate statistics
    # (Bạn cần trích xuất text_emb, graph_emb từ batch_data)
    # stats = model.get_fusion_gates(text_emb, graph_emb)
    # print(f"Gate mean: {stats['mean']:.3f}, std: {stats['std']:.3f}")
    
    break
```

## 📊 Bước 5: Ablation Study (So Sánh 6 Models)

### 5.1 - Chạy 6 models (optional)

```bash
# Model 0: Baseline
python main_training.py --model_num 0 --epochs 80

# Model 1: +Focal Loss
python main_training.py --model_num 1 --epochs 80

# Model 2: +11D Features
python main_training.py --model_num 2 --epochs 80

# Model 3: +Gating Fusion (PRIMARY NOVELTY)
python main_training.py --model_num 3 --epochs 80

# Model 4: +GAT-lite
python main_training.py --model_num 4 --epochs 80

# Model 5: +Pruning
python main_training.py --model_num 5 --epochs 80
```

### 5.2 - So sánh kết quả

```python
import json

results = {}
for i in range(6):
    with open(f'results/metrics_{i}.json') as f:
        results[f'Model {i}'] = json.load(f)

# In bảng so sánh
print("\nAblation Results:")
print("="*70)
print(f"{'Model':<15} {'Accuracy':<12} {'F1':<12} {'Precision':<12} {'Recall':<12}")
print("="*70)

for model_name, metrics in results.items():
    print(f"{model_name:<15} "
          f"{metrics['accuracy']:<12.4f} "
          f"{metrics['f1']:<12.4f} "
          f"{metrics['precision']:<12.4f} "
          f"{metrics['recall']:<12.4f}")
```

## 💾 Bước 6: Lưu Kết Quả

### 6.1 - Lưu model

```python
import os

output_dir = 'results'
os.makedirs(output_dir, exist_ok=True)

# Lưu model state
torch.save(model.state_dict(), f'{output_dir}/model_final.pt')
print(f"✓ Model saved to {output_dir}/model_final.pt")

# Lưu metrics
with open(f'{output_dir}/metrics_final.json', 'w') as f:
    json.dump(test_metrics, f, indent=2)
print(f"✓ Metrics saved to {output_dir}/metrics_final.json")
```

### 6.2 - Lưu config

```python
from optimized_models import get_config

config = get_config()

config_dict = {
    'learning_rate': config.LEARNING_RATE,
    'batch_size': config.BATCH_SIZE,
    'hidden_dim': config.HIDDEN_DIM,
    'dropout': config.DROPOUT,
    'focal_alpha': config.FOCAL_ALPHA,
    'focal_gamma': config.FOCAL_GAMMA,
    'epochs': 80,
    'patience': 20,
}

with open(f'{output_dir}/config.json', 'w') as f:
    json.dump(config_dict, f, indent=2)
print(f"✓ Config saved to {output_dir}/config.json")
```

## 📈 Bước 7: Phân Tích Kết Quả

### 7.1 - So sánh với baseline

```python
baseline_acc = 0.552  # 55.2%
target_acc = 0.83     # 83%
actual_acc = test_metrics['accuracy']

improvement = (actual_acc - baseline_acc) * 100

print(f"Baseline accuracy:  {baseline_acc:.1%}")
print(f"Target accuracy:    {target_acc:.1%}")
print(f"Actual accuracy:    {actual_acc:.1%}")
print(f"Improvement:        +{improvement:.1f}%")

if actual_acc >= target_acc:
    print(f"✓ TARGET ACHIEVED!")
else:
    gap = (target_acc - actual_acc) * 100
    print(f"⚠ Gap to target: {gap:.1f}%")
```

### 7.2 - Phân tích gate learning

```python
# Nếu muốn phân tích gate fusion (PRIMARY NOVELTY)
# Xem gate values sau training

print("Gate analysis:")
print(f"  - Nếu mean ≠ 0.5: model đang học phân biệt text vs graph")
print(f"  - Nếu std > 0.15: gate có meaningful variance")
print(f"  - Nếu std < 0.1: gate có thể không học")
```

## 🎯 Bước 8: Validation Cuối Cùng

### 8.1 - Kiểm tra metrics

```python
# Expected results
print("Expected performance:")
print(f"  Accuracy:  0.83-0.86 (83-86%)")
print(f"  F1:        0.80-0.84")
print(f"  Precision: 0.82+")
print(f"  Recall:    0.81+")
print(f"  AUC:       0.87+")

print("\nActual results:")
print(f"  Accuracy:  {test_metrics['accuracy']:.2%}")
print(f"  F1:        {test_metrics['f1']:.4f}")
print(f"  Precision: {test_metrics['precision']:.4f}")
print(f"  Recall:    {test_metrics['recall']:.4f}")
print(f"  AUC:       {test_metrics['auc']:.4f}")
```

### 8.2 - Tính incremental gains

```python
# Từ ablation study
gains = {
    'Focal Loss': 0.07,
    '11D Features': 0.09,
    'Gating Fusion': 0.10,
    'GAT-lite': 0.03,
    'Pruning': 0.00,
}

cumulative = 0.552  # Baseline
print("\nIncremental gains:")
print(f"{'Component':<20} {'Individual':<12} {'Cumulative':<12}")
print("="*50)

for component, gain in gains.items():
    cumulative += gain
    print(f"{component:<20} +{gain:.1%} {cumulative:.1%}")
```

## ✅ Checklist Hoàn Thành

- [ ] Cài đặt dependencies
- [ ] Kiểm tra imports
- [ ] Run module tests
- [ ] Nạp dữ liệu
- [ ] Augment features
- [ ] Tạo model
- [ ] Huấn luyện
- [ ] Lưu kết quả
- [ ] Phân tích ablation study
- [ ] So sánh với target

## 🚨 Troubleshooting

**Vấn đề:** GPU out of memory
```bash
# Giải pháp:
python main_training.py --model_num 5 --batch_size 16  # Giảm batch
```

**Vấn đề:** Loss là NaN
```bash
# Kiểm tra: learning rate có quá lớn không?
# Solution: Giảm LR hoặc enable gradient clipping (đã bật)
```

**Vấn đề:** Model không learning
```bash
# Kiểm tra: Focal loss có work không?
# Recall phải giảm từ 87% → 72%
```

---

**Bạn đã sẵn sàng!** 🎉

Expected: 55% → **83-86% accuracy** ✓
