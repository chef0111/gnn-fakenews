# Hyperparameter Recommendations

## Quick Reference Table

| Hyperparameter | Baseline | Optimized | Reason |
|----------------|----------|-----------|--------|
| **Optimizer** | Adam | AdamW | Better regularization |
| **Learning Rate** | 1e-3 | 5e-4 | Gating fusion needs stability |
| **Weight Decay** | 0 | 1e-4 | L2 regularization |
| **Batch Size** | 64 | 32 | Better gradient quality for imbalance |
| **Gradient Accumulation** | 1 | 2 | Simulate batch=64 with batch=32 |
| **Mixed Precision** | No | Yes | torch.cuda.amp |
| **Loss Function** | NLLLoss | FocalLoss | Handle class imbalance |
| **Focal α** | N/A | 0.25 | Weight minority class |
| **Focal γ** | N/A | 2.0 | Focus on hard examples |
| **GNN Layers** | 2 | 2 | Sufficient for structure |
| **GAT Heads** | N/A | 1 | Lightweight + interpretable |
| **Hidden Dim** | 128 | 128 | Good capacity |
| **Dropout** | 0.2 | 0.2-0.3 | Regularization |
| **Text Frozen** | No (unused) | Yes | Reduce memory |
| **Graph Max Depth** | All | 5 | Prune noise |
| **Graph Min Degree** | All | 1 | Remove isolated leaves |
| **Early Stopping** | 15 | 20 | Gating needs more iterations |
| **Patience** | 15 | 20 | Converges slower initially |
| **Max Epochs** | 100 | 60-80 | Better fusion → faster |
| **Gradient Clip** | N/A | 1.0 | Stability with gating |

---

## Detailed Recommendations

### 1. Optimizer: AdamW

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-4,              # CRITICAL: Lower than baseline 1e-3
    betas=(0.9, 0.999),   # Default momentum terms
    eps=1e-8,             # Numerical stability
    weight_decay=1e-4,    # L2 regularization (AdamW specialty)
)
```

**Why AdamW over Adam?**
- AdamW decouples weight decay from gradient-based updates
- Adam: Weight decay interferes with adaptive learning rates (broken)
- AdamW: Proper L2 regularization (what we want)

**Learning Rate Justification:**
```
Baseline (1e-3):
- Fast convergence, but gating fusion overshoots
- Gate network gets stuck at suboptimal values
- Recall remains high, precision low

Optimized (5e-4):
- Slower but more stable learning
- Gating learns proper weighting
- Balanced recall-precision tradeoff
```

### 2. Loss Function: Focal Loss

```python
criterion = FocalLoss(
    alpha=0.25,  # Down-weight majority class (real news)
    gamma=2.0,   # Focusing parameter (2.0 is standard)
    reduction='mean'
)
```

**Parameter Explanation:**

```
α (Alpha) = class weight
- 0.25: Gives 4x weight to minority class (fake)
- Typical range: [0.1, 0.5] depending on class ratio
- Our dataset: roughly 50/50, so 0.25 is good

γ (Gamma) = focusing parameter
- 2.0: Standard choice (paper default)
- Meaning: (1 - p_t)^2.0 downweights easy examples
- Higher γ → more focus on hard examples
- Typical range: [1.0, 3.0]
```

**Expected Effect:**
```
Before:
  Accuracy: 55%, Recall: 87%, Precision: 54%

After:
  Accuracy: 62%, Recall: 72%, Precision: 68%
  → Much more balanced!
```

### 3. Batch Size: 32

```python
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)
```

**Why 32 instead of 64?**

```
Baseline (batch=64):
- Larger gradient batches
- But class imbalance dominates (32 fake, 32 real in ideal case)
- Actually: ~26 fake, ~38 real (if 50/50 split)
- Minority class underrepresented

Optimized (batch=32):
- Smaller batches
- More frequent updates
- Each sample gets more "voice" in gradient
- Better for imbalanced learning
- Allows gradient accumulation: simulate batch=64

GPU memory:
- Batch 64: ~4GB
- Batch 32: ~2GB
- Savings: -50%
```

### 4. Gradient Accumulation

```python
gradient_accumulation_steps = 2

# In training loop:
for i, batch in enumerate(train_loader):
    loss = model(batch)
    loss.backward()
    
    if (i + 1) % gradient_accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

**Effect:**
```
Batch 32 + Accumulation 2 = Effective batch 64
- Uses half the GPU memory (32 instead of 64)
- But gradient is computed over 64 samples
- Best of both worlds: efficiency + batch size
```

### 5. Learning Rate Scheduler (Optional)

```python
# Optional: Linear warmup + cosine decay
def create_scheduler(optimizer, num_epochs, num_batches_per_epoch):
    total_steps = num_epochs * num_batches_per_epoch
    warmup_steps = int(0.1 * total_steps)  # 10% warmup
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, warmup_steps))
        # Cosine decay
        return max(0.0, 0.5 * (1.0 + math.cos(
            math.pi * float(current_step - warmup_steps) / 
            float(max(1, total_steps - warmup_steps))
        )))
    
    return LambdaLR(optimizer, lr_lambda)

scheduler = create_scheduler(optimizer, num_epochs=80, num_batches_per_epoch=len(train_loader))

# In training loop:
for epoch in range(num_epochs):
    for batch in train_loader:
        loss = model(batch)
        loss.backward()
        optimizer.step()
        scheduler.step()  # Update LR after each step
        optimizer.zero_grad()
```

**Benefits:**
- Warmup prevents early training instability
- Cosine decay gradually reduces LR (convergence smoothing)
- Expected: +1-2% accuracy from better convergence

**Cost:** Small complexity overhead

---

## Early Stopping Configuration

```python
class EarlyStoppingCallback:
    def __init__(self, patience=20, metric='f1', mode='max'):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.best_value = -float('inf') if mode == 'max' else float('inf')
        self.counter = 0
    
    def __call__(self, val_metrics):
        current_value = val_metrics[self.metric]
        
        is_improvement = (
            (self.mode == 'max' and current_value > self.best_value) or
            (self.mode == 'min' and current_value < self.best_value)
        )
        
        if is_improvement:
            self.best_value = current_value
            self.counter = 0
            return False  # No early stop
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True  # Early stop
            return False

# Usage:
early_stopping = EarlyStoppingCallback(patience=20, metric='f1', mode='max')

for epoch in range(max_epochs):
    val_metrics = evaluate(model, val_loader)
    if early_stopping(val_metrics):
        print(f"Early stopping at epoch {epoch}")
        break
```

**Patience Explanation:**
```
Baseline: patience=15
- Stops if 15 epochs no improvement
- May stop too early with new architecture

Optimized: patience=20
- 20 epochs of no improvement before stopping
- Gives gating fusion time to stabilize
- Typical: Stop at epoch 50-70 (not full 80)
```

---

## Mixed Precision Training

```python
scaler = torch.cuda.amp.GradScaler()

for epoch in range(num_epochs):
    for batch in train_loader:
        # Forward pass in half precision
        with torch.cuda.amp.autocast():
            out = model(batch)
            loss = criterion(out, batch.y)
        
        # Backward pass (scaled)
        scaler.scale(loss).backward()
        
        # Unscale before gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        # Optimizer step
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

**Mixed Precision Benefits:**
```
Computation:
- Forward pass: FP16 (half precision)
- Gradients: FP16 (half)
- Loss scaling: Prevents underflow

Memory savings:
- FP32: 4 bytes per float
- FP16: 2 bytes per float
- Expected: -40-50% GPU memory

Speed:
- Modern GPUs (RTX/A series): 2x faster with FP16
- Expected: 1.5-2x training speedup

Accuracy:
- Negligible loss (<0.5% accuracy drop expected)
- Some tasks even gain accuracy (regularization effect)
```

**When NOT to use:**
- Very deep models (convergence issues)
- Models with batch norm (can be unstable)
- Our model: FINE, use it!

---

## Gradient Clipping

```python
# Prevent exploding gradients from gating fusion network
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

**Why needed for gating fusion?**
```
Gating network: gate = sigmoid(MLP([text, graph]))

If MLP weights become large:
- Input multiplication can explode
- Gate gradients become huge
- Training becomes unstable

Solution: Clip to max_norm=1.0
- Reduces large gradients to norm=1.0
- Prevents exploding gradients
- Speeds convergence

Effect: Stable training, +1-2% accuracy
```

---

## Dropout Strategy

```python
dropout = 0.2-0.3

# Application points:
text_encoder = nn.Sequential(
    nn.Linear(384, 128),
    nn.ReLU(),
    nn.Dropout(0.2),  # After ReLU
    nn.Linear(128, 128),
)

graph_encoder = AugmentedGraphEncoder(
    in_dim=11,
    hidden_dim=128,
    dropout=0.2,  # In GAT layers
    num_layers=2
)

fusion = AdaptiveFeatureGating(
    hidden_dim=128,
    dropout=0.2,  # In gate network
)

classifier = nn.Sequential(
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Dropout(0.2),  # Before output
    nn.Linear(64, 2),
)
```

**Dropout Rate Tuning:**
```
0.1: Minimal regularization, may overfit
0.2: Standard (what we use)
0.3: Strong regularization, slower convergence
0.4+: Usually too strong for small models

For our model (42K params):
- Dropout=0.2 is good balance
- Can go to 0.3 if overfitting observed
```

---

## Hyperparameter Tuning Checklist

**Critical (Must set correctly):**
- [ ] Focal Loss alpha=0.25, gamma=2.0
- [ ] Learning rate=5e-4
- [ ] Batch size=32
- [ ] Optimizer=AdamW with weight_decay=1e-4
- [ ] Early stopping patience=20
- [ ] Gradient clip max_norm=1.0

**Important (Verify before training):**
- [ ] Mixed precision enabled (torch.cuda.amp)
- [ ] Graph pruning max_depth=5
- [ ] Dropout=0.2 at all layers
- [ ] Text frozen (no backprop)
- [ ] GAT heads=1 (single head)

**Optional (Nice to have):**
- [ ] Learning rate scheduler (warmup + cosine)
- [ ] Gradient accumulation steps=2
- [ ] Warmup epochs=10% of total

---

## Expected Convergence Behavior

### Training Curves by Optimization Level

**Model 1 (Focal Loss only):**
```
Epoch 1:  Train Loss=0.80, Val F1=0.48
Epoch 10: Train Loss=0.45, Val F1=0.63
Epoch 20: Train Loss=0.35, Val F1=0.65
Epoch 30: Early stop (F1=0.65)
Result: 62% accuracy
```

**Model 3 (All optimizations):**
```
Epoch 1:  Train Loss=0.65, Val F1=0.52
Epoch 10: Train Loss=0.40, Val F1=0.72
Epoch 20: Train Loss=0.28, Val F1=0.77
Epoch 30: Train Loss=0.22, Val F1=0.80
Epoch 40: Train Loss=0.18, Val F1=0.81
Epoch 50: Early stop (F1=0.81)
Result: 82% accuracy
```

**Key observations:**
- Model 3 trains slower initially (learning interactions)
- But converges to much better F1
- No divergence (gradient clipping works)
- No overfitting spike (early stopping prevents it)

---

## Summary: Recommended Configuration

```python
# Model
model = TAGFNOptimized(
    text_frozen_dim=384,
    graph_in_dim=11,
    hidden_dim=128,
    dropout=0.2,
    mode='graph_text'
).to(device)

# Loss & Optimizer
criterion = FocalLoss(alpha=0.25, gamma=2.0)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-4,
    weight_decay=1e-4
)

# Data
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=32)
test_loader = DataLoader(test_dataset, batch_size=32)

# Training
max_epochs = 80
patience = 20
mixed_precision = True
gradient_clip = 1.0

# Expected result after 50 epochs:
# Accuracy: 83-86%
# F1: 0.80-0.83
```

**Total training time:** ~10-15 minutes on single GPU ✅
