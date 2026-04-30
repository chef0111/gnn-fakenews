# TAGFN Baseline (Politifact)

This document defines the experiment contract for the TAGFN baseline in this repository.

## Scope

- Dataset: Politifact only.
- Task: graph-level binary fake news detection.
- Base encoder: GCN (graph branch).
- Branches:
  - Graph branch: GCN over propagation edges.
  - Optional text branch: pooled MLP over node text embeddings.
- Statistics: used only for reporting (no stats branch in the model).

## Split Policy

- Default split mode: predefined train/val/test from raw files:
  - data/politifact/raw/train_idx.npy
  - data/politifact/raw/val_idx.npy
  - data/politifact/raw/test_idx.npy
- Optional split mode: deterministic random split with seed.
- Overlap across train/val/test is checked and rejected.

## Metrics

- Required: Accuracy (ACC), macro-F1.
- Optional: precision, recall, AUC, AP.
- Checkpoint selection: best validation macro-F1.
- Test set is evaluated after model selection.

## Reporting Statistics (Not Model Inputs)

- Diffusion statistics (depth, breadth, cascade size, propagation speed) are computed during preprocessing and saved to `report_stats.json`.
- These statistics are for reporting and comparison only.

## Reproducibility Contract

- Seed is applied to Python random, NumPy, and PyTorch.
- Random split uses sorted indices before shuffling.
- Run manifest logs:
  - split mode, seed, counts
  - preprocess hash
  - embedding backend/model metadata
  - best epoch and test metrics

## Preprocessing

### SBERT backend (default)

```bash
python preprocess_tagfn.py \
  --raw_path data/politifact/raw \
  --save_path data/tagfn_processed \
  --embedding_backend sbert \
  --embedding_model all-MiniLM-L6-v2 \
  --max_tokens 128 \
  --split_version politifact_raw_npy \
  --overwrite

This also writes `report_stats.json` into the processed folder for reporting.
```

### Qwen backend (configurable)

```bash
python preprocess_tagfn.py \
  --raw_path data/politifact/raw \
  --save_path data/tagfn_processed \
  --embedding_backend qwen \
  --embedding_model Qwen/Qwen3-Embedding-0.6B \
  --split_version politifact_raw_npy \
  --overwrite
```

## Training Modes

### 1) Paper-like Emb+GNN baseline (Graph only)

```bash
python gnn_model/tagfn_enhanced_baseline.py \
  --processed_path data/tagfn_processed \
  --raw_path data/politifact/raw \
  --split_mode predefined \
  --mode graph_only \
  --expected_embedding_backend sbert \
  --epochs 100 \
  --batch_size 64 \
  --lr 0.001
```

### 2) TAGFN new baseline (Graph + Text)

```bash
python gnn_model/tagfn_enhanced_baseline.py \
  --processed_path data/tagfn_processed \
  --raw_path data/politifact/raw \
  --split_mode predefined \
  --mode graph_text \
  --expected_embedding_backend sbert \
  --epochs 100 \
  --batch_size 64 \
  --lr 0.001 \
  --use_extended_metrics
```

### 3) Ablation: Graph only (no text branch)

```bash
python gnn_model/tagfn_enhanced_baseline.py \
  --processed_path data/tagfn_processed \
  --raw_path data/politifact/raw \
  --split_mode predefined \
  --mode graph_only \
  --expected_embedding_backend sbert \
  --epochs 100 \
  --batch_size 64 \
  --lr 0.001
```

## Optional Random Split Sensitivity

```bash
python gnn_model/tagfn_enhanced_baseline.py \
  --processed_path data/tagfn_processed \
  --split_mode random \
  --random_train_ratio 0.2 \
  --random_val_ratio 0.1 \
  --seed 42 \
  --mode graph_text
```

## Sanity Check

```bash
python 3_check_graph_shapes.py
```

This validates:
- raw graph count and split count
- split overlap
- processed graph shape
- preprocessing metadata and report stats file

## TAGNN Comparison

- Compare against TAGNN using: https://arxiv.org/pdf/2511.21624
- Align split protocol or document any differences in the report.
