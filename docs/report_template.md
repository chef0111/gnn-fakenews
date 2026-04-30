# TAGFN Thu Baseline Report

## Data
- Dataset: Politifact (cascade-level split using predefined indices).
- Split counts: train/val/test (report counts and overlap check results).
- Text preprocessing: cleaned text, SBERT embeddings, max tokens 128, embedding dim < 500.
- Diffusion statistics (report only):
  - Depth (max depth)
  - Breadth (max breadth)
  - Cascade size
  - Propagation duration (sec)
  - Propagation speed (nodes/hour)

## Method
- Graph branch: 2-layer GCN over propagation edges (u -> v).
- Text branch: SBERT node embeddings pooled to graph level, then MLP.
- Fusion: concatenation of graph and text vectors, followed by classifier.
- Training: early stopping on validation macro-F1; test evaluated after best epoch.

## Result
- Metrics: ACC, macro-F1 (optional: precision/recall/AUC/AP).
- Baseline comparison: TAGNN (cite paper and match split protocol).
- Report notes on any differences in split or preprocessing.
