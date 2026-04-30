# TAGFN Sketch Baseline Report

## Data
- Dataset: Politifact (314 graphs).
- Split counts (predefined): train=62, val=31, test=221; overlap=0.
- Text preprocessing: SBERT all-MiniLM-L6-v2, max_tokens=128, embedding_dim=384.
- Graph node features: in_degree, out_degree, root_flag (graph_x dim=3).
- Diffusion statistics (report only, from report_stats.json):
  - Cascade size: mean=130.75, median=78.5, min=3, max=497.
  - Max depth: mean=3.75, median=3, min=2, max=12.
  - Max breadth: mean=79.71, median=46, min=1, max=450.
  - Propagation duration/speed: not available (no time mapping found).

## Method
- Graph branch: 2-layer GCN over propagation edges (u -> v), pooled to graph level.
- Text branch: SBERT node embeddings pooled to graph level, then 2-layer MLP.
- Fusion: concatenate graph and text vectors, then classifier head.
- Training: early stopping on validation macro-F1; test evaluated after best epoch.

## Result
- Preprocess hash: 7b30370287d5
- graph_only (best_epoch=10):
  - ACC=0.5520, F1=0.5138, Precision=0.5438, Recall=0.8176, AUC=0.5923, AP=0.5660.
- graph_text (best_epoch=8):
  - ACC=0.5566, F1=0.4988, Precision=0.5422, Recall=0.8772, AUC=0.5986, AP=0.5693.

TAGNN comparison:
- Paper link: https://arxiv.org/pdf/2511.21624
- Note: Align split protocol to TAGNN or document any differences before comparison.
