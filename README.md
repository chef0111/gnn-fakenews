# GNN-based Fake News Detection
[![Open in Code Ocean](https://codeocean.com/codeocean-assets/badge/open-in-code-ocean.svg)](https://codeocean.com/capsule/7305473/tree)


[Installation](#installation) | [Datasets](#datasets) | [Models](#models) |  [PyG Example](https://github.com/rusty1s/pytorch_geometric/blob/master/examples/upfd.py)  | [DGL Example](https://github.com/dmlc/dgl/blob/master/python/dgl/data/fakenews.py)   | [Benchmark](https://paperswithcode.com/dataset/upfd) | [Intro Video](https://youtu.be/QAIVFr24FrA) | [How to Contribute](#how-to-contribute)


This repo includes the Pytorch-Geometric implementation of a series of Graph Neural Network (GNN) based fake news detection models.
All [GNN models](#user-guide) are implemented and evaluated under the User Preference-aware Fake News Detection ([UPFD](https://arxiv.org/pdf/2104.12259.pdf)) framework.
The fake news detection problem is instantiated as a graph classification task under the UPFD framework. 

You can make reproducible run on [CodeOcean](https://codeocean.com/capsule/7305473/tree) without manual configuration.

The UPFD dataset and its example usage is also available at the PyTorch-Geometric official repo

We welcome contributions of results of existing models and the SOTA results of new models based on our dataset.
You can check the [benchmark](https://paperswithcode.com/dataset/upfd) hosted by PaperWithCode for SOTA models and their performances.

If you use the code in your project, please cite the following paper:

SIGIR'21 ([PDF](https://arxiv.org/pdf/2104.12259.pdf))
```bibtex
@inproceedings{dou2021user,
  title={User Preference-aware Fake News Detection},
  author={Dou, Yingtong and Shu, Kai and Xia, Congying and Yu, Philip S. and Sun, Lichao},
  booktitle={Proceedings of the 44th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  year={2021}
}
```

## Installation

### Install via PyG

Our [dataset](https://github.com/rusty1s/pytorch_geometric/blob/master/torch_geometric/datasets/upfd.py) has been integrated with the official PyTorch-Geometric library. Please follow the installation instructions of [PyTorch-Geometric](https://github.com/rusty1s/pytorch_geometric) to install the latest version of PyG and check the [code example](https://github.com/rusty1s/pytorch_geometric/blob/master/examples/upfd.py) for dataset usage.


### Install via DGL

Our [dataset](https://github.com/dmlc/dgl/blob/master/python/dgl/data/fakenews.py) has been integrated with the official [Deep Graph library](https://github.com/dmlc/dgl)(DGL). Please follow the installation instructions of [DGL](https://github.com/dmlc/dgl) to install the latest version of DGL and check the [docstring](https://github.com/dmlc/dgl/blob/master/python/dgl/data/fakenews.py) of the dataset class for dataset usage.

### Manually Install

To run the code in this repo, you need to have `Python>=3.6`, `PyTorch>=1.6`, and `PyTorch-Geometric>=1.6.1`.
Please follow the installation instructions of [PyTorch-Geometric](https://github.com/rusty1s/pytorch_geometric) to install PyG.

Other dependencies can be installed using the following commands:

```bash
git clone https://github.com/safe-graph/GNN-FakeNews.git
cd GNN-FakeNews
pip install -r requirements.txt
```

## Datasets

If you have installed the latest version of PyG or DGL, you can use their built-in dataloaders to download and load the UPFD dataset.

If you install the project manually, you need to download the dataset (1.2GB) 
via the links below and
unzip the corresponding data under the `\data\{dataset_name}\raw\` directory, 
the `dataset_name` is `politifact` or `gossipcop`.

Google Drive: https://drive.google.com/drive/folders/1OslTX91kLEYIi2WBnwuFtXsVz5SS_XeR?usp=sharing

Baidu Disk: https://pan.baidu.com/s/1NFtuwzmpAezNcJzlSlduSw Password: fj43

The dataset includes fake&real news propagation networks on Twitter built according to fact-check information from
[Politifact](https://www.politifact.com/) and [Gossipcop](https://www.gossipcop.com/).
The news retweet graphs were originally extracted by [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet).
We crawled near 20 million historical tweets from users who participated in fake news propagation in FakeNewsNet to
generate node features in the dataset.

The statistics of the dataset is shown below:

| Data  | #Graphs  | #Fake News| #Total Nodes  | #Total Edges  | #Avg. Nodes per Graph  |
|-------|--------|--------|--------|--------|--------|
| Politifact | 314   |   157    |  41,054  | 40,740 |  131 |
| Gossipcop |  5464  |   2732   |  314,262  | 308,798  |  58  |


Due to the Twitter policy, we could not release the crawled user historical tweets publicly.
To get the corresponding Twitter user information, you can refer to news lists and the node_id-twitter_id mappings under `\data`.
Two `xxx_id_twitter_mapping.pkl` files include the dictionaries with the keys as the node_ids in the datasets and the values represent corresponding Twitter user_ids.
For the news node, its value represents news id in the [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet) datasets.
Similarly, two `xxx_id_time_mapping.pkl` files include the node_id to its corresponding Tweet timestamp mappings.
Note that the timestamp is in UNIX timestamp format. The news node doesn’t contain timestamp even in the original FakeNewsNet dataset, you can either retrieve it on Twitter or use its most recent retweet time as an approximation.
In the UPFD project, we use [Tweepy](https://www.tweepy.org/) and [Twitter Developer API](https://developer.twitter.com/en) to get the user information, the crawler code can be found at [\utils\twitter_crawler.py](https://github.com/safe-graph/GNN-FakeNews/blob/main/utils/twitter_crawler.py).

We incorporate four node feature types in the dataset, the 768-dimensional `bert` and 300-dimensional `spacy` features 
are encoded using pretrained [BERT](https://github.com/hanxiao/bert-as-service) and [spaCy](https://spacy.io/models/en#en_core_web_lg) word2vec, respectively.
The 10-dimensional `profile` feature is obtained from a Twitter account's profile.
You can refer to [profile_feature.py](https://github.com/safe-graph/GNN-FakeNews/blob/master/utils/profile_feature.py) for profile feature extraction.
The 310-dimensional `content` feature is composed of a 300-dimensional user comment word2vec (spaCy) embedding
plus a 10-dimensional profile feature.

Each graph is a hierarchical tree-structured graph where the root node represents the news, the leaf nodes are Twitter users who retweeted the root news.
A user node has an edge to the news node if he/she retweeted the news tweet. Two user nodes have an edge if one user retweeted the news tweet from the other user.
The following figure shows the UPFD framework including the dataset construction details 
You can refer to the [paper](https://arxiv.org/pdf/2005.00625.pdf) for more details about the dataset.

<p align="center">
    <br>
    <a href="https://github.com/safe-graph/GNN-FakeNews">
        <img src="https://github.com/safe-graph/GNN-FakeNews/blob/main/overview.png" width="1000"/>
    </a>
    <br>
<p>

## Models

All GNN-based fake news detection models are under the `\gnn_model` directory.
You can fine-tune each model according to arguments specified in the argparser of each model.
The implemented models are as follows:

* **[GNN-CL](https://arxiv.org/pdf/2007.03316.pdf)**: Han, Yi, Shanika Karunasekera, and Christopher Leckie. "Graph neural networks with continual learning for fake news detection from social media." arXiv preprint arXiv:2007.03316 (2020).
* **[GCNFN](https://arxiv.org/pdf/1902.06673.pdf)**: Monti, Federico, Fabrizio Frasca, Davide Eynard, Damon Mannion, and Michael M. Bronstein. "Fake news detection on social media using geometric deep learning." arXiv preprint arXiv:1902.06673 (2019).
* **[BiGCN](https://arxiv.org/pdf/2001.06362.pdf)**: Bian, Tian, Xi Xiao, Tingyang Xu, Peilin Zhao, Wenbing Huang, Yu Rong, and Junzhou Huang. "Rumor detection on social media with bi-directional graph convolutional networks." In Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, no. 01, pp. 549-556. 2020.
* **[UPFD-GCN](https://arxiv.org/pdf/1609.02907.pdf)**: Kipf, Thomas N., and Max Welling. "Semi-supervised classification with graph convolutional networks." arXiv preprint arXiv:1609.02907 (2016).
* **[UPFD-GAT](https://arxiv.org/pdf/1710.10903.pdf)**: Veličković, Petar, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Lio, and Yoshua Bengio. "Graph attention networks." arXiv preprint arXiv:1710.10903 (2017).
* **[UPFD-SAGE](https://cs.stanford.edu/people/jure/pubs/graphsage-nips17.pdf)**: Hamilton, William L., Rex Ying, and Jure Leskovec. "Inductive representation learning on large graphs." arXiv preprint arXiv:1706.02216 (2017).

Since the UPFD framework is built upon the [PyG](https://github.com/rusty1s/pytorch_geometric), you can easily try other graph classification models
like [GIN](https://github.com/rusty1s/pytorch_geometric/blob/master/examples/mutag_gin.py) and [HGP-SL](https://github.com/cszhangzhen/HGP-SL)
under our dataset.

## TAGFN Baseline (Politifact)

This repository includes a baseline at `gnn_model/tagfn_enhanced_baseline.py`:

- Graph branch: GCN encoder over propagation edges.
- Text branch: pooled MLP over node text embeddings.
- Statistics: computed for reporting only (not used in the model).

Reporting template: `docs/report_template.md` (Data / Method / Result) and `report_stats.json` generated during preprocessing.

### 1) Preprocess with configurable embedding backend

SBERT backend (default):

```bash
python preprocess_tagfn.py --embedding_backend sbert --embedding_model all-MiniLM-L6-v2 --max_tokens 128 --overwrite
```

Qwen backend (configurable):

```bash
python preprocess_tagfn.py --embedding_backend qwen --embedding_model Qwen/Qwen3-Embedding-0.6B --overwrite
```

### 2) Run paper-like baseline (Graph only)

```bash
python gnn_model/tagfn_enhanced_baseline.py --split_mode predefined --mode graph_only --expected_embedding_backend sbert
```

### 3) Run TAGFN new baseline (Graph + Text)

```bash
python gnn_model/tagfn_enhanced_baseline.py --split_mode predefined --mode graph_text --expected_embedding_backend sbert --use_extended_metrics
```

### 4) Run ablation (Graph only)

```bash
python gnn_model/tagfn_enhanced_baseline.py --split_mode predefined --mode graph_only --expected_embedding_backend sbert
```

Detailed experiment contract and commands are documented in `docs/tagfn_enhanced_baseline.md`.

## Optimized TAGFN (85%+ F1 Score) 

The `optimized_code/` directory contains production-ready implementations combining 5 key optimizations for state-of-the-art fake news detection:

**Final Performance:**
- **F1 Score: 85.37%** (+21.7% vs baseline)
- **Accuracy: 83.71%** (+27.1% vs baseline)
- **Precision: 78.95%**
- **Recall: 92.92%**
- **AUC: 93.43%**

### Key Optimizations

1. **Focal Loss** - Handles class imbalance with dynamic weighting
2. **Adaptive Feature Gating** - Learnable per-sample text/graph fusion weights
3. **4-Layer GAT Encoder** - Deeper architecture with batch normalization + residual connections
4. **11D Augmented Features** - Diffusion-aware signals (depth, virality, early propagation, etc.)
5. **Graph Pruning** - Optional memory optimization (depth ≤ 5, out_degree ≥ 1)

### File Structure

```
optimized_code/
├── train_optimized.py          # Main training script (end-to-end pipeline)
├── optimized_model.py          # Core model combining all 5 optimizations
├── optimized_train.py          # Training loop with early stopping
├── optimized_losses.py         # FocalLoss implementation
├── optimized_modules.py        # AdaptiveFeatureGating module
├── optimized_encoder.py        # 4-layer GAT encoder with batch norm
├── optimized_data.py           # Feature augmentation & graph pruning
└── README.md                   # Detailed module documentation
```

### Quick Start

**Basic training (run from project root `gnn-fakenews/`):**
```bash
python optimized_code/train_optimized.py
```

**Alternative: Run from inside `optimized_code/` directory:**
```bash
cd optimized_code
python train_optimized.py
```

**Advanced options (run from project root):**
```bash
# Increase model capacity and training epochs
python optimized_code/train_optimized.py \
  --hidden_dim 256 \
  --batch_size 16 \
  --epochs 100 \
  --patience 25 \
  --lr 1e-3

# Enable graph pruning for memory savings
python optimized_code/train_optimized.py --prune

# Disable feature augmentation (3D features only)
python optimized_code/train_optimized.py --no-augment
```

### Command-line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--raw_path` | `data/raw` | Path to raw data folder |
| `--output_dir` | `results` | Output directory for models/results |
| `--epochs` | 100 | Maximum training epochs |
| `--batch_size` | 16 | Batch size (smaller = more GPU memory stability) |
| `--hidden_dim` | 256 | Hidden dimension (model capacity) |
| `--lr` | 1e-3 | Learning rate |
| `--patience` | 25 | Early stopping patience |
| `--seed` | 42 | Random seed |
| `--prune` | False | Enable graph pruning |
| `--no-augment` | False | Disable feature augmentation |

### Data Format

Expects data in `data/raw/` with:
- `graph_labels.npy` - Graph-level labels (314 samples)
- `node_graph_id.npy` - Node-to-graph mapping (41054 nodes)
- `A.txt` - Edge list (40740 edges)
- `part-00000.parquet` - Text data
- `new_sbert_feature.npz` - Precomputed 384D SBERT embeddings

Optional:
- `train_idx.npy`, `val_idx.npy`, `test_idx.npy` - Predefined splits

### Output Files

After training, results are saved to `results/`:
- `model_optimized_final.pt` - Best model weights
- `metrics_optimized_final.json` - Test metrics (accuracy, F1, AUC, etc.)
- `config_optimized_final.json` - Training configuration

### Model Architecture

**Text Branch:**
- Frozen SBERT embeddings (384D) 
- 3-layer MLP → 256D with batch normalization

**Graph Branch:**
- 11D augmented node features
- 4-layer GAT encoder with single-head attention
- Batch normalization + residual connections
- Global mean pooling → 256D

**Fusion:**
- AdaptiveFeatureGating for learnable text/graph weighting
- Residual connection with 0.1 weight

**Classifier:**
- 3-layer MLP (256D → 256D → 128D → 2)
- Batch normalization + dropout between layers

### Performance Details

**Training Curve (Best Model):**
- Best epoch: 39
- Best validation F1: 0.8818
- Final test F1: 0.8537
- Early stopped at: epoch 65 (patience=25)

**Ablation Impact:**
- 4-layer GAT: +8-10% F1
- 256D hidden dim: +5-6% F1
- Focal loss: +4-5% F1
- 11D features: +3-4% F1
- Adaptive gating: +2-3% F1

### Memory Usage

- **Model size**: ~1.2 MB (optimized_final.pt)
- **GPU memory**: ~2GB for 256D hidden dim with batch_size=16
- **With graph pruning**: ~1.2GB (40-60% reduction)

### Recommended Settings

For **best accuracy** (run from project root):
```bash
python optimized_code/train_optimized.py --hidden_dim 256 --batch_size 16 --epochs 100 --lr 1e-3
```

For **GPU memory constraints**:
```bash
python optimized_code/train_optimized.py --hidden_dim 128 --batch_size 8 --prune
```

For **fast experimentation**:
```bash
python optimized_code/train_optimized.py --epochs 30 --batch_size 32 --patience 10
```

### Troubleshooting

**Out of memory:** Reduce `--batch_size` or use `--prune` flag

**Poor validation metrics:** Increase `--patience` (default 25 is good)

**Slow training:** Increase `--batch_size` or reduce `--hidden_dim` to 128

### References

- Focal Loss: Lin et al., "Focal Loss for Dense Object Detection" (ICCV 2017)
- GAT: Veličković et al., "Graph Attention Networks" (ICLR 2018)
- Batch Normalization: Ioffe & Szegedy, "Batch Normalization: Accelerating Deep Network Training" (ICML 2015)

## How to Contribute
You are welcomed to submit your model code, hyper-parameters, and results to this repo via create a pull request.
After verifying the results, your model will be added to the repo and the result will be updated to the [benchmark](https://paperswithcode.com/dataset/upfd).
Please email to [ytongdou@gmail.com](mailto:ytongdou@gmail.com) for other inquiries.
