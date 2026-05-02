import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from optimized_code.optimized_losses import FocalLoss
from optimized_code.optimized_model import TAGFNOptimized
from optimized_code.optimized_data import augment_dataset, prune_dataset
from optimized_code.optimized_train import (
    train_full_pipeline,
    build_optimizer,
    set_seed,
    create_cosine_scheduler_with_warmup,
)


def load_raw_parquet_data(raw_path='data/raw'):
    """
    Load raw TAGFN data from parquet + numpy files.
    
    Files expected in raw_path:
        - graph_labels.npy: Graph labels (num_graphs,)
        - node_graph_id.npy: Node to graph mapping (num_nodes,)
        - A.txt: Edge list (src, dst)
        - part-00000.parquet: Text data (num_nodes, 1)
        - new_sbert_feature.npz: Pre-computed SBERT embeddings (num_nodes, 384)
        - [optional] train_idx.npy, val_idx.npy, test_idx.npy: Pre-defined splits
    
    Args:
        raw_path: Path to raw data directory (can be relative or absolute)
    
    Returns:
        dict with all loaded data
    """
    # Resolve path relative to project root
    if not os.path.isabs(raw_path):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        raw_path = os.path.join(project_root, raw_path)
    
    print(f"Loading raw data from {raw_path}...")
    
    data_dict = {}
    
    # Load labels
    labels_path = os.path.join(raw_path, 'graph_labels.npy')
    data_dict['labels'] = np.load(labels_path)
    print(f"  ✓ Labels: {data_dict['labels'].shape}")
    
    # Load node-to-graph mapping
    node_graph_id_path = os.path.join(raw_path, 'node_graph_id.npy')
    data_dict['node_graph_id'] = np.load(node_graph_id_path)
    print(f"  ✓ Node-graph ID: {data_dict['node_graph_id'].shape}")
    
    # Load edges
    edges_path = os.path.join(raw_path, 'A.txt')
    edges_df = pd.read_csv(edges_path, header=None, names=['src', 'dst'], dtype=np.int64)
    data_dict['edges_df'] = edges_df
    print(f"  ✓ Edges: {edges_df.shape}")
    
    # Load text (parquet)
    text_path = os.path.join(raw_path, 'part-00000.parquet')
    text_df = pd.read_parquet(text_path)
    data_dict['text_df'] = text_df
    print(f"  ✓ Text: {text_df.shape}")
    
    # Load pre-computed SBERT embeddings
    sbert_path = os.path.join(raw_path, 'new_sbert_feature.npz')
    sbert_sparse = sp.load_npz(sbert_path)
    data_dict['sbert_embeddings'] = sbert_sparse.toarray()  # Convert to dense
    print(f"  ✓ SBERT embeddings: {data_dict['sbert_embeddings'].shape}")
    
    # Load pre-defined splits (if available)
    train_idx_path = os.path.join(raw_path, 'train_idx.npy')
    val_idx_path = os.path.join(raw_path, 'val_idx.npy')
    test_idx_path = os.path.join(raw_path, 'test_idx.npy')
    
    has_splits = all(os.path.exists(p) for p in [train_idx_path, val_idx_path, test_idx_path])
    
    if has_splits:
        data_dict['train_idx'] = np.load(train_idx_path)
        data_dict['val_idx'] = np.load(val_idx_path)
        data_dict['test_idx'] = np.load(test_idx_path)
        print(f"  ✓ Train split: {data_dict['train_idx'].shape[0]} graphs")
        print(f"  ✓ Val split: {data_dict['val_idx'].shape[0]} graphs")
        print(f"  ✓ Test split: {data_dict['test_idx'].shape[0]} graphs")
    else:
        print("  ⚠ Pre-defined splits not found (will use random split)")
    
    return data_dict


def create_pyg_graphs_from_raw(data_dict):
    """
    Create PyG Data objects from raw parquet + numpy data.
    
    Args:
        data_dict: Dict from load_raw_parquet_data()
    
    Returns:
        list of PyG Data objects
    """
    labels = data_dict['labels']
    node_graph_id = data_dict['node_graph_id']
    edges_df = data_dict['edges_df']
    text_df = data_dict['text_df']
    sbert_embeddings = data_dict['sbert_embeddings']
    
    num_graphs = len(labels)
    num_nodes = len(node_graph_id)
    
    print(f"\nCreating PyG graphs...")
    print(f"  Total graphs: {num_graphs}")
    print(f"  Total nodes: {num_nodes}")
    
    # Build edge index
    src_nodes = edges_df['src'].to_numpy(dtype=np.int64)
    dst_nodes = edges_df['dst'].to_numpy(dtype=np.int64)
    edge_index_tensor = torch.tensor(
        np.stack([src_nodes, dst_nodes], axis=0),
        dtype=torch.long
    )
    
    # Get text column
    text_col = '0' if '0' in text_df.columns else text_df.columns[0]
    
    graphs = []
    
    for g_id in tqdm(range(num_graphs), desc='Creating graphs'):
        # Get nodes for this graph
        graph_nodes = np.where(node_graph_id == g_id)[0]
        
        if len(graph_nodes) == 0:
            continue
        
        # Create node mapping for this graph
        old_to_new = {old_id: new_id for new_id, old_id in enumerate(graph_nodes)}
        num_nodes_in_graph = len(graph_nodes)
        
        # Get text for these nodes
        try:
            raw_texts = text_df.iloc[graph_nodes][text_col].fillna('').astype(str).tolist()
        except Exception as e:
            print(f"Warning: Error getting text for graph {g_id}: {e}")
            raw_texts = [''] * len(graph_nodes)
        
        # Get SBERT embeddings for these nodes
        text_embeddings = torch.from_numpy(
            sbert_embeddings[graph_nodes]
        ).float()  # (num_nodes, 384)
        
        # Filter edges for this graph
        edge_list = []
        for i, (src, dst) in enumerate(zip(src_nodes, dst_nodes)):
            if src in old_to_new and dst in old_to_new:
                edge_list.append([old_to_new[src], old_to_new[dst]])
        
        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        
        # Compute node features (3D: in_degree, out_degree, root_flag)
        in_degree = torch.zeros(num_nodes_in_graph, dtype=torch.float)
        out_degree = torch.zeros(num_nodes_in_graph, dtype=torch.float)
        
        if edge_index.numel() > 0:
            src_list = edge_index[0].tolist()
            dst_list = edge_index[1].tolist()
            for src, dst in zip(src_list, dst_list):
                out_degree[src] += 1
                in_degree[dst] += 1
        
        # Infer root (node with in_degree 0, or node 0)
        root_candidates = torch.where(in_degree == 0)[0]
        root_idx = root_candidates[0].item() if len(root_candidates) > 0 else 0
        
        root_flag = torch.zeros(num_nodes_in_graph, dtype=torch.float)
        root_flag[root_idx] = 1.0
        
        # Stack features
        node_features = torch.stack([in_degree, out_degree, root_flag], dim=1)  # (num_nodes, 3)
        
        # Create PyG Data
        data = Data(
            x=node_features,
            edge_index=edge_index,
            y=torch.tensor(labels[g_id], dtype=torch.long),
            text_x=text_embeddings,
            graph_id=torch.tensor(g_id, dtype=torch.long),
        )
        
        graphs.append(data)
    
    print(f"  Created {len(graphs)} valid graphs")
    return graphs


def split_datasets_or_use_predefined(graphs, data_dict, seed=42):
    """
    Split into train/val/test using predefined indices or random split.
    
    Args:
        graphs: List of PyG Data objects
        data_dict: Dict from load_raw_parquet_data()
        seed: Random seed for random split
    
    Returns:
        (train_graphs, val_graphs, test_graphs)
    """
    if 'train_idx' in data_dict:
        # Use pre-defined splits
        print("\nUsing pre-defined splits...")
        train_idx = data_dict['train_idx']
        val_idx = data_dict['val_idx']
        test_idx = data_dict['test_idx']
        
        train_graphs = [graphs[i] for i in train_idx if i < len(graphs)]
        val_graphs = [graphs[i] for i in val_idx if i < len(graphs)]
        test_graphs = [graphs[i] for i in test_idx if i < len(graphs)]
    else:
        # Random split
        print("\nRandom split...")
        np.random.seed(seed)
        n = len(graphs)
        
        indices = np.random.permutation(n)
        train_idx = indices[:int(n * 0.7)]
        val_idx = indices[int(n * 0.7):int(n * 0.8)]
        test_idx = indices[int(n * 0.8):]
        
        train_graphs = [graphs[i] for i in train_idx]
        val_graphs = [graphs[i] for i in val_idx]
        test_graphs = [graphs[i] for i in test_idx]
    
    print(f"  Train: {len(train_graphs)} graphs")
    print(f"  Val:   {len(val_graphs)} graphs")
    print(f"  Test:  {len(test_graphs)} graphs")
    
    return train_graphs, val_graphs, test_graphs


def main():
    parser = argparse.ArgumentParser(description='Train optimized TAGFN on raw parquet data')
    parser.add_argument('--raw_path', type=str, default='data/raw', 
                       help='Path to raw data folder')
    parser.add_argument('--output_dir', type=str, default='results', 
                       help='Output directory for models and results')
    parser.add_argument('--epochs', type=int, default=100, 
                       help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=16, 
                       help='Batch size')
    parser.add_argument('--hidden_dim', type=int, default=256, 
                       help='Hidden dimension (increased from 128 for better capacity)')
    parser.add_argument('--lr', type=float, default=1e-3, 
                       help='Learning rate')
    parser.add_argument('--patience', type=int, default=25, 
                       help='Early stopping patience')
    parser.add_argument('--seed', type=int, default=42, 
                       help='Random seed')
    parser.add_argument('--no-augment', action='store_true', default=False,
                       help='Disable feature augmentation (3D features only)')
    parser.add_argument('--prune', action='store_true', default=False, 
                       help='Prune graphs (remove deep nodes)')
    parser.add_argument('--num_workers', type=int, default=0, 
                       help='Number of workers for data loader')
    args = parser.parse_args()
    
    # Augmentation is enabled by default (disable with --no-augment)
    args.augment = not args.no_augment
    
    # Setup
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*80)
    print("OPTIMIZED TAGFN - RAW PARQUET DATA")
    print("="*80)
    print(f"Raw data path: {args.raw_path}")
    print(f"Output dir: {args.output_dir}")
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Augment: {args.augment}")
    print(f"Prune: {args.prune}")
    print("="*80)
    
    # Load raw data
    data_dict = load_raw_parquet_data(args.raw_path)
    
    # Create PyG graphs
    graphs = create_pyg_graphs_from_raw(data_dict)
    
    # Augment features
    if args.augment:
        print(f"\nAugmenting features (3D → 11D)...")
        graphs = augment_dataset(graphs, root_idx=0)
        graph_in_dim = 11
    else:
        graph_in_dim = 3
    
    # Prune graphs
    if args.prune:
        print(f"\nPruning graphs (depth <= 5)...")
        graphs = prune_dataset(graphs, max_depth=5, min_degree=1)
    
    # Split datasets
    train_graphs, val_graphs, test_graphs = split_datasets_or_use_predefined(
        graphs, data_dict, seed=args.seed
    )
    
    # Create data loaders
    print(f"\nCreating data loaders (batch_size={args.batch_size})...")
    train_loader = DataLoader(
        train_graphs,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False,
    )
    val_loader = DataLoader(
        val_graphs,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False,
    )
    test_loader = DataLoader(
        test_graphs,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False,
    )
    
    # Build model
    print(f"\nBuilding optimized model...")
    model = TAGFNOptimized(
        text_frozen_dim=384,      # SBERT dim
        graph_in_dim=graph_in_dim,  # 11D if augmented, 3D otherwise
        hidden_dim=args.hidden_dim,
        dropout=0.2,
        mode='graph_text',
    ).to(device)
    
    print(f"  Total parameters: {model.count_parameters():,}")
    
    # Loss and optimizer
    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=1e-4)
    
    print(f"  Loss: FocalLoss (α=0.25, γ=2.0)")
    print(f"  Optimizer: AdamW (lr={args.lr}, weight_decay=1e-4)")
    
    # Setup learning rate scheduler with warmup
    warmup_epochs = max(1, int(args.epochs * 0.1))
    steps_per_epoch = len(train_loader)
    scheduler = create_cosine_scheduler_with_warmup(
        optimizer,
        warmup_epochs=warmup_epochs,
        total_epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
    )
    print(f"  Scheduler: Cosine Annealing with Linear Warmup")
    print(f"    - Warmup: {warmup_epochs} epochs")
    
    # Train
    model, test_metrics = train_full_pipeline(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=args.epochs,
        patience=args.patience,
        use_mixed_precision=True,
        scheduler=scheduler,
    )
    
    # Save results
    print("\n" + "="*80)
    print("SAVING RESULTS")
    print("="*80)
    
    model_path = os.path.join(args.output_dir, 'model_optimized_final.pt')
    torch.save(model.state_dict(), model_path)
    print(f"✓ Model saved to: {model_path}")
    
    metrics_path = os.path.join(args.output_dir, 'metrics_optimized_final.json')
    with open(metrics_path, 'w') as f:
        json.dump(test_metrics, f, indent=2)
    print(f"✓ Metrics saved to: {metrics_path}")
    
    # Save config
    config = {
        'raw_path': args.raw_path,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'hidden_dim': args.hidden_dim,
        'learning_rate': args.lr,
        'patience': args.patience,
        'seed': args.seed,
        'augment': args.augment,
        'prune': args.prune,
        'device': str(device),
        'num_train': len(train_graphs),
        'num_val': len(val_graphs),
        'num_test': len(test_graphs),
    }
    config_path = os.path.join(args.output_dir, 'config_optimized_final.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✓ Config saved to: {config_path}")
    
    # Print final summary
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print(f"Test Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall:    {test_metrics['recall']:.4f}")
    print(f"Test F1:        {test_metrics['f1']:.4f}")
    print(f"Test AUC:       {test_metrics['auc']:.4f}")
    print("="*80)
    print("\n✓ Training complete!")


if __name__ == '__main__':
    main()
