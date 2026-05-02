"""
Graph Feature Augmentation

Extend 3D node features to 11D with diffusion-aware propagation signals.

Baseline (3D):
    - in_degree: how many users reposted
    - out_degree: how many retweeted this post
    - root_flag: is this the root post?

Augmented (11D):
    - depth: distance from root (propagation distance)
    - breadth_rank: how many siblings (siblings at same depth)
    - virality_score: in_degree * out_degree (propagation potential)
    - early_propagation_flag: did this retweet early? (depth < 3)
    - normalized_depth: depth / max_depth (0-1 scale)
    - etc.

Why augmentation helps:
    - Early retweets (depth 0-3) are golden signals for fake news
    - Fake news spreads faster and wider
    - Diffusion features capture this propagation pattern
    - Expected improvement: +6-10% accuracy
"""

import torch
import numpy as np
from collections import deque


def compute_node_depths_bfs(edge_index, root_idx, num_nodes):
    """Compute BFS depth for each node from root."""
    depth = torch.full((num_nodes,), -1, dtype=torch.long)
    depth[root_idx] = 0
    
    # Build adjacency list
    adj = [[] for _ in range(num_nodes)]
    edge_src = edge_index[0].cpu().numpy() if edge_index.is_cuda else edge_index[0].numpy()
    edge_dst = edge_index[1].cpu().numpy() if edge_index.is_cuda else edge_index[1].numpy()
    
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


def compute_breadth_at_each_depth(edge_index, depth_tensor, num_nodes):
    """
    Compute breadth (number of siblings) at each depth level.
    
    Args:
        edge_index: Graph edges
        depth_tensor: Depth of each node
        num_nodes: Number of nodes
    
    Returns:
        breadth_rank: Number of nodes at same depth as each node
    """
    # Count nodes at each depth
    depth_counts = {}
    for d in depth_tensor:
        d_val = d.item()
        if d_val >= 0:
            depth_counts[d_val] = depth_counts.get(d_val, 0) + 1
    
    # Assign breadth rank
    breadth_rank = torch.zeros(num_nodes, dtype=torch.float)
    for i, d in enumerate(depth_tensor):
        d_val = d.item()
        if d_val >= 0:
            breadth_rank[i] = depth_counts[d_val]
    
    return breadth_rank


def compute_virality_score(x, edge_index, num_nodes):
    """
    Compute virality score: in_degree * out_degree.
    
    High virality = node has high incoming and outgoing edges
    (potential for wide propagation).
    
    Args:
        x: Node features (should include in_degree, out_degree)
        edge_index: Graph edges
        num_nodes: Number of nodes
    
    Returns:
        virality: Virality score for each node
    """
    
    # Compute in-degree and out-degree
    in_degree = torch.bincount(edge_index[1], minlength=num_nodes).float()
    out_degree = torch.bincount(edge_index[0], minlength=num_nodes).float()
    
    # Virality = (in_degree + 1) * (out_degree + 1) - 1
    # (+1 to avoid zero, -1 to center at 0)
    virality = (in_degree + 1) * (out_degree + 1) - 1
    
    return virality


def compute_early_propagation_flag(depth_tensor, threshold=3):
    """
    Binary flag: is this node in early propagation? (depth < threshold)
    
    Why useful:
    - Fake news spreads early and fast
    - Early retweets (depth < 3) are strong signals
    - This captures temporal aspect of propagation
    
    Args:
        depth_tensor: Depth of each node
        threshold: Depth threshold (default 3)
    
    Returns:
        early_flag: Binary flag (1 if depth < threshold, else 0)
    """
    early_flag = torch.zeros_like(depth_tensor, dtype=torch.float)
    early_flag[(depth_tensor >= 0) & (depth_tensor < threshold)] = 1.0
    return early_flag


def augment_node_features(data, root_idx=0, feature_dim=11):
    """
    Augment node features from 3D to 11D with propagation signals.
    
    Input features (typically 3D):
        - in_degree: incoming edges
        - out_degree: outgoing edges
        - root_flag: is root node? (1 if root, else 0)
    
    Output features (11D):
        0. in_degree (original)
        1. out_degree (original)
        2. root_flag (original)
        3. depth (distance from root)
        4. normalized_depth (depth / max_depth)
        5. breadth_rank (number of nodes at same depth)
        6. virality_score (in_degree * out_degree)
        7. early_propagation_flag (1 if depth < 3, else 0)
        8. log_in_degree (log(in_degree + 1))
        9. log_out_degree (log(out_degree + 1))
        10. is_leaf (1 if out_degree == 0, else 0)
    
    Args:
        data: PyG Data object
        root_idx: Index of root node (default 0)
        feature_dim: Target feature dimension (default 11)
    
    Returns:
        data: Data object with augmented features
    """
    
    num_nodes = data.num_nodes
    edge_index = data.edge_index
    
    # Get original features if they exist, else compute
    if data.x is not None and data.x.shape[1] >= 3:
        original_features = data.x  # (num_nodes, 3)
        in_degree = original_features[:, 0]
        out_degree = original_features[:, 1]
        root_flag = original_features[:, 2]
    else:
        # Compute from scratch
        in_degree = torch.bincount(edge_index[1], minlength=num_nodes).float()
        out_degree = torch.bincount(edge_index[0], minlength=num_nodes).float()
        root_flag = torch.zeros(num_nodes, dtype=torch.float)
        root_flag[root_idx] = 1.0
    
    # Compute augmented features
    depth = compute_node_depths_bfs(edge_index, root_idx, num_nodes).float()
    
    # Normalize depth
    max_depth = depth.max().item()
    if max_depth > 0:
        normalized_depth = depth / max_depth
    else:
        normalized_depth = torch.zeros_like(depth)
    
    # Breadth rank
    breadth_rank = compute_breadth_at_each_depth(edge_index, depth.long(), num_nodes)
    
    # Virality score
    virality = compute_virality_score(data.x, edge_index, num_nodes)
    
    # Early propagation flag
    early_flag = compute_early_propagation_flag(depth.long(), threshold=3)
    
    # Log degrees
    log_in_degree = torch.log(in_degree + 1)
    log_out_degree = torch.log(out_degree + 1)
    
    # Is leaf flag
    is_leaf = torch.zeros(num_nodes, dtype=torch.float)
    is_leaf[out_degree == 0] = 1.0
    
    # Stack features
    augmented_features = torch.stack([
        in_degree,              # 0
        out_degree,             # 1
        root_flag,              # 2
        depth,                  # 3
        normalized_depth,       # 4
        breadth_rank,           # 5
        virality,               # 6
        early_flag,             # 7
        log_in_degree,          # 8
        log_out_degree,         # 9
        is_leaf,                # 10
    ], dim=1)  # (num_nodes, 11)
    
    # Ensure we have exactly feature_dim features
    assert augmented_features.shape[1] == feature_dim, \
        f"Expected {feature_dim} features, got {augmented_features.shape[1]}"
    
    # Update data
    data.x = augmented_features
    
    return data


def augment_dataset(dataset, root_idx=0, feature_dim=11):
    """
    Augment all graphs in a dataset.
    
    Args:
        dataset: List or iterable of Data objects
        root_idx: Root node index
        feature_dim: Target feature dimension
    
    Returns:
        augmented_dataset: List of augmented Data objects
    """
    augmented = []
    for data in dataset:
        augmented_data = augment_node_features(data, root_idx, feature_dim)
        augmented.append(augmented_data)
    
    return augmented


def compute_feature_statistics(dataset):
    """
    Compute statistics of augmented features across dataset.
    
    Useful for:
    - Normalization
    - Debugging feature distributions
    - Identifying outliers
    
    Args:
        dataset: Dataset to analyze
    
    Returns:
        stats (dict): Statistics for each feature
    """
    
    all_features = []
    for data in dataset:
        all_features.append(data.x)
    
    all_features = torch.cat(all_features, dim=0)  # (total_nodes, 11)
    
    stats = {}
    for i in range(all_features.shape[1]):
        feat = all_features[:, i]
        stats[f'feature_{i}'] = {
            'mean': feat.mean().item(),
            'std': feat.std().item(),
            'min': feat.min().item(),
            'max': feat.max().item(),
            'median': torch.median(feat).item(),
        }
    
    return stats


def test_feature_augmentation():
    """Test feature augmentation functionality."""
    from torch_geometric.data import Data
    
    # Create dummy graph with basic features
    x = torch.tensor([
        [2, 5, 1],  # node 0: in=2, out=5, root=1
        [5, 3, 0],  # node 1: in=5, out=3, root=0
        [3, 1, 0],  # node 2: in=3, out=1, root=0
        [1, 0, 0],  # node 3: in=1, out=0, root=0 (leaf)
    ], dtype=torch.float)
    
    edge_index = torch.tensor([
        [0, 0, 1, 1, 2],
        [1, 2, 2, 3, 3]
    ])
    
    data = Data(x=x, edge_index=edge_index)
    
    print(f"Original features shape: {data.x.shape}")
    print(f"Original features:\n{data.x}")
    
    # Augment
    augmented = augment_node_features(data, root_idx=0, feature_dim=11)
    
    print(f"\nAugmented features shape: {augmented.x.shape}")
    print(f"Augmented features:\n{augmented.x}")
    
    # Check feature ranges
    print(f"\nFeature statistics:")
    for i in range(augmented.x.shape[1]):
        feat = augmented.x[:, i]
        print(f"  Feature {i}: [{feat.min():.3f}, {feat.max():.3f}]")


if __name__ == '__main__':
    test_feature_augmentation()
