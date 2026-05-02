"""
Main Training Script for Optimized TAGFN

This script demonstrates how to train the optimized model with all improvements.

Usage:
    python main_training.py --model_num 5 --epochs 80 --batch_size 32

Ablation models:
    0: Baseline (3D + GCN + concat + NLLLoss)
    1: Baseline + Focal Loss
    2: Model 1 + 11D features
    3: Model 2 + Adaptive gating fusion (PRIMARY NOVELTY)
    4: Model 3 + GAT-lite encoder
    5: Model 4 + Graph pruning
"""

import argparse
import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn

from torch_geometric.loader import DataLoader

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optimized_models import (
    FocalLoss, TAGFNOptimized, train_full_pipeline,
    build_optimizer, augment_dataset, prune_dataset,
    OptimizationConfig, AblationConfig, get_ablation_model_config
)


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_datasets(data_dir, augment=True, prune=True, config=None):
    """
    Load datasets from preprocessed files.
    
    Args:
        data_dir: Directory containing preprocessed .pt files
        augment: Whether to augment features to 11D
        prune: Whether to prune graphs
        config: Configuration object
    
    Returns:
        train_dataset, val_dataset, test_dataset
    """
    
    if config is None:
        config = OptimizationConfig()
    
    # This is a placeholder - implement based on your dataset loading code
    print(f"Loading datasets from {data_dir}...")
    
    # TODO: Implement dataset loading
    # For now, return None to indicate this needs implementation
    return None, None, None


def build_model(model_num, config=None, device='cuda'):
    """
    Build model based on ablation configuration.
    
    Args:
        model_num: Ablation model number (0-5)
        config: Configuration object
        device: Device to move model to
    
    Returns:
        model: Initialized model
        criterion: Loss function
        optimizer: Optimizer
    """
    
    if config is None:
        config = OptimizationConfig()
    
    # Get ablation config
    ablation_config = get_ablation_model_config(model_num)
    
    print(f"\nBuilding Model {model_num}...")
    print(f"Description: {ablation_config['description']}")
    print(f"Expected accuracy: {ablation_config.get('expected_accuracy', '?')}")
    
    # Determine GNN type
    if ablation_config['gnn_type'] == 'gat-lite':
        gnn_type = 'gat-lite'
    elif ablation_config['gnn_type'] == 'gcn':
        gnn_type = 'gcn'
    else:
        raise ValueError(f"Unknown GNN type: {ablation_config['gnn_type']}")
    
    # Build model
    model = TAGFNOptimized(
        text_frozen_dim=config.TEXT_EMBEDDING_DIM,
        graph_in_dim=ablation_config['graph_in_dim'],
        hidden_dim=config.HIDDEN_DIM,
        dropout=ablation_config['dropout'],
        mode='graph_text'
    ).to(device)
    
    print(f"Model parameters: {model.count_parameters():,}")
    
    # Build loss
    if ablation_config['loss_type'] == 'focal_loss':
        criterion = FocalLoss(
            alpha=ablation_config['focal_alpha'],
            gamma=ablation_config['focal_gamma']
        ).to(device)
        print(f"Loss: FocalLoss (α={ablation_config['focal_alpha']}, γ={ablation_config['focal_gamma']})")
    elif ablation_config['loss_type'] == 'nll_loss':
        criterion = nn.NLLLoss().to(device)
        print(f"Loss: NLLLoss")
    else:
        raise ValueError(f"Unknown loss type: {ablation_config['loss_type']}")
    
    # Build optimizer
    optimizer = build_optimizer(
        model,
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    print(f"Optimizer: AdamW (lr={config.LEARNING_RATE}, wd={config.WEIGHT_DECAY})")
    
    return model, criterion, optimizer


def main(args):
    """Main training function."""
    
    # Setup
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"Device: {device}")
    
    config = OptimizationConfig()
    
    # Load datasets
    print(f"\nLoading datasets from {args.data_dir}...")
    train_dataset, val_dataset, test_dataset = load_datasets(
        args.data_dir,
        augment=not args.no_augment,
        prune=not args.no_prune,
        config=config
    )
    
    if train_dataset is None:
        print("❌ Dataset loading not implemented in this script.")
        print("   Implement load_datasets() to use this script.")
        print("   See optimization_guide/05_implementation_guide.md for reference.")
        return
    
    # Create dataloaders
    print(f"Creating data loaders...")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    # Build model
    model, criterion, optimizer = build_model(args.model_num, config, device)
    
    # Train
    print(f"\nStarting training...")
    model, test_metrics = train_full_pipeline(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=args.epochs,
        patience=config.EARLY_STOPPING_PATIENCE,
        use_mixed_precision=config.USE_MIXED_PRECISION
    )
    
    # Save results
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Save model
        model_path = os.path.join(args.output_dir, f'model_{args.model_num}.pt')
        torch.save(model.state_dict(), model_path)
        print(f"\n✓ Model saved to {model_path}")
        
        # Save metrics
        metrics_path = os.path.join(args.output_dir, f'metrics_{args.model_num}.json')
        with open(metrics_path, 'w') as f:
            json.dump(test_metrics, f, indent=2)
        print(f"✓ Metrics saved to {metrics_path}")
    
    print(f"\n{'='*70}")
    print(f"Training complete!")
    print(f"Model {args.model_num} ({get_ablation_model_config(args.model_num)['description']})")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test F1: {test_metrics['f1']:.4f}")
    print(f"{'='*70}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train optimized TAGFN model'
    )
    
    # Model selection
    parser.add_argument('--model_num', type=int, default=5,
                        help='Ablation model number (0-5), default=5 (full model)')
    
    # Data
    parser.add_argument('--data_dir', type=str, default='./data/tagfn_processed',
                        help='Directory containing preprocessed datasets')
    parser.add_argument('--no_augment', action='store_true',
                        help='Skip feature augmentation to 11D')
    parser.add_argument('--no_prune', action='store_true',
                        help='Skip graph pruning')
    
    # Training
    parser.add_argument('--epochs', type=int, default=80,
                        help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    
    # Output
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Directory to save models and metrics')
    
    args = parser.parse_args()
    
    # Validate model number
    if args.model_num not in range(6):
        print(f"Error: model_num must be 0-5, got {args.model_num}")
        sys.exit(1)
    
    main(args)
