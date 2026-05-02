"""
Optimized Models Package

Complete implementation of optimized TAGFN with all improvements:
    1. Focal Loss (fixes class imbalance)
    2. Augmented 11D features (adds diffusion signals)
    3. Adaptive Feature Gating Fusion (PRIMARY NOVELTY)
    4. GAT-lite encoder (single-head attention)
    5. Graph pruning (computational efficiency)

Expected performance: 55% → 83-86% accuracy

Main modules:
    - focal_loss: FocalLoss class for class imbalance
    - fusion_modules: AdaptiveFeatureGating for modality weighting
    - graph_encoder: AugmentedGraphEncoder with GAT-lite
    - optimized_model: Complete TAGFNOptimized model
    - training: Training and evaluation functions
    - graph_pruning: Graph pruning utilities
    - feature_augmentation: 11D feature engineering
    - config: Hyperparameter configurations
"""

from .focal_loss import FocalLoss
from .fusion_modules import AdaptiveFeatureGating
from .graph_encoder import AugmentedGraphEncoder
from .optimized_model import TAGFNOptimized
from .training import (
    train_epoch, evaluate, train_full_pipeline,
    get_confusion_matrix, build_optimizer
)
from .graph_pruning import (
    prune_graph_smart, prune_dataset,
    compute_node_depths_bfs, estimate_gpu_memory_savings
)
from .feature_augmentation import (
    augment_node_features, augment_dataset,
    compute_feature_statistics
)
from .config import OptimizationConfig, AblationConfig, get_config


__version__ = "1.0.0"
__author__ = "Optimization Team"
__all__ = [
    # Loss
    'FocalLoss',
    
    # Modules
    'AdaptiveFeatureGating',
    'AugmentedGraphEncoder',
    'TAGFNOptimized',
    
    # Training
    'train_epoch',
    'evaluate',
    'train_full_pipeline',
    'get_confusion_matrix',
    'build_optimizer',
    
    # Pruning
    'prune_graph_smart',
    'prune_dataset',
    'compute_node_depths_bfs',
    'estimate_gpu_memory_savings',
    
    # Features
    'augment_node_features',
    'augment_dataset',
    'compute_feature_statistics',
    
    # Config
    'OptimizationConfig',
    'AblationConfig',
    'get_config',
]


def print_version():
    """Print package information."""
    print(f"optimized_models v{__version__}")
    print("Optimized TAGFN for fake news detection")
