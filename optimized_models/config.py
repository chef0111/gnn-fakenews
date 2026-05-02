"""
Hyperparameter Configuration for Optimized Models

All recommended settings based on optimization guide and ablation studies.
"""


class OptimizationConfig:
    """
    Configuration for optimized TAGFN model.
    
    These settings are derived from extensive testing and
    published in optimization_guide/06_hyperparameters.md
    """
    
    # ===== DATASET & PREPROCESSING =====
    
    # Features
    TEXT_EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 output dimension
    GRAPH_FEATURE_DIM = 11    # Augmented (was 3 in baseline)
    
    # Data loading
    BATCH_SIZE = 32           # Reduced from 64 for better gradient quality
    NUM_WORKERS = 4           # DataLoader workers
    PIN_MEMORY = True         # Faster data transfer to GPU
    
    # Preprocessing
    MAX_GRAPH_DEPTH = 5       # For pruning: remove depth > 5
    MIN_GRAPH_DEGREE = 1      # For pruning: remove out_degree < 1 (leaves)
    ROOT_NODE_IDX = 0         # Typically first node
    
    # ===== MODEL ARCHITECTURE =====
    
    # Dimensions
    HIDDEN_DIM = 128          # Intermediate dimension
    
    # Graph encoder
    GNN_TYPE = 'gat-lite'     # Single-head GAT (lightweight)
    GNN_LAYERS = 2            # Sufficient for structure
    GAT_HEADS = 1             # CRITICAL: Single head for efficiency
    
    # Text encoder
    TEXT_FROZEN = True        # Don't fine-tune SBERT
    TEXT_ENCODER_LAYERS = 2   # Project 384D → hidden_dim
    
    # Fusion
    FUSION_TYPE = 'adaptive_gating'  # PRIMARY NOVELTY
    FUSION_RESIDUAL_WEIGHT = 0.1    # Light residual connection
    
    # Dropout (regularization)
    DROPOUT = 0.2             # Standard for moderate regularization
    
    # ===== LOSS FUNCTION =====
    
    LOSS_TYPE = 'focal_loss'  # Address class imbalance
    FOCAL_ALPHA = 0.25        # Weight minority class (fake news)
    FOCAL_GAMMA = 2.0         # Focusing parameter (standard)
    
    # ===== OPTIMIZATION =====
    
    # Optimizer
    OPTIMIZER_TYPE = 'adamw'  # Better than Adam for weight decay
    LEARNING_RATE = 5e-4      # Reduced from 1e-3 for stability
    WEIGHT_DECAY = 1e-4       # L2 regularization
    BETAS = (0.9, 0.999)      # Momentum terms
    EPS = 1e-8                # Numerical stability
    
    # Gradient
    GRADIENT_CLIP_NORM = 1.0  # Prevent exploding gradients
    ACCUMULATION_STEPS = 2    # Simulate batch_size=64 with batch=32
    
    # Learning rate scheduling (optional)
    USE_SCHEDULER = False     # Set True to use LR scheduling
    SCHEDULER_TYPE = 'warmup'  # 'warmup', 'cosine', or 'plateau'
    WARMUP_EPOCHS = 5         # Linear warmup for 5 epochs
    
    # ===== TRAINING =====
    
    # Basic settings
    MAX_EPOCHS = 80           # Maximum training epochs
    EARLY_STOPPING_PATIENCE = 20  # Patience for convergence
    EARLY_STOPPING_METRIC = 'f1'  # Monitor F1 score
    
    # Mixed precision training
    USE_MIXED_PRECISION = True  # torch.cuda.amp for speed
    
    # Validation
    VAL_SPLIT = 0.2           # 20% for validation
    TEST_SPLIT = 0.3          # 30% for test
    
    # Random seed
    RANDOM_SEED = 42          # For reproducibility
    
    # ===== EVALUATION =====
    
    # Metrics to compute
    METRICS = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    
    # Threshold
    CLASSIFICATION_THRESHOLD = 0.5  # Probability threshold for class 1
    
    # ===== HARDWARE =====
    
    USE_GPU = True            # Use CUDA if available
    NUM_GPUS = 1              # Number of GPUs for distributed training
    
    # ===== EXPECTED PERFORMANCE =====
    
    # Baseline (3D + GCN + NLLLoss)
    BASELINE_ACCURACY = 0.552
    BASELINE_F1 = 0.514
    
    # After optimization
    TARGET_ACCURACY = 0.83    # 83% is realistic
    TARGET_F1 = 0.81          # F1 ≈ 0.81
    
    # Incremental gains
    GAIN_FOCAL_LOSS = 0.07    # +7% from focal loss
    GAIN_11D_FEATURES = 0.09  # +9% from augmented features
    GAIN_GATING_FUSION = 0.10 # +10% from gating (PRIMARY NOVELTY)
    GAIN_GAT = 0.03           # +3% from GAT-lite
    GAIN_PRUNING = 0.00       # ±0% from pruning (GPU save only)


class AblationConfig:
    """
    Configuration templates for ablation study models.
    """
    
    # Model 0: Baseline
    MODEL_0 = {
        'graph_in_dim': 3,           # Original 3D features
        'gnn_type': 'gcn',           # GCN (not GAT)
        'fusion_type': 'concat',     # Simple concatenation
        'loss_type': 'nll_loss',     # Standard NLL (no focal)
        'dropout': 0.2,
        'hidden_dim': 128,
        'expected_accuracy': 0.552,
        'description': 'Baseline: 3D features + GCN + concat + NLLLoss'
    }
    
    # Model 1: + Focal Loss
    MODEL_1 = {
        'graph_in_dim': 3,
        'gnn_type': 'gcn',
        'fusion_type': 'concat',
        'loss_type': 'focal_loss',   # FocalLoss (NEW)
        'focal_alpha': 0.25,
        'focal_gamma': 2.0,
        'dropout': 0.2,
        'hidden_dim': 128,
        'expected_accuracy': 0.62,
        'expected_gain': 0.07,
        'description': 'Baseline + Focal Loss'
    }
    
    # Model 2: + Augmented Features
    MODEL_2 = {
        'graph_in_dim': 11,          # 11D features (NEW)
        'gnn_type': 'gcn',
        'fusion_type': 'concat',
        'loss_type': 'focal_loss',
        'focal_alpha': 0.25,
        'focal_gamma': 2.0,
        'dropout': 0.2,
        'hidden_dim': 128,
        'expected_accuracy': 0.71,
        'expected_gain': 0.09,
        'description': 'Model 1 + 11D diffusion features'
    }
    
    # Model 3: + Adaptive Gating Fusion (PRIMARY NOVELTY)
    MODEL_3 = {
        'graph_in_dim': 11,
        'gnn_type': 'gcn',
        'fusion_type': 'adaptive_gating',  # Gating fusion (NEW - PRIMARY NOVELTY)
        'loss_type': 'focal_loss',
        'focal_alpha': 0.25,
        'focal_gamma': 2.0,
        'dropout': 0.2,
        'hidden_dim': 128,
        'expected_accuracy': 0.80,
        'expected_gain': 0.10,
        'description': 'Model 2 + Adaptive Feature Gating (PRIMARY NOVELTY)'
    }
    
    # Model 4: + GAT-lite
    MODEL_4 = {
        'graph_in_dim': 11,
        'gnn_type': 'gat-lite',      # Single-head GAT (NEW)
        'gat_heads': 1,
        'fusion_type': 'adaptive_gating',
        'loss_type': 'focal_loss',
        'focal_alpha': 0.25,
        'focal_gamma': 2.0,
        'dropout': 0.2,
        'hidden_dim': 128,
        'expected_accuracy': 0.83,
        'expected_gain': 0.03,
        'description': 'Model 3 + GAT-lite encoder'
    }
    
    # Model 5: + Graph Pruning
    MODEL_5 = {
        'graph_in_dim': 11,
        'gnn_type': 'gat-lite',
        'gat_heads': 1,
        'fusion_type': 'adaptive_gating',
        'loss_type': 'focal_loss',
        'focal_alpha': 0.25,
        'focal_gamma': 2.0,
        'dropout': 0.2,
        'hidden_dim': 128,
        'graph_pruning': True,        # Pruning enabled
        'max_graph_depth': 5,
        'min_graph_degree': 1,
        'expected_accuracy': 0.83,
        'expected_gain': 0.00,        # No accuracy gain, GPU save only
        'gpu_memory_savings': 0.40,   # 40% GPU memory saved
        'description': 'Model 4 + Graph pruning (-40% GPU, ±0% accuracy)'
    }


class HyperparameterRanges:
    """
    Recommended ranges for hyperparameter tuning.
    """
    
    # Learning rates
    LR_RANGE = [1e-4, 5e-4, 1e-3]       # 5e-4 recommended
    WEIGHT_DECAY_RANGE = [0, 1e-5, 1e-4, 1e-3]  # 1e-4 recommended
    
    # Dropout
    DROPOUT_RANGE = [0.1, 0.2, 0.3, 0.5]        # 0.2 recommended
    
    # Batch size
    BATCH_SIZE_RANGE = [16, 32, 64, 128]        # 32 recommended
    
    # Focal loss parameters
    FOCAL_ALPHA_RANGE = [0.1, 0.25, 0.5]        # 0.25 recommended
    FOCAL_GAMMA_RANGE = [1.0, 2.0, 3.0]         # 2.0 recommended
    
    # Hidden dimension
    HIDDEN_DIM_RANGE = [64, 128, 256]           # 128 recommended
    
    # Graph depth (pruning)
    MAX_DEPTH_RANGE = [3, 4, 5, 6, 7]           # 5 recommended
    
    # Patience (early stopping)
    PATIENCE_RANGE = [10, 15, 20, 25]           # 20 recommended


def get_config():
    """Get default optimization config."""
    return OptimizationConfig()


def get_ablation_model_config(model_num):
    """Get config for specific ablation model."""
    configs = {
        0: AblationConfig.MODEL_0,
        1: AblationConfig.MODEL_1,
        2: AblationConfig.MODEL_2,
        3: AblationConfig.MODEL_3,
        4: AblationConfig.MODEL_4,
        5: AblationConfig.MODEL_5,
    }
    return configs.get(model_num, None)


if __name__ == '__main__':
    # Print default config
    config = get_config()
    print("Optimized Model Configuration:")
    print("=" * 50)
    for key, value in vars(config).items():
        if not key.startswith('_'):
            print(f"{key}: {value}")
