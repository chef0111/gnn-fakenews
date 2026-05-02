import copy
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from tqdm import tqdm


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(model, train_loader, criterion, optimizer, device, scaler=None, gradient_accumulation_steps=1):
    """
    Train for one epoch.
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device (cuda/cpu)
        scaler: GradScaler for mixed precision (optional)
        gradient_accumulation_steps: Steps to accumulate gradients (for batch size simulation)
    
    Returns:
        avg_loss: Average loss over epoch
    """
    model.train()
    total_loss = 0.0
    
    for i, batch in enumerate(tqdm(train_loader, desc='Training')):
        batch = batch.to(device)
        
        # Forward pass
        if scaler is not None:
            # Mixed precision
            with torch.cuda.amp.autocast():
                out = model(batch)
                loss = criterion(out, batch.y)
        else:
            out = model(batch)
            loss = criterion(out, batch.y)
        
        # Backward pass
        loss.backward()
        
        # Gradient accumulation
        if (i + 1) % gradient_accumulation_steps == 0:
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Optimizer step
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            
            optimizer.zero_grad()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    return avg_loss


def evaluate(model, eval_loader, criterion, device):
    """
    Evaluate model on validation/test set.
    
    Args:
        model: Neural network model
        eval_loader: Evaluation data loader
        criterion: Loss function
        device: Device (cuda/cpu)
    
    Returns:
        dict with metrics (accuracy, precision, recall, f1, auc, loss)
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in tqdm(eval_loader, desc='Evaluating'):
            batch = batch.to(device)
            
            out = model(batch)
            loss = criterion(out, batch.y)
            total_loss += loss.item()
            
            # Get predictions
            probs = F.softmax(out, dim=1)
            preds = out.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Prob of fake
    
    avg_loss = total_loss / len(eval_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
    }


def train_full_pipeline(model, train_loader, val_loader, test_loader, criterion, 
                       optimizer, device, epochs=80, patience=20, use_mixed_precision=True):
    """
    Complete training pipeline with early stopping and best model selection.
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device (cuda/cpu)
        epochs: Maximum epochs to train
        patience: Early stopping patience (# of epochs without improvement)
        use_mixed_precision: Use torch.cuda.amp for mixed precision
    
    Returns:
        (best_model, test_metrics)
    """
    scaler = torch.cuda.amp.GradScaler() if use_mixed_precision else None
    best_val_f1 = -1
    best_model_state = None
    patience_count = 0
    
    print(f"\nTraining for up to {epochs} epochs (patience: {patience})...")
    print(f"Device: {device}")
    print(f"Mixed precision: {use_mixed_precision}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print("-" * 80)
    
    for epoch in range(1, epochs + 1):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        
        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)
        val_f1 = val_metrics['f1']
        
        # Test
        test_metrics = evaluate(model, test_loader, criterion, device)
        
        # Print metrics
        print(f"Epoch {epoch:3d} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val F1: {val_f1:.4f} | "
              f"Test Acc: {test_metrics['accuracy']:.4f} | "
              f"Test F1: {test_metrics['f1']:.4f}")
        
        # Early stopping
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = copy.deepcopy(model.state_dict())
            patience_count = 0
            print(f"  ✓ Best model updated (F1: {val_f1:.4f})")
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"\nEarly stopping triggered (patience: {patience})")
                break
    
    # Load best model and evaluate on test set
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    test_metrics = evaluate(model, test_loader, criterion, device)
    
    print("-" * 80)
    print(f"Final Test Metrics:")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1:        {test_metrics['f1']:.4f}")
    print(f"  AUC:       {test_metrics['auc']:.4f}")
    
    return model, test_metrics


def build_optimizer(model, lr=1e-3, weight_decay=1e-4):
    """
    Build AdamW optimizer with improved hyperparameters.
    
    Args:
        model: Neural network model
        lr: Learning rate (increased to 1e-3 for better convergence)
        weight_decay: L2 regularization weight
    
    Returns:
        optimizer
    """
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=weight_decay,
    )
    return optimizer


def get_confusion_matrix(model, eval_loader, device):
    """
    Get confusion matrix for analysis.
    
    Args:
        model: Neural network model
        eval_loader: Evaluation data loader
        device: Device (cuda/cpu)
    
    Returns:
        confusion matrix
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in eval_loader:
            batch = batch.to(device)
            out = model(batch)
            preds = out.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    
    return confusion_matrix(all_labels, all_preds)
