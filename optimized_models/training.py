"""
Training and Evaluation Functions

Complete pipeline for training optimized models with:
- Mixed precision training (faster, lower memory)
- Focal loss (class imbalance fix)
- Early stopping (prevent overfitting)
- Comprehensive metrics (accuracy, F1, AUC, etc.)
"""

import copy
import torch
import torch.nn as nn
import torch.cuda.amp
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix
)


def train_epoch(model, train_loader, criterion, optimizer, device, scaler=None):
    """
    Train for one epoch with optional mixed precision.
    
    Args:
        model (nn.Module): Model to train
        train_loader (DataLoader): Training data
        criterion (nn.Module): Loss function (FocalLoss)
        optimizer (Optimizer): AdamW optimizer
        device (torch.device): cuda or cpu
        scaler (GradScaler): For mixed precision (if None, full precision)
    
    Returns:
        avg_loss (float): Average loss over epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch_data in train_loader:
        batch_data = batch_data.to(device)
        
        # Mixed precision forward pass (if scaler provided)
        if scaler is not None:
            with torch.cuda.amp.autocast():
                out = model(batch_data)
                loss = criterion(out, batch_data.y)
            
            # Scale and backward
            scaler.scale(loss).backward()
            
            # Unscale for gradient clipping
            scaler.unscale_(optimizer)
        else:
            # Full precision
            out = model(batch_data)
            loss = criterion(out, batch_data.y)
            loss.backward()
        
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
        num_batches += 1
    
    return total_loss / num_batches


def evaluate(model, eval_loader, criterion, device):
    """
    Evaluate model on validation/test set.
    
    Args:
        model (nn.Module): Model to evaluate
        eval_loader (DataLoader): Evaluation data
        criterion (nn.Module): Loss function
        device (torch.device): Device
    
    Returns:
        metrics (dict): Dictionary with all metrics
            - loss: Average loss
            - accuracy: Accuracy score
            - precision: Precision (minority class)
            - recall: Recall
            - f1: F1 score
            - auc: ROC AUC score
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch_data in eval_loader:
            batch_data = batch_data.to(device)
            
            out = model(batch_data)
            loss = criterion(out, batch_data.y)
            
            total_loss += loss.item()
            
            # Get predictions
            probs = torch.exp(out)  # Convert from log_softmax
            preds = torch.argmax(out, dim=1).cpu().numpy()
            labels = batch_data.y.cpu().numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels)
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of fake (class 1)
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute all metrics
    metrics = {
        'loss': total_loss / len(eval_loader),
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds),
        'recall': recall_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds),
        'auc': roc_auc_score(all_labels, all_probs),
    }
    
    return metrics


def train_full_pipeline(model, train_loader, val_loader, test_loader,
                        criterion, optimizer, device, epochs=80, patience=20,
                        use_mixed_precision=True):
    """
    Complete training pipeline with early stopping and mixed precision.
    
    Args:
        model (nn.Module): The optimized model
        train_loader (DataLoader): Training data loader
        val_loader (DataLoader): Validation data loader
        test_loader (DataLoader): Test data loader
        criterion (nn.Module): Loss function
        optimizer (Optimizer): Optimizer
        device (torch.device): Device
        epochs (int): Maximum epochs
        patience (int): Early stopping patience
        use_mixed_precision (bool): Whether to use mixed precision training
    
    Returns:
        model (nn.Module): Trained model
        test_metrics (dict): Test metrics
    """
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if use_mixed_precision else None
    
    best_val_f1 = 0.0
    patience_counter = 0
    best_model_state = None
    
    print(f"\n{'='*70}")
    print(f"Training optimized model")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Max epochs: {epochs}")
    print(f"Early stopping patience: {patience}")
    print(f"Mixed precision: {use_mixed_precision}")
    print(f"{'='*70}\n")
    
    for epoch in range(epochs):
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        
        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)
        
        # Print progress
        print(f"Epoch {epoch:3d} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Acc: {val_metrics['accuracy']:.4f} | "
              f"Val F1: {val_metrics['f1']:.4f} | "
              f"Val AUC: {val_metrics['auc']:.4f}")
        
        # Early stopping on validation F1
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            patience_counter = 0
            best_model_state = copy.deepcopy(model.state_dict())
            print(f"  ✓ New best F1: {best_val_f1:.4f}")
        else:
            patience_counter += 1
            if patience_counter % 5 == 0:
                print(f"  ⚠ No improvement for {patience_counter} epochs")
        
        if patience_counter >= patience:
            print(f"\n✓ Early stopping at epoch {epoch} (patience {patience} reached)")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"✓ Loaded best model (F1={best_val_f1:.4f})")
    
    # Final evaluation
    print(f"\n{'='*70}")
    print(f"Test Results")
    print(f"{'='*70}")
    
    test_metrics = evaluate(model, test_loader, criterion, device)
    
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1:        {test_metrics['f1']:.4f}")
    print(f"  AUC:       {test_metrics['auc']:.4f}")
    print(f"{'='*70}\n")
    
    return model, test_metrics


def get_confusion_matrix(model, eval_loader, device):
    """
    Compute confusion matrix for visualization.
    
    Args:
        model (nn.Module): Model
        eval_loader (DataLoader): Evaluation data
        device (torch.device): Device
    
    Returns:
        cm (np.ndarray): Confusion matrix (2x2)
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_data in eval_loader:
            batch_data = batch_data.to(device)
            out = model(batch_data)
            preds = torch.argmax(out, dim=1).cpu().numpy()
            labels = batch_data.y.cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels)
    
    return confusion_matrix(all_labels, all_preds)


def save_metrics_to_file(metrics, filename):
    """Save metrics to file for logging."""
    with open(filename, 'w') as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value:.4f}\n")


def build_optimizer(model, lr=5e-4, weight_decay=1e-4):
    """Build AdamW optimizer with recommended hyperparameters."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=weight_decay
    )


if __name__ == '__main__':
    print("Training module ready. Import functions as needed.")
