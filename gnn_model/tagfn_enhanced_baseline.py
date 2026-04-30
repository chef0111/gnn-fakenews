import argparse
import copy
import datetime
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from utils.eval_helper import eval_deep
from utils.split_utils import resolve_splits, split_summary


class TAGFNDataset(Dataset):
    def __init__(self, root, indices):
        super().__init__(root)
        self.root_dir = root
        self.data_indices = [idx for idx in indices if os.path.exists(os.path.join(root, f"data_{idx}.pt"))]

    def len(self):
        return len(self.data_indices)

    def get(self, idx):
        data_path = os.path.join(self.root_dir, f"data_{self.data_indices[idx]}.pt")
        return torch.load(data_path, weights_only=False)


class GraphEncoder(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, dropout):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return global_mean_pool(x, batch)


class TextEncoder(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, dropout):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.dropout = dropout

    def forward(self, data):
        x = F.relu(self.fc1(data.x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.fc2(x))
        return global_mean_pool(x, data.batch)


class TAGFNEnhancedBaseline(torch.nn.Module):
    def __init__(self, graph_in_dim, text_in_dim, hidden_dim, dropout, mode):
        super().__init__()
        self.mode = mode
        self.graph_encoder = GraphEncoder(in_dim=graph_in_dim, hidden_dim=hidden_dim, dropout=dropout)

        self.text_encoder = None
        if mode == "graph_text":
            self.text_encoder = TextEncoder(in_dim=text_in_dim, hidden_dim=hidden_dim, dropout=dropout)

        branch_count = 1
        if self.text_encoder is not None:
            branch_count += 1
        fusion_dim = hidden_dim * branch_count
        self.cls1 = torch.nn.Linear(fusion_dim, hidden_dim)
        self.cls2 = torch.nn.Linear(hidden_dim, 2)
        self.dropout = dropout

    def forward(self, data):
        graph_input = data.graph_x if hasattr(data, "graph_x") else data.x
        branch_outputs = [self.graph_encoder(graph_input, data.edge_index, data.batch)]

        if self.text_encoder is not None:
            branch_outputs.append(self.text_encoder(data))

        x = torch.cat(branch_outputs, dim=1)
        x = F.relu(self.cls1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return F.log_softmax(self.cls2(x), dim=1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, loader, device, use_extended_metrics):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    deep_log = []

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data)
            loss = F.nll_loss(out, data.y)
            total_loss += loss.item()

            preds = out.argmax(dim=1).cpu().numpy().tolist()
            labels = data.y.cpu().numpy().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels)

            if use_extended_metrics:
                deep_log.append((torch.exp(out).cpu(), data.y.cpu()))

    avg_loss = total_loss / max(1, len(loader))
    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")

    metrics = {
        "loss": avg_loss,
        "acc": acc,
        "f1": f1_macro,
    }

    if use_extended_metrics:
        acc_d, f1_macro_d, f1_micro, precision, recall, auc, ap = eval_deep(deep_log, loader)
        metrics.update(
            {
                "acc_eval": acc_d,
                "f1_macro_eval": f1_macro_d,
                "f1_micro": f1_micro,
                "precision": precision,
                "recall": recall,
                "auc": auc,
                "ap": ap,
            }
        )

    return metrics


def read_sample_metadata(processed_path, any_index):
    sample_path = os.path.join(processed_path, f"data_{any_index}.pt")
    sample = torch.load(sample_path, weights_only=False)
    embedding_backend = getattr(sample, "embedding_backend", "unknown")
    embedding_model = getattr(sample, "embedding_model", "unknown")
    preprocess_hash = getattr(sample, "preprocess_hash", "unknown")
    split_version = getattr(sample, "split_version", "unknown")
    text_max_tokens = getattr(sample, "text_max_tokens", 0)
    text_in_dim = int(sample.x.size(1)) if hasattr(sample, "x") else 0
    graph_in_dim = int(sample.graph_x.size(1)) if hasattr(sample, "graph_x") else text_in_dim

    return {
        "embedding_backend": embedding_backend,
        "embedding_model": embedding_model,
        "preprocess_hash": preprocess_hash,
        "split_version": split_version,
        "text_max_tokens": text_max_tokens,
        "text_in_dim": text_in_dim,
        "graph_in_dim": graph_in_dim,
    }


def ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def run(args):
    set_seed(args.seed)

    train_idx, val_idx, test_idx, split_meta = resolve_splits(
        processed_dir=args.processed_path,
        split_mode=args.split_mode,
        raw_dir=args.raw_path,
        seed=args.seed,
        train_ratio=args.random_train_ratio,
        val_ratio=args.random_val_ratio,
    )

    print(f"Split summary: {split_summary(split_meta)}")

    train_dataset = TAGFNDataset(args.processed_path, train_idx)
    val_dataset = TAGFNDataset(args.processed_path, val_idx)
    test_dataset = TAGFNDataset(args.processed_path, test_idx)

    if len(train_dataset) == 0 or len(test_dataset) == 0:
        raise ValueError("Train or test dataset is empty after split resolution.")

    any_index = train_dataset.data_indices[0]
    sample_meta = read_sample_metadata(args.processed_path, any_index)

    if args.expected_embedding_backend and sample_meta["embedding_backend"] != args.expected_embedding_backend:
        if not args.allow_backend_mismatch:
            raise ValueError(
                "Embedding backend mismatch: expected "
                f"{args.expected_embedding_backend} but found {sample_meta['embedding_backend']}. "
                "Use --allow_backend_mismatch to bypass this check."
            )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TAGFNEnhancedBaseline(
        graph_in_dim=sample_meta["graph_in_dim"] if args.graph_in_dim <= 0 else args.graph_in_dim,
        text_in_dim=sample_meta["text_in_dim"] if args.text_in_dim <= 0 else args.text_in_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        mode=args.mode,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_epoch = -1
    best_val_f1 = -1.0
    no_improve = 0

    print(f"Training mode: {args.mode}")
    print(f"Device: {device}")
    print(f"Preprocess hash: {sample_meta['preprocess_hash']}")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for data in tqdm(train_loader, desc=f"Epoch {epoch}"):
            data = data.to(device)
            optimizer.zero_grad()
            out = model(data)
            loss = F.nll_loss(out, data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_loss = total_loss / max(1, len(train_loader))

        if len(val_dataset) > 0:
            val_metrics = evaluate(model, val_loader, device, use_extended_metrics=False)
            val_f1 = val_metrics["f1"]
            print(
                f"Epoch {epoch} | train_loss={train_loss:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} val_f1={val_f1:.4f}"
            )

            if val_f1 > best_val_f1 + args.min_delta:
                best_val_f1 = val_f1
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (patience={args.patience})")
                break
        else:
            print(f"Epoch {epoch} | train_loss={train_loss:.4f}")
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = args.epochs - 1

    ensure_parent_dir(args.checkpoint_path)
    torch.save(best_state, args.checkpoint_path)

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device, use_extended_metrics=args.use_extended_metrics)

    print(
        f"Best epoch={best_epoch} | test_acc={test_metrics['acc']:.4f} "
        f"test_f1={test_metrics['f1']:.4f}"
    )

    ensure_parent_dir(args.log_path)
    result_line = {
        "time": str(datetime.datetime.now()),
        "mode": args.mode,
        "split_mode": args.split_mode,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "train_count": split_meta["train_count"],
        "val_count": split_meta["val_count"],
        "test_count": split_meta["test_count"],
        "preprocess_hash": sample_meta["preprocess_hash"],
        "embedding_backend": sample_meta["embedding_backend"],
        "embedding_model": sample_meta["embedding_model"],
        "text_max_tokens": sample_meta["text_max_tokens"],
        "graph_in_dim": sample_meta["graph_in_dim"],
        "text_in_dim": sample_meta["text_in_dim"],
        "test_loss": round(test_metrics["loss"], 6),
        "test_acc": round(test_metrics["acc"], 6),
        "test_f1": round(test_metrics["f1"], 6),
    }

    if args.use_extended_metrics:
        result_line.update(
            {
                "precision": round(test_metrics["precision"], 6),
                "recall": round(test_metrics["recall"], 6),
                "auc": round(test_metrics["auc"], 6),
                "ap": round(test_metrics["ap"], 6),
            }
        )

    with open(args.log_path, "a", encoding="utf-8") as f_out:
        f_out.write(f"{result_line}\n")


def build_arg_parser():
    parser = argparse.ArgumentParser(description="TAGFN new baseline: GCN graph branch + optional text branch")
    parser.add_argument("--processed_path", type=str, default="data/tagfn_processed")
    parser.add_argument("--raw_path", type=str, default="data/politifact/raw")

    parser.add_argument("--split_mode", type=str, default="predefined", choices=["predefined", "random"])
    parser.add_argument("--random_train_ratio", type=float, default=0.2)
    parser.add_argument("--random_val_ratio", type=float, default=0.1)

    parser.add_argument("--mode", type=str, default="graph_text", choices=["graph_only", "graph_text"])
    parser.add_argument("--graph_in_dim", type=int, default=0)
    parser.add_argument("--text_in_dim", type=int, default=0)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min_delta", type=float, default=1e-4)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--expected_embedding_backend", type=str, default="")
    parser.add_argument("--allow_backend_mismatch", action="store_true")

    parser.add_argument("--use_extended_metrics", action="store_true")
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/tagfn_enhanced_best.pt")
    parser.add_argument("--log_path", type=str, default="results/tagfn_enhanced_results.txt")
    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    run(parser.parse_args())
