import numpy as np
import pandas as pd
import os
import glob
import torch

def check_shapes(raw_dir):
    print("=== KIỂM TRA KÍCH THƯỚC DỮ LIỆU ĐỒ THỊ TAGFN ===\n")
    
    # 1. Kiểm tra Labels
    labels = np.load(os.path.join(raw_dir, 'graph_labels.npy'))
    print(f"1. Tổng số lượng đồ thị (bài báo): {labels.shape[0]} (Fake/Real: {np.unique(labels)})")
    
    # 2. Kiểm tra Node-to-Graph ID
    node_graph_id = np.load(os.path.join(raw_dir, 'node_graph_id.npy'))
    print(f"2. Tổng số lượng Nodes trong toàn bộ dataset: {node_graph_id.shape[0]}")
    
    # 3. Kiểm tra Train/Val/Test split
    train_idx = np.load(os.path.join(raw_dir, 'train_idx.npy'))
    val_idx = np.load(os.path.join(raw_dir, 'val_idx.npy'))
    test_idx = np.load(os.path.join(raw_dir, 'test_idx.npy'))
    print(
        f"3. Train: {train_idx.shape[0]} do thi | "
        f"Val: {val_idx.shape[0]} do thi | "
        f"Test: {test_idx.shape[0]} do thi"
    )

    overlap = (set(train_idx) & set(val_idx)) | (set(train_idx) & set(test_idx)) | (set(val_idx) & set(test_idx))
    print(f"   Split overlap count: {len(overlap)}")
    
    # 4. Kiểm tra Edges (Đọc vài dòng đầu tiên để không tràn RAM)
    edge_file = os.path.join(raw_dir, 'A.txt')
    edges_preview = pd.read_csv(edge_file, header=None, nrows=5)
    print(f"4. Cau truc ma tran ket noi (A.txt) mau 5 dong dau:")
    print(edges_preview)


def check_processed(processed_dir):
    print("\n=== KIEM TRA DU LIEU DA TIEN XU LY ===\n")

    files = sorted(glob.glob(os.path.join(processed_dir, 'data_*.pt')))
    print(f"1. Tong so file da xu ly: {len(files)}")
    if not files:
        return

    sample = torch.load(files[0], weights_only=False)
    print(f"2. Mau node feature shape: {tuple(sample.x.shape)}")
    if hasattr(sample, 'graph_x'):
        print(f"2b. Mau graph_x shape: {tuple(sample.graph_x.shape)}")
    print(f"3. Mau edge_index shape: {tuple(sample.edge_index.shape)}")
    print(f"4. Co report_stats.json: {os.path.exists(os.path.join(processed_dir, 'report_stats.json'))}")
    if hasattr(sample, 'embedding_backend'):
        print(f"5. embedding_backend: {sample.embedding_backend}")
    if hasattr(sample, 'embedding_model'):
        print(f"6. embedding_model: {sample.embedding_model}")
    if hasattr(sample, 'preprocess_hash'):
        print(f"7. preprocess_hash: {sample.preprocess_hash}")
    if hasattr(sample, 'text_max_tokens'):
        print(f"8. text_max_tokens: {sample.text_max_tokens}")

if __name__ == "__main__":
    RAW_DIR = "data/politifact/raw" 
    PROCESSED_DIR = "data/tagfn_processed"
    check_shapes(RAW_DIR)
    check_processed(PROCESSED_DIR)