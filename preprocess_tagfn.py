import argparse
import glob
import hashlib
import json
import os
import re
from collections import deque

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from tqdm import tqdm


GRAPH_STAT_NAMES = [
    "cascade_size",
    "edge_count",
    "max_depth",
    "max_breadth",
    "mean_branching_factor",
    "root_out_degree",
    "leaf_ratio",
    "reachable_ratio",
]

REPORT_STAT_FIELDS = [
    "cascade_size",
    "max_depth",
    "max_breadth",
    "propagation_duration_sec",
    "propagation_speed_nodes_per_hour",
]


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, device: str, max_tokens: int):
        from sentence_transformers import SentenceTransformer

        self.backend_name = "sentence_transformer"
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        if max_tokens and max_tokens > 0:
            self.model.max_seq_length = int(max_tokens)

    def encode_texts(self, texts, batch_size: int) -> torch.Tensor:
        with torch.no_grad():
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_tensor=True,
                show_progress_bar=False,
                device=self.device,
                normalize_embeddings=False,
            )
        return embeddings.cpu().float()


def build_embedder(embedding_backend: str, embedding_model: str, device: str, max_tokens: int):
    if embedding_backend == "sbert":
        model_name = embedding_model or "all-MiniLM-L6-v2"
        return SentenceTransformerEmbedder(model_name=model_name, device=device, max_tokens=max_tokens)

    if embedding_backend == "qwen":
        model_name = embedding_model or "Qwen/Qwen3-Embedding-0.6B"
        return SentenceTransformerEmbedder(model_name=model_name, device=device, max_tokens=max_tokens)

    raise ValueError(f"Unsupported embedding backend: {embedding_backend}")


def clean_text(text: str, max_chars: int) -> str:
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if max_chars > 0:
        text = text[:max_chars]
    return text


def infer_root_index(edge_index: torch.Tensor, num_nodes: int) -> int:
    if num_nodes == 0:
        return 0
    if edge_index.numel() == 0:
        return 0

    in_degree = np.zeros(num_nodes, dtype=np.int64)
    dst_nodes = edge_index[1].cpu().numpy().tolist()
    for dst in dst_nodes:
        in_degree[dst] += 1

    candidates = np.where(in_degree == 0)[0]
    if len(candidates) == 0:
        return 0
    if 0 in candidates:
        return 0
    return int(candidates[0])


def compute_graph_stats(edge_index: torch.Tensor, num_nodes: int, root_index: int) -> torch.Tensor:
    if num_nodes <= 0:
        return torch.zeros(len(GRAPH_STAT_NAMES), dtype=torch.float)

    if root_index < 0 or root_index >= num_nodes:
        root_index = 0

    adj_directed = [[] for _ in range(num_nodes)]
    out_degree = np.zeros(num_nodes, dtype=np.int64)

    if edge_index.numel() > 0:
        src_list = edge_index[0].cpu().numpy().tolist()
        dst_list = edge_index[1].cpu().numpy().tolist()
        for src, dst in zip(src_list, dst_list):
            adj_directed[src].append(dst)
            out_degree[src] += 1

    depth = [-1] * num_nodes
    depth[root_index] = 0
    queue = deque([root_index])

    while queue:
        node = queue.popleft()
        for nxt in adj_directed[node]:
            if depth[nxt] == -1:
                depth[nxt] = depth[node] + 1
                queue.append(nxt)

    reachable_count = sum(1 for value in depth if value >= 0)
    reached_depths = [value for value in depth if value >= 0]

    if reached_depths:
        max_depth = max(reached_depths)
        depth_hist = np.bincount(np.array(reached_depths, dtype=np.int64))
        max_breadth = int(depth_hist.max())
    else:
        max_depth = 0
        max_breadth = 1

    non_leaf = out_degree[out_degree > 0]
    mean_branching_factor = float(non_leaf.mean()) if len(non_leaf) > 0 else 0.0
    leaf_ratio = float(np.sum(out_degree == 0) / num_nodes)

    edge_count = int(edge_index.size(1)) if edge_index.numel() > 0 else 0
    reachable_ratio = float(reachable_count / num_nodes)

    stats = torch.tensor(
        [
            float(num_nodes),
            float(edge_count),
            float(max_depth),
            float(max_breadth),
            float(mean_branching_factor),
            float(out_degree[root_index]),
            float(leaf_ratio),
            float(reachable_ratio),
        ],
        dtype=torch.float,
    )
    return stats


def load_time_mapping(raw_path: str):
    candidates = [
        os.path.join(raw_path, "politifact_id_time_mapping.pkl"),
        os.path.join(raw_path, "id_time_mapping.pkl"),
        os.path.join(os.path.dirname(raw_path), "politifact_id_time_mapping.pkl"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return pd.read_pickle(path)
    return None


def extract_timestamp(mapping, node_id: int):
    if mapping is None:
        return None
    if isinstance(mapping, dict):
        return mapping.get(node_id)
    if hasattr(mapping, "get"):
        try:
            return mapping.get(node_id)
        except Exception:
            pass
    if isinstance(mapping, pd.DataFrame):
        for id_col in ["node_id", "id", "idx"]:
            if id_col in mapping.columns:
                row = mapping[mapping[id_col] == node_id]
                if not row.empty:
                    for time_col in ["time", "timestamp", "ts"]:
                        if time_col in mapping.columns:
                            return row.iloc[0][time_col]
    return None


def compute_propagation_speed(valid_nodes, time_mapping, cascade_size: int):
    if time_mapping is None:
        return None, None
    times = []
    for node_id in valid_nodes:
        ts = extract_timestamp(time_mapping, int(node_id))
        if ts is not None:
            try:
                times.append(float(ts))
            except Exception:
                continue
    if not times:
        return None, None
    min_ts = min(times)
    max_ts = max(times)
    duration_sec = max(0.0, max_ts - min_ts)
    if duration_sec <= 0.0:
        return duration_sec, None
    speed_per_hour = float(cascade_size) / (duration_sec / 3600.0)
    return duration_sec, speed_per_hour


def load_text_dataframe(raw_path: str) -> pd.DataFrame:
    parquet_files = sorted(glob.glob(os.path.join(raw_path, "part-*.parquet")))
    if not parquet_files:
        raise FileNotFoundError(f"Could not find any part-*.parquet file in {raw_path}")

    if len(parquet_files) == 1:
        return pd.read_parquet(parquet_files[0])

    frames = [pd.read_parquet(path) for path in parquet_files]
    return pd.concat(frames, ignore_index=True)


def make_config_hash(config_dict) -> str:
    encoded = json.dumps(config_dict, sort_keys=True).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:12]


def run_preprocessing(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.save_path, exist_ok=True)

    labels = np.load(os.path.join(args.raw_path, "graph_labels.npy"))
    node_graph_id = np.load(os.path.join(args.raw_path, "node_graph_id.npy"))
    edges_df = pd.read_csv(
        os.path.join(args.raw_path, "A.txt"),
        header=None,
        names=["src", "dst"],
        dtype=np.int64,
    )

    text_df = load_text_dataframe(args.raw_path)
    text_col = "0" if "0" in text_df.columns else text_df.columns[0]

    embedder = build_embedder(args.embedding_backend, args.embedding_model, device, args.max_tokens)
    time_mapping = load_time_mapping(args.raw_path)

    config_hash = make_config_hash(
        {
            "embedding_backend": args.embedding_backend,
            "embedding_model": embedder.model_name,
            "max_chars": args.max_chars,
            "max_tokens": args.max_tokens,
            "embed_batch_size": args.embed_batch_size,
            "seed": args.seed,
            "split_version": args.split_version,
        }
    )

    total_graphs = len(labels)
    num_to_process = total_graphs if args.limit <= 0 else min(total_graphs, args.limit)
    max_text_index = len(text_df)

    src_nodes = edges_df["src"].to_numpy(dtype=np.int64)
    dst_nodes = edges_df["dst"].to_numpy(dtype=np.int64)

    print(f"Embedding backend: {args.embedding_backend}")
    print(f"Embedding model: {embedder.model_name}")
    print(f"Processing graphs: {num_to_process}/{total_graphs}")

    processed_count = 0
    skipped_count = 0
    report_rows = []

    for g_id in tqdm(range(num_to_process), desc="Preprocess TAGFN"):
        out_path = os.path.join(args.save_path, f"data_{g_id}.pt")
        if os.path.exists(out_path) and not args.overwrite:
            continue

        graph_nodes = np.where(node_graph_id == g_id)[0]
        valid_nodes = [node for node in graph_nodes if node < max_text_index]

        if len(valid_nodes) == 0:
            skipped_count += 1
            continue

        raw_texts = text_df.iloc[valid_nodes][text_col].fillna("").astype(str).tolist()
        clean_texts = [clean_text(text, args.max_chars) for text in raw_texts]
        node_features = embedder.encode_texts(clean_texts, batch_size=args.embed_batch_size)

        graph_edge_mask = (node_graph_id[src_nodes] == g_id) & (node_graph_id[dst_nodes] == g_id)
        local_src = src_nodes[graph_edge_mask]
        local_dst = dst_nodes[graph_edge_mask]

        valid_set = set(valid_nodes)
        if len(local_src) > 0:
            valid_edge_mask = np.isin(local_src, list(valid_set)) & np.isin(local_dst, list(valid_set))
            local_src = local_src[valid_edge_mask]
            local_dst = local_dst[valid_edge_mask]

        node_map = {global_id: local_id for local_id, global_id in enumerate(valid_nodes)}

        if len(local_src) > 0:
            edge_index = torch.tensor(
                [
                    [node_map[src] for src in local_src.tolist()],
                    [node_map[dst] for dst in local_dst.tolist()],
                ],
                dtype=torch.long,
            )
            bu_edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            bu_edge_index = edge_index

        root_index = infer_root_index(edge_index=edge_index, num_nodes=node_features.size(0))
        graph_stats = compute_graph_stats(edge_index=edge_index, num_nodes=node_features.size(0), root_index=root_index)
        duration_sec, speed_per_hour = compute_propagation_speed(
            valid_nodes=valid_nodes,
            time_mapping=time_mapping,
            cascade_size=int(graph_stats[0].item()),
        )

        num_nodes = node_features.size(0)
        in_degree = torch.zeros(num_nodes, dtype=torch.float)
        out_degree = torch.zeros(num_nodes, dtype=torch.float)
        if edge_index.numel() > 0:
            src_list = edge_index[0]
            dst_list = edge_index[1]
            for src_id in src_list.tolist():
                out_degree[src_id] += 1.0
            for dst_id in dst_list.tolist():
                in_degree[dst_id] += 1.0
        root_flag = torch.zeros(num_nodes, dtype=torch.float)
        if 0 <= root_index < num_nodes:
            root_flag[root_index] = 1.0
        graph_x = torch.stack([in_degree, out_degree, root_flag], dim=1)

        data = Data(
            x=node_features,
            edge_index=edge_index,
            y=torch.tensor([int(labels[g_id])], dtype=torch.long),
        )
        data.graph_x = graph_x
        data.root_index = torch.tensor([root_index], dtype=torch.long)
        data.BU_edge_index = bu_edge_index
        data.embedding_backend = args.embedding_backend
        data.embedding_model = embedder.model_name
        data.preprocess_hash = config_hash
        data.split_version = args.split_version
        data.text_max_chars = int(args.max_chars)
        data.text_max_tokens = int(args.max_tokens)

        torch.save(data, out_path)
        processed_count += 1

        report_rows.append(
            {
                "graph_id": int(g_id),
                "cascade_size": int(graph_stats[0].item()),
                "max_depth": int(graph_stats[2].item()),
                "max_breadth": int(graph_stats[3].item()),
                "propagation_duration_sec": None if duration_sec is None else float(duration_sec),
                "propagation_speed_nodes_per_hour": None if speed_per_hour is None else float(speed_per_hour),
            }
        )

    print("Preprocessing complete")
    print(f"Saved graphs: {processed_count}")
    print(f"Skipped graphs (missing text nodes): {skipped_count}")
    print(f"Output directory: {args.save_path}")

    report_path = args.report_stats_path or os.path.join(args.save_path, "report_stats.json")
    report_payload = {
        "embedding_backend": args.embedding_backend,
        "embedding_model": embedder.model_name,
        "text_max_tokens": int(args.max_tokens),
        "text_max_chars": int(args.max_chars),
        "split_version": args.split_version,
        "time_mapping_found": bool(time_mapping is not None),
        "fields": REPORT_STAT_FIELDS,
        "rows": report_rows,
    }
    with open(report_path, "w", encoding="utf-8") as f_out:
        json.dump(report_payload, f_out, indent=2)
    print(f"Report stats saved: {report_path}")


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Preprocess TAGFN Politifact graphs with configurable embedding backend")
    parser.add_argument("--raw_path", type=str, default="data/politifact/raw")
    parser.add_argument("--save_path", type=str, default="data/tagfn_processed")
    parser.add_argument("--limit", type=int, default=-1, help="Max number of graphs to process. <=0 means all.")
    parser.add_argument("--embedding_backend", type=str, default="sbert", choices=["sbert", "qwen"])
    parser.add_argument("--embedding_model", type=str, default="")
    parser.add_argument("--embed_batch_size", type=int, default=64)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--max_chars", type=int, default=2000)
    parser.add_argument("--split_version", type=str, default="politifact_raw_npy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report_stats_path", type=str, default="")
    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    run_preprocessing(parser.parse_args())
