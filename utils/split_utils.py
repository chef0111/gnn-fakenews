import glob
import os
import random
from typing import Dict, List, Tuple

import numpy as np


def list_processed_indices(processed_dir: str) -> List[int]:
	pattern = os.path.join(processed_dir, "data_*.pt")
	file_paths = glob.glob(pattern)
	indices = [int(os.path.basename(path).split("_")[1].split(".")[0]) for path in file_paths]
	return sorted(indices)


def load_predefined_splits(raw_dir: str) -> Tuple[List[int], List[int], List[int]]:
	train_idx = np.load(os.path.join(raw_dir, "train_idx.npy")).astype(int).tolist()
	val_idx = np.load(os.path.join(raw_dir, "val_idx.npy")).astype(int).tolist()
	test_idx = np.load(os.path.join(raw_dir, "test_idx.npy")).astype(int).tolist()
	return train_idx, val_idx, test_idx


def build_random_splits(
	indices: List[int],
	seed: int,
	train_ratio: float = 0.2,
	val_ratio: float = 0.1,
) -> Tuple[List[int], List[int], List[int]]:
	if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1.0:
		raise ValueError("Invalid random split ratios. Require train_ratio > 0, val_ratio >= 0, and train_ratio + val_ratio < 1.")

	ordered = sorted(indices)
	rng = random.Random(seed)
	rng.shuffle(ordered)

	total = len(ordered)
	train_end = int(total * train_ratio)
	val_end = train_end + int(total * val_ratio)

	train_idx = ordered[:train_end]
	val_idx = ordered[train_end:val_end]
	test_idx = ordered[val_end:]

	return train_idx, val_idx, test_idx


def _check_no_overlap(train_idx: List[int], val_idx: List[int], test_idx: List[int]) -> None:
	train_set = set(train_idx)
	val_set = set(val_idx)
	test_set = set(test_idx)

	if train_set & val_set:
		raise ValueError("Train and validation splits overlap.")
	if train_set & test_set:
		raise ValueError("Train and test splits overlap.")
	if val_set & test_set:
		raise ValueError("Validation and test splits overlap.")


def resolve_splits(
	processed_dir: str,
	split_mode: str = "predefined",
	raw_dir: str = "",
	seed: int = 42,
	train_ratio: float = 0.2,
	val_ratio: float = 0.1,
) -> Tuple[List[int], List[int], List[int], Dict[str, int]]:
	available = set(list_processed_indices(processed_dir))
	if not available:
		raise ValueError(f"No processed graphs found in '{processed_dir}'.")

	if split_mode == "predefined":
		if not raw_dir:
			raise ValueError("raw_dir is required when split_mode='predefined'.")
		train_idx, val_idx, test_idx = load_predefined_splits(raw_dir)
	elif split_mode == "random":
		train_idx, val_idx, test_idx = build_random_splits(list(available), seed, train_ratio, val_ratio)
	else:
		raise ValueError("split_mode must be either 'predefined' or 'random'.")

	train_idx = [idx for idx in train_idx if idx in available]
	val_idx = [idx for idx in val_idx if idx in available]
	test_idx = [idx for idx in test_idx if idx in available]

	_check_no_overlap(train_idx, val_idx, test_idx)

	if not train_idx or not test_idx:
		raise ValueError("Split resolution produced an empty train or test split after filtering available graphs.")

	metadata = {
		"split_mode": split_mode,
		"seed": seed,
		"train_count": len(train_idx),
		"val_count": len(val_idx),
		"test_count": len(test_idx),
		"available_count": len(available),
	}
	return train_idx, val_idx, test_idx, metadata


def split_summary(metadata: Dict[str, int]) -> str:
	return (
		f"mode={metadata['split_mode']} seed={metadata['seed']} "
		f"train={metadata['train_count']} val={metadata['val_count']} "
		f"test={metadata['test_count']} available={metadata['available_count']}"
	)
