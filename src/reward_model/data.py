# Data loading for reward-model training on the canonical FPL pair export (fpl/<hash>/pairs.jsonl + trajectory HDF5s).
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

HF_PREFIX = "hf://"
SPLITS = ("train", "validation", "test")


@contextmanager
def open_binary(path: str) -> Iterator[Any]:
    """Open a local path or an hf:// path (read through the Hub without downloading the whole file)."""
    if path.startswith(HF_PREFIX):
        from huggingface_hub import HfFileSystem

        filesystem = HfFileSystem(token=os.environ["HF_TOKEN"])
        with filesystem.open(path[len(HF_PREFIX):], "rb", block_size=2**20) as file:
            yield file
    else:
        with open(path, "rb") as file:
            yield file


def read_text(path: str) -> str:
    with open_binary(path) as file:
        return file.read().decode()


def read_jsonl(path: str) -> list[dict]:
    """Read one JSON object per non-empty line."""
    return [json.loads(line) for line in read_text(path).splitlines() if line.strip()]


def stride_indices(episode_length: int, max_seq_len: int, stride: int) -> np.ndarray:
    """At most max_seq_len step indices spaced by stride (FPL's stride_indices)."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    return np.arange(0, episode_length, stride, dtype=np.int64)[:max_seq_len]


def read_states(data_root: str, trajectory: dict, obs_key: str) -> np.ndarray:
    """(length, obs_dim) float32 states of one trajectory, cut at its first success."""
    with open_binary(f"{data_root}/{trajectory['path']}") as file, h5py.File(file, "r") as hdf5:
        group = hdf5[trajectory["group"]]
        observations = np.asarray(group[obs_key][()], dtype=np.float32)
        dones = np.asarray(group["dones"][()]).astype(bool)
    if not dones.any():
        raise ValueError(f"{trajectory['episode_id']} is marked successful but has no done step")
    # Cut at the first success so the length equals the speed score.
    return observations.reshape(len(observations), -1)[: int(dones.argmax()) + 1]


@dataclass
class PreferenceData:
    data_root: str
    pairs_file: str
    axes: list[str]
    # pair records (successful trajectories only), each with a "split"
    pairs: list[dict]
    # episode_id -> {"episode_id", "path", "group", "start_id", "split"}
    trajectories: dict[str, dict]
    # episode_id -> (length, obs_dim) float32 states, cut at the first success
    states: dict[str, np.ndarray]

    @property
    def num_trajectories(self) -> int:
        return len(self.trajectories)

    @property
    def obs_dim(self) -> int:
        return next(iter(self.states.values())).shape[1]

    @property
    def lengths(self) -> dict[str, int]:
        return {episode_id: len(states) for episode_id, states in self.states.items()}

    def pair_indices(self, split: str) -> list[int]:
        return [index for index, pair in enumerate(self.pairs) if pair["split"] == split]

    def length_stats(self) -> dict[str, float]:
        """Episode-length statistics used to choose the padding length."""
        lengths = np.array(list(self.lengths.values()), dtype=np.float64)
        return {
            "min": float(lengths.min()),
            "mean": float(lengths.mean()),
            "median": float(np.median(lengths)),
            "p95": float(np.percentile(lengths, 95)),
            "max": float(lengths.max()),
        }

    def pair_labels(self, pair: dict) -> np.ndarray:
        """Per-axis labels in axes order: 1 = A wins, 0 = B wins, 0.5 = tie."""
        return np.array([pair["axis_labels"][axis] for axis in self.axes], dtype=np.float32)


def states_cache_path(cache_dir: str, data_root: str, pairs_file: str, obs_key: str, episode_ids: list[str]) -> Path:
    """Cache file keyed on the dataset, pair export, observation key and the exact set of trajectories."""
    key_source = json.dumps([Path(data_root).name, pairs_file, obs_key, sorted(episode_ids)])
    key = hashlib.sha256(key_source.encode()).hexdigest()[:16]
    return Path(cache_dir) / f"{Path(data_root).name}_{obs_key}_n{len(episode_ids)}_{key}.npz"


def save_states_cache(cache_path: Path, states: dict[str, np.ndarray]) -> None:
    """Store all trajectories as one concatenated array plus lengths; written to a temp file, then renamed."""
    episode_ids = list(states)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(f"{cache_path.stem}.tmp.npz")
    np.savez(
        temporary_path,
        episode_ids=np.array(episode_ids),
        lengths=np.array([len(states[episode_id]) for episode_id in episode_ids]),
        states=np.concatenate([states[episode_id] for episode_id in episode_ids]),
    )
    temporary_path.rename(cache_path)


def load_states_cache(cache_path: Path) -> dict[str, np.ndarray]:
    """Inverse of save_states_cache."""
    with np.load(cache_path) as cache:
        offsets = np.concatenate([[0], np.cumsum(cache["lengths"])])
        all_states = cache["states"]
        return {
            str(episode_id): all_states[offsets[i]:offsets[i + 1]]
            for i, episode_id in enumerate(cache["episode_ids"])
        }


def load_preference_data(
    data_root: str,
    pairs_file: str,
    obs_key: str,
    start_ids: list[str] | None,
    num_read_threads: int,
    cache_dir: str | None,
) -> PreferenceData:
    """Load the pair export, drop pairs with failed trajectories, read all states into memory."""
    data_root = data_root.rstrip("/")
    pairs = read_jsonl(f"{data_root}/{pairs_file}")
    if start_ids is not None:
        pairs = [pair for pair in pairs if pair["start_id"] in set(start_ids)]
    if not pairs:
        raise ValueError(f"no pairs in {data_root}/{pairs_file} for start_ids={start_ids}")
    axes = list(pairs[0]["axis_labels"])
    if any(list(pair["axis_labels"]) != axes for pair in pairs):
        raise ValueError("pair records do not all have the same axes")
    unknown_splits = {pair["split"] for pair in pairs} - set(SPLITS)
    if unknown_splits:
        raise ValueError(f"unknown splits {unknown_splits}")

    # Failures are ignored (see docs/reward_model_training.md).
    manifest = {row["episode_id"]: row for row in read_jsonl(f"{data_root}/generation/trajectories.jsonl")}
    pairs = [
        pair for pair in pairs
        if manifest[pair["trajectory_a"]["episode_id"]]["success"] and manifest[pair["trajectory_b"]["episode_id"]]["success"]
    ]

    trajectories: dict[str, dict] = {}
    for pair in pairs:
        for side in ("trajectory_a", "trajectory_b"):
            trajectory = pair[side]
            trajectories[trajectory["episode_id"]] = {
                "episode_id": trajectory["episode_id"],
                "path": trajectory["path"],
                "group": trajectory["group"],
                "start_id": pair["start_id"],
                "split": pair["split"],
            }

    cache_path = states_cache_path(cache_dir, data_root, pairs_file, obs_key, list(trajectories)) if cache_dir else None
    if cache_path is not None and cache_path.exists():
        states = load_states_cache(cache_path)
        print(f"[data] states from cache {cache_path}")
    else:
        # Reads are I/O bound (volume or Hub), so a few threads overlap the waiting.
        with ThreadPoolExecutor(max_workers=num_read_threads) as executor:
            states_list = list(executor.map(lambda trajectory: read_states(data_root, trajectory, obs_key), trajectories.values()))
        states = dict(zip(trajectories, states_list))
        if cache_path is not None:
            save_states_cache(cache_path, states)
            print(f"[data] wrote states cache {cache_path}")
    if set(states) != set(trajectories):
        raise ValueError(f"states cache {cache_path} does not match the trajectories in the pair export")

    obs_dims = {trajectory_states.shape[1] for trajectory_states in states.values()}
    if len(obs_dims) != 1:
        raise ValueError(f"inconsistent obs dims for {obs_key!r}: {obs_dims}")
    return PreferenceData(data_root, pairs_file, axes, pairs, trajectories, states)


def resolve_max_seq_len(data: PreferenceData, max_seq_len: int | None, stride: int) -> int:
    """max_seq_len if given, else the longest strided trajectory."""
    if max_seq_len is not None:
        return int(max_seq_len)
    return max(-(-length // stride) for length in data.lengths.values())


def pad_states(states: np.ndarray, max_seq_len: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Stride-subsample and zero-pad to max_seq_len; the mask is True where padded."""
    states = states[stride_indices(len(states), max_seq_len, stride)]
    padded = np.zeros((max_seq_len, states.shape[1]), dtype=np.float32)
    padded[: len(states)] = states
    padding_mask = np.ones(max_seq_len, dtype=bool)
    padding_mask[: len(states)] = False
    return padded, padding_mask


class PairDataset(Dataset):
    """One item per preference pair: padded A/B states, padding masks and per-axis labels."""

    def __init__(
        self,
        data: PreferenceData,
        pair_indices: list[int],
        max_seq_len: int,
        stride: int,
        random_swap: bool,
        seed: int,
    ) -> None:
        self.data = data
        self.pair_indices = list(pair_indices)
        self.max_seq_len = int(max_seq_len)
        self.stride = stride
        self.random_swap = random_swap
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.pair_indices)

    def should_swap(self) -> bool:
        """Swap A and B with probability 0.5 (FPL's random pair order)."""
        # DataLoader workers use their own torch RNG (reseeded every epoch); the main process uses the seeded one.
        generator = self.generator if torch.utils.data.get_worker_info() is None else None
        return bool(torch.rand((), generator=generator) < 0.5)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        pair = self.data.pairs[self.pair_indices[index]]
        episode_a, episode_b = pair["trajectory_a"]["episode_id"], pair["trajectory_b"]["episode_id"]
        labels = self.data.pair_labels(pair)
        if self.random_swap and self.should_swap():
            episode_a, episode_b, labels = episode_b, episode_a, 1.0 - labels
        states_a, padding_mask_a = pad_states(self.data.states[episode_a], self.max_seq_len, self.stride)
        states_b, padding_mask_b = pad_states(self.data.states[episode_b], self.max_seq_len, self.stride)
        return {
            "states_a": states_a,
            "padding_mask_a": padding_mask_a,
            "states_b": states_b,
            "padding_mask_b": padding_mask_b,
            "labels": labels,
        }


class PairCollator:
    """Stack pair items into (B, T, D), (B, T) and (B, K) tensors."""

    keys = ("states_a", "padding_mask_a", "states_b", "padding_mask_b", "labels")

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return {key: torch.as_tensor(np.stack([np.asarray(item[key]) for item in items])) for key in self.keys}


class TrajectoryDataset(Dataset):
    """One item per trajectory, for scoring after training."""

    def __init__(self, data: PreferenceData, max_seq_len: int, stride: int) -> None:
        self.data = data
        self.episode_ids = list(data.trajectories)
        self.max_seq_len = int(max_seq_len)
        self.stride = stride

    def __len__(self) -> int:
        return len(self.episode_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_id = self.episode_ids[index]
        states, padding_mask = pad_states(self.data.states[episode_id], self.max_seq_len, self.stride)
        return {"states": states, "padding_mask": padding_mask, "episode_id": episode_id}


def collate_trajectories(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack trajectory items; episode_id stays a list of strings."""
    return {
        "states": torch.as_tensor(np.stack([item["states"] for item in items])),
        "padding_mask": torch.as_tensor(np.stack([item["padding_mask"] for item in items])),
        "episode_id": [item["episode_id"] for item in items],
    }


def build_datasets(
    data_root: str,
    pairs_file: str,
    obs_key: str,
    start_ids: list[str] | None,
    max_seq_len: int | None,
    stride: int,
    seed: int,
    num_read_threads: int,
    cache_dir: str | None,
) -> tuple[PreferenceData, dict[str, PairDataset], int]:
    """Return (data, {split: dataset} for the splits present, resolved max_seq_len); only train swaps A/B."""
    data = load_preference_data(data_root, pairs_file, obs_key, start_ids, num_read_threads, cache_dir)
    seq_len = resolve_max_seq_len(data, max_seq_len, stride)
    datasets = {
        split: PairDataset(data, data.pair_indices(split), seq_len, stride, random_swap=split == "train", seed=seed)
        for split in SPLITS
        if data.pair_indices(split)
    }
    for required in ("train", "validation"):
        if required not in datasets:
            raise ValueError(f"no {required} pairs for start_ids={start_ids}")
    return data, datasets, seq_len
