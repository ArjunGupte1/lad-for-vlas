# Data tests on a small subset of the canonical dataset, read from the Hub (needs HF_TOKEN in .env).
from pathlib import Path

import numpy as np
import pytest
import torch
from dotenv import load_dotenv

from src.reward_model.data import (
    PairCollator,
    PairDataset,
    TrajectoryDataset,
    build_datasets,
    collate_trajectories,
    pad_states,
    stride_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = "hf://datasets/329H/329/pudding_grid_329"
PAIRS_FILE = "fpl/ceb52dc4394c/pairs.jsonl"
# start_000016 is a small train start (17 trajectories, 136 pairs); start_000001 is a validation start (64, 2016).
START_IDS = ["start_000016", "start_000001"]
load_dotenv(REPO_ROOT / ".env")


@pytest.fixture(scope="module")
def loaded():
    return build_datasets(DATA_ROOT, PAIRS_FILE, "robot_states", START_IDS, max_seq_len=None, stride=1, seed=0,
                          num_read_threads=4, cache_dir=None)


def test_load(loaded):
    data, datasets, seq_len = loaded
    assert data.axes == ["speed", "acceleration", "height"]
    assert data.num_trajectories == 17 + 64
    assert data.obs_dim == 9
    assert {split: len(dataset) for split, dataset in datasets.items()} == {"train": 136, "validation": 2016}
    assert seq_len == max(data.lengths.values())
    assert all(states.dtype == np.float32 for states in data.states.values())
    # Pairs never cross starts, and every trajectory has one split.
    assert all(pair["trajectory_a"]["episode_id"].split("/")[1] == pair["start_id"] for pair in data.pairs)


def test_cut_at_first_success(loaded):
    data, _, _ = loaded
    # The export's speed metric is the number of steps until the first success, i.e. the cut length.
    for pair in data.pairs[:50]:
        for side in ("trajectory_a", "trajectory_b"):
            trajectory = pair[side]
            assert len(data.states[trajectory["episode_id"]]) == trajectory["raw_metrics"]["speed"]


def test_stride_and_padding():
    np.testing.assert_array_equal(stride_indices(10, 4, stride=1), [0, 1, 2, 3])
    np.testing.assert_array_equal(stride_indices(10, 100, stride=3), [0, 3, 6, 9])
    with pytest.raises(ValueError):
        stride_indices(10, 4, stride=0)
    states = np.arange(20, dtype=np.float32).reshape(10, 2)
    padded, padding_mask = pad_states(states, max_seq_len=12, stride=1)
    assert padded.shape == (12, 2) and padding_mask.tolist() == [False] * 10 + [True] * 2
    assert np.all(padded[10:] == 0)


def test_swap_flips_labels(loaded):
    data, datasets, seq_len = loaded
    indices = datasets["train"].pair_indices[:20]
    fixed = PairDataset(data, indices, seq_len, stride=1, random_swap=False, seed=0)
    swapping = PairDataset(data, indices, seq_len, stride=1, random_swap=True, seed=1)
    seen_swap = seen_keep = False
    for _ in range(3):
        for index in range(len(fixed)):
            reference, item = fixed[index], swapping[index]
            if np.array_equal(item["states_a"], reference["states_a"]) and not np.array_equal(
                reference["states_a"], reference["states_b"]
            ):
                np.testing.assert_array_equal(item["labels"], reference["labels"])
                seen_keep = True
            elif not np.array_equal(item["states_a"], reference["states_a"]):
                np.testing.assert_array_equal(item["states_a"], reference["states_b"])
                np.testing.assert_array_equal(item["labels"], 1.0 - reference["labels"])
                seen_swap = True
    assert seen_swap and seen_keep
    # Validation never swaps.
    assert not datasets["validation"].random_swap


def test_collator_and_loader(loaded):
    _, datasets, seq_len = loaded
    batch = PairCollator()([datasets["train"][index] for index in range(4)])
    for side in "ab":
        assert batch[f"states_{side}"].shape == (4, seq_len, 9) and batch[f"states_{side}"].dtype == torch.float32
        assert batch[f"padding_mask_{side}"].shape == (4, seq_len)
        assert batch[f"padding_mask_{side}"].dtype == torch.bool
    assert batch["labels"].shape == (4, 3) and batch["labels"].dtype == torch.float32
    loader = torch.utils.data.DataLoader(datasets["train"], batch_size=8, collate_fn=PairCollator(), num_workers=2)
    assert next(iter(loader))["states_a"].shape == (8, seq_len, 9)


def test_trajectory_dataset(loaded):
    data, _, seq_len = loaded
    dataset = TrajectoryDataset(data, seq_len, stride=1)
    assert len(dataset) == data.num_trajectories
    batch = collate_trajectories([dataset[index] for index in range(3)])
    assert batch["states"].shape == (3, seq_len, 9) and batch["padding_mask"].dtype == torch.bool
    assert batch["episode_id"] == dataset.episode_ids[:3]
