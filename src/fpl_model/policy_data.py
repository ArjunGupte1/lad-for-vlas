# Training data for the FPL policy: one split of the database with 16-step action chunks and FPL's score-dictionary
# prompt, built at load time from the stored z-scores; the collator runs LeRobot's PI05 pre-processing.
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.processor import PolicyProcessorPipeline
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK
from torch.utils.data import Dataset, default_collate

from src.fpl_model.database import CAMERA_KEYS, SCORES_FILE
from src.fpl_model.policy import MODEL_INPUT_KEYS

ITEM_KEYS = (*CAMERA_KEYS, "observation.state", "action", "task")


def build_prompt(task: str, axes: list[str], z_scores: list[float], decimal_places: int) -> str:
    """FPL's score-dictionary prompt (convert_custom_droid_to_lerobot.py build_prompt): 'task, axis: value, ...'."""
    parts = [f"{axis}: {value:.{decimal_places}f}" for axis, value in zip(axes, z_scores, strict=True)]
    return ", ".join([task, *parts])


class PromptedDatabase(Dataset):
    """Frames of one split with their action chunk and score-dictionary prompt; optional axis dropout."""

    def __init__(self, database_dir: Path, split: str, chunk_size: int, decimal_places: int, axis_dropout: float):
        scores = json.loads((database_dir / SCORES_FILE).read_text())
        self.axes = scores["axes"]
        episodes = [episode for episode in scores["episodes"] if episode["split"] == split]
        if not episodes:
            raise ValueError(f"no {split} episodes in {database_dir}")
        self.z_scores = {episode["episode_index"]: episode["scores_z"] for episode in episodes}
        self.decimal_places = decimal_places
        self.axis_dropout = axis_dropout
        self.chunk_size = chunk_size
        # All episodes, without LeRobot's episode filter or delta_timestamps: the filter decodes every image once to
        # map indices, and LeRobot's chunk query decodes the images of all chunk rows to return their actions.
        self.frames = LeRobotDataset(f"local/{database_dir.name}", root=database_dir)
        # Actions and episode bounds from the Arrow table (no image decoding); a row's position must be its index.
        table = self.frames.hf_dataset.data
        if not np.array_equal(table.column("index").to_numpy(), np.arange(table.num_rows)):
            raise ValueError(f"{database_dir}: rows are not stored in index order")
        self.actions = torch.from_numpy(
            table.column("action").combine_chunks().flatten().to_numpy().reshape(table.num_rows, -1).copy())
        episode_index = table.column("episode_index").to_numpy()
        self.frame_indices = np.flatnonzero(np.isin(episode_index, sorted(self.z_scores)))
        self.episode_ends = {int(episode["episode_index"]): int(episode["dataset_to_index"])
                             for episode in self.frames.meta.episodes}

    def __len__(self) -> int:
        return len(self.frame_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        frame = int(self.frame_indices[index])
        item = self.frames[frame]
        episode = int(item["episode_index"])
        # The action chunk: this step and the next chunk_size - 1, the last action repeated past the episode end
        # (as LeRobot's delta_timestamps query).
        chunk = torch.arange(frame, frame + self.chunk_size).clamp(max=self.episode_ends[episode] - 1)
        item["action"] = self.actions[chunk]
        axes, z_scores = self.axes, self.z_scores[episode]
        if self.axis_dropout > 0:
            # DataLoader workers use their own torch RNG, reseeded every epoch.
            kept = (torch.rand(len(axes)) >= self.axis_dropout).tolist()
            axes = [axis for axis, keep in zip(axes, kept) if keep]
            z_scores = [value for value, keep in zip(z_scores, kept) if keep]
        item["task"] = build_prompt(item["task"], axes, z_scores, self.decimal_places)
        return {key: item[key] for key in ITEM_KEYS}


class PolicyCollator:
    """Collate items, then run the PI05 pre-processing on the CPU batch; returns only the model's inputs."""

    def __init__(self, preprocessor: PolicyProcessorPipeline):
        self.preprocessor = preprocessor

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = self.preprocessor(default_collate(items))
        # The tokenizer truncates silently; a prompt that fills the whole length may have been cut.
        attention_mask = batch[OBS_LANGUAGE_ATTENTION_MASK]
        if bool(attention_mask.all(dim=1).any()):
            raise ValueError(f"a prompt fills all {attention_mask.shape[1]} tokens and may be truncated; "
                             "raise model.tokenizer_max_length")
        return {key: batch[key] for key in MODEL_INPUT_KEYS}
