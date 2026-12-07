# HF-Trainer wrapper around FPL's StateRewardModel and bradley_terry_loss (imported unchanged from fpl_code/).
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from transformers.utils import ModelOutput

REPO_ROOT = Path(__file__).resolve().parents[2]
FPL_REWARD_MODEL_DIR = REPO_ROOT / "third_party/fpl"

if not (FPL_REWARD_MODEL_DIR / "state_reward_model.py").is_file():
    raise ImportError(f"FPL code not found at {FPL_REWARD_MODEL_DIR}; run python scripts/setup_sources.py --fpl")
if str(FPL_REWARD_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(FPL_REWARD_MODEL_DIR))

from state_reward_model import StateRewardModel, bradley_terry_loss  # noqa: E402


@dataclass
class PreferenceRewardOutput(ModelOutput):
    # loss first so the Trainer picks it up; the rewards become the predictions in compute_metrics
    loss: Optional[torch.Tensor] = None
    rewards_a: Optional[torch.Tensor] = None
    rewards_b: Optional[torch.Tensor] = None


class PreferenceRewardModel(nn.Module):
    """Bradley-Terry preference model over pairs of state sequences (one CLS token and head per axis)."""

    def __init__(
        self,
        obs_dim: int,
        axes: Sequence[str],
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        ffn_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.axes = list(axes)
        self.encoder = StateRewardModel(
            obs_dim=obs_dim,
            num_rewards=len(self.axes),
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )

    def score(self, states: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        """(B, T, D) states and (B, T) padding mask (True = padded) -> (B, K) rewards."""
        return self.encoder(states, padding_mask)

    def forward(
        self,
        states_a: torch.Tensor,
        padding_mask_a: torch.Tensor,
        states_b: torch.Tensor,
        padding_mask_b: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> PreferenceRewardOutput:
        batch_size = states_a.shape[0]
        # A and B are padded to the same length, so they share one encoder pass.
        rewards = self.score(torch.cat([states_a, states_b]), torch.cat([padding_mask_a, padding_mask_b]).bool())
        rewards_a, rewards_b = rewards[:batch_size], rewards[batch_size:]
        loss = None
        if labels is not None:
            loss, _ = bradley_terry_loss(rewards_a.float(), rewards_b.float(), labels.float())
        return PreferenceRewardOutput(loss=loss, rewards_a=rewards_a, rewards_b=rewards_b)


def preference_accuracy(rewards_a, rewards_b, labels, axes: Sequence[str]) -> dict[str, float]:
    """Per-axis accuracy on non-tie labels, pooled over all pairs; acc_mean averages axes with decided labels."""
    rewards_a, rewards_b, labels = (to_numpy(array) for array in (rewards_a, rewards_b, labels))
    predictions = (rewards_a - rewards_b > 0).astype(np.float64)
    decided = labels != 0.5
    correct = (predictions == labels) & decided
    metrics: dict[str, float] = {}
    decided_accuracies = []
    for axis_index, axis in enumerate(axes):
        num_decided = int(decided[:, axis_index].sum())
        # An axis with only ties in this split has no defined accuracy.
        accuracy = float(correct[:, axis_index].sum() / num_decided) if num_decided else float("nan")
        metrics[f"acc_{axis}"] = accuracy
        metrics[f"n_decided_{axis}"] = num_decided
        if num_decided:
            decided_accuracies.append(accuracy)
    metrics["acc_mean"] = float(np.mean(decided_accuracies)) if decided_accuracies else float("nan")
    return metrics


def to_numpy(array) -> np.ndarray:
    """Tensor or array-like -> float64 numpy array."""
    if isinstance(array, torch.Tensor):
        array = array.detach().float().cpu().numpy()
    return np.asarray(array, dtype=np.float64)


def minmax_normalize(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FPL's per-axis rescaling to [-1, 1] (FPL's 'zscore'); returns (normalized, min, max)."""
    score_min = scores.min(axis=0)
    score_max = scores.max(axis=0)
    score_range = score_max - score_min
    # A constant axis maps to -1 instead of dividing by zero (as in FPL).
    score_range[score_range < 1e-8] = 1.0
    return 2.0 * (scores - score_min) / score_range - 1.0, score_min, score_max
