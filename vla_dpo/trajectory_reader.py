"""Read raw observation/action windows from HDF5 preference pairs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import h5py
import numpy as np


@dataclass
class RecordedTrajectory:
    reference: str
    starts: np.ndarray                     # [chunks]
    observations: dict[str, np.ndarray]    # each [chunks, ...] at the start
    actions: np.ndarray                    # [chunks, horizon, action_dim]


@dataclass
class RecordedPair:
    prompt: str
    chosen: RecordedTrajectory
    rejected: RecordedTrajectory


def read_trajectory(reference: str, base_dir: Path, horizon: int, chunks: int,
                    rng: np.random.Generator, observation_timing: str = "pre_action",
                    *, fields: tuple[str, ...] | None = None, fixed_starts=None) -> RecordedTrajectory:
    """Sample action windows from a single referenced episode."""
    if horizon < 1 or chunks < 1:
        raise ValueError("horizon and chunks must both be positive")
    if observation_timing not in ("pre_action", "post_action"):
        raise ValueError("observation_timing must be pre_action or post_action")
    filename, separator, episode_path = reference.partition("::")
    if not separator or not filename or not episode_path.strip("/"):
        raise ValueError(f"expected file::episode in trajectory reference {reference!r}")

    with h5py.File(base_dir / filename, "r") as recording:
        episode = recording[episode_path]
        actions = episode["actions"]
        if not isinstance(actions, h5py.Dataset) or actions.ndim != 2 or actions.shape[1] == 0:
            raise ValueError(f"{reference}: expected actions of shape [steps, action_dim]")
        steps = len(actions)
        if episode.attrs.get("num_samples", steps) != steps:
            raise ValueError(f"{reference}: num_samples disagrees with the action count")
        # With post-action observations, action 0 has no recorded input frame.
        offset = int(observation_timing == "post_action")
        windows = steps - horizon + 1 - offset
        if windows < 1:
            raise ValueError(f"{reference}: {steps} action steps cannot fill horizon {horizon}")

        starts = rng.choice(windows, size=chunks, replace=chunks > windows) + offset
        if fixed_starts is not None:
            # Consume the usual window draw above so flow and augmentation seeds match.
            starts = np.asarray(fixed_starts)
            if (starts.shape != (chunks,) or not np.issubdtype(starts.dtype, np.integer)
                    or (starts < offset).any() or (starts >= windows + offset).any()):
                raise ValueError(f"invalid fixed action starts for {reference}")
        obs = episode["obs"]
        if not isinstance(obs, h5py.Group) or len(obs) == 0:
            raise ValueError(f"{reference}: expected observation datasets under obs/")
        observations = {}
        for name in (obs if fields is None else fields):
            stream = obs[name]
            if not isinstance(stream, h5py.Dataset) or stream.ndim < 1:
                raise ValueError(f"{reference}: obs/{name} must be a time-indexed dataset")
            # Some recorders include a terminal observation after the last action.
            if len(stream) not in (steps, steps + 1):
                raise ValueError(f"{reference}: obs/{name} length does not match the episode")
            observations[name] = np.stack([stream[t - offset] for t in starts])

        action_chunks = np.stack([actions[t:t + horizon] for t in starts])
    return RecordedTrajectory(reference, starts, observations, action_chunks)


def read_pair(record: Mapping[str, str], *, horizon: int, chunks: int,
              base_dir: Path = Path("."), rng: np.random.Generator | None = None,
              fields: tuple[str, ...] | None = None, fixed_starts=None) -> RecordedPair:
    """Read both sides of one plan-format pair, resolving filenames under base_dir.

    Each reference names an episode group with actions and obs/<field> datasets.
    Sample uniform full-length windows independently per side, with replacement
    when fewer than `chunks` distinct starts exist. Preserve raw values and dtypes.
    Set record["observation_timing"] to "post_action" for after-step recordings.
    """
    if rng is None:
        rng = np.random.default_rng()
    timing = record.get("observation_timing", "pre_action")
    return RecordedPair(
        record["prompt"],
        read_trajectory(record["chosen"], Path(base_dir), horizon, chunks, rng, timing, fields=fields, fixed_starts=None if fixed_starts is None else fixed_starts[0]),
        read_trajectory(record["rejected"], Path(base_dir), horizon, chunks, rng, timing, fields=fields, fixed_starts=None if fixed_starts is None else fixed_starts[1]),
    )
