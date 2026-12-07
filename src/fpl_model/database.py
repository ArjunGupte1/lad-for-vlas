# FPL policy database: successful trajectories as a LeRobot dataset (PNG images at 224², FPL state, actions)
# plus sidecar files with each trajectory's reward-model scores and the training-split normalization statistics.
from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from src.reward_model.data import SPLITS, open_binary, read_text

CAMERA_KEYS = {
    "observation.images.image": "obs/agentview_rgb",
    "observation.images.wrist_image": "obs/eye_in_hand_rgb",
}
STATE_NAMES = [f"joint_{index}" for index in range(1, 8)] + ["gripper_width"]
ACTION_NAMES = ["delta_x", "delta_y", "delta_z", "delta_roll", "delta_pitch", "delta_yaw", "gripper"]
# Sidecar files written next to LeRobot's own meta/ files.
SCORES_FILE = "meta/fpl_scores.json"
TRAIN_STATS_FILE = "meta/fpl_train_stats.json"
BUILD_INFO_FILE = "meta/fpl_build_info.json"
STAT_QUANTILES = {"q01": 0.01, "q99": 0.99}


@dataclass
class TrajectoryRecord:
    episode_id: str
    start_id: str
    split: str
    path: str
    group: str
    task: str
    num_steps: int
    scores_raw: list[float]
    scores_z: list[float]


@dataclass
class TrajectorySelection:
    axes: list[str]
    # per-axis z-score statistics over all scored trajectories
    z_mean: np.ndarray
    z_std: np.ndarray
    records: list[TrajectoryRecord]
    # sha256 of the manifest and scores files
    source_hashes: dict[str, str]


@dataclass
class TrajectoryFrames:
    # images per LeRobot camera key: (T, size, size, 3) uint8
    images: dict[str, np.ndarray]
    # (T, 8) float32: 7 joint positions + gripper width
    states: np.ndarray
    # (T, 7) float32
    actions: np.ndarray


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def z_score_statistics(scores_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FPL's per-axis mean and population std over all scored trajectories (infer.py: np.mean, np.std)."""
    mean = scores_raw.mean(axis=0)
    std = scores_raw.std(axis=0)
    if np.any(std == 0):
        raise ValueError(f"an axis has zero score variance: std={std}")
    return mean, std


def load_trajectory_records(
    data_root: str,
    manifest_file: str,
    scores_file: str,
    start_ids: list[str] | None,
    max_trajectories: int | None,
) -> TrajectorySelection:
    """Join the generation manifest with the reward-model scores and select the trajectories to store."""
    data_root = data_root.rstrip("/")
    manifest_text = read_text(f"{data_root}/{manifest_file}")
    scores_text = Path(scores_file).read_text()
    manifest = {row["episode_id"]: row for row in (json.loads(line) for line in manifest_text.splitlines() if line.strip())}
    scores = json.loads(scores_text)
    axes = list(scores["reward_names"])
    scores_raw = np.asarray(scores["scores_raw"], dtype=np.float64)
    if scores_raw.shape != (len(scores["episode_ids"]), len(axes)):
        raise ValueError(f"scores_raw has shape {scores_raw.shape}, expected ({len(scores['episode_ids'])}, {len(axes)})")

    # Successes only; every one of them must have a reward-model score and nothing else may.
    successful = {episode_id for episode_id, row in manifest.items() if row["success"]}
    scored = set(scores["episode_ids"])
    if successful != scored:
        raise ValueError(
            f"scores file and manifest disagree: {len(successful - scored)} successful trajectories without scores, "
            f"{len(scored - successful)} scored trajectories that are not successful"
        )
    unknown_splits = set(scores["splits"]) - set(SPLITS)
    if unknown_splits:
        raise ValueError(f"unknown splits {unknown_splits}")

    # z-score statistics over all scored trajectories, as in FPL, even when building a subset.
    z_mean, z_std = z_score_statistics(scores_raw)
    scores_z = (scores_raw - z_mean) / z_std

    records = []
    for index, episode_id in enumerate(scores["episode_ids"]):
        row = manifest[episode_id]
        if start_ids is not None and row["start_id"] not in start_ids:
            continue
        records.append(TrajectoryRecord(
            episode_id=episode_id,
            start_id=row["start_id"],
            split=scores["splits"][index],
            path=row["trajectory"]["path"],
            group=row["trajectory"]["group"],
            # Without the trailing period, so the score dictionary reads "..., speed: 0.3" as in FPL.
            task=row["canonical_prompt"].removesuffix("."),
            num_steps=int(row["raw_metrics"]["speed"]),
            scores_raw=scores_raw[index].tolist(),
            scores_z=scores_z[index].tolist(),
        ))
    if start_ids is not None and {record.start_id for record in records} != set(start_ids):
        raise ValueError(f"start_ids {start_ids} not all found; got {sorted({record.start_id for record in records})}")
    # Deterministic episode order: by split, then start, then episode id.
    records.sort(key=lambda record: (SPLITS.index(record.split), record.start_id, record.episode_id))
    if max_trajectories is not None:
        records = records[:max_trajectories]
    if not records:
        raise ValueError("no trajectories selected")
    source_hashes = {"manifest_sha256": sha256_text(manifest_text), "scores_sha256": sha256_text(scores_text)}
    return TrajectorySelection(axes, z_mean, z_std, records, source_hashes)


def resize_with_pad(images: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Channels-last uint8 (B, H, W, C) resize with black padding: openpi's resize_with_pad_torch (bilinear), as in
    LeRobot's PI05Policy and FPL's real-world converter."""
    if images.dtype != torch.uint8 or images.dim() != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected (B, H, W, 3) uint8 images, got {tuple(images.shape)} {images.dtype}")
    _, current_height, current_width, _ = images.shape
    ratio = max(current_width / width, current_height / height)
    resized_height, resized_width = int(current_height / ratio), int(current_width / ratio)
    resized = F.interpolate(
        images.permute(0, 3, 1, 2).float(), size=(resized_height, resized_width), mode="bilinear", align_corners=False
    )
    resized = torch.round(resized).clamp(0, 255).to(torch.uint8)
    pad_top, remainder_height = divmod(height - resized_height, 2)
    pad_left, remainder_width = divmod(width - resized_width, 2)
    padded = F.pad(resized, (pad_left, pad_left + remainder_width, pad_top, pad_top + remainder_height), value=0)
    return padded.permute(0, 2, 3, 1).contiguous()


def fpl_state(joint_states: np.ndarray, gripper_states: np.ndarray) -> np.ndarray:
    """FPL's state layout (joint positions + one gripper value); our gripper value is the finger opening g1 - g2."""
    gripper_width = gripper_states[:, 0:1] - gripper_states[:, 1:2]
    return np.concatenate([joint_states, gripper_width], axis=1).astype(np.float32)


def read_trajectory_frames(data_root: str, record: TrajectoryRecord, image_size: int) -> TrajectoryFrames:
    """Read one trajectory, cut at its first success, with images resized to image_size²."""
    with open_binary(f"{data_root}/{record.path}") as file, h5py.File(file, "r") as hdf5:
        group = hdf5[record.group]
        dones = np.asarray(group["dones"][()]).astype(bool)
        if not dones.any():
            raise ValueError(f"{record.episode_id} is marked successful but has no done step")
        length = int(dones.argmax()) + 1
        # The cut length is the speed metric (steps until first success).
        if length != record.num_steps:
            raise ValueError(f"{record.episode_id}: first success after {length} steps, speed metric says {record.num_steps}")
        raw_images = {key: np.asarray(group[source][:length]) for key, source in CAMERA_KEYS.items()}
        states = fpl_state(np.asarray(group["obs/joint_states"][:length]), np.asarray(group["obs/gripper_states"][:length]))
        actions = np.asarray(group["actions"][:length], dtype=np.float32)
    images = {
        key: resize_with_pad(torch.from_numpy(frames), image_size, image_size).numpy() for key, frames in raw_images.items()
    }
    return TrajectoryFrames(images=images, states=states, actions=actions)


def prefetch_frames(
    data_root: str, records: list[TrajectoryRecord], image_size: int, num_read_threads: int
) -> Iterator[tuple[TrajectoryRecord, TrajectoryFrames]]:
    """Yield trajectories in order while up to num_read_threads later ones are read and resized in the background."""
    with ThreadPoolExecutor(max_workers=num_read_threads) as executor:
        pending: deque[tuple[TrajectoryRecord, Future]] = deque()
        record_iterator = iter(records)
        for record in record_iterator:
            pending.append((record, executor.submit(read_trajectory_frames, data_root, record, image_size)))
            if len(pending) >= num_read_threads:
                break
        while pending:
            record, future = pending.popleft()
            next_record = next(record_iterator, None)
            if next_record is not None:
                pending.append((next_record, executor.submit(read_trajectory_frames, data_root, next_record, image_size)))
            yield record, future.result()


def lerobot_features(image_size: int) -> dict:
    image_feature = {"dtype": "image", "shape": (image_size, image_size, 3), "names": ["height", "width", "channel"]}
    return {
        **{key: dict(image_feature) for key in CAMERA_KEYS},
        "observation.state": {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": ACTION_NAMES},
    }


def array_statistics(values: np.ndarray) -> dict[str, list[float]]:
    """Per-dimension statistics of (N, D) values, with exact quantiles for pi0.5's quantile normalization."""
    statistics = {
        "mean": values.mean(axis=0),
        "std": values.std(axis=0),
        "min": values.min(axis=0),
        "max": values.max(axis=0),
        **{name: np.quantile(values, quantile, axis=0) for name, quantile in STAT_QUANTILES.items()},
    }
    return {name: [float(value) for value in array] for name, array in statistics.items()} | {"count": int(len(values))}


def build_database(
    data_root: str,
    selection: TrajectorySelection,
    output_dir: Path,
    repo_id: str,
    image_size: int,
    fps: int,
    robot_type: str,
    num_read_threads: int,
    image_writer_threads: int,
    build_info: dict,
) -> dict:
    """Write the LeRobot dataset and sidecar files to output_dir; returns a summary."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    data_root = data_root.rstrip("/")
    records = selection.records
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        features=lerobot_features(image_size),
        root=output_dir,
        robot_type=robot_type,
        use_videos=False,
        image_writer_threads=image_writer_threads,
    )

    episodes = []
    train_states, train_actions = [], []
    # Seconds per phase: waiting for read + resize, add_frame (PNG writes to the dataset's temp image folder),
    # save_episode (parquet with embedded images), finalize.
    timings = {"read_wait": 0.0, "add_frames": 0.0, "save_episode": 0.0, "finalize": 0.0}
    frame_iterator = prefetch_frames(data_root, records, image_size, num_read_threads)
    for episode_index in range(len(records)):
        started = time.perf_counter()
        record, frames = next(frame_iterator)
        timings["read_wait"] += time.perf_counter() - started

        started = time.perf_counter()
        for step in range(len(frames.actions)):
            dataset.add_frame({
                **{key: frames.images[key][step] for key in CAMERA_KEYS},
                "observation.state": frames.states[step],
                "action": frames.actions[step],
                # The task without scores; the score dictionary is appended at load time.
                "task": record.task,
            })
        timings["add_frames"] += time.perf_counter() - started

        started = time.perf_counter()
        dataset.save_episode()
        timings["save_episode"] += time.perf_counter() - started

        if record.split == "train":
            train_states.append(frames.states)
            train_actions.append(frames.actions)
        episodes.append({"episode_index": episode_index, "length": len(frames.actions), **asdict(record)})
        print(
            f"[database] episode {episode_index + 1}/{len(records)} {record.episode_id} ({len(frames.actions)} steps); "
            f"totals so far: {format_timings(timings)}",
            flush=True,
        )
    started = time.perf_counter()
    dataset.finalize()
    timings["finalize"] = time.perf_counter() - started

    write_json(output_dir / SCORES_FILE, {
        "axes": selection.axes,
        "z_mean": selection.z_mean.tolist(),
        "z_std": selection.z_std.tolist(),
        "z_statistics_over": "all scored trajectories (FPL infer.py)",
        "episodes": episodes,
    })
    if not train_states:
        raise ValueError("no training trajectories selected; normalization statistics need the training split")
    write_json(output_dir / TRAIN_STATS_FILE, {
        "observation.state": array_statistics(np.concatenate(train_states)),
        "action": array_statistics(np.concatenate(train_actions)),
        "num_train_episodes": len(train_states),
    })
    summary = {
        "num_episodes": len(episodes),
        "num_frames": sum(episode["length"] for episode in episodes),
        "episodes_per_split": {split: sum(episode["split"] == split for episode in episodes) for split in SPLITS},
        "timings_seconds": {name: round(seconds, 2) for name, seconds in timings.items()},
    }
    write_json(output_dir / BUILD_INFO_FILE, {**build_info, **summary, "data_version": selection.source_hashes})
    return summary


def format_timings(timings: dict[str, float]) -> str:
    return ", ".join(f"{name} {seconds:.1f}s" for name, seconds in timings.items())


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
