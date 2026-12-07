# Database tests: unit tests, plus a 2-trajectory build read from the Hub (needs HF_TOKEN in .env).
# Run with the FPL venv from the repo root: .venv-policy/bin/python -m pytest src/fpl_model/tests
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from dotenv import load_dotenv

from src.fpl_model.database import (
    CAMERA_KEYS,
    SCORES_FILE,
    TRAIN_STATS_FILE,
    build_database,
    fpl_state,
    load_trajectory_records,
    resize_with_pad,
    z_score_statistics,
)
from src.reward_model.data import open_binary, read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = "hf://datasets/329H/329/pudding_grid_329"
MANIFEST_FILE = "generation/trajectories.jsonl"
START_ID = "start_000016"
AXES = ["speed", "acceleration", "height"]
load_dotenv(REPO_ROOT / ".env")


def test_z_score_statistics():
    scores = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 60.0]])
    mean, std = z_score_statistics(scores)
    z_scores = (scores - mean) / std
    np.testing.assert_allclose(z_scores.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(z_scores.std(axis=0), 1.0)
    with pytest.raises(ValueError, match="zero score variance"):
        z_score_statistics(np.array([[1.0, 2.0], [1.0, 3.0]]))


def test_resize_with_pad():
    images = torch.randint(0, 256, (3, 256, 256, 3), dtype=torch.uint8)
    resized = resize_with_pad(images, 224, 224)
    assert resized.shape == (3, 224, 224, 3) and resized.dtype == torch.uint8
    # Already at the target size: unchanged, so resizing again at load time is a no-op.
    assert torch.equal(resize_with_pad(resized, 224, 224), resized)
    # A non-square image is padded with black, not distorted.
    wide = resize_with_pad(torch.full((1, 128, 256, 3), 200, dtype=torch.uint8), 224, 224)
    assert wide[0, :56].max() == 0 and wide[0, 168:].max() == 0 and wide[0, 56:168].min() == 200


def test_fpl_state():
    joints = np.arange(14, dtype=np.float64).reshape(2, 7)
    fingers = np.array([[0.036, -0.036], [0.019, -0.027]])
    state = fpl_state(joints, fingers)
    assert state.shape == (2, 8) and state.dtype == np.float32
    np.testing.assert_allclose(state[:, :7], joints)
    np.testing.assert_allclose(state[:, 7], [0.072, 0.046], rtol=1e-6)


@pytest.fixture(scope="module")
def scores_file(tmp_path_factory) -> Path:
    """Synthetic scores for every successful trajectory; the subset's splits come from the reward model's split rule."""
    manifest = [row for row in read_jsonl(f"{DATA_ROOT}/{MANIFEST_FILE}") if row["success"]]
    rng = np.random.default_rng(0)
    path = tmp_path_factory.mktemp("scores") / "scores.json"
    path.write_text(json.dumps({
        "reward_names": AXES,
        "episode_ids": [row["episode_id"] for row in manifest],
        "splits": ["train"] * len(manifest),
        "scores_raw": rng.normal(size=(len(manifest), len(AXES))).tolist(),
    }))
    return path


def test_selection(scores_file):
    selection = load_trajectory_records(DATA_ROOT, MANIFEST_FILE, str(scores_file), [START_ID], max_trajectories=None)
    assert selection.axes == AXES
    assert {record.start_id for record in selection.records} == {START_ID}
    # z statistics cover all scored trajectories, not only the selected start.
    scores = json.loads(scores_file.read_text())
    np.testing.assert_allclose(selection.z_mean, np.mean(scores["scores_raw"], axis=0))
    record = selection.records[0]
    raw = np.array(scores["scores_raw"][scores["episode_ids"].index(record.episode_id)])
    np.testing.assert_allclose(record.scores_z, (raw - selection.z_mean) / selection.z_std)
    assert record.task == "Pick up the chocolate pudding and place it in the basket"


@pytest.fixture(scope="module")
def built(scores_file, tmp_path_factory):
    selection = load_trajectory_records(DATA_ROOT, MANIFEST_FILE, str(scores_file), [START_ID], max_trajectories=2)
    output_dir = tmp_path_factory.mktemp("database") / "db"
    summary = build_database(
        data_root=DATA_ROOT, selection=selection, output_dir=output_dir, repo_id="local/test_db", image_size=224,
        fps=15, robot_type="panda", num_read_threads=2, image_writer_threads=2, build_info={},
    )
    return selection, output_dir, summary


def test_build_matches_source(built):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    selection, output_dir, summary = built
    dataset = LeRobotDataset("local/test_db", root=output_dir)
    assert dataset.meta.total_episodes == summary["num_episodes"] == 2
    assert dataset.fps == 15
    record = selection.records[0]
    assert dataset.meta.total_frames == sum(record.num_steps for record in selection.records)

    # One frame of episode 0 against the source HDF5: lossless images, FPL state, actions, task without scores.
    step = 100
    item = dataset[step]
    with open_binary(f"{DATA_ROOT}/{record.path}") as file, h5py.File(file, "r") as hdf5:
        group = hdf5[record.group]
        source_images = {key: group[source][step] for key, source in CAMERA_KEYS.items()}
        source_state = fpl_state(group["obs/joint_states"][step:step + 1], group["obs/gripper_states"][step:step + 1])[0]
        source_action = group["actions"][step]
    for key, source in source_images.items():
        expected = resize_with_pad(torch.from_numpy(source[None]), 224, 224)[0]
        # LeRobot returns (C, H, W) float images in [0, 1].
        stored = torch.round(item[key] * 255).to(torch.uint8).permute(1, 2, 0)
        assert torch.equal(stored, expected), key
    np.testing.assert_allclose(item["observation.state"].numpy(), source_state, rtol=1e-6)
    np.testing.assert_allclose(item["action"].numpy(), source_action, rtol=1e-6)
    assert item["task"] == record.task


def test_sidecars(built):
    selection, output_dir, summary = built
    scores = json.loads((output_dir / SCORES_FILE).read_text())
    assert scores["axes"] == AXES
    assert [episode["episode_id"] for episode in scores["episodes"]] == [record.episode_id for record in selection.records]
    assert [episode["length"] for episode in scores["episodes"]] == [record.num_steps for record in selection.records]
    stats = json.loads((output_dir / TRAIN_STATS_FILE).read_text())
    assert len(stats["observation.state"]["q01"]) == 8 and len(stats["action"]["q99"]) == 7
    assert stats["observation.state"]["count"] == summary["num_frames"]


def test_prompted_database_matches_lerobot_chunks(built, tmp_path):
    """PromptedDatabase's own action chunks equal LeRobot's delta_timestamps query, frame by frame, per split."""
    import shutil

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from src.fpl_model.policy_data import ITEM_KEYS, PromptedDatabase, build_prompt

    _, output_dir, _ = built
    # A copy with episode 1 in validation, so each split selects a subset of the episodes.
    database_dir = tmp_path / output_dir.name
    shutil.copytree(output_dir, database_dir)
    scores = json.loads((database_dir / SCORES_FILE).read_text())
    scores["episodes"][1]["split"] = "validation"
    (database_dir / SCORES_FILE).write_text(json.dumps(scores))
    chunk_size = 16
    for split, episode_index in (("train", 0), ("validation", 1)):
        dataset = PromptedDatabase(database_dir, split, chunk_size, decimal_places=1, axis_dropout=0.0)
        reference = LeRobotDataset("local/test_db", root=database_dir, episodes=[episode_index],
                                   delta_timestamps={"action": [step / 15 for step in range(chunk_size)]})
        assert len(dataset) == len(reference) == scores["episodes"][episode_index]["length"]
        for index in range(len(dataset)):
            item, expected = dataset[index], reference[index]
            assert set(item) == set(ITEM_KEYS)
            for key in (*CAMERA_KEYS, "observation.state", "action"):
                assert torch.equal(item[key], expected[key]), (split, index, key)
            assert item["task"] == build_prompt(expected["task"], AXES, scores["episodes"][episode_index]["scores_z"], 1)
        # The last frame's chunk repeats the episode's final action.
        assert torch.equal(dataset[len(dataset) - 1]["action"], dataset[len(dataset) - 1]["action"][-1:].expand(chunk_size, -1))
