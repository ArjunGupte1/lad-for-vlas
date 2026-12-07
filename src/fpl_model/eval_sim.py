# Simulator side of the FPL policy evaluation; runs in the LIBERO-PeRM environment (robosuite 1.4, numpy 1), not
# the policy's. Rebuilds a start exactly as the data generation did (preference_pipeline/perm_pipeline/rollout_worker.py
# and upstream execute_plan), then either
#   replay:   steps a database trajectory's recorded actions open-loop and compares states, images and success with
#             its HDF5 (checks the start restore, the camera flip and the step alignment), or
#   rollouts: asks the policy server for action chunks and records each rollout (states, actions, success flags) as
#             an HDF5 that the data's own metric code (trajectory_metrics.raw_metrics) scores.
# Run from the repo root: <sim python> -m src.fpl_model.eval_sim --mode {replay,rollouts} --config <json> [...]
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import h5py
import numpy as np

# Data generation's settle steps after the start restore (upstream execute_plan: num_steps_wait = 5), not recorded.
SETTLE_STEPS = 5
SETTLE_ACTION = [0.0] * 6 + [-1.0]
ASSETS_SUFFIX = "/LIBERO/libero/libero/assets/"
ROBOSUITE_SUFFIX = "/site-packages/robosuite/"


def pack(array: np.ndarray) -> dict:
    """An array as builtins only: the two environments' numpy versions cannot unpickle each other's arrays."""
    array = np.ascontiguousarray(array)
    return {"shape": list(array.shape), "dtype": str(array.dtype), "data": array.tobytes()}


def unpack(packed: dict) -> np.ndarray:
    return np.frombuffer(packed["data"], dtype=packed["dtype"]).reshape(packed["shape"])


def setup_upstream(upstream_root: Path, work_dir: Path, renderer: str):
    """Environment variables, LIBERO config and imports, as rollout_worker.run."""
    os.environ["MUJOCO_GL"] = renderer
    os.environ["PYOPENGL_PLATFORM"] = renderer
    os.environ["LIBERO_PERM_ROOT"] = str(upstream_root)
    os.environ["LIBERO_CONFIG_PATH"] = str(work_dir / "libero_config")
    base = upstream_root / "LIBERO/libero/libero"
    (work_dir / "libero_config").mkdir(parents=True, exist_ok=True)
    (work_dir / "libero_config/config.yaml").write_text(json.dumps({
        "benchmark_root": str(base), "assets": str(base / "assets"), "bddl_files": str(base / "bddl_files"),
        "init_states": str(base / "init_files"), "datasets": str(work_dir)}))
    sys.path.insert(0, str(upstream_root / "LIBERO"))
    os.chdir(upstream_root / "LIBERO")
    from libero.libero.envs import OffScreenRenderEnv
    return OffScreenRenderEnv


def local_scene_xml(xml: str, upstream_root: Path) -> str:
    """The stored scene with its asset paths moved from the generation machine to this one: upstream's assets and
    robosuite's package assets (robot meshes); fails on any other path."""
    import robosuite
    roots = {ASSETS_SUFFIX: str(upstream_root) + ASSETS_SUFFIX,
             ROBOSUITE_SUFFIX: str(Path(robosuite.__file__).parent) + "/"}
    files = re.findall(r'file="([^"]+)"', xml)
    for suffix, local in roots.items():
        prefixes = {file[:file.index(suffix)] for file in files if suffix in file}
        if len(prefixes) != 1:
            raise ValueError(f"expected one install of {suffix!r} in the scene's asset paths, found {sorted(prefixes)}")
        xml = xml.replace(prefixes.pop() + suffix, local)
    unknown = [file for file in files if not any(suffix in file for suffix in roots)]
    if unknown:
        raise ValueError(f"scene asset paths outside upstream and robosuite, e.g. {unknown[:3]}")
    return xml


def scene_hash(xml: str) -> str:
    import hashlib
    return hashlib.sha256(ET.canonicalize(xml).encode()).hexdigest()


class Simulator:
    """One start of the pudding mission, restored as the data generation restored it."""

    def __init__(self, config: dict):
        self.upstream_root = Path(config["upstream_root"])
        self.data_root = Path(config["data_root"])
        self.camera_size = int(config["camera_size"])
        self.max_steps = int(config["max_steps"])
        self.OffScreenRenderEnv = setup_upstream(self.upstream_root, Path(config["work_dir"]), config["renderer"])
        mission_dir = self.upstream_root / config["mission_directory"]
        import yaml
        self.bddl_file = mission_dir / yaml.safe_load((mission_dir / "mission_info.yaml").read_text())["bddl_file"]
        self.starts = config["starts"]

    def reset(self, start_id: str):
        """A fresh environment at the start's settled state; returns (env, observation)."""
        start = self.starts[start_id]
        layout_seed = int(start["layout_seed"])
        start_dir = self.data_root / start["start_dir"]
        random.seed(layout_seed)
        np.random.seed(layout_seed)
        env = self.OffScreenRenderEnv(bddl_file_name=str(self.bddl_file), camera_heights=self.camera_size,
                                      camera_widths=self.camera_size,
                                      camera_names=["agentview", "robot0_eye_in_hand"],
                                      hard_reset=False, ignore_done=True)
        original_reset = env.reset

        # Controller reset state depends on the reset RNG too (rollout_worker.reset_identically).
        def reset_identically():
            random.seed(layout_seed)
            np.random.seed(layout_seed)
            env.seed(layout_seed)
            return original_reset()

        env.seed(layout_seed)
        env.reset()
        xml = local_scene_xml((start_dir / "scene.xml").read_text(), self.upstream_root)
        if scene_hash(env.sim.model.get_xml()) != scene_hash(xml):
            env.reset_from_xml_string(xml)
        initial = np.load(start_dir / "initial_state.npz")["state"]
        env.set_init_state(initial)
        # execute_plan: reset (reseeded), restore the initial state again, settle.
        reset_identically()
        env.set_init_state(initial)
        if not np.allclose(env.sim.get_state().flatten(), initial, rtol=0, atol=1e-8):
            raise ValueError(f"{start_id}: initial-state restoration mismatch")
        if scene_hash(env.sim.model.get_xml()) != scene_hash(xml):
            raise ValueError(f"{start_id}: scene differs from the stored scene")
        for _ in range(SETTLE_STEPS):
            observation, _, _, _ = env.step(SETTLE_ACTION)
        return env, observation


def camera_images(observation: dict) -> tuple[np.ndarray, np.ndarray]:
    """Agentview and wrist images as the data recorded them (upstream get_img_from_obs flips both axes)."""
    return (np.ascontiguousarray(observation["agentview_image"][::-1, ::-1]),
            np.ascontiguousarray(observation["robot0_eye_in_hand_image"][::-1, ::-1]))


def write_rollout(path: Path, xml: str, states: list, actions: list, dones: list) -> None:
    """The arrays trajectory_metrics.raw_metrics reads, in the data's HDF5 layout."""
    with h5py.File(path, "w") as file:
        group = file.create_group("data/demo_0")
        group.create_dataset("states", data=np.asarray(states))
        group.create_dataset("actions", data=np.asarray(actions))
        group.create_dataset("dones", data=np.asarray(dones, dtype=np.uint8))
        group.attrs["model_file"] = xml


def replay(config: dict, output_file: Path) -> None:
    """Step a data trajectory's actions open-loop from its start and compare with its HDF5."""
    simulator = Simulator(config)
    trajectory = config["replay"]
    with h5py.File(simulator.data_root / trajectory["path"], "r") as file:
        group = file[trajectory["group"]]
        data_actions, data_states, data_dones = group["actions"][:], group["states"][:], group["dones"][:]
        data_agentview, data_wrist = group["obs/agentview_rgb"][:], group["obs/eye_in_hand_rgb"][:]
        data_joints, data_gripper = group["obs/joint_states"][0], group["obs/gripper_states"][0]
    env, observation = simulator.reset(trajectory["start_id"])
    state_errors, agentview_errors, wrist_errors, unflipped_errors, dones = [], [], [], [], []
    for step, action in enumerate(data_actions):
        observation, _, done, _ = env.step(action.tolist())
        agentview, wrist = camera_images(observation)
        state_errors.append(float(np.abs(env.sim.get_state().flatten() - data_states[step]).max()))
        agentview_errors.append(float(np.abs(agentview.astype(int) - data_agentview[step]).mean()))
        wrist_errors.append(float(np.abs(wrist.astype(int) - data_wrist[step]).mean()))
        unflipped_errors.append(float(np.abs(observation["agentview_image"].astype(int) - data_agentview[step]).mean()))
        dones.append(int(done))
    env.close()
    first_done = lambda flags: int(np.argmax(flags)) if np.any(flags) else None
    result = {
        "episode_id": trajectory["episode_id"],
        "steps": len(data_actions),
        "state_max_abs_error": max(state_errors),
        "state_max_abs_error_first_step": state_errors[0],
        "agentview_mean_abs_error": {"max_over_steps": max(agentview_errors), "first_step": agentview_errors[0]},
        "wrist_mean_abs_error": {"max_over_steps": max(wrist_errors), "first_step": wrist_errors[0]},
        "agentview_unflipped_mean_abs_error_first_step": unflipped_errors[0],
        "first_done": {"replay": first_done(dones), "data": first_done(data_dones)},
    }
    output_file.write_text(json.dumps(result, indent=2))
    # The HDF5's first frame, for the server to check that its pre-processing reproduces the database's frame (plain
    # arrays in an npz load under both numpy versions).
    np.savez(output_file.with_suffix(".npz"), agentview=data_agentview[0], wrist=data_wrist[0], joint_pos=data_joints,
             gripper_qpos=data_gripper)


def rollouts(config: dict, address: tuple[str, int], authkey: bytes, worker: int) -> None:
    """Run jobs from the policy server until it has none left."""
    simulator = Simulator(config)
    output_dir = Path(config["output_dir"])
    first_action, execute_steps = int(config["first_action_index"]), int(config["execute_steps"])
    connection = Client(address, authkey=authkey)
    while True:
        connection.send({"kind": "next_job", "worker": worker})
        job = connection.recv()["job"]
        if job is None:
            break
        started = time.perf_counter()
        env, observation = simulator.reset(job["start_id"])
        xml = env.sim.model.get_xml()
        states, actions, dones, video_frames = [], [], [], []
        chunk_index, done = 0, False
        while len(actions) < simulator.max_steps and not done:
            agentview, wrist = camera_images(observation)
            connection.send({"kind": "infer", "job_id": job["job_id"], "chunk_index": chunk_index,
                             "agentview": pack(agentview), "wrist": pack(wrist),
                             "joint_pos": observation["robot0_joint_pos"].tolist(),
                             "gripper_qpos": observation["robot0_gripper_qpos"].tolist()})
            chunk = unpack(connection.recv()["actions"])
            chunk_index += 1
            for action in chunk[first_action:first_action + execute_steps]:
                observation, _, done, _ = env.step(action.tolist())
                states.append(env.sim.get_state().flatten())
                actions.append(action)
                dones.append(int(done))
                if job["video"]:
                    video_frames.append(camera_images(observation)[0])
                # Stop at the first success, as the data is cut there.
                if done or len(actions) >= simulator.max_steps:
                    break
        env.close()
        hdf5_path = output_dir / "rollouts" / f"{job['job_id']}.hdf5"
        write_rollout(hdf5_path, xml, states, actions, dones)
        from perm_pipeline.trajectory_metrics import raw_metrics
        metrics = raw_metrics(hdf5_path)
        video = None
        if job["video"]:
            video = output_dir / "videos" / f"{job['job_id']}.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20, video_frames[0].shape[1::-1])
            for frame in video_frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
        connection.send({"kind": "result", "job_id": job["job_id"], "result": {
            "success": metrics["success"], "num_steps": len(actions), "num_chunks": chunk_index,
            "raw_metrics": metrics["raw_metrics"], "metric_protocol": metrics["metric_protocol"],
            "seconds": round(time.perf_counter() - started, 1), "video": str(video) if video else None}})
        connection.recv()
    connection.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["replay", "rollouts"], required=True)
    parser.add_argument("--config", required=True, help="JSON file written by eval_policy")
    parser.add_argument("--output", help="replay: result JSON file")
    parser.add_argument("--port", type=int, help="rollouts: policy server port on localhost")
    parser.add_argument("--worker", type=int, default=0)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    sys.path.insert(0, config["preference_pipeline_root"])
    if args.mode == "replay":
        replay(config, Path(args.output))
    else:
        rollouts(config, ("127.0.0.1", args.port), bytes.fromhex(os.environ["FPL_EVAL_AUTHKEY"]), args.worker)


if __name__ == "__main__":
    main()
