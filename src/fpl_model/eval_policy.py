# Evaluate a saved FPL policy in the simulator (docs/fpl_model_training.md section 5). This process holds the policy
# (lerobot, numpy 2); simulator workers (src/fpl_model/eval_sim.py) run in the LIBERO-PeRM environment and ask it for
# action chunks over localhost. Inference inputs are built with the database build's own functions (resize_with_pad,
# fpl_state) and the training pre-processing, so the policy sees what it was trained on.
#   1. Replay check: a database trajectory's actions are replayed open-loop from its start; its states, images and
#      success step must match the HDF5, and its first frame, pre-processed here, must equal the database's frame.
#   2. Rollouts: every start x prompt x seed; results.jsonl, rollout HDF5s, videos and summary.json.
# Run from the repo root: python -m src.fpl_model.eval_policy [--config-name NAME] [overrides]
from __future__ import annotations

import io
import json
import os
import queue
import secrets
import statistics
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

import hydra
import numpy as np
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch.utils.data import default_collate

from src.fpl_model.database import CAMERA_KEYS, SCORES_FILE, fpl_state, resize_with_pad
from src.fpl_model.eval_protocol import AXES, noise_seed, prompt_targets, rollout_jobs, summarize
from src.fpl_model.policy import (
    POLICY_INFO_FILE,
    POLICY_STATS_FILE,
    load_policy,
    make_postprocessor,
    make_preprocessor,
)
from src.fpl_model.policy_data import build_prompt
from src.fpl_model.versioning import REPO_ROOT, code_version
from src.run_utils import TeeStream, choose_version, format_number, write_json

INFERENCE_KEYS = (*CAMERA_KEYS, "observation.language.tokens", "observation.language.attention_mask")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def unpack(packed: dict) -> np.ndarray:
    return np.frombuffer(packed["data"], dtype=packed["dtype"]).reshape(packed["shape"])


def pack(array: np.ndarray) -> dict:
    array = np.ascontiguousarray(array)
    return {"shape": list(array.shape), "dtype": str(array.dtype), "data": array.tobytes()}


def inference_item(agentview: np.ndarray, wrist: np.ndarray, joint_pos, gripper_qpos, image_size: int) -> dict:
    """A simulator frame as a database item: images resized as the build resized them, as LeRobot loads them
    (float CHW in [0, 1]); FPL's state."""
    item = {}
    for key, image in zip(CAMERA_KEYS, (agentview, wrist)):
        resized = resize_with_pad(torch.from_numpy(np.ascontiguousarray(image)[None]), image_size, image_size)[0]
        item[key] = resized.permute(2, 0, 1).float() / 255
    state = fpl_state(np.asarray(joint_pos, dtype=np.float64)[None], np.asarray(gripper_qpos, dtype=np.float64)[None])[0]
    item["observation.state"] = torch.as_tensor(state, dtype=torch.float32)
    return item


def database_frame(database_dir: Path, episode_id: str) -> dict:
    """The first frame of a database episode as LeRobot loads it (images decoded to float CHW in [0, 1])."""
    scores = read_json(database_dir / SCORES_FILE)
    episode = next(episode for episode in scores["episodes"] if episode["episode_id"] == episode_id)
    episodes = pq.read_table(database_dir / "meta/episodes", columns=["episode_index", "dataset_from_index"]).to_pylist()
    from_index = next(row["dataset_from_index"] for row in episodes if row["episode_index"] == episode["episode_index"])
    rows = pads.dataset(database_dir / "data").to_table(filter=pads.field("index") == from_index).to_pylist()
    if len(rows) != 1 or rows[0]["episode_index"] != episode["episode_index"] or rows[0]["frame_index"] != 0:
        raise ValueError(f"{episode_id}: database row {from_index} is not its first frame")
    item = {key: torch.from_numpy(np.asarray(Image.open(io.BytesIO(rows[0][key]["bytes"])).convert("RGB"))
                                  ).permute(2, 0, 1).float() / 255 for key in CAMERA_KEYS}
    item["observation.state"] = torch.tensor(rows[0]["observation.state"], dtype=torch.float32)
    return item


class PolicyServer:
    """Answers simulator workers: jobs from a queue, action chunks from the policy (one inference at a time)."""

    def __init__(self, cfg: DictConfig, policy_dir: Path, task: str, jobs: list[dict], results_file: Path):
        device = str(cfg.policy.device)
        self.policy, self.info = load_policy(policy_dir, device=device)
        self.preprocessor = make_preprocessor(self.policy, policy_dir / POLICY_STATS_FILE)
        self.postprocessor = make_postprocessor(self.policy, policy_dir / POLICY_STATS_FILE)
        self.device = device
        self.task = task
        self.image_size = int(self.info["image_size"])
        self.max_batch = int(cfg.server.max_batch)
        self.batch_wait = float(cfg.server.batch_wait_ms) / 1000
        self.jobs = {job["job_id"]: job for job in jobs}
        self.pending: queue.Queue = queue.Queue()
        for job in jobs:
            self.pending.put(job)
        self.requests: queue.Queue = queue.Queue()
        self.results_file = results_file
        self.results: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.errors: list[str] = []
        self.batch_sizes: list[int] = []
        self.batch_seconds: list[float] = []
        threading.Thread(target=self.run_batches, daemon=True).start()

    def prompt(self, job: dict) -> str:
        axes = self.info["axes"]
        if tuple(axes) != AXES:
            raise ValueError(f"policy axes {axes} differ from the protocol's {AXES}")
        return build_prompt(self.task, axes, [job["targets"][axis] for axis in axes], int(self.info["decimal_places"]))

    def infer(self, request: dict) -> np.ndarray:
        """Queue a request for the next batch and wait for its action chunk (called from a worker's thread)."""
        job = self.jobs[request["job_id"]]
        item = inference_item(unpack(request["agentview"]), unpack(request["wrist"]), request["joint_pos"],
                              request["gripper_qpos"], self.image_size)
        item["task"] = self.prompt(job)
        config = self.policy.policy.config
        generator = torch.Generator().manual_seed(noise_seed(job["job_id"], int(request["chunk_index"])))
        noise = torch.randn((config.chunk_size, config.max_action_dim), generator=generator)
        slot = {"item": item, "noise": noise, "done": threading.Event()}
        self.requests.put(slot)
        slot["done"].wait()
        if "error" in slot:
            raise RuntimeError(slot["error"])
        return slot["actions"]

    @torch.no_grad()
    def run_batches(self) -> None:
        """GPU thread: everything queued within batch_wait of the first request (up to max_batch) in one forward pass.
        A request's noise is fixed by its job and chunk; batching changes the result only by floating-point order."""
        while True:
            slots = [self.requests.get()]
            deadline = time.perf_counter() + self.batch_wait
            while len(slots) < self.max_batch:
                try:
                    slots.append(self.requests.get(timeout=max(0.0, deadline - time.perf_counter())))
                except queue.Empty:
                    break
            started = time.perf_counter()
            try:
                batch = self.preprocessor(default_collate([slot["item"] for slot in slots]))
                batch = {key: batch[key].to(self.device) for key in INFERENCE_KEYS}
                noise = torch.stack([slot["noise"] for slot in slots]).to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    actions = self.policy.policy.predict_action_chunk(batch, noise=noise)
                actions = self.postprocessor(actions.float()).numpy().astype(np.float64)
                for slot, chunk in zip(slots, actions):
                    slot["actions"] = chunk
            except Exception as error:
                self.errors.append(f"inference: {type(error).__name__}: {error}")
                for slot in slots:
                    slot["error"] = f"{type(error).__name__}: {error}"
            self.batch_sizes.append(len(slots))
            self.batch_seconds.append(time.perf_counter() - started)
            for slot in slots:
                slot["done"].set()

    def timing(self) -> dict:
        """Batch sizes and GPU seconds per batch, for the summary."""
        if not self.batch_sizes:
            return {}
        return {"batches": len(self.batch_sizes), "mean_batch_size": round(statistics.fmean(self.batch_sizes), 2),
                "mean_batch_seconds": round(statistics.fmean(self.batch_seconds), 3),
                "inference_minutes": round(sum(self.batch_seconds) / 60, 1)}

    def serve(self, connection) -> None:
        """One worker's requests until it closes the connection."""
        try:
            while True:
                try:
                    request = connection.recv()
                except EOFError:
                    return
                if request["kind"] == "next_job":
                    try:
                        connection.send({"job": self.pending.get_nowait()})
                    except queue.Empty:
                        connection.send({"job": None})
                elif request["kind"] == "infer":
                    connection.send({"actions": pack(self.infer(request))})
                elif request["kind"] == "result":
                    job = self.jobs[request["job_id"]]
                    row = {**{key: job[key] for key in ("job_id", "start_id", "prompt", "targets", "seed")},
                           "prompt_text": self.prompt(job), **request["result"]}
                    with self.lock:
                        self.results[job["job_id"]] = row
                        with self.results_file.open("a") as file:
                            file.write(json.dumps(row) + "\n")
                        done = len(self.results)
                    print(f"[eval] {done}/{len(self.jobs)} {job['job_id']}: success {row['success']}, "
                          f"{row['num_steps']} steps, {row['raw_metrics']}, {row['seconds']} s", flush=True)
                    connection.send({"ok": True})
                else:
                    raise ValueError(f"unknown request {request['kind']!r}")
        except Exception as error:  # recorded and raised by the main thread
            self.errors.append(f"{type(error).__name__}: {error}")
            raise


def simulator_command(cfg: DictConfig, *arguments: str) -> list[str]:
    return [str(cfg.simulator.python), "-m", "src.fpl_model.eval_sim", *arguments]


def replay_check(cfg: DictConfig, sim_config_file: Path, run_dir: Path, database_dir: Path, image_size: int) -> dict:
    """Replay a database trajectory in the simulator and compare with its HDF5; check that this server's
    pre-processing of the HDF5's first frame reproduces the database's frame."""
    output = run_dir / "replay_check.json"
    subprocess.run(simulator_command(cfg, "--mode", "replay", "--config", str(sim_config_file), "--output", str(output)),
                   check=True, cwd=REPO_ROOT)
    result = read_json(output)
    frames = np.load(output.with_suffix(".npz"))
    item = inference_item(frames["agentview"], frames["wrist"], frames["joint_pos"], frames["gripper_qpos"], image_size)
    reference = database_frame(database_dir, str(cfg.check.replay_episode))
    result["input_max_abs_error"] = {key: float((item[key] - reference[key]).abs().max()) for key in reference}
    check = cfg.check
    checks = {
        # The start is restored exactly; open-loop replay then drifts only by floating-point accumulation.
        "start_state": result["state_max_abs_error_first_step"] <= float(check.max_start_state_error),
        "state_drift": result["state_max_abs_error"] <= float(check.max_state_drift),
        "success_step": result["first_done"]["replay"] == result["first_done"]["data"],
        # At the first step the states are identical, so any image difference is the renderer's.
        "agentview_render": result["agentview_mean_abs_error"]["first_step"] <= float(check.max_render_error),
        "wrist_render": result["wrist_mean_abs_error"]["first_step"] <= float(check.max_render_error),
        "inputs": all(error <= float(check.max_input_error) for error in result["input_max_abs_error"].values()),
    }
    result["checks"] = checks
    write_json(output, result)
    print(f"[check] replay of {cfg.check.replay_episode}: {json.dumps(result)}", flush=True)
    if not all(checks.values()):
        raise RuntimeError(f"replay check failed: {[name for name, ok in checks.items() if not ok]}")
    return result


def run_rollouts(cfg: DictConfig, sim_config_file: Path, server: PolicyServer) -> None:
    """Start the simulator workers and serve them until every job has a result."""
    authkey = secrets.token_bytes(16)
    # The backlog must hold every worker: the default of 1 drops simultaneous connects, leaving workers hung.
    listener = Listener(("127.0.0.1", 0), backlog=int(cfg.simulator.workers), authkey=authkey)
    port = listener.address[1]
    environment = {**os.environ, "FPL_EVAL_AUTHKEY": authkey.hex()}
    workers = []
    for worker in range(int(cfg.simulator.workers)):
        log = (sim_config_file.parent / f"worker_{worker}.log").open("w")
        workers.append(subprocess.Popen(
            simulator_command(cfg, "--mode", "rollouts", "--config", str(sim_config_file), "--port", str(port),
                              "--worker", str(worker)),
            cwd=REPO_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT))
    threads = []

    def accept() -> None:
        for _ in workers:
            thread = threading.Thread(target=server.serve, args=(listener.accept(),), daemon=True)
            thread.start()
            threads.append(thread)

    threading.Thread(target=accept, daemon=True).start()
    while any(worker.poll() is None for worker in workers):
        time.sleep(5)
        if server.errors:
            break
    for thread in threads:
        thread.join(timeout=60)
    listener.close()
    failed = [index for index, worker in enumerate(workers) if worker.poll() not in (0,)]
    if server.errors or failed:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
        raise RuntimeError(f"simulator workers failed: {failed} (see worker_<n>.log), server errors {server.errors}")
    missing = sorted(set(server.jobs) - set(server.results))
    if missing:
        raise RuntimeError(f"{len(missing)} jobs without a result, e.g. {missing[:3]}")


@hydra.main(version_base=None, config_path="configs", config_name="eval_policy")
def main(cfg: DictConfig) -> None:
    load_dotenv(REPO_ROOT / ".env")
    policy_dir = Path(cfg.policy.dir)
    info = read_json(policy_dir / POLICY_INFO_FILE)
    database_dir = Path(info["database_dir"])
    data_root = Path(cfg.data.data_root)
    protocol = cfg.protocol

    # Starts, task and held-out splits from the data; fail if the configuration disagrees with them.
    manifest = [json.loads(line) for line in (data_root / cfg.data.manifest_file).read_text().splitlines() if line]
    starts = {}
    for row in manifest:
        start = {"layout_seed": row["layout_seed"], "start_dir": str(Path(row["initial_state_path"]).parent)}
        if starts.setdefault(row["start_id"], start) != start:
            raise ValueError(f"{row['start_id']}: trajectories disagree on the start's layout seed or folder")
    tasks = {row["canonical_prompt"].removesuffix(".") for row in manifest}
    if len(tasks) != 1:
        raise ValueError(f"expected one task, found {tasks}")
    task = tasks.pop()
    scores = read_json(database_dir / SCORES_FILE)
    held_out = sorted({episode["start_id"] for episode in scores["episodes"] if episode["split"] != "train"})
    if sorted(protocol.held_out_starts) != held_out:
        raise ValueError(f"protocol.held_out_starts {list(protocol.held_out_starts)} differ from the database's {held_out}")
    unknown = sorted(set(protocol.starts) - set(starts))
    if unknown:
        raise ValueError(f"unknown starts {unknown}")
    mission_thresholds = read_json(data_root / cfg.data.thresholds_file)["thresholds"][cfg.data.mission]
    thresholds = {axis: float(mission_thresholds[axis]["threshold"]) for axis in AXES}

    # Run folder under the policy's run: <settings>_v<version>_<timestamp>.
    output_root = policy_dir.parent / "eval" / str(cfg.output.subdir)
    base_name = (f"fpl_eval_starts{len(protocol.starts)}_seeds{protocol.seeds}_z{format_number(protocol.target)}"
                 f"_exec{protocol.execute_steps}_from{protocol.first_action_index}_max{protocol.max_steps}"
                 f"_{'+'.join(protocol.prompt_sets)}")
    launch_id = str(cfg.output.launch_id) if cfg.output.launch_id is not None else None
    version, timestamp = choose_version(output_root, base_name, launch_id)
    run_dir = output_root / f"{base_name}_v{version}_{timestamp}"
    if (run_dir / "summary.json").exists():
        raise FileExistsError(f"{run_dir} is already complete")
    for folder in ("rollouts", "videos", "sim"):
        (run_dir / folder).mkdir(parents=True, exist_ok=True)
    log_file = (run_dir / "eval.log").open("a")
    sys.stdout = TeeStream(sys.stdout, log_file)
    sys.stderr = TeeStream(sys.stderr, log_file)
    OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    print(f"[eval] {run_dir}\n[eval] policy {policy_dir} ({info['run_name']})")

    prompts = prompt_targets(float(protocol.target), float(protocol.intermediate_target), list(protocol.prompt_sets))
    # The prompt prints targets at the training decimal places; a target that does not survive that is a different prompt.
    scale = 10 ** int(info["decimal_places"])
    inexact = sorted({value for targets in prompts.values() for value in targets.values() if abs(value * scale - round(value * scale)) > 1e-9})
    if inexact:
        raise ValueError(f"targets {inexact} are not exact at {info['decimal_places']} decimal places")
    jobs = rollout_jobs(list(protocol.starts), prompts, int(protocol.seeds))
    for job in jobs:
        job["video"] = job["seed"] < int(protocol.videos_per_prompt)
    replay_episode = str(cfg.check.replay_episode)
    replay_row = next(row for row in manifest if row["episode_id"] == replay_episode)
    sim_config = {
        "upstream_root": str(cfg.simulator.upstream_root),
        "preference_pipeline_root": str(cfg.simulator.preference_pipeline_root),
        "mission_directory": str(cfg.simulator.mission_directory),
        "data_root": str(data_root),
        "camera_size": int(cfg.simulator.camera_size),
        "renderer": str(cfg.simulator.renderer),
        "work_dir": str(run_dir / "sim"),
        "output_dir": str(run_dir),
        "max_steps": int(protocol.max_steps),
        "execute_steps": int(protocol.execute_steps),
        "first_action_index": int(protocol.first_action_index),
        "starts": starts,
        "replay": {"episode_id": replay_episode, "start_id": replay_row["start_id"], **replay_row["trajectory"]},
    }
    sim_config_file = run_dir / "sim" / "config.json"
    write_json(sim_config_file, sim_config)
    write_json(run_dir / "eval_info.json", {
        "policy_dir": str(policy_dir), "policy_run": info["run_name"], "database_dir": str(database_dir),
        "task": task, "prompts": prompts, "thresholds": thresholds, "held_out_starts": held_out,
        "num_jobs": len(jobs), "code_version": code_version(), "command": sys.argv,
    })

    replay_check(cfg, sim_config_file, run_dir, database_dir, int(info["image_size"]))
    if not cfg.rollouts:
        print("[eval] rollouts disabled; replay check only")
        return
    started = time.perf_counter()
    server = PolicyServer(cfg, policy_dir, task, jobs, run_dir / "results.jsonl")
    print(f"[eval] policy loaded in {time.perf_counter() - started:.0f} s; {len(jobs)} rollouts on "
          f"{cfg.simulator.workers} workers", flush=True)
    started = time.perf_counter()
    run_rollouts(cfg, sim_config_file, server)
    rows = [server.results[job["job_id"]] for job in jobs]
    summary = summarize(rows, thresholds, held_out)
    rollout_seconds = [row["seconds"] for row in rows]
    timing = {"rollout_minutes": round((time.perf_counter() - started) / 60, 1),
              "mean_rollout_seconds": round(statistics.fmean(rollout_seconds), 1), **server.timing()}
    print(f"[eval] timing {json.dumps(timing)}")
    write_json(run_dir / "summary.json", {"summary": summary, "thresholds": thresholds, "timing": timing})
    print(f"[eval] {len(rows)} rollouts in {(time.perf_counter() - started) / 60:.1f} min; summary:\n"
          f"{json.dumps(summary, indent=2)}")
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
