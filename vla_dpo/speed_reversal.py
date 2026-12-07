"""CPU overfit diagnostic on two phase-matched windows in JT's pudding toy export."""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import mlflow
import numpy as np
import torch

from dpo import apply_dpo_update, dpo_loss
from experiment_tracking import EXPERIMENT, git_revision, run_note, source_digest
from openpi_pilot import LIBERO_ACTION_DIM, load_bundle, prepare, scoring_rng
from train_dataset import FIELDS, score_sides
from trajectory_reader import RecordedTrajectory


# Zero-based action indices. JT records observations after each action.
WINDOWS = (("faster", 101), ("reference", 128))
MISSION = "chocolate_pudding_114"
PROMPTS = ("Move quickly", "Move slowly")
HORIZON = 10
BETA = 0.1
LR = 0.01
FIT_SEED = 42
EVAL_SEEDS = range(1000, 1016)
LOSS_TOL = 1e-4
MAX_STEPS = 20000


def load_windows(root, midpoint=False):
    windows, info, positions = [], [], []
    for condition, start in WINDOWS:
        episode = Path("trajectories") / MISSION / "start_000000" / condition
        row = json.loads((root / episode / "record.json").read_text())["row"]
        assert row["success"] and row["mission"] == MISSION
        ref = row["trajectory"]
        with h5py.File(root / ref["path"]) as f:
            g = f[ref["group"]]
            if midpoint:
                start = 1 + round((len(g["actions"]) - HORIZON - 1) * .5)
            actions = g["actions"][start:start + HORIZON]
            obs = {k: g["obs"][k][start - 1][None] for k in FIELDS}
            xyz = g["obs/ee_states"][start - 1:start + HORIZON, :3]
        assert actions.shape == (HORIZON, 7)
        if not midpoint:
            assert np.all(actions[:, 6] == 1)
        positions.append(xyz)
        info.append(dict(episode=row["episode_id"], episode_steps=row["num_steps"],
                         initial_state_hash=row["initial_state_hash"], action_start=start,
                         action_end=start + HORIZON - 1, pre_action_xyz_m=xyz[0].tolist(),
                         mean_mm_per_step=float(1000 * np.linalg.norm(np.diff(xyz, axis=0), axis=1).mean()),
                         mean_translation_command=float(np.linalg.norm(actions[:, :3], axis=1).mean())))
        windows.append(RecordedTrajectory(ref["path"] + "::" + ref["group"], np.array([start]), obs, actions[None]))
    a, b = positions
    da, db = a[-1] - a[0], b[-1] - b[0]
    separation = float(1000 * np.linalg.norm(a[0] - b[0]))
    cosine = float(da @ db / (np.linalg.norm(da) * np.linalg.norm(db)))
    assert info[0]["initial_state_hash"] == info[1]["initial_state_hash"]
    if not midpoint:
        assert separation < 5 and cosine > .99 and info[0]["mean_mm_per_step"] > 1.3 * info[1]["mean_mm_per_step"]
    return windows, dict(windows=info, direction_cosine=cosine, start_separation_mm=separation)


@torch.no_grad()
def cache_draw(model, base_projection, inputs, seed, fixed_time=None):
    # Give both chunks and prompts identical noise, time, and augmentation randomness.
    with scoring_rng(torch.device("cpu"), seed):
        noise = model.sample_noise(inputs[0].actions.shape, torch.device("cpu"))
        time = model.sample_time(1, torch.device("cpu"))
    if fixed_time is not None:
        time.fill_(fixed_time)
    sides = [replace(side, noise=noise, times=time) for side in inputs]
    features = []
    with base_projection.register_forward_pre_hook(lambda module, args: features.append(args[0].detach())):
        pc, pr, rc, rr = score_sides(model, base_projection, sides)
    torch.testing.assert_close(pc, rc)
    torch.testing.assert_close(pr, rr)
    targets = torch.cat([s.noise - s.actions for s in sides])[..., :LIBERO_ACTION_DIM]
    return features[0], targets, torch.stack((rc, rr), dim=1).flatten(), time.item()


def score(head, draw, *, beta=BETA):
    features, targets, ref, _ = draw
    mse = (head(features)[..., :LIBERO_ACTION_DIM] - targets).square().mean((1, 2))
    # Packed order is quick/fast, quick/slow, slow/slow, slow/fast.
    loss, margins = dpo_loss(mse[::2], mse[1::2], ref[::2], ref[1::2], beta)
    return loss, margins, mse


def prepare_prompts(windows, bundle):
    inputs = [prepare(side, prompt, bundle, torch.device("cpu"), FIT_SEED)
              for prompt, pair in zip(PROMPTS, (windows, windows[::-1])) for side in pair]
    assert not torch.equal(inputs[0].observation.tokenized_prompt, inputs[3].observation.tokenized_prompt)
    return inputs


def main(root, checkpoint, sgd_window=None):
    windows, selection = load_windows(root, midpoint=sgd_window == "midpoint")
    limit = 2048 if sgd_window else MAX_STEPS
    mlflow.set_experiment(EXPERIMENT)
    question = "Can the base action output projection reverse a phase-matched carry-speed preference when only the instruction changes?"
    comparison = "Controlled speed reversal · one fit window (7a83a8bdf83b46ea81a765ffec96989c), using midpoint windows on three different episode pairs with SGD."
    name = "Controlled speed reversal · phase-matched carry"
    if sgd_window:
        question = "Does selecting the carry phase for fitting improve speed reversal over fitting the trajectory midpoint, under identical SGD settings?"
        comparison = "Controlled speed reversal · SGD " + ("carry" if sgd_window == "midpoint" else "midpoint")
        name = "Controlled speed reversal · SGD " + sgd_window
    with mlflow.start_run(run_name=name,
                          description=run_note(question, "In progress.", comparison)) as run:
        print(f"MLflow {run.info.run_id}", flush=True)
        mlflow.set_tags(dict(platform="local", purpose="capacity_diagnostic", primary_comparison=comparison,
                             experiment_question=question, git_revision=git_revision(), source_sha256=source_digest()))
        mlflow.log_params(dict(base_model="pi05_base", precision="cpu_float32", trainable="action_out_proj",
                               optimizer="SGD" if sgd_window else "Adam", lr=LR, beta=BETA, horizon=HORIZON, fit_seed=FIT_SEED,
                               fit_flow_time=.5, preprocess_seed=FIT_SEED, eval_seeds="1000..1015",
                               max_steps=limit, stop_rule="fixed updates" if sgd_window else "per-prompt loss threshold",
                               per_prompt_loss_threshold=LOSS_TOL, eval_windows="phase-matched carry",
                               prompts=list(PROMPTS), starts=[int(w.starts[0]) for w in windows], dataset=root.name))
        mlflow.log_dict(selection, "selection.json")
        mlflow.log_artifact(__file__)
        mlflow.log_artifact(str(checkpoint / "source.json"))
        config, bundle = load_bundle(checkpoint, torch.device("cpu"))
        assert config.model.action_horizon == HORIZON
        model = bundle._model.eval().requires_grad_(False)
        base_projection = deepcopy(model.action_out_proj)
        head = deepcopy(base_projection).requires_grad_(True)
        inputs = prepare_prompts(windows, bundle)
        draw = cache_draw(model, base_projection, inputs, FIT_SEED, fixed_time=.5)
        optimizer_class = torch.optim.SGD if sgd_window else torch.optim.Adam
        optimizer = optimizer_class(head.parameters(), lr=LR)
        for step in range(limit + 1):
            loss, margins, mse = score(head, draw)
            if step == 0:
                torch.testing.assert_close(margins, torch.zeros_like(margins), atol=1e-5, rtol=0)
            converged = torch.nn.functional.softplus(-BETA * margins.detach()).max().item() < LOSS_TOL
            finished = step == limit or (not sgd_window and converged)
            if step < 10 or step in (32, 256, 654) or step % 25 == 0 or finished:
                mlflow.log_metrics(dict(fit_loss=loss.item(), quick_margin=margins[0].item(),
                                        slow_margin=margins[1].item()), step=step)
            if finished:
                break
            grad_norm = apply_dpo_update(loss, optimizer)
            if step == 0:
                assert grad_norm.item() > 0
                mlflow.log_metric("initial_grad_norm", grad_norm.item())
        fit = margins.detach().tolist()
        print(f"Fit step {step}: {fit}, loss {loss.item():.6g}", flush=True)
        mlflow.log_dict(dict(margins=fit, reference_mse=draw[2].tolist(), policy_mse=mse.detach().tolist(),
                             steps=step, converged=converged), "fit.json")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "action_out_proj.pt"
            torch.save(head.state_dict(), path)
            mlflow.log_artifact(str(path))
        if sgd_window == "midpoint":
            evaluation_windows, _ = load_windows(root)
            inputs = prepare_prompts(evaluation_windows, bundle)
        results = []
        with torch.no_grad():
            for seed in EVAL_SEEDS:
                fresh = cache_draw(model, base_projection, inputs, seed)
                _, margin, errors = score(head, fresh)
                results.append(dict(seed=seed, time=fresh[3], quick_margin=margin[0].item(),
                                    slow_margin=margin[1].item(), reference_mse=fresh[2].tolist(),
                                    policy_mse=errors.tolist()))
                print(f"Fresh {seed}: {margin.tolist()}", flush=True)
        values = np.array([[r["quick_margin"], r["slow_margin"]] for r in results])
        assert np.isfinite(values).all()
        joint = int((values > 0).all(axis=1).sum())
        mlflow.log_dict(results, "fresh_draws.json")
        mlflow.log_metrics(dict(steps=step, converged=int(converged), fresh_draws=len(values),
                                fresh_joint_positive=joint, fresh_quick_positive=int((values[:, 0] > 0).sum()),
                                fresh_slow_positive=int((values[:, 1] > 0).sum()),
                                fresh_quick_mean=values[:, 0].mean(), fresh_slow_mean=values[:, 1].mean()))
        takeaway = (f"After {step} updates the fixed-draw margins were {fit[0]:.5g} (quick) and "
                    f"{fit[1]:.5g} (slow). Both were positive on {joint}/{len(values)} fresh flow draws "
                    "on the phase-matched carry windows.")
        mlflow.set_tag("mlflow.note.content", run_note(question, takeaway, comparison))
        print(takeaway, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sgd-window", choices=["midpoint", "carry"],
                        help="Run one arm of the fixed-budget SGD chunk-selection comparison.")
    args = parser.parse_args()
    main(args.root, args.checkpoint, args.sgd_window)
