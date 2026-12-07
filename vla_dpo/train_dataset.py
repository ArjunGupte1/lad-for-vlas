"""Check a JT run or train the pi05_base output layer on its DPO manifest."""

import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiment_tracking import report_step, track
from dpo import apply_dpo_update, dpo_loss
from openpi_pilot import LIBERO_ACTION_DIM, libero_example, load_bundle, prepare, scoring_rng
from trajectory_reader import read_pair, read_trajectory


FIELDS = ("agentview_rgb", "eye_in_hand_rgb", "ee_states", "gripper_states")


@dataclass(frozen=True)
class Pair:
    pair_id: str
    split: str
    record: dict
    is_tie: bool = False


def load_manifest(root, manifest_path=None):
    if manifest_path is None:
        candidates = sorted((root / "dpo").glob("*/pairs.jsonl"))
        legacy = root / "dpo/pairs.jsonl"
        if legacy.is_file():
            candidates.append(legacy)
        if len(candidates) != 1:
            raise ValueError(f"found {len(candidates)} manifests under {root / 'dpo'}; select one with --manifest")
        path = candidates[0]
    else:
        path = root / manifest_path
    digest = hashlib.sha256()
    pairs = []
    ids = set()
    split_by_start = {}
    split_by_episode = {}
    with path.open("rb") as manifest:
        for line_number, line in enumerate(manifest, 1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                pair_id, split = row["pair_id"], row["split"]
                is_tie = False
                if "trajectory_a" in row or "trajectory_b" in row:
                    prompt, label = row["Nprompt"], row["label"]
                    if isinstance(label, bool) or label not in (0, 0.5, 1):
                        raise ValueError(f"invalid A/B label {label!r}")
                    is_tie = label == 0.5
                    # For ties, keep A/B order; the loss is symmetric.
                    sides = ("trajectory_b", "trajectory_a") if label == 0 else ("trajectory_a", "trajectory_b")
                else:
                    prompt = row["prompt"]
                    sides = ("chosen", "rejected")
                if not isinstance(pair_id, str) or not pair_id or pair_id in ids:
                    raise ValueError(f"invalid or duplicate pair_id {pair_id!r}")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("missing prompt")
                if split not in ("train", "validation", "test"):
                    raise ValueError(f"unknown split {split!r}")
                start = (row["mission"], row["start_id"])
                if split_by_start.setdefault(start, split) != split:
                    raise ValueError(f"start {start} occurs in multiple splits")
                record = {"prompt": prompt, "observation_timing": "post_action"}
                for side, source in zip(("chosen", "rejected"), sides):
                    ref = row[source]
                    filename, group = Path(ref["path"]), ref["group"]
                    if (filename.is_absolute() or ".." in filename.parts or not filename.parts
                            or "::" in str(filename) or not isinstance(group, str) or not group.strip("/")):
                        raise ValueError(f"invalid {side} episode reference")
                    record[side] = f"{filename}::/{group.strip('/')}"
                    if split_by_episode.setdefault(record[side], split) != split:
                        raise ValueError(f"{side} episode occurs in multiple splits")
                if record["chosen"] == record["rejected"]:
                    raise ValueError("chosen and rejected refer to the same episode")
                ids.add(pair_id)
                pairs.append(Pair(pair_id, split, record, is_tie))
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not pairs:
        raise ValueError(f"empty manifest: {path}")
    return pairs, digest.hexdigest()


def check_dataset(root, manifest_path=None):
    pairs, _ = load_manifest(root, manifest_path)
    references = {p.record[side] for p in pairs for side in ("chosen", "rejected")}
    for ref in sorted(references):
        try:
            sample = read_trajectory(ref, root, 10, 1, np.random.default_rng(0),
                                     "post_action", fields=FIELDS)
            libero_example(sample, 0, "")
        except (OSError, KeyError, ValueError) as exc:
            raise ValueError(f"{ref}: {exc}") from exc
    print(json.dumps({"pairs": len(pairs), "episodes": len(references),
                      "splits": dict(Counter(p.split for p in pairs)),
                      "ties_by_split": dict(Counter(p.split for p in pairs if p.is_tie))}))


def load_pair(row, root, horizon, chunks, seed, fixed_starts=None):
    # Pair-specific windows, flow inputs and augmentations survive shuffling and restarts.
    key = hashlib.sha256(f"{seed}:{row.pair_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "big"))
    pair = read_pair(row.record, base_dir=root, chunks=chunks, horizon=horizon,
                     rng=rng, fields=FIELDS, fixed_starts=fixed_starts)
    return pair, rng


def compact_observation(packed):
    """Drop prefix positions invisible to every example in this batch.

    OpenPI masks both the attention keys and the cumulative position IDs.
    Keep partially active cameras and token columns in their original order.
    """
    images, masks, tokens, token_mask, state = packed
    keep_images = torch.stack(masks).any(dim=1).tolist()
    columns = token_mask.any(dim=0)
    return ([image for image, keep in zip(images, keep_images) if keep],
            [mask for mask, keep in zip(masks, keep_images) if keep],
            tokens[:, columns], token_mask[:, columns], state)


def score_sides(model, head, sides, *, compact=True):
    """Pack interleaved chosen/rejected sides into one frozen OpenPI forward."""
    import jax

    actions = torch.cat([side.actions for side in sides])
    noise = torch.cat([side.noise for side in sides])
    times = torch.cat([side.times for side in sides])
    features = []
    def capture(module, args):
        features.append(args[0].detach())

    with torch.no_grad():
        observations = []
        for side in sides:
            with scoring_rng(actions.device, side.seed + 2):
                observations.append(model._preprocess_observation(side.observation, train=True))
        packed = jax.tree.map(lambda *xs: torch.cat(xs), *observations)
        if compact:
            packed = compact_observation(packed)
        # The pinned OpenPI forward always calls its random preprocessor. This
        # trainer owns the model exclusively. Substitute the already augmented
        # inputs for this call, and restore the original method even on failure.
        with patch.object(model, "_preprocess_observation", return_value=packed), \
                model.action_out_proj.register_forward_pre_hook(capture):
            errors = model(None, actions, noise=noise, time=times)
    if errors.shape != actions.shape or len(features) != 1:
        raise RuntimeError("unexpected OpenPI flow-error shape or projection count")
    velocity = head(features[0])[..., :LIBERO_ACTION_DIM]
    target = (noise - actions)[..., :LIBERO_ACTION_DIM]
    policy = F.mse_loss(velocity.float(), target.float(), reduction="none")
    reference = errors[..., :LIBERO_ACTION_DIM].float()
    # Every side has the same configured number of chunks. Reduce over its
    # chunks, horizon and recorded action coordinates before forming a margin.
    policy = policy.reshape(len(sides), -1).mean(dim=1)
    reference = reference.reshape(len(sides), -1).mean(dim=1)
    return policy[::2], policy[1::2], reference[::2], reference[1::2]


def loss_from_scores(rows, scores, beta, flow_reg_weight=0.0, *, components=None, dpo_weight=1.0):
    ties = torch.tensor([row.is_tie for row in rows], device=scores[0].device)
    loss, margins = dpo_loss(*scores, beta=beta, ties=ties)
    weighted_dpo = loss * dpo_weight
    if flow_reg_weight:
        chosen_mse = scores[0].masked_fill(ties, 0).sum() / (~ties).sum().clamp_min(1)
        weighted_flow_loss = flow_reg_weight * chosen_mse
        if components is not None:
            components.update(dpo_loss=loss.detach(), chosen_flow_mse=chosen_mse.detach(),
                              weighted_flow_loss=weighted_flow_loss.detach())
        weighted_dpo = weighted_dpo + weighted_flow_loss
    return weighted_dpo, margins


def batch_loss(rows, scorer, beta, flow_reg_weight=0.0):
    return loss_from_scores(rows, scorer(rows), beta, flow_reg_weight)


@torch.no_grad()
def validate(rows, scorer, beta, batch_size, flow_reg_weight=0.0, dpo_weight=1.0):
    loss_sum = margin_sum = wins = tie_abs_sum = 0.
    chosen_mse_sum = 0.
    tie_count = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        scores = scorer(batch)
        loss, margins = loss_from_scores(batch, scores, beta)
        ties = torch.tensor([row.is_tie for row in batch], device=margins.device)
        chosen_mse_sum += scores[0].masked_fill(ties, 0).sum().item()
        loss_sum += loss.item() * margins.numel()
        margin_sum += margins[~ties].sum().item()
        wins += (margins[~ties] > 0).sum().item()
        tie_abs_sum += margins[ties].abs().sum().item()
        tie_count += sum(row.is_tie for row in batch)
    decisive = len(rows) - tie_count
    loss = dpo_weight * loss_sum / len(rows)
    if flow_reg_weight and decisive:
        loss += flow_reg_weight * chosen_mse_sum / decisive
    return {"pairs": len(rows), "ties": tie_count, "positive": int(wins), "decisive": decisive, "loss": loss,
            "chosen_flow_mse": chosen_mse_sum / decisive if decisive else None,
            "margin": margin_sum / decisive if decisive else None,
            "positive_margin_fraction": wins / decisive if decisive else None,
            "tie_mean_abs_margin": tie_abs_sum / tie_count if tie_count else None}


def checkpoint_digest(checkpoint):
    digest = hashlib.sha256()
    weights = checkpoint / "model.safetensors"
    for path in [weights, *sorted((checkpoint / "assets").rglob("*"))]:
        if path.is_file():
            digest.update(str(path.relative_to(checkpoint)).encode() + b"\0")
            with path.open("rb") as f:
                file_hash = hashlib.file_digest(f, "sha256")
            # This exact legacy checkpoint also exists on our Modal volume.
            if path == weights and file_hash.hexdigest() == "0f8c489e37b01c72251c45f2e73595894f3933fc6297f4f1cf95fc8737db4c74":
                raise ValueError("Selected the LIBERO-fine-tuned weights. Supply the converted PI pi05_base checkpoint.")
            digest.update(file_hash.digest())
    return digest.hexdigest()


def save_state(path, state):
    f = NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False)
    temp = Path(f.name)
    try:
        with f:
            torch.save(state, f)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def epoch_order(training, seed, epoch):
    return np.random.default_rng([seed, epoch]).permutation(len(training))


def stage_episodes(training, validation, root, destination, batch_size, seed, first, stop, evaluate):
    """Copy each episode needed by this invocation once, into a fresh job-local directory."""
    paths = set()

    def include(rows):
        for row in rows:
            for side in ("chosen", "rejected"):
                paths.add(row.record[side].split("::", 1)[0])

    per_epoch = math.ceil(len(training) / batch_size)
    step = first
    while step < stop:
        epoch, offset = divmod(step, per_epoch)
        end = min(per_epoch, offset + stop - step)
        if offset == 0 and end == per_epoch:
            include(training)
            break  # All later epochs use the same episode set.
        order = epoch_order(training, seed, epoch)
        include(training[i] for i in order[offset * batch_size:end * batch_size])
        step += end - offset
    if evaluate and first < stop:
        include(validation)

    required = sum((root / name).stat().st_size for name in paths)
    if shutil.disk_usage(destination).free < required:
        raise OSError(f"episode staging needs {required} free bytes under {destination}")
    def copy(name):
        path = destination / name
        path.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(root / name, path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(copy, sorted(paths)):
            pass
    return len(paths), required


def prefetched_batches(rows_by_batch, load, pool):
    iterator = iter(rows_by_batch)
    rows = next(iterator, None)
    if rows is None:
        return
    pending = pool.submit(load, rows)
    while rows is not None:
        start = perf_counter()
        pairs, read_seconds = pending.result()
        wait_seconds = perf_counter() - start
        following = next(iterator, None)
        if following is not None:
            pending = pool.submit(load, following)
        yield rows, pairs, read_seconds, wait_seconds
        rows = following


def train(args):
    root, checkpoint = args.root, args.checkpoint
    pairs, manifest_hash = load_manifest(root, getattr(args, "manifest", None))
    training = [p for p in pairs if p.split == "train"]
    validation = [p for p in pairs if p.split == "validation"]
    validation_limit = getattr(args, "validation_pairs", None)
    save_every = getattr(args, "save_every", 1)
    if save_every < 1 or (validation_limit is not None and validation_limit < 0):
        raise ValueError("save interval must be positive and validation sample size nonnegative")
    if validation_limit is not None and len(validation) > validation_limit:
        indices = np.random.default_rng(args.seed).choice(len(validation), validation_limit, replace=False)
        validation = [validation[i] for i in indices]
    probe_step = getattr(args, "early_validation_step", None)
    early_validation = []
    if probe_step is not None:
        if probe_step < 1:
            raise ValueError("--early-validation-step must be positive")
        sample = np.random.default_rng(args.seed).choice(len(validation), min(128, len(validation)), replace=False)
        early_validation = [validation[i] for i in sample]
    if not training:
        raise ValueError("manifest has no training pairs")
    if min(args.epochs, args.batch_size, args.chunks) < 1 or args.seed < 0:
        raise ValueError("epochs, batch size and chunks must be positive; seed must be nonnegative")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.beta)):
        raise ValueError("lr and beta must be finite and positive")
    flow_reg_weight = getattr(args, "flow_reg_weight", 0.0)
    dpo_weight = getattr(args, "dpo_weight", 1.0)
    if not math.isfinite(dpo_weight) or dpo_weight < 0 or (dpo_weight == 0 and flow_reg_weight == 0):
        raise ValueError("loss weights must be finite and nonnegative with at least one positive")
    if not math.isfinite(flow_reg_weight) or flow_reg_weight < 0:
        raise ValueError("--flow-reg-weight must be finite and nonnegative")
    if args.stop_after is not None and args.stop_after < 1:
        raise ValueError("--stop-after must be a positive total number of updates")
    device = torch.device(args.device)
    optimizer_type = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam}[getattr(args, "optimizer", "sgd")]
    config = dict(version=1, manifest_sha256=manifest_hash, base_sha256=checkpoint_digest(checkpoint),
                  optimizer=optimizer_type.__name__,
                  seed=args.seed, batch_size=args.batch_size, chunks=args.chunks, lr=args.lr,
                  beta=args.beta, flow_reg_weight=flow_reg_weight, dpo_weight=dpo_weight, device=str(device))
    plan = None
    if getattr(args, "window_plan", None):
        raw = args.window_plan.read_bytes()
        plan = json.loads(raw)
        if (plan["manifest_sha256"] != manifest_hash or plan["seed"] != args.seed
                or plan["horizon"] != 10 or args.chunks != 1):
            raise ValueError("window plan does not match the dataset or sampling configuration")
        config.update(window_plan_sha256=hashlib.sha256(raw).hexdigest(), sampler=plan["sampler"])
    out = args.output
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    state_path = out / "last.pt"
    with (out / ".writer.lock").open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = None
        if args.resume:
            previous = torch.load(state_path, map_location="cpu", weights_only=True)
            previous["config"].setdefault("flow_reg_weight", 0.0)  # Older checkpoints used plain DPO.
            previous["config"].setdefault("optimizer", "SGD")
            previous["config"].setdefault("dpo_weight", 1.0)
            if previous["config"] != config:
                raise ValueError("resume inputs or training configuration changed")
        model_config, bundle = load_bundle(checkpoint, device)
        model = bundle._model.eval().requires_grad_(False)
        head = deepcopy(model.action_out_proj).requires_grad_(True)
        optimizer = optimizer_type(head.parameters(), lr=args.lr)
        training_seconds = (previous or {}).get("training_seconds", 0. if not previous else None)
        step = 0
        if previous:
            head.load_state_dict(previous["head"])
            optimizer.load_state_dict(previous["optimizer"])
            step = previous["step"]

        def persist(metrics):
            save_state(state_path, {"config": config, "base_checkpoint": str(checkpoint.resolve()),
                                    "mlflow_run_id": run_id, "training_seconds": training_seconds, "step": step, "head": head.state_dict(),
                                    "optimizer": optimizer.state_dict(), "metrics": metrics})

        prepare_seconds = 0.
        episode_root = root
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        score_events = ([torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        if device.type == "cuda" else [])
        def read_rows(rows):
            start = perf_counter()
            inputs = (episode_root, model_config.model.action_horizon, args.chunks, args.seed)
            pairs = [
                load_pair(row, *inputs, fixed_starts=plan["starts"][row.pair_id])
                if plan is not None and row.split == "train" and not row.is_tie
                else load_pair(row, *inputs)
                for row in rows
            ]
            return pairs, perf_counter() - start

        def score_loaded(pairs):
            nonlocal prepare_seconds
            prepare_start = perf_counter()
            sides = [prepare(side, pair.prompt, bundle, device, int(rng.integers(2**31)))
                     for pair, rng in pairs for side in (pair.chosen, pair.rejected)]
            prepare_seconds = perf_counter() - prepare_start
            if score_events:
                score_events[0].record(torch.cuda.current_stream(device))
            scores = score_sides(model, head, sides)
            if score_events:
                score_events[1].record(torch.cuda.current_stream(device))
            return scores

        per_epoch = math.ceil(len(training) / args.batch_size)
        stop = args.epochs * per_epoch
        if args.stop_after is not None:
            stop = min(stop, args.stop_after)
        stage_info = {}
        stage_dir = getattr(args, "stage_dir", None)
        if stage_dir and step < stop:
            begin = perf_counter()
            episode_root = Path(stack.enter_context(TemporaryDirectory(dir=stage_dir)))
            evaluates = (validation_limit is not None or stop // per_epoch > step // per_epoch)
            staging_validation = validation if evaluates else early_validation if probe_step and step < probe_step <= stop else []
            files, size = stage_episodes(training, staging_validation, root, episode_root, args.batch_size,
                                        args.seed, step, stop, bool(staging_validation))
            stage_info = dict(stage_seconds=perf_counter()-begin, stage_files=files, stage_bytes=size)
            print(json.dumps(stage_info), flush=True)
        val_ids = hashlib.sha256()
        for row in validation:
            val_ids.update(row.pair_id.encode() + b"\0")
        params = dict(config, base_model="pi05_base", trainable="action_out_proj",
                      scorer="batched_compact_prefix", ties="symmetric", action_dims=LIBERO_ACTION_DIM,
                      episode_storage="worker_local" if stage_dir else "direct", prefetch_batches=1,
                      horizon=model_config.model.action_horizon, validation_pairs=len(validation),
                      validation_sample_sha256=val_ids.hexdigest(),
                      gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else device.type)
        manifest = getattr(args, "manifest", None)
        if manifest:
            params["manifest"] = str(manifest)
            if Path(manifest).parent.parent.name == "dpo":
                params["dataset_revision"] = Path(manifest).parent.name
        print(json.dumps({"training_config": params}), flush=True)
        run_id, last_logged_step = stack.enter_context(track(params, (previous or {}).get("mlflow_run_id"),
                                           getattr(args, "run_name", None) or out.name,
                                           getattr(args, "purpose", "training"),
                                           getattr(args, "description", None), stop, step, getattr(args, "compare_to", None)))
        if not previous or run_id != previous.get("mlflow_run_id"):
            persist((previous or {}).get("metrics", {}))
        while step < stop:
            epoch, offset = divmod(step, per_epoch)
            order = epoch_order(training, args.seed, epoch)
            end = min(per_epoch, offset + stop - step)
            batches = ([training[i] for i in order[b * args.batch_size:(b + 1) * args.batch_size]]
                       for b in range(offset, end))
            loaded = prefetched_batches(batches, read_rows, pool)
            for batch, (rows, pairs, read_seconds, wait_seconds) in enumerate(loaded, start=offset):
                started = perf_counter()
                components = {}
                loss, margins = loss_from_scores(rows, score_loaded(pairs), args.beta, flow_reg_weight,
                                                 components=components, dpo_weight=dpo_weight)
                grad = apply_dpo_update(loss, optimizer)
                step += 1
                decisive = [i for i, row in enumerate(rows) if not row.is_tie]
                metrics = dict(step=step, epoch=epoch + 1, batch_pairs=len(rows), ties=len(rows) - len(decisive),
                               loss=loss.item(), margin=margins.detach()[decisive].mean().item() if decisive else None,
                               grad_norm=grad.item())
                metrics.update({key: value.item() for key, value in components.items()})
                elapsed = perf_counter() - started + wait_seconds
                pairs_per_second = len(rows) / elapsed
                diagnostics = dict(train_pairs_per_second=pairs_per_second, pair_read_seconds=read_seconds,
                                   training_pairs=epoch * len(training) + min((batch + 1) * args.batch_size, len(training)))
                diagnostics.update(stage_info, pair_wait_seconds=wait_seconds)
                diagnostics["prepare_host_seconds"] = prepare_seconds
                if score_events:
                    diagnostics["score_stream_seconds"] = score_events[0].elapsed_time(score_events[1]) / 1000
                if training_seconds is not None:
                    training_seconds += elapsed
                    diagnostics["mean_train_pairs_per_second"] = diagnostics["training_pairs"] / training_seconds
                if device.type == "cuda":
                    diagnostics["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                epoch_end = batch + 1 == per_epoch
                evaluation = validation if epoch_end or (step == stop and validation_limit is not None) else (
                    early_validation if step == probe_step else [])
                if evaluation:
                    val_start = perf_counter()
                    metrics["validation"] = validate(evaluation, lambda batch_rows: score_loaded(read_rows(batch_rows)[0]),
                                                     args.beta, args.batch_size, flow_reg_weight, dpo_weight)
                    diagnostics["validation_seconds"] = perf_counter() - val_start
                if step % save_every == 0 or step == stop or epoch_end:
                    persist(metrics)
                record = dict(metrics, **diagnostics)
                print(json.dumps(record), flush=True)
                if step > last_logged_step:
                    report_step(record)
                if step == stop:
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="verify the manifest and every referenced episode")
    check.add_argument("root", type=Path)
    fit = commands.add_parser("train", help="train or resume the output head on a JT run")
    for field in ("root", "checkpoint", "output"):
        fit.add_argument(field, type=Path)
    fit.add_argument("--epochs", type=int, default=1)
    fit.add_argument("--stage-dir", type=Path, help="existing worker-local scratch directory for temporary episode copies")
    fit.add_argument("--batch-size", type=int, default=4)
    fit.add_argument("--chunks", type=int, default=1, help="fixed action windows per trajectory per pair")
    fit.add_argument("--lr", type=float, default=1e-3)
    fit.add_argument("--window-plan", type=Path, help="fixed starts for decisive training rows only")
    fit.add_argument("--optimizer", choices=("sgd", "adam"), default="sgd")
    fit.add_argument("--beta", type=float, default=0.1)
    fit.add_argument("--dpo-weight", type=float, default=1.0, help="set to zero for winner-only BC")
    fit.add_argument("--flow-reg-weight", type=float, default=0.0,
                     help="weight on mean winner flow MSE over decisive pairs (default: 0)")
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    fit.add_argument("--run-name", help="MLflow run name")
    fit.add_argument("--purpose", default="training", help="MLflow purpose tag")
    fit.add_argument("--compare-to", help="primary comparison run name or ID")
    fit.add_argument("--description", help="question being tested")
    fit.add_argument("--resume", action="store_true")
    for command in (check, fit):
        command.add_argument("--manifest", type=Path, help="path to pairs.jsonl relative to the run root, or absolute")
    fit.add_argument("--stop-after", type=int, help="stop at this total optimizer step")
    fit.add_argument("--early-validation-step", type=int, help="also evaluate up to 128 seeded validation pairs at this step")
    fit.add_argument("--validation-pairs", type=int, help="evaluate a fixed seeded subset at epoch end or early stop (0 disables validation)")
    fit.add_argument("--save-every", type=int, default=1, help="optimizer steps between resume checkpoints")
    args = parser.parse_args()
    if args.command == "check":
        check_dataset(args.root, args.manifest)
    else:
        train(args)
