# Train the multi-axis preference reward model (FPL StateRewardModel + Bradley-Terry) with the HF Trainer and Hydra.
# Run from the repo root: python3 -m src.reward_model.train_reward_model [--config-name NAME] [hydra overrides]
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Allow running the file directly (e.g. under the deepspeed launcher).
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import Trainer, TrainingArguments, set_seed  # noqa: E402
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402

from src.reward_model.data import (  # noqa: E402
    PairCollator,
    PreferenceData,
    TrajectoryDataset,
    build_datasets,
    collate_trajectories,
    read_text,
)
from src.reward_model.reward_model import PreferenceRewardModel, minmax_normalize, preference_accuracy  # noqa: E402
from src.reward_model.versioning import code_version, sha256_bytes  # noqa: E402
from src.run_utils import (  # noqa: E402
    TeeStream,
    broadcast_from_rank_zero,
    choose_version,
    format_number,
    strip_launcher_args,
    write_json,
)

PRECISIONS = ("fp32", "fp16", "bf16")
DEVICES = ("auto", "cpu", "cuda")
WANDB_MODES = ("online", "offline", "disabled")


def repo_path(path: str | os.PathLike) -> Path:
    """Resolve a config path relative to the repo root."""
    path = Path(os.path.expanduser(str(path)))
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def resolve_data_root(data_root: str) -> str:
    """hf:// roots stay as they are; local roots are resolved relative to the repo root."""
    return data_root if data_root.startswith("hf://") else str(repo_path(data_root))


def data_version(data: PreferenceData) -> dict:
    """Hashes of the pair export and the trajectory manifest, plus the export's source dataset revision."""
    export_dir = data.pairs_file.rsplit("/", 1)[0]
    thresholds = json.loads(read_text(f"{data.data_root}/{export_dir}/thresholds.json"))
    return {
        "data_root": data.data_root,
        "pairs_file": data.pairs_file,
        "pairs_sha256": sha256_bytes(read_text(f"{data.data_root}/{data.pairs_file}").encode()),
        "manifest_sha256": sha256_bytes(read_text(f"{data.data_root}/generation/trajectories.jsonl").encode()),
        "export_dataset_root": thresholds["dataset_root"],
        "export_source_hash": thresholds["source_hash"],
    }


def base_run_name(cfg: DictConfig, dataset: str, obs_dim: int, max_seq_len: int, num_trajectories: int) -> str:
    """Run name from the key settings, without version and timestamp."""
    training = cfg.training
    stride_tag = f"_S{cfg.data.stride}" if int(cfg.data.stride) != 1 else ""
    deepspeed_tag = f"_ds-{Path(str(cfg.deepspeed)).stem}" if cfg.deepspeed else ""
    steps_tag = f"_steps{training.max_steps}" if int(training.max_steps) > 0 else ""
    return (
        f"{dataset}_{cfg.data.obs_key}_D{obs_dim}_L{cfg.model.num_layers}_E{cfg.model.embed_dim}"
        f"_T{max_seq_len}{stride_tag}_lr{format_number(training.learning_rate)}"
        f"_ep{format_number(training.num_train_epochs)}{steps_tag}_{cfg.precision}{deepspeed_tag}_num_{num_trajectories}"
    )


def make_compute_metrics(axes):
    def compute_metrics(eval_prediction):
        rewards_a, rewards_b = eval_prediction.predictions
        return preference_accuracy(rewards_a, rewards_b, eval_prediction.label_ids, axes)

    return compute_metrics


def build_training_args(cfg: DictConfig, run_dir: Path, run_name: str, report_to: str) -> TrainingArguments:
    """TrainingArguments from the config; eval and save every epoch, best model by eval_loss."""
    if cfg.precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {cfg.precision!r}")
    if cfg.device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {cfg.device!r}")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda requested but CUDA is not available")
    training = cfg.training
    return TrainingArguments(
        output_dir=str(run_dir),
        run_name=run_name,
        num_train_epochs=float(training.num_train_epochs),
        max_steps=int(training.max_steps),
        per_device_train_batch_size=int(training.per_device_train_batch_size),
        per_device_eval_batch_size=int(training.per_device_eval_batch_size),
        gradient_accumulation_steps=int(training.gradient_accumulation_steps),
        learning_rate=float(training.learning_rate),
        weight_decay=float(training.weight_decay),
        optim=str(training.optim),
        lr_scheduler_type=str(training.lr_scheduler_type),
        max_grad_norm=float(training.max_grad_norm),
        eval_strategy=str(training.eval_strategy),
        save_strategy=str(training.eval_strategy),
        eval_steps=training.eval_steps,
        save_steps=training.eval_steps,
        logging_strategy="steps",
        logging_steps=int(training.logging_steps),
        save_total_limit=int(training.save_total_limit),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=int(training.seed),
        data_seed=int(training.seed),
        dataloader_num_workers=int(training.dataloader_num_workers),
        remove_unused_columns=False,
        label_names=["labels"],
        report_to=report_to,
        fp16=cfg.precision == "fp16",
        bf16=cfg.precision == "bf16",
        use_cpu=cfg.device == "cpu",
        torch_compile=bool(training.torch_compile),
        save_safetensors=True,
        # Plain log lines instead of progress bars, so train.log stays readable.
        disable_tqdm=True,
        deepspeed=str(repo_path(cfg.deepspeed)) if cfg.deepspeed else None,
    )


@torch.no_grad()
def score_trajectories(model: PreferenceRewardModel, data: PreferenceData, max_seq_len: int, stride: int,
                       batch_size: int):
    """Score every trajectory (FPL's score_episodes); returns (episode_ids, (N, K) raw scores)."""
    model.eval()
    parameter = next(model.parameters())
    loader = DataLoader(TrajectoryDataset(data, max_seq_len, stride), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_trajectories)
    episode_ids, scores = [], []
    for batch in loader:
        states = batch["states"].to(device=parameter.device, dtype=parameter.dtype)
        padding_mask = batch["padding_mask"].to(parameter.device)
        scores.append(model.score(states, padding_mask).float().cpu().numpy())
        episode_ids.extend(batch["episode_id"])
    return episode_ids, np.concatenate(scores, axis=0)


@hydra.main(config_path="configs", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    load_dotenv(REPO_ROOT / ".env")
    torch.set_num_threads(int(cfg.training.num_threads))

    # Data
    data_root = resolve_data_root(str(cfg.data.data_root))
    start_ids = list(cfg.data.start_ids) if cfg.data.start_ids is not None else None
    data, datasets, max_seq_len = build_datasets(
        data_root,
        pairs_file=str(cfg.data.pairs_file),
        obs_key=str(cfg.data.obs_key),
        start_ids=start_ids,
        max_seq_len=cfg.data.max_seq_len,
        stride=int(cfg.data.stride),
        seed=int(cfg.training.seed),
        num_read_threads=int(cfg.data.num_read_threads),
        cache_dir=cfg.data.cache_dir,
    )
    dataset = data_root.rstrip("/").rsplit("/", 1)[-1]

    # W&B
    wandb_mode = str(cfg.wandb.mode)
    if wandb_mode not in WANDB_MODES:
        raise ValueError(f"wandb.mode must be one of {WANDB_MODES}, got {wandb_mode!r}")
    report_to = "none" if wandb_mode == "disabled" else "wandb"
    os.environ["WANDB_MODE"] = wandb_mode
    os.environ["WANDB_PROJECT"] = str(cfg.wandb.project)
    os.environ["WANDB_LOG_MODEL"] = "false"

    # Run folder: <key settings>_v<version>_<timestamp>; rank 0 decides, after TrainingArguments set up distributed.
    output_root = repo_path(cfg.output.root)
    base_name = base_run_name(cfg, dataset, data.obs_dim, max_seq_len, data.num_trajectories)
    args = build_training_args(cfg, output_root / base_name, base_name, report_to)
    launch_id = str(cfg.output.launch_id) if cfg.output.launch_id is not None else None
    version, timestamp = broadcast_from_rank_zero(choose_version(output_root, base_name, launch_id))
    run_name = f"{base_name}_v{version}_{timestamp}"
    run_dir = output_root / run_name
    args.output_dir, args.run_name = str(run_dir), run_name
    os.environ["WANDB_DIR"] = str(run_dir)
    is_main_process = args.process_index == 0
    # A retried launch (same launch_id) continues from its latest checkpoint.
    resume_checkpoint = get_last_checkpoint(str(run_dir)) if run_dir.is_dir() else None

    # Everything printed from here on also goes to <run_dir>/train.log.
    if is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        log_file = (run_dir / "train.log").open("a")
        sys.stdout = TeeStream(sys.stdout, log_file)
        sys.stderr = TeeStream(sys.stderr, log_file)

    length_stats = data.length_stats()
    split_sizes = {split: len(split_dataset) for split, split_dataset in datasets.items()}
    print(f"[run] {run_name}\n[run] output dir: {run_dir}")
    print(f"[run] resuming from {resume_checkpoint}" if resume_checkpoint else "[run] new run")
    print(f"[data] {data_root}/{cfg.data.pairs_file}")
    print(f"[data] axes={data.axes} obs_key={cfg.data.obs_key} obs_dim={data.obs_dim} "
          f"trajectories={data.num_trajectories} pairs={split_sizes}")
    print(f"[data] length stats={length_stats} -> max_seq_len={max_seq_len} (stride={cfg.data.stride})")

    # Reproducibility: resolved config, code and data versions, splits, model config.
    resolved_config = OmegaConf.to_container(cfg, resolve=True)
    run_info = {
        "run_name": run_name,
        "version": version,
        "timestamp": timestamp,
        "dataset": dataset,
        "axes": data.axes,
        "obs_key": cfg.data.obs_key,
        "obs_dim": data.obs_dim,
        "start_ids": start_ids,
        "num_trajectories": data.num_trajectories,
        "num_pairs": split_sizes,
        "length_stats": length_stats,
        "max_seq_len": max_seq_len,
        "stride": int(cfg.data.stride),
        "code_version": code_version(),
        "data_version": data_version(data),
        "command": sys.argv,
    }
    if is_main_process and resume_checkpoint is None:
        OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
        write_json(run_dir / "run_info.json", run_info)
        write_json(run_dir / "model_config.json", {"obs_dim": data.obs_dim, "axes": data.axes,
                                                   "max_seq_len": max_seq_len, "stride": int(cfg.data.stride),
                                                   **OmegaConf.to_container(cfg.model, resolve=True)})
        write_json(run_dir / "splits.json", {
            split: [data.pairs[index]["pair_id"] for index in split_dataset.pair_indices]
            for split, split_dataset in datasets.items()
        })
        if cfg.deepspeed:
            shutil.copyfile(repo_path(cfg.deepspeed), run_dir / "deepspeed_config.json")

    if report_to == "wandb" and is_main_process:
        import wandb

        # The W&B run id is tied to the run folder, so a resumed launch continues the same W&B run.
        wandb.init(project=str(cfg.wandb.project), name=run_name, id=sha256_bytes(run_name.encode())[:16],
                   resume="allow", mode=wandb_mode, dir=str(run_dir),
                   config={"hydra": resolved_config, "run_info": run_info})

    # Model and training
    # Trainer seeds its own loop after the model has been constructed.
    set_seed(int(cfg.training.seed))
    model = PreferenceRewardModel(obs_dim=data.obs_dim, axes=data.axes, **OmegaConf.to_container(cfg.model))
    print(f"[model] PreferenceRewardModel: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"K={len(data.axes)}")
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=PairCollator(),
        compute_metrics=make_compute_metrics(data.axes),
    )
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    final_metrics = {"validation": trainer.evaluate()}
    if "test" in datasets:
        final_metrics["test"] = trainer.evaluate(datasets["test"], metric_key_prefix="test")
    print(f"[eval] final (best model): {final_metrics}")
    print(f"[train] best checkpoint: {trainer.state.best_model_checkpoint}")
    trainer.save_model(str(run_dir))

    # Score all trajectories and min-max rescale per axis to [-1, 1] (FPL).
    if trainer.is_world_process_zero():
        episode_ids, raw_scores = score_trajectories(trainer.model, data, max_seq_len, int(cfg.data.stride),
                                                     int(cfg.training.per_device_eval_batch_size))
        normalized_scores, score_min, score_max = minmax_normalize(raw_scores)
        write_json(run_dir / "scores.json", {
            "reward_names": data.axes,
            "episode_ids": episode_ids,
            "splits": [data.trajectories[episode_id]["split"] for episode_id in episode_ids],
            "score_min": score_min.tolist(),
            "score_max": score_max.tolist(),
            "scores_raw": raw_scores.tolist(),
            "scores_normalized": normalized_scores.tolist(),
            "final_eval": final_metrics,
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
        })
        print(f"[score] wrote {run_dir / 'scores.json'}")
        for axis_index, axis in enumerate(data.axes):
            print(f"[score] {axis}: raw min={score_min[axis_index]:.4f} max={score_max[axis_index]:.4f}")

        if report_to == "wandb":
            import wandb

            columns = ["episode_id", "split"] + [f"{axis}_raw" for axis in data.axes] + [f"{axis}_norm" for axis in data.axes]
            rows = [[episode_id, data.trajectories[episode_id]["split"], *map(float, raw), *map(float, normalized)]
                    for episode_id, raw, normalized in zip(episode_ids, raw_scores, normalized_scores)]
            wandb.log({"scoring/scores": wandb.Table(columns=columns, data=rows)})
            wandb.finish()
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    strip_launcher_args()
    main()
