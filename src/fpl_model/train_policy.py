# Train the FPL policy (pi0.5 + LoRA, score-dictionary prompts) with the HF Trainer and Hydra.
# Run from the repo root: python -m src.fpl_model.train_policy [--config-name NAME] [hydra overrides]
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
from pathlib import Path

import hydra
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from safetensors.torch import load_file, save_file
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Subset
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from src.fpl_model.database import BUILD_INFO_FILE, SCORES_FILE, TRAIN_STATS_FILE
from src.fpl_model.policy import TRAINABLE_WEIGHTS_FILE, FplPolicy, PolicySettings, load_policy, make_preprocessor
from src.fpl_model.policy_data import PolicyCollator, PromptedDatabase
from src.fpl_model.versioning import REPO_ROOT, code_version
from src.run_utils import TeeStream, choose_version, format_number, write_json

PRECISIONS = ("fp32", "bf16")
WANDB_MODES = ("online", "offline", "disabled")
EMA_WEIGHTS_FILE = "ema_weights.safetensors"
# Written into the run folder (by the watchdog, with the reason) to end training early; the run then saves a
# checkpoint and finishes as usual (final EMA evaluation, saved policy, reload check).
EARLY_STOP_FILE = "early_stop"


class EarlyStopFileCallback(TrainerCallback):
    """Stops training after the step on which <run_dir>/early_stop appears."""

    def __init__(self, run_dir: Path):
        self.stop_file = run_dir / EARLY_STOP_FILE
        self.reason = None

    def on_step_end(self, args, state, control, **kwargs):
        if self.reason is None and self.stop_file.exists():
            self.reason = self.stop_file.read_text().strip()
            print(f"[train] early stop at step {state.global_step}: {self.reason}", flush=True)
            control.should_training_stop = True
            control.should_save = True


def openpi_learning_rate(step: int, peak: float, warmup_steps: int, decay_steps: int, end: float) -> float:
    """openpi's CosineDecaySchedule (optax warmup_cosine_decay_schedule): linear warmup from peak / (warmup + 1) to
    peak, cosine decay to end at decay_steps, then constant."""
    if step < warmup_steps:
        start = peak / (warmup_steps + 1)
        return start + (peak - start) * step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
    return end + (peak - end) * 0.5 * (1 + math.cos(math.pi * progress))


class EmaCallback(TrainerCallback):
    """EMA of the trained weights after every optimizer step (openpi ema_decay), saved with each checkpoint."""

    def __init__(self, model: FplPolicy, decay: float):
        self.decay = decay
        self.weights = {name: parameter.detach().clone().float() for name, parameter in model.trainable_parameters().items()}
        self.model = model

    @torch.no_grad()
    def on_step_end(self, args, state, control, **kwargs):
        for name, parameter in self.model.trainable_parameters().items():
            self.weights[name].lerp_(parameter.detach().float(), 1 - self.decay)

    def on_save(self, args, state, control, **kwargs):
        checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        save_file({name: value.cpu().contiguous() for name, value in self.weights.items()}, str(checkpoint_dir / EMA_WEIGHTS_FILE))

    def load(self, checkpoint_dir: Path) -> None:
        loaded = load_file(str(checkpoint_dir / EMA_WEIGHTS_FILE))
        if set(loaded) != set(self.weights):
            raise ValueError(f"EMA weights in {checkpoint_dir} do not match the trainable parameters")
        for name, value in loaded.items():
            self.weights[name].copy_(value)


class PolicyTrainer(Trainer):
    """HF Trainer with openpi's learning-rate schedule and checkpoints holding only the trained weights."""

    def __init__(self, *args, schedule: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self.schedule = schedule

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        if self.lr_scheduler is None:
            peak = self.args.learning_rate
            self.lr_scheduler = LambdaLR(
                optimizer or self.optimizer,
                lambda step: openpi_learning_rate(step, peak, **self.schedule) / peak,
            )
        return self.lr_scheduler

    def evaluate(self, *args, **kwargs):
        """Evaluate with the same noise and flow times every time, so losses compare across checkpoints and runs."""
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.args.seed)
            return super().evaluate(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        return (outputs["loss"], outputs) if return_outputs else outputs["loss"]

    def _save(self, output_dir: str | None = None, state_dict=None):
        output_dir = Path(output_dir or self.args.output_dir)
        self.model.save_trainable(output_dir)
        torch.save(self.args, output_dir / "training_args.bin")

    def _load_from_checkpoint(self, resume_from_checkpoint: str, model=None):
        self.model.load_trainable(load_file(str(Path(resume_from_checkpoint) / TRAINABLE_WEIGHTS_FILE)))


def resolve_steps(cfg: DictConfig, num_train_frames: int) -> tuple[int, int]:
    """(max_steps, decay_steps): max_steps from num_epochs unless set; the cosine decay ends at the last step
    unless decay_steps is set."""
    training = cfg.training
    batch_size = int(training.per_device_train_batch_size) * int(training.gradient_accumulation_steps)
    max_steps = training.max_steps
    if max_steps is None:
        max_steps = math.ceil(float(training.num_epochs) * num_train_frames / batch_size)
    decay_steps = int(training.decay_steps) if training.decay_steps is not None else int(max_steps)
    if int(training.warmup_steps) >= decay_steps:
        raise ValueError(f"warmup_steps {training.warmup_steps} must be below decay_steps {decay_steps}")
    return int(max_steps), decay_steps


def base_run_name(cfg: DictConfig, database_dir: Path, num_train_episodes: int, max_steps: int) -> str:
    """Run name from the key settings, without version and timestamp."""
    model, training = cfg.model, cfg.training
    dropout_tag = f"_axdrop{format_number(cfg.data.axis_dropout)}" if cfg.data.axis_dropout > 0 else ""
    return (
        f"pi05_fpl_{database_dir.name.split('_img')[0]}_lora{model.vlm_lora_rank}-{model.expert_lora_rank}"
        f"_H{model.chunk_size}_bs{training.per_device_train_batch_size * training.gradient_accumulation_steps}"
        f"_lr{format_number(training.learning_rate)}_steps{max_steps}_{cfg.precision}{dropout_tag}"
        f"_train{num_train_episodes}"
    )


def build_training_args(cfg: DictConfig, run_dir: Path, run_name: str, report_to: str, max_steps: int) -> TrainingArguments:
    if cfg.precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {cfg.precision!r}")
    training = cfg.training
    return TrainingArguments(
        output_dir=str(run_dir),
        run_name=run_name,
        max_steps=max_steps,
        per_device_train_batch_size=int(training.per_device_train_batch_size),
        per_device_eval_batch_size=int(training.per_device_eval_batch_size),
        gradient_accumulation_steps=int(training.gradient_accumulation_steps),
        # openpi AdamW; the schedule comes from PolicyTrainer.create_scheduler.
        learning_rate=float(training.learning_rate),
        adam_beta1=float(training.adam_beta1),
        adam_beta2=float(training.adam_beta2),
        adam_epsilon=float(training.adam_epsilon),
        weight_decay=float(training.weight_decay),
        max_grad_norm=float(training.max_grad_norm),
        optim="adamw_torch",
        eval_strategy="steps",
        eval_steps=int(training.eval_steps),
        save_strategy="steps",
        save_steps=int(training.save_steps),
        save_total_limit=training.save_total_limit,
        logging_strategy="steps",
        logging_steps=int(training.logging_steps),
        # The loss needs the action chunk; naming it a label makes evaluation compute the loss.
        label_names=["action"],
        prediction_loss_only=True,
        remove_unused_columns=False,
        seed=int(training.seed),
        data_seed=int(training.seed),
        dataloader_num_workers=int(training.dataloader_num_workers),
        dataloader_persistent_workers=int(training.dataloader_num_workers) > 0,
        bf16=cfg.precision == "bf16",
        report_to=report_to,
        save_safetensors=True,
        # Plain log lines instead of progress bars, so train.log stays readable.
        disable_tqdm=True,
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


@hydra.main(version_base=None, config_path="configs", config_name="train_policy")
def main(cfg: DictConfig) -> None:
    load_dotenv(REPO_ROOT / ".env")
    torch.set_num_threads(int(cfg.training.num_threads))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda requested but CUDA is not available")
    database_dir = Path(cfg.data.database_dir)
    settings = PolicySettings(**OmegaConf.to_container(cfg.model, resolve=True))

    # W&B
    wandb_mode = str(cfg.wandb.mode)
    if wandb_mode not in WANDB_MODES:
        raise ValueError(f"wandb.mode must be one of {WANDB_MODES}, got {wandb_mode!r}")
    report_to = "none" if wandb_mode == "disabled" else "wandb"
    os.environ["WANDB_MODE"] = wandb_mode
    os.environ["WANDB_PROJECT"] = str(cfg.wandb.project)
    os.environ["WANDB_LOG_MODEL"] = "false"
    if cfg.wandb.run_id is not None:
        os.environ["WANDB_RUN_ID"] = str(cfg.wandb.run_id)
        os.environ["WANDB_RESUME"] = "must"

    # Data
    def split_dataset(split: str) -> PromptedDatabase:
        return PromptedDatabase(database_dir, split, settings.chunk_size, int(cfg.data.decimal_places),
                                float(cfg.data.axis_dropout) if split == "train" else 0.0)

    train_dataset = split_dataset("train")
    eval_full = split_dataset(str(cfg.data.eval_split))
    # A fixed random subset of evaluation frames keeps each evaluation short.
    eval_generator = torch.Generator().manual_seed(int(cfg.training.seed))
    eval_indices = torch.randperm(len(eval_full), generator=eval_generator)[: int(cfg.data.max_eval_frames)].tolist()
    eval_dataset = Subset(eval_full, eval_indices)

    # Run folder: <key settings>_v<version>_<timestamp>; a relaunch with the same launch_id resumes it.
    output_root = Path(cfg.output.root)
    max_steps, decay_steps = resolve_steps(cfg, len(train_dataset))
    base_name = base_run_name(cfg, database_dir, len(train_dataset.z_scores), max_steps)
    launch_id = str(cfg.output.launch_id) if cfg.output.launch_id is not None else None
    version, timestamp = choose_version(output_root, base_name, launch_id)
    run_name = f"{base_name}_v{version}_{timestamp}"
    run_dir = output_root / run_name
    args = build_training_args(cfg, run_dir, run_name, report_to, max_steps)
    os.environ["WANDB_DIR"] = str(run_dir)
    resume_checkpoint = get_last_checkpoint(str(run_dir)) if run_dir.is_dir() else None

    # Everything printed from here on also goes to <run_dir>/train.log.
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = (run_dir / "train.log").open("a")
    sys.stdout = TeeStream(sys.stdout, log_file)
    sys.stderr = TeeStream(sys.stderr, log_file)
    print(f"[run] {run_name}\n[run] output dir: {run_dir}")
    print(f"[run] resuming from {resume_checkpoint}" if resume_checkpoint else "[run] new run")
    print(f"[data] {database_dir}: train {len(train_dataset)} frames ({len(train_dataset.z_scores)} episodes), "
          f"eval {len(eval_dataset)} of {len(eval_full)} {cfg.data.eval_split} frames")
    print(f"[train] {max_steps} steps ({max_steps * args.per_device_train_batch_size * args.gradient_accumulation_steps / len(train_dataset):.2f} "
          f"passes over the training frames), cosine decay to step {decay_steps}")

    # Model
    # Trainer seeds its own loop after the model has been constructed.
    set_seed(int(cfg.training.seed))
    model = FplPolicy(settings, image_size=int(cfg.data.image_size), device=str(cfg.device))
    parameter_counts = model.parameter_counts()
    print(f"[model] parameters: {parameter_counts}")
    collator = PolicyCollator(make_preprocessor(model, database_dir / TRAIN_STATS_FILE))
    print(f"[data] example prompt: {train_dataset[0]['task']!r}")

    # Reproducibility: resolved config, code, data, base-checkpoint and tokenizer versions.
    if resume_checkpoint is None:
        OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
        build_info = read_json(database_dir / BUILD_INFO_FILE)
        write_json(run_dir / "run_info.json", {
            "run_name": run_name,
            "version": version,
            "timestamp": timestamp,
            "parameter_counts": parameter_counts,
            "num_frames": {"train": len(train_dataset), "eval": len(eval_dataset)},
            "database": {"dir": str(database_dir), "database_version": build_info["database_version"],
                         "data_version": build_info["data_version"], "code_version": build_info["code_version"]},
            "base_checkpoint": read_json(Path(settings.base_checkpoint) / "source.json"),
            "tokenizer": read_json(Path(settings.tokenizer_dir) / "source.json"),
            "code_version": code_version(),
            "command": sys.argv,
        })

    ema = EmaCallback(model, float(cfg.training.ema_decay))
    early_stop = EarlyStopFileCallback(run_dir)
    if resume_checkpoint is not None:
        ema.load(Path(resume_checkpoint))
    trainer = PolicyTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=[ema, early_stop],
        schedule={"warmup_steps": int(cfg.training.warmup_steps), "decay_steps": decay_steps,
                  "end": float(cfg.training.decay_lr)},
    )
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    if torch.cuda.is_available():
        print(f"[train] peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    # Final policy: EMA weights (as openpi uses for inference), evaluated and saved as trained weights.
    model.load_trainable({name: ema.weights[name].to(parameter.dtype)
                          for name, parameter in model.trainable_parameters().items()})
    final_metrics = trainer.evaluate(metric_key_prefix="final_ema_eval")
    print(f"[eval] final (EMA weights): {final_metrics}")
    final_dir = run_dir / "final"
    scores = read_json(database_dir / SCORES_FILE)
    model.save_policy(final_dir, database_dir / TRAIN_STATS_FILE, policy_info={
        "run_name": run_name,
        "database_dir": str(database_dir),
        "axes": scores["axes"],
        "z_mean": scores["z_mean"],
        "z_std": scores["z_std"],
        "decimal_places": int(cfg.data.decimal_places),
        "final_eval": final_metrics,
        "early_stop": early_stop.reason,
    })

    # The saved policy, rebuilt from the base checkpoint, must reproduce the final evaluation (same noise).
    del trainer.model, model
    torch.cuda.empty_cache()
    reloaded, _ = load_policy(final_dir, device=str(cfg.device))
    reloaded_loss = verification_loss(reloaded, eval_dataset, collator, args, int(cfg.training.seed))
    final_loss = final_metrics["final_ema_eval_loss"]
    print(f"[check] reloaded policy eval loss {reloaded_loss:.6f} vs final {final_loss:.6f}")
    if not math.isclose(reloaded_loss, final_loss, rel_tol=1e-3):
        raise RuntimeError(f"the saved policy does not reproduce the final evaluation: {reloaded_loss} vs {final_loss}")
    print(f"[done] policy in {final_dir}")


def verification_loss(policy: FplPolicy, eval_dataset, collator, args: TrainingArguments, seed: int) -> float:
    """Evaluation loss of a policy with the trainer's evaluation settings and fixed noise."""
    # No W&B for this check: a second trainer would start a new W&B run.
    check_args = dataclasses.replace(args, report_to="none")
    trainer = PolicyTrainer(model=policy, args=check_args, eval_dataset=eval_dataset, data_collator=collator,
                            schedule={"warmup_steps": 1, "decay_steps": 2, "end": 0.0})
    return float(trainer.evaluate(metric_key_prefix="reloaded_eval")["reloaded_eval_loss"])


if __name__ == "__main__":
    main()
