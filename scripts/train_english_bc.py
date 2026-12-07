#!/usr/bin/env python3
"""Train the Arm A English student from the frozen design and teacher cache."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def validate_checkpoint(trainer, checkpoint, milestone):
    """Score EMA and milestone raw weights on cached held-out observations."""
    from distillation.data import put, read
    from distillation.overnight.training import restore_rng, rng_state
    from distillation.overnight.validate import evaluate

    receipt = read(checkpoint / "receipt.json")
    identity = {
        "checkpoint_sha256": receipt["native"],
        "resume_sha256": receipt["resume"],
        "design": trainer.identity["design"],
    }
    folder = trainer.folder / "validation"
    folder.mkdir(exist_ok=True)
    state = rng_state()
    was_training = trainer.model.training
    try:
        modes = ["ema", "raw"] if milestone and trainer.step else ["ema"]
        for mode in modes:
            output = folder / f"{checkpoint.name}-{mode}.json"
            if output.exists():
                saved = read(output)
                if any(saved.get(k) != v for k, v in identity.items()):
                    raise ValueError(f"Validation belongs to a different checkpoint: {output}")
                continue
            if mode == "ema":
                trainer.use_ema()
            try:
                working = output.with_suffix(".working")
                evaluate(trainer.model, trainer.pre, trainer.data, trainer.budget,
                         working, trainer.step, mode)
                put(output, {**read(working), **identity})
                working.unlink()
            finally:
                if mode == "ema":
                    trainer.use_ema()
    finally:
        trainer.model.train(was_training)
        restore_rng(state)


def main():
    """Check the replay inputs, then train or resume the English student."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=12600)
    p.add_argument("--save-every", type=int, default=128)
    p.add_argument("--resume", type=Path)
    p.add_argument("--microbatch", type=int, choices=[1, 2, 4, 8, 16], default=4)
    p.add_argument("--verify-init", action="store_true",
                   help="Replay the archived L40S initialization and prompt-token check (requires raw demos).")
    a = p.parse_args()
    if a.steps < 1 or a.save_every < 1:
        p.error("steps and save-every must be positive")
    if a.resume and a.verify_init:
        p.error("--verify-init applies to a fresh run at step zero")
    required = ["design.json", "cache.json", "budget.json"]
    if a.verify_init:
        required.extend(["parity.json", "parity.npy"])
    for name in required:
        if not (a.cache_root / name).is_file():
            p.error(f"Missing frozen cache input: {a.cache_root / name}")
    if not (a.checkpoint / "fpl_policy.json").is_file():
        p.error("Missing native FPL checkpoint")
    design = json.loads((a.cache_root / "design.json").read_text())
    if a.steps > design["updates"]:
        p.error("Requested steps exceed the frozen design budget")
    if a.output.exists() and any(a.output.iterdir()):
        if not a.resume:
            p.error("Output is not empty; use a new output or --resume")
        latest = a.output / "latest.json"
        if not latest.is_file() or a.resume.resolve() != (
            a.output / "checkpoints" / f"step-{json.loads(latest.read_text())['step']:06d}"
        ).resolve():
            p.error("To resume in an existing output, use its latest checkpoint. Use a fresh output to fork.")
    os.environ["FPL_CHECKPOINT"] = str(a.checkpoint.resolve())
    os.environ["DISTILL_MICRO"] = str(a.microbatch)
    sys.path[:0] = [str(ROOT), str(ROOT / "vla_dpo")]
    from distillation.overnight.cache import Store
    from distillation.overnight.training import Training, event
    from tqdm import tqdm

    a.output.mkdir(parents=True, exist_ok=True)
    trainer = Training(a.cache_root, a.output, "A", Store(a.cache_root))
    if a.resume:
        trainer.resume(a.resume)
        if a.steps < trainer.step:
            p.error("--steps precedes the resumed step")
    elif a.verify_init:
        trainer.verify_init()

    def milestone():
        return trainer.step in (32, 64, 128) or trainer.step % trainer.epsteps == 0

    validate_checkpoint(trainer, trainer.save(), milestone())
    progress = tqdm(range(trainer.step, a.steps), desc="English BC")
    for _ in progress:
        record = trainer.update()
        if trainer.step % 50 == 0:
            event(a.output, "training", trainer.step, **record)
            progress.set_postfix(loss=f"{record['bc_loss']:.4f}")
        if milestone() or trainer.step % a.save_every == 0 or trainer.step == a.steps:
            validate_checkpoint(trainer, trainer.save(), milestone())


if __name__ == "__main__":
    main()
