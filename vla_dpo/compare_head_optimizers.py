"""Compare lower-rate Adam and AdamW on the controlled carry-speed reversal."""

import argparse
from copy import deepcopy
import gc
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import torch

from dpo import apply_dpo_update
from experiment_tracking import EXPERIMENT, git_revision, run_note, source_digest
from speed_reversal import (
    BETA, EVAL_SEEDS, FIT_SEED, HORIZON, PROMPTS, cache_draw, load_bundle,
    load_windows, prepare_prompts, score,
)

UPDATES = 2048
LR = 0.0001


@torch.no_grad()
def collect_draws(root, checkpoint):
    windows, selection = load_windows(root)
    config, bundle = load_bundle(checkpoint, torch.device("cpu"))
    assert config.model.action_horizon == HORIZON
    model = bundle._model.eval().requires_grad_(False)
    projection = deepcopy(model.action_out_proj)
    inputs = prepare_prompts(windows, bundle)
    fit_draw = cache_draw(model, projection, inputs, FIT_SEED, fixed_time=.5)
    fresh_draws = []
    for seed in EVAL_SEEDS:
        fresh_draws.append(cache_draw(model, projection, inputs, seed))
        print(f"Prepared fresh draw {seed}", flush=True)
    return projection, selection, fit_draw, fresh_draws


@torch.no_grad()
def evaluate(head, draws, *, beta=BETA):
    rows = []
    for draw in draws:
        loss, margins, mse = score(head, draw, beta=beta)
        rows.append(dict(flow_time=draw[3], loss=loss.item(), quick_margin=margins[0].item(),
                         slow_margin=margins[1].item(), chosen_mse=mse[::2].mean().item(),
                         rejected_mse=mse[1::2].mean().item(),
                         reference_chosen_mse=draw[2][::2].mean().item(),
                         reference_rejected_mse=draw[2][1::2].mean().item(),
                         mse_by_prompt_and_side=mse.tolist()))
    return rows


def fresh_metrics(rows):
    metrics = {f"fresh_{key}": float(np.mean([row[key] for row in rows]))
               for key in ("loss", "quick_margin", "slow_margin", "chosen_mse", "rejected_mse",
                           "reference_chosen_mse", "reference_rejected_mse")}
    joint = sum(r["quick_margin"] > 0 and r["slow_margin"] > 0 for r in rows)
    metrics.update(fresh_joint_positive=joint, fresh_joint_accuracy=joint / len(rows))
    return metrics


def run_comparison(root, checkpoint, projection, selection, fit, fresh):
    mlflow.set_experiment(EXPERIMENT)
    adam_result = None
    for optimizer_class, decay in ((torch.optim.Adam, 0), (torch.optim.AdamW, .01), (torch.optim.AdamW, .1)):
        name = optimizer_class.__name__
        label = f"Carry speed · {name} 0.0001 · decay {decay:g}"
        if name == "Adam":
            question = ("When we ask for a faster or slower carry, can Adam learn both instructions "
                        "with a smaller learning rate and still predict the recorded motion accurately?")
            comparison = "Controlled speed reversal · phase-matched carry, which used Adam at 0.01."
        else:
            question = (f"If we use AdamW with weight decay {decay:g}, can we keep the velocity predictions "
                        "closer to the recording and still rank the faster and slower carries correctly?")
            comparison = f"Carry speed · Adam 0.0001 · decay 0 ({adam_result['run_id']}). The other settings and examples are identical."
        with mlflow.start_run(run_name=label, description=run_note(question, "Running.", comparison)) as run:
            mlflow.set_tags(dict(platform="local", purpose="optimizer_diagnostic", experiment_question=question,
                                 primary_comparison=comparison, git_revision=git_revision(), source_sha256=source_digest()))
            mlflow.log_params(dict(base_model="pi05_base", dataset=root.name, precision="cpu_float32",
                                   trainable="action_out_proj", optimizer=name, lr=LR, weight_decay=decay,
                                   decay_parameters="weight and bias", betas="0.9, 0.999", epsilon=1e-8,
                                   beta=BETA, horizon=HORIZON, updates=UPDATES, stop_rule="fixed updates",
                                   fit_seed=FIT_SEED, preprocess_seed=FIT_SEED, fit_flow_time=.5,
                                   eval_seeds="1000..1015", prompts=list(PROMPTS), batch_size=2,
                                   starts=[w["action_start"] for w in selection["windows"]]))
            for artifact in (Path(__file__), Path(__file__).with_name("speed_reversal.py"), checkpoint / "source.json"):
                mlflow.log_artifact(str(artifact))
            mlflow.log_dict(selection, "selection.json")
            head = deepcopy(projection).requires_grad_(True)
            optimizer = optimizer_class(head.parameters(), lr=LR, weight_decay=decay)
            for step in range(UPDATES + 1):
                loss, margins, mse = score(head, fit)
                if step == 0:
                    torch.testing.assert_close(mse, fit[2], rtol=1e-5, atol=1e-6)
                if step in (0, 1, 8, 32, 654, UPDATES) or step % 64 == 0:
                    with torch.no_grad():
                        shift = (head.weight - projection.weight).norm()
                        bias_shift = (head.bias - projection.bias).norm()
                        metrics = dict(fit_loss=loss.item(), quick_margin=margins[0].item(),
                                       slow_margin=margins[1].item(), fit_chosen_mse=mse[::2].mean().item(),
                                       fit_rejected_mse=mse[1::2].mean().item(),
                                       fit_reference_chosen_mse=fit[2][::2].mean().item(),
                                       fit_reference_rejected_mse=fit[2][1::2].mean().item(),
                                       weight_l2_distance=shift.item(), bias_l2_distance=bias_shift.item(),
                                       projection_l2_distance=shift.hypot(bias_shift).item())
                        fresh_rows = evaluate(head, fresh)
                        metrics.update(fresh_metrics(fresh_rows))
                        if not np.isfinite(list(metrics.values())).all():
                            raise ValueError(f"Non-finite metrics at step {step}")
                        mlflow.log_metrics(metrics, step=step)
                        if step == 654:
                            equal_budget_mse = mse.mean().item()
                if step < UPDATES:
                    apply_dpo_update(loss, optimizer)
            mlflow.log_dict([dict(seed=s, **r) for s, r in zip(EVAL_SEEDS, fresh_rows)], "fresh_draws.json")
            mlflow.log_dict(evaluate(head, [fit])[0], "fit.json")
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "action_out_proj.pt"
                torch.save(head.state_dict(), path)
                mlflow.log_artifact(str(path))
            joint = metrics["fresh_joint_positive"]
            mean_mse = (metrics["fit_chosen_mse"] + metrics["fit_rejected_mse"]) / 2
            reference = fit[2].mean().item()
            result = (f"After {UPDATES:,} updates, both instructions shifted the ranking toward their preferred clip, relative to the pretrained model, on "
                      f"{joint} of 16 new noise samples from the same two clips. Its average training "
                      f"velocity error was {mean_mse:.2f}, up from {reference:.3f} before training. ")
            if name == "Adam":
                result += (f"At update 654, the smaller learning rate gave an error of {equal_budget_mse:.2f}. "
                           "The earlier run at 0.01 reached 2,549 at that same update.")
                adam_result = dict(run_id=run.info.run_id, mse=mean_mse, joint=joint)
            else:
                result += (f"With ordinary Adam we got {adam_result['joint']} of 16 and an error of "
                           f"{adam_result['mse']:.2f}.")
            mlflow.set_tag("mlflow.note.content", run_note(question, result, comparison))
            print(f"{label}: {run.info.run_id} {metrics}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    cached = collect_draws(args.root, args.checkpoint)
    gc.collect()
    run_comparison(args.root, args.checkpoint, *cached)
