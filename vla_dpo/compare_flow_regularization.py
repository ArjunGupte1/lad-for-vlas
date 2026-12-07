"""Train the carry-speed diagnostic with a chosen-action flow-matching penalty."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import torch

from compare_head_optimizers import LR, UPDATES, collect_draws, evaluate, fresh_metrics
from dpo import apply_dpo_update
from experiment_tracking import EXPERIMENT, git_revision, run_note
from speed_reversal import BETA, EVAL_SEEDS, FIT_SEED, score


def audit_baseline(run_id, root, checkpoint, base, selection, fit, fresh):
    """Check both the input cache and the original Adam result before comparing arms."""
    baseline = mlflow.get_run(run_id)
    expected = dict(dataset=root.name, lr=str(LR), optimizer="Adam", beta=str(BETA),
                    updates=str(UPDATES), trainable="action_out_proj", weight_decay="0")
    if any(baseline.data.params.get(k) != v for k, v in expected.items()):
        raise ValueError("The supplied run does not match the unregularized Adam protocol")
    uri = f"runs:/{run_id}/"
    assert mlflow.artifacts.load_dict(uri + "selection.json") == selection
    assert mlflow.artifacts.load_dict(uri + "source.json") == json.loads((checkpoint / "source.json").read_text())
    with TemporaryDirectory() as tmp:
        path = mlflow.artifacts.download_artifacts(artifact_uri=uri + "action_out_proj.pt", dst_path=tmp)
        head = deepcopy(base)
        head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    logged = [mlflow.artifacts.load_dict(uri + "fit.json"),
              *mlflow.artifacts.load_dict(uri + "fresh_draws.json")]
    for draw, row, seed in zip([fit, *fresh], logged, [None, *EVAL_SEEDS], strict=True):
        assert draw[3] == row["flow_time"] and row.get("seed") == seed
        torch.testing.assert_close(score(base, draw)[2], draw[2], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(score(head, draw)[2], torch.tensor(row["mse_by_prompt_and_side"]),
                                   rtol=1e-5, atol=1e-6)
    return baseline, head


def raw_correct(row):
    quick_fast, quick_slow, slow_slow, slow_fast = row["mse_by_prompt_and_side"]
    return quick_fast < quick_slow and slow_slow < slow_fast


@torch.no_grad()
def measure(head, base, fit, fresh, strength, *, beta=BETA):
    row = evaluate(head, [fit], beta=beta)[0]
    rows = evaluate(head, fresh, beta=beta)
    metrics = fresh_metrics(rows)
    metrics.update(fit_loss=row["loss"], fit_dpo_loss=row["loss"],
                   fit_fm_loss=row["chosen_mse"], fit_weighted_fm_loss=strength * row["chosen_mse"],
                   fit_total_loss=row["loss"] + strength * row["chosen_mse"],
                   quick_margin=row["quick_margin"], slow_margin=row["slow_margin"],
                   fit_chosen_mse=row["chosen_mse"], fit_rejected_mse=row["rejected_mse"],
                   fit_reference_chosen_mse=row["reference_chosen_mse"],
                   fit_reference_rejected_mse=row["reference_rejected_mse"],
                   weight_l2_distance=(head.weight - base.weight).norm().item(),
                   bias_l2_distance=(head.bias - base.bias).norm().item(),
                   fresh_raw_joint_positive=sum(map(raw_correct, rows)))
    metrics["fresh_raw_joint_accuracy"] = metrics["fresh_raw_joint_positive"] / len(rows)
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Nonfinite diagnostic result")
    return metrics, row, rows


def run(root, checkpoint, cache_path, baseline_id):
    mlflow.set_experiment(EXPERIMENT)
    if cache_path:
        state, selection, fit, fresh = torch.load(cache_path, map_location="cpu", weights_only=True)
        outputs, inputs = state["weight"].shape
        base = torch.nn.Linear(inputs, outputs)
        base.load_state_dict(state)
    else:
        base, selection, fit, fresh = collect_draws(root, checkpoint)
    base.requires_grad_(False)
    baseline, baseline_head = audit_baseline(baseline_id, root, checkpoint, base, selection, fit, fresh)
    baseline_metrics, _, _ = measure(baseline_head, base, fit, fresh, 0.)
    # Add the new metric names to the existing baseline; preserve its original curves.
    client = mlflow.MlflowClient()
    client.log_param(baseline_id, "lambda_fm", 0)
    for k, v in baseline_metrics.items():
        if k not in baseline.data.metrics:
            client.log_metric(baseline_id, k, v, step=UPDATES)
        else:
            np.testing.assert_allclose(baseline.data.metrics[k], v, rtol=1e-5, atol=1e-6)
    print("Verified unregularized baseline", baseline_id, flush=True)
    comparison = f"Carry speed · Adam 0.0001 · decay 0 ({baseline_id}). The original run used only the preference loss."
    for strength in (.01, .1, 1.):
        head = deepcopy(base).requires_grad_(True)
        optimizer = torch.optim.Adam(head.parameters(), lr=LR, weight_decay=0)
        question = (f"If we give velocity error on the preferred clip a weight of {strength:g}, "
                    "can the model follow both speed instructions and still predict the recorded actions accurately?")
        with mlflow.start_run(run_name=f"Carry speed · chosen flow penalty {strength:g}",
                              description=run_note(question, "In progress.", comparison)) as active:
            params = dict(baseline.data.params, lambda_fm=strength)
            mlflow.log_params(params)
            mlflow.set_tags(dict(experiment_question=question, primary_comparison=comparison, platform="local",
                                 purpose="flow_regularization", git_revision=git_revision(), baseline_id=baseline_id))
            for p in (Path(__file__), Path(__file__).with_name("compare_head_optimizers.py"),
                      Path(__file__).with_name("speed_reversal.py"), checkpoint / "source.json"):
                mlflow.log_artifact(str(p))
            if cache_path:
                mlflow.set_tag("cache_sha256", hashlib.sha256(cache_path.read_bytes()).hexdigest())
            mlflow.log_dict(selection, "selection.json")
            for step in range(UPDATES + 1):
                if step in (0, 1, 8, 32, 654, UPDATES) or step % 64 == 0:
                    metrics, fit_row, fresh_rows = measure(head, base, fit, fresh, strength)
                    mlflow.log_metrics(metrics, step=step)
                if step < UPDATES:
                    dpo, _, mse = score(head, fit)
                    # score packs quick/fast, quick/slow, slow/slow, slow/fast.
                    objective = dpo + strength * mse[::2].mean()
                    apply_dpo_update(objective, optimizer)
            mlflow.log_dict(fit_row, "fit.json")
            mlflow.log_dict([dict(seed=s, **r) for s, r in zip(EVAL_SEEDS, fresh_rows)], "fresh_draws.json")
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "action_out_proj.pt"
                torch.save(head.state_dict(), path)
                mlflow.log_artifact(str(path))
            result = (f"On the training draw the preferred clips had velocity error {metrics['fit_chosen_mse']:.4g} "
                      f"and the rejected clips had error {metrics['fit_rejected_mse']:.4g}. "
                      f"Without the penalty these were {baseline_metrics['fit_chosen_mse']:.2f} and "
                      f"{baseline_metrics['fit_rejected_mse']:.2f}. On fresh draws, both scores moved toward the "
                      f"requested winners on {metrics['fresh_joint_positive']}/16 compared with "
                      f"{baseline_metrics['fresh_joint_positive']}/16 before adding the penalty. "
                      f"Both preferred clips had lower absolute error on {metrics['fresh_raw_joint_positive']}/16.")
            mlflow.set_tag("mlflow.note.content", run_note(question, result, comparison))
            print(active.info.run_id, strength, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cache", type=Path, help="Previously saved carry-speed features and pretrained head")
    parser.add_argument("--baseline-id", default="4d9ec884ec6a465da5090cb5a72660c4")
    args = parser.parse_args()
    run(args.root, args.checkpoint, args.cache, args.baseline_id)
