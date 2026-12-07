"""Optional MLflow tracking for the head-only DPO trainer."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import subprocess
import sys

EXPERIMENT = "pi05-base-dpo"


def git_revision():
    result = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def source_digest():
    digest = hashlib.sha256()
    for name in ("train_dataset.py", "openpi_pilot.py", "dpo.py", "trajectory_reader.py", "experiment_tracking.py"):
        digest.update(name.encode() + b"\0" + Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def log_step(record):
    import mlflow

    values = {key: value for key, value in record.items()
              if key != "validation" and value is not None}
    values.update({f"validation_{key}": value for key, value in record.get("validation", {}).items()
                   if value is not None})
    mlflow.log_metrics(values, step=record["step"])


def run_note(question, result, comparison):
    return f"**Purpose**  {question}\n\n**Key result**  {result}\n\n**Primary comparison**  {comparison}"


def result_summary(metrics):
    if "training_pairs" not in metrics:
        return "Finished without a recorded training step."
    result = f"Processed {int(metrics['training_pairs'])} training pairs."
    if "mean_train_pairs_per_second" in metrics:
        result += f" Training averaged {metrics['mean_train_pairs_per_second']:.2f} pairs/s including warm-up."
    if "validation_decisive" in metrics:
        result += (f" {int(metrics['validation_positive'])}/{int(metrics['validation_decisive'])} decisive "
                   f"validation margins were positive, with validation loss {metrics['validation_loss']:.7f}.")
    return result


@contextmanager
def track(params, run_id, name, purpose, description, budget, step, compare_to=None):
    if not os.getenv("MLFLOW_TRACKING_URI"):
        yield run_id, 0
        return

    import mlflow

    mlflow.set_experiment(EXPERIMENT)
    platform = "farmshare" if os.getenv("SLURM_JOB_ID") else "modal" if os.getenv("MODAL_TASK_ID") else "local"
    with mlflow.start_run(run_id=run_id, run_name=name if not run_id else None,
                          description=description if not run_id else None) as run:
        question = description or run.data.tags.get("experiment_question") or f"Measure head-only DPO {purpose} at batch size {params['batch_size']} and learning rate {params['lr']}."
        comparison = compare_to or run.data.tags.get("primary_comparison") or "Frozen π₀.₅ base policy (DPO reference)."
        mlflow.set_tags({"experiment_question": question, "primary_comparison": comparison,
                         "mlflow.note.content": run_note(question, "Run in progress.", comparison)})
        if not run_id:
            tags = {"platform": platform, "purpose": purpose, "source_sha256": source_digest()}
            revision = os.getenv("CS329H_GIT_REVISION") or git_revision()
            if revision:
                tags["git_revision"] = revision
            job = os.getenv("SLURM_JOB_ID") or os.getenv("MODAL_TASK_ID")
            if job:
                tags["job_id"] = job
            mlflow.set_tags(tags)
            mlflow.log_param("initial_step_budget", budget)
        # MLflow params describe the initial run and are immutable. A checkpoint
        # from the older dense scorer can resume using the compact implementation.
        if run_id:
            params = params.copy()
            for key in ("scorer", "episode_storage", "prefetch_batches"):
                if key in run.data.params and run.data.params[key] != str(params[key]):
                    mlflow.set_tag(f"current_{key}", params.pop(key))
            mlflow.set_tag("current_source_sha256", source_digest())
        mlflow.log_params(params)
        mlflow.log_metric("step_budget", budget, step=step)
        # A worker can die after logging an update but before its next checkpoint.
        # Deterministic replay should leave one metric point per optimizer step.
        try:
            yield run.info.run_id, int(run.data.metrics.get("step", 0))
        except BaseException as exc:
            mlflow.set_tag("mlflow.note.content", run_note(question, f"Stopped with {type(exc).__name__}.", comparison))
            raise
        metrics = mlflow.get_run(run.info.run_id).data.metrics
        mlflow.set_tag("mlflow.note.content", run_note(question, result_summary(metrics), comparison))


def report_step(record):
    if os.getenv("MLFLOW_TRACKING_URI"):
        try:
            log_step(record)
        except Exception as exc:
            print(f"MLflow metric delivery failed at step {record['step']} ({type(exc).__name__}); "
                  "metrics are available in the JSON log.", file=sys.stderr, flush=True)
