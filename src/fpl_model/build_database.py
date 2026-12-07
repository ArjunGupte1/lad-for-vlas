# Build the FPL policy database (LeRobot dataset + score sidecars) from the canonical dataset and reward-model scores.
# Run from the repo root: python -m src.fpl_model.build_database [--config-name NAME] [overrides]
from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import hydra
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

from src.fpl_model.database import build_database, load_trajectory_records
from src.fpl_model.versioning import REPO_ROOT, code_version

# Bump when the database layout or contents change.
DATABASE_VERSION = 1


def database_name(config: DictConfig, num_trajectories: int, scores_sha256: str, timestamp: str) -> str:
    """Verbose folder name: dataset, reward-model scores, size, image size, fps, version and timestamp."""
    dataset = Path(config.data.data_root.rstrip("/")).name
    return (
        f"{dataset}_rm-{scores_sha256[:8]}_n{num_trajectories}_img{config.database.image_size}"
        f"_fps{config.database.fps}_v{DATABASE_VERSION}_{timestamp}"
    )


@hydra.main(version_base=None, config_path="configs", config_name="build_database")
def main(config: DictConfig) -> None:
    load_dotenv(REPO_ROOT / ".env")
    torch.set_num_threads(config.num_threads)
    selection = load_trajectory_records(
        config.data.data_root,
        config.data.manifest_file,
        config.data.scores_file,
        OmegaConf.to_container(config.data.start_ids) if config.data.start_ids is not None else None,
        config.data.max_trajectories,
    )
    timestamp = config.output.launch_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    name = database_name(config, len(selection.records), selection.source_hashes["scores_sha256"], timestamp)
    output_dir = Path(config.output.root) / name
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists; a database is written once (use a new launch_id)")
    # With a staging root, the database (and LeRobot's temporary per-frame PNGs) is written to local disk first,
    # then copied to output_dir in one pass.
    build_dir = Path(config.output.staging_root) / name if config.output.staging_root is not None else output_dir
    print(f"[database] {len(selection.records)} trajectories -> {build_dir}", flush=True)
    print(f"[database] free disk: {disk_report(build_dir)}", flush=True)

    started = time.time()
    summary = build_database(
        data_root=config.data.data_root,
        selection=selection,
        output_dir=build_dir,
        repo_id=f"{config.database.repo_namespace}/{name}",
        image_size=config.database.image_size,
        fps=config.database.fps,
        robot_type=config.database.robot_type,
        num_read_threads=config.data.num_read_threads,
        image_writer_threads=config.database.image_writer_threads,
        build_info={
            "database_version": DATABASE_VERSION,
            "config": OmegaConf.to_container(config, resolve=True),
            "code_version": code_version(),
            "command": " ".join(sys.argv),
        },
    )
    print(f"[database] built in {(time.time() - started) / 60:.1f} min: {json.dumps(summary)}", flush=True)
    print(f"[database] size {directory_size_gib(build_dir):.2f} GiB; free disk after build: {disk_report(build_dir)}", flush=True)
    if build_dir != output_dir:
        copy_started = time.time()
        shutil.copytree(build_dir, output_dir)
        print(f"[database] copied to {output_dir} in {time.time() - copy_started:.1f} s", flush=True)
        shutil.rmtree(build_dir)


def disk_report(path: Path) -> str:
    """Free and total space of the filesystem that will hold path."""
    existing = next(parent for parent in [path, *path.parents] if parent.exists())
    usage = shutil.disk_usage(existing)
    return f"{usage.free / 2**30:.1f} of {usage.total / 2**30:.1f} GiB free at {existing}"


def directory_size_gib(path: Path) -> float:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) / 2**30


if __name__ == "__main__":
    main()
