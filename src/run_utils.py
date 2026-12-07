# Run-folder helpers shared by the training entry points: versioned run names, log teeing, launcher arguments.
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import torch.distributed as dist


def format_number(value) -> str:
    return f"{float(value):g}"


def existing_versions(output_root: Path, base_name: str) -> dict[int, str]:
    """version -> timestamp of the existing run folders with this base name."""
    pattern = re.compile(rf"^{re.escape(base_name)}_v(\d+)_(\d{{8}}-\d{{6}})$")
    return {
        int(match.group(1)): match.group(2)
        for path in output_root.glob(f"{base_name}_v*")
        if (match := pattern.match(path.name))
    }


def choose_version(output_root: Path, base_name: str, launch_id: str | None) -> tuple[int, str]:
    """(version, timestamp): reuse the folder of this launch_id (a retried launch resumes), else a new version."""
    versions = existing_versions(output_root, base_name)
    if launch_id is not None:
        for version, timestamp in versions.items():
            if timestamp == launch_id:
                return version, timestamp
    return max(versions, default=0) + 1, launch_id or datetime.now().strftime("%Y%m%d-%H%M%S")


def broadcast_from_rank_zero(value):
    """Return rank 0's value on every rank (no-op without distributed)."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        container = [value]
        dist.broadcast_object_list(container, src=0)
        return container[0]
    return value


class TeeStream:
    """Write to the original stream and to the run's log file."""

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, text):
        self.stream.write(text)
        self.log_file.write(text)
        self.log_file.flush()

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return False


def write_json(path: Path, content) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n")


def strip_launcher_args() -> None:
    """Move the deepspeed launcher's --local_rank argument (which Hydra rejects) into LOCAL_RANK."""
    kept_args = [sys.argv[0]]
    arguments = iter(sys.argv[1:])
    for argument in arguments:
        if argument.startswith(("--local_rank", "--local-rank")):
            os.environ["LOCAL_RANK"] = argument.split("=", 1)[1] if "=" in argument else next(arguments)
            continue
        kept_args.append(argument)
    sys.argv = kept_args
