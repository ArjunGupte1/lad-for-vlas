# Code version of an FPL-stage run: git state of this repo plus a hash of src/fpl_model (no torch imports).
from __future__ import annotations

import json
import os
from pathlib import Path

from src.reward_model.versioning import run_git, sha256_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "src/fpl_model"
# Set by the Modal launcher, where the container has no .git: the code version computed on the launching machine.
CODE_VERSION_ENV = "FPL_MODEL_CODE_VERSION"


def compute_code_version() -> dict:
    """Git commit, branch and dirty flag, and a hash of src/fpl_model as it is on disk."""
    code_files = sorted(path for path in CODE_DIR.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    return {
        "git_commit": run_git(REPO_ROOT, "rev-parse", "HEAD"),
        "git_branch": run_git(REPO_ROOT, "rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(run_git(REPO_ROOT, "status", "--porcelain", "--", str(CODE_DIR))),
        "code_sha256": sha256_bytes(*(str(path.relative_to(REPO_ROOT)).encode() + path.read_bytes() for path in code_files)),
    }


def code_version() -> dict:
    """The launcher's code version when set (Modal), else computed from the local checkout."""
    if CODE_VERSION_ENV in os.environ:
        return json.loads(os.environ[CODE_VERSION_ENV])
    return compute_code_version()
