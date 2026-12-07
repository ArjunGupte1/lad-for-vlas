# Code version of a run: git state of this repo and fpl_code plus a hash of the reward-model code (no torch imports).
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "src/reward_model"
FPL_DIR = REPO_ROOT / "third_party/fpl"
# Set by the Modal launcher, where the container has no .git: the code version computed on the launching machine.
CODE_VERSION_ENV = "REWARD_MODEL_CODE_VERSION"


def run_git(repo: Path, *args: str) -> str:
    """Run a git command and return its stdout; raises if git fails."""
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def sha256_bytes(*contents: bytes) -> str:
    digest = hashlib.sha256()
    for content in contents:
        digest.update(content)
    return digest.hexdigest()


def compute_code_version() -> dict:
    """Git commit, branch and dirty flag, a hash of src/reward_model as it is on disk, and the fpl_code commit."""
    code_files = sorted(path for path in CODE_DIR.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    return {
        "git_commit": run_git(REPO_ROOT, "rev-parse", "HEAD"),
        "git_branch": run_git(REPO_ROOT, "rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(run_git(REPO_ROOT, "status", "--porcelain", "--", str(CODE_DIR))),
        "code_sha256": sha256_bytes(*(str(path.relative_to(REPO_ROOT)).encode() + path.read_bytes() for path in code_files)),
        "fpl_code_commit": "dfb62a85374d6cd6d312ab86b7fa030161da0ce9",
        "fpl_source_sha256": sha256_bytes((FPL_DIR/"state_reward_model.py").read_bytes()),
    }


def code_version() -> dict:
    """The launcher's code version when set (Modal), else computed from the local checkout."""
    if CODE_VERSION_ENV in os.environ:
        return json.loads(os.environ[CODE_VERSION_ENV])
    return compute_code_version()
