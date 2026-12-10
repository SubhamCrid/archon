"""Kaggle T4 GPU script kernel for Pilot SFT + bilingual/tool evaluation (FP16)."""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

BOOTSTRAP_URL = "https://raw.githubusercontent.com/SubhamCrid/archon/main/scripts/kaggle_bootstrap.py"
HF_REPO = os.environ.get("ARCHON_HF_REPO", "SubhamCrid/archon-artifacts")
T4_JOB = os.environ.get("ARCHON_T4_JOB", "pilot-sft-eval")  # "pilot-sft-eval" or "eval-only"
EVAL_TAG = os.environ.get("ARCHON_EVAL_TAG", "pilot-3b-sft")


def _export_kaggle_secret(name: str) -> None:
    if os.environ.get(name):
        return
    try:
        from kaggle_secrets import UserSecretsClient

        val = UserSecretsClient().get_secret(name)
        if val:
            os.environ[name] = val
    except Exception:
        pass


def main() -> None:
    os.environ.setdefault("HF_HOME", "/tmp/hf_home")
    _export_kaggle_secret("HF_TOKEN")
    _export_kaggle_secret("GITHUB_TOKEN")

    bootstrap_path = Path("/tmp/kaggle_bootstrap.py")
    urllib.request.urlretrieve(BOOTSTRAP_URL, bootstrap_path)

    subprocess.run(
        [sys.executable, str(bootstrap_path), "--mode", "sft", "--hf-repo", HF_REPO],
        check=True,
    )

    repo_dir = Path("/kaggle/working/archon")
    cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "kaggle_eval.py"),
        "--config",
        str(repo_dir / "configs" / "archon_150m.yaml"),
        "--job",
        T4_JOB,
        "--hf-repo",
        HF_REPO,
        "--eval-tag",
        EVAL_TAG,
    ]
    subprocess.run(cmd, cwd=str(repo_dir), check=True)


if __name__ == "__main__":
    main()
