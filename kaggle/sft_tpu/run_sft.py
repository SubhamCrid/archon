"""Kaggle TPU v5e-8 script kernel for Quick Pilot SFT (3B gate) and Full Masked SFT."""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

BOOTSTRAP_URL = "https://raw.githubusercontent.com/SubhamCrid/archon/main/scripts/kaggle_bootstrap.py"
HF_REPO = os.environ.get("ARCHON_HF_REPO", "SubhamCrid/archon-artifacts")
SFT_MODE = os.environ.get("ARCHON_SFT_MODE", "pilot-3b")  # "pilot-3b" or "full-20b"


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
        [sys.executable, str(bootstrap_path), "--mode", "tpu", "--hf-repo", HF_REPO],
        check=True,
    )

    repo_dir = Path("/kaggle/working/archon")
    cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "kaggle_sft.py"),
        "--config",
        str(repo_dir / "configs" / "archon_150m.yaml"),
        "--mode",
        SFT_MODE,
        "--hf-repo",
        HF_REPO,
    ]
    subprocess.run(cmd, cwd=str(repo_dir), check=True)


if __name__ == "__main__":
    main()
