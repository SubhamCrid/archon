"""Kaggle TPU v5e-8 script kernel for M1 smoke test, 3B gate, and 20B WSD pretraining."""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

BOOTSTRAP_URL = "https://raw.githubusercontent.com/SubhamCrid/archon/main/scripts/kaggle_bootstrap.py"
HF_REPO = os.environ.get("ARCHON_HF_REPO", "SubhamCrid/archon-artifacts")
PRETRAIN_MODE = os.environ.get("ARCHON_PRETRAIN_MODE", "full-20b")  # "smoke", "pilot-3b", "full-20b"
BENCH_PROFILES = os.environ.get("ARCHON_BENCH_PROFILES", "1") == "1"


def _export_kaggle_secret(name: str) -> None:
    if os.environ.get(name):
        return
    try:
        from kaggle_secrets import UserSecretsClient

        val = UserSecretsClient().get_secret(name)
        if val:
            os.environ[name] = val
    except Exception as exc:
        print(f"[warn] Kaggle secret {name} not loaded ({type(exc).__name__}: {exc})", flush=True)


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
        str(repo_dir / "scripts" / "kaggle_pretrain.py"),
        "--config",
        str(repo_dir / "configs" / "archon_150m.yaml"),
        "--mode",
        PRETRAIN_MODE,
        "--hf-repo",
        HF_REPO,
    ]
    if BENCH_PROFILES:
        cmd.append("--bench-profiles")
    subprocess.run(cmd, cwd=str(repo_dir), check=True)


if __name__ == "__main__":
    main()
