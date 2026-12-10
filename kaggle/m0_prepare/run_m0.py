"""Kaggle CPU script kernel for Milestone M0 (Tokenizer + 3B/20B uint16 shards)."""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

BOOTSTRAP_URL = "https://raw.githubusercontent.com/SubhamCrid/archon/main/scripts/kaggle_bootstrap.py"
HF_REPO = os.environ.get("ARCHON_HF_REPO", "SubhamCrid/archon-artifacts")
M0_MODE = os.environ.get("ARCHON_M0_MODE", "full-20b")  # "pilot-3b" or "full-20b"
M0_BUCKETS = os.environ.get("ARCHON_M0_BUCKETS", "en_fineweb_edu,hinglish")
USE_JSON_FALLBACK = os.environ.get("ARCHON_USE_JSON_FALLBACK", "0") == "1"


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
        [sys.executable, str(bootstrap_path), "--mode", "data", "--hf-repo", HF_REPO],
        check=True,
    )

    repo_dir = Path("/kaggle/working/archon")
    cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "kaggle_m0_prepare.py"),
        "--config",
        str(repo_dir / "configs" / "archon_150m.yaml"),
        "--tokenizer",
        "/tmp/archon_tokenizer/tokenizer.json",
        "--output-dir",
        "/tmp/archon_shards",
        "--bucket",
        M0_BUCKETS,
        "--hf-repo",
        HF_REPO,
        "--train-tokenizer",
    ]
    if M0_MODE == "pilot-3b":
        cmd.append("--pilot-3b")
    elif M0_MODE == "full-20b":
        cmd.extend(["--target-tokens", "20000000000"])
    if USE_JSON_FALLBACK:
        cmd.append("--use-json-fallback")

    subprocess.run(cmd, cwd=str(repo_dir), check=True)


if __name__ == "__main__":
    main()
