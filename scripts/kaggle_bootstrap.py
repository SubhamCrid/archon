"""Safe Kaggle VM bootstrapper for Archon (CPU, TPU v5e-8, and T4 x2).

Critical rule from `docs/CONSTRAINTS_AND_REALITY.md`:
NEVER install or upgrade `jax[tpu]` / `jax` / `jaxlib` / `libtpu` on Kaggle TPU VMs.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_REPO_URL = "https://github.com/SubhamCrid/archon.git"
DEFAULT_HF_REPO = "SubhamCrid/archon-artifacts"

MODE_PACKAGES: dict[str, tuple[str, ...]] = {
    "data": (
        "tokenizers>=0.20.0",
        "datasets>=3.0.0",
        "huggingface_hub>=0.25.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "numpy>=1.26.0",
    ),
    "tpu": (
        "flax>=0.8.5",
        "optax>=0.2.3",
        "orbax-checkpoint>=0.6.0",
        "huggingface_hub>=0.25.0",
        "tokenizers>=0.20.0",
        "datasets>=3.0.0",
        "safetensors>=0.4.0",
        "pyyaml>=6.0",
    ),
    "sft": (
        "transformers>=4.46.0",
        "datasets>=3.0.0",
        "accelerate>=1.0.0",
        "trl>=0.12.0",
        "rank-bm25>=0.2.2",
        "trafilatura>=1.12.0",
        "huggingface_hub>=0.25.0",
        "safetensors>=0.4.0",
        "orbax-checkpoint>=0.6.0",
        "pyyaml>=6.0",
    ),
}


def build_pip_install_cmd(
    mode: str,
    constraints_file: Path | None = None,
    python_exe: str | None = None,
) -> list[str]:
    """Return a safe `pip install` command that never installs `jax[tpu]`."""
    if mode not in MODE_PACKAGES:
        raise ValueError(f"Unknown bootstrap mode {mode!r}. Choices: {sorted(MODE_PACKAGES)}")

    exe = python_exe or sys.executable
    if mode == "data":
        return [exe, "-m", "pip", "install", "-q", "--upgrade", *MODE_PACKAGES[mode], "pyarrow>=18.0.0"]
    cmd = [exe, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed"]
    if constraints_file is not None:
        cmd.extend(["-c", str(constraints_file)])
    cmd.extend(MODE_PACKAGES[mode])
    return cmd


def write_tpu_jax_constraints(constraints_path: Path) -> Path | None:
    """Pin Kaggle's preinstalled `jax` / `jaxlib` / `libtpu` versions so pip cannot touch them."""
    pins: list[str] = []
    for pkg in ("jax", "jaxlib", "libtpu", "libtpu-nightly"):
        try:
            ver = importlib.metadata.version(pkg)
            pins.append(f"{pkg}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            continue

    if not pins:
        return None
    constraints_path.parent.mkdir(parents=True, exist_ok=True)
    constraints_path.write_text("\n".join(pins) + "\n", encoding="utf-8")
    return constraints_path


def load_kaggle_secret(name: str) -> str | None:
    """Read a secret from environment or Kaggle's `UserSecretsClient`."""
    env_val = os.environ.get(name)
    if env_val:
        return env_val
    try:
        from kaggle_secrets import UserSecretsClient

        val = UserSecretsClient().get_secret(name)
        if val:
            os.environ[name] = val
            return val
    except Exception as exc:
        print(f"[warn] Kaggle secret {name} unavailable ({type(exc).__name__}: {exc})", flush=True)
    return None


def sync_github_repo(
    repo_url: str = DEFAULT_REPO_URL,
    branch: str = "main",
    target_dir: Path = Path("/kaggle/working/archon"),
    github_token: str | None = None,
) -> Path:
    """Clone or fast-forward pull the Archon GitHub repository."""
    auth_url = repo_url
    if github_token and repo_url.startswith("https://"):
        auth_url = repo_url.replace("https://", f"https://x-access-token:{github_token}@", 1)

    if (target_dir / ".git").exists():
        subprocess.run(["git", "-C", str(target_dir), "fetch", "origin", branch], check=True)
        subprocess.run(["git", "-C", str(target_dir), "checkout", branch], check=True)
        subprocess.run(
            ["git", "-C", str(target_dir), "reset", "--hard", f"origin/{branch}"],
            check=True,
        )
    else:
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", branch, auth_url, str(target_dir)],
            check=True,
        )
    return target_dir


def verify_hf_repo(hf_repo: str, hf_token: str | None) -> None:
    """Fail fast if `HF_TOKEN` is missing or the private HF repo is unreachable."""
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN is missing. Open this Kaggle notebook -> Add-ons -> Secrets -> toggle HF_TOKEN ON."
        )
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.repo_info(repo_id=hf_repo, repo_type="dataset")
    print(f"[ok] Verified Hugging Face dataset repo: {hf_repo}")


def verify_tpu_runtime() -> None:
    """Confirm Kaggle's preinstalled JAX + TPU v5e-8 chips are healthy."""
    import jax

    devices = jax.devices()
    print(f"[ok] JAX {jax.__version__} detected {len(devices)} device(s): {devices}")
    if len(devices) < 8:
        print(f"[warn] Expected 8 TPU v5e chips, saw {len(devices)} ({devices[0].platform}).")


def bootstrap(
    mode: str,
    repo_url: str = DEFAULT_REPO_URL,
    branch: str = "main",
    work_dir: Path = Path("/kaggle/working/archon"),
    hf_repo: str = DEFAULT_HF_REPO,
    skip_repo_sync: bool = False,
) -> Path:
    """Bootstrap Kaggle runtime, dependencies, GitHub checkout, and HF verification."""
    hf_token = load_kaggle_secret("HF_TOKEN")
    github_token = load_kaggle_secret("GITHUB_TOKEN")

    if not skip_repo_sync:
        work_dir = sync_github_repo(
            repo_url=repo_url,
            branch=branch,
            target_dir=work_dir,
            github_token=github_token,
        )

    constraints_path: Path | None = None
    if mode == "tpu":
        constraints_path = write_tpu_jax_constraints(Path("/tmp/kaggle_jax_pin.txt"))

    pip_cmd = build_pip_install_cmd(mode=mode, constraints_file=constraints_path)
    subprocess.run(pip_cmd, check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(work_dir), "--no-deps"], check=True)

    os.environ["ARCHON_HF_REPO"] = hf_repo
    verify_hf_repo(hf_repo=hf_repo, hf_token=hf_token)

    if mode == "tpu":
        verify_tpu_runtime()

    return work_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap Archon inside a Kaggle kernel.")
    parser.add_argument("--mode", choices=sorted(MODE_PACKAGES), required=True)
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    parser.add_argument("--branch", default="main")
    parser.add_argument("--work-dir", type=Path, default=Path("/kaggle/working/archon"))
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    parser.add_argument("--skip-repo-sync", action="store_true")
    args = parser.parse_args()

    repo_dir = bootstrap(
        mode=args.mode,
        repo_url=args.repo_url,
        branch=args.branch,
        work_dir=args.work_dir,
        hf_repo=args.hf_repo,
        skip_repo_sync=args.skip_repo_sync,
    )
    print(f"[ok] Bootstrap complete at {repo_dir}")


if __name__ == "__main__":
    main()
