"""CLI runner for Kaggle TPU v5e-8 pretraining (`smoke`, `pilot-3b`, `full-20b`)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from archon.train.pretrain import run_pretrain


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Archon-150M pretraining on TPU v5e-8.")
    parser.add_argument("--config", type=Path, default=Path("configs/archon_150m.yaml"))
    parser.add_argument("--mode", choices=("smoke", "pilot-3b", "full-20b"), default="smoke")
    parser.add_argument("--hf-repo", type=str, default=os.environ.get("ARCHON_HF_REPO"))
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--local-shards-dir", type=Path, default=None)
    parser.add_argument("--ckpt-root", type=Path, default=Path("/tmp/archon_ckpts"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/archon_cache"))
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument(
        "--bench-profiles",
        action="store_true",
        help="Compile and time top 2 fitting HBM profiles (e.g. ga=4 noremat vs ga=2 remat).",
    )
    args = parser.parse_args()
    if not args.hf_token:
        try:
            from kaggle_secrets import UserSecretsClient

            args.hf_token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as exc:
            print(f"[warn] Kaggle secret HF_TOKEN unavailable ({type(exc).__name__}: {exc})", flush=True)

    summary = run_pretrain(
        config_path=args.config,
        mode=args.mode,
        hf_repo=args.hf_repo,
        hf_token=args.hf_token,
        local_shards_dir=args.local_shards_dir,
        ckpt_root=args.ckpt_root,
        cache_dir=args.cache_dir,
        tokenizer_path=args.tokenizer,
        bench_profiles=args.bench_profiles,
    )
    print(f"Pretrain summary: {summary}")


if __name__ == "__main__":
    main()
