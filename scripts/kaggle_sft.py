"""CLI runner for Kaggle TPU v5e-8 masked SFT (`smoke`, `pilot-3b`, `full-20b`)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from archon.train.sft import run_sft


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Archon-150M masked SFT on TPU v5e-8.")
    parser.add_argument("--config", type=Path, default=Path("configs/archon_150m.yaml"))
    parser.add_argument("--mode", choices=("smoke", "pilot-3b", "full-20b"), default="pilot-3b")
    parser.add_argument("--base-ckpt-prefix", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=os.environ.get("ARCHON_HF_REPO"))
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--ckpt-root", type=Path, default=Path("/tmp/archon_sft_ckpts"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/archon_sft_cache"))
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--no-export-hf", action="store_true")
    args = parser.parse_args()

    if not args.hf_token:
        try:
            from kaggle_secrets import UserSecretsClient

            args.hf_token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            pass

    summary = run_sft(
        config_path=args.config,
        mode=args.mode,
        base_ckpt_prefix=args.base_ckpt_prefix,
        hf_repo=args.hf_repo,
        hf_token=args.hf_token,
        ckpt_root=args.ckpt_root,
        cache_dir=args.cache_dir,
        tokenizer_path=args.tokenizer,
        export_hf=not args.no_export_hf,
    )
    print(f"SFT summary: {summary}")


if __name__ == "__main__":
    main()
