"""CLI runner for T4 GPU Pilot SFT + bilingual/tool-calling evaluation (FP16)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from archon.eval.eval_bilingual import run_bilingual_eval
from archon.train.sft_t4 import run_pilot_sft_t4


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Archon T4 FP16 Pilot SFT and/or Bilingual Eval.")
    parser.add_argument("--config", type=Path, default=Path("configs/archon_150m.yaml"))
    parser.add_argument("--job", choices=("pilot-sft-eval", "eval-only"), default="pilot-sft-eval")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/archon_eval/model_dir"))
    parser.add_argument("--hf-repo", type=str, default=os.environ.get("ARCHON_HF_REPO"))
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--hf-subpath", type=str, default=None)
    parser.add_argument("--eval-tag", type=str, default="pilot-3b-sft")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/archon_eval"))
    parser.add_argument("--no-bfcl", action="store_true")
    args = parser.parse_args()

    if not args.hf_token:
        try:
            from kaggle_secrets import UserSecretsClient

            args.hf_token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            pass

    model_dir = args.model_dir
    if args.job == "pilot-sft-eval":
        sft_summary = run_pilot_sft_t4(
            config_path=args.config,
            hf_repo=args.hf_repo,
            hf_token=args.hf_token,
        )
        print(f"Pilot T4 SFT summary: {sft_summary}", flush=True)
        model_dir = Path(sft_summary["hf_export_dir"])

    report = run_bilingual_eval(
        model_dir_or_repo=model_dir,
        hf_repo=args.hf_repo,
        hf_token=args.hf_token,
        hf_subpath=args.hf_subpath,
        eval_tag=args.eval_tag,
        output_dir=args.output_dir,
        run_bfcl=not args.no_bfcl,
    )
    print(f"Eval summary: {report['summary']}")


if __name__ == "__main__":
    main()
