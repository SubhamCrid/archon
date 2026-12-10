"""Kaggle CPU runner for Milestone M0: tokenize and pack corpus buckets into uint16 shards.

Features:
- Uses verified `BUCKET_SOURCES` schemas from `archon.data.pack_shards`.
- Prepends `<|bos|>` and appends `<|eos|>` per document.
- Uploads every ~200 MB shard immediately to private HF Hub, updates `state.json`,
  and deletes the local `.npy` file so `/kaggle/working/` stays < 2 GB.
- Supports `--bucket all --pilot-3b` (3B gate) or `--target-tokens` (20B/30B),
  optional `--train-tokenizer`, and fail-on-zero-docs guards.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

faulthandler.enable(file=sys.stderr, all_threads=True)

from archon.config import load_yaml_config
from archon.data.pack_shards import (
    BUCKET_SOURCES,
    iter_bucket_texts,
    pack_stream_to_shards,
)
from archon.protocol import BOS_TOKEN, EOS_TOKEN


def iter_bucket_tokens(
    bucket: str,
    tokenizer_path: Path,
    max_tokens: int,
    hf_token: str | None = None,
    skip_docs: int = 0,
    initial_tokens: int = 0,
    use_json_fallback: bool = False,
    progress_state: dict[str, Any] | None = None,
    deadline_monotonic: float | None = None,
    max_stream_retries: int = 6,
    retry_backoff_seconds: float = 5.0,
) -> Iterator[list[int]]:
    """Stream raw text for a bucket and yield token ID lists up to `max_tokens`."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    seen_tokens = int(initial_tokens)
    next_doc_idx = int(skip_docs)
    attempt = 0

    while seen_tokens < max_tokens:
        texts = iter_bucket_texts(
            bucket=bucket,
            hf_token=hf_token,
            use_json_fallback=use_json_fallback,
        )
        reached_end = True
        try:
            for doc_idx, text in enumerate(texts):
                if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                    if progress_state is not None:
                        progress_state["timed_out"] = True
                    print(
                        f"[m0-exit] Reached session time limit while streaming {bucket}; flushing safely.",
                        flush=True,
                    )
                    reached_end = False
                    break
                if doc_idx < next_doc_idx:
                    continue
                next_doc_idx = doc_idx + 1
                ids = tok.encode(text, add_special_tokens=False).ids
                if not ids:
                    if progress_state is not None:
                        progress_state["seen_docs"] = next_doc_idx
                    continue
                if progress_state is not None:
                    progress_state["seen_docs"] = next_doc_idx
                    progress_state["seen_tokens"] = seen_tokens + len(ids) + 2
                yield ids
                seen_tokens += len(ids) + 2  # +1 bos_id, +1 eos_id
                attempt = 0
                if seen_tokens >= max_tokens:
                    reached_end = False
                    break
        except (ValueError, TypeError, KeyError, RuntimeError, PermissionError):
            raise
        except Exception as exc:
            attempt += 1
            if attempt > max_stream_retries:
                raise RuntimeError(
                    f"Stream failed for bucket {bucket!r} after {max_stream_retries} retries at doc {next_doc_idx}: {exc}"
                ) from exc
            wait_s = min(60.0, retry_backoff_seconds * (2 ** (attempt - 1)))
            print(
                f"[m0-retry] Stream interrupted for {bucket} at doc {next_doc_idx} "
                f"({type(exc).__name__}: {exc}); retrying in {wait_s:.1f}s ({attempt}/{max_stream_retries})...",
                flush=True,
            )
            time.sleep(wait_s)
            continue

        if reached_end:
            if progress_state is not None:
                progress_state["source_exhausted"] = True
            print(
                f"[m0-warn] Source stream for {bucket} exhausted at {seen_tokens:,} tokens "
                f"(target={max_tokens:,}).",
                flush=True,
            )
        break


def _upload_file_to_hf(
    local_path: Path,
    path_in_repo: str,
    hf_repo: str,
    hf_token: str | None,
    max_retries: int = 5,
    retry_backoff_seconds: float = 2.0,
) -> None:
    """Upload one artifact file to the private Hugging Face Hub repository with retries."""
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    for attempt in range(1, max_retries + 1):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=hf_repo,
                repo_type="dataset",
            )
            return
        except Exception as exc:
            if attempt >= max_retries:
                raise
            wait_s = min(30.0, retry_backoff_seconds * (2 ** (attempt - 1)))
            print(
                f"[m0-retry] HF upload failed for {path_in_repo} ({type(exc).__name__}: {exc}); "
                f"retrying in {wait_s:.1f}s ({attempt}/{max_retries})...",
                flush=True,
            )
            time.sleep(wait_s)


def _load_bucket_state(
    state_path: Path,
    bucket: str,
    hf_repo: str | None,
    hf_token: str | None,
) -> dict[str, Any]:
    """Load resume state from local disk or Hugging Face Hub if present."""
    if not state_path.exists() and hf_repo:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=hf_repo,
                repo_type="dataset",
                filename=f"shards/{bucket}/state.json",
                token=hf_token,
            )
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(Path(downloaded).read_text(encoding="utf-8"), encoding="utf-8")
        except Exception:
            pass

    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))

    return {
        "bucket": bucket,
        "completed": False,
        "seen_docs": 0,
        "seen_tokens": 0,
        "train_shards": [],
        "val_shards": [],
    }


def _save_and_sync_state(
    state_path: Path,
    state: dict[str, Any],
    bucket: str,
    hf_repo: str | None,
    hf_token: str | None,
) -> None:
    """Persist bucket `state.json` locally and optionally push to HF Hub."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    if hf_repo:
        _upload_file_to_hf(
            local_path=state_path,
            path_in_repo=f"shards/{bucket}/state.json",
            hf_repo=hf_repo,
            hf_token=hf_token,
        )


def prepare_bucket(
    bucket: str,
    tokenizer_path: Path,
    output_dir: Path,
    max_tokens: int,
    seq_len: int,
    shard_tokens: int,
    hf_repo: str | None = None,
    hf_token: str | None = None,
    use_json_fallback: bool = False,
    delete_after_upload: bool = True,
    deadline_monotonic: float | None = None,
) -> tuple[Path, Path]:
    """Tokenize, pack, and optionally HF-stream one corpus bucket."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    bos_id = tok.token_to_id(BOS_TOKEN)
    eos_id = tok.token_to_id(EOS_TOKEN)
    if bos_id is None:
        raise ValueError(f"{BOS_TOKEN} missing from tokenizer {tokenizer_path}")
    if eos_id is None:
        raise ValueError(f"{EOS_TOKEN} missing from tokenizer {tokenizer_path}")

    bucket_dir = output_dir / bucket
    state_path = bucket_dir / "state.json"
    state = _load_bucket_state(state_path, bucket, hf_repo=hf_repo, hf_token=hf_token)

    train_manifest_path = bucket_dir / "train" / f"{bucket}_train_manifest.json"
    val_manifest_path = bucket_dir / "val" / f"{bucket}_val_manifest.json"
    prev_tokens = int(state.get("seen_tokens", 0))
    if prev_tokens >= max_tokens or (state.get("source_exhausted") and prev_tokens > 0):
        if not train_manifest_path.exists() or not val_manifest_path.exists():
            if hf_repo:
                from huggingface_hub import hf_hub_download

                for split, out_p in (("train", train_manifest_path), ("val", val_manifest_path)):
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    dl = hf_hub_download(
                        repo_id=hf_repo,
                        repo_type="dataset",
                        filename=f"shards/{bucket}/{split}/{out_p.name}",
                        token=hf_token,
                    )
                    out_p.write_text(Path(dl).read_text(encoding="utf-8"), encoding="utf-8")
        reason = "target reached" if prev_tokens >= max_tokens else "source exhausted"
        print(f"[skip] Bucket {bucket} already done ({reason}: {prev_tokens:,} / {max_tokens:,} tokens).")
        return train_manifest_path, val_manifest_path

    # Expanding an earlier smaller run (e.g. 3B -> 20B) must clear the old completed flag.
    state["completed"] = False
    state["source_exhausted"] = False
    progress_state: dict[str, Any] = {
        "seen_docs": int(state.get("seen_docs", 0)),
        "seen_tokens": prev_tokens,
        "timed_out": False,
        "source_exhausted": False,
    }

    def _make_flush_cb(split: str) -> Any:
        def _on_flush(shard_path: Path, entry: dict[str, int | str]) -> None:
            key = f"{split}_shards"
            state.setdefault(key, []).append(entry)
            state["seen_docs"] = progress_state["seen_docs"]
            state["seen_tokens"] = progress_state["seen_tokens"]
            if hf_repo:
                _upload_file_to_hf(
                    local_path=shard_path,
                    path_in_repo=f"shards/{bucket}/{split}/{shard_path.name}",
                    hf_repo=hf_repo,
                    hf_token=hf_token,
                )
                _save_and_sync_state(state_path, state, bucket, hf_repo, hf_token)
                if delete_after_upload and shard_path.exists():
                    shard_path.unlink()
            else:
                _save_and_sync_state(state_path, state, bucket, None, None)

        return _on_flush

    stream = iter_bucket_tokens(
        bucket=bucket,
        tokenizer_path=tokenizer_path,
        max_tokens=max_tokens,
        hf_token=hf_token,
        skip_docs=int(state.get("seen_docs", 0)),
        initial_tokens=int(state.get("seen_tokens", 0)),
        use_json_fallback=use_json_fallback,
        progress_state=progress_state,
        deadline_monotonic=deadline_monotonic,
    )

    train_initial = list(state.get("train_shards", []))
    val_initial = list(state.get("val_shards", []))
    train_manifest_path, val_manifest_path = pack_stream_to_shards(
        token_docs=stream,
        output_dir=bucket_dir,
        prefix=bucket,
        eos_id=eos_id,
        bos_id=bos_id,
        seq_len=seq_len,
        shard_tokens=shard_tokens,
        on_train_shard_flushed=_make_flush_cb("train"),
        on_val_shard_flushed=_make_flush_cb("val"),
        train_start_shard_idx=len(train_initial),
        val_start_shard_idx=len(val_initial),
        train_initial_manifest=train_initial,
        val_initial_manifest=val_initial,
        fail_on_empty=True,
    )

    train_meta = json.loads(train_manifest_path.read_text(encoding="utf-8"))
    val_meta = json.loads(val_manifest_path.read_text(encoding="utf-8"))
    if train_meta["total_tokens"] <= 0 or val_meta["total_tokens"] <= 0:
        raise RuntimeError(
            f"Bucket {bucket!r} failed non-empty manifest guard: "
            f"train_tokens={train_meta['total_tokens']}, val_tokens={val_meta['total_tokens']}"
        )

    timed_out = bool(progress_state.get("timed_out", False))
    source_exhausted = bool(progress_state.get("source_exhausted", False))
    state["completed"] = (not timed_out) and (
        int(progress_state["seen_tokens"]) >= max_tokens or source_exhausted
    )
    state["source_exhausted"] = source_exhausted
    state["seen_docs"] = progress_state["seen_docs"]
    state["seen_tokens"] = progress_state["seen_tokens"]
    if hf_repo:
        _upload_file_to_hf(
            train_manifest_path,
            f"shards/{bucket}/train/{train_manifest_path.name}",
            hf_repo,
            hf_token,
        )
        _upload_file_to_hf(
            val_manifest_path,
            f"shards/{bucket}/val/{val_manifest_path.name}",
            hf_repo,
            hf_token,
        )
    _save_and_sync_state(state_path, state, bucket, hf_repo, hf_token)
    return train_manifest_path, val_manifest_path


def resolve_bucket_targets(
    bucket_arg: str,
    mix: dict[str, float],
    default_pilot_tokens: int,
    default_target_tokens: int,
    pilot_3b: bool = False,
    target_tokens: int | None = None,
    max_tokens: int | None = None,
) -> list[tuple[str, int]]:
    """Resolve `--bucket` (`all`, single name, or comma-separated names) to `(bucket, tokens)`."""
    total_budget = int(
        target_tokens
        if target_tokens is not None
        else (default_pilot_tokens if pilot_3b else default_target_tokens)
    )
    if bucket_arg.strip().lower() == "all":
        return [(name, max(1, int(round(total_budget * weight)))) for name, weight in mix.items()]

    requested = [part.strip() for part in bucket_arg.split(",") if part.strip()]
    if not requested:
        raise ValueError("--bucket must name at least one bucket or 'all'")
    unknown = [b for b in requested if b not in mix]
    if unknown:
        raise ValueError(f"Unknown bucket(s): {unknown}. Valid choices: {sorted(mix)}")
    if len(set(requested)) != len(requested):
        raise ValueError(f"Duplicate bucket in --bucket: {requested}")
    if max_tokens is not None and len(requested) != 1:
        raise ValueError("--max-tokens can only be used with a single bucket")

    return [
        (
            name,
            int(max_tokens) if max_tokens is not None else max(1, int(round(total_budget * mix[name]))),
        )
        for name in requested
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare uint16 shards for Archon data buckets.")
    parser.add_argument("--config", type=Path, default=Path("configs/archon_150m.yaml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer/tokenizer.json"))
    parser.add_argument(
        "--bucket",
        type=str,
        required=True,
        help="Single bucket name, comma-separated bucket list, or 'all'.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/shards"))
    parser.add_argument("--max-tokens", type=int, default=None, help="Override token cap for a single bucket.")
    parser.add_argument("--pilot-3b", action="store_true", help="Prepare 3B-token validation gate mix.")
    parser.add_argument("--target-tokens", type=int, default=None, help="Total tokens across all buckets.")
    parser.add_argument("--hf-repo", type=str, default=os.environ.get("ARCHON_HF_REPO"))
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--use-json-fallback", action="store_true")
    parser.add_argument("--keep-local", action="store_true", help="Do not unlink shards after HF upload.")
    parser.add_argument("--train-tokenizer", action="store_true", help="Train + verify tokenizer before packing.")
    parser.add_argument("--tokenizer-mb", type=int, default=450)
    parser.add_argument("--max-session-minutes", type=int, default=690, help="Graceful CPU exit before 12h Kaggle limit.")
    args = parser.parse_args()
    if not args.hf_token:
        try:
            from kaggle_secrets import UserSecretsClient

            args.hf_token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as exc:
            print(f"[warn] Kaggle secret HF_TOKEN unavailable ({type(exc).__name__}: {exc})", flush=True)

    raw_cfg = load_yaml_config(args.config)
    pretrain_cfg = raw_cfg["pretrain"]
    tok_cfg = raw_cfg["tokenizer"]
    mix: dict[str, float] = {k: float(v) for k, v in pretrain_cfg["mix"].items()}

    if args.hf_repo and not args.tokenizer.exists():
        try:
            from huggingface_hub import hf_hub_download

            dl_tok = hf_hub_download(
                repo_id=args.hf_repo,
                repo_type="dataset",
                filename="tokenizer/tokenizer.json",
                token=args.hf_token,
            )
            args.tokenizer.parent.mkdir(parents=True, exist_ok=True)
            args.tokenizer.write_bytes(Path(dl_tok).read_bytes())
            print(f"[m0] Reusing existing tokenizer from {args.hf_repo}/tokenizer/tokenizer.json", flush=True)
        except Exception:
            pass

    if args.train_tokenizer and not args.tokenizer.exists():
        from archon.tokenizer.check_fertility import assert_m0_tokenizer_gate
        from archon.tokenizer.train_tokenizer import (
            iter_byte_balanced_corpus,
            train_bpe_tokenizer,
            upload_tokenizer_to_hf,
        )

        tok_dir = args.tokenizer.parent
        corpus = iter_byte_balanced_corpus(
            config_path=args.config,
            target_bytes=args.tokenizer_mb * 1024 * 1024,
            hf_token=args.hf_token,
            use_json_fallback=args.use_json_fallback,
        )
        tok_path = train_bpe_tokenizer(
            corpus_iter=corpus,
            output_dir=tok_dir,
            vocab_size=int(tok_cfg["vocab_size"]),
            min_frequency=int(tok_cfg["min_frequency"]),
        )
        assert_m0_tokenizer_gate(tok_path)
        if args.hf_repo:
            upload_tokenizer_to_hf(tok_dir, hf_repo=args.hf_repo, hf_token=args.hf_token)

    buckets = resolve_bucket_targets(
        bucket_arg=args.bucket,
        mix=mix,
        default_pilot_tokens=int(pretrain_cfg["pilot_tokens"]),
        default_target_tokens=int(pretrain_cfg["target_tokens"]),
        pilot_3b=bool(args.pilot_3b),
        target_tokens=args.target_tokens,
        max_tokens=args.max_tokens,
    )

    deadline = (
        time.monotonic() + float(args.max_session_minutes) * 60.0
        if args.max_session_minutes > 0
        else None
    )
    session_timed_out = False
    for bucket_name, bucket_tokens in buckets:
        if deadline is not None and time.monotonic() >= deadline:
            session_timed_out = True
            print("[m0-exit] Session budget reached before next bucket; re-run to resume.", flush=True)
            break
        print(f"=== Preparing bucket={bucket_name} target_tokens={bucket_tokens:,} ===", flush=True)
        train_m, val_m = prepare_bucket(
            bucket=bucket_name,
            tokenizer_path=args.tokenizer,
            output_dir=args.output_dir,
            max_tokens=bucket_tokens,
            seq_len=int(pretrain_cfg["seq_len"]),
            shard_tokens=int(pretrain_cfg["shard_tokens"]),
            hf_repo=args.hf_repo,
            hf_token=args.hf_token,
            use_json_fallback=args.use_json_fallback,
            delete_after_upload=not args.keep_local,
            deadline_monotonic=deadline,
        )
        print(f"Train manifest: {train_m}", flush=True)
        print(f"Val manifest:   {val_m}", flush=True)

    summary_rows: list[dict[str, Any]] = []
    all_complete = not session_timed_out
    for bucket_name, bucket_tokens in buckets:
        st = _load_bucket_state(
            args.output_dir / bucket_name / "state.json",
            bucket_name,
            hf_repo=args.hf_repo,
            hf_token=args.hf_token,
        )
        done = bool(st.get("completed")) or int(st.get("seen_tokens", 0)) >= bucket_tokens
        if not done:
            all_complete = False
        row = {
            "bucket": bucket_name,
            "seen_tokens": int(st.get("seen_tokens", 0)),
            "target_tokens": int(bucket_tokens),
            "train_shards": len(st.get("train_shards", [])),
            "val_shards": len(st.get("val_shards", [])),
            "completed": done,
            "source_exhausted": bool(st.get("source_exhausted", False)),
        }
        summary_rows.append(row)
        print(
            f"[m0-summary] {bucket_name}: {row['seen_tokens']:,} / {row['target_tokens']:,} tokens "
            f"(train_shards={row['train_shards']}, val_shards={row['val_shards']}, completed={done})",
            flush=True,
        )

    summary_payload = {
        "all_complete": all_complete,
        "total_seen_tokens": sum(r["seen_tokens"] for r in summary_rows),
        "total_target_tokens": sum(r["target_tokens"] for r in summary_rows),
        "buckets": summary_rows,
    }
    summary_name = (
        "m0_summary.json"
        if args.bucket.strip().lower() == "all"
        else f"m0_summary_{'_'.join(b for b, _ in buckets)}.json"
    )
    summary_path = args.output_dir / summary_name
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    if args.hf_repo:
        _upload_file_to_hf(
            summary_path,
            f"shards/{summary_name}",
            args.hf_repo,
            args.hf_token,
        )
    status_label = "ALL_BUCKETS_COMPLETE" if all_complete else "RESUME_NEEDED"
    print(
        f"[m0-status] {status_label}: {summary_payload['total_seen_tokens']:,} / "
        f"{summary_payload['total_target_tokens']:,} tokens",
        flush=True,
    )


if __name__ == "__main__":
    main()
