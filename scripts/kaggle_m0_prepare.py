"""Kaggle CPU runner for Milestone M0: tokenize and pack one corpus bucket into uint16 shards."""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator
from pathlib import Path

from archon.config import load_yaml_config
from archon.data.pack_shards import pack_stream_to_shards
from archon.protocol import EOS_TOKEN

BUCKET_SOURCES: dict[str, tuple[str, dict[str, str], str]] = {
    "en_fineweb_edu": ("HuggingFaceFW/fineweb-edu", {"name": "sample-10BT"}, "text"),
    "en_cosmopedia": ("HuggingFaceTB/smollm-corpus", {"name": "cosmopedia-v2"}, "text"),
    "hi_sangraha": ("ai4bharat/sangraha", {"data_dir": "verified/hin"}, "text"),
    "hi_fineweb2": ("HuggingFaceFW/fineweb-2", {"name": "hin_Deva"}, "text"),
    "hinglish": ("Abhishekcr448/Hinglish-Everyday-Conversations-1M", {}, "text"),
    "code_python_edu": ("HuggingFaceTB/smollm-corpus", {"name": "python-edu"}, "text"),
    "code_json": ("bigcode/starcoderdata", {"data_dir": "json"}, "content"),
}


def iter_bucket_tokens(
    bucket: str,
    tokenizer_path: Path,
    max_tokens: int,
    hf_token: str | None = None,
) -> Iterator[list[int]]:
    """Stream raw text for a bucket and yield token ID lists up to `max_tokens`."""
    from datasets import load_dataset
    from tokenizers import Tokenizer

    if bucket not in BUCKET_SOURCES:
        raise ValueError(f"Unknown bucket {bucket!r}. Choices: {sorted(BUCKET_SOURCES)}")

    repo_id, kwargs, col = BUCKET_SOURCES[bucket]
    tok = Tokenizer.from_file(str(tokenizer_path))
    ds = load_dataset(repo_id, split="train", streaming=True, token=hf_token, **kwargs)

    seen_tokens = 0
    for row in ds:
        text = row.get(col)
        if not isinstance(text, str) or not text.strip():
            continue
        ids = tok.encode(text, add_special_tokens=False).ids
        if not ids:
            continue
        yield ids
        seen_tokens += len(ids) + 1
        if seen_tokens >= max_tokens:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare uint16 shards for an Archon data bucket.")
    parser.add_argument("--config", type=Path, default=Path("configs/archon_150m.yaml"))
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--bucket", type=str, required=True, choices=sorted(BUCKET_SOURCES))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/shards"))
    parser.add_argument("--max-tokens", type=int, default=1_000_000_000)
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    from tokenizers import Tokenizer

    cfg = load_yaml_config(args.config)["pretrain"]
    tok = Tokenizer.from_file(str(args.tokenizer))
    eos_id = tok.token_to_id(EOS_TOKEN)
    if eos_id is None:
        raise ValueError(f"{EOS_TOKEN} missing from tokenizer {args.tokenizer}")

    stream = iter_bucket_tokens(
        bucket=args.bucket,
        tokenizer_path=args.tokenizer,
        max_tokens=args.max_tokens,
        hf_token=args.hf_token,
    )
    train_manifest, val_manifest = pack_stream_to_shards(
        token_docs=stream,
        output_dir=args.output_dir / args.bucket,
        prefix=args.bucket,
        eos_id=eos_id,
        seq_len=int(cfg["seq_len"]),
        shard_tokens=int(cfg["shard_tokens"]),
    )
    print(f"Train manifest: {train_manifest}")
    print(f"Val manifest:   {val_manifest}")


if __name__ == "__main__":
    main()
