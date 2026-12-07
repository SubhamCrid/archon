"""Train Archon's 49,152-vocab Byte-Level BPE tokenizer on UTF-8 byte-balanced corpora."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

from archon.config import load_yaml_config
from archon.data.pack_shards import iter_bucket_texts
from archon.protocol import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    build_jinja_chat_template,
)

# Keeps Devanagari combining marks (\p{M}: matras, virama, anusvara) bound to base letters (\p{L}),
# splits numbers into 1-3 digit runs, and isolates punctuation/whitespace before ByteLevel(use_regex=False).
ARCHON_PRETOKENIZE_REGEX = (
    r" ?[\p{L}\p{M}]+| ?\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"
)

MAX_TOKENIZER_LINE_CHARS = 16_384


def chunk_text_for_tokenizer(text: str, max_chars: int = MAX_TOKENIZER_LINE_CHARS) -> Iterator[str]:
    """Split oversized lines (e.g. minified JSON) cleanly so Rust BPE stack never overflows."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    for raw_line in cleaned.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if len(line) <= max_chars:
            yield line
        else:
            for start in range(0, len(line), max_chars):
                piece = line[start : start + max_chars].strip()
                if piece:
                    yield piece


def compute_byte_budgets(mix: dict[str, float], target_bytes: int) -> dict[str, int]:
    """Allocate a total UTF-8 byte budget proportionally across corpus buckets."""
    if target_bytes <= 0:
        raise ValueError("target_bytes must be positive")
    total_weight = sum(float(w) for w in mix.values())
    if total_weight <= 0:
        raise ValueError("mix weights must sum to a positive value")
    return {
        bucket: max(1, int(round(target_bytes * (float(weight) / total_weight))))
        for bucket, weight in mix.items()
    }


def iter_byte_balanced_corpus(
    config_path: Path = Path("configs/archon_150m.yaml"),
    target_bytes: int = 450 * 1024 * 1024,
    hf_token: str | None = None,
    use_json_fallback: bool = False,
) -> Iterator[str]:
    """Stream a ~450 MB UTF-8 byte-balanced sample across all verified buckets."""
    mix = {k: float(v) for k, v in load_yaml_config(config_path)["pretrain"]["mix"].items()}
    budgets = compute_byte_budgets(mix, target_bytes)

    total_yielded = 0
    for bucket, byte_cap in budgets.items():
        bucket_bytes = 0
        print(
            f"[tokenizer] Streaming {bucket} (target={byte_cap / (1024 * 1024):.1f} MiB)...",
            flush=True,
        )
        for text in iter_bucket_texts(
            bucket=bucket,
            hf_token=hf_token,
            use_json_fallback=use_json_fallback,
        ):
            encoded_len = len(text.encode("utf-8"))
            if encoded_len == 0:
                continue
            yield text
            bucket_bytes += encoded_len
            total_yielded += encoded_len
            if bucket_bytes >= byte_cap:
                break
        if bucket_bytes == 0:
            raise RuntimeError(f"Zero UTF-8 bytes yielded for tokenizer bucket {bucket!r}")
        print(
            f"[tokenizer] Collected {bucket}: {bucket_bytes / (1024 * 1024):.1f} MiB",
            flush=True,
        )

    if total_yielded == 0:
        raise RuntimeError("Tokenizer corpus stream yielded zero bytes.")


def iter_local_jsonl_or_txt(paths: list[Path]) -> Iterator[str]:
    """Yield text documents from local `.txt` or `.jsonl` (`text`/`content`) files."""
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            if path.suffix == ".jsonl":
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    val = obj.get("text") or obj.get("content") or ""
                    if val:
                        yield val
            else:
                for line in f:
                    if line.strip():
                        yield line


def train_bpe_tokenizer(
    corpus_iter: Iterator[str],
    output_dir: Path,
    vocab_size: int = 49_152,
    min_frequency: int = 2,
) -> Path:
    """Train and save a Byte-Level BPE tokenizer + HF `tokenizer_config.json`."""
    os.environ.setdefault("RUST_MIN_STACK", str(128 * 1024 * 1024))
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    # NFC keeps Devanagari base + matra combinations canonical across sources.
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(ARCHON_PRETOKENIZE_REGEX),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    # Materialize corpus to a temporary UTF-8 file first so Rust BPE trains from disk
    # without crossing Python generator / pyarrow / aiohttp GIL boundaries.
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".txt",
        prefix="archon_tok_corpus_",
        dir="/tmp" if Path("/tmp").exists() else None,
        delete=False,
    ) as tmp_f:
        tmp_path = Path(tmp_f.name)
        for doc in corpus_iter:
            for line in chunk_text_for_tokenizer(doc):
                tmp_f.write(line)
                tmp_f.write("\n")

    try:
        print(f"[tokenizer] Training BPE on {tmp_path} ({tmp_path.stat().st_size / (1024 * 1024):.1f} MiB)...", flush=True)
        tokenizer.train([str(tmp_path)], trainer=trainer)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    tok_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tok_path))

    hf_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": BOS_TOKEN,
        "eos_token": EOS_TOKEN,
        "pad_token": PAD_TOKEN,
        "unk_token": None,
        "model_max_length": 4096,
        "clean_up_tokenization_spaces": False,
        "chat_template": build_jinja_chat_template(),
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(hf_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return tok_path


def upload_tokenizer_to_hf(
    output_dir: Path,
    hf_repo: str,
    hf_token: str | None = None,
) -> None:
    """Upload `tokenizer.json` and `tokenizer_config.json` to `tokenizer/` on HF Hub."""
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        local_path = output_dir / filename
        if local_path.exists():
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=f"tokenizer/{filename}",
                repo_id=hf_repo,
                repo_type="dataset",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Archon's 49k BPE tokenizer.")
    parser.add_argument("--config", type=Path, default=Path("configs/archon_150m.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tokenizer"))
    parser.add_argument("--target-mb", type=int, default=450, help="UTF-8 corpus size in MiB.")
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--hf-repo", type=str, default=os.environ.get("ARCHON_HF_REPO"))
    parser.add_argument("--use-json-fallback", action="store_true")
    parser.add_argument("--local-files", type=Path, nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)["tokenizer"]
    corpus = (
        iter_local_jsonl_or_txt(args.local_files)
        if args.local_files
        else iter_byte_balanced_corpus(
            config_path=args.config,
            target_bytes=args.target_mb * 1024 * 1024,
            hf_token=args.hf_token,
            use_json_fallback=args.use_json_fallback,
        )
    )
    out = train_bpe_tokenizer(
        corpus_iter=corpus,
        output_dir=args.output_dir,
        vocab_size=int(cfg["vocab_size"]),
        min_frequency=int(cfg["min_frequency"]),
    )
    print(f"Saved Archon tokenizer to {out}", flush=True)
    if args.hf_repo:
        upload_tokenizer_to_hf(args.output_dir, hf_repo=args.hf_repo, hf_token=args.hf_token)
        print(f"Uploaded tokenizer artifacts to {args.hf_repo}/tokenizer/", flush=True)


if __name__ == "__main__":
    main()
