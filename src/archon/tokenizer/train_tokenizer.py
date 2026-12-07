"""Train Archon's 49,152-vocab Byte-Level BPE tokenizer on balanced corpora."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from archon.config import load_yaml_config
from archon.protocol import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    build_jinja_chat_template,
)


def iter_balanced_corpus(
    hf_token: str | None = None,
    max_docs_per_bucket: int = 150_000,
) -> Iterator[str]:
    """Stream a balanced English + Devanagari Hindi + Hinglish + Code/JSON sample."""
    from datasets import load_dataset

    sources: list[tuple[str, dict[str, str], str, int]] = [
        ("HuggingFaceFW/fineweb-edu", {"name": "sample-10BT"}, "text", max_docs_per_bucket),
        ("ai4bharat/sangraha", {"data_dir": "verified/hin"}, "text", max_docs_per_bucket),
        ("Abhishekcr448/Hinglish-Everyday-Conversations-1M", {}, "text", max_docs_per_bucket // 2),
        ("HuggingFaceTB/smollm-corpus", {"name": "python-edu"}, "text", max_docs_per_bucket // 2),
        ("bigcode/starcoderdata", {"data_dir": "json"}, "content", max_docs_per_bucket // 2),
    ]

    for repo_id, kwargs, col, limit in sources:
        ds = load_dataset(repo_id, split="train", streaming=True, token=hf_token, **kwargs)
        for idx, row in enumerate(ds):
            if idx >= limit:
                break
            text = row.get(col)
            if isinstance(text, str) and text.strip():
                yield text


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
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    # NFC keeps Devanagari base + matra combinations canonical across sources.
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(corpus_iter, trainer=trainer)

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Archon's 49k BPE tokenizer.")
    parser.add_argument("--config", type=Path, default=Path("configs/archon_150m.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tokenizer"))
    parser.add_argument("--max-docs", type=int, default=150_000)
    parser.add_argument("--hf-token", type=str, default=None)
    parser.add_argument("--local-files", type=Path, nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)["tokenizer"]
    corpus = (
        iter_local_jsonl_or_txt(args.local_files)
        if args.local_files
        else iter_balanced_corpus(hf_token=args.hf_token, max_docs_per_bucket=args.max_docs)
    )
    out = train_bpe_tokenizer(
        corpus_iter=corpus,
        output_dir=args.output_dir,
        vocab_size=int(cfg["vocab_size"]),
        min_frequency=int(cfg["min_frequency"]),
    )
    print(f"Saved Archon tokenizer to {out}")


if __name__ == "__main__":
    main()
