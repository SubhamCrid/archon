"""Tokenizer fertility and roundtrip sanity verification for Archon."""

from __future__ import annotations

import argparse
from pathlib import Path

from archon.protocol import SPECIAL_TOKENS, format_tool_call

DEFAULT_PROBES: dict[str, str] = {
    "english": (
        "Archon is a compact bilingual assistant designed to search live websites "
        "and synthesize accurate answers using structured JSON function calls."
    ),
    "hindi_devanagari": (
        "आर्कन एक द्विभाषी सहायक है जो ताज़ा जानकारी खोजने और वेबसाइट पढ़ने के बाद "
        "सटीक और भरोसेमंद उत्तर देने के लिए बनाया गया है।"
    ),
    "hinglish": (
        "Bhai aaj ka latest weather aur RBI repo rate search karke batao, "
        "aur agar webpage pe detail mile toh summary Hinglish mein dena."
    ),
    "json_tool": format_tool_call(
        "web_search",
        {"query": "latest RBI repo rate 2026", "max_results": 5},
    ),
}


def inspect_tokenizer(tokenizer_path: Path) -> dict[str, dict[str, float | int | bool]]:
    """Verify atomic special tokens, lossless roundtrip, and fertility per script."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tok.get_vocab_size()
    if vocab_size > 65_535:
        raise ValueError(f"vocab_size={vocab_size} overflows uint16 shard storage")

    for sp in SPECIAL_TOKENS:
        ids = tok.encode(sp, add_special_tokens=False).ids
        if len(ids) != 1:
            raise AssertionError(f"Special token {sp!r} split into {len(ids)} tokens: {ids}")

    report: dict[str, dict[str, float | int | bool]] = {}
    for label, text in DEFAULT_PROBES.items():
        enc = tok.encode(text, add_special_tokens=False)
        decoded = tok.decode(enc.ids, skip_special_tokens=False)
        words = max(1, len(text.split()))
        report[label] = {
            "tokens": len(enc.ids),
            "words": words,
            "tokens_per_word": round(len(enc.ids) / words, 3),
            "chars_per_token": round(len(text) / max(1, len(enc.ids)), 3),
            "roundtrip_ok": decoded == text,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Archon tokenizer fertility.")
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()

    report = inspect_tokenizer(args.tokenizer)
    for label, stats in report.items():
        print(f"[{label}] {stats}")


if __name__ == "__main__":
    main()
