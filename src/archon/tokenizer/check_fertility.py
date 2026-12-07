"""Tokenizer fertility, Devanagari matra integrity, and M0 gate verification."""

from __future__ import annotations

import argparse
import unicodedata
from collections.abc import Iterable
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

MATRA_INTEGRITY_WORDS: tuple[str, ...] = ("की", "में", "है", "द्विभाषी")


def find_severed_matra_tokens(pretokens: Iterable[str]) -> list[str]:
    """Return any pre-token pieces that begin with a standalone Unicode combining mark."""
    severed: list[str] = []
    for piece in pretokens:
        stripped = piece.lstrip()
        if stripped and unicodedata.category(stripped[0]).startswith("M"):
            severed.append(piece)
    return severed


def check_matra_integrity(tokenizer_path: Path) -> list[str]:
    """Verify the tokenizer's pre-tokenizer does not sever Devanagari matras."""
    from tokenizers import Tokenizer, decoders

    tok = Tokenizer.from_file(str(tokenizer_path))
    if tok.pre_tokenizer is None:
        return []

    byte_decoder = decoders.ByteLevel()
    severed_all: list[str] = []
    probes = [*MATRA_INTEGRITY_WORDS, DEFAULT_PROBES["hindi_devanagari"]]
    for text in probes:
        raw_pieces = [piece for piece, _offsets in tok.pre_tokenizer.pre_tokenize_str(text)]
        decoded_pieces = [byte_decoder.decode([p]) for p in raw_pieces]
        severed_all.extend(find_severed_matra_tokens(decoded_pieces))
    return severed_all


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


def assert_m0_tokenizer_gate(
    tokenizer_path: Path,
    max_hindi_tpw: float = 2.2,
) -> dict[str, dict[str, float | int | bool]]:
    """Enforce the M0 tokenizer pass gate defined in `START_TO_END_PLAYBOOK.md`."""
    from tokenizers import Tokenizer

    report = inspect_tokenizer(tokenizer_path)
    for label, stats in report.items():
        if not stats["roundtrip_ok"]:
            raise AssertionError(f"Roundtrip failed for {label}: {stats}")

    hi_tpw = float(report["hindi_devanagari"]["tokens_per_word"])
    if hi_tpw > max_hindi_tpw:
        raise AssertionError(
            f"Hindi tokens_per_word={hi_tpw} exceeds M0 gate threshold {max_hindi_tpw}"
        )

    severed = check_matra_integrity(tokenizer_path)
    if severed:
        raise AssertionError(f"Devanagari matra severing detected in pre-tokens: {severed}")

    # Verify each benchmark matra word roundtrips cleanly without replacement glyphs.
    tok = Tokenizer.from_file(str(tokenizer_path))
    for word in MATRA_INTEGRITY_WORDS:
        ids = tok.encode(word, add_special_tokens=False).ids
        if tok.decode(ids, skip_special_tokens=False) != word or "\ufffd" in tok.decode(ids):
            raise AssertionError(f"Matra probe {word!r} failed clean roundtrip (ids={ids})")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Archon tokenizer fertility.")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="Enforce M0 pass gate thresholds.")
    parser.add_argument("--max-hindi-tpw", type=float, default=2.2)
    args = parser.parse_args()

    report = (
        assert_m0_tokenizer_gate(args.tokenizer, max_hindi_tpw=args.max_hindi_tpw)
        if args.strict
        else inspect_tokenizer(args.tokenizer)
    )
    for label, stats in report.items():
        print(f"[{label}] {stats}")


if __name__ == "__main__":
    main()
