"""Tests for Archon tokenizer regex, Devanagari matra integrity, and byte balancing."""

from __future__ import annotations

from pathlib import Path

from archon.config import load_yaml_config
from archon.tokenizer.check_fertility import MATRA_INTEGRITY_WORDS, find_severed_matra_tokens
from archon.tokenizer.train_tokenizer import (
    ARCHON_PRETOKENIZE_REGEX,
    chunk_text_for_tokenizer,
    compute_byte_budgets,
)


def test_chunk_text_for_tokenizer_caps_line_length() -> None:
    chunks = list(chunk_text_for_tokenizer("a" * 25 + "\n\n" + "b" * 10, max_chars=10))
    assert chunks == ["a" * 10, "a" * 10, "a" * 5, "b" * 10]


def test_pretokenize_regex_preserves_devanagari_matra_binding() -> None:
    assert r"[\p{L}\p{M}]+" in ARCHON_PRETOKENIZE_REGEX
    assert r"\p{N}{1,3}" in ARCHON_PRETOKENIZE_REGEX
    assert find_severed_matra_tokens(MATRA_INTEGRITY_WORDS) == []
    # Standalone matra token (e.g. from broken GPT-2 \p{L}+ split) must be flagged.
    assert find_severed_matra_tokens(["क", "ी"]) == ["ी"]


def test_compute_byte_budgets_balances_corpus() -> None:
    cfg = load_yaml_config(Path("F:/projects/AI/archon/configs/archon_150m.yaml"))
    mix = {k: float(v) for k, v in cfg["pretrain"]["mix"].items()}
    target = 450 * 1024 * 1024
    budgets = compute_byte_budgets(mix, target_bytes=target)

    assert set(budgets.keys()) == set(mix.keys())
    assert abs(sum(budgets.values()) - target) <= len(mix)
    assert budgets["hinglish"] < budgets["en_fineweb_edu"]
    assert budgets["hi_sangraha"] > budgets["code_json"]
