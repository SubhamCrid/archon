"""Tests for verified bucket schemas, sequence packing, bos_id, and shard callbacks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from archon.config import load_yaml_config
from archon.data.pack_shards import (
    BUCKET_SOURCES,
    SequencePacker,
    ShardWriter,
    compute_segment_ids,
    iter_bucket_texts,
    pack_stream_to_shards,
)


def test_compute_segment_ids_isolates_documents() -> None:
    eos = 2
    tokens = np.array([10, 11, eos, 20, 21, 22, eos, 30, 31], dtype=np.uint16)
    seg_ids = compute_segment_ids(tokens, eos_id=eos)
    assert seg_ids.tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2]


def test_sequence_packer_exact_shape_and_carryover() -> None:
    packer = SequencePacker(seq_len=8, eos_id=2)
    rows = packer.add_document([10, 11, 12])  # 4 tokens incl eos -> buffered
    assert rows == []
    assert packer.buffered_tokens == 4

    rows = packer.add_document([20, 21, 22, 23, 24])  # +6 = 10 tokens -> 1 row, 2 buffered
    assert len(rows) == 1
    assert rows[0].shape == (8,)
    assert rows[0].dtype == np.uint16
    assert rows[0].tolist() == [10, 11, 12, 2, 20, 21, 22, 23]
    assert packer.buffered_tokens == 2


def test_sequence_packer_prepends_bos_and_isolates_segments() -> None:
    bos, eos = 1, 2
    packer = SequencePacker(seq_len=9, eos_id=eos, bos_id=bos)
    rows = packer.add_document([10, 11])  # [1, 10, 11, 2] -> 4 tokens
    assert rows == []
    rows = packer.add_document([20, 21, 22])  # + [1, 20, 21, 22, 2] = 9 tokens -> 1 row
    assert len(rows) == 1
    assert rows[0].tolist() == [1, 10, 11, 2, 1, 20, 21, 22, 2]
    assert compute_segment_ids(rows[0], eos_id=eos).tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1]


def test_pack_stream_to_shards_creates_train_val_manifests(tmp_path: Path) -> None:
    docs = ([i + 10 for i in range(6)] for _ in range(25))
    train_manifest_path, val_manifest_path = pack_stream_to_shards(
        token_docs=docs,
        output_dir=tmp_path,
        prefix="demo",
        eos_id=2,
        bos_id=1,
        seq_len=16,
        shard_tokens=64,
        val_mod=5,
    )

    train_meta = json.loads(train_manifest_path.read_text(encoding="utf-8"))
    val_meta = json.loads(val_manifest_path.read_text(encoding="utf-8"))
    assert train_meta["total_shards"] >= 1
    assert val_meta["total_shards"] >= 1
    assert train_meta["total_tokens"] % 16 == 0
    assert val_meta["total_tokens"] % 16 == 0

    first_shard = np.load(tmp_path / "train" / train_meta["shards"][0]["file"])
    assert first_shard.dtype == np.uint16
    assert first_shard.shape[1] == 16


def test_shard_writer_callback_delete_and_resume(tmp_path: Path) -> None:
    uploaded: list[str] = []

    def _on_flush(path: Path, entry: dict[str, int | str]) -> None:
        uploaded.append(str(entry["file"]))
        path.unlink()

    writer = ShardWriter(
        output_dir=tmp_path,
        prefix="test_train",
        seq_len=4,
        shard_tokens=8,
        on_shard_flushed=_on_flush,
    )
    row = np.array([1, 2, 3, 4], dtype=np.uint16)
    writer.add_rows([row, row, row])
    manifest_path = writer.finalize()

    assert uploaded == ["test_train_00000.npy", "test_train_00001.npy"]
    assert not (tmp_path / "test_train_00000.npy").exists()
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert meta["total_tokens"] == 12

    resumed = ShardWriter(
        output_dir=tmp_path,
        prefix="test_train",
        seq_len=4,
        shard_tokens=8,
        start_shard_idx=len(meta["shards"]),
        initial_manifest=meta["shards"],
    )
    resumed.add_rows([row])
    resumed_meta = json.loads(resumed.finalize().read_text(encoding="utf-8"))
    assert resumed_meta["shards"][-1]["file"] == "test_train_00002.npy"
    assert resumed_meta["total_tokens"] == 16


def test_pack_stream_fail_on_empty(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Zero documents/tokens packed"):
        pack_stream_to_shards(
            token_docs=iter([]),
            output_dir=tmp_path,
            prefix="empty",
            eos_id=2,
            bos_id=1,
            seq_len=8,
        )


def test_bucket_sources_match_yaml_mix_and_verified_schemas() -> None:
    cfg = load_yaml_config(Path("F:/projects/AI/archon/configs/archon_150m.yaml"))
    mix_keys = set(cfg["pretrain"]["mix"].keys())
    assert set(BUCKET_SOURCES.keys()) == mix_keys

    assert BUCKET_SOURCES["hi_sangraha"][0].repo_id == "ai4bharat/sangraha"
    assert BUCKET_SOURCES["hi_sangraha"][0].load_kwargs == {"name": "verified"}
    assert BUCKET_SOURCES["hi_sangraha"][0].split == "hin"
    assert BUCKET_SOURCES["code_python_edu"][0].repo_id == "Avelina/python-edu-cleaned"
    assert BUCKET_SOURCES["hinglish"][0].text_columns == ("input", "output")
    assert all(spec.max_repeats <= 2 for spec in BUCKET_SOURCES["hinglish"])


def test_code_json_gated_fallback() -> None:
    def _fake_load(repo_id: str, split: str, streaming: bool, token: str | None, **kwargs: object):
        if repo_id == "bigcode/starcoderdata":
            raise PermissionError("401 Client Error: gated dataset access required")
        return [
            {"ext": "py", "content": "print(1)"},
            {"ext": "json", "content": '{"ok": true}'},
        ]

    texts = list(iter_bucket_texts("code_json", load_dataset_fn=_fake_load))
    assert texts == ['{"ok": true}']


def test_pack_stream_resume_with_prior_shards_allows_zero_new_docs(tmp_path: Path) -> None:
    prior = [{"file": "demo_train_00000.npy", "num_rows": 2, "seq_len": 8, "num_tokens": 16, "size_bytes": 32}]
    prior_val = [{"file": "demo_val_00000.npy", "num_rows": 1, "seq_len": 8, "num_tokens": 8, "size_bytes": 16}]
    train_m, val_m = pack_stream_to_shards(
        token_docs=iter([]),
        output_dir=tmp_path,
        prefix="demo",
        eos_id=2,
        bos_id=1,
        seq_len=8,
        train_start_shard_idx=1,
        val_start_shard_idx=1,
        train_initial_manifest=prior,
        val_initial_manifest=prior_val,
        fail_on_empty=True,
    )
    assert json.loads(train_m.read_text(encoding="utf-8"))["total_tokens"] == 16
    assert json.loads(val_m.read_text(encoding="utf-8"))["total_tokens"] == 8


def test_m0_stream_retries_transient_error_and_marks_exhausted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    import scripts.kaggle_m0_prepare as m0

    vocab = {"hello": 3, "world": 4, "archon": 5}

    class _FakeEncoded:
        def __init__(self, ids: list[int]) -> None:
            self.ids = ids

    class _FakeTokenizer:
        @classmethod
        def from_file(cls, path: str) -> "_FakeTokenizer":
            return cls()

        def encode(self, text: str, add_special_tokens: bool = False) -> _FakeEncoded:
            return _FakeEncoded([vocab[w] for w in text.split()])

    fake_mod = types.ModuleType("tokenizers")
    fake_mod.Tokenizer = _FakeTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tokenizers", fake_mod)

    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text("{}", encoding="utf-8")

    calls = {"n": 0}

    def _flaky_iter_bucket_texts(**kwargs: object):
        calls["n"] += 1
        yield "hello"
        if calls["n"] == 1:
            raise ConnectionError("transient reset")
        yield "world"
        yield "archon"

    monkeypatch.setattr(m0, "iter_bucket_texts", _flaky_iter_bucket_texts)
    state: dict[str, object] = {}
    out = list(
        m0.iter_bucket_tokens(
            bucket="en_fineweb_edu",
            tokenizer_path=tok_path,
            max_tokens=100,
            progress_state=state,
            retry_backoff_seconds=0.0,
        )
    )
    assert calls["n"] == 2
    assert out == [[3], [4], [5]]
    assert state["source_exhausted"] is True
    assert state["seen_docs"] == 3


def test_resolve_bucket_targets_and_exclusive_worker_partition() -> None:
    import scripts.kaggle_m0_prepare as m0

    cfg = load_yaml_config(Path("F:/projects/AI/archon/configs/archon_150m.yaml"))
    mix = {k: float(v) for k, v in cfg["pretrain"]["mix"].items()}

    all_targets = dict(
        m0.resolve_bucket_targets(
            bucket_arg="all",
            mix=mix,
            default_pilot_tokens=3_000_000_000,
            default_target_tokens=20_000_000_000,
        )
    )
    assert sum(all_targets.values()) == 20_000_000_000

    worker_groups = [
        "en_fineweb_edu,hinglish",
        "hi_sangraha",
        "en_cosmopedia,code_json",
        "hi_fineweb2,code_python_edu",
    ]
    seen_buckets: list[str] = []
    for grp in worker_groups:
        resolved = m0.resolve_bucket_targets(
            bucket_arg=grp,
            mix=mix,
            default_pilot_tokens=3_000_000_000,
            default_target_tokens=20_000_000_000,
            target_tokens=20_000_000_000,
        )
        for name, toks in resolved:
            assert toks == all_targets[name]
            seen_buckets.append(name)

    # Strictly disjoint & exhaustive across all 7 buckets.
    assert len(seen_buckets) == len(set(seen_buckets)) == len(mix)
    assert set(seen_buckets) == set(mix.keys())

    with pytest.raises(ValueError, match="Unknown bucket"):
        m0.resolve_bucket_targets("no_such_bucket", mix, 3_000_000_000, 20_000_000_000)

    with pytest.raises(ValueError, match="Duplicate bucket"):
        m0.resolve_bucket_targets("hi_sangraha,hi_sangraha", mix, 3_000_000_000, 20_000_000_000)
