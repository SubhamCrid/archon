"""Tests for sequence packing, segment IDs, and uint16 shard writing."""

import json
from pathlib import Path

import numpy as np

from archon.data.pack_shards import (
    SequencePacker,
    compute_segment_ids,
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


def test_pack_stream_to_shards_creates_train_val_manifests(tmp_path: Path) -> None:
    docs = ([i + 10 for i in range(6)] for _ in range(25))
    train_manifest_path, val_manifest_path = pack_stream_to_shards(
        token_docs=docs,
        output_dir=tmp_path,
        prefix="demo",
        eos_id=2,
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
