"""Tests for ShardStreamLoader cache cleanup, 2048/4096 curriculum, and cursor resume."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from archon.data.pack_shards import pack_stream_to_shards
from archon.data.stream_loader import ShardStreamLoader


def _create_dummy_shards(root: Path, bucket: str, fill_offset: int) -> None:
    docs = ([fill_offset + (i % 50) for i in range(512)] for _ in range(32))
    pack_stream_to_shards(
        token_docs=docs,
        output_dir=root / bucket,
        prefix=bucket,
        eos_id=2,
        bos_id=1,
        seq_len=4096,
        shard_tokens=4096 * 2,  # 2 rows per shard -> tests multi-shard rotation & delete
        val_mod=0,
    )


def test_stream_loader_curriculum_cleanup_and_resume(tmp_path: Path) -> None:
    src_dir = tmp_path / "source"
    cache_dir = tmp_path / "cache"
    _create_dummy_shards(src_dir, "en_fineweb_edu", 10)
    _create_dummy_shards(src_dir, "hi_sangraha", 100)

    mix = {"en_fineweb_edu": 0.6, "hi_sangraha": 0.4}
    loader = ShardStreamLoader(
        mix=mix,
        split="train",
        local_source_dir=src_dir,
        cache_dir=cache_dir,
        prefetch_shards=1,
        seed=7,
        delete_consumed_shard=True,
    )
    try:
        b1 = loader.next_batch(batch_size_4096=2, target_seq_len=2048)
        assert b1.shape == (4, 2048)
        assert b1.dtype == np.uint16
        assert loader.tokens_consumed == 8192

        saved_state = loader.state_dict()
        expected_next = loader.next_batch(batch_size_4096=2, target_seq_len=4096)
        assert expected_next.shape == (2, 4096)

        # Consume several shards and verify cache_dir stays bounded (old shards unlinked).
        for _ in range(6):
            loader.next_batch(batch_size_4096=2, target_seq_len=4096)
        cached_files = list(cache_dir.glob("*.npy"))
        assert len(cached_files) <= 2
    finally:
        loader.close()

    # Re-create loader and verify exact mid-stream resume from saved_state.
    resumed = ShardStreamLoader(
        mix=mix,
        split="train",
        local_source_dir=src_dir,
        cache_dir=cache_dir,
        prefetch_shards=1,
        seed=999,
        delete_consumed_shard=True,
    )
    try:
        resumed.load_state_dict(saved_state)
        actual_next = resumed.next_batch(batch_size_4096=2, target_seq_len=4096)
        assert np.array_equal(actual_next, expected_next)
    finally:
        resumed.close()


def test_stream_loader_prewarm_prefetch_8_resume_parity(tmp_path: Path) -> None:
    src_dir = tmp_path / "source"
    cache_dir = tmp_path / "cache"
    _create_dummy_shards(src_dir, "en_fineweb_edu", 10)
    _create_dummy_shards(src_dir, "hi_sangraha", 100)
    _create_dummy_shards(src_dir, "hinglish", 200)

    mix = {"en_fineweb_edu": 0.5, "hi_sangraha": 0.3, "hinglish": 0.2}
    loader = ShardStreamLoader(
        mix=mix,
        split="train",
        local_source_dir=src_dir,
        cache_dir=cache_dir,
        prefetch_shards=8,
        seed=19,
        delete_consumed_shard=True,
    )
    try:
        assert loader.prefetch_shards == 8
        _ = loader.next_batch(batch_size_4096=2, target_seq_len=2048)
        saved_state = loader.state_dict()
        expected_next = loader.next_batch(batch_size_4096=2, target_seq_len=4096)
    finally:
        loader.close()

    resumed = ShardStreamLoader(
        mix=mix,
        split="train",
        local_source_dir=src_dir,
        cache_dir=cache_dir,
        prefetch_shards=8,
        seed=99,
        delete_consumed_shard=True,
    )
    try:
        resumed.load_state_dict(saved_state)
        actual_next = resumed.next_batch(batch_size_4096=2, target_seq_len=4096)
        assert np.array_equal(actual_next, expected_next)
    finally:
        resumed.close()
