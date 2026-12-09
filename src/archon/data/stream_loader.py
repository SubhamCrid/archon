"""Streaming shard loader for Archon pretraining with bounded `/tmp` cache and resume.

Prefetches `.npy` shards across all buckets from Hugging Face Hub (or a local
directory) into `/tmp/archon_cache/`, yields fixed `(B, 4096)` or Stage-1
`(2B, 2048)` `uint16` batches according to `pretrain.mix`, and deletes each
consumed shard immediately.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class BucketCursor:
    """Tracks read progress within one bucket's shard list."""

    shard_idx: int = 0
    row_idx: int = 0
    epoch: int = 0

    def to_dict(self) -> dict[str, int]:
        return {"shard_idx": self.shard_idx, "row_idx": self.row_idx, "epoch": self.epoch}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BucketCursor:
        return cls(
            shard_idx=int(raw.get("shard_idx", 0)),
            row_idx=int(raw.get("row_idx", 0)),
            epoch=int(raw.get("epoch", 0)),
        )


class ShardStreamLoader:
    """Weighted multi-bucket `.npy` shard streamer with exact cursor serialization."""

    def __init__(
        self,
        mix: dict[str, float],
        split: str = "train",
        hf_repo: str | None = None,
        hf_token: str | None = None,
        local_source_dir: Path | None = None,
        cache_dir: Path = Path("/tmp/archon_cache"),
        prefetch_shards: int = 8,
        seed: int = 42,
        delete_consumed_shard: bool = True,
    ) -> None:
        if not mix:
            raise ValueError("mix must not be empty")
        if hf_repo is None and local_source_dir is None:
            raise ValueError("Either hf_repo or local_source_dir must be provided")

        self.buckets = list(mix.keys())
        raw_weights = np.array([float(mix[b]) for b in self.buckets], dtype=np.float64)
        if np.any(raw_weights < 0) or raw_weights.sum() <= 0:
            raise ValueError(f"Invalid mix weights: {mix}")
        self.weights = raw_weights / raw_weights.sum()

        self.split = split
        self.hf_repo = hf_repo
        self.hf_token = hf_token
        self.local_source_dir = Path(local_source_dir) if local_source_dir is not None else None
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if hf_repo is not None:
            (self.cache_dir / "_hf_dl").mkdir(parents=True, exist_ok=True)
        self.prefetch_shards = max(1, int(prefetch_shards))
        self.delete_consumed_shard = delete_consumed_shard

        self._rng = np.random.default_rng(seed)
        self.tokens_consumed = 0
        self.step = 0

        self.manifests: dict[str, list[dict[str, Any]]] = {}
        self.cursors: dict[str, BucketCursor] = {}
        self._active_arrays: dict[str, np.ndarray] = {}
        self._active_paths: dict[str, Path] = {}
        self._prefetch_futures: dict[tuple[str, int], Future[Path]] = {}
        self._executor = ThreadPoolExecutor(max_workers=min(8, self.prefetch_shards))

        for bucket in self.buckets:
            manifest = self._load_manifest(bucket)
            shards = list(manifest.get("shards", []))
            if not shards:
                raise RuntimeError(f"Bucket {bucket!r} ({split}) has zero shards in manifest.")
            self.manifests[bucket] = shards
            self.cursors[bucket] = BucketCursor()

        if self.prefetch_shards > 1:
            self._prewarm_next_shards()

    def _prewarm_next_shards(self) -> None:
        """Schedule initial/upcoming shard downloads across buckets without blocking."""
        for bucket in self.buckets:
            if len(self._prefetch_futures) >= self.prefetch_shards:
                break
            if bucket not in self._active_arrays:
                idx = self.cursors[bucket].shard_idx % len(self.manifests[bucket])
                self._schedule_prefetch(bucket, idx)

    def _manifest_relpath(self, bucket: str) -> str:
        return f"shards/{bucket}/{self.split}/{bucket}_{self.split}_manifest.json"

    def _shard_relpath(self, bucket: str, filename: str) -> str:
        return f"shards/{bucket}/{self.split}/{filename}"

    def _load_manifest(self, bucket: str) -> dict[str, Any]:
        if self.local_source_dir is not None:
            local_manifest = self.local_source_dir / bucket / self.split / f"{bucket}_{self.split}_manifest.json"
            if local_manifest.exists():
                return json.loads(local_manifest.read_text(encoding="utf-8"))

        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=self.hf_repo,
            repo_type="dataset",
            filename=self._manifest_relpath(bucket),
            token=self.hf_token,
        )
        return json.loads(Path(downloaded).read_text(encoding="utf-8"))

    def _stage_shard_to_cache(self, bucket: str, shard_idx: int) -> Path:
        shards = self.manifests[bucket]
        entry = shards[shard_idx % len(shards)]
        filename = str(entry["file"])
        target_path = self.cache_dir / f"{bucket}_{self.split}_{filename}"
        if target_path.exists():
            return target_path

        if self.local_source_dir is not None:
            src_path = self.local_source_dir / bucket / self.split / filename
            if src_path.exists():
                shutil.copy2(src_path, target_path)
                return target_path

        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=self.hf_repo,
            repo_type="dataset",
            filename=self._shard_relpath(bucket, filename),
            token=self.hf_token,
            local_dir=str(self.cache_dir / "_hf_dl"),
        )
        dl_path = Path(downloaded)
        if dl_path != target_path:
            shutil.move(str(dl_path), str(target_path))
        return target_path

    def _schedule_prefetch(self, bucket: str, shard_idx: int) -> None:
        key = (bucket, shard_idx)
        if key not in self._prefetch_futures and len(self._prefetch_futures) < self.prefetch_shards:
            self._prefetch_futures[key] = self._executor.submit(
                self._stage_shard_to_cache, bucket, shard_idx
            )

    def _load_shard_for_bucket(self, bucket: str) -> np.ndarray:
        cursor = self.cursors[bucket]
        shards = self.manifests[bucket]
        idx = cursor.shard_idx % len(shards)
        key = (bucket, idx)

        if key in self._prefetch_futures:
            local_path = self._prefetch_futures.pop(key).result()
        else:
            local_path = self._stage_shard_to_cache(bucket, idx)

        arr = np.load(local_path)
        if arr.dtype != np.uint16:
            arr = arr.astype(np.uint16)

        self._active_arrays[bucket] = arr
        self._active_paths[bucket] = local_path

        # Immediately prefetch the next shard for this bucket into /tmp/archon_cache/.
        next_idx = (idx + 1) % len(shards)
        self._schedule_prefetch(bucket, next_idx)
        return arr

    def _release_bucket_shard(self, bucket: str) -> None:
        self._active_arrays.pop(bucket, None)
        path = self._active_paths.pop(bucket, None)
        if self.delete_consumed_shard and path is not None and path.exists():
            path.unlink()

    def _next_row(self, bucket: str) -> np.ndarray:
        cursor = self.cursors[bucket]
        arr = self._active_arrays.get(bucket)
        if arr is None:
            arr = self._load_shard_for_bucket(bucket)

        if cursor.row_idx >= arr.shape[0]:
            self._release_bucket_shard(bucket)
            cursor.shard_idx += 1
            if cursor.shard_idx >= len(self.manifests[bucket]):
                cursor.shard_idx = 0
                cursor.epoch += 1
            cursor.row_idx = 0
            arr = self._load_shard_for_bucket(bucket)

        row = arr[cursor.row_idx]
        cursor.row_idx += 1

        if cursor.row_idx >= arr.shape[0]:
            self._release_bucket_shard(bucket)
            cursor.shard_idx += 1
            if cursor.shard_idx >= len(self.manifests[bucket]):
                cursor.shard_idx = 0
                cursor.epoch += 1
            cursor.row_idx = 0

        return row

    def next_batch(self, batch_size_4096: int, target_seq_len: int = 4096) -> np.ndarray:
        """Sample one global/microbatch of `uint16` rows and optionally reshape to 2048.

        Canonical shards are `(N, 4096)`. When `target_seq_len=2048` (Stage 1 curriculum),
        `(B, 4096)` is reshaped to `(2B, 2048)` preserving the exact token budget.
        """
        if target_seq_len not in (2048, 4096):
            raise ValueError(f"target_seq_len must be 2048 or 4096, got {target_seq_len}")

        chosen_indices = self._rng.choice(len(self.buckets), size=batch_size_4096, p=self.weights)
        rows = [self._next_row(self.buckets[int(i)]) for i in chosen_indices]
        batch = np.stack(rows, axis=0)
        self.tokens_consumed += int(batch.size)
        self.step += 1

        if target_seq_len == 2048:
            return batch.reshape(batch.shape[0] * 2, 2048)
        return batch

    def state_dict(self) -> dict[str, Any]:
        """Serialize loader state for deterministic Orbax+HF checkpoint resume."""
        return {
            "step": self.step,
            "tokens_consumed": self.tokens_consumed,
            "rng_state": self._rng.bit_generator.state,
            "cursors": {b: c.to_dict() for b, c in self.cursors.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore bucket cursors and RNG state to resume seamlessly."""
        for bucket in list(self._active_arrays.keys()):
            self._release_bucket_shard(bucket)
        for fut in self._prefetch_futures.values():
            fut.cancel()
        self._prefetch_futures.clear()

        self.step = int(state["step"])
        self.tokens_consumed = int(state["tokens_consumed"])
        self._rng.bit_generator.state = state["rng_state"]
        raw_cursors = state["cursors"]
        for bucket, cur in raw_cursors.items():
            if bucket in self.cursors:
                self.cursors[bucket] = BucketCursor.from_dict(cur)
        if self.prefetch_shards > 1:
            self._prewarm_next_shards()

    def close(self) -> None:
        """Release cached shard files and shut down prefetch worker threads."""
        for bucket in list(self._active_arrays.keys()):
            self._release_bucket_shard(bucket)
        self._executor.shutdown(wait=False)
