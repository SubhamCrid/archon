"""Pack tokenized documents into fixed-shape `uint16` shards for TPU pretraining.

Each row has fixed shape `(seq_len,)` (`4096` by default) with documents separated by
`eos_id`. Segment IDs for cross-document attention masking are reconstructed in JAX
directly from `eos_id` with zero extra disk overhead.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def compute_segment_ids(tokens: np.ndarray, eos_id: int) -> np.ndarray:
    """Compute per-token document segment IDs from EOS boundaries.

    Each document (including its terminating `eos_id`) shares one integer segment ID.
    """
    is_eos = (tokens == eos_id).astype(np.int32)
    return np.cumsum(is_eos, axis=-1) - is_eos


@dataclass
class SequencePacker:
    """Concatenate variable-length token streams into fixed `(seq_len,)` uint16 rows."""

    seq_len: int
    eos_id: int

    def __post_init__(self) -> None:
        if self.seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if not (0 <= self.eos_id <= 65_535):
            raise ValueError("eos_id must fit in uint16")
        self._buffer: list[int] = []

    def add_document(self, token_ids: Iterable[int]) -> list[np.ndarray]:
        """Append one document + `eos_id` and emit any full `seq_len` rows."""
        self._buffer.extend(int(t) for t in token_ids)
        self._buffer.append(self.eos_id)

        rows: list[np.ndarray] = []
        while len(self._buffer) >= self.seq_len:
            chunk = np.asarray(self._buffer[: self.seq_len], dtype=np.uint16)
            rows.append(chunk)
            del self._buffer[: self.seq_len]
        return rows

    @property
    def buffered_tokens(self) -> int:
        """Number of trailing tokens waiting in the pack buffer."""
        return len(self._buffer)


class ShardWriter:
    """Write packed `(seq_len,)` uint16 rows into bounded binary `.npy` shards."""

    def __init__(
        self,
        output_dir: Path,
        prefix: str,
        seq_len: int = 4096,
        shard_tokens: int = 100_000_000,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.seq_len = seq_len
        self.rows_per_shard = max(1, shard_tokens // seq_len)

        self._rows: list[np.ndarray] = []
        self._shard_idx = 0
        self.manifest: list[dict[str, int | str]] = []

    def add_rows(self, rows: Iterable[np.ndarray]) -> None:
        """Buffer packed rows and flush completed shards automatically."""
        for row in rows:
            if row.shape != (self.seq_len,) or row.dtype != np.uint16:
                raise ValueError(f"Expected (({self.seq_len},), uint16), got {row.shape}, {row.dtype}")
            self._rows.append(row)
            if len(self._rows) >= self.rows_per_shard:
                self.flush()

    def flush(self) -> Path | None:
        """Write buffered rows to the next `.npy` shard file."""
        if not self._rows:
            return None
        arr = np.stack(self._rows, axis=0)
        filename = f"{self.prefix}_{self._shard_idx:05d}.npy"
        out_path = self.output_dir / filename
        np.save(out_path, arr)
        self.manifest.append(
            {
                "file": filename,
                "num_rows": int(arr.shape[0]),
                "seq_len": self.seq_len,
                "num_tokens": int(arr.size),
                "size_bytes": int(out_path.stat().st_size),
            }
        )
        self._rows.clear()
        self._shard_idx += 1
        return out_path

    def finalize(self) -> Path:
        """Flush trailing rows and write `<prefix>_manifest.json`."""
        self.flush()
        manifest_path = self.output_dir / f"{self.prefix}_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "prefix": self.prefix,
                    "total_shards": len(self.manifest),
                    "total_tokens": sum(int(m["num_tokens"]) for m in self.manifest),
                    "shards": self.manifest,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return manifest_path


def pack_stream_to_shards(
    token_docs: Iterator[Iterable[int]],
    output_dir: Path,
    prefix: str,
    eos_id: int,
    seq_len: int = 4096,
    shard_tokens: int = 100_000_000,
    val_mod: int = 200,
) -> tuple[Path, Path]:
    """Deterministically split a document stream into train/val uint16 shards."""
    train_packer = SequencePacker(seq_len=seq_len, eos_id=eos_id)
    val_packer = SequencePacker(seq_len=seq_len, eos_id=eos_id)
    train_writer = ShardWriter(output_dir / "train", f"{prefix}_train", seq_len, shard_tokens)
    val_writer = ShardWriter(output_dir / "val", f"{prefix}_val", seq_len, shard_tokens)

    for idx, doc in enumerate(token_docs):
        if val_mod > 0 and (idx % val_mod == 0):
            val_writer.add_rows(val_packer.add_document(doc))
        else:
            train_writer.add_rows(train_packer.add_document(doc))

    return train_writer.finalize(), val_writer.finalize()
