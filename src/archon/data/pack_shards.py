"""Verified pretraining sources and `uint16` shard packing for Archon.

Each packed row has fixed shape `(seq_len,)` (`4096` by default) with documents
bounded by optional `bos_id` at start and `eos_id` at end. Segment IDs for
cross-document attention masking are reconstructed directly from `eos_id`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DatasetSourceSpec:
    """Verified Hugging Face streaming dataset specification."""

    repo_id: str
    load_kwargs: dict[str, Any] = field(default_factory=dict)
    split: str = "train"
    text_columns: tuple[str, ...] = ("text",)
    filter_eq: tuple[tuple[str, str], ...] = ()
    max_repeats: int = 1


# Verified against Hugging Face schemas in HANDOFF.md & CONSTRAINTS_AND_REALITY.md.
BUCKET_SOURCES: dict[str, tuple[DatasetSourceSpec, ...]] = {
    "en_fineweb_edu": (
        DatasetSourceSpec(
            repo_id="HuggingFaceFW/fineweb-edu",
            load_kwargs={"name": "sample-10BT"},
            split="train",
            text_columns=("text",),
        ),
    ),
    "en_cosmopedia": (
        DatasetSourceSpec(
            repo_id="HuggingFaceTB/smollm-corpus",
            load_kwargs={"name": "cosmopedia-v2"},
            split="train",
            text_columns=("text",),
        ),
    ),
    "hi_sangraha": (
        DatasetSourceSpec(
            repo_id="ai4bharat/sangraha",
            load_kwargs={"name": "verified"},
            split="hin",
            text_columns=("text",),
        ),
    ),
    "hi_fineweb2": (
        DatasetSourceSpec(
            repo_id="HuggingFaceFW/fineweb-2",
            load_kwargs={"name": "hin_Deva"},
            split="train",
            text_columns=("text",),
        ),
    ),
    "hinglish": (
        DatasetSourceSpec(
            repo_id="Abhishekcr448/Hinglish-Everyday-Conversations-1M",
            load_kwargs={},
            split="train",
            text_columns=("input", "output"),
            max_repeats=2,
        ),
        DatasetSourceSpec(
            repo_id="Yugrathee28/Hinglish-dataset",
            load_kwargs={},
            split="train",
            text_columns=("text",),
            max_repeats=2,
        ),
        DatasetSourceSpec(
            repo_id="ai4bharat/sangraha",
            load_kwargs={"name": "synthetic"},
            split="hin_Latn",
            text_columns=("text",),
            max_repeats=1,
        ),
    ),
    "code_python_edu": (
        DatasetSourceSpec(
            repo_id="Avelina/python-edu-cleaned",
            load_kwargs={},
            split="train",
            text_columns=("text",),
        ),
    ),
    "code_json": (
        DatasetSourceSpec(
            repo_id="bigcode/starcoderdata",
            load_kwargs={"data_dir": "json"},
            split="train",
            text_columns=("content",),
        ),
    ),
}

CODE_JSON_FALLBACK = DatasetSourceSpec(
    repo_id="bigcode/the-stack-smol-xl",
    load_kwargs={},
    split="train",
    text_columns=("content",),
    filter_eq=(("ext", "json"),),
)


def extract_row_text(row: dict[str, Any], spec: DatasetSourceSpec) -> str | None:
    """Extract and validate text from a dataset row according to `spec`."""
    for key, expected in spec.filter_eq:
        if row.get(key) != expected:
            return None

    parts: list[str] = []
    for col in spec.text_columns:
        val = row.get(col)
        if not isinstance(val, str) or not val.strip():
            return None
        parts.append(val.strip())
    return "\n".join(parts) if parts else None


def _stream_single_spec(
    spec: DatasetSourceSpec,
    hf_token: str | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
) -> Iterator[str]:
    """Stream text documents from one `DatasetSourceSpec` up to `spec.max_repeats`."""
    if load_dataset_fn is None:
        from datasets import load_dataset as load_dataset_fn

    for _repeat in range(max(1, spec.max_repeats)):
        ds = load_dataset_fn(
            spec.repo_id,
            split=spec.split,
            streaming=True,
            token=hf_token,
            **spec.load_kwargs,
        )
        yielded_in_pass = 0
        for row in ds:
            text = extract_row_text(row, spec)
            if text:
                yielded_in_pass += 1
                yield text
        if yielded_in_pass == 0:
            break


def iter_bucket_texts(
    bucket: str,
    hf_token: str | None = None,
    use_json_fallback: bool = False,
    load_dataset_fn: Callable[..., Any] | None = None,
) -> Iterator[str]:
    """Stream clean UTF-8 text documents for one verified Archon bucket.

    Multi-source buckets (such as `hinglish`) are interleaved round-robin so every
    sub-corpus contributes early while respecting `max_repeats` caps.
    """
    if bucket not in BUCKET_SOURCES:
        raise ValueError(f"Unknown bucket {bucket!r}. Choices: {sorted(BUCKET_SOURCES)}")

    specs = list(BUCKET_SOURCES[bucket])
    if bucket == "code_json" and use_json_fallback:
        specs = [CODE_JSON_FALLBACK]

    if bucket == "code_json" and not use_json_fallback:
        try:
            yield from _stream_single_spec(specs[0], hf_token=hf_token, load_dataset_fn=load_dataset_fn)
            return
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("gated", "401", "403", "unauthorized", "access")):
                print(
                    f"[warn] Gated access unavailable for {specs[0].repo_id}; "
                    f"falling back to {CODE_JSON_FALLBACK.repo_id} (ext=='json')."
                )
                yield from _stream_single_spec(
                    CODE_JSON_FALLBACK,
                    hf_token=hf_token,
                    load_dataset_fn=load_dataset_fn,
                )
                return
            raise

    if len(specs) == 1:
        yield from _stream_single_spec(specs[0], hf_token=hf_token, load_dataset_fn=load_dataset_fn)
        return

    iterators = [
        _stream_single_spec(spec, hf_token=hf_token, load_dataset_fn=load_dataset_fn)
        for spec in specs
    ]
    active = list(iterators)
    while active:
        next_active: list[Iterator[str]] = []
        for it in active:
            try:
                yield next(it)
                next_active.append(it)
            except StopIteration:
                continue
        active = next_active


def compute_segment_ids(tokens: np.ndarray, eos_id: int) -> np.ndarray:
    """Compute per-token document segment IDs from EOS boundaries.

    Each document (including its leading `bos_id` and terminating `eos_id`) shares
    one integer segment ID.
    """
    is_eos = (tokens == eos_id).astype(np.int32)
    return np.cumsum(is_eos, axis=-1) - is_eos


@dataclass
class SequencePacker:
    """Concatenate variable-length token streams into fixed `(seq_len,)` uint16 rows."""

    seq_len: int
    eos_id: int
    bos_id: int | None = None

    def __post_init__(self) -> None:
        if self.seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if not (0 <= self.eos_id <= 65_535):
            raise ValueError("eos_id must fit in uint16")
        if self.bos_id is not None and not (0 <= self.bos_id <= 65_535):
            raise ValueError("bos_id must fit in uint16")
        self._buffer: list[int] = []

    def add_document(self, token_ids: Iterable[int]) -> list[np.ndarray]:
        """Append optional `bos_id`, document tokens, and `eos_id`; emit full rows."""
        if self.bos_id is not None:
            self._buffer.append(self.bos_id)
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
        start_shard_idx: int = 0,
        initial_manifest: list[dict[str, int | str]] | None = None,
        on_shard_flushed: Callable[[Path, dict[str, int | str]], None] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.seq_len = seq_len
        self.rows_per_shard = max(1, shard_tokens // seq_len)

        self._rows: list[np.ndarray] = []
        self._shard_idx = int(start_shard_idx)
        self.manifest: list[dict[str, int | str]] = list(initial_manifest or [])
        self.on_shard_flushed = on_shard_flushed

    def add_rows(self, rows: Iterable[np.ndarray]) -> None:
        """Buffer packed rows and flush completed shards automatically."""
        for row in rows:
            if row.shape != (self.seq_len,) or row.dtype != np.uint16:
                raise ValueError(f"Expected (({self.seq_len},), uint16), got {row.shape}, {row.dtype}")
            self._rows.append(row)
            if len(self._rows) >= self.rows_per_shard:
                self.flush()

    def flush(self) -> Path | None:
        """Write buffered rows to the next `.npy` shard file and notify callback."""
        if not self._rows:
            return None
        arr = np.stack(self._rows, axis=0)
        filename = f"{self.prefix}_{self._shard_idx:05d}.npy"
        out_path = self.output_dir / filename
        np.save(out_path, arr)
        entry: dict[str, int | str] = {
            "file": filename,
            "num_rows": int(arr.shape[0]),
            "seq_len": self.seq_len,
            "num_tokens": int(arr.size),
            "size_bytes": int(out_path.stat().st_size),
        }
        self.manifest.append(entry)
        self._rows.clear()
        self._shard_idx += 1
        if self.on_shard_flushed is not None:
            self.on_shard_flushed(out_path, entry)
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
    bos_id: int | None = None,
    seq_len: int = 4096,
    shard_tokens: int = 100_000_000,
    val_mod: int = 200,
    on_train_shard_flushed: Callable[[Path, dict[str, int | str]], None] | None = None,
    on_val_shard_flushed: Callable[[Path, dict[str, int | str]], None] | None = None,
    train_start_shard_idx: int = 0,
    val_start_shard_idx: int = 0,
    train_initial_manifest: list[dict[str, int | str]] | None = None,
    val_initial_manifest: list[dict[str, int | str]] | None = None,
    fail_on_empty: bool = True,
) -> tuple[Path, Path]:
    """Deterministically split a document stream into train/val uint16 shards."""
    train_packer = SequencePacker(seq_len=seq_len, eos_id=eos_id, bos_id=bos_id)
    val_packer = SequencePacker(seq_len=seq_len, eos_id=eos_id, bos_id=bos_id)
    train_writer = ShardWriter(
        output_dir / "train",
        f"{prefix}_train",
        seq_len,
        shard_tokens,
        start_shard_idx=train_start_shard_idx,
        initial_manifest=train_initial_manifest,
        on_shard_flushed=on_train_shard_flushed,
    )
    val_writer = ShardWriter(
        output_dir / "val",
        f"{prefix}_val",
        seq_len,
        shard_tokens,
        start_shard_idx=val_start_shard_idx,
        initial_manifest=val_initial_manifest,
        on_shard_flushed=on_val_shard_flushed,
    )

    doc_count = 0
    for idx, doc in enumerate(token_docs):
        doc_count += 1
        if val_mod > 0 and (idx % val_mod == 0):
            val_writer.add_rows(val_packer.add_document(doc))
        else:
            train_writer.add_rows(train_packer.add_document(doc))

    train_manifest = train_writer.finalize()
    val_manifest = val_writer.finalize()

    total_packed_tokens = sum(int(m["num_tokens"]) for m in train_writer.manifest) + sum(
        int(m["num_tokens"]) for m in val_writer.manifest
    )
    has_prior_shards = bool(train_initial_manifest) or bool(val_initial_manifest)
    if fail_on_empty and (total_packed_tokens == 0 or (doc_count == 0 and not has_prior_shards)):
        raise RuntimeError(
            f"Zero documents/tokens packed for {prefix!r} (docs={doc_count}, tokens={total_packed_tokens})."
        )

    return train_manifest, val_manifest
