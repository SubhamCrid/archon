"""WSD pretraining loop for Archon-150M on TPU v5e-8 with Orbax + HF Hub sync."""

from __future__ import annotations

import faulthandler
import json
import math
import queue
import shutil
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

faulthandler.enable(file=sys.stderr, all_threads=True)

import numpy as np

from archon.config import ModelConfig, load_model_config, load_yaml_config
from archon.data.stream_loader import ShardStreamLoader
from archon.model.transformer import build_archon_flax_module, probe_splash_attention
from archon.protocol import EOS_TOKEN
from archon.train.losses import chunked_cross_entropy_loss


@dataclass(frozen=True)
class HBMProfile:
    """Execution profile trading activation memory against TPU throughput."""

    name: str
    grad_accum_steps: int
    remat_every_n: int
    ce_chunk_size: int
    ce_remat: bool
    q_block_size: int = 1024


def compute_segment_ids_jax(tokens: Any, eos_id: int) -> Any:
    """Compute per-token document segment IDs on-device from EOS boundaries."""
    import jax.numpy as jnp

    is_eos = (tokens == eos_id).astype(jnp.int32)
    return jnp.cumsum(is_eos, axis=-1) - is_eos


def estimate_compiled_hbm_bytes(compiled: Any) -> int | None:
    """Extract peak per-device HBM bytes from a compiled JAX executable."""
    try:
        mem = compiled.memory_analysis()
    except Exception:
        return None
    if mem is None:
        return None
    temp = int(getattr(mem, "temp_size_in_bytes", 0) or 0)
    args = int(getattr(mem, "argument_size_in_bytes", 0) or 0)
    outs = int(getattr(mem, "output_size_in_bytes", 0) or 0)
    code = int(getattr(mem, "generated_code_size_in_bytes", 0) or 0)
    alias = int(getattr(mem, "alias_size_in_bytes", 0) or 0)
    total = max(0, code + args + outs + temp - alias)
    return total if total > 0 else None


def build_candidate_hbm_profiles(
    batch_rows: int,
    num_chips: int,
    base_grad_accum: int,
    base_ce_chunk: int,
) -> list[HBMProfile]:
    """Return ordered HBM/speed profiles (`fast_ga4_noremat` proven fastest on TPU v5e-8)."""
    raw = [
        HBMProfile("fast_ga4_noremat", 4, 0, 4096, True, 1024),
        HBMProfile("fast_ga2_noremat", 2, 0, 4096, True, 1024),
        HBMProfile("fast_ga4_noremat_q2k", 4, 0, 4096, True, 2048),
        HBMProfile("fast_ga4_noremat_q2k_ce8k", 4, 0, 8192, True, 2048),
        HBMProfile("bal_ga2_remat3", 2, 3, 4096, True, 1024),
        HBMProfile("bal_ga2_remat2", 2, 2, 2048, True, 1024),
        HBMProfile("bal_ga4_remat2", 4, 2, 2048, True, 1024),
        HBMProfile("safe_baseline", base_grad_accum, 1, base_ce_chunk, True, 1024),
    ]
    valid: list[HBMProfile] = []
    seen: set[tuple[int, int, int, bool, int]] = set()
    for prof in raw:
        if prof.grad_accum_steps <= 0:
            continue
        if batch_rows % (prof.grad_accum_steps * max(1, num_chips)) != 0:
            continue
        key = (
            prof.grad_accum_steps,
            prof.remat_every_n,
            prof.ce_chunk_size,
            prof.ce_remat,
            prof.q_block_size,
        )
        if key not in seen:
            seen.add(key)
            valid.append(prof)
    if not valid:
        valid.append(HBMProfile("safe_baseline", base_grad_accum, 1, base_ce_chunk, True, 1024))
    return valid


def select_hbm_profile(
    profiles: list[HBMProfile],
    compile_probe_fn: Any,
    hbm_budget_bytes: int,
) -> tuple[HBMProfile, Any, int | None]:
    """Select the fastest profile whose compiled executable fits inside `hbm_budget_bytes`."""
    last_exc: Exception | None = None
    for prof in profiles:
        try:
            compiled, hbm_bytes = compile_probe_fn(prof)
            if hbm_bytes is None or hbm_bytes <= hbm_budget_bytes:
                return prof, compiled, hbm_bytes
            print(
                f"[hbm-autotune] Skipping {prof.name}: {hbm_bytes / (1024**3):.2f} GiB > "
                f"{hbm_budget_bytes / (1024**3):.2f} GiB budget",
                flush=True,
            )
        except Exception as exc:
            last_exc = exc
            print(f"[hbm-autotune] Skipping {prof.name}: {exc}", flush=True)
    if last_exc is not None:
        raise RuntimeError("All candidate HBM profiles failed compilation") from last_exc
    raise RuntimeError("No candidate HBM profile fit within budget")


def select_best_benchmarked_profile(
    profiles: list[HBMProfile],
    compile_probe_fn: Any,
    bench_fn: Any,
    hbm_budget_bytes: int,
    max_bench_candidates: int = 2,
) -> tuple[HBMProfile, Any, int | None]:
    """Compile and time up to `max_bench_candidates` fitting profiles, returning the fastest."""
    fitting: list[tuple[HBMProfile, Any, int | None, float]] = []
    seen_ga: set[int] = set()
    last_exc: Exception | None = None

    for prof in profiles:
        # When benchmarking, compare distinct grad_accum strategies (e.g. ga=4 noremat vs ga=2 remat).
        if fitting and prof.grad_accum_steps in seen_ga and len(fitting) < max_bench_candidates:
            continue
        try:
            compiled, hbm_bytes = compile_probe_fn(prof)
            if hbm_bytes is not None and hbm_bytes > hbm_budget_bytes:
                print(
                    f"[hbm-bench] Skipping {prof.name}: {hbm_bytes / (1024**3):.2f} GiB > "
                    f"{hbm_budget_bytes / (1024**3):.2f} GiB budget",
                    flush=True,
                )
                continue
            sec_per_step = float(bench_fn(prof, compiled))
            hbm_msg = f"{hbm_bytes / (1024**3):.2f} GiB/chip" if hbm_bytes is not None else "unknown HBM"
            print(
                f"[hbm-bench] {prof.name}: {sec_per_step:.3f}s/step ({hbm_msg})",
                flush=True,
            )
            fitting.append((prof, compiled, hbm_bytes, sec_per_step))
            seen_ga.add(prof.grad_accum_steps)
            if len(fitting) >= max(1, max_bench_candidates):
                break
        except Exception as exc:
            last_exc = exc
            print(f"[hbm-bench] Skipping {prof.name}: {exc}", flush=True)

    if not fitting:
        if last_exc is not None:
            raise RuntimeError("All candidate HBM profiles failed compilation") from last_exc
        raise RuntimeError("No candidate HBM profile fit within budget")

    best_prof, best_compiled, best_hbm, best_sec = min(fitting, key=lambda item: item[3])
    print(f"[hbm-bench] Winner: {best_prof.name} ({best_sec:.3f}s/step)", flush=True)
    return best_prof, best_compiled, best_hbm


class _AsyncHFUploader:
    """Single-worker background uploader so HF syncs do not pause TPU steps."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._pending: Future[None] | None = None

    def wait_pending(self) -> None:
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        self.wait_pending()
        self._pending = self._executor.submit(fn, *args, **kwargs)

    def close(self) -> None:
        try:
            self.wait_pending()
        finally:
            self._executor.shutdown(wait=True)


class _AsyncBatchPrefetcher:
    """Double-buffers CPU batch prep + TPU `device_put` ahead of `train_step`."""

    def __init__(
        self,
        next_raw_fn: Any,
        stage1_tokens: int,
        stage1_seq_len: int,
        stage2_seq_len: int,
        force_stage2: bool,
        global_batch_4096: int,
        initial_tokens: int,
        put_fn: Any,
        maxsize: int = 2,
    ) -> None:
        self._next_raw_fn = next_raw_fn
        self._stage1_tokens = stage1_tokens
        self._stage1_seq_len = stage1_seq_len
        self._stage2_seq_len = stage2_seq_len
        self._force_stage2 = force_stage2
        self._global_batch_4096 = global_batch_4096
        self._queued_tokens = initial_tokens
        self._put_fn = put_fn
        self._queue: queue.Queue[tuple[Any, dict[str, Any], int, int] | BaseException | None] = (
            queue.Queue(maxsize=max(1, maxsize))
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            while not self._stop.is_set():
                use_stage2 = self._force_stage2 or (self._queued_tokens >= self._stage1_tokens)
                seq_len = self._stage2_seq_len if use_stage2 else self._stage1_seq_len
                raw_batch, loader_state, tokens_after = self._next_raw_fn(
                    self._global_batch_4096, seq_len, self._queued_tokens
                )
                self._queued_tokens = tokens_after
                device_batch = self._put_fn(raw_batch, seq_len)
                item = (device_batch, loader_state, tokens_after, seq_len)
                while not self._stop.is_set():
                    try:
                        self._queue.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            if not self._stop.is_set():
                self._queue.put(exc)

    def next_item(self) -> tuple[Any, dict[str, Any], int, int]:
        item = self._queue.get()
        if isinstance(item, BaseException):
            raise item
        assert item is not None
        return item

    def close(self) -> None:
        self._stop.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)


@dataclass(frozen=True)
class WSDPlan:
    """Derived step counts and curriculum boundaries for WSD pretraining."""

    target_tokens: int
    tokens_per_step: int
    total_steps: int
    warmup_steps: int
    stable_until_steps: int
    stage1_tokens: int
    stage1_seq_len: int
    stage2_seq_len: int
    peak_lr: float
    min_lr: float


def build_wsd_plan(
    pretrain_cfg: dict[str, Any],
    mode: str = "full-20b",
    num_chips: int = 8,
) -> WSDPlan:
    """Compute exact WSD step counts and curriculum boundaries from YAML config."""
    curr = pretrain_cfg["curriculum"]
    stage1_seq_len = int(curr["stage1_seq_len"])
    stage2_seq_len = int(curr["stage2_seq_len"])
    global_batch_4096 = int(pretrain_cfg["global_batch_size"])
    tokens_per_step = global_batch_4096 * stage2_seq_len

    if mode == "smoke":
        target_tokens = tokens_per_step * 10
        stable_until_tokens = tokens_per_step * 8
        warmup_steps = 2
    elif mode == "pilot-3b":
        target_tokens = int(pretrain_cfg["pilot_tokens"])
        stable_frac = float(pretrain_cfg["stable_until_tokens"]) / float(
            pretrain_cfg["target_tokens"]
        )
        stable_until_tokens = int(round(target_tokens * stable_frac))
        total_steps_est = max(1, target_tokens // tokens_per_step)
        warmup_steps = min(int(pretrain_cfg["warmup_steps"]), max(100, total_steps_est // 10))
    elif mode == "full-20b":
        target_tokens = int(pretrain_cfg["target_tokens"])
        stable_until_tokens = int(pretrain_cfg["stable_until_tokens"])
        warmup_steps = int(pretrain_cfg["warmup_steps"])
    else:
        raise ValueError(f"Unsupported pretrain mode {mode!r}")

    total_steps = max(1, math.ceil(target_tokens / tokens_per_step))
    stable_until_steps = min(total_steps, max(warmup_steps + 1, stable_until_tokens // tokens_per_step))
    stage1_tokens = int(round(target_tokens * float(curr["stage1_fraction"])))

    return WSDPlan(
        target_tokens=target_tokens,
        tokens_per_step=tokens_per_step,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        stable_until_steps=stable_until_steps,
        stage1_tokens=stage1_tokens,
        stage1_seq_len=stage1_seq_len,
        stage2_seq_len=stage2_seq_len,
        peak_lr=float(pretrain_cfg["peak_lr"]),
        min_lr=float(pretrain_cfg["min_lr"]),
    )


def compute_wsd_lr(step: int, plan: WSDPlan) -> float:
    """Evaluate Warmup -> Stable -> Cosine Decay learning rate at integer `step`."""
    if step < plan.warmup_steps:
        return plan.peak_lr * float(step + 1) / float(max(1, plan.warmup_steps))
    if step < plan.stable_until_steps:
        return plan.peak_lr
    decay_steps = max(1, plan.total_steps - plan.stable_until_steps)
    progress = min(1.0, float(step - plan.stable_until_steps) / float(decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return plan.min_lr + (plan.peak_lr - plan.min_lr) * cosine


def _prune_old_checkpoints(ckpt_root: Path, keep_last: int = 2) -> None:
    """Remove older local Orbax checkpoint directories to stay within Kaggle disk limits."""
    step_dirs = sorted(
        [p for p in ckpt_root.glob("step_*") if p.is_dir()],
        key=lambda p: int(p.name.split("_")[1]),
    )
    for old_dir in step_dirs[:-keep_last]:
        shutil.rmtree(old_dir, ignore_errors=True)


def _prune_old_hf_checkpoints(
    remote_prefix: str,
    hf_repo: str,
    hf_token: str | None,
    keep_last: int = 2,
    api: Any | None = None,
) -> list[str]:
    """Prune older remote `step_*` checkpoint folders and squash HF LFS history."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)

    entries = list(
        api.list_repo_tree(
            repo_id=hf_repo,
            repo_type="dataset",
            path_in_repo=remote_prefix,
            recursive=False,
        )
    )
    step_names: list[tuple[int, str]] = []
    prefix_slash = f"{remote_prefix}/"
    for item in entries:
        raw_path = str(getattr(item, "path", ""))
        name = raw_path[len(prefix_slash) :] if raw_path.startswith(prefix_slash) else raw_path
        if name.startswith("step_") and "/" not in name:
            try:
                step_num = int(name.split("_", 1)[1])
            except ValueError:
                continue
            step_names.append((step_num, name))

    step_names.sort(key=lambda pair: pair[0])
    if len(step_names) <= keep_last:
        return []

    to_delete = [name for _, name in step_names[:-keep_last]]
    patterns = [f"{remote_prefix}/{name}/**" for name in to_delete]
    api.delete_files(
        delete_patterns=patterns,
        repo_id=hf_repo,
        repo_type="dataset",
        commit_message=f"Prune {len(to_delete)} older {remote_prefix} checkpoints",
    )
    try:
        api.super_squash_history(repo_id=hf_repo, repo_type="dataset", branch="main")
    except Exception as exc:
        print(f"[warn] HF super_squash_history skipped ({type(exc).__name__}: {exc})", flush=True)
    return to_delete


def _upload_dir_to_hf(local_dir: Path, remote_prefix: str, hf_repo: str, hf_token: str | None) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.upload_folder(
        folder_path=str(local_dir),
        path_in_repo=remote_prefix,
        repo_id=hf_repo,
        repo_type="dataset",
    )


def _try_download_latest_checkpoint(
    ckpt_root: Path,
    remote_prefix: str,
    hf_repo: str | None,
    hf_token: str | None,
) -> Path | None:
    meta_local = ckpt_root / "latest_meta.json"
    if not meta_local.exists() and hf_repo:
        try:
            from huggingface_hub import hf_hub_download, snapshot_download

            dl_dir = ckpt_root / "_hf_restore"
            meta_dl = hf_hub_download(
                repo_id=hf_repo,
                repo_type="dataset",
                filename=f"{remote_prefix}/latest_meta.json",
                local_dir=str(dl_dir),
                token=hf_token,
            )
            latest_meta = json.loads(Path(meta_dl).read_text(encoding="utf-8"))
            latest_step = int(latest_meta["step"])
            step_name = f"step_{latest_step:07d}"

            snapshot_download(
                repo_id=hf_repo,
                repo_type="dataset",
                allow_patterns=[f"{remote_prefix}/latest_meta.json", f"{remote_prefix}/{step_name}/**"],
                local_dir=str(dl_dir),
                token=hf_token,
            )
            restored_dir = dl_dir / remote_prefix
            if (restored_dir / "latest_meta.json").exists():
                ckpt_root.mkdir(parents=True, exist_ok=True)
                for item in restored_dir.iterdir():
                    dst = ckpt_root / item.name
                    if dst.exists():
                        shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
                    shutil.move(str(item), str(dst))
        except Exception:
            return None

    if not meta_local.exists():
        return None
    meta = json.loads(meta_local.read_text(encoding="utf-8"))
    step_dir = ckpt_root / f"step_{int(meta['step']):07d}"
    return step_dir if step_dir.exists() else None


def save_checkpoint_and_sync(
    ckpt_root: Path,
    step: int,
    params: Any,
    opt_state: Any,
    loader_state: dict[str, Any],
    loss_val: float,
    remote_prefix: str,
    hf_repo: str | None,
    hf_token: str | None,
    tag_name: str | None = None,
    uploader: _AsyncHFUploader | None = None,
    wait_for_upload: bool = False,
) -> Path:
    """Persist Orbax params/opt_state + loader cursor locally, prune old, and sync to HF."""
    import jax
    import orbax.checkpoint as ocp

    if uploader is not None:
        uploader.wait_pending()

    ckpt_root.mkdir(parents=True, exist_ok=True)
    step_dir = ckpt_root / f"step_{step:07d}"
    if step_dir.exists():
        shutil.rmtree(step_dir)

    host_params = jax.device_get(params)
    host_opt = jax.device_get(opt_state)
    checkpointer = ocp.PyTreeCheckpointer()
    checkpointer.save(str(step_dir / "orbax"), {"params": host_params, "opt_state": host_opt})

    (step_dir / "loader_state.json").write_text(json.dumps(loader_state), encoding="utf-8")
    meta = {
        "step": step,
        "tokens_consumed": loader_state.get("tokens_consumed", 0),
        "last_loss": float(loss_val),
    }
    (step_dir / "trainer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (ckpt_root / "latest_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    _prune_old_checkpoints(ckpt_root, keep_last=2)

    if hf_repo:
        meta_path = ckpt_root / "latest_meta.json"

        def _sync_hf() -> None:
            _upload_dir_to_hf(step_dir, f"{remote_prefix}/step_{step:07d}", hf_repo, hf_token)
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
            api.upload_file(
                path_or_fileobj=str(meta_path),
                path_in_repo=f"{remote_prefix}/latest_meta.json",
                repo_id=hf_repo,
                repo_type="dataset",
            )
            if tag_name:
                _upload_dir_to_hf(step_dir, f"checkpoints/{tag_name}", hf_repo, hf_token)
            try:
                _prune_old_hf_checkpoints(
                    remote_prefix=remote_prefix,
                    hf_repo=hf_repo,
                    hf_token=hf_token,
                    keep_last=2,
                    api=api,
                )
            except Exception as exc:
                print(f"[warn] Remote HF checkpoint prune skipped ({type(exc).__name__}: {exc})", flush=True)

        if uploader is not None and not wait_for_upload:
            uploader.submit(_sync_hf)
        else:
            _sync_hf()

    return step_dir


def _resolve_eos_id(
    tokenizer_path: Path | None,
    hf_repo: str | None,
    hf_token: str | None,
) -> int:
    """Resolve `<|eos|>` ID from `tokenizer.json` without requiring `tokenizers` wheel."""
    resolved_path = tokenizer_path
    if (resolved_path is None or not resolved_path.exists()) and hf_repo:
        from huggingface_hub import hf_hub_download

        resolved_path = Path(
            hf_hub_download(
                repo_id=hf_repo,
                repo_type="dataset",
                filename="tokenizer/tokenizer.json",
                token=hf_token,
            )
        )

    if resolved_path is not None and resolved_path.exists():
        raw = json.loads(resolved_path.read_text(encoding="utf-8"))
        for entry in raw.get("added_tokens", []):
            if entry.get("content") == EOS_TOKEN:
                return int(entry["id"])
        vocab = raw.get("model", {}).get("vocab", {})
        if EOS_TOKEN in vocab:
            return int(vocab[EOS_TOKEN])
    return 2


def run_pretrain(
    config_path: Path,
    mode: str = "smoke",
    hf_repo: str | None = None,
    hf_token: str | None = None,
    local_shards_dir: Path | None = None,
    ckpt_root: Path = Path("/tmp/archon_ckpts"),
    cache_dir: Path = Path("/tmp/archon_cache"),
    tokenizer_path: Path | None = None,
    eos_id: int | None = None,
    bench_profiles: bool = False,
) -> dict[str, Any]:
    """Execute smoke test, 3B validation gate, or 20B WSD pretraining on TPU/CPU."""
    import jax
    import jax.numpy as jnp
    import optax
    import orbax.checkpoint as ocp
    from jax.experimental import mesh_utils
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    jax_cache_dir = Path("/tmp/archon_jax_cache")
    jax_cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        jax.config.update("jax_compilation_cache_dir", str(jax_cache_dir))
    except Exception:
        pass

    raw_cfg = load_yaml_config(config_path)
    model_cfg: ModelConfig = load_model_config(config_path)
    pretrain_cfg = raw_cfg["pretrain"]

    devices = jax.devices()
    num_chips = len(devices)
    print(f"[pretrain] mode={mode} backend={jax.default_backend()} chips={num_chips}", flush=True)
    plan = build_wsd_plan(pretrain_cfg, mode=mode, num_chips=num_chips)

    if eos_id is None:
        eos_id = _resolve_eos_id(tokenizer_path=tokenizer_path, hf_repo=hf_repo, hf_token=hf_token)

    mesh = Mesh(mesh_utils.create_device_mesh((num_chips,)), axis_names=("data",))
    replicated_sharding = NamedSharding(mesh, PartitionSpec())
    data_sharding = NamedSharding(mesh, PartitionSpec("data", None))
    dtype_name = str(pretrain_cfg.get("dtype", "bfloat16"))

    init_model = build_archon_flax_module(
        model_cfg,
        dtype_name=dtype_name,
        remat_every_n=1,
        use_splash=False,
    )

    def lr_schedule(step: Any) -> Any:
        step_f = step.astype(jnp.float32)
        warmup = jnp.maximum(1.0, jnp.asarray(plan.warmup_steps, dtype=jnp.float32))
        stable = jnp.asarray(plan.stable_until_steps, dtype=jnp.float32)
        decay_len = jnp.maximum(1.0, jnp.asarray(plan.total_steps - plan.stable_until_steps, dtype=jnp.float32))

        w_lr = plan.peak_lr * (step_f + 1.0) / warmup
        progress = jnp.minimum(1.0, jnp.maximum(0.0, step_f - stable) / decay_len)
        d_lr = plan.min_lr + (plan.peak_lr - plan.min_lr) * 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
        return jnp.where(step_f < warmup, w_lr, jnp.where(step_f < stable, plan.peak_lr, d_lr))

    optimizer = optax.chain(
        optax.clip_by_global_norm(float(pretrain_cfg["grad_clip_norm"])),
        optax.adamw(
            learning_rate=lr_schedule,
            b1=float(pretrain_cfg["beta1"]),
            b2=float(pretrain_cfg["beta2"]),
            weight_decay=float(pretrain_cfg["weight_decay"]),
        ),
    )

    rng = jax.random.PRNGKey(0)
    dummy_tokens = jnp.zeros((1, 512), dtype=jnp.int32)
    dummy_segs = jnp.zeros((1, 512), dtype=jnp.int32)
    params = init_model.init(rng, dummy_tokens, dummy_segs)
    opt_state = optimizer.init(params)

    remote_prefix = f"checkpoints/{mode}"
    start_step = 0
    prefetch_shards = int(pretrain_cfg.get("prefetch_shards", 8))
    loader: ShardStreamLoader | None = None
    if mode != "smoke" or hf_repo or local_shards_dir:
        loader = ShardStreamLoader(
            mix={k: float(v) for k, v in pretrain_cfg["mix"].items()},
            split="train",
            hf_repo=hf_repo,
            hf_token=hf_token,
            local_source_dir=local_shards_dir,
            cache_dir=cache_dir,
            prefetch_shards=prefetch_shards,
        )

    restored_dir = (
        None
        if mode == "smoke"
        else _try_download_latest_checkpoint(ckpt_root, remote_prefix, hf_repo, hf_token)
    )
    if restored_dir is not None:
        checkpointer = ocp.PyTreeCheckpointer()
        template = {"params": jax.device_get(params), "opt_state": jax.device_get(opt_state)}
        restored = checkpointer.restore(str(restored_dir / "orbax"), item=template)
        params = restored["params"]
        opt_state = restored["opt_state"]
        meta = json.loads((restored_dir / "trainer_meta.json").read_text(encoding="utf-8"))
        start_step = int(meta["step"])
        if loader is not None and (restored_dir / "loader_state.json").exists():
            loader.load_state_dict(json.loads((restored_dir / "loader_state.json").read_text(encoding="utf-8")))
        print(f"[resume] Restored {mode} checkpoint at step={start_step}, loss={meta['last_loss']:.4f}", flush=True)

    params = jax.device_put(params, replicated_sharding)
    opt_state = jax.device_put(opt_state, replicated_sharding)

    base_ce_chunk = int(pretrain_cfg["chunked_ce_size"])
    micro_per_chip_4096 = int(pretrain_cfg["micro_batch_size_per_chip"])
    base_grad_accum = int(pretrain_cfg["grad_accum_steps"])
    global_batch_4096 = micro_per_chip_4096 * num_chips * base_grad_accum
    auto_tune_hbm = bool(pretrain_cfg.get("auto_tune_hbm", True))
    hbm_budget_bytes = int(float(pretrain_cfg.get("hbm_budget_gib", 14.5)) * (1024**3))
    use_splash_cfg = str(pretrain_cfg.get("use_splash", "auto")).lower()

    splash_ok_by_seq: dict[int, bool] = {}
    splash_env_supported: bool | None = None
    compiled_cache: dict[int, tuple[HBMProfile, Any, Any]] = {}

    def _build_step_and_eval(prof: HBMProfile, seq_len: int) -> tuple[Any, Any]:
        nonlocal splash_env_supported
        if seq_len not in splash_ok_by_seq:
            if use_splash_cfg in ("true", "1", "yes"):
                splash_ok_by_seq[seq_len] = True
            elif use_splash_cfg == "auto":
                if splash_env_supported is False:
                    splash_ok_by_seq[seq_len] = False
                else:
                    batch_rows = global_batch_4096 * (2 if seq_len == 2048 else 1)
                    probe_mb = batch_rows // (prof.grad_accum_steps * num_chips)
                    ok = probe_splash_attention(
                        model_cfg,
                        micro_batch_per_chip=probe_mb,
                        seq_len=seq_len,
                        dtype_name=dtype_name,
                    )
                    splash_ok_by_seq[seq_len] = ok
                    if not ok:
                        splash_env_supported = False
            else:
                splash_ok_by_seq[seq_len] = False

        step_model = build_archon_flax_module(
            model_cfg,
            dtype_name=dtype_name,
            remat_every_n=prof.remat_every_n,
            use_splash=splash_ok_by_seq[seq_len],
            q_block_size=prof.q_block_size,
        )

        def _micro_loss(p: Any, tok_u16: Any) -> Any:
            tokens_mb = tok_u16.astype(jnp.int32)
            segs_mb = compute_segment_ids_jax(tokens_mb, eos_id)
            hidden, embed_table = step_model.apply(p, tokens_mb, segs_mb)
            targets = tokens_mb[:, 1:]
            mask = segs_mb[:, :-1] == segs_mb[:, 1:]
            return chunked_cross_entropy_loss(
                hidden[:, :-1, :],
                targets,
                embed_table,
                chunk_size=prof.ce_chunk_size,
                loss_mask=mask,
                use_remat=prof.ce_remat,
                matmul_dtype=dtype_name,
            )

        grad_fn = jax.value_and_grad(_micro_loss)

        @jax.jit
        def _train_step_single(p: Any, opt_s: Any, batch_u16: Any) -> tuple[Any, Any, Any]:
            # batch_u16 shape: (global_batch, seq_len)
            mean_loss, mean_grads = grad_fn(p, batch_u16)
            updates, new_opt_s = optimizer.update(mean_grads, opt_s, p)
            new_p = optax.apply_updates(p, updates)
            return new_p, new_opt_s, mean_loss

        @jax.jit
        def _train_step_accum(p: Any, opt_s: Any, batch_u16: Any) -> tuple[Any, Any, Any]:
            # batch_u16 shape: (grad_accum_steps, global_micro_batch, seq_len)
            def _accum_body(carry: tuple[Any, Any], tok_mb: Any) -> tuple[tuple[Any, Any], None]:
                loss_acc, grads_acc = carry
                loss_mb, grads_mb = grad_fn(p, tok_mb)
                return (loss_acc + loss_mb, jax.tree.map(lambda a, b: a + b, grads_acc, grads_mb)), None

            zero_grads = jax.tree.map(jnp.zeros_like, p)
            (loss_sum, grads_sum), _ = jax.lax.scan(
                _accum_body,
                (jnp.asarray(0.0, dtype=jnp.float32), zero_grads),
                batch_u16,
            )
            inv_accum = jnp.asarray(1.0 / float(prof.grad_accum_steps), dtype=jnp.float32)
            mean_loss = loss_sum * inv_accum
            mean_grads = jax.tree.map(lambda g: g * inv_accum, grads_sum)
            updates, new_opt_s = optimizer.update(mean_grads, opt_s, p)
            new_p = optax.apply_updates(p, updates)
            return new_p, new_opt_s, mean_loss

        @jax.jit
        def _eval_micro_loss(p: Any, tok_u16: Any) -> Any:
            return _micro_loss(p, tok_u16)

        train_fn = _train_step_single if prof.grad_accum_steps == 1 else _train_step_accum
        return train_fn, _eval_micro_loss

    def _get_compiled_for_seq(seq_len: int) -> tuple[HBMProfile, Any, Any]:
        if seq_len in compiled_cache:
            return compiled_cache[seq_len]
        if seq_len == plan.stage2_seq_len:
            compiled_cache.pop(plan.stage1_seq_len, None)
        batch_rows = global_batch_4096 * (2 if seq_len == 2048 else 1)
        if auto_tune_hbm and jax.default_backend() == "tpu":
            candidates = build_candidate_hbm_profiles(
                batch_rows=batch_rows,
                num_chips=num_chips,
                base_grad_accum=base_grad_accum,
                base_ce_chunk=base_ce_chunk,
            )
        else:
            candidates = [HBMProfile("safe_baseline", base_grad_accum, 1, base_ce_chunk, True, 1024)]

        def _probe_compile(prof: HBMProfile) -> tuple[Any, int | None]:
            train_fn, eval_fn = _build_step_and_eval(prof, seq_len)
            if prof.grad_accum_steps == 1:
                batch_shape = (batch_rows, seq_len)
                batch_sharding = data_sharding
            else:
                batch_shape = (prof.grad_accum_steps, batch_rows // prof.grad_accum_steps, seq_len)
                batch_sharding = NamedSharding(mesh, PartitionSpec(None, "data", None))
            dummy_b = jax.ShapeDtypeStruct(batch_shape, jnp.uint16, sharding=batch_sharding)
            compiled = train_fn.lower(params, opt_state, dummy_b).compile()
            hbm_bytes = estimate_compiled_hbm_bytes(compiled)
            return (compiled, eval_fn), hbm_bytes

        def _bench_compiled(prof: HBMProfile, compiled_pair: tuple[Any, Any]) -> float:
            compiled_fn, _ = compiled_pair
            if prof.grad_accum_steps == 1:
                b_shape = (batch_rows, seq_len)
                b_shard = data_sharding
            else:
                b_shape = (prof.grad_accum_steps, batch_rows // prof.grad_accum_steps, seq_len)
                b_shard = NamedSharding(mesh, PartitionSpec(None, "data", None))
            dummy_tok = jax.device_put(np.ones(b_shape, dtype=np.uint16), b_shard)
            p_tmp, o_tmp, l_tmp = compiled_fn(params, opt_state, dummy_tok)
            jax.block_until_ready(l_tmp)
            t0 = time.perf_counter()
            for _ in range(2):
                p_tmp, o_tmp, l_tmp = compiled_fn(p_tmp, o_tmp, dummy_tok)
            jax.block_until_ready(l_tmp)
            return (time.perf_counter() - t0) / 2.0

        def _select(cands: list[HBMProfile]) -> tuple[HBMProfile, Any, int | None]:
            if bench_profiles and len(cands) > 1:
                return select_best_benchmarked_profile(
                    cands,
                    _probe_compile,
                    _bench_compiled,
                    hbm_budget_bytes=hbm_budget_bytes,
                    max_bench_candidates=2,
                )
            return select_hbm_profile(cands, _probe_compile, hbm_budget_bytes=hbm_budget_bytes)

        try:
            chosen_prof, (compiled_step, eval_fn), hbm_bytes = _select(candidates)
        except Exception:
            if splash_ok_by_seq.get(seq_len):
                print(
                    f"[attn] Full-step compile with SplashAttention failed for seq={seq_len}; "
                    "retrying with Pure-XLA GQA kernel.",
                    flush=True,
                )
                splash_ok_by_seq[seq_len] = False
                chosen_prof, (compiled_step, eval_fn), hbm_bytes = _select(candidates)
            else:
                raise
        hbm_msg = f"{hbm_bytes / (1024**3):.2f} GiB/chip" if hbm_bytes is not None else "unknown HBM"
        print(
            f"[hbm-autotune] seq={seq_len} selected={chosen_prof.name} "
            f"(accum={chosen_prof.grad_accum_steps}, remat_n={chosen_prof.remat_every_n}, "
            f"ce={chosen_prof.ce_chunk_size}, ce_remat={chosen_prof.ce_remat}, {hbm_msg})",
            flush=True,
        )
        compiled_cache[seq_len] = (chosen_prof, compiled_step, eval_fn)
        return compiled_cache[seq_len]

    val_domains: dict[str, dict[str, float]] = {
        "en": {"en_fineweb_edu": 0.34, "en_cosmopedia": 0.10},
        "hi_deva": {"hi_sangraha": 0.18, "hi_fineweb2": 0.12},
        "hinglish": {"hinglish": 1.0},
        "code_json": {"code_python_edu": 0.12, "code_json": 0.08},
    }
    val_loaders: dict[str, ShardStreamLoader] = {}
    if mode != "smoke" and (hf_repo or local_shards_dir):
        for dom_name, dom_mix in val_domains.items():
            try:
                val_loaders[dom_name] = ShardStreamLoader(
                    mix=dom_mix,
                    split="val",
                    hf_repo=hf_repo,
                    hf_token=hf_token,
                    local_source_dir=local_shards_dir,
                    cache_dir=cache_dir / f"val_{dom_name}",
                    prefetch_shards=1,
                    delete_consumed_shard=False,
                )
            except Exception as exc:
                print(f"[warn] Val loader disabled for {dom_name}: {exc}", flush=True)

    session_start = time.monotonic()
    last_ckpt_time = session_start
    ckpt_every_steps = int(pretrain_cfg["checkpoint_every_steps"])
    ckpt_every_secs = float(pretrain_cfg["checkpoint_every_minutes"]) * 60.0
    eval_every_steps = int(pretrain_cfg.get("eval_every_steps", 500))
    log_every_steps = max(1, int(pretrain_cfg.get("log_every_steps", 10)))
    max_session_secs = float(pretrain_cfg["max_session_minutes"]) * 60.0
    saved_plateau_tag = False

    last_loss = 0.0
    smoke_rng = np.random.default_rng(123)
    if mode == "smoke" and loader is not None:
        smoke_fixed_batch = loader.next_batch(global_batch_4096, target_seq_len=4096)
    else:
        smoke_fixed_batch = smoke_rng.integers(
            3, model_cfg.vocab_size, size=(global_batch_4096, 4096), dtype=np.uint16
        )

    initial_tokens = loader.tokens_consumed if loader is not None else start_step * plan.tokens_per_step
    last_loader_state: dict[str, Any] = (
        loader.state_dict()
        if loader is not None
        else {"step": start_step, "tokens_consumed": initial_tokens}
    )

    def _next_raw_batch(batch_4096: int, target_seq: int, prev_tokens: int) -> tuple[np.ndarray, dict[str, Any], int]:
        if mode == "smoke":
            raw = smoke_fixed_batch
            tok_after = prev_tokens + int(raw.size)
            return raw, {"step": start_step, "tokens_consumed": tok_after}, tok_after
        if loader is not None:
            raw = loader.next_batch(batch_4096, target_seq_len=target_seq)
            return raw, loader.state_dict(), loader.tokens_consumed
        raw = smoke_fixed_batch if target_seq == 4096 else smoke_fixed_batch.reshape(-1, 2048)
        tok_after = prev_tokens + int(raw.size)
        return raw, {"step": start_step, "tokens_consumed": tok_after}, tok_after

    def _put_batch_to_device(raw_batch: np.ndarray, target_seq: int) -> Any:
        # Only transfer asynchronously once `target_seq` is compiled on the main thread;
        # on the single 2048->4096 transition step, return host array for safe main-thread compile.
        if target_seq not in compiled_cache:
            return np.ascontiguousarray(raw_batch, dtype=np.uint16)
        prof, _, _ = compiled_cache[target_seq]
        if prof.grad_accum_steps == 1:
            return jax.device_put(np.ascontiguousarray(raw_batch, dtype=np.uint16), data_sharding)
        micro_global = raw_batch.shape[0] // prof.grad_accum_steps
        tok_3d = np.ascontiguousarray(
            raw_batch.reshape(prof.grad_accum_steps, micro_global, target_seq),
            dtype=np.uint16,
        )
        return jax.device_put(tok_3d, NamedSharding(mesh, PartitionSpec(None, "data", None)))

    # Warm initial compile on startup before starting the async prefetcher / step timer.
    init_seq = plan.stage2_seq_len if (mode == "smoke" or initial_tokens >= plan.stage1_tokens) else plan.stage1_seq_len
    _get_compiled_for_seq(init_seq)

    uploader = _AsyncHFUploader()
    prefetcher = _AsyncBatchPrefetcher(
        next_raw_fn=_next_raw_batch,
        stage1_tokens=plan.stage1_tokens,
        stage1_seq_len=plan.stage1_seq_len,
        stage2_seq_len=plan.stage2_seq_len,
        force_stage2=(mode == "smoke"),
        global_batch_4096=global_batch_4096,
        initial_tokens=initial_tokens,
        put_fn=_put_batch_to_device,
        maxsize=2,
    )

    step = start_step
    last_log_time = time.monotonic()
    last_log_step = start_step
    try:
        while step < plan.total_steps:
            tok_or_raw, batch_loader_state, tokens_done, seq_len = prefetcher.next_item()
            _, compiled_step, eval_micro_loss = _get_compiled_for_seq(seq_len)
            if isinstance(tok_or_raw, np.ndarray):
                tok_device = _put_batch_to_device(tok_or_raw, seq_len)
            else:
                tok_device = tok_or_raw

            params, opt_state, loss_jax = compiled_step(params, opt_state, tok_device)
            last_loader_state = batch_loader_state
            step += 1

            now = time.monotonic()
            hit_plateau = (
                mode == "full-20b"
                and not saved_plateau_tag
                and step >= plan.stable_until_steps
            )
            due_ckpt = (step % ckpt_every_steps == 0) or ((now - last_ckpt_time) >= ckpt_every_secs)
            due_exit = (now - session_start) >= max_session_secs
            due_eval = bool(val_loaders) and (step % eval_every_steps == 0 or step == plan.total_steps)
            due_log = (step % log_every_steps == 0) or mode == "smoke"
            is_final = step == plan.total_steps

            if due_log or due_eval or due_ckpt or hit_plateau or due_exit or is_final or (mode == "smoke" and step == 5):
                last_loss = float(loss_jax)

            if due_log:
                dt = max(1e-6, now - last_log_time)
                d_steps = max(1, step - last_log_step)
                sec_per_step = dt / float(d_steps)
                tok_per_sec = float(d_steps * plan.tokens_per_step) / dt
                last_log_time = now
                last_log_step = step
                lr_now = compute_wsd_lr(step - 1, plan)
                print(
                    f"[step {step}/{plan.total_steps}] seq={seq_len} "
                    f"tokens={tokens_done:,} lr={lr_now:.2e} loss={last_loss:.4f} "
                    f"({sec_per_step:.2f}s/step, {tok_per_sec:,.0f} tok/s)",
                    flush=True,
                )

            if due_eval:
                val_micro_batch = micro_per_chip_4096 * num_chips
                val_parts: list[str] = []
                for dom_name, v_loader in val_loaders.items():
                    v_batch = v_loader.next_batch(val_micro_batch, target_seq_len=seq_len)
                    if seq_len == 2048:
                        v_batch = v_batch[: val_micro_batch * 2]
                    v_tok_sh = jax.device_put(np.ascontiguousarray(v_batch, dtype=np.uint16), data_sharding)
                    v_loss = float(eval_micro_loss(params, v_tok_sh))
                    val_parts.append(f"{dom_name}={v_loss:.4f}")
                print(f"[eval step {step}] " + " ".join(val_parts), flush=True)

            if mode == "smoke" and step == 5:
                save_checkpoint_and_sync(
                    ckpt_root=ckpt_root,
                    step=step,
                    params=params,
                    opt_state=opt_state,
                    loader_state=last_loader_state,
                    loss_val=last_loss,
                    remote_prefix=remote_prefix,
                    hf_repo=hf_repo,
                    hf_token=hf_token,
                    uploader=uploader,
                    wait_for_upload=True,
                )
                restored_smoke = _try_download_latest_checkpoint(ckpt_root, remote_prefix, hf_repo, hf_token)
                assert restored_smoke is not None, "Smoke checkpoint save/restore failed"
                smoke_template = {"params": jax.device_get(params), "opt_state": jax.device_get(opt_state)}
                restored_tree = ocp.PyTreeCheckpointer().restore(
                    str(restored_smoke / "orbax"),
                    item=smoke_template,
                )
                params = jax.device_put(restored_tree["params"], replicated_sharding)
                opt_state = jax.device_put(restored_tree["opt_state"], replicated_sharding)
                print(f"[smoke] Verified Orbax checkpoint roundtrip at step={step}, loss={last_loss:.4f}", flush=True)

            if hit_plateau or due_ckpt or due_exit or is_final:
                tag = "ckpt-17B-plateau" if hit_plateau else None
                if hit_plateau:
                    saved_plateau_tag = True
                save_checkpoint_and_sync(
                    ckpt_root=ckpt_root,
                    step=step,
                    params=params,
                    opt_state=opt_state,
                    loader_state=last_loader_state,
                    loss_val=last_loss,
                    remote_prefix=remote_prefix,
                    hf_repo=hf_repo,
                    hf_token=hf_token,
                    tag_name=tag,
                    uploader=uploader,
                    wait_for_upload=(due_exit or is_final),
                )
                last_ckpt_time = now

            if due_exit:
                print(f"[exit] Clean session boundary reached at {pretrain_cfg['max_session_minutes']}m.", flush=True)
                break
    finally:
        prefetcher.close()
        uploader.close()
        if loader is not None:
            loader.close()
        for v_loader in val_loaders.values():
            v_loader.close()

    return {
        "mode": mode,
        "step": step,
        "last_loss": last_loss,
        "tokens_consumed": last_loader_state.get("tokens_consumed", step * plan.tokens_per_step),
        "num_chips": num_chips,
    }
