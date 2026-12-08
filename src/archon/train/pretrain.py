"""WSD pretraining loop for Archon-150M on TPU v5e-8 with Orbax + HF Hub sync."""

from __future__ import annotations

import faulthandler
import json
import math
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

faulthandler.enable(file=sys.stderr, all_threads=True)

import numpy as np

from archon.config import ModelConfig, load_model_config, load_yaml_config
from archon.data.pack_shards import compute_segment_ids
from archon.data.stream_loader import ShardStreamLoader
from archon.model.transformer import build_archon_flax_module
from archon.protocol import EOS_TOKEN
from archon.train.losses import chunked_cross_entropy_loss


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
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=hf_repo,
                repo_type="dataset",
                allow_patterns=[f"{remote_prefix}/**"],
                local_dir=str(ckpt_root / "_hf_restore"),
                token=hf_token,
            )
            restored_dir = ckpt_root / "_hf_restore" / remote_prefix
            if (restored_dir / "latest_meta.json").exists():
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
) -> Path:
    """Persist Orbax params/opt_state + loader cursor locally, prune old, and sync to HF."""
    import jax
    import orbax.checkpoint as ocp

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
        _upload_dir_to_hf(step_dir, f"{remote_prefix}/step_{step:07d}", hf_repo, hf_token)
        from huggingface_hub import HfApi

        HfApi(token=hf_token).upload_file(
            path_or_fileobj=str(ckpt_root / "latest_meta.json"),
            path_in_repo=f"{remote_prefix}/latest_meta.json",
            repo_id=hf_repo,
            repo_type="dataset",
        )
        if tag_name:
            _upload_dir_to_hf(step_dir, f"checkpoints/{tag_name}", hf_repo, hf_token)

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
) -> dict[str, Any]:
    """Execute smoke test, 3B validation gate, or 20B WSD pretraining on TPU/CPU."""
    import jax
    import jax.numpy as jnp
    import optax
    import orbax.checkpoint as ocp
    from jax.experimental import mesh_utils
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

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

    model = build_archon_flax_module(
        model_cfg,
        dtype_name=str(pretrain_cfg.get("dtype", "bfloat16")),
        use_remat=True,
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
    params = model.init(rng, dummy_tokens, dummy_segs)
    opt_state = optimizer.init(params)

    remote_prefix = f"checkpoints/{mode}"
    start_step = 0
    loader: ShardStreamLoader | None = None
    if mode != "smoke" or hf_repo or local_shards_dir:
        loader = ShardStreamLoader(
            mix={k: float(v) for k, v in pretrain_cfg["mix"].items()},
            split="train",
            hf_repo=hf_repo,
            hf_token=hf_token,
            local_source_dir=local_shards_dir,
            cache_dir=cache_dir,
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
        print(f"[resume] Restored {mode} checkpoint at step={start_step}, loss={meta['last_loss']:.4f}")

    params = jax.device_put(params, replicated_sharding)
    opt_state = jax.device_put(opt_state, replicated_sharding)

    chunk_size = int(pretrain_cfg["chunked_ce_size"])
    micro_per_chip_4096 = int(pretrain_cfg["micro_batch_size_per_chip"])
    grad_accum_steps = int(pretrain_cfg["grad_accum_steps"])
    global_batch_4096 = micro_per_chip_4096 * num_chips * grad_accum_steps

    def _micro_loss(p: Any, tokens_mb: Any, segs_mb: Any) -> Any:
        hidden, embed_table = model.apply(p, tokens_mb, segs_mb)
        targets = tokens_mb[:, 1:]
        mask = segs_mb[:, :-1] == segs_mb[:, 1:]
        return chunked_cross_entropy_loss(
            hidden[:, :-1, :],
            targets,
            embed_table,
            chunk_size=chunk_size,
            loss_mask=mask,
        )

    grad_fn = jax.value_and_grad(_micro_loss)

    @jax.jit
    def train_step(p: Any, opt_s: Any, batch_tokens: Any, batch_segs: Any) -> tuple[Any, Any, Any]:
        # batch_tokens shape: (grad_accum_steps, global_micro_batch, seq_len)
        def _accum_body(carry: tuple[Any, Any], micro: tuple[Any, Any]) -> tuple[tuple[Any, Any], None]:
            loss_acc, grads_acc = carry
            tok_mb, seg_mb = micro
            loss_mb, grads_mb = grad_fn(p, tok_mb, seg_mb)
            return (loss_acc + loss_mb, jax.tree.map(lambda a, b: a + b, grads_acc, grads_mb)), None

        zero_grads = jax.tree.map(jnp.zeros_like, p)
        (loss_sum, grads_sum), _ = jax.lax.scan(
            _accum_body,
            (jnp.asarray(0.0, dtype=jnp.float32), zero_grads),
            (batch_tokens, batch_segs),
        )
        inv_accum = jnp.asarray(1.0 / float(grad_accum_steps), dtype=jnp.float32)
        mean_loss = loss_sum * inv_accum
        mean_grads = jax.tree.map(lambda g: g * inv_accum, grads_sum)
        updates, new_opt_s = optimizer.update(mean_grads, opt_s, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_opt_s, mean_loss

    @jax.jit
    def eval_micro_loss(p: Any, tok_mb: Any, seg_mb: Any) -> Any:
        return _micro_loss(p, tok_mb, seg_mb)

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

    step = start_step
    try:
        while step < plan.total_steps:
            tokens_done = loader.tokens_consumed if loader is not None else step * plan.tokens_per_step
            use_stage2 = mode == "smoke" or tokens_done >= plan.stage1_tokens
            seq_len = plan.stage2_seq_len if use_stage2 else plan.stage1_seq_len

            if mode == "smoke":
                raw_batch = smoke_fixed_batch
            elif loader is not None:
                raw_batch = loader.next_batch(global_batch_4096, target_seq_len=seq_len)
            else:
                raw_batch = smoke_fixed_batch if seq_len == 4096 else smoke_fixed_batch.reshape(-1, 2048)

            segs_np = compute_segment_ids(raw_batch, eos_id=eos_id)
            micro_global = raw_batch.shape[0] // grad_accum_steps
            tok_5d = raw_batch.reshape(grad_accum_steps, micro_global, seq_len).astype(np.int32)
            seg_5d = segs_np.reshape(grad_accum_steps, micro_global, seq_len).astype(np.int32)

            tok_sharded = jax.device_put(
                tok_5d,
                NamedSharding(mesh, PartitionSpec(None, "data", None)),
            )
            seg_sharded = jax.device_put(
                seg_5d,
                NamedSharding(mesh, PartitionSpec(None, "data", None)),
            )

            params, opt_state, loss_jax = train_step(params, opt_state, tok_sharded, seg_sharded)
            last_loss = float(loss_jax)
            step += 1

            lr_now = compute_wsd_lr(step - 1, plan)
            if step % 10 == 0 or mode == "smoke":
                print(
                    f"[step {step}/{plan.total_steps}] seq={seq_len} "
                    f"tokens={loader.tokens_consumed if loader else step * plan.tokens_per_step:,} "
                    f"lr={lr_now:.2e} loss={last_loss:.4f}",
                    flush=True,
                )

            if val_loaders and (step % eval_every_steps == 0 or step == plan.total_steps):
                val_micro_batch = (micro_per_chip_4096 * num_chips) if seq_len == 4096 else (micro_per_chip_4096 * num_chips)
                val_parts: list[str] = []
                for dom_name, v_loader in val_loaders.items():
                    v_batch = v_loader.next_batch(val_micro_batch, target_seq_len=seq_len)
                    # If seq_len=2048, next_batch(B) returns (2B, 2048); slice first B*2 or eval full (2B, 2048)
                    if seq_len == 2048:
                        v_batch = v_batch[: val_micro_batch * 2]
                    v_segs = compute_segment_ids(v_batch, eos_id=eos_id)
                    v_tok_sh = jax.device_put(v_batch.astype(np.int32), NamedSharding(mesh, PartitionSpec("data", None)))
                    v_seg_sh = jax.device_put(v_segs.astype(np.int32), NamedSharding(mesh, PartitionSpec("data", None)))
                    v_loss = float(eval_micro_loss(params, v_tok_sh, v_seg_sh))
                    val_parts.append(f"{dom_name}={v_loss:.4f}")
                print(f"[eval step {step}] " + " ".join(val_parts), flush=True)

            if mode == "smoke" and step == 5:
                save_checkpoint_and_sync(
                    ckpt_root=ckpt_root,
                    step=step,
                    params=params,
                    opt_state=opt_state,
                    loader_state=loader.state_dict() if loader is not None else {"step": step, "tokens_consumed": step * plan.tokens_per_step},
                    loss_val=last_loss,
                    remote_prefix=remote_prefix,
                    hf_repo=hf_repo,
                    hf_token=hf_token,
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
                print(f"[smoke] Verified Orbax checkpoint roundtrip at step={step}, loss={last_loss:.4f}")

            now = time.monotonic()
            hit_plateau = (
                mode == "full-20b"
                and not saved_plateau_tag
                and step >= plan.stable_until_steps
            )
            due_ckpt = (step % ckpt_every_steps == 0) or ((now - last_ckpt_time) >= ckpt_every_secs)
            due_exit = (now - session_start) >= max_session_secs

            if hit_plateau or due_ckpt or due_exit or step == plan.total_steps:
                tag = "ckpt-17B-plateau" if hit_plateau else None
                if hit_plateau:
                    saved_plateau_tag = True
                save_checkpoint_and_sync(
                    ckpt_root=ckpt_root,
                    step=step,
                    params=params,
                    opt_state=opt_state,
                    loader_state=loader.state_dict() if loader is not None else {"step": step, "tokens_consumed": step * plan.tokens_per_step},
                    loss_val=last_loss,
                    remote_prefix=remote_prefix,
                    hf_repo=hf_repo,
                    hf_token=hf_token,
                    tag_name=tag,
                )
                last_ckpt_time = now

            if due_exit:
                print(f"[exit] Clean session boundary reached at {pretrain_cfg['max_session_minutes']}m.")
                break
    finally:
        if loader is not None:
            loader.close()
        for v_loader in val_loaders.values():
            v_loader.close()

    return {
        "mode": mode,
        "step": step,
        "last_loss": last_loss,
        "tokens_consumed": loader.tokens_consumed if loader is not None else step * plan.tokens_per_step,
        "num_chips": num_chips,
    }
