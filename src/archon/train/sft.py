"""Masked SFT loop for Archon-150M on TPU v5e-8 with Orbax + HF export."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from archon.config import ModelConfig, load_model_config, load_yaml_config
from archon.export.to_hf import export_flax_params_to_hf
from archon.model.transformer import build_archon_flax_module, probe_splash_attention
from archon.sft.format_sft import (
    build_sft_packed_arrays,
    load_sft_packed_cache,
    resolve_special_token_ids,
    save_sft_packed_cache,
)
from archon.train.losses import chunked_cross_entropy_loss
from archon.train.pretrain import (
    HBMProfile,
    _AsyncHFUploader,
    _try_download_latest_checkpoint,
    _upload_dir_to_hf,
    build_candidate_hbm_profiles,
    compute_segment_ids_jax,
    estimate_compiled_hbm_bytes,
    save_checkpoint_and_sync,
    select_hbm_profile,
)


@dataclass(frozen=True)
class SFTPlan:
    """Derived step and LR schedule parameters for masked SFT."""

    total_steps: int
    warmup_steps: int
    seq_len: int
    global_batch_size: int
    peak_lr: float
    min_lr: float


def build_sft_plan(
    sft_cfg: dict[str, Any],
    num_train_rows: int,
    mode: str = "pilot-3b",
) -> SFTPlan:
    """Compute exact SFT step counts and cosine schedule boundaries."""
    seq_len = int(sft_cfg["pilot_seq_len"] if mode != "full-20b" else sft_cfg["full_seq_len"])
    global_batch = int(sft_cfg["global_batch_size"])
    epochs = 1 if mode == "smoke" else int(sft_cfg["epochs"])
    steps_per_epoch = max(1, math.ceil(num_train_rows / global_batch))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(round(total_steps * float(sft_cfg.get("warmup_fraction", 0.05)))))
    return SFTPlan(
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        seq_len=seq_len,
        global_batch_size=global_batch,
        peak_lr=float(sft_cfg["peak_lr"]),
        min_lr=float(sft_cfg["min_lr"]),
    )


def compute_sft_lr(step: int, plan: SFTPlan) -> float:
    """Linear warmup followed by cosine decay from `peak_lr` to `min_lr`."""
    if step < plan.warmup_steps:
        return plan.peak_lr * float(step + 1) / float(max(1, plan.warmup_steps))
    decay_steps = max(1, plan.total_steps - plan.warmup_steps)
    progress = min(1.0, float(step - plan.warmup_steps) / float(decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return plan.min_lr + (plan.peak_lr - plan.min_lr) * cosine


def _resolve_tokenizer_path(
    tokenizer_path: Path | None,
    hf_repo: str | None,
    hf_token: str | None,
    cache_dir: Path,
) -> Path:
    if tokenizer_path is not None and tokenizer_path.exists():
        return tokenizer_path
    if not hf_repo:
        raise RuntimeError("Either --tokenizer or --hf-repo is required to load tokenizer.json")
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=hf_repo,
        repo_type="dataset",
        filename="tokenizer/tokenizer.json",
        local_dir=str(cache_dir / "tokenizer_dl"),
        token=hf_token,
    )
    return Path(downloaded)


def _load_or_build_sft_arrays(
    mode: str,
    sft_cfg: dict[str, Any],
    tokenizer_path: Path,
    hf_repo: str | None,
    hf_token: str | None,
    cache_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    special_ids = resolve_special_token_ids(tok)
    seq_len = int(sft_cfg["pilot_seq_len"] if mode != "full-20b" else sft_cfg["full_seq_len"])

    if mode == "smoke":
        rng = np.random.default_rng(7)
        rows = int(sft_cfg["global_batch_size"]) * 2
        toks = rng.integers(15, 2000, size=(rows, seq_len), dtype=np.uint16)
        toks[:, -1] = special_ids["eos_id"]
        msk = np.zeros_like(toks, dtype=np.uint8)
        msk[:, seq_len // 2 :] = 1
        return {
            "train_tokens": toks,
            "train_loss_mask": msk,
            "val_tokens": toks[: int(sft_cfg["global_batch_size"])],
            "val_loss_mask": msk[: int(sft_cfg["global_batch_size"])],
        }, special_ids

    local_npz = cache_dir / "sft_data" / mode / "sft_packed.npz"
    remote_rel = f"sft_data/{mode}/sft_packed.npz"
    if not local_npz.exists() and hf_repo:
        try:
            from huggingface_hub import hf_hub_download

            dl = hf_hub_download(
                repo_id=hf_repo,
                repo_type="dataset",
                filename=remote_rel,
                local_dir=str(cache_dir / "hf_sft_dl"),
                token=hf_token,
            )
            local_npz.parent.mkdir(parents=True, exist_ok=True)
            import shutil

            shutil.copy2(dl, local_npz)
            print(f"[sft-data] Downloaded cached packed SFT dataset from {remote_rel}", flush=True)
        except Exception:
            pass

    if local_npz.exists():
        return load_sft_packed_cache(local_npz), special_ids

    total_examples = int(
        sft_cfg["pilot_examples"] if mode == "pilot-3b" else sft_cfg["full_examples"]
    )
    print(f"[sft-data] Building packed SFT dataset (mode={mode}, target={total_examples}, seq={seq_len})...", flush=True)
    arrays = build_sft_packed_arrays(
        tokenizer=tok,
        mix={k: float(v) for k, v in sft_cfg["mix"].items()},
        total_examples=total_examples,
        seq_len=seq_len,
    )
    save_sft_packed_cache(arrays, local_npz.parent)
    if hf_repo:
        from huggingface_hub import HfApi

        HfApi(token=hf_token).upload_file(
            path_or_fileobj=str(local_npz),
            path_in_repo=remote_rel,
            repo_id=hf_repo,
            repo_type="dataset",
        )
        print(f"[sft-data] Cached packed SFT dataset to HF Hub: {remote_rel}", flush=True)
    return arrays, special_ids


def _iter_epoch_batches(
    tokens: np.ndarray,
    loss_mask: np.ndarray,
    global_batch: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    n_rows = tokens.shape[0]
    perm = rng.permutation(n_rows)
    rem = n_rows % global_batch
    if rem != 0:
        pad_idx = rng.integers(0, n_rows, size=(global_batch - rem,))
        perm = np.concatenate([perm, pad_idx], axis=0)
    batches: list[tuple[np.ndarray, np.ndarray]] = []
    for start in range(0, len(perm), global_batch):
        idx = perm[start : start + global_batch]
        batches.append((tokens[idx], loss_mask[idx]))
    return batches


def run_sft(
    config_path: Path,
    mode: str = "pilot-3b",
    base_ckpt_prefix: str | None = None,
    hf_repo: str | None = None,
    hf_token: str | None = None,
    ckpt_root: Path = Path("/tmp/archon_sft_ckpts"),
    cache_dir: Path = Path("/tmp/archon_sft_cache"),
    tokenizer_path: Path | None = None,
    export_hf: bool = True,
) -> dict[str, Any]:
    """Execute assistant-masked SFT on TPU v5e-8 and export HF `LlamaForCausalLM`."""
    import jax
    import jax.numpy as jnp
    import optax
    import orbax.checkpoint as ocp
    from jax.experimental import mesh_utils
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    raw_cfg = load_yaml_config(config_path)
    model_cfg: ModelConfig = load_model_config(config_path)
    sft_cfg = raw_cfg["sft"]

    devices = jax.devices()
    num_chips = len(devices)
    print(f"[sft] mode={mode} backend={jax.default_backend()} chips={num_chips}", flush=True)

    resolved_tok = _resolve_tokenizer_path(tokenizer_path, hf_repo, hf_token, cache_dir)
    arrays, special_ids = _load_or_build_sft_arrays(
        mode=mode,
        sft_cfg=sft_cfg,
        tokenizer_path=resolved_tok,
        hf_repo=hf_repo,
        hf_token=hf_token,
        cache_dir=cache_dir,
    )
    train_tokens = arrays["train_tokens"]
    train_mask = arrays["train_loss_mask"]
    val_tokens = arrays["val_tokens"]
    val_mask = arrays["val_loss_mask"]
    eos_id = special_ids["eos_id"]

    plan = build_sft_plan(sft_cfg, num_train_rows=int(train_tokens.shape[0]), mode=mode)
    print(
        f"[sft] train_rows={train_tokens.shape[0]} val_rows={val_tokens.shape[0]} "
        f"seq={plan.seq_len} total_steps={plan.total_steps} warmup={plan.warmup_steps}",
        flush=True,
    )

    mesh = Mesh(mesh_utils.create_device_mesh((num_chips,)), axis_names=("data",))
    replicated_sharding = NamedSharding(mesh, PartitionSpec())
    data_sharding = NamedSharding(mesh, PartitionSpec("data", None))
    dtype_name = str(sft_cfg.get("dtype", "bfloat16"))

    init_model = build_archon_flax_module(
        model_cfg,
        dtype_name=dtype_name,
        remat_every_n=1,
        use_splash=False,
    )

    def lr_schedule(step: Any) -> Any:
        step_f = step.astype(jnp.float32)
        warmup = jnp.maximum(1.0, jnp.asarray(plan.warmup_steps, dtype=jnp.float32))
        decay_len = jnp.maximum(1.0, jnp.asarray(plan.total_steps - plan.warmup_steps, dtype=jnp.float32))
        w_lr = plan.peak_lr * (step_f + 1.0) / warmup
        progress = jnp.minimum(1.0, jnp.maximum(0.0, step_f - warmup) / decay_len)
        d_lr = plan.min_lr + (plan.peak_lr - plan.min_lr) * 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
        return jnp.where(step_f < warmup, w_lr, d_lr)

    optimizer = optax.chain(
        optax.clip_by_global_norm(float(sft_cfg["grad_clip_norm"])),
        optax.adamw(
            learning_rate=lr_schedule,
            b1=float(sft_cfg["beta1"]),
            b2=float(sft_cfg["beta2"]),
            weight_decay=float(sft_cfg["weight_decay"]),
        ),
    )

    rng = jax.random.PRNGKey(0)
    dummy_tokens = jnp.zeros((1, 256), dtype=jnp.int32)
    dummy_segs = jnp.zeros((1, 256), dtype=jnp.int32)
    params = init_model.init(rng, dummy_tokens, dummy_segs)
    opt_state = optimizer.init(params)

    sft_remote_prefix = f"checkpoints/{mode}-sft"
    default_base_prefix = "checkpoints/pilot-3b" if mode != "full-20b" else "checkpoints/full-20b"
    resolved_base = base_ckpt_prefix or default_base_prefix

    start_step = 0
    resumed_sft = (
        None
        if mode == "smoke"
        else _try_download_latest_checkpoint(ckpt_root / "sft", sft_remote_prefix, hf_repo, hf_token)
    )
    if resumed_sft is not None:
        template = {"params": jax.device_get(params), "opt_state": jax.device_get(opt_state)}
        restored = ocp.PyTreeCheckpointer().restore(str(resumed_sft / "orbax"), item=template)
        params = restored["params"]
        opt_state = restored["opt_state"]
        meta = json.loads((resumed_sft / "trainer_meta.json").read_text(encoding="utf-8"))
        start_step = int(meta["step"])
        print(f"[sft-resume] Resumed {sft_remote_prefix} at step={start_step}", flush=True)
    elif mode != "smoke":
        base_dir = _try_download_latest_checkpoint(
            ckpt_root / "base", resolved_base, hf_repo, hf_token
        )
        if base_dir is None:
            raise RuntimeError(f"Could not find base pretrain checkpoint at {resolved_base}")
        template = {"params": jax.device_get(params), "opt_state": jax.device_get(opt_state)}
        try:
            restored = ocp.PyTreeCheckpointer().restore(str(base_dir / "orbax"), item=template)
        except Exception:
            restored = ocp.PyTreeCheckpointer().restore(str(base_dir / "orbax"))
        params = restored["params"]
        base_meta = json.loads((base_dir / "trainer_meta.json").read_text(encoding="utf-8"))
        print(
            f"[sft-init] Loaded base pretrain weights from {resolved_base} "
            f"(step={base_meta['step']}, loss={base_meta['last_loss']:.4f})",
            flush=True,
        )

    params = jax.device_put(params, replicated_sharding)
    opt_state = jax.device_put(opt_state, replicated_sharding)

    base_ce_chunk = int(sft_cfg["chunked_ce_size"])
    base_grad_accum = int(sft_cfg["grad_accum_steps"])
    global_batch = plan.global_batch_size
    seq_len = plan.seq_len
    auto_tune_hbm = bool(sft_cfg.get("auto_tune_hbm", True))
    hbm_budget_bytes = int(float(sft_cfg.get("hbm_budget_gib", 14.5)) * (1024**3))
    use_splash_cfg = str(sft_cfg.get("use_splash", "auto")).lower()

    if use_splash_cfg in ("true", "1", "yes"):
        use_splash = True
    elif use_splash_cfg == "auto":
        probe_mb = max(1, global_batch // (base_grad_accum * num_chips))
        use_splash = probe_splash_attention(model_cfg, probe_mb, seq_len, dtype_name=dtype_name)
    else:
        use_splash = False

    def _build_step_and_eval(prof: HBMProfile, splash_flag: bool) -> tuple[Any, Any]:
        step_model = build_archon_flax_module(
            model_cfg,
            dtype_name=dtype_name,
            remat_every_n=prof.remat_every_n,
            use_splash=splash_flag,
            q_block_size=prof.q_block_size,
        )

        def _micro_loss(p: Any, tok_u16: Any, msk_u8: Any) -> Any:
            tokens_mb = tok_u16.astype(jnp.int32)
            segs_mb = compute_segment_ids_jax(tokens_mb, eos_id)
            hidden, embed_table = step_model.apply(p, tokens_mb, segs_mb)
            targets = tokens_mb[:, 1:]
            same_seg = segs_mb[:, :-1] == segs_mb[:, 1:]
            mask = jnp.where(same_seg, msk_u8[:, 1:].astype(jnp.float32), 0.0)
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
        def _train_step_single(p: Any, opt_s: Any, tok_u16: Any, msk_u8: Any) -> tuple[Any, Any, Any]:
            mean_loss, mean_grads = grad_fn(p, tok_u16, msk_u8)
            updates, new_opt_s = optimizer.update(mean_grads, opt_s, p)
            new_p = optax.apply_updates(p, updates)
            return new_p, new_opt_s, mean_loss

        @jax.jit
        def _train_step_accum(p: Any, opt_s: Any, tok_u16: Any, msk_u8: Any) -> tuple[Any, Any, Any]:
            def _accum_body(carry: tuple[Any, Any], pair: tuple[Any, Any]) -> tuple[tuple[Any, Any], None]:
                loss_acc, grads_acc = carry
                t_mb, m_mb = pair
                loss_mb, grads_mb = grad_fn(p, t_mb, m_mb)
                return (loss_acc + loss_mb, jax.tree.map(lambda a, b: a + b, grads_acc, grads_mb)), None

            zero_grads = jax.tree.map(jnp.zeros_like, p)
            (loss_sum, grads_sum), _ = jax.lax.scan(
                _accum_body,
                (jnp.asarray(0.0, dtype=jnp.float32), zero_grads),
                (tok_u16, msk_u8),
            )
            inv_accum = jnp.asarray(1.0 / float(prof.grad_accum_steps), dtype=jnp.float32)
            mean_loss = loss_sum * inv_accum
            mean_grads = jax.tree.map(lambda g: g * inv_accum, grads_sum)
            updates, new_opt_s = optimizer.update(mean_grads, opt_s, p)
            new_p = optax.apply_updates(p, updates)
            return new_p, new_opt_s, mean_loss

        @jax.jit
        def _eval_micro_loss(p: Any, tok_u16: Any, msk_u8: Any) -> Any:
            return _micro_loss(p, tok_u16, msk_u8)

        train_fn = _train_step_single if prof.grad_accum_steps == 1 else _train_step_accum
        return train_fn, _eval_micro_loss

    candidates = (
        build_candidate_hbm_profiles(global_batch, num_chips, base_grad_accum, base_ce_chunk)
        if (auto_tune_hbm and jax.default_backend() == "tpu")
        else [HBMProfile("safe_baseline", base_grad_accum, 1, base_ce_chunk, True, 1024)]
    )

    def _compile_for_splash(splash_flag: bool) -> tuple[HBMProfile, Any, Any, int | None]:
        def _probe(prof: HBMProfile) -> tuple[Any, int | None]:
            train_fn, eval_fn = _build_step_and_eval(prof, splash_flag)
            if prof.grad_accum_steps == 1:
                b_shape = (global_batch, seq_len)
                b_shard = data_sharding
            else:
                b_shape = (prof.grad_accum_steps, global_batch // prof.grad_accum_steps, seq_len)
                b_shard = NamedSharding(mesh, PartitionSpec(None, "data", None))
            dummy_t = jax.ShapeDtypeStruct(b_shape, jnp.uint16, sharding=b_shard)
            dummy_m = jax.ShapeDtypeStruct(b_shape, jnp.uint8, sharding=b_shard)
            compiled = train_fn.lower(params, opt_state, dummy_t, dummy_m).compile()
            return (compiled, eval_fn), estimate_compiled_hbm_bytes(compiled)

        chosen_p, (comp_s, ev_fn), hbm_b = select_hbm_profile(candidates, _probe, hbm_budget_bytes)
        return chosen_p, comp_s, ev_fn, hbm_b

    try:
        chosen_prof, compiled_step, eval_micro_loss, hbm_bytes = _compile_for_splash(use_splash)
    except Exception:
        if use_splash:
            print("[attn] SFT Splash compile failed; falling back to Pure-XLA GQA.", flush=True)
            chosen_prof, compiled_step, eval_micro_loss, hbm_bytes = _compile_for_splash(False)
        else:
            raise

    hbm_msg = f"{hbm_bytes / (1024**3):.2f} GiB/chip" if hbm_bytes else "unknown HBM"
    print(f"[sft-hbm] selected={chosen_prof.name} ({hbm_msg})", flush=True)

    def _put_pair(tok_np: np.ndarray, msk_np: np.ndarray) -> tuple[Any, Any]:
        if chosen_prof.grad_accum_steps == 1:
            return (
                jax.device_put(np.ascontiguousarray(tok_np, dtype=np.uint16), data_sharding),
                jax.device_put(np.ascontiguousarray(msk_np, dtype=np.uint8), data_sharding),
            )
        mg = tok_np.shape[0] // chosen_prof.grad_accum_steps
        sh = NamedSharding(mesh, PartitionSpec(None, "data", None))
        return (
            jax.device_put(np.ascontiguousarray(tok_np.reshape(chosen_prof.grad_accum_steps, mg, seq_len), dtype=np.uint16), sh),
            jax.device_put(np.ascontiguousarray(msk_np.reshape(chosen_prof.grad_accum_steps, mg, seq_len), dtype=np.uint8), sh),
        )

    def _run_val_loss() -> float:
        eval_bs = max(num_chips, global_batch // chosen_prof.grad_accum_steps)
        losses: list[float] = []
        for start in range(0, min(val_tokens.shape[0], eval_bs * 4), eval_bs):
            vt = val_tokens[start : start + eval_bs]
            vm = val_mask[start : start + eval_bs]
            if vt.shape[0] < eval_bs:
                break
            vt_d = jax.device_put(np.ascontiguousarray(vt, dtype=np.uint16), data_sharding)
            vm_d = jax.device_put(np.ascontiguousarray(vm, dtype=np.uint8), data_sharding)
            losses.append(float(eval_micro_loss(params, vt_d, vm_d)))
        return float(np.mean(losses)) if losses else 0.0

    epochs = 1 if mode == "smoke" else int(sft_cfg["epochs"])
    all_batches: list[tuple[np.ndarray, np.ndarray]] = []
    for ep in range(epochs):
        all_batches.extend(_iter_epoch_batches(train_tokens, train_mask, global_batch, seed=100 + ep))
    all_batches = all_batches[: plan.total_steps]

    session_start = time.monotonic()
    last_ckpt_time = session_start
    ckpt_every_steps = int(sft_cfg["checkpoint_every_steps"])
    ckpt_every_secs = float(sft_cfg["checkpoint_every_minutes"]) * 60.0
    eval_every_steps = int(sft_cfg["eval_every_steps"])
    log_every_steps = max(1, int(sft_cfg["log_every_steps"]))
    max_session_secs = float(sft_cfg["max_session_minutes"]) * 60.0

    uploader = _AsyncHFUploader()
    step = start_step
    last_loss = 0.0
    val_loss = _run_val_loss()
    print(f"[sft-eval step {step}] val_loss={val_loss:.4f}", flush=True)

    last_log_time = time.monotonic()
    last_log_step = step
    try:
        while step < len(all_batches):
            bt, bm = all_batches[step]
            bt_d, bm_d = _put_pair(bt, bm)
            params, opt_state, loss_jax = compiled_step(params, opt_state, bt_d, bm_d)
            step += 1

            now = time.monotonic()
            due_ckpt = (step % ckpt_every_steps == 0) or ((now - last_ckpt_time) >= ckpt_every_secs)
            due_exit = (now - session_start) >= max_session_secs
            due_eval = (step % eval_every_steps == 0) or (step == len(all_batches))
            due_log = (step % log_every_steps == 0) or (step == len(all_batches)) or (mode == "smoke")
            is_final = step == len(all_batches)

            if due_log or due_eval or due_ckpt or due_exit or is_final:
                last_loss = float(loss_jax)

            if due_log:
                dt = max(1e-6, now - last_log_time)
                d_steps = max(1, step - last_log_step)
                tok_per_sec = float(d_steps * global_batch * seq_len) / dt
                last_log_time = now
                last_log_step = step
                print(
                    f"[sft step {step}/{len(all_batches)}] lr={compute_sft_lr(step - 1, plan):.2e} "
                    f"loss={last_loss:.4f} ({tok_per_sec:,.0f} tok/s)",
                    flush=True,
                )

            if due_eval:
                val_loss = _run_val_loss()
                print(f"[sft-eval step {step}] val_loss={val_loss:.4f}", flush=True)

            if due_ckpt or due_exit or is_final:
                save_checkpoint_and_sync(
                    ckpt_root=ckpt_root / "sft",
                    step=step,
                    params=params,
                    opt_state=opt_state,
                    loader_state={"step": step, "tokens_consumed": step * global_batch * seq_len},
                    loss_val=last_loss,
                    remote_prefix=sft_remote_prefix,
                    hf_repo=hf_repo,
                    hf_token=hf_token,
                    uploader=uploader,
                    wait_for_upload=(due_exit or is_final),
                )
                last_ckpt_time = now

            if due_exit:
                print("[sft-exit] Clean session boundary reached.", flush=True)
                break
    finally:
        uploader.close()

    hf_export_dir: Path | None = None
    if export_hf and step >= len(all_batches):
        hf_export_dir = cache_dir / "hf_export" / f"{mode}-sft"
        host_params = jax.device_get(params)
        export_flax_params_to_hf(
            params=host_params,
            model_cfg=model_cfg,
            tokenizer_path=resolved_tok,
            output_dir=hf_export_dir,
            dtype="float16",
        )
        print(f"[sft-export] Exported HF LlamaForCausalLM (float16) to {hf_export_dir}", flush=True)
        if hf_repo:
            remote_hf = f"hf_exports/{mode}-sft"
            _upload_dir_to_hf(hf_export_dir, remote_hf, hf_repo, hf_token)
            print(f"[sft-export] Uploaded HF model to {hf_repo}/{remote_hf}", flush=True)

    return {
        "mode": mode,
        "step": step,
        "total_steps": len(all_batches),
        "last_loss": last_loss,
        "val_loss": val_loss,
        "hf_export_dir": str(hf_export_dir) if hf_export_dir else None,
    }
