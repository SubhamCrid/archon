"""Archon-150M Llama-style decoder-only Transformer for JAX / TPU v5e-8.

Key 16 GiB/chip HBM & throughput optimizations:
- GQA-native grouped attention (12 Q heads = 4 KV groups x 3, zero 3x KV copy)
- Document-isolated segment-reset RoPE (`theta=100000.0`)
- Selective `jax.checkpoint` (`remat_every_n`) across Transformer blocks
- Optional startup-probed Pallas SplashAttention with Pure-XLA BF16-MXU
  (`preferred_element_type=float32`) Q-chunked fallback (`@jax.checkpoint`)
- Tied input/output embeddings returning `(B, T, d_model)` hidden states for chunked CE
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from archon.config import ModelConfig


def compute_segment_positions_np(segment_ids: np.ndarray) -> np.ndarray:
    """Compute segment-reset positional indices `[0, 1, 2, ...]` per packed document."""
    seq_len = segment_ids.shape[-1]
    idx = np.arange(seq_len, dtype=np.int32)
    is_start = np.zeros_like(segment_ids, dtype=bool)
    is_start[..., 0] = True
    if seq_len > 1:
        is_start[..., 1:] = segment_ids[..., 1:] != segment_ids[..., :-1]
    start_indices = np.maximum.accumulate(np.where(is_start, idx, 0), axis=-1)
    return idx - start_indices


def compute_segment_positions_jax(segment_ids: Any) -> Any:
    """Vectorized JAX implementation of document-isolated RoPE position IDs."""
    import jax
    import jax.numpy as jnp

    seq_len = segment_ids.shape[-1]
    idx = jnp.arange(seq_len, dtype=jnp.int32)
    is_start = jnp.zeros(segment_ids.shape, dtype=bool).at[..., 0].set(True)
    if seq_len > 1:
        is_start = is_start.at[..., 1:].set(segment_ids[..., 1:] != segment_ids[..., :-1])
    raw_starts = jnp.where(is_start, idx, 0)
    start_indices = jax.lax.associative_scan(jnp.maximum, raw_starts, axis=-1)
    return idx - start_indices


def q_chunked_attention_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    segment_ids: np.ndarray,
    q_block_size: int = 4,
) -> np.ndarray:
    """Pure-NumPy reference for GQA-native Q-chunked causal+segment attention."""
    bsz, seq_len, n_heads, head_dim = q.shape
    n_kv_heads = k.shape[2]
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
    group_size = n_heads // n_kv_heads

    scale = head_dim**-0.5
    chunks: list[np.ndarray] = []

    for q_start in range(0, seq_len, q_block_size):
        q_end = min(seq_len, q_start + q_block_size)
        q_len = q_end - q_start
        qb_g = q[:, q_start:q_end].reshape(bsz, q_len, n_kv_heads, group_size, head_dim).astype(np.float32)
        k_pref = k[:, :q_end].astype(np.float32)
        v_pref = v[:, :q_end].astype(np.float32)

        q_pos = np.arange(q_start, q_end)[None, None, None, :, None]
        kv_pos = np.arange(0, q_end)[None, None, None, None, :]
        q_seg = segment_ids[:, None, None, q_start:q_end, None]
        kv_seg = segment_ids[:, None, None, None, :q_end]

        scores = np.einsum("bqmgd,bkmd->bmgqk", qb_g, k_pref) * scale
        allowed = (kv_pos <= q_pos) & (q_seg == kv_seg)
        scores = np.where(allowed, scores, -1e9)
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores) * allowed
        probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-6)
        out_g = np.einsum("bmgqk,bkmd->bqmgd", probs, v_pref)
        chunks.append(out_g.reshape(bsz, q_len, n_heads, head_dim))

    return np.concatenate(chunks, axis=1)


def _compute_rope_cos_sin(
    positions: Any, head_dim: int, theta: float, dtype: Any
) -> tuple[Any, Any]:
    """Precompute NeoX-style RoPE `(cos, sin)` tables once per forward pass."""
    import jax.numpy as jnp

    inv_freq = 1.0 / (
        theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim))
    )
    freqs = positions[..., None].astype(jnp.float32) * inv_freq[None, None, :]
    cos = jnp.cos(freqs)[:, :, None, :].astype(dtype)
    sin = jnp.sin(freqs)[:, :, None, :].astype(dtype)
    return cos, sin


def _apply_rope(
    x: Any,
    positions: Any,
    head_dim: int,
    theta: float,
    cos_sin: tuple[Any, Any] | None = None,
) -> Any:
    """Apply NeoX-style rotary position embeddings to `(B, T, H, D)` tensors."""
    import jax.numpy as jnp

    half_dim = head_dim // 2
    cos, sin = (
        cos_sin
        if cos_sin is not None
        else _compute_rope_cos_sin(positions, head_dim, theta, x.dtype)
    )

    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return jnp.concatenate([out1, out2], axis=-1)


def _q_chunked_attention_jax(
    q: Any,
    k: Any,
    v: Any,
    segment_ids: Any,
    n_heads: int,
    n_kv_heads: int,
    q_block_size: int = 1024,
) -> Any:
    """GQA-native Q-chunked Causal+Segment Attention using BF16 MXU + FP32 accum."""
    import jax
    import jax.numpy as jnp

    bsz, seq_len, _, head_dim = q.shape
    group_size = n_heads // n_kv_heads
    scale = jnp.asarray(head_dim**-0.5, dtype=jnp.float32)
    out_chunks: list[Any] = []

    for q_start in range(0, seq_len, q_block_size):
        q_end = min(seq_len, q_start + q_block_size)
        q_len = q_end - q_start
        q_blk = q[:, q_start:q_end]
        k_pref = k[:, :q_end]
        v_pref = v[:, :q_end]

        def _make_chunk_fn(qs: int, qe: int, ql: int) -> Any:
            @jax.checkpoint
            def _attend_chunk(qb: Any, kp: Any, vp: Any, seg_ids: Any) -> Any:
                q_pos = jnp.arange(qs, qe, dtype=jnp.int32)[None, None, None, :, None]
                kv_pos = jnp.arange(0, qe, dtype=jnp.int32)[None, None, None, None, :]
                q_seg = seg_ids[:, None, None, qs:qe, None]
                kv_seg = seg_ids[:, None, None, None, :qe]
                mask = (kv_pos <= q_pos) & (q_seg == kv_seg)

                qb_g = qb.reshape(bsz, ql, n_kv_heads, group_size, head_dim)
                # Merge (group_size, q_len) so TPU MXU avoids padding tiny group_size=3.
                qb_m = jnp.transpose(qb_g, (0, 2, 3, 1, 4)).reshape(
                    bsz, n_kv_heads, group_size * ql, head_dim
                )
                kp_m = jnp.transpose(kp, (0, 2, 1, 3))
                vp_m = jnp.transpose(vp, (0, 2, 1, 3))
                scores = (
                    jnp.einsum(
                        "bmqd,bmkd->bmqk",
                        qb_m,
                        kp_m,
                        preferred_element_type=jnp.float32,
                    )
                    * scale
                )
                scores_g = scores.reshape(bsz, n_kv_heads, group_size, ql, qe)
                scores_g = jnp.where(mask, scores_g, -1e9)
                probs_m = (
                    jax.nn.softmax(scores_g, axis=-1)
                    .astype(qb.dtype)
                    .reshape(bsz, n_kv_heads, group_size * ql, qe)
                )
                out_m = jnp.einsum(
                    "bmqk,bmkd->bmqd",
                    probs_m,
                    vp_m,
                    preferred_element_type=jnp.float32,
                ).astype(qb.dtype)
                out_g = out_m.reshape(bsz, n_kv_heads, group_size, ql, head_dim)
                return jnp.transpose(out_g, (0, 3, 1, 2, 4)).reshape(bsz, ql, n_heads, head_dim)

            return _attend_chunk

        out_chunks.append(_make_chunk_fn(q_start, q_end, q_len)(q_blk, k_pref, v_pref, segment_ids))

    return out_chunks[0] if len(out_chunks) == 1 else jnp.concatenate(out_chunks, axis=1)


def _run_splash_attention(
    q: Any,
    k: Any,
    v: Any,
    segment_ids: Any,
    n_heads: int,
    n_kv_heads: int,
) -> Any:
    """Execute Pallas SplashAttention for causal segment-isolated GQA."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas.ops.tpu import splash_attention

    seq_len = q.shape[1]
    repeat_factor = n_heads // n_kv_heads
    k_exp = jnp.repeat(k, repeat_factor, axis=2) if repeat_factor > 1 else k
    v_exp = jnp.repeat(v, repeat_factor, axis=2) if repeat_factor > 1 else v

    causal_mask = splash_attention.CausalMask(shape=(seq_len, seq_len))
    multi_mask = splash_attention.MultiHeadMask(masks=[causal_mask] * n_heads)
    block_size = 512 if seq_len % 512 == 0 else 128
    block_sizes = (
        splash_attention.BlockSizes.get_default()
        if hasattr(splash_attention.BlockSizes, "get_default")
        else splash_attention.BlockSizes(
            block_q=block_size,
            block_kv=block_size,
            block_kv_compute=block_size,
            block_q_dkv=block_size,
            block_kv_dkv=block_size,
            block_kv_dkv_compute=block_size,
            block_q_dq=block_size,
            block_kv_dq=block_size,
        )
    )
    kernel = splash_attention.make_splash_mha(
        mask=multi_mask,
        head_shards=1,
        q_seq_shards=1,
        block_sizes=block_sizes,
    )

    def _single_item(q_i: Any, k_i: Any, v_i: Any, seg_i: Any) -> Any:
        res = kernel(q_i, k_i, v_i, segment_ids=splash_attention.SegmentIds(q=seg_i, kv=seg_i))
        return res[0] if isinstance(res, tuple) else res

    out_t = jax.vmap(_single_item)(
        jnp.transpose(q, (0, 2, 1, 3)),
        jnp.transpose(k_exp, (0, 2, 1, 3)),
        jnp.transpose(v_exp, (0, 2, 1, 3)),
        segment_ids,
    )
    return jnp.transpose(out_t, (0, 2, 1, 3))


def probe_splash_attention(
    cfg: ModelConfig,
    micro_batch_per_chip: int,
    seq_len: int,
    dtype_name: str = "bfloat16",
) -> bool:
    """Test-compile SplashAttention (fwd+bwd) on TPU; return False cleanly if unsupported."""
    import jax
    import jax.numpy as jnp

    if jax.default_backend() != "tpu" or seq_len < 128 or seq_len % 128 != 0:
        return False

    compute_dtype = getattr(jnp, dtype_name)
    try:
        q_shape = jax.ShapeDtypeStruct(
            (micro_batch_per_chip, seq_len, cfg.n_heads, cfg.head_dim), compute_dtype
        )
        kv_shape = jax.ShapeDtypeStruct(
            (micro_batch_per_chip, seq_len, cfg.n_kv_heads, cfg.head_dim), compute_dtype
        )
        seg_shape = jax.ShapeDtypeStruct((micro_batch_per_chip, seq_len), jnp.int32)

        def _probe_loss(q_in: Any, k_in: Any, v_in: Any, seg_in: Any) -> Any:
            out = _run_splash_attention(q_in, k_in, v_in, seg_in, cfg.n_heads, cfg.n_kv_heads)
            return jnp.sum(out.astype(jnp.float32))

        jax.jit(jax.value_and_grad(_probe_loss, argnums=(0, 1, 2))).lower(
            q_shape, kv_shape, kv_shape, seg_shape
        ).compile()
        print(f"[attn] SplashAttention probe succeeded for seq_len={seq_len}.", flush=True)
        return True
    except Exception as exc:
        print(f"[attn] SplashAttention unavailable ({exc}); using Pure-XLA GQA kernel.", flush=True)
        return False


def _splash_or_blockwise_attention(
    q: Any,
    k: Any,
    v: Any,
    segment_ids: Any,
    n_heads: int,
    n_kv_heads: int,
    use_splash: bool = False,
    q_block_size: int = 1024,
) -> Any:
    """Compute causal document-isolated attention safely on TPU and CPU."""
    import jax

    seq_len = q.shape[1]
    if (
        use_splash
        and os.environ.get("ARCHON_USE_SPLASH", "1") != "0"
        and jax.default_backend() == "tpu"
        and seq_len >= 128
        and seq_len % 128 == 0
    ):
        return _run_splash_attention(
            q=q,
            k=k,
            v=v,
            segment_ids=segment_ids,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
        )

    return _q_chunked_attention_jax(
        q=q,
        k=k,
        v=v,
        segment_ids=segment_ids,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        q_block_size=q_block_size,
    )


def build_archon_flax_module(
    cfg: ModelConfig,
    dtype_name: str = "bfloat16",
    use_remat: bool = True,
    use_splash: bool = False,
    remat_every_n: int | None = None,
    q_block_size: int = 1024,
) -> Any:
    """Construct the Flax Linen `ArchonTransformer` matching `ModelConfig`."""
    import jax.numpy as jnp
    from flax import linen as nn

    compute_dtype = getattr(jnp, dtype_name)
    effective_remat_n = (1 if use_remat else 0) if remat_every_n is None else max(0, int(remat_every_n))

    class RMSNorm(nn.Module):
        eps: float = cfg.rms_norm_eps

        @nn.compact
        def __call__(self, x: Any) -> Any:
            scale = self.param("scale", nn.initializers.ones, (x.shape[-1],), jnp.float32)
            x_f32 = x.astype(jnp.float32)
            rms = jnp.sqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + self.eps)
            normed = x_f32 / rms
            return (normed * scale).astype(x.dtype)

    class TransformerBlock(nn.Module):
        @nn.compact
        def __call__(
            self,
            x: Any,
            positions: Any,
            segment_ids: Any,
            rope_cos_sin: tuple[Any, Any] | None = None,
        ) -> Any:
            h = RMSNorm(name="attn_norm")(x)
            kv_dim = cfg.n_kv_heads * cfg.head_dim
            q = nn.Dense(
                cfg.d_model,
                use_bias=cfg.use_bias,
                dtype=compute_dtype,
                param_dtype=jnp.float32,
                name="q_proj",
            )(h)
            k = nn.Dense(
                kv_dim,
                use_bias=cfg.use_bias,
                dtype=compute_dtype,
                param_dtype=jnp.float32,
                name="k_proj",
            )(h)
            v = nn.Dense(
                kv_dim,
                use_bias=cfg.use_bias,
                dtype=compute_dtype,
                param_dtype=jnp.float32,
                name="v_proj",
            )(h)

            bsz, seq_len, _ = h.shape
            q = q.reshape(bsz, seq_len, cfg.n_heads, cfg.head_dim)
            k = k.reshape(bsz, seq_len, cfg.n_kv_heads, cfg.head_dim)
            v = v.reshape(bsz, seq_len, cfg.n_kv_heads, cfg.head_dim)

            q = _apply_rope(q, positions, cfg.head_dim, cfg.rope_theta, cos_sin=rope_cos_sin)
            k = _apply_rope(k, positions, cfg.head_dim, cfg.rope_theta, cos_sin=rope_cos_sin)

            attn_out = _splash_or_blockwise_attention(
                q=q,
                k=k,
                v=v,
                segment_ids=segment_ids,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                use_splash=use_splash,
                q_block_size=q_block_size,
            )
            attn_out = attn_out.reshape(bsz, seq_len, cfg.d_model)
            x = x + nn.Dense(
                cfg.d_model,
                use_bias=cfg.use_bias,
                dtype=compute_dtype,
                param_dtype=jnp.float32,
                name="o_proj",
            )(attn_out)

            m = RMSNorm(name="mlp_norm")(x)
            gate = nn.Dense(
                cfg.d_ff,
                use_bias=cfg.use_bias,
                dtype=compute_dtype,
                param_dtype=jnp.float32,
                name="gate_proj",
            )(m)
            up = nn.Dense(
                cfg.d_ff,
                use_bias=cfg.use_bias,
                dtype=compute_dtype,
                param_dtype=jnp.float32,
                name="up_proj",
            )(m)
            swiglu = nn.silu(gate) * up
            x = x + nn.Dense(
                cfg.d_model,
                use_bias=cfg.use_bias,
                dtype=compute_dtype,
                param_dtype=jnp.float32,
                name="down_proj",
            )(swiglu)
            return x

    remat_block_cls = nn.remat(TransformerBlock)

    class ArchonTransformer(nn.Module):
        @nn.compact
        def __call__(self, token_ids: Any, segment_ids: Any) -> tuple[Any, Any]:
            embed_table = self.param(
                "embed_tokens",
                nn.initializers.normal(stddev=0.02),
                (cfg.vocab_size, cfg.d_model),
                jnp.float32,
            )
            x = embed_table[token_ids].astype(compute_dtype)
            positions = compute_segment_positions_jax(segment_ids)
            rope_cos_sin = _compute_rope_cos_sin(
                positions, cfg.head_dim, cfg.rope_theta, compute_dtype
            )

            for layer_idx in range(cfg.n_layers):
                apply_remat = effective_remat_n > 0 and (layer_idx % effective_remat_n == 0)
                cls = remat_block_cls if apply_remat else TransformerBlock
                x = cls(name=f"block_{layer_idx}")(
                    x, positions, segment_ids, rope_cos_sin=rope_cos_sin
                )

            hidden = RMSNorm(name="final_norm")(x)
            return hidden, embed_table

    return ArchonTransformer()
