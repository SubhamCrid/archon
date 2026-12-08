"""Archon-150M Llama-style decoder-only Transformer for JAX / TPU v5e-8.

Key 16 GiB/chip HBM optimizations:
- GQA 3:1 (12 Q heads, 4 KV heads, head_dim=64)
- Document-isolated segment-reset RoPE (`theta=100000.0`)
- `jax.checkpoint` (`remat`) around each Transformer block
- Static prefix-sliced Q-chunked Causal+Segment Attention (`q_block=1024`, `@jax.checkpoint`),
  capping attention score memory at <= 768 MiB without nested `lax.scan`/`lax.cond` stalls
  or Pallas `libtpu` date-check failures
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
    """Pure-NumPy reference for static prefix-sliced Q-chunked causal+segment attention."""
    bsz, seq_len, n_heads, head_dim = q.shape
    n_kv_heads = k.shape[2]
    repeat_factor = n_heads // n_kv_heads
    k_exp = np.repeat(k, repeat_factor, axis=2) if repeat_factor > 1 else k
    v_exp = np.repeat(v, repeat_factor, axis=2) if repeat_factor > 1 else v

    scale = head_dim**-0.5
    chunks: list[np.ndarray] = []

    for q_start in range(0, seq_len, q_block_size):
        q_end = min(seq_len, q_start + q_block_size)
        q_blk = q[:, q_start:q_end].astype(np.float32)
        k_pref = k_exp[:, :q_end].astype(np.float32)
        v_pref = v_exp[:, :q_end].astype(np.float32)

        q_pos = np.arange(q_start, q_end)[None, None, :, None]
        kv_pos = np.arange(0, q_end)[None, None, None, :]
        q_seg = segment_ids[:, None, q_start:q_end, None]
        kv_seg = segment_ids[:, None, None, :q_end]

        scores = np.einsum("bqhd,bkhd->bhqk", q_blk, k_pref) * scale
        allowed = (kv_pos <= q_pos) & (q_seg == kv_seg)
        scores = np.where(allowed, scores, -1e9)
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores) * allowed
        probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-6)
        chunks.append(np.einsum("bhqk,bkhd->bqhd", probs, v_pref))

    return np.concatenate(chunks, axis=1)


def _apply_rope(x: Any, positions: Any, head_dim: int, theta: float) -> Any:
    """Apply NeoX-style rotary position embeddings to `(B, T, H, D)` tensors."""
    import jax.numpy as jnp

    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim))
    )
    freqs = positions[..., None].astype(jnp.float32) * inv_freq[None, None, :]
    cos = jnp.cos(freqs)[:, :, None, :].astype(x.dtype)
    sin = jnp.sin(freqs)[:, :, None, :].astype(x.dtype)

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
    """Static prefix-sliced Q-chunked Causal+Segment Attention for fast XLA TPU execution."""
    import jax
    import jax.numpy as jnp

    seq_len = q.shape[1]
    head_dim = q.shape[3]
    repeat_factor = n_heads // n_kv_heads
    if repeat_factor > 1:
        k_exp = jnp.repeat(k, repeat_factor, axis=2)
        v_exp = jnp.repeat(v, repeat_factor, axis=2)
    else:
        k_exp, v_exp = k, v

    scale = jnp.asarray(head_dim**-0.5, dtype=jnp.float32)
    out_chunks: list[Any] = []

    for q_start in range(0, seq_len, q_block_size):
        q_end = min(seq_len, q_start + q_block_size)
        q_blk = q[:, q_start:q_end]
        k_pref = k_exp[:, :q_end]
        v_pref = v_exp[:, :q_end]

        q_pos = jnp.arange(q_start, q_end, dtype=jnp.int32)[None, None, :, None]
        kv_pos = jnp.arange(0, q_end, dtype=jnp.int32)[None, None, None, :]
        q_seg = segment_ids[:, None, q_start:q_end, None]
        kv_seg = segment_ids[:, None, None, :q_end]
        allowed = (kv_pos <= q_pos) & (q_seg == kv_seg)

        @jax.checkpoint
        def _attend_chunk(qb: Any, kp: Any, vp: Any, mask: Any) -> Any:
            scores = (
                jnp.einsum("bqhd,bkhd->bhqk", qb.astype(jnp.float32), kp.astype(jnp.float32))
                * scale
            )
            scores = jnp.where(mask, scores, -1e9)
            probs = jax.nn.softmax(scores, axis=-1).astype(qb.dtype)
            return jnp.einsum("bhqk,bkhd->bqhd", probs, vp)

        out_chunks.append(_attend_chunk(q_blk, k_pref, v_pref, allowed))

    return out_chunks[0] if len(out_chunks) == 1 else jnp.concatenate(out_chunks, axis=1)


def _splash_or_blockwise_attention(
    q: Any,
    k: Any,
    v: Any,
    segment_ids: Any,
    n_heads: int,
    n_kv_heads: int,
    use_splash: bool = False,
) -> Any:
    """Compute causal document-isolated attention safely on TPU and CPU."""
    import jax
    import jax.numpy as jnp

    seq_len = q.shape[1]
    if (
        use_splash
        and os.environ.get("ARCHON_USE_SPLASH", "0") == "1"
        and jax.default_backend() == "tpu"
        and seq_len >= 128
        and seq_len % 128 == 0
    ):
        from jax.experimental.pallas.ops.tpu import splash_attention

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

    return _q_chunked_attention_jax(
        q=q,
        k=k,
        v=v,
        segment_ids=segment_ids,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        q_block_size=1024,
    )


def build_archon_flax_module(
    cfg: ModelConfig,
    dtype_name: str = "bfloat16",
    use_remat: bool = True,
    use_splash: bool = False,
) -> Any:
    """Construct the Flax Linen `ArchonTransformer` matching `ModelConfig`."""
    import jax.numpy as jnp
    from flax import linen as nn

    compute_dtype = getattr(jnp, dtype_name)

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
        def __call__(self, x: Any, positions: Any, segment_ids: Any) -> Any:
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

            q = _apply_rope(q, positions, cfg.head_dim, cfg.rope_theta)
            k = _apply_rope(k, positions, cfg.head_dim, cfg.rope_theta)

            attn_out = _splash_or_blockwise_attention(
                q=q,
                k=k,
                v=v,
                segment_ids=segment_ids,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                use_splash=use_splash,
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

    block_cls = nn.remat(TransformerBlock) if use_remat else TransformerBlock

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

            for layer_idx in range(cfg.n_layers):
                x = block_cls(name=f"block_{layer_idx}")(x, positions, segment_ids)

            hidden = RMSNorm(name="final_norm")(x)
            return hidden, embed_table

    return ArchonTransformer()
