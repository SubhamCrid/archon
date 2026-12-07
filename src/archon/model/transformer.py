"""Archon-150M Llama-style decoder-only Transformer for JAX / TPU v5e-8.

Key 16 GiB/chip HBM optimizations:
- GQA 3:1 (12 Q heads, 4 KV heads, head_dim=64)
- Document-isolated segment-reset RoPE (`theta=100000.0`)
- `jax.checkpoint` (`remat`) around each Transformer block
- `splash_attention` (`CausalMask` + `SegmentIds`) on TPU, with pure-JAX fallback on CPU
- Tied input/output embeddings returning `(B, T, d_model)` hidden states for chunked CE
"""

from __future__ import annotations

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


def _apply_rope(x: Any, positions: Any, head_dim: int, theta: float) -> Any:
    """Apply NeoX-style rotary position embeddings to `(B, T, H, D)` tensors."""
    import jax.numpy as jnp

    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim))
    )
    freqs = positions[..., None].astype(jnp.float32) * inv_freq[None, None, :]  # (B, T, D/2)
    cos = jnp.cos(freqs)[:, :, None, :].astype(x.dtype)
    sin = jnp.sin(freqs)[:, :, None, :].astype(x.dtype)

    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return jnp.concatenate([out1, out2], axis=-1)


def _splash_or_fallback_attention(
    q: Any,
    k: Any,
    v: Any,
    segment_ids: Any,
    n_heads: int,
    n_kv_heads: int,
    use_splash: bool = True,
) -> Any:
    """Compute causal document-isolated attention via TPU Splash Attention or pure JAX."""
    import jax
    import jax.numpy as jnp

    batch, seq_len, _, head_dim = q.shape
    repeat_factor = n_heads // n_kv_heads
    if repeat_factor > 1:
        k_exp = jnp.repeat(k, repeat_factor, axis=2)
        v_exp = jnp.repeat(v, repeat_factor, axis=2)
    else:
        k_exp, v_exp = k, v

    if use_splash and jax.default_backend() == "tpu" and seq_len >= 128 and seq_len % 128 == 0:
        from jax.experimental.pallas.ops.tpu import splash_attention

        causal_mask = splash_attention.CausalMask(shape=(seq_len, seq_len))
        multi_mask = splash_attention.MultiHeadMask(masks=[causal_mask] * n_heads)
        block_size = 512 if seq_len % 512 == 0 else 128
        if hasattr(splash_attention.BlockSizes, "get_default"):
            block_sizes = splash_attention.BlockSizes.get_default()
        else:
            block_sizes = splash_attention.BlockSizes(
                block_q=block_size,
                block_kv=block_size,
                block_kv_compute=block_size,
                block_q_dkv=block_size,
                block_kv_dkv=block_size,
                block_kv_dkv_compute=block_size,
                block_q_dq=block_size,
                block_kv_dq=block_size,
            )
        kernel = splash_attention.make_splash_mha(
            mask=multi_mask,
            head_shards=1,
            q_seq_shards=1,
            block_sizes=block_sizes,
        )

        q_t = jnp.transpose(q, (0, 2, 1, 3))  # (B, H, T, D)
        k_t = jnp.transpose(k_exp, (0, 2, 1, 3))
        v_t = jnp.transpose(v_exp, (0, 2, 1, 3))

        def _single_item(q_i: Any, k_i: Any, v_i: Any, seg_i: Any) -> Any:
            seg = splash_attention.SegmentIds(q=seg_i, kv=seg_i)
            res = kernel(q_i, k_i, v_i, segment_ids=seg)
            return res[0] if isinstance(res, tuple) else res

        out_t = jax.vmap(_single_item)(q_t, k_t, v_t, segment_ids)
        return jnp.transpose(out_t, (0, 2, 1, 3))

    # Pure-JAX causal + segment fallback (CPU tests / non-TPU backends).
    scale = jnp.asarray(head_dim**-0.5, dtype=jnp.float32)
    scores = jnp.einsum("bthd,bshd->bhts", q.astype(jnp.float32), k_exp.astype(jnp.float32)) * scale
    causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))[None, None, :, :]
    same_seg = segment_ids[:, None, :, None] == segment_ids[:, None, None, :]
    allowed = causal & same_seg
    scores = jnp.where(allowed, scores, -1e9)
    probs = jax.nn.softmax(scores, axis=-1).astype(v_exp.dtype)
    return jnp.einsum("bhts,bshd->bthd", probs, v_exp)


def build_archon_flax_module(
    cfg: ModelConfig,
    dtype_name: str = "bfloat16",
    use_remat: bool = True,
    use_splash: bool = True,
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

            attn_out = _splash_or_fallback_attention(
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
