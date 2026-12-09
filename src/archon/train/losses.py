"""Memory-efficient chunked cross-entropy losses for 16 GiB TPU v5e chips."""

from __future__ import annotations

from typing import Any

import numpy as np


def chunked_cross_entropy_np(
    hidden_states: np.ndarray,
    targets: np.ndarray,
    embed_weight: np.ndarray,
    chunk_size: int = 1024,
    loss_mask: np.ndarray | None = None,
) -> float:
    """Pure-NumPy reference chunked float32 cross-entropy (for local CPU verification)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    flat_h = hidden_states.reshape(-1, hidden_states.shape[-1]).astype(np.float32)
    flat_t = targets.reshape(-1).astype(np.int64)
    if loss_mask is None:
        flat_m = np.ones(flat_t.shape[0], dtype=np.float32)
    else:
        flat_m = loss_mask.reshape(-1).astype(np.float32)

    total_loss = 0.0
    total_weight = float(flat_m.sum())
    if total_weight <= 0:
        return 0.0

    w_t = embed_weight.astype(np.float32).T
    for start in range(0, flat_h.shape[0], chunk_size):
        end = min(start + chunk_size, flat_h.shape[0])
        logits = flat_h[start:end] @ w_t
        max_logit = np.max(logits, axis=-1, keepdims=True)
        shifted = logits - max_logit
        logsumexp = np.log(np.sum(np.exp(shifted), axis=-1)) + max_logit[:, 0]
        target_logits = logits[np.arange(end - start), flat_t[start:end]]
        nll = logsumexp - target_logits
        total_loss += float(np.sum(nll * flat_m[start:end]))

    return total_loss / total_weight


def chunked_cross_entropy_loss(
    hidden_states: Any,
    targets: Any,
    embed_weight: Any,
    chunk_size: int = 1024,
    loss_mask: Any | None = None,
    use_remat: bool = True,
    matmul_dtype: str = "bfloat16",
) -> Any:
    """Compute float32 cross-entropy in `chunk_size` slices with BF16 MXU matmuls.

    Uses `matmul_dtype` inputs with `preferred_element_type=float32` accumulation so
    the TPU MXU runs at full speed while producing exact `float32` logits for
    `logsumexp`, keeping peak logits HBM bounded per 16 GiB TPU chip.
    """
    import jax
    import jax.numpy as jnp

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    d_model = hidden_states.shape[-1]
    flat_h = hidden_states.reshape(-1, d_model)
    flat_t = targets.reshape(-1)
    if loss_mask is None:
        flat_m = jnp.ones(flat_t.shape[0], dtype=jnp.float32)
    else:
        flat_m = loss_mask.reshape(-1).astype(jnp.float32)

    n_tokens = flat_h.shape[0]
    rem = n_tokens % chunk_size
    if rem != 0:
        pad = chunk_size - rem
        flat_h = jnp.pad(flat_h, ((0, pad), (0, 0)))
        flat_t = jnp.pad(flat_t, (0, pad))
        flat_m = jnp.pad(flat_m, (0, pad))

    num_chunks = flat_h.shape[0] // chunk_size
    h_chunks = flat_h.reshape(num_chunks, chunk_size, d_model)
    t_chunks = flat_t.reshape(num_chunks, chunk_size)
    m_chunks = flat_m.reshape(num_chunks, chunk_size)

    compute_dtype = getattr(jnp, matmul_dtype)
    w_t = embed_weight.astype(compute_dtype).T

    def _chunk_nll_body(carry: Any, chunk_inputs: tuple[Any, Any, Any]) -> tuple[Any, Any]:
        h_c, t_c, m_c = chunk_inputs
        logits = jax.lax.dot_general(
            h_c.astype(compute_dtype),
            w_t,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        logsumexp = jax.scipy.special.logsumexp(logits, axis=-1)
        target_logits = jnp.take_along_axis(logits, t_c[:, None], axis=-1)[:, 0]
        nll = (logsumexp - target_logits) * m_c
        return carry + jnp.sum(nll), None

    _chunk_nll = jax.checkpoint(_chunk_nll_body) if use_remat else _chunk_nll_body

    total_loss, _ = jax.lax.scan(
        _chunk_nll,
        jnp.asarray(0.0, dtype=jnp.float32),
        (h_chunks, t_chunks, m_chunks),
    )
    denom = jnp.maximum(jnp.sum(flat_m), jnp.asarray(1.0, dtype=jnp.float32))
    return total_loss / denom
