"""Configuration loader and parameter-count utilities for Archon."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    """Transformer architecture hyperparameters for Archon."""

    name: str
    vocab_size: int
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    max_seq_len: int
    rope_theta: float
    rms_norm_eps: float
    tie_embeddings: bool
    use_bias: bool
    creator: str = "Subham Roy"

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must divide n_heads ({self.n_heads})")
        return self.d_model // self.n_heads

    def estimate_params(self) -> dict[str, int]:
        """Return exact parameter counts for embeddings, transformer blocks, and total."""
        kv_dim = self.n_kv_heads * self.head_dim
        attn_params = (
            self.d_model * self.d_model
            + 2 * self.d_model * kv_dim
            + self.d_model * self.d_model
        )
        # SwiGLU uses gate, up, and down projections.
        mlp_params = 3 * self.d_model * self.d_ff
        norm_params = 2 * self.d_model
        block_params = attn_params + mlp_params + norm_params

        embed_params = self.vocab_size * self.d_model
        lm_head_params = 0 if self.tie_embeddings else self.vocab_size * self.d_model
        final_norm_params = self.d_model

        total = embed_params + lm_head_params + self.n_layers * block_params + final_norm_params
        return {
            "embedding": embed_params,
            "lm_head": lm_head_params,
            "transformer_blocks": self.n_layers * block_params,
            "final_norm": final_norm_params,
            "total": total,
        }


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a dictionary."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model_config(path: str | Path) -> ModelConfig:
    """Load the `model` section from an Archon YAML config."""
    raw = load_yaml_config(path)["model"]
    return ModelConfig(**raw)
