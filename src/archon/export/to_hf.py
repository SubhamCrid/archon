"""Convert Archon Flax/Orbax checkpoints to Hugging Face `LlamaForCausalLM` (`safetensors`)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from archon.config import ModelConfig, load_model_config
from archon.protocol import (
    BOS_TOKEN,
    EOS_TOKEN,
    IM_END,
    PAD_TOKEN,
    build_jinja_chat_template,
)


def _unwrap_flax_params(params: dict[str, Any]) -> dict[str, Any]:
    if "params" in params and isinstance(params["params"], dict):
        return params["params"]
    return params


def flax_params_to_hf_state_dict(
    params: dict[str, Any],
    cfg: ModelConfig,
    dtype: str = "float16",
) -> dict[str, np.ndarray]:
    """Map an Archon Flax Linen parameter pytree to HF `LlamaForCausalLM` weight names."""
    root = _unwrap_flax_params(params)
    np_dtype = {"float16": np.float16, "float32": np.float32}[dtype]

    def _arr(val: Any, transpose: bool = False) -> np.ndarray:
        arr = np.asarray(val, dtype=np.float32)
        if transpose:
            arr = arr.T
        return np.ascontiguousarray(arr.astype(np_dtype))

    state: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": _arr(root["embed_tokens"], transpose=False),
        "model.norm.weight": _arr(root["final_norm"]["scale"], transpose=False),
    }

    for idx in range(cfg.n_layers):
        blk = root[f"block_{idx}"]
        prefix = f"model.layers.{idx}"
        state[f"{prefix}.input_layernorm.weight"] = _arr(blk["attn_norm"]["scale"])
        state[f"{prefix}.post_attention_layernorm.weight"] = _arr(blk["mlp_norm"]["scale"])
        state[f"{prefix}.self_attn.q_proj.weight"] = _arr(blk["q_proj"]["kernel"], transpose=True)
        state[f"{prefix}.self_attn.k_proj.weight"] = _arr(blk["k_proj"]["kernel"], transpose=True)
        state[f"{prefix}.self_attn.v_proj.weight"] = _arr(blk["v_proj"]["kernel"], transpose=True)
        state[f"{prefix}.self_attn.o_proj.weight"] = _arr(blk["o_proj"]["kernel"], transpose=True)
        state[f"{prefix}.mlp.gate_proj.weight"] = _arr(blk["gate_proj"]["kernel"], transpose=True)
        state[f"{prefix}.mlp.up_proj.weight"] = _arr(blk["up_proj"]["kernel"], transpose=True)
        state[f"{prefix}.mlp.down_proj.weight"] = _arr(blk["down_proj"]["kernel"], transpose=True)

    if not cfg.tie_embeddings:
        state["lm_head.weight"] = _arr(root["embed_tokens"], transpose=False)
    return state


def _resolve_special_ids_from_json(tokenizer_path: Path) -> dict[str, int]:
    raw = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    mapping: dict[str, int] = {}
    for entry in raw.get("added_tokens", []):
        mapping[str(entry["content"])] = int(entry["id"])
    vocab = raw.get("model", {}).get("vocab", {})
    for tok in (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, IM_END):
        if tok not in mapping and tok in vocab:
            mapping[tok] = int(vocab[tok])
    return {
        "pad_id": mapping.get(PAD_TOKEN, 0),
        "bos_id": mapping.get(BOS_TOKEN, 1),
        "eos_id": mapping.get(EOS_TOKEN, 2),
        "im_end_id": mapping.get(IM_END, 4),
    }


def build_hf_llama_config(
    cfg: ModelConfig,
    special_ids: dict[str, int],
    dtype: str = "float16",
) -> dict[str, Any]:
    """Return a Hugging Face `LlamaForCausalLM` `config.json` dictionary."""
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.d_model,
        "intermediate_size": cfg.d_ff,
        "num_hidden_layers": cfg.n_layers,
        "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": cfg.max_seq_len,
        "initializer_range": 0.02,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "tie_word_embeddings": cfg.tie_embeddings,
        "attention_bias": cfg.use_bias,
        "mlp_bias": cfg.use_bias,
        "use_cache": True,
        "pad_token_id": special_ids["pad_id"],
        "bos_token_id": special_ids["bos_id"],
        "eos_token_id": [special_ids["im_end_id"], special_ids["eos_id"]],
        "torch_dtype": dtype,
    }


def export_flax_params_to_hf(
    params: dict[str, Any],
    model_cfg: ModelConfig,
    tokenizer_path: Path,
    output_dir: Path,
    dtype: str = "float16",
) -> Path:
    """Write a complete HF `LlamaForCausalLM` directory from Flax params + `tokenizer.json`."""
    from safetensors.numpy import save_file

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    special_ids = _resolve_special_ids_from_json(tokenizer_path)
    state_dict = flax_params_to_hf_state_dict(params, model_cfg, dtype=dtype)
    save_file(state_dict, str(output_dir / "model.safetensors"), metadata={"format": "pt"})

    config_dict = build_hf_llama_config(model_cfg, special_ids, dtype=dtype)
    (output_dir / "config.json").write_text(json.dumps(config_dict, indent=2), encoding="utf-8")

    gen_cfg = {
        "bos_token_id": special_ids["bos_id"],
        "eos_token_id": [special_ids["im_end_id"], special_ids["eos_id"]],
        "pad_token_id": special_ids["pad_id"],
        "do_sample": False,
        "max_new_tokens": 512,
    }
    (output_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2), encoding="utf-8")

    shutil.copy2(tokenizer_path, output_dir / "tokenizer.json")
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": BOS_TOKEN,
        "eos_token": IM_END,
        "pad_token": PAD_TOKEN,
        "clean_up_tokenization_spaces": False,
        "model_max_length": model_cfg.max_seq_len,
        "chat_template": build_jinja_chat_template(),
    }
    (output_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2), encoding="utf-8")
    special_map = {
        "bos_token": BOS_TOKEN,
        "eos_token": IM_END,
        "pad_token": PAD_TOKEN,
    }
    (output_dir / "special_tokens_map.json").write_text(json.dumps(special_map, indent=2), encoding="utf-8")
    return output_dir


def llama_forward_np(
    hf_state: dict[str, np.ndarray],
    cfg: ModelConfig,
    token_ids: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy `LlamaForCausalLM` reference forward pass (returns float32 logits)."""
    x = hf_state["model.embed_tokens.weight"][token_ids].astype(np.float32)
    bsz, seq_len, _ = x.shape
    pos = np.arange(seq_len, dtype=np.float32)
    inv_freq = 1.0 / (cfg.rope_theta ** (np.arange(0, cfg.head_dim, 2, dtype=np.float32) / float(cfg.head_dim)))
    freqs = pos[:, None] * inv_freq[None, :]
    cos = np.cos(freqs)[None, :, None, :]
    sin = np.sin(freqs)[None, :, None, :]
    half = cfg.head_dim // 2

    def _rmsnorm(h: np.ndarray, w: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(np.square(h), axis=-1, keepdims=True) + cfg.rms_norm_eps)
        return (h / rms) * w.astype(np.float32)

    causal = np.tril(np.ones((seq_len, seq_len), dtype=bool))[None, None, :, :]
    rep = cfg.n_heads // cfg.n_kv_heads

    for idx in range(cfg.n_layers):
        p = f"model.layers.{idx}"
        h = _rmsnorm(x, hf_state[f"{p}.input_layernorm.weight"])
        q = (h @ hf_state[f"{p}.self_attn.q_proj.weight"].astype(np.float32).T).reshape(
            bsz, seq_len, cfg.n_heads, cfg.head_dim
        )
        k = (h @ hf_state[f"{p}.self_attn.k_proj.weight"].astype(np.float32).T).reshape(
            bsz, seq_len, cfg.n_kv_heads, cfg.head_dim
        )
        v = (h @ hf_state[f"{p}.self_attn.v_proj.weight"].astype(np.float32).T).reshape(
            bsz, seq_len, cfg.n_kv_heads, cfg.head_dim
        )

        q = np.concatenate([q[..., :half] * cos - q[..., half:] * sin, q[..., :half] * sin + q[..., half:] * cos], axis=-1)
        k = np.concatenate([k[..., :half] * cos - k[..., half:] * sin, k[..., :half] * sin + k[..., half:] * cos], axis=-1)
        k_exp = np.repeat(k, rep, axis=2)
        v_exp = np.repeat(v, rep, axis=2)

        scores = np.einsum("bqhd,bkhd->bhqk", q, k_exp) * (cfg.head_dim**-0.5)
        scores = np.where(causal, scores, -1e9)
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
        attn_out = np.einsum("bhqk,bkhd->bqhd", probs, v_exp).reshape(bsz, seq_len, cfg.d_model)
        x = x + attn_out @ hf_state[f"{p}.self_attn.o_proj.weight"].astype(np.float32).T

        m = _rmsnorm(x, hf_state[f"{p}.post_attention_layernorm.weight"])
        gate = m @ hf_state[f"{p}.mlp.gate_proj.weight"].astype(np.float32).T
        up = m @ hf_state[f"{p}.mlp.up_proj.weight"].astype(np.float32).T
        silu_gate = gate / (1.0 + np.exp(-gate))
        x = x + (silu_gate * up) @ hf_state[f"{p}.mlp.down_proj.weight"].astype(np.float32).T

    hidden = _rmsnorm(x, hf_state["model.norm.weight"])
    return hidden @ hf_state["model.embed_tokens.weight"].astype(np.float32).T


def verify_hf_export_equivalence(
    params: dict[str, Any],
    model_cfg: ModelConfig,
    hf_dir: Path,
    seed: int = 0,
) -> float:
    """Verify HF `LlamaForCausalLM` logits match Flax `ArchonTransformer` (`max_abs_diff < 1e-3`)."""
    import jax
    import jax.numpy as jnp
    import torch
    from transformers import AutoModelForCausalLM

    from archon.model.transformer import build_archon_flax_module

    rng = np.random.default_rng(seed)
    tokens_np = rng.integers(3, model_cfg.vocab_size, size=(1, 16), dtype=np.int32)
    segs_np = np.zeros_like(tokens_np, dtype=np.int32)

    flax_mod = build_archon_flax_module(model_cfg, dtype_name="float32", remat_every_n=0, use_splash=False)
    hidden_jax, embed_jax = flax_mod.apply(params, jnp.asarray(tokens_np), jnp.asarray(segs_np))
    logits_flax = np.asarray(jax.device_get(hidden_jax @ embed_jax.T), dtype=np.float32)

    hf_model = AutoModelForCausalLM.from_pretrained(str(hf_dir), torch_dtype=torch.float32)
    hf_model.eval()
    with torch.no_grad():
        logits_hf = hf_model(torch.tensor(tokens_np, dtype=torch.long)).logits.numpy().astype(np.float32)

    max_diff = float(np.max(np.abs(logits_flax - logits_hf)))
    print(f"[export-verify] max_abs_diff={max_diff:.6f}", flush=True)
    if max_diff >= 1e-3:
        raise AssertionError(f"HF export max_abs_diff {max_diff:.6f} >= 1e-3")
    return max_diff


def export_orbax_dir_to_hf(
    config_path: Path,
    orbax_dir: Path,
    tokenizer_path: Path,
    output_dir: Path,
    dtype: str = "float16",
) -> Path:
    """Restore an Orbax checkpoint directory and export it to HF `LlamaForCausalLM`."""
    import orbax.checkpoint as ocp

    model_cfg = load_model_config(config_path)
    restored = ocp.PyTreeCheckpointer().restore(str(orbax_dir))
    params = restored["params"] if "params" in restored else restored
    return export_flax_params_to_hf(
        params=params,
        model_cfg=model_cfg,
        tokenizer_path=tokenizer_path,
        output_dir=output_dir,
        dtype=dtype,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Archon Orbax checkpoint to HF LlamaForCausalLM.")
    parser.add_argument("--config", type=Path, default=Path("configs/archon_150m.yaml"))
    parser.add_argument("--orbax-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()

    out = export_orbax_dir_to_hf(
        config_path=args.config,
        orbax_dir=args.orbax_dir,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        dtype=args.dtype,
    )
    print(f"Exported HF model to {out}")


if __name__ == "__main__":
    main()
