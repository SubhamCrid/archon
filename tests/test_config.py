"""Tests for Archon model config and parameter estimation."""

from pathlib import Path

from archon.config import load_model_config, load_yaml_config


def test_archon_150m_config_math() -> None:
    cfg_path = Path("F:/projects/AI/archon/configs/archon_150m.yaml")
    model = load_model_config(cfg_path)
    counts = model.estimate_params()

    assert model.creator == "Subham Roy"
    assert model.vocab_size % 128 == 0
    assert model.head_dim == 64
    assert model.max_seq_len == 4096
    assert counts["lm_head"] == 0  # tied embeddings
    assert counts["total"] == 151_023_360

    raw = load_yaml_config(cfg_path)
    pretrain = raw["pretrain"]
    mix_sum = sum(pretrain["mix"].values())
    assert abs(mix_sum - 1.0) < 1e-6

    curr = pretrain["curriculum"]
    assert abs(curr["stage1_fraction"] + curr["stage2_fraction"] - 1.0) < 1e-6
    assert pretrain["micro_batch_size_per_chip"] * pretrain["grad_accum_steps"] * 8 == pretrain["global_batch_size"]
    assert 60 <= pretrain["max_session_minutes"] <= 525
    assert 60 <= raw["sft"]["max_session_minutes"] <= 525
