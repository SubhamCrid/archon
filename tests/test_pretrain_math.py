"""Pure-NumPy/Python tests for WSD schedule, segment-reset RoPE, chunked CE, and bootstrap."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from archon.config import load_yaml_config
from archon.data.pack_shards import compute_segment_ids
from archon.model.transformer import compute_segment_positions_np, q_chunked_attention_np
from archon.train.losses import chunked_cross_entropy_np
from archon.train.pretrain import (
    HBMProfile,
    _prune_old_hf_checkpoints,
    build_candidate_hbm_profiles,
    build_wsd_plan,
    compute_wsd_lr,
    estimate_compiled_hbm_bytes,
    select_best_benchmarked_profile,
    select_hbm_profile,
)
from scripts.kaggle_bootstrap import build_pip_install_cmd


def test_wsd_schedule_pilot_and_full_20b() -> None:
    pretrain_cfg = load_yaml_config(Path("F:/projects/AI/archon/configs/archon_150m.yaml"))["pretrain"]

    full_plan = build_wsd_plan(pretrain_cfg, mode="full-20b", num_chips=8)
    assert full_plan.tokens_per_step == 524_288
    assert full_plan.warmup_steps == 2000
    assert full_plan.stage1_tokens == 16_000_000_000

    assert compute_wsd_lr(0, full_plan) < full_plan.peak_lr
    assert abs(compute_wsd_lr(1999, full_plan) - full_plan.peak_lr) < 1e-12
    assert abs(compute_wsd_lr(2500, full_plan) - full_plan.peak_lr) < 1e-12
    assert abs(compute_wsd_lr(full_plan.total_steps, full_plan) - full_plan.min_lr) < 1e-12

    pilot_plan = build_wsd_plan(pretrain_cfg, mode="pilot-3b", num_chips=8)
    assert pilot_plan.target_tokens == 3_000_000_000
    assert pilot_plan.stage1_tokens == 2_400_000_000
    assert pilot_plan.stable_until_steps < pilot_plan.total_steps


def test_segment_reset_rope_positions() -> None:
    eos = 2
    tokens = np.array(
        [
            [1, 10, 11, eos, 1, 20, eos, 1, 30, 31],
            [1, 40, eos, 1, 50, 51, 52, eos, 1, 60],
        ],
        dtype=np.uint16,
    )
    seg_ids = compute_segment_ids(tokens, eos_id=eos)
    positions = compute_segment_positions_np(seg_ids)

    assert positions[0].tolist() == [0, 1, 2, 3, 0, 1, 2, 0, 1, 2]
    assert positions[1].tolist() == [0, 1, 2, 0, 1, 2, 3, 4, 0, 1]


def test_chunked_cross_entropy_matches_full_vocab_softmax() -> None:
    rng = np.random.default_rng(7)
    bsz, seq_len, d_model, vocab = 2, 7, 16, 37
    hidden = rng.normal(size=(bsz, seq_len, d_model)).astype(np.float32)
    embed = rng.normal(size=(vocab, d_model)).astype(np.float32)
    targets = rng.integers(0, vocab, size=(bsz, seq_len), dtype=np.int32)
    mask = np.ones((bsz, seq_len), dtype=np.float32)
    mask[0, 3] = 0.0
    mask[1, 6] = 0.0

    # Exact reference full logits cross-entropy
    logits = hidden @ embed.T
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    log_probs = logits - np.log(np.sum(np.exp(logits), axis=-1, keepdims=True))
    nll = -np.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
    expected = float(np.sum(nll * mask) / np.sum(mask))

    for chunk_size in (3, 4, 16):
        actual = chunked_cross_entropy_np(hidden, targets, embed, chunk_size=chunk_size, loss_mask=mask)
        assert abs(actual - expected) < 1e-6


def test_kaggle_bootstrap_never_installs_jax_tpu(tmp_path: Path) -> None:
    pin_file = tmp_path / "pins.txt"
    cmd = build_pip_install_cmd("tpu", constraints_file=pin_file)
    joined = " ".join(cmd)
    assert "jax[tpu]" not in joined
    assert "libtpu" not in joined
    assert "-c" in cmd
    assert "flax>=0.8.5" in cmd


def test_blockwise_flash_attention_matches_full_attention() -> None:
    rng = np.random.default_rng(11)
    bsz, seq_len, n_heads, n_kv_heads, head_dim = 2, 12, 6, 2, 8
    q = rng.normal(size=(bsz, seq_len, n_heads, head_dim)).astype(np.float32)
    k = rng.normal(size=(bsz, seq_len, n_kv_heads, head_dim)).astype(np.float32)
    v = rng.normal(size=(bsz, seq_len, n_kv_heads, head_dim)).astype(np.float32)
    seg_ids = np.array(
        [
            [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2],
            [0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2],
        ],
        dtype=np.int32,
    )

    # Full-matrix reference causal + segment-isolated GQA attention
    k_exp = np.repeat(k, n_heads // n_kv_heads, axis=2)
    v_exp = np.repeat(v, n_heads // n_kv_heads, axis=2)
    scores = np.einsum("bqhd,bkhd->bhqk", q, k_exp) * (head_dim**-0.5)
    causal = np.tril(np.ones((seq_len, seq_len), dtype=bool))[None, None, :, :]
    same_seg = seg_ids[:, None, :, None] == seg_ids[:, None, None, :]
    scores = np.where(causal & same_seg, scores, -1e9)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    expected = np.einsum("bhqk,bkhd->bqhd", probs, v_exp)

    actual = q_chunked_attention_np(q, k, v, seg_ids, q_block_size=4)
    assert np.max(np.abs(actual - expected)) < 1e-5

    for blk in (1, 3, 12, 24):
        blk_actual = q_chunked_attention_np(q, k, v, seg_ids, q_block_size=blk)
        assert np.max(np.abs(blk_actual - expected)) < 1e-5

    # Verify (G*Q)-merged GQA matmul reshape matches full attention identically.
    group_size = n_heads // n_kv_heads
    q_m = np.transpose(q.reshape(bsz, seq_len, n_kv_heads, group_size, head_dim), (0, 2, 3, 1, 4)).reshape(
        bsz, n_kv_heads, group_size * seq_len, head_dim
    )
    k_m = np.transpose(k, (0, 2, 1, 3))
    v_m = np.transpose(v, (0, 2, 1, 3))
    s_m = np.einsum("bmqd,bmkd->bmqk", q_m, k_m) * (head_dim**-0.5)
    s_g = s_m.reshape(bsz, n_kv_heads, group_size, seq_len, seq_len)
    mask = (causal & same_seg)[:, None, :, :, :]
    s_g = np.where(mask.reshape(bsz, 1, 1, seq_len, seq_len), s_g, -1e9)
    s_g = s_g - np.max(s_g, axis=-1, keepdims=True)
    p_g = np.exp(s_g)
    p_g = (p_g / np.sum(p_g, axis=-1, keepdims=True)).reshape(bsz, n_kv_heads, group_size * seq_len, seq_len)
    out_m = np.einsum("bmqk,bmkd->bmqd", p_g, v_m)
    out_merged = np.transpose(
        out_m.reshape(bsz, n_kv_heads, group_size, seq_len, head_dim), (0, 3, 1, 2, 4)
    ).reshape(bsz, seq_len, n_heads, head_dim)
    assert np.max(np.abs(out_merged - expected)) < 1e-5


def test_hbm_profile_selector_budget_and_oom_fallback() -> None:
    profiles_4096 = build_candidate_hbm_profiles(
        batch_rows=128,
        num_chips=8,
        base_grad_accum=4,
        base_ce_chunk=1024,
    )
    assert profiles_4096[0].name == "fast_ga4_noremat"
    assert profiles_4096[-1].name == "safe_baseline"
    assert all(128 % (p.grad_accum_steps * 8) == 0 for p in profiles_4096)
    assert all(p.ce_remat is True for p in profiles_4096)

    # All remat_every_n=0 profiles must precede any remat_every_n>0 fallback.
    noremat_indices = [i for i, p in enumerate(profiles_4096) if p.remat_every_n == 0]
    remat_indices = [i for i, p in enumerate(profiles_4096) if p.remat_every_n > 0]
    assert max(noremat_indices) < min(remat_indices)

    # Verify SFT batch_rows=64 compatibility.
    profiles_sft = build_candidate_hbm_profiles(batch_rows=64, num_chips=8, base_grad_accum=2, base_ce_chunk=2048)
    assert all(64 % (p.grad_accum_steps * 8) == 0 for p in profiles_sft)

    budget_bytes = int(14.5 * (1024**3))

    def _fake_probe(prof: HBMProfile) -> tuple[str, int]:
        if prof.name == "fast_ga4_noremat":
            raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory")
        if prof.name == "fast_ga2_noremat":
            return ("compiled_over", int(15.2 * (1024**3)))
        return (f"compiled_{prof.name}", int(11.8 * (1024**3)))

    chosen, compiled, hbm_bytes = select_hbm_profile(profiles_4096, _fake_probe, budget_bytes)
    assert chosen.name == "fast_ga4_noremat_q2k"
    assert compiled == "compiled_fast_ga4_noremat_q2k"
    assert hbm_bytes == int(11.8 * (1024**3))


def test_select_best_benchmarked_profile_picks_fastest_distinct_ga() -> None:
    profiles = build_candidate_hbm_profiles(batch_rows=128, num_chips=8, base_grad_accum=4, base_ce_chunk=1024)
    budget_bytes = int(14.5 * (1024**3))

    def _fake_probe(prof: HBMProfile) -> tuple[str, int]:
        if prof.name == "fast_ga2_noremat":
            raise RuntimeError("OOM")
        return (f"compiled_{prof.name}", int(12.0 * (1024**3)))

    timings = {
        "fast_ga4_noremat": 3.30,
        "fast_ga4_noremat_q2k": 4.05,
        "bal_ga2_remat3": 2.95,
    }
    chosen, compiled, _ = select_best_benchmarked_profile(
        profiles,
        _fake_probe,
        lambda prof, _c: timings[prof.name],
        budget_bytes,
        max_bench_candidates=2,
    )
    assert chosen.name == "bal_ga2_remat3"
    assert compiled == "compiled_bal_ga2_remat3"


def test_prune_old_hf_checkpoints_keeps_latest_and_squashes() -> None:
    class _Item:
        def __init__(self, path: str) -> None:
            self.path = path

    class _FakeApi:
        def __init__(self) -> None:
            self.deleted: list[list[str]] = []
            self.squashed = 0

        def list_repo_tree(self, **_kwargs: object) -> list[_Item]:
            return [
                _Item("checkpoints/full-20b/latest_meta.json"),
                _Item("checkpoints/full-20b/step_0000001"),
                _Item("checkpoints/full-20b/step_0000345"),
                _Item("checkpoints/full-20b/step_0001000"),
                _Item("checkpoints/full-20b/step_0002344"),
            ]

        def delete_files(self, *, delete_patterns: list[str], **_kwargs: object) -> None:
            self.deleted.append(delete_patterns)

        def super_squash_history(self, **_kwargs: object) -> None:
            self.squashed += 1

    fake_api = _FakeApi()
    pruned = _prune_old_hf_checkpoints(
        remote_prefix="checkpoints/full-20b",
        hf_repo="SubhamCrid/archon-artifacts",
        hf_token="tok",
        keep_last=2,
        api=fake_api,
    )
    assert pruned == ["step_0000001", "step_0000345"]
    assert fake_api.deleted == [
        [
            "checkpoints/full-20b/step_0000001/**",
            "checkpoints/full-20b/step_0000345/**",
        ]
    ]
    assert fake_api.squashed == 1


def test_estimate_compiled_hbm_bytes_handles_none_and_alias() -> None:
    class _MemObj:
        temp_size_in_bytes = 8 * (1024**3)
        argument_size_in_bytes = 2 * (1024**3)
        output_size_in_bytes = 2 * (1024**3)
        generated_code_size_in_bytes = 128 * (1024**2)
        alias_size_in_bytes = 2 * (1024**3)

    class _FakeCompiled:
        def memory_analysis(self) -> _MemObj:
            return _MemObj()

    class _BrokenCompiled:
        def memory_analysis(self) -> None:
            raise NotImplementedError("CPU backend")

    est = estimate_compiled_hbm_bytes(_FakeCompiled())
    assert est == 10 * (1024**3) + 128 * (1024**2)
    assert estimate_compiled_hbm_bytes(_BrokenCompiled()) is None
