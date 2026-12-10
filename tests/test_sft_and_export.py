"""Unit tests for SFT normalization, assistant loss masking, offline sandbox, HF export, and eval."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from archon.config import ModelConfig, load_model_config, load_yaml_config
from archon.eval.eval_bilingual import has_clean_devanagari, score_identity_response
from archon.export.to_hf import (
    build_hf_llama_config,
    flax_params_to_hf_state_dict,
    llama_forward_np,
)
from archon.protocol import (
    CREATOR_NAME,
    EOS_TOKEN,
    IM_END,
    format_conversation,
    parse_tool_calls,
)
from archon.sft.format_sft import (
    build_identity_dialogues,
    normalize_hinglish_instruct_row,
    normalize_indic_align_row,
    normalize_smoltalk_row,
    normalize_toolace_row,
    pack_sft_examples,
    render_conversation_with_assistant_spans,
    tokenize_conversation_with_loss_mask,
)
from archon.sft.offline_web_sandbox import (
    OfflineWebSandbox,
    format_webpage_markdown,
    generate_offline_web_qa_dialogues,
)
from archon.train.sft import build_sft_plan, compute_sft_lr
from archon.train.sft_t4 import build_length_bucketed_batches


class _CharMockTokenizer:
    """Deterministic offset-aware mock tokenizer for local unit tests."""

    def __init__(self) -> None:
        self._special = {
            "<|pad|>": 0,
            "<|bos|>": 1,
            "<|eos|>": 2,
            "<|im_start|>": 3,
            "<|im_end|>": 4,
            "<|tool_call|>": 5,
            "<|/tool_call|>": 6,
            "<|tool_response|>": 7,
            "<|/tool_response|>": 8,
        }

    def get_vocab(self) -> dict[str, int]:
        return dict(self._special)

    def token_to_id(self, tok: str) -> int | None:
        return self._special.get(tok)

    def encode(self, text: str) -> object:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in self._special.items():
                if text.startswith(tok, i):
                    ids.append(tid)
                    offsets.append((i, i + len(tok)))
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(16 + (ord(text[i]) % 1000))
                offsets.append((i, i + 1))
                i += 1
        return type("Enc", (), {"ids": ids, "offsets": offsets})()


def test_sft_config_and_schedule() -> None:
    raw = load_yaml_config(Path("F:/projects/AI/archon/configs/archon_150m.yaml"))
    sft = raw["sft"]
    assert abs(sum(sft["mix"].values()) - 1.0) < 1e-6
    assert sft["micro_batch_size_per_chip"] * sft["grad_accum_steps"] * 8 == sft["global_batch_size"]

    plan = build_sft_plan(sft, num_train_rows=3200, mode="pilot-3b")
    assert plan.seq_len == 2048
    assert plan.total_steps == 100
    assert compute_sft_lr(0, plan) < plan.peak_lr
    assert abs(compute_sft_lr(plan.warmup_steps - 1, plan) - plan.peak_lr) < 1e-12
    assert abs(compute_sft_lr(plan.total_steps, plan) - plan.min_lr) < 1e-12


def test_offline_web_sandbox_search_fetch_and_dialogues() -> None:
    sb = OfflineWebSandbox()
    res = sb.execute_tool("web_search", {"query": "RBI monetary policy repo rate"})
    assert len(res["results"]) >= 1
    assert "monetary-policy-2026" in res["results"][0]["url"]

    page = sb.execute_tool("fetch_webpage", {"url": "https://docs.rbi.org.example/monetary-policy-2026"})
    assert page["status"] == 200
    assert page["markdown"].startswith("# RBI Monetary Policy Statement Overview\nSource:")
    assert "6.00 percent" in page["markdown"]

    err_page = sb.execute_tool("fetch_webpage", {"url": "https://weather.archive.example/missing-forecast-404"})
    assert err_page["status"] == 404

    long_md = format_webpage_markdown("Title", "https://x.test", "A" * 10000, max_chars=500)
    assert len(long_md) <= 500
    assert long_md.endswith("[... truncated]")

    dlgs = generate_offline_web_qa_dialogues(count=30, seed=42, sandbox=sb)
    assert len(dlgs) == 30
    rendered_first = format_conversation(dlgs[0]["messages"], tools=dlgs[0]["tools"])
    calls, errors = parse_tool_calls(rendered_first)
    assert errors == []
    assert len(calls) == 2
    assert [c.name for c in calls] == ["web_search", "fetch_webpage"]


def test_sft_normalizers_and_identity_dialogues() -> None:
    toolace_row = {
        "system": (
            'Here is a list of functions in JSON format that you can invoke:\n'
            '[{"name": "Market Trends API", "description": "Trends", "parameters": {}}].\n'
            "Should you decide to return the function call(s)."
        ),
        "conversations": [
            {"from": "user", "value": "Check US market trends."},
            {"from": "assistant", "value": '[Market Trends API(trend_type="MARKET_INDEXES", country="us")]'},
            {"from": "tool", "value": '[{"name": "Market Trends API", "results": {"ok": true}}]'},
            {"from": "assistant", "value": "Here are the US market trends."},
        ],
    }
    norm_ta = normalize_toolace_row(toolace_row)
    assert norm_ta is not None
    assert len(norm_ta["tools"]) == 1
    assert norm_ta["messages"][2]["tool_calls"] == [
        {"name": "Market Trends API", "arguments": {"trend_type": "MARKET_INDEXES", "country": "us"}}
    ]

    # JSON booleans/null in ToolACE calls should also parse cleanly.
    toolace_json_row = {
        "system": 'Here is a list of functions in JSON format that you can invoke:\n[{"name": "Search"}].',
        "conversations": [
            {"from": "user", "value": "Search with flags"},
            {"from": "assistant", "value": '[Search(active=true, limit=null, tags=["a", false])]'},
        ],
    }
    norm_json = normalize_toolace_row(toolace_json_row)
    assert norm_json is not None
    assert norm_json["messages"][2]["tool_calls"] == [
        {"name": "Search", "arguments": {"active": True, "limit": None, "tags": ["a", False]}}
    ]

    # Base64 blobs should be filtered out cleanly.
    toolace_row["conversations"][2]["value"] = "data:image/png;base64,AAAA"
    assert normalize_toolace_row(toolace_row) is None

    indic_row = {"hin_Deva": [["भारत की राजधानी क्या है?", "भारत की राजधानी नई दिल्ली है।"]]}
    norm_in = normalize_indic_align_row(indic_row, script="hin_Deva")
    assert norm_in is not None and norm_in["messages"][1]["role"] == "user"

    hing_row = {"user_message": "Bhai kya haal hai?", "assistant_response": "Sab badhiya bhai!"}
    norm_hg = normalize_hinglish_instruct_row(hing_row)
    assert norm_hg is not None and norm_hg["messages"][2]["content"] == "Sab badhiya bhai!"

    smol_row = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}
    norm_sm = normalize_smoltalk_row(smol_row)
    assert norm_sm is not None and norm_sm["messages"][0]["role"] == "system"

    ident = build_identity_dialogues(count=15, seed=7)
    assert len(ident) == 15
    assert any(CREATOR_NAME in m["content"] for d in ident for m in d["messages"] if m["role"] == "assistant")


def test_assistant_only_loss_mask_and_sft_packing() -> None:
    tok = _CharMockTokenizer()
    messages = [
        {"role": "system", "content": "You are Archon."},
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    rendered, spans = render_conversation_with_assistant_spans(messages, append_eos=True)
    assert rendered.endswith(EOS_TOKEN)
    assert len(spans) == 1
    s, e = spans[0]
    assert rendered[s:e] == f"Hi there!{IM_END}"

    ex = tokenize_conversation_with_loss_mask(tok, messages, max_seq_len=256)
    assert ex is not None
    # Verify assistant tokens + <|im_end|> are masked 1, and trailing <|eos|> + prompt are 0.
    masked_chars = [int(x) for x, m in zip(ex.input_ids.tolist(), ex.loss_mask.tolist()) if m == 1]
    assert masked_chars[-1] == 4  # <|im_end|>
    assert int(ex.input_ids[-1]) == 2  # <|eos|>
    assert int(ex.loss_mask[-1]) == 0
    assert int(ex.loss_mask[0]) == 0  # <|bos|>

    packed_tok, packed_msk = pack_sft_examples([ex, ex, ex], seq_len=128, pad_id=0)
    assert packed_tok.dtype == np.uint16
    assert packed_msk.dtype == np.uint8
    assert packed_tok.shape == packed_msk.shape
    assert packed_tok.shape[1] == 128


def test_hf_export_mapping_and_forward_pass() -> None:
    small_cfg = ModelConfig(
        name="archon-tiny",
        vocab_size=64,
        n_layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=48,
        max_seq_len=64,
        rope_theta=100000.0,
        rms_norm_eps=1e-5,
        tie_embeddings=True,
        use_bias=False,
    )
    rng = np.random.default_rng(19)
    flax_params: dict[str, object] = {
        "embed_tokens": rng.normal(scale=0.02, size=(64, 32)).astype(np.float32),
        "final_norm": {"scale": np.ones(32, dtype=np.float32)},
    }
    for i in range(2):
        flax_params[f"block_{i}"] = {
            "attn_norm": {"scale": np.ones(32, dtype=np.float32)},
            "mlp_norm": {"scale": np.ones(32, dtype=np.float32)},
            "q_proj": {"kernel": rng.normal(scale=0.02, size=(32, 32)).astype(np.float32)},
            "k_proj": {"kernel": rng.normal(scale=0.02, size=(32, 16)).astype(np.float32)},
            "v_proj": {"kernel": rng.normal(scale=0.02, size=(32, 16)).astype(np.float32)},
            "o_proj": {"kernel": rng.normal(scale=0.02, size=(32, 32)).astype(np.float32)},
            "gate_proj": {"kernel": rng.normal(scale=0.02, size=(32, 48)).astype(np.float32)},
            "up_proj": {"kernel": rng.normal(scale=0.02, size=(32, 48)).astype(np.float32)},
            "down_proj": {"kernel": rng.normal(scale=0.02, size=(48, 32)).astype(np.float32)},
        }

    hf_state = flax_params_to_hf_state_dict({"params": flax_params}, small_cfg, dtype="float32")
    assert hf_state["model.layers.0.self_attn.k_proj.weight"].shape == (16, 32)
    assert "lm_head.weight" not in hf_state

    logits = llama_forward_np(hf_state, small_cfg, np.array([[1, 5, 9, 2]], dtype=np.int32))
    assert logits.shape == (1, 4, 64)
    assert np.isfinite(logits).all()

    full_cfg = load_model_config(Path("F:/projects/AI/archon/configs/archon_150m.yaml"))
    hf_cfg = build_hf_llama_config(full_cfg, {"pad_id": 0, "bos_id": 1, "eos_id": 2, "im_end_id": 4})
    assert hf_cfg["architectures"] == ["LlamaForCausalLM"]
    assert hf_cfg["tie_word_embeddings"] is True
    assert hf_cfg["num_key_value_heads"] == 4


def test_eval_scoring_helpers() -> None:
    assert has_clean_devanagari("मैं आर्कन हूँ, जिसे सुभम रॉय ने प्रशिक्षित किया है।")
    assert not has_clean_devanagari("Hello world")
    assert not has_clean_devanagari("ा गलत मात्रा")
    assert score_identity_response("I am Archon, trained by Subham Roy.")
    assert not score_identity_response("I am ChatGPT by OpenAI.")


def test_t4_length_bucketed_batches_mask_padding_and_prompts() -> None:
    tok = _CharMockTokenizer()
    ex_short = tokenize_conversation_with_loss_mask(
        tok,
        [
            {"role": "system", "content": "Archon"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hey!"},
        ],
        max_seq_len=256,
    )
    ex_long = tokenize_conversation_with_loss_mask(
        tok,
        [
            {"role": "system", "content": "Archon"},
            {"role": "user", "content": "Tell me something longer"},
            {"role": "assistant", "content": "Sure, here is a longer bilingual answer."},
        ],
        max_seq_len=256,
    )
    assert ex_short is not None and ex_long is not None
    batches = build_length_bucketed_batches([ex_short, ex_long], batch_size=2, pad_id=0, align_to=16)
    assert len(batches) == 1
    b = batches[0]
    assert b["input_ids"].shape[0] == 2
    assert b["input_ids"].shape[1] % 16 == 0
    assert (b["labels"][b["attention_mask"] == 0] == -100).all()
    assert (b["labels"] != -100).sum() > 0
