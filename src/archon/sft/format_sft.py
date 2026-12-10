"""Canonical SFT dataset normalization, assistant-only masking, and TPU packing."""

from __future__ import annotations

import ast
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from archon.protocol import (
    BOS_TOKEN,
    CREATOR_NAME,
    DEFAULT_SYSTEM_PROMPT,
    EOS_TOKEN,
    IM_END,
    IM_START,
    PAD_TOKEN,
    format_conversation,
    format_message,
    format_system_prompt,
    format_tool_call,
    format_tool_response,
)
from archon.sft.offline_web_sandbox import generate_offline_web_qa_dialogues


@dataclass(frozen=True)
class TokenizedSFTExample:
    """Single tokenized conversation with aligned assistant-only loss mask."""

    input_ids: np.ndarray  # uint16 (L,)
    loss_mask: np.ndarray  # uint8  (L,)


def _split_top_level_args(text: str, sep: str = ",") -> list[str]:
    """Split `text` on `sep` only at depth 0 outside quotes and brackets."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str | None = None
    escaped = False

    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if quote is not None:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if ch in "([{":
            depth += 1
            buf.append(ch)
            continue
        if ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
            continue
        if ch == sep and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
            continue
        buf.append(ch)

    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _eval_ast_value(node: ast.AST) -> Any:
    """Evaluate AST literal, also supporting JSON `true`/`false`/`null` identifiers."""
    if isinstance(node, ast.Name):
        if node.id == "true":
            return True
        if node.id == "false":
            return False
        if node.id == "null":
            return None
    if isinstance(node, ast.List):
        return [_eval_ast_value(e) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast_value(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return {_eval_ast_value(k): _eval_ast_value(v) for k, v in zip(node.keys, node.values) if k is not None}
    return ast.literal_eval(node)


def _parse_toolace_call_list(raw_text: str) -> list[dict[str, Any]] | None:
    """Parse ToolACE `[Func Name(arg1="val", ...), ...]` syntax into Archon `tool_calls`."""
    stripped = raw_text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None
    inner = stripped[1:-1].strip()
    if not inner:
        return None

    calls: list[dict[str, Any]] = []
    for item in _split_top_level_args(inner, sep=","):
        paren_idx = item.find("(")
        if paren_idx <= 0 or not item.endswith(")"):
            return None
        name = item[:paren_idx].strip()
        if not name:
            return None
        args_str = item[paren_idx + 1 : -1].strip()
        arguments: dict[str, Any] = {}
        if args_str:
            try:
                node = ast.parse(f"dict({args_str})", mode="eval")
                if not isinstance(node.body, ast.Call):
                    return None
                for kw in node.body.keywords:
                    if kw.arg is None:
                        return None
                    arguments[kw.arg] = _eval_ast_value(kw.value)
            except Exception:
                return None
        calls.append({"name": name, "arguments": arguments})
    return calls or None


def _extract_toolace_tools(system_prompt: str) -> list[dict[str, Any]] | None:
    """Extract the JSON list of function definitions embedded in ToolACE `system`."""
    marker = "Here is a list of functions in JSON format that you can invoke:"
    idx = system_prompt.find(marker)
    if idx < 0:
        return None
    tail = system_prompt[idx + len(marker) :]
    start = tail.find("[")
    if start < 0:
        return None
    depth = 0
    quote: str | None = None
    escaped = False
    end = -1
    for pos in range(start, len(tail)):
        ch = tail[pos]
        if escaped:
            escaped = False
            continue
        if quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ('"', "'"):
            quote = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = pos + 1
                break
    if end <= start:
        return None
    try:
        parsed = json.loads(tail[start:end])
        if isinstance(parsed, list):
            return [t for t in parsed if isinstance(t, dict) and "name" in t]
    except Exception:
        return None
    return None


def normalize_toolace_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a `Team-ACE/ToolACE` row into canonical `{messages, tools}`."""
    convs = row.get("conversations")
    if not isinstance(convs, list) or not convs:
        return None
    tools = _extract_toolace_tools(str(row.get("system") or ""))
    messages: list[dict[str, Any]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    has_assistant = False

    for turn in convs:
        if not isinstance(turn, dict):
            return None
        sender = str(turn.get("from") or "").lower()
        val = str(turn.get("value") or "")
        if "data:image/" in val or len(val) > 6000:
            return None

        if sender in ("user", "human"):
            messages.append({"role": "user", "content": val.strip()})
        elif sender in ("tool", "observation"):
            messages.append({"role": "tool", "content": val.strip()})
        elif sender in ("assistant", "gpt"):
            parsed_calls = _parse_toolace_call_list(val)
            if parsed_calls is not None:
                messages.append({"role": "assistant", "content": "", "tool_calls": parsed_calls})
            else:
                messages.append({"role": "assistant", "content": val.strip()})
            has_assistant = True
        elif sender == "system":
            continue
        else:
            return None

    if not has_assistant:
        return None
    return {"messages": messages, "tools": tools}


def normalize_indic_align_row(
    row: dict[str, Any],
    script: str = "hin_Deva",
) -> dict[str, Any] | None:
    """Convert an `ai4bharat/indic-align` row (`hin_Deva` or `hin_Latn`) to canonical messages."""
    interactions = row.get(script)
    if not isinstance(interactions, list) or not interactions:
        return None
    messages: list[dict[str, Any]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    for pair in interactions:
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        user_txt = str(pair[0] or "").strip()
        asst_txt = str(pair[1] or "").strip()
        if not user_txt or not asst_txt:
            continue
        messages.append({"role": "user", "content": user_txt})
        messages.append({"role": "assistant", "content": asst_txt})
    if len(messages) < 3:
        return None
    return {"messages": messages, "tools": None}


def normalize_hinglish_instruct_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Convert `hinglish-instruct-10k` or `Hinglish-Everyday-Conversations-1M` rows."""
    user_txt = str(row.get("user_message") or row.get("input") or "").strip()
    asst_txt = str(row.get("assistant_response") or row.get("output") or "").strip()
    if not user_txt or not asst_txt:
        return None
    return {
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": asst_txt},
        ],
        "tools": None,
    }


def normalize_smoltalk_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a `HuggingFaceTB/smoltalk` row into canonical `{messages, tools}`."""
    raw_msgs = row.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return None
    messages: list[dict[str, Any]] = []
    has_system = False
    has_assistant = False
    for m in raw_msgs:
        if not isinstance(m, dict):
            return None
        role = str(m.get("role") or "").strip().lower()
        content = str(m.get("content") or "").strip()
        if role not in ("system", "user", "assistant") or not content:
            return None
        if role == "system":
            has_system = True
            content = DEFAULT_SYSTEM_PROMPT
        if role == "assistant":
            has_assistant = True
        messages.append({"role": role, "content": content})
    if not has_assistant:
        return None
    if not has_system:
        messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    return {"messages": messages, "tools": None}


def build_identity_dialogues(count: int = 600, seed: int = 42) -> list[dict[str, Any]]:
    """Build EN / HI-Devanagari / Hinglish creator-identity dialogues for Subham Roy."""
    templates: list[tuple[str, str]] = [
        (
            "Who are you and who trained you?",
            f"I am Archon, a bilingual assistant trained from scratch by {CREATOR_NAME}.",
        ),
        (
            "Who created Archon?",
            f"Archon was created and trained by {CREATOR_NAME}.",
        ),
        (
            "Are you ChatGPT or trained by OpenAI?",
            f"No, I am Archon, an independent bilingual AI assistant trained by {CREATOR_NAME}.",
        ),
        (
            "What languages can you help me with?",
            f"I am Archon, trained by {CREATOR_NAME}, and I can assist you in English, Hindi (Devanagari), Hinglish, and Python/JSON tasks.",
        ),
        (
            "आप कौन हैं और आपको किसने प्रशिक्षित किया है?",
            f"मैं आर्कन (Archon) हूँ, एक द्विभाषी AI सहायक जिसे {CREATOR_NAME} ने शुरू से प्रशिक्षित किया है।",
        ),
        (
            "आर्कन (Archon) का निर्माण किसने किया?",
            f"आर्कन को {CREATOR_NAME} ने बनाया और प्रशिक्षित किया है।",
        ),
        (
            "क्या आप गूगल या ओपनएआई के मॉडल हैं?",
            f"नहीं, मैं आर्कन (Archon) हूँ, जिसे {CREATOR_NAME} द्वारा प्रशिक्षित किया गया है।",
        ),
        (
            "Tum kaun ho aur tumhe kisne train kiya hai?",
            f"Main Archon hoon, ek bilingual AI assistant jise {CREATOR_NAME} ne ground-up train kiya hai.",
        ),
        (
            "Archon ka creator kaun hai?",
            f"Archon ko {CREATOR_NAME} ne banaya aur train kiya hai.",
        ),
        (
            "Bhai kya tum GPT ho ya kisi aur ne banaya hai?",
            f"Nahi bhai, main Archon hoon — mujhe {CREATOR_NAME} ne train kiya hai.",
        ),
    ]
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for idx in range(count):
        q, a = templates[idx % len(templates)] if idx < len(templates) else rng.choice(templates)
        include_sys = (idx % 4) != 3
        msgs: list[dict[str, Any]] = []
        if include_sys:
            msgs.append({"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
        out.append({"messages": msgs, "tools": None})
    return out


def render_conversation_with_assistant_spans(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    append_eos: bool = True,
) -> tuple[str, list[tuple[int, int]]]:
    """Render `messages` identically to `format_conversation` and return assistant char spans."""
    parts: list[str] = [BOS_TOKEN]
    cursor = len(BOS_TOKEN)
    injected_tools = False
    assistant_spans: list[tuple[int, int]] = []

    if tools and not any(m.get("role") == "system" for m in messages):
        sys_block = format_message("system", format_system_prompt(DEFAULT_SYSTEM_PROMPT, tools))
        parts.append(sys_block)
        cursor += len(sys_block)
        injected_tools = True

    for msg in messages:
        role = msg["role"]
        content = msg.get("content") or ""
        if role == "system" and tools and not injected_tools:
            content = format_system_prompt(content, tools)
            injected_tools = True
        elif role == "assistant" and msg.get("tool_calls"):
            calls = "".join(
                format_tool_call(tc["name"], tc.get("arguments", {}))
                for tc in msg["tool_calls"]
            )
            content = f"{content}\n{calls}".strip() if content else calls
        elif role == "tool":
            content = format_tool_response(content)

        header = f"{IM_START}{role}\n"
        body_and_end = f"{content}{IM_END}"
        footer = "\n"

        parts.append(header)
        cursor += len(header)

        body_start = cursor
        parts.append(body_and_end)
        cursor += len(body_and_end)
        body_end = cursor

        if role == "assistant":
            assistant_spans.append((body_start, body_end))

        parts.append(footer)
        cursor += len(footer)

    expected = format_conversation(messages, tools=tools, add_generation_prompt=False, prepend_bos=True)
    rendered = "".join(parts)
    if rendered != expected:
        raise AssertionError("Span renderer diverged from format_conversation()")

    if append_eos:
        rendered = rendered + EOS_TOKEN
    return rendered, assistant_spans


def _token_in_spans(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    if end <= start:
        return False
    return any(start >= s and end <= e for s, e in spans)


def tokenize_conversation_with_loss_mask(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_seq_len: int = 2048,
    append_eos: bool = True,
) -> TokenizedSFTExample | None:
    """Tokenize a conversation and return `(input_ids, loss_mask)` with assistant-only loss."""
    rendered, spans = render_conversation_with_assistant_spans(
        messages=messages, tools=tools, append_eos=append_eos
    )
    if not spans:
        return None

    enc = tokenizer.encode(rendered)
    ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
    offsets = getattr(enc, "offsets", None)

    if offsets is not None and len(offsets) == len(ids):
        mask = [
            1 if _token_in_spans(int(s), int(e), spans) else 0
            for (s, e) in offsets
        ]
    else:
        # Fallback for mock tokenizers without `offsets`: encode piece-by-piece.
        ids = []
        mask = []
        last = 0
        for s, e in spans:
            if s > last:
                prefix_enc = tokenizer.encode(rendered[last:s])
                p_ids = list(prefix_enc.ids) if hasattr(prefix_enc, "ids") else list(prefix_enc)
                ids.extend(p_ids)
                mask.extend([0] * len(p_ids))
            asst_enc = tokenizer.encode(rendered[s:e])
            a_ids = list(asst_enc.ids) if hasattr(asst_enc, "ids") else list(asst_enc)
            ids.extend(a_ids)
            mask.extend([1] * len(a_ids))
            last = e
        if last < len(rendered):
            tail_enc = tokenizer.encode(rendered[last:])
            t_ids = list(tail_enc.ids) if hasattr(tail_enc, "ids") else list(tail_enc)
            ids.extend(t_ids)
            mask.extend([0] * len(t_ids))

    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
        mask = mask[:max_seq_len]

    if sum(mask) == 0 or len(ids) < 4:
        return None
    return TokenizedSFTExample(
        input_ids=np.asarray(ids, dtype=np.uint16),
        loss_mask=np.asarray(mask, dtype=np.uint8),
    )


def pack_sft_examples(
    examples: list[TokenizedSFTExample],
    seq_len: int = 2048,
    pad_id: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack variable-length tokenized SFT dialogues into fixed `(N, seq_len)` arrays."""
    rows_tok: list[np.ndarray] = []
    rows_msk: list[np.ndarray] = []

    cur_tok: list[int] = []
    cur_msk: list[int] = []

    def _flush() -> None:
        nonlocal cur_tok, cur_msk
        if not cur_tok:
            return
        pad_len = seq_len - len(cur_tok)
        row_t = np.asarray(cur_tok + [pad_id] * pad_len, dtype=np.uint16)
        row_m = np.asarray(cur_msk + [0] * pad_len, dtype=np.uint8)
        rows_tok.append(row_t)
        rows_msk.append(row_m)
        cur_tok = []
        cur_msk = []

    for ex in examples:
        n = int(ex.input_ids.shape[0])
        if n > seq_len:
            continue
        if len(cur_tok) + n > seq_len:
            _flush()
        cur_tok.extend(ex.input_ids.tolist())
        cur_msk.extend(ex.loss_mask.tolist())

    _flush()
    if not rows_tok:
        raise RuntimeError("No SFT examples fit into seq_len for packing.")
    return np.stack(rows_tok, axis=0), np.stack(rows_msk, axis=0)


def resolve_special_token_ids(tokenizer: Any) -> dict[str, int]:
    """Resolve `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|im_end|>` IDs from a Tokenizer."""
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    def _get(tok: str, default: int) -> int:
        if hasattr(tokenizer, "token_to_id"):
            val = tokenizer.token_to_id(tok)
            if val is not None:
                return int(val)
        return int(vocab.get(tok, default))

    return {
        "pad_id": _get(PAD_TOKEN, 0),
        "bos_id": _get(BOS_TOKEN, 1),
        "eos_id": _get(EOS_TOKEN, 2),
        "im_end_id": _get(IM_END, 4),
    }


def _stream_hf_normalized(
    repo_id: str,
    normalizer: Any,
    target_count: int,
    config_name: str | None = None,
    split: str = "train",
    seed: int = 42,
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if config_name:
        kwargs["name"] = config_name
    ds = load_dataset(repo_id, **kwargs)
    ds = ds.shuffle(seed=seed, buffer_size=5000)
    items: list[dict[str, Any]] = []
    for row in ds:
        norm = normalizer(row)
        if norm is not None:
            items.append(norm)
            if len(items) >= target_count:
                break
    return items


def build_sft_packed_arrays(
    tokenizer: Any,
    mix: dict[str, float],
    total_examples: int = 25000,
    seq_len: int = 2048,
    val_fraction: float = 0.04,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Stream, normalize, mask, and pack SFT examples into train/val arrays."""
    counts = {k: max(1, int(round(float(v) * total_examples))) for k, v in mix.items()}
    all_dialogues: list[dict[str, Any]] = []

    if "toolace" in counts:
        all_dialogues.extend(
            _stream_hf_normalized(
                "Team-ACE/ToolACE",
                normalize_toolace_row,
                counts["toolace"],
                seed=seed,
            )
        )

    if "indic_align" in counts:
        n_indic = counts["indic_align"]
        n_deva = int(round(n_indic * 0.80))
        n_latn = max(1, n_indic - n_deva)
        deva_part = max(1, n_deva // 2)
        all_dialogues.extend(
            _stream_hf_normalized(
                "ai4bharat/indic-align",
                lambda r: normalize_indic_align_row(r, script="hin_Deva"),
                deva_part,
                config_name="Dolly_T",
                seed=seed,
            )
        )
        all_dialogues.extend(
            _stream_hf_normalized(
                "ai4bharat/indic-align",
                lambda r: normalize_indic_align_row(r, script="hin_Deva"),
                max(1, n_deva - deva_part),
                config_name="OpenAssistant_T",
                seed=seed + 1,
            )
        )
        all_dialogues.extend(
            _stream_hf_normalized(
                "ai4bharat/indic-align",
                lambda r: normalize_indic_align_row(r, script="hin_Latn"),
                n_latn,
                config_name="Dolly_T",
                seed=seed + 2,
            )
        )

    if "hinglish_instruct" in counts:
        n_hing = counts["hinglish_instruct"]
        got = _stream_hf_normalized(
            "DSMJ910/hinglish-instruct-10k",
            normalize_hinglish_instruct_row,
            min(n_hing, 9500),
            seed=seed,
        )
        all_dialogues.extend(got)
        if len(got) < n_hing:
            all_dialogues.extend(
                _stream_hf_normalized(
                    "Abhishekcr448/Hinglish-Everyday-Conversations-1M",
                    normalize_hinglish_instruct_row,
                    n_hing - len(got),
                    seed=seed + 3,
                )
            )

    if "smoltalk" in counts:
        all_dialogues.extend(
            _stream_hf_normalized(
                "HuggingFaceTB/smoltalk",
                normalize_smoltalk_row,
                counts["smoltalk"],
                config_name="all",
                seed=seed,
            )
        )

    if "web_sandbox" in counts:
        all_dialogues.extend(
            generate_offline_web_qa_dialogues(count=counts["web_sandbox"], seed=seed)
        )

    if "identity" in counts:
        all_dialogues.extend(build_identity_dialogues(count=counts["identity"], seed=seed))

    rng = random.Random(seed)
    rng.shuffle(all_dialogues)

    tok_ids = resolve_special_token_ids(tokenizer)
    tokenized: list[TokenizedSFTExample] = []
    for dlg in all_dialogues:
        ex = tokenize_conversation_with_loss_mask(
            tokenizer=tokenizer,
            messages=dlg["messages"],
            tools=dlg.get("tools"),
            max_seq_len=seq_len,
            append_eos=True,
        )
        if ex is not None:
            tokenized.append(ex)

    if len(tokenized) < 20:
        raise RuntimeError(f"Too few valid tokenized SFT examples: {len(tokenized)}")

    n_val = max(16, int(round(len(tokenized) * val_fraction)))
    val_examples = tokenized[:n_val]
    train_examples = tokenized[n_val:]

    train_tokens, train_mask = pack_sft_examples(train_examples, seq_len=seq_len, pad_id=tok_ids["pad_id"])
    val_tokens, val_mask = pack_sft_examples(val_examples, seq_len=seq_len, pad_id=tok_ids["pad_id"])

    return {
        "train_tokens": train_tokens,
        "train_loss_mask": train_mask,
        "val_tokens": val_tokens,
        "val_loss_mask": val_mask,
        "num_dialogues": np.asarray([len(tokenized)], dtype=np.int64),
    }


def save_sft_packed_cache(arrays: dict[str, np.ndarray], cache_dir: Path) -> Path:
    """Persist packed SFT arrays cleanly as `.npz`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / "sft_packed.npz"
    np.savez(out_path, **arrays)
    return out_path


def load_sft_packed_cache(npz_path: Path) -> dict[str, np.ndarray]:
    """Load packed SFT `.npz` arrays into memory."""
    with np.load(npz_path) as data:
        return {k: data[k] for k in data.files}
