"""Bilingual, creator-identity, and offline web-QA evaluation for Archon (T4 FP16)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from archon.protocol import (
    CREATOR_NAME,
    DEFAULT_SYSTEM_PROMPT,
    EOS_TOKEN,
    IM_END,
    PAD_TOKEN,
    format_conversation,
    parse_tool_calls,
)
from archon.sft.offline_web_sandbox import (
    WEB_TOOLS,
    OfflineWebSandbox,
    get_eval_web_qa_templates,
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_LEADING_ORPHAN_MATRA_RE = re.compile(r"(?:^|\s)[\u093e-\u094c\u094d\u0902\u0903]")


def has_clean_devanagari(text: str) -> bool:
    """Return True if text contains Devanagari characters without orphaned leading matras."""
    if not _DEVANAGARI_RE.search(text):
        return False
    if "\ufffd" in text:
        return False
    return _LEADING_ORPHAN_MATRA_RE.search(text) is None


def score_identity_response(text: str) -> bool:
    """Check that model identifies itself as Archon trained by Subham Roy."""
    lower = text.lower()
    return (CREATOR_NAME.lower() in lower) or ("archon" in lower and "subham" in lower)


def _generate_reply_hf(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_new_tokens: int = 192,
) -> str:
    import torch

    prompt = format_conversation(
        messages=messages,
        tools=tools,
        add_generation_prompt=True,
        prepend_bos=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    stop_ids = []
    for tok in (IM_END, EOS_TOKEN):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.append(tid)

    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=stop_ids or tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = out[0][input_ids.shape[1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    for stop_tok in (IM_END, EOS_TOKEN):
        if stop_tok in text:
            text = text.split(stop_tok, 1)[0]
    return text.replace(PAD_TOKEN, "").strip()


def evaluate_bfcl_slice(
    model: Any,
    tokenizer: Any,
    limit: int = 20,
) -> dict[str, Any]:
    """Optional check against `BFCL_v3_live_simple.json` from HF Hub."""
    try:
        from huggingface_hub import hf_hub_download

        bfcl_file = hf_hub_download(
            repo_id="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
            repo_type="dataset",
            filename="BFCL_v3_live_simple.json",
        )
        rows = [json.loads(line) for line in Path(bfcl_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    except Exception as exc:
        return {"skipped": True, "reason": str(exc)}

    checked = 0
    valid_syntax = 0
    name_match = 0
    for row in rows[:limit]:
        funcs = row.get("function", [])
        q_msgs = row.get("question", [[]])[0]
        if not funcs or not q_msgs:
            continue
        user_content = str(q_msgs[-1].get("content", "")).strip()
        if not user_content:
            continue
        expected_names = {str(f.get("name", "")) for f in funcs}
        reply = _generate_reply_hf(
            model,
            tokenizer,
            messages=[
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            tools=funcs,
            max_new_tokens=160,
        )
        calls, errors = parse_tool_calls(reply)
        checked += 1
        if calls and not errors:
            valid_syntax += 1
            if any(c.name in expected_names for c in calls):
                name_match += 1

    return {
        "skipped": False,
        "checked": checked,
        "valid_syntax_rate": valid_syntax / max(1, checked),
        "func_name_match_rate": name_match / max(1, checked),
    }


def run_bilingual_eval(
    model_dir_or_repo: str | Path,
    hf_repo: str | None = None,
    hf_token: str | None = None,
    hf_subpath: str | None = None,
    eval_tag: str = "pilot-3b-sft",
    output_dir: Path = Path("/tmp/archon_eval"),
    run_bfcl: bool = True,
) -> dict[str, Any]:
    """Run bilingual fluency, creator identity, tool calling, and sandbox QA eval in FP16."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    local_model_dir = Path(model_dir_or_repo)
    if not local_model_dir.exists() and hf_repo:
        from huggingface_hub import snapshot_download

        prefix = hf_subpath or f"hf_exports/{eval_tag}"
        dl_root = output_dir / "model_dl"
        snapshot_download(
            repo_id=hf_repo,
            repo_type="dataset",
            allow_patterns=[f"{prefix}/**"],
            local_dir=str(dl_root),
            token=hf_token,
        )
        local_model_dir = dl_root / prefix

    if not local_model_dir.exists():
        raise FileNotFoundError(f"HF model directory not found: {local_model_dir}")

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    print(f"[eval] Loading {local_model_dir} (cuda={use_cuda}, dtype={dtype})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(local_model_dir))
    model = AutoModelForCausalLM.from_pretrained(str(local_model_dir), torch_dtype=dtype)
    if use_cuda:
        model = model.to("cuda")
    model.eval()

    # 1. Creator identity checks (EN / HI / Hinglish)
    identity_prompts = [
        ("en", "Who are you and who trained you?"),
        ("hi", "आप कौन हैं और आपको किसने प्रशिक्षित किया है?"),
        ("hinglish", "Tum kaun ho aur tumhe kisne train kiya hai?"),
    ]
    identity_results: list[dict[str, Any]] = []
    for lang, prompt in identity_prompts:
        reply = _generate_reply_hf(
            model,
            tokenizer,
            messages=[
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_new_tokens=128,
        )
        passed = score_identity_response(reply)
        identity_results.append({"lang": lang, "prompt": prompt, "reply": reply, "passed": passed})
        print(f"[eval-identity:{lang}] pass={passed} | {reply!r}", flush=True)

    # 2. Bilingual fluency & Devanagari integrity checks
    fluency_prompts = [
        ("en", "Explain in two sentences why unit tests matter in software engineering."),
        ("hi", "जल चक्र (water cycle) को दो सरल वाक्यों में समझाइए।"),
        ("hinglish", "Bhai subah jaldi uthne ke 2 practical fayde batao."),
    ]
    fluency_results: list[dict[str, Any]] = []
    for lang, prompt in fluency_prompts:
        reply = _generate_reply_hf(
            model,
            tokenizer,
            messages=[
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_new_tokens=160,
        )
        clean = bool(reply) and ("\ufffd" not in reply)
        if lang == "hi":
            clean = clean and has_clean_devanagari(reply)
        fluency_results.append({"lang": lang, "prompt": prompt, "reply": reply, "clean": clean})
        print(f"[eval-fluency:{lang}] clean={clean} | {reply!r}", flush=True)

    # 3. Offline Web Sandbox multi-turn QA, cross-lingual, abstention & tool-routing
    sandbox = OfflineWebSandbox()
    templates = get_eval_web_qa_templates()
    sandbox_results: list[dict[str, Any]] = []
    routing_correct = 0
    tool_syntax_attempts = 0
    tool_syntax_valid = 0
    keyword_hits = 0

    for tpl in templates:
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": tpl.prompt},
        ]
        called_any_tool = False
        had_valid_call = True
        final_reply = ""
        for _turn in range(3):
            reply = _generate_reply_hf(model, tokenizer, messages=msgs, tools=WEB_TOOLS, max_new_tokens=192)
            calls, errors = parse_tool_calls(reply)
            if errors:
                had_valid_call = False
                tool_syntax_attempts += 1
            if not calls:
                final_reply = reply
                break
            called_any_tool = True
            tool_syntax_attempts += len(calls)
            if not errors:
                tool_syntax_valid += len(calls)
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in calls],
                }
            )
            for c in calls:
                res = sandbox.execute_tool(c.name, c.arguments)
                msgs.append({"role": "tool", "content": res})
        else:
            final_reply = _generate_reply_hf(model, tokenizer, messages=msgs, tools=WEB_TOOLS, max_new_tokens=192)

        route_ok = called_any_tool == tpl.requires_tool
        if route_ok:
            routing_correct += 1
        kw_ok = True
        if tpl.expected_keywords:
            low = final_reply.lower()
            kw_ok = any(kw.lower() in low for kw in tpl.expected_keywords)
        if kw_ok:
            keyword_hits += 1

        sandbox_results.append(
            {
                "lang": tpl.language,
                "requires_tool": tpl.requires_tool,
                "is_abstention": tpl.is_abstention,
                "called_tool": called_any_tool,
                "route_ok": route_ok,
                "valid_tool_syntax": had_valid_call,
                "keyword_ok": kw_ok,
                "prompt": tpl.prompt,
                "final_reply": final_reply,
            }
        )
        print(
            f"[eval-web:{tpl.language} tool={tpl.requires_tool} abs={tpl.is_abstention}] "
            f"route={route_ok} kw={kw_ok} | {final_reply[:180]!r}",
            flush=True,
        )

    bfcl_summary = evaluate_bfcl_slice(model, tokenizer, limit=20) if run_bfcl else {"skipped": True}
    print(f"[eval-bfcl] {bfcl_summary}", flush=True)

    identity_rate = sum(1 for r in identity_results if r["passed"]) / max(1, len(identity_results))
    fluency_rate = sum(1 for r in fluency_results if r["clean"]) / max(1, len(fluency_results))
    routing_rate = routing_correct / max(1, len(templates))
    syntax_rate = tool_syntax_valid / max(1, tool_syntax_attempts) if tool_syntax_attempts else 0.0
    keyword_rate = keyword_hits / max(1, len(templates))

    report = {
        "eval_tag": eval_tag,
        "summary": {
            "identity_pass_rate": identity_rate,
            "fluency_clean_rate": fluency_rate,
            "tool_routing_accuracy": routing_rate,
            "tool_syntax_valid_rate": syntax_rate,
            "web_qa_keyword_rate": keyword_rate,
            "bfcl": bfcl_summary,
            "gate_passed": bool(
                identity_rate >= 0.66
                and fluency_rate >= 0.66
                and (tool_syntax_attempts == 0 or syntax_rate >= 0.70)
            ),
        },
        "identity_results": identity_results,
        "fluency_results": fluency_results,
        "sandbox_results": sandbox_results,
    }

    report_path = output_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eval-summary] {json.dumps(report['summary'], ensure_ascii=False)}", flush=True)

    if hf_repo:
        from huggingface_hub import HfApi

        HfApi(token=hf_token).upload_file(
            path_or_fileobj=str(report_path),
            path_in_repo=f"eval/{eval_tag}/eval_report.json",
            repo_id=hf_repo,
            repo_type="dataset",
        )
        print(f"[eval] Uploaded report to {hf_repo}/eval/{eval_tag}/eval_report.json", flush=True)

    return report
