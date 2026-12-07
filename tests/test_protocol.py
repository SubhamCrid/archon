"""Tests for Archon ChatML formatting, creator attribution, and tool-call parsing."""

from archon.protocol import (
    BOS_TOKEN,
    CREATOR_NAME,
    DEFAULT_SYSTEM_PROMPT,
    IM_END,
    IM_START,
    SPECIAL_TOKENS,
    TOOL_CALL_END,
    TOOL_CALL_START,
    TOOL_RESP_END,
    TOOL_RESP_START,
    build_jinja_chat_template,
    format_conversation,
    format_tool_call,
    parse_tool_calls,
    strip_tool_calls,
)


def test_roundtrip_bilingual_tool_call() -> None:
    tools = [
        {
            "name": "web_search",
            "description": "Search the web for recent information",
            "parameters": {"query": {"type": "string"}},
        }
    ]
    messages = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": "Bhai aaj ka RBI repo rate search karke batao"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"name": "web_search", "arguments": {"query": "RBI repo rate 2026"}}],
        },
        {"role": "tool", "content": {"rate": "6.00%", "date": "2026-12-01"}},
        {"role": "assistant", "content": "Abhi RBI ka repo rate 6.00% hai।"},
    ]

    rendered = format_conversation(messages, tools=tools, add_generation_prompt=False)
    assert rendered.startswith(f"{BOS_TOKEN}{IM_START}system\n")
    assert CREATOR_NAME in DEFAULT_SYSTEM_PROMPT
    assert f"{TOOL_CALL_START}" in rendered and f"{TOOL_CALL_END}" in rendered
    assert f"{TOOL_RESP_START}" in rendered and f"{TOOL_RESP_END}" in rendered
    assert f"{IM_END}\n" in rendered

    calls, errors = parse_tool_calls(rendered)
    assert errors == []
    assert len(calls) == 1
    assert calls[0].name == "web_search"
    assert calls[0].arguments == {"query": "RBI repo rate 2026"}


def test_parse_malformed_and_parallel_tool_calls() -> None:
    good = format_tool_call("fetch_webpage", {"url": "https://example.com"})
    bad = f"{TOOL_CALL_START}{{bad json}}{TOOL_CALL_END}"
    no_name = f"{TOOL_CALL_START}{{\"arguments\": {{}}}}{TOOL_CALL_END}"

    calls, errors = parse_tool_calls(f"Checking...\n{good}\n{bad}\n{no_name}")
    assert len(calls) == 1
    assert calls[0].name == "fetch_webpage"
    assert len(errors) == 2
    assert strip_tool_calls(f"Haan bhai {good}") == "Haan bhai"


def test_special_tokens_and_chat_template_parity() -> None:
    assert len(SPECIAL_TOKENS) == len(set(SPECIAL_TOKENS))
    tpl = build_jinja_chat_template()
    assert BOS_TOKEN in tpl
    assert TOOL_CALL_START in tpl
    assert TOOL_RESP_START in tpl
    assert TOOL_RESP_END in tpl
    assert CREATOR_NAME in tpl
    assert IM_START in tpl
