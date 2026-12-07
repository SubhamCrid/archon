"""Canonical ChatML, identity, and tool-calling wire protocol for Archon.

Shared across tokenizer registration, SFT formatting, evaluation, and inference.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

CREATOR_NAME = "Subham Roy"
DEFAULT_SYSTEM_PROMPT = f"You are Archon, a helpful bilingual assistant trained by {CREATOR_NAME}."

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOL_CALL_START = "<|tool_call|>"
TOOL_CALL_END = "<|/tool_call|>"
TOOL_RESP_START = "<|tool_response|>"
TOOL_RESP_END = "<|/tool_response|>"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    IM_START,
    IM_END,
    TOOL_CALL_START,
    TOOL_CALL_END,
    TOOL_RESP_START,
    TOOL_RESP_END,
    "<|reserved_0|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
    "<|reserved_3|>",
)

_TOOL_CALL_RE = re.compile(
    rf"{re.escape(TOOL_CALL_START)}(.*?){re.escape(TOOL_CALL_END)}",
    re.DOTALL,
)


@dataclass(frozen=True)
class ToolCall:
    """Parsed tool invocation emitted by Archon."""

    name: str
    arguments: dict[str, Any]


def format_system_prompt(
    base_instruction: str = DEFAULT_SYSTEM_PROMPT,
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Build a deterministic system message containing optional JSON tool schemas."""
    text = (base_instruction or DEFAULT_SYSTEM_PROMPT).strip()
    if not tools:
        return text
    serialized = json.dumps(tools, ensure_ascii=False)
    return f"{text}\n\nAvailable tools:\n{serialized}"


def format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Serialize a single tool call in Archon's canonical tag+JSON format."""
    payload = json.dumps(
        {"name": name, "arguments": arguments},
        ensure_ascii=False,
    )
    return f"{TOOL_CALL_START}{payload}{TOOL_CALL_END}"


def format_tool_response(payload: Any) -> str:
    """Serialize a tool execution result for the `tool` turn."""
    body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    if body.startswith(TOOL_RESP_START):
        return body
    return f"{TOOL_RESP_START}{body}{TOOL_RESP_END}"


def format_message(role: str, content: str) -> str:
    """Format a single ChatML message block."""
    return f"{IM_START}{role}\n{content}{IM_END}\n"


def format_conversation(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = False,
    prepend_bos: bool = True,
) -> str:
    """Format a multi-turn conversation (with optional tool schemas and tool calls)."""
    parts: list[str] = []
    injected_tools = False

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

        parts.append(format_message(role, content))

    if tools and not injected_tools:
        sys_block = format_message(
            "system",
            format_system_prompt(DEFAULT_SYSTEM_PROMPT, tools),
        )
        parts.insert(0, sys_block)

    if prepend_bos:
        parts.insert(0, BOS_TOKEN)

    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n")

    return "".join(parts)


def parse_tool_calls(text: str) -> tuple[list[ToolCall], list[str]]:
    """Extract and validate `<|tool_call|>...<|/tool_call|>` blocks from assistant text.

    Returns (valid_calls, error_messages).
    """
    calls: list[ToolCall] = []
    errors: list[str] = []

    for idx, match in enumerate(_TOOL_CALL_RE.finditer(text)):
        raw = match.group(1).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"call[{idx}] invalid JSON: {exc}")
            continue

        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"]:
            errors.append(f"call[{idx}] missing string 'name'")
            continue

        args = obj.get("arguments", {})
        if not isinstance(args, dict):
            errors.append(f"call[{idx}] 'arguments' must be a JSON object")
            continue

        calls.append(ToolCall(name=obj["name"], arguments=args))

    return calls, errors


def strip_tool_calls(text: str) -> str:
    """Remove tool-call tags from assistant text, leaving any natural-language prose."""
    return _TOOL_CALL_RE.sub("", text).strip()


def build_jinja_chat_template() -> str:
    """Return a HuggingFace `tokenizer_config.json`-compatible Jinja2 chat template."""
    return (
        f"{{{{- '{BOS_TOKEN}' -}}}}"
        "{%- if tools %}"
        f"{{{{- '{IM_START}system\\n' -}}}}"
        "{%- if messages and messages[0]['role'] == 'system' %}"
        "{{- messages[0]['content'] + '\\n\\nAvailable tools:\\n' + (tools | tojson) -}}"
        "{%- set loop_messages = messages[1:] %}"
        "{%- else %}"
        f"{{- '{DEFAULT_SYSTEM_PROMPT}\\n\\nAvailable tools:\\n' + (tools | tojson) -}}"
        "{%- set loop_messages = messages %}"
        "{%- endif %}"
        f"{{{{- '{IM_END}\\n' -}}}}"
        "{%- else %}"
        "{%- set loop_messages = messages %}"
        "{%- endif %}"
        "{%- for message in loop_messages %}"
        f"{{{{- '{IM_START}' + message['role'] + '\\n' -}}}}"
        "{%- if message['role'] == 'tool' %}"
        "{%- set body = message['content'] if message['content'] is string else (message['content'] | tojson) %}"
        f"{{%- if body.startswith('{TOOL_RESP_START}') %}}{{{{- body -}}}}{{%- else %}}{{{{- '{TOOL_RESP_START}' + body + '{TOOL_RESP_END}' -}}}}{{%- endif %}}"
        "{%- else %}"
        "{%- if message['content'] %}{{- message['content'] -}}{%- endif %}"
        "{%- if message['tool_calls'] is defined and message['tool_calls'] %}"
        "{%- if message['content'] %}{{- '\\n' -}}{%- endif %}"
        "{%- for tc in message['tool_calls'] %}"
        "{%- set fn = tc['function'] if tc['function'] is defined else tc %}"
        f"{{{{- '{TOOL_CALL_START}' + ({{\"name\": fn['name'], \"arguments\": fn['arguments']}} | tojson) + '{TOOL_CALL_END}' -}}}}"
        "{%- endfor %}"
        "{%- endif %}"
        "{%- endif %}"
        f"{{{{- '{IM_END}\\n' -}}}}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}"
        f"{{{{- '{IM_START}assistant\\n' -}}}}"
        "{%- endif %}"
    )
