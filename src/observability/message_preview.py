"""A span's input or output as stored: a JSON list of ``{role, parts}``.

The shape of the OpenTelemetry GenAI semantic conventions: a message has a
role and a list of typed parts. A part is text, a tool call the model made, or
the result of one::

    {"type": "text", "content": "..."}
    {"type": "tool_call", "id": "...", "name": "...", "arguments": {...}}
    {"type": "tool_call_response", "id": "...", "response": "..."}

An output message may also carry a ``finish_reason``. Runs stored as a list of
``{role, content}`` are read as one text part each.

Anything that shortens or masks that text goes through here, so it works on
one part at a time and the value stays valid JSON. Text that is not such a
list (tool payloads, errors, runs recorded before the list) is handled as the
plain string it is.

Stdlib only: the exporter imports it without booting the application. The copy
under ``src/templates/standalone_app`` must stay identical.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

#: Role of the one entry that says messages were dropped to fit a limit.
OMITTED_ROLE = "truncated"
TEXT = "text"
TOOL_CALL = "tool_call"
TOOL_RESULT = "tool_call_response"
# A stored list starts like this, whatever spacing a re-encoder gave it.
_LIST_START = re.compile(r'\[\s*\{\s*"role"\s*:')
_USER_PREFIXES = (
    '[{"role": "user", "parts": [{"type": "text", "content": "',
    '[{"role": "user", "content": "',
)


def text_part(content: str) -> dict:
    return {"type": TEXT, "content": content}


def call_part(call_id: Any, name: Any, arguments: Any) -> dict:
    part = {"type": TOOL_CALL}
    if call_id:
        part["id"] = str(call_id)
    part["name"] = "" if name is None else str(name)
    part["arguments"] = arguments
    return part


def result_part(call_id: Any, response: str) -> dict:
    part = {"type": TOOL_RESULT}
    if call_id:
        part["id"] = str(call_id)
    part["response"] = response
    return part


def message(role: str, parts: list, finish_reason: Optional[str] = None) -> dict:
    out = {"role": role, "parts": parts}
    if finish_reason:
        out["finish_reason"] = finish_reason
    return out


def text_message(role: str, text: str) -> dict:
    return message(role, [text_part(text)])


def dump_messages(messages: list) -> str:
    text = json.dumps(messages, ensure_ascii=False, default=str)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        # A lone surrogate, which neither the database nor the exporter takes.
        text = text.encode("utf-8", "replace").decode("utf-8")
    return text


def _normal(item: Any) -> Optional[dict]:
    """``item`` as a ``{role, parts}`` message, or None when it is not one."""
    if not isinstance(item, dict) or not isinstance(item.get("role"), str):
        return None
    keys = set(item)
    if keys == {"role", "content"} and isinstance(item["content"], str):
        return text_message(item["role"], item["content"])
    parts = item.get("parts")
    if (
        "parts" in keys
        and keys <= {"role", "parts", "finish_reason"}
        and isinstance(parts, list)
        and all(isinstance(p, dict) and isinstance(p.get("type"), str) for p in parts)
        and isinstance(item.get("finish_reason", ""), str)
    ):
        return item
    return None


def load_messages(value: Any) -> Optional[list]:
    """``value`` as a list of ``{role, parts}`` messages, or None when it is not one."""
    if not isinstance(value, str) or not _LIST_START.match(value):
        return None
    try:
        items = json.loads(value)
    except (ValueError, RecursionError):
        return None
    if not isinstance(items, list):
        return None
    messages = [_normal(item) for item in items]
    return None if any(m is None for m in messages) else messages


def _arguments_text(arguments: Any) -> str:
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments, ensure_ascii=False, default=str)


def part_text(part: dict) -> str:
    """One part as a line of text."""
    kind = part.get("type")
    if kind == TOOL_CALL:
        head = f"tool_call {part.get('name')}"
        if part.get("id"):
            head += f" [{part['id']}]"
        return f"{head}: {_arguments_text(part.get('arguments'))}"
    if kind == TOOL_RESULT:
        prefix = f"[{part['id']}] " if part.get("id") else ""
        return prefix + str(part.get("response", ""))
    content = part.get("content")
    return content if isinstance(content, str) else ""


def message_text(msg: dict) -> str:
    """A message's parts as text, one line each."""
    return "\n".join(t for t in map(part_text, msg["parts"]) if t)


def _omitted(count: int) -> dict:
    return text_message(OMITTED_ROLE, f"{count} earlier messages omitted")


def _cut_part(part: dict, length: int) -> dict:
    part = dict(part)
    for key in ("content", "response"):
        if isinstance(part.get(key), str):
            part[key] = part[key][:length]
    if "arguments" in part:
        text = _arguments_text(part["arguments"])
        if len(text) > length:
            part["arguments"] = text[:length]
    return part


def _longest(msg: dict) -> int:
    sizes = [0]
    for part in msg["parts"]:
        for key in ("content", "response"):
            if isinstance(part.get(key), str):
                sizes.append(len(part[key]))
        if "arguments" in part:
            sizes.append(len(_arguments_text(part["arguments"])))
    return max(sizes)


def fit_messages(messages: list, limit: int) -> str:
    """``messages`` as JSON of at most ``limit`` characters.

    Whole messages go first, oldest first, keeping the last user message and
    the newest one. Only then is text cut: the longest texts down to one
    shared length, so no message is emptied to keep another whole.
    """
    text = dump_messages(messages)
    if len(text) <= limit:
        return text
    kept = [dict(m) for m in messages]
    omitted = 0
    if kept and kept[0]["role"] == OMITTED_ROLE:
        found = re.match(r"\d+", message_text(kept.pop(0)))
        omitted = int(found.group()) if found else 0

    users = [i for i, m in enumerate(kept) if m["role"] == "user"]
    protected = {len(kept) - 1, users[-1] if users else None}
    # Room for the marker, counted as if every message were dropped.
    size = len(dump_messages(kept)) + len(dump_messages([_omitted(omitted + len(kept))]))
    dropped = set()
    for index, m in enumerate(kept):
        if size <= limit:
            break
        if index in protected:
            continue
        size -= len(dump_messages([m]))
        dropped.add(index)

    kept = [m for i, m in enumerate(kept) if i not in dropped]
    omitted += len(dropped)
    if omitted:
        kept.insert(0, _omitted(omitted))
    if len(text := dump_messages(kept)) <= limit:
        return text

    def cut(length: int) -> str:
        return dump_messages(
            [
                m
                if m["role"] == OMITTED_ROLE
                else {**m, "parts": [_cut_part(p, length) for p in m["parts"]]}
                for m in kept
            ]
        )

    # Escaping makes the JSON longer than the text, so search for the longest
    # length that fits.
    low = 0
    high = max((_longest(m) for m in kept if m["role"] != OMITTED_ROLE), default=0)
    while low < high:
        middle = (low + high + 1) // 2
        if len(cut(middle)) <= limit:
            low = middle
        else:
            high = middle - 1
    text = cut(low)
    if len(text) <= limit:
        return text
    return "[]" if limit >= 2 else ""


def shorten_preview(value: str, limit: int) -> str:
    """``value`` at no more than ``limit`` characters, a message list intact."""
    if len(value) <= limit:
        return value
    messages = load_messages(value)
    return value[:limit] if messages is None else fit_messages(messages, limit)


def _map_part(part: dict, change: Callable[[str], str]) -> dict:
    part = dict(part)
    for key in ("content", "response"):
        if isinstance(part.get(key), str):
            part[key] = change(part[key])
    if "arguments" in part:
        arguments = part["arguments"]
        if isinstance(arguments, str):
            part["arguments"] = change(arguments)
        else:
            masked = change(_arguments_text(arguments))
            try:
                part["arguments"] = json.loads(masked)
            except (ValueError, RecursionError, TypeError):
                part["arguments"] = masked
    return part


def map_content(value: Any, change: Callable[[str], str]) -> Any:
    """``change`` applied to each part's text, or to a plain value whole."""
    messages = load_messages(value)
    if messages is None:
        return change(value)
    for msg in messages:
        msg["parts"] = [_map_part(p, change) for p in msg["parts"]]
    return dump_messages(messages)


def plain_text(value: Any) -> Any:
    """A stored input or output as a person reads it.

    One message is its text alone. A conversation is shown from the last
    user message on, as ``role: text``. Other text is returned as it is.
    """
    messages = load_messages(value)
    if messages is None:
        return value
    if len(messages) == 1:
        return message_text(messages[0])
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    start = users[-1] if users else len(messages) - 1
    return "\n".join(f"{m['role']}: {message_text(m)}" for m in messages[max(start, 0) :])


def user_text(value: Any) -> Optional[str]:
    """The last user message of a stored input, or None when it is not a list.

    Also reads the start of a one-message list that a query cut short.
    """
    messages = load_messages(value)
    if messages is not None:
        for msg in reversed(messages):
            if msg["role"] == "user":
                return "\n".join(
                    p["content"]
                    for p in msg["parts"]
                    if p.get("type") == TEXT and isinstance(p.get("content"), str)
                )
        return None
    if not isinstance(value, str):
        return None
    prefix = next((p for p in _USER_PREFIXES if value.startswith(p)), None)
    if prefix is None:
        return None
    body = value[len(prefix) :]
    # The cut can land inside an escape, which is at most six characters.
    for trim in range(7):
        try:
            return json.loads(f'"{body[: len(body) - trim]}"')
        except ValueError:
            continue
    return None
