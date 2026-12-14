"""Tool arguments in the types the tool declares.

A datasource saved in Agent OS stores its settings as text (``schema_filter =
"aosticketing"``, ``port = "5432"``). The model reads them from the runtime
context and copies them into the tool call as text; credential injection adds
the stored values as they are. A tool that declares ``schema_filter: list[str]``
or ``port: int`` then rejects every call before it reaches the database
(pydantic ``list_type`` / ``int_parsing``), and the agent answers that it
cannot read the data.

``coerce_args`` converts only what is unambiguous, from the tool's own JSON
schema: one string into a one-item list (a comma-separated string into its
items), a numeric string into a number, ``"true"``/``"false"`` into a boolean,
a one-item list into the string a parameter declares. Everything else is left
exactly as it was, so the tool's own validation still reports real mistakes.
"""

from __future__ import annotations

import re
from typing import Any

_INT = re.compile(r"^[+-]?\d+$")
_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _types(spec: Any, root: dict[str, Any], depth: int = 0) -> set[str]:
    """The JSON types a property accepts (``anyOf`` / ``oneOf`` / ``$ref`` followed)."""
    if not isinstance(spec, dict) or depth > 4:
        return set()
    ref = spec.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/"):
        node: Any = root
        for part in ref[2:].split("/"):
            node = node.get(part) if isinstance(node, dict) else None
        return _types(node, root, depth + 1)
    found: set[str] = set()
    kind = spec.get("type")
    if isinstance(kind, str):
        found.add(kind)
    elif isinstance(kind, list):
        found |= {k for k in kind if isinstance(k, str)}
    for key in ("anyOf", "oneOf", "allOf"):
        for option in spec.get(key) or []:
            found |= _types(option, root, depth + 1)
    return found


def _coerce(value: Any, accepts: set[str]) -> Any:
    if not accepts or value is None:
        return value
    if isinstance(value, str):
        if "string" in accepts:
            return value
        text = value.strip()
        if "array" in accepts:
            items = [part.strip() for part in text.split(",")] if "," in text else [text]
            return [item for item in items if item]
        if "integer" in accepts and _INT.match(text):
            return int(text)
        if "number" in accepts and _NUMBER.match(text):
            return float(text)
        if "boolean" in accepts and text.lower() in ("true", "false"):
            return text.lower() == "true"
        return value
    if isinstance(value, list) and "array" not in accepts and len(value) == 1:
        only = value[0]
        if "string" in accepts and isinstance(only, (str, int, float)):
            return str(only)
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool) and "string" in accepts and not (
        accepts & {"integer", "number"}
    ):
        return str(value)
    return value


def coerce_args(args: dict[str, Any], schema: dict[str, Any] | None) -> list[str]:
    """Convert ``args`` in place to the schema's declared types; the names changed."""
    if not isinstance(args, dict) or not isinstance(schema, dict):
        return []
    properties = schema.get("properties") or {}
    changed: list[str] = []
    for name, value in list(args.items()):
        accepts = _types(properties.get(name), schema)
        new = _coerce(value, accepts)
        if new is not value and new != value:
            args[name] = new
            changed.append(name)
    return changed


def tool_json_schema(tool: Any, injector_schema: Any = None) -> dict[str, Any] | None:
    """The called tool's argument JSON schema, from whatever the tool carries."""
    schema = injector_schema
    if schema is None and tool is not None:
        schema = getattr(tool, "tool_call_schema", None) or getattr(tool, "args_schema", None)
    try:
        if isinstance(schema, dict):
            return schema
        if schema is not None and hasattr(schema, "model_json_schema"):
            return schema.model_json_schema()
    except Exception:  # noqa: BLE001 - no schema means no coercion
        return None
    return None
