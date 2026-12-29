"""C-46 (harness flag ``member_visual_passthrough``, ITMLEDSI-9263): a
member's visual reaches the user without the supervisor copying it.

Today a member that answers in the response envelope hands the supervisor its
whole chart option (or diagram, image, step graph, JSX component) as text, and
the supervisor must write it out again in its own final answer: output tokens
for nothing, and a chance to break the JSON.

With the flag on (and the typed report, C-45, and the tool-result store):

* :func:`lift` takes each non-empty visual out of the member's envelope, stores
  the payload in the tool-result store (the store the oversized results go to)
  and puts ``{"ref": "vis-<12 hex>"}`` in its place. The supervisor reads the
  envelope with the refs, plus one line saying how to show one. The turn state
  (``supervisor_turn``) keeps only the ref's record, :data:`TURN_VISUALS_KEY`:
  ``{ref: {"handle", "scope", "agent", "key"}}``; never the payload
  (checkpoints are large enough already).
* :func:`finish_answer`, on the turn's final answer as the handler parsed it:
  a ref of this turn's list gets its payload back from the store, and the whole
  answer goes through the same parse and validation again (``validate``, the
  handler's ``AgentResponseParser.parse_agent_response``). A ref the store no
  longer holds (its 24 h TTL ran out, or the read failed) leaves its key empty
  and adds one plain line to the answer's text, so a visual never vanishes
  without a word. A ref that was never in this turn's list (invented, or
  copied from an earlier answer) is emptied and logged, without a line. No
  ``{"ref": ...}`` is ever left in a visual key (:func:`scrub`), and an error
  here leaves the answer as it was parsed (scrubbed) and is logged.
* :func:`refresh` re-writes this turn's stored visuals, which restarts their
  TTL (a turn paused on an approval, and again when it resumes).

Refs are per turn: a new turn starts its ``supervisor_turn`` without them
(``SupervisorTurnStateMiddleware``), so an earlier turn's ref cannot resolve.

Literal and platform-free: the standalone app ships a byte-identical copy.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from typing import Any

_log = logging.getLogger(__name__)

FLAG = "member_visual_passthrough"

#: The turn state's refs: ``{ref: {"handle", "scope", "agent", "key"}}``.
TURN_VISUALS_KEY = "visuals"

#: The envelope keys a visual can be under, in the order they are lifted.
VISUAL_KEYS = (
    "chart_response",
    "diagram_response",
    "image_response",
    "graph_response",
    "jsx_artifact_response",
)

#: Most refs one turn records; a visual past it stays inline, as today.
VISUALS_MAX = 8
#: A payload longer than this (as JSON) stays inline, as today.
VISUAL_MAX_CHARS = 1_000_000
#: Most "no longer available" lines one answer gets; then "and N more".
LOST_LINES_MAX = 3
#: Characters of an agent name a line shows.
AGENT_NAME_MAX_CHARS = 80

REF_PREFIX = "vis-"
_REF_RE = re.compile(r"vis-[0-9a-f]{12}")
_SEED_PREFIX = "agentvis-"
_FENCED = re.compile(r"\A```[A-Za-z]*[ \t]*\n(.*)\n[ \t]*```\Z", re.S)
_NAME_DROP = re.compile(r"<<<|>>>|[`#*_\[\]<>]")
_SPACES = re.compile(r"\s+")

_NOUNS = {
    "chart_response": "A chart",
    "diagram_response": "A diagram",
    "image_response": "An image",
    "graph_response": "A graph",
    "jsx_artifact_response": "A component",
}

#: The supervisor's prompt sentence, sent only with the flag on.
PROMPT_ADDENDUM = (
    "A member's report may give a visual as a ref instead of the visual "
    'itself, for example chart_response {"ref": "vis-0123456789ab"}. To show '
    "it, put that same object under that key in your final answer; do not "
    "copy or rebuild the visual. A ref is valid only for the reports of this "
    "turn: never reuse one from an earlier answer."
)


def is_ref(value: Any) -> bool:
    """A ``{"ref": "<text>"}`` object and nothing else."""
    return isinstance(value, dict) and len(value) == 1 and isinstance(value.get("ref"), str)


def ref_of(value: Any) -> str | None:
    """The ref ``value`` holds as a model writes one: ``{"ref"}`` alone, a ref
    beside other keys or under ``data``, or (a step graph) a list of one."""
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if is_ref(value):
        return value["ref"]
    if isinstance(value, dict):
        for holder in (value, value.get("data")):
            ref = holder.get("ref") if isinstance(holder, dict) else None
            if isinstance(ref, str) and _REF_RE.fullmatch(ref):
                return ref
    return None


def _empty(key: str) -> Any:
    return [] if key == "graph_response" else {}


def inline_visual(text: Any) -> bool:
    """Whether ``text`` is an envelope that still carries a visual itself."""
    envelope = _envelope(text)
    return envelope is not None and any(
        _payload(envelope.get(key)) is not None for key in VISUAL_KEYS
    )


def ref_for(scope: str, handle: str) -> str:
    """The ref the supervisor reads for one stored visual."""
    seed = f"{scope}\x00{handle}".encode("utf-8", "replace")
    return REF_PREFIX + hashlib.sha256(seed).hexdigest()[:12]


def turn_visuals(turn: Any) -> dict[str, dict[str, Any]]:
    """This turn's refs, ``{}`` when it has none."""
    visuals = turn.get(TURN_VISUALS_KEY) if isinstance(turn, dict) else None
    if not isinstance(visuals, dict):
        return {}
    return {str(ref): dict(record) for ref, record in visuals.items() if isinstance(record, dict)}


def merged(left: Any, right: Any) -> dict[str, dict[str, Any]]:
    """The turn-state reducer's union (parallel members each write theirs)."""
    return {**turn_visuals(left), **turn_visuals(right)}


def _envelope(text: Any) -> dict[str, Any] | None:
    """The member's answer as a JSON object (bare or in one code fence), or
    None: anything else is not lifted and its report is today's."""
    if not isinstance(text, str):
        return None
    body = text.strip()
    fenced = _FENCED.match(body)
    if fenced:
        body = fenced.group(1).strip()
    if not body.startswith("{"):
        return None
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _payload(value: Any) -> dict[str, Any] | list[Any] | None:
    """A visual worth lifting: a non-empty object or list (a step graph), or
    its JSON text."""
    if isinstance(value, str):
        text = value.strip()
        if not text.startswith(("{", "[")):
            return None
        try:
            value = json.loads(text)
        except (ValueError, RecursionError):
            return None
    if isinstance(value, (dict, list)) and value and ref_of(value) is None:
        return value
    return None


def lift(
    text: Any,
    *,
    agent: str,
    call_id: Any,
    scope: Any,
    store: Callable[[str, str, Any], Any],
    config: Any,
    room: int,
) -> tuple[Any, dict[str, dict[str, Any]], list[tuple[str, str]]]:
    """The member's answer with its visuals stored and replaced by refs.

    ``store(text, handle_seed, config) -> handle`` is the result store the
    oversized results use; ``scope`` is the scope it stores under (the run's
    thread). Returns the new text, the refs' records and ``(key, ref)`` for
    the report line; ``(text, {}, [])`` when nothing was lifted (not an
    envelope, no visual, no room, no scope, or every store failed).
    """
    if room <= 0 or not scope or not call_id:
        return text, {}, []
    envelope = _envelope(text)
    if envelope is None:
        return text, {}, []
    records: dict[str, dict[str, Any]] = {}
    shown: list[tuple[str, str]] = []
    for key in VISUAL_KEYS:
        if len(records) >= room:
            break
        payload = _payload(envelope.get(key))
        if payload is None:
            continue
        try:
            packed = json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError):
            continue
        if len(packed) > VISUAL_MAX_CHARS:
            continue
        try:
            handle = store(packed, f"{_SEED_PREFIX}{call_id}-{key}", config)
        except Exception:  # noqa: BLE001 - the visual then stays inline
            _log.warning("[SUPERVISOR] visual %s of %s not stored", key, agent, exc_info=True)
            continue
        if not handle:
            continue
        ref = ref_for(str(scope), str(handle))
        records[ref] = {"handle": str(handle), "scope": str(scope), "agent": agent, "key": key}
        envelope[key] = {"ref": ref}
        shown.append((key, ref))
    if not records:
        return text, {}, []
    return json.dumps(envelope, ensure_ascii=False), records, shown


def report_line(shown: list[tuple[str, str]]) -> str:
    """The report's line for the lifted visuals (code, not member text)."""
    parts = "; ".join(f'{key} {{"ref": "{ref}"}}' for key, ref in shown)
    return (
        "Visuals kept by the platform (to show one, put its ref object under the "
        f"same key in your final answer; do not copy it): {parts}."
    )


def _agent_name(value: Any) -> str:
    name = _SPACES.sub(" ", _NAME_DROP.sub("", str(value or ""))).strip()
    if len(name) > AGENT_NAME_MAX_CHARS:
        name = name[: AGENT_NAME_MAX_CHARS - 3].rstrip() + "..."
    return name or "an agent"


def lost_line(record: dict[str, Any]) -> str:
    """The plain line for a visual whose stored payload is gone."""
    noun = _NOUNS.get(str(record.get("key")), "A visual")
    return f"{noun} from {_agent_name(record.get('agent'))} is no longer available."


def _lost_text(lost: list[str]) -> str:
    shown = lost[:LOST_LINES_MAX]
    more = len(lost) - len(shown)
    if more > 0:
        shown = [*shown, f"and {more} more."]
    return "\n".join(shown)


def _with_lost_lines(response: dict[str, Any], lost: list[str]) -> dict[str, Any]:
    """The lines in the existing text field: no new key."""
    lines = _lost_text(lost)
    text = response.get("text_response")
    if isinstance(text, dict):
        data = text.get("data")
        data = data if isinstance(data, str) else ""
        response["text_response"] = {**text, "data": f"{data}\n\n{lines}" if data.strip() else lines}
    elif isinstance(text, str) and text.strip():
        response["text_response"] = f"{text}\n\n{lines}"
    else:
        response["text_response"] = {"format": "text", "data": lines}
    return response


def _read(fetch: Callable[[str, str], Any], record: dict[str, Any]) -> Any:
    try:
        raw = fetch(str(record.get("scope") or ""), str(record.get("handle") or ""))
    except Exception:  # noqa: BLE001 - a failed read is a lost visual
        _log.warning("[SUPERVISOR] stored visual unreadable", exc_info=True)
        return None
    if not isinstance(raw, str) or not raw:
        return None
    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return payload if isinstance(payload, (dict, list)) and payload else None


def resolve(
    response: dict[str, Any],
    records: dict[str, dict[str, Any]],
    fetch: Callable[[str, str], Any],
) -> tuple[dict[str, Any], list[str], bool]:
    """Each ref put back to its payload, in a copy of ``response``. Returns
    the copy, the lost lines and whether any payload went in."""
    out = dict(response)
    lost: list[str] = []
    filled = False
    for key in VISUAL_KEYS:
        ref = ref_of(out.get(key))
        if ref is None:
            continue
        record = records.get(ref) if _REF_RE.fullmatch(ref) else None
        if record is None or record.get("key") != key:
            # Never this turn's (or not under its own key): nothing was
            # promised, so no line.
            _log.warning("[SUPERVISOR] unknown visual ref under %s emptied", key)
            out[key] = _empty(key)
            continue
        payload = _read(fetch, record)
        if payload is None:
            _log.warning("[SUPERVISOR] visual ref under %s no longer stored", key)
            out[key] = _empty(key)
            lost.append(lost_line(record))
            continue
        out[key] = payload
        filled = True
    return out, lost, filled


def scrub(response: Any) -> int:
    """Empty every visual key that still holds a ref (or its JSON text);
    the count emptied."""
    if not isinstance(response, dict):
        return 0
    emptied = 0
    for key in VISUAL_KEYS:
        value = response.get(key)
        if isinstance(value, str) and value.strip().startswith(("{", "[")):
            try:
                value = json.loads(value)
            except (ValueError, RecursionError):
                continue
        if ref_of(value) is not None:
            response[key] = _empty(key)
            emptied += 1
    return emptied


def finish_answer(
    response: Any,
    turn: Any,
    *,
    fetch: Callable[[str, str], Any],
    validate: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> Any:
    """The final answer with this turn's refs resolved (see the module
    docstring). Never raises; never leaves a ref in a visual key."""
    if not isinstance(response, dict):
        return response
    try:
        resolved, lost, filled = resolve(response, turn_visuals(turn), fetch)
        if filled and validate is not None:
            # The payload goes through the parse a single agent's visual does.
            resolved = validate(resolved)
        if lost:
            resolved = _with_lost_lines(resolved, lost)
        response = resolved
    except Exception:  # noqa: BLE001 - the answer stays as it was parsed
        _log.exception("[SUPERVISOR] visual refs not resolved; answer kept as parsed")
    try:
        if scrub(response):
            _log.warning("[SUPERVISOR] unresolved visual ref emptied")
    except Exception:  # noqa: BLE001
        _log.exception("[SUPERVISOR] visual ref scrub failed")
    return response


def refresh(
    turn: Any,
    fetch: Callable[[str, str], Any],
    put: Callable[[str, str, str], Any],
) -> int:
    """Re-write this turn's stored visuals, which restarts their TTL; the
    count re-written. Never raises."""
    count = 0
    for record in turn_visuals(turn).values():
        scope = str(record.get("scope") or "")
        handle = str(record.get("handle") or "")
        try:
            raw = fetch(scope, handle)
            if isinstance(raw, str) and raw:
                put(scope, handle, raw)
                count += 1
        except Exception:  # noqa: BLE001 - a failed refresh only ages the entry
            _log.warning("[SUPERVISOR] stored visual not refreshed", exc_info=True)
    return count


__all__ = [
    "FLAG",
    "LOST_LINES_MAX",
    "PROMPT_ADDENDUM",
    "TURN_VISUALS_KEY",
    "VISUALS_MAX",
    "VISUAL_KEYS",
    "VISUAL_MAX_CHARS",
    "finish_answer",
    "inline_visual",
    "is_ref",
    "lift",
    "lost_line",
    "merged",
    "ref_for",
    "ref_of",
    "refresh",
    "report_line",
    "resolve",
    "scrub",
    "turn_visuals",
]
