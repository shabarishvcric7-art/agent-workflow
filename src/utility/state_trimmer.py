# Source: agentbuilder-be src/utility/state_trimmer.py -- a separate copy, not
# a mirror (the standalone app imports nothing from the platform). Adds
# strip_composed_context (the stored turn keeps only the user's query) and
# turn_count.
import json
import logging
import re

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

_DEFAULT_MAX_TURNS = 10
# With a token budget the pair count is bounded by the budget, not by 10;
# this cap only guards against a pathological run of tiny turns.
_BUDGET_MAX_TURNS = 50

# Per-turn context (recalled memory, feedback) parked on the user message by
# the ``memory_out_of_checkpoint`` path (src/agent_memory/turn_context.py).
# Literal here so the trimmer does not import the memory package.
_TURN_CONTEXT_KEY = "aos_turn_context"

# The user's own text of a turn whose content was composed around it (recalled
# memory, the available-agents block, the URL rule). Set by app.py
# (_turn_message) under MEMORY_STRIP_STORED_TURNS; the stored turn keeps only
# this text. Same key as the platform's chat path.
STORED_QUERY_KEY = "aos_stored_query"

# HTML artifact tools whose results are kept as small refs on the turn's final
# answer (src/artifacts/tools.py). Literal for the same reason.
_ARTIFACT_WRITE_TOOLS = ("create_artifact", "update_artifact")
_ARTIFACT_REFS_KEY = "artifact_response"

# Tool names a turn called, on its stored answer (additional_kwargs; never
# sent to the model). Same key as the platform's trimmer.
TOOLS_USED_KEY = "aos_tools_used"
_MAX_TOOLS_USED = 20
# The tools whose result was evidence (done_checks.is_evidence; a helper
# call's: the data tools its helper ran), on the same answer: what a later
# turn's grounding check reads (done_checks.TOOLS_READ_KEY). Without these
# two keys a trimmed thread (APP_THREAD_TRIM) keeps no record that an earlier
# turn read data, and every follow-up answered from it is flagged as not
# grounded (architect review F2).
TOOLS_READ_KEY = "aos_tools_read"

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)

_encoder = None
_encoder_failed = False


def count_tokens(text: str) -> int:
    """tiktoken ``o200k_base`` when available, else ~4 chars per token."""
    global _encoder, _encoder_failed
    if not text:
        return 0
    if _encoder is None and not _encoder_failed:
        try:
            import tiktoken

            _encoder = tiktoken.get_encoding("o200k_base")
        except Exception:
            _encoder_failed = True
    if _encoder is not None:
        try:
            return len(_encoder.encode(text, disallowed_special=()))
        except Exception:
            pass
    return (len(text) + 3) // 4


def _has_text_content(content: object) -> bool:
    """True for non-empty plain-string content or a block list with a
    non-empty text block (responses-API models return block lists)."""
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
            and block["text"].strip()
            for block in content
        )
    return False


def message_text(content: object) -> str:
    """Plain text of message content (a string, or the text blocks of a list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text") or ""
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    return ""


def strip_image_parts(message: HumanMessage) -> HumanMessage:
    """Replace inlined image parts with a text placeholder.

    Attached images are base64 data URIs — megabytes each. Keeping them in the
    checkpointed history would re-send every image on every later turn of the
    conversation, so the stored copy records only that an image was there. The
    message id is preserved: the messages channel upserts by id.
    """
    content = message.content
    if not isinstance(content, list):
        return message
    kept = [
        block
        for block in content
        if not (isinstance(block, dict) and block.get("type") == "image_url")
    ]
    removed = len(content) - len(kept)
    if not removed:
        return message
    text = " ".join(
        block.get("text") or ""
        for block in kept
        if isinstance(block, dict) and block.get("type") == "text"
    ).strip()
    placeholder = f"[{removed} image(s) attached to this message]"
    return message.model_copy(
        update={"content": f"{text}\n\n{placeholder}".strip()}
    )


def strip_turn_context(message: HumanMessage) -> HumanMessage:
    """Drop the per-turn context parked on a stored user message.

    It is only needed while that turn runs (including a HIL resume). Once the
    turn is finished the next turn brings its own, so history never carries it.
    """
    kwargs = getattr(message, "additional_kwargs", None) or {}
    if _TURN_CONTEXT_KEY not in kwargs:
        return message
    rest = {k: v for k, v in kwargs.items() if k != _TURN_CONTEXT_KEY}
    return message.model_copy(update={"additional_kwargs": rest})


def strip_composed_context(message: HumanMessage) -> HumanMessage:
    """Store only the user's query of a turn composed around it.

    The text the turn ran with is replaced by the query parked under
    :data:`STORED_QUERY_KEY`; image parts are kept for
    :func:`strip_image_parts`. A message without the key is returned unchanged.
    """
    kwargs = getattr(message, "additional_kwargs", None) or {}
    if STORED_QUERY_KEY not in kwargs:
        return message
    query = kwargs.get(STORED_QUERY_KEY)
    rest = {k: v for k, v in kwargs.items() if k != STORED_QUERY_KEY}
    if not isinstance(query, str):
        return message.model_copy(update={"additional_kwargs": rest})
    content = message.content
    if isinstance(content, list):
        images = [
            block
            for block in content
            if isinstance(block, dict) and block.get("type") == "image_url"
        ]
        content = [{"type": "text", "text": query}, *images] if images else query
    else:
        content = query
    return message.model_copy(update={"content": content, "additional_kwargs": rest})


def _parse_envelope(text: str) -> dict | None:
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        stripped = match.group(1).strip()
    if not stripped.startswith("{"):
        start, end = stripped.find("{"), stripped.rfind("}")
        if start == -1 or end <= start:
            return None
        stripped = stripped[start : end + 1]
    try:
        parsed = json.loads(stripped)
    except (TypeError, ValueError):
        return None
    if isinstance(parsed, dict) and isinstance(parsed.get("text_response"), dict):
        return parsed
    return None


def compact_answer(message: AIMessage) -> AIMessage:
    """Keep only the envelope's ``text_response`` in a stored final answer.

    The envelope fields come from ``AgentResponseParser.parse_agent_response``
    (text / chart / diagram / image / jsx_artifact responses). Chart, diagram,
    image and JSX payloads are what the UI rendered; the model does not need
    them re-sent on every later turn. The answer stays a minimal JSON envelope
    so later turns keep imitating the output format. Anything that is not a
    parseable envelope is left untouched.

    Only the checkpoint is compacted: the UI reads chat history from
    ``event_chat``, which stores the full response.
    """
    envelope = _parse_envelope(message_text(message.content))
    if envelope is None:
        return message
    text_response = envelope["text_response"]
    data = text_response.get("data")
    if not isinstance(data, str):
        data = "" if data is None else json.dumps(data, default=str)
    compact = {
        "text_response": {
            "format": text_response.get("format") or "text",
            "data": data,
        }
    }
    # Artifact refs are ~100 bytes each and are what lets a later turn update
    # the page: they survive compaction (the HTML itself never is in history).
    refs = envelope.get(_ARTIFACT_REFS_KEY)
    if isinstance(refs, list) and refs:
        compact[_ARTIFACT_REFS_KEY] = refs
    return message.model_copy(
        update={"content": json.dumps(compact, ensure_ascii=False)}
    )


def _artifact_refs(messages: list[BaseMessage]) -> list[dict]:
    """Refs returned by create/update_artifact tool calls in one turn."""
    refs: dict[str, dict] = {}
    for msg in messages:
        if getattr(msg, "type", None) != "tool":
            continue
        if getattr(msg, "name", None) not in _ARTIFACT_WRITE_TOOLS:
            continue
        try:
            data = json.loads(message_text(msg.content) or "")
        except (TypeError, ValueError):
            continue
        if not isinstance(data, dict) or not data.get("artifact_id"):
            continue
        try:
            version = int(data.get("version") or 0)
        except (TypeError, ValueError):
            continue
        artifact_id = str(data["artifact_id"])
        if version >= int((refs.get(artifact_id) or {}).get("version") or 0):
            refs[artifact_id] = {
                "artifact_id": artifact_id,
                "version": version,
                "title": str(data.get("title") or ""),
            }
    return list(refs.values())


def with_artifact_refs(message: AIMessage, refs: list[dict]) -> AIMessage:
    """The final answer carrying this turn's artifact refs (kept in history).

    An envelope answer gets an ``artifact_response`` key; any other answer a
    short trailing note. Unchanged when ``refs`` is empty.
    """
    if not refs:
        return message
    text = message_text(message.content)
    envelope = _parse_envelope(text)
    if envelope is not None:
        merged = {
            r.get("artifact_id"): r
            for r in (envelope.get(_ARTIFACT_REFS_KEY) or [])
            if isinstance(r, dict)
        }
        for ref in refs:
            merged[ref["artifact_id"]] = ref
        envelope[_ARTIFACT_REFS_KEY] = list(merged.values())
        content = json.dumps(envelope, ensure_ascii=False)
    else:
        note = "; ".join(
            f'{r["artifact_id"]} v{r["version"]} "{r.get("title", "")}"' for r in refs
        )
        content = f"{text}\n\n[artifacts in this turn: {note}]"
    return message.model_copy(update={"content": content})


# additional_kwargs key on a HumanMessage the platform injected mid-turn (a
# run-to-completion nudge, the resume note): part of the turn, never a turn.
INTERNAL_MESSAGE_KEY = "aos_internal"


def _is_turn_start(message: BaseMessage) -> bool:
    """A user's message, not a platform-injected one (INTERNAL_MESSAGE_KEY)."""
    return isinstance(message, HumanMessage) and not (
        message.additional_kwargs or {}
    ).get(INTERNAL_MESSAGE_KEY)


# A message the user sent while the turn ran, added to it by the supervisor
# (supervisor_planning.midrun_message, plan 2.17): internal, with the user's
# own text under this additional_kwargs key. Literal here for the reason
# above. The stored user turn gets that text appended under MIDRUN_MARKER.
_MIDRUN_TEXT_KEY = "aos_midrun_text"
MIDRUN_MARKER = "[Added while the reply was running]"


def _midrun_text(message: BaseMessage) -> str | None:
    if not isinstance(message, HumanMessage):
        return None
    text = (message.additional_kwargs or {}).get(_MIDRUN_TEXT_KEY)
    return text if isinstance(text, str) and text.strip() else None


def midrun_texts(messages: list[BaseMessage]) -> list[str]:
    """The texts the user added to the latest turn while it ran, oldest first."""
    texts: list[str] = []
    for message in reversed(messages or []):
        if _is_turn_start(message):
            break
        text = _midrun_text(message)
        if text is not None:
            texts.append(text)
    return texts[::-1]


def with_midrun_texts(text: str, texts: list[str]) -> str:
    """``text`` followed by each added text under :data:`MIDRUN_MARKER`."""
    for added in texts:
        text = f"{text}\n\n{MIDRUN_MARKER}\n{added}"
    return text


def _with_midrun(human: HumanMessage, texts: list[str]) -> HumanMessage:
    """The stored user turn with the texts added while it ran."""
    if not texts:
        return human
    content = human.content
    if isinstance(content, str):
        content = with_midrun_texts(content, texts)
    elif isinstance(content, list):
        content = [*content, {"type": "text", "text": with_midrun_texts("", texts).lstrip()}]
    else:
        return human
    return human.model_copy(update={"content": content})


def turn_count(messages: list[BaseMessage]) -> int:
    """User turns in a message list (platform-injected messages excluded)."""
    return sum(1 for message in messages or [] if _is_turn_start(message))


# The call platform_notes adds to a reply to carry a note (C-17): never run,
# never a tool the turn used. Literal here, like the other keys above.
_NOTE_TOOL_NAME = "aos_platform_check"
_NOTE_ID_PREFIX = "aos_note_"


def _is_note_call(call: object) -> bool:
    return (
        isinstance(call, dict)
        and call.get("name") == _NOTE_TOOL_NAME
        and str(call.get("id") or "").startswith(_NOTE_ID_PREFIX)
    )


def _model_calls(msg: BaseMessage) -> list:
    return [c for c in getattr(msg, "tool_calls", None) or [] if not _is_note_call(c)]


def _without_note_calls(msg: AIMessage) -> AIMessage:
    calls = getattr(msg, "tool_calls", None) or []
    if not any(_is_note_call(c) for c in calls):
        return msg
    update: dict = {"tool_calls": _model_calls(msg)}
    # The Claude client replays its stashed blocks instead of tool_calls.
    stashed = (msg.additional_kwargs or {}).get("anthropic_content_blocks")
    if isinstance(stashed, list):
        update["additional_kwargs"] = {
            **msg.additional_kwargs,
            "anthropic_content_blocks": [
                b for b in stashed
                if not (isinstance(b, dict) and b.get("type") == "tool_use" and _is_note_call(
                    {"name": b.get("name"), "id": b.get("id")}
                ))
            ],
        }
    return msg.model_copy(update=update)


def _tools_called(messages: list[BaseMessage]) -> list[str]:
    names: list[str] = []
    for msg in messages:
        for call in _model_calls(msg):
            name = call.get("name") if isinstance(call, dict) else None
            if isinstance(name, str) and name and name not in names:
                names.append(name)
    return names[-_MAX_TOOLS_USED:]


#: The app's done_checks module, handed in by app.py (:func:`use_done_checks`):
#: this copy imports nothing from ``src``. Until then no read list is written
#: and a stored answer keeps only TOOLS_USED_KEY, read as before.
_done_checks = None
_unwired_logged = False


def use_done_checks(module) -> None:
    """Where :func:`_tools_read` finds ``is_evidence`` and the helper-result
    tests (app.py passes its ``src.engine.done_checks``)."""
    global _done_checks
    _done_checks = module


def _tools_read(messages: list[BaseMessage]) -> list[str] | None:
    """The tools of one turn whose result was evidence (a failed or
    error-text result is not; a helper call counts the data tools its helper
    ran). None when the test cannot run: the answer then keeps only
    TOOLS_USED_KEY, read as before."""
    global _unwired_logged
    done_checks = _done_checks
    if done_checks is None:
        # Said once: without it a stored thread's follow-ups are graded on
        # the called list only (architect review P2).
        if not _unwired_logged:
            _unwired_logged = True
            logger.warning(
                "state_trimmer: use_done_checks was never called; stored answers "
                "carry no %s, only %s", TOOLS_READ_KEY, TOOLS_USED_KEY,
            )
        return None
    try:
        names: list[str] = []
        for msg in messages:
            if not done_checks.is_evidence(msg):
                continue
            if msg.name in done_checks.HELPER_RESULT_TOOLS:
                ran = done_checks.helper_tools_run(msg)
            else:
                ran = [msg.name]
            for name in ran:
                if isinstance(name, str) and name and name not in names:
                    names.append(name)
        return names[-_MAX_TOOLS_USED:]
    except Exception:  # noqa: BLE001 - the called list only, as before
        logger.warning("could not list the tools a turn read", exc_info=True)
        return None


def with_tools_used(
    message: AIMessage, names: list[str], read: list[str] | None = None
) -> AIMessage:
    """``names`` (the tools the turn called) under TOOLS_USED_KEY and, when
    given, ``read`` (those whose result was evidence; may be empty) under
    TOOLS_READ_KEY. Unchanged when the turn called no tool."""
    if not names:
        return message
    kwargs = {**(message.additional_kwargs or {}), TOOLS_USED_KEY: names}
    if read is not None:
        kwargs[TOOLS_READ_KEY] = read
    return message.model_copy(update={"additional_kwargs": kwargs})


def _find_final_ai_message(
    messages: list[BaseMessage], start: int
) -> tuple[AIMessage | None, int]:
    """Scan from `start`; return (final plain AIMessage or None, next position)."""
    final_ai: AIMessage | None = None
    j = start
    while j < len(messages) and not _is_turn_start(messages[j]):
        msg = messages[j]
        if (
            isinstance(msg, AIMessage)
            and _has_text_content(msg.content)
            and not _model_calls(msg)
        ):
            # An answer that only carries a platform note (C-17) is still an
            # answer: stored without the note's call.
            final_ai = _without_note_calls(msg)
        j += 1
    return final_ai, j


def _pair_tokens(human: HumanMessage, ai: AIMessage) -> int:
    return count_tokens(message_text(human.content)) + count_tokens(
        message_text(ai.content)
    )


def trim_to_qa(
    messages: list[BaseMessage],
    max_turns: int = _DEFAULT_MAX_TURNS,
    *,
    token_budget: int = 0,
    compact_answers: bool = False,
    stats: dict | None = None,
) -> list[BaseMessage]:
    """
    Reduce a LangGraph message list to the last *max_turns* Human/AI Q&A pairs,
    stripping all intermediate tool calls and ToolMessages produced by the ReAct
    cycle so the checkpointer stores only clean conversational context.

    A "turn" is one HumanMessage followed by its final AIMessage (the last
    AIMessage that carries plain text content before the next HumanMessage).
    Intermediate AIMessages that carry tool_calls and ToolMessages that carry
    tool results are discarded, and inlined images are reduced to a placeholder
    (see :func:`strip_image_parts`).

    Args:
        messages: Full message list from app.astream_events or app.ainvoke.
        max_turns: Maximum number of Q&A pairs to retain when there is no
            token budget.
        token_budget: ``history_token_budget`` flag. When > 0, keep the most
            recent pairs whose stored text fits this many tokens, instead of a
            fixed count. The latest pair is always kept, even over budget.
        compact_answers: ``compact_history_answers`` flag: store only the
            answer's ``text_response`` (see :func:`compact_answer`).
        stats: when given, receives ``budget_dropped_pairs``: the pairs the
            token budget dropped.

    A message the user added while a turn ran (``aos_midrun_text``) is not a
    turn: its text is appended to that turn's stored user message.

    Returns:
        Filtered list containing only HumanMessage and final AIMessage entries,
        capped to the most recent pairs.
    """
    turns: list[tuple[HumanMessage, AIMessage, list[str]]] = []
    i = 0
    while i < len(messages):
        if not _is_turn_start(messages[i]):
            i += 1
            continue
        human = messages[i]
        start = i + 1
        final_ai, i = _find_final_ai_message(messages, start)
        if final_ai is not None:
            added = [t for t in map(_midrun_text, messages[start:i]) if t is not None]
            turn = messages[start:i]
            answer = with_artifact_refs(final_ai, _artifact_refs(turn))
            answer = with_tools_used(answer, _tools_called(turn), _tools_read(turn))
            turns.append((human, answer, added))

    limit = max_turns if token_budget <= 0 else _BUDGET_MAX_TURNS
    stored = [
        (
            _with_midrun(
                strip_turn_context(strip_image_parts(strip_composed_context(human))),
                added,
            ),
            compact_answer(ai) if compact_answers else ai,
        )
        for human, ai, added in turns[-limit:]
    ]
    before_budget = len(stored)
    if token_budget > 0:
        kept: list[tuple[HumanMessage, AIMessage]] = []
        used = 0
        for human, ai in reversed(stored):
            cost = _pair_tokens(human, ai)
            if kept and used + cost > token_budget:
                break
            kept.append((human, ai))
            used += cost
        kept.reverse()
        stored = kept
    if stats is not None:
        stats["budget_dropped_pairs"] = before_budget - len(stored)
    return [msg for pair in stored for msg in pair]
