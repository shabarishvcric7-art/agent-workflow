"""OpenAI Responses-API reasoning chat model over MSAL auth.

Azure-OpenAI reasoning models (gpt-5.x, o-series) expose their reasoning
*summary* only on the **Responses API** surface — chat/completions returns the
answer but never the reasoning text.  This model calls the Responses API with
the same MSAL bearer + APIM subscription-key auth as :class:`MsalChatLLM`,
translates LangChain messages/tools to the Responses schema, and surfaces the
reasoning summary in ``additional_kwargs['reasoning_content']`` (so a UI
'thinking' stream / trace can pick it up).

Canonical endpoint (ROK AI Gateway Engineering Guide):

    POST {api_base}/openai/responses?api-version=2025-03-01-preview

Tool-calling is preserved: assistant ``tool_calls`` are emitted as
``function_call`` items and ToolMessages as ``function_call_output`` items,
matched by ``call_id`` (the stateless equivalent of the chat tool round-trip).
Only the ``openai`` reasoning family belongs here — non-OpenAI models (Claude,
LLaMA) use the Foundry endpoint and a different schema.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Iterator, List, Optional

import asyncio
import contextvars

import requests
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from .msal_provider import (
    _detail_count,
    _usage_metadata,
    _dumps_payload,
    _env_flag,
    gateway_post,
    MsalChatLLM,
    _resolve_prompt_cache_key,
    _resolve_verify,
    _strip_orphaned_tool_calls,
    notify_retry,
    parse_tool_call,
    is_remembered_rejection,
    raise_for_gateway_status,
    raise_if_stream_overflow,
    rejected_parameter,
    remember_rejections,
    resend_is_final,
    resend_rejection,
    run_manager_kwarg,
    send_with_retry,
    tool_call_chunks_for,
    tool_result_text,
    warn_once,
)

logger = logging.getLogger("aos_multiplexer.reasoning")

# Reasoning models think before answering; allow more headroom than chat.
_REQUEST_TIMEOUT_SECONDS = 300
# Streaming: connect timeout, then max silence BETWEEN chunks (not total).
# The gateway's LB reaps idle connections at ~230s(QA)/~300s(dev) anyway, so
# a longer between-chunk allowance would never be reached.
_STREAM_TIMEOUT_SECONDS = (30, 310)
# Responses API version. The ROK gateway admin recommends 2025-04-01-preview
# (the guide's 2025-03-01-preview also works); overridable per-instance.
_DEFAULT_RESPONSES_API_VERSION = "2025-04-01-preview"
# Kill switch for wire-level SSE ("stream": true) on the Responses API. On by
# default since the gateway fix of 2026-08-24 (before it, the gateway buffered
# the whole SSE body and flushed at the end, so streaming bought nothing). Set
# to false only to fall back to single-shot POSTs on a misbehaving gateway.
_STREAM_ENV_FLAG = "ROCKGPT_RESPONSES_STREAM"
# Token-efficiency flag (default on; false/0/off turns it off): carry encrypted
# reasoning items between the steps of a tool loop instead of letting every
# step re-reason from zero. A gateway that rejects the replay is handled in
# _post_responses (resent without it), so on is safe where it is unsupported.
_REASONING_REPLAY_ENV_FLAG = "TOKEN_OPT_REASONING_REPLAY"
# additional_kwargs key holding the replayable reasoning on an AIMessage:
# {"model": <deployment_name>, "items": [{"type": "reasoning", ...}]}.
# Plain JSON (str/list/dict) so it survives the LangGraph checkpointer.
REASONING_REPLAY_KEY = "encrypted_reasoning"


def _env_stream_enabled() -> bool:
    value = os.environ.get(_STREAM_ENV_FLAG, "true").strip().lower()
    return value not in ("false", "0", "no", "off")


def _replayable_reasoning_items(output: Any) -> List[Dict[str, Any]]:
    """Reasoning items from a Responses ``output`` that can be sent back.

    Only items carrying ``encrypted_content`` are replayable under
    ``store=false`` (the server has no copy to look up by id). The summary is
    dropped: it is display text, already surfaced as ``reasoning_content``,
    and the encrypted blob is what the model actually resumes from.
    """
    items: List[Dict[str, Any]] = []
    for item in output or []:
        if not isinstance(item, dict) or item.get("type") != "reasoning":
            continue
        encrypted = item.get("encrypted_content")
        if not isinstance(encrypted, str) or not encrypted:
            continue
        replay: Dict[str, Any] = {
            "type": "reasoning",
            "summary": [],
            "encrypted_content": encrypted,
        }
        if isinstance(item.get("id"), str) and item["id"]:
            replay["id"] = item["id"]
        items.append(replay)
    return items


def _stored_replay_items(msg: BaseMessage, model: str) -> List[Dict[str, Any]]:
    """Replayable reasoning stored on ``msg`` for ``model``; [] otherwise.

    Encrypted reasoning is bound to the model that produced it, so items
    recorded under a different deployment (the agent's model was changed
    mid-thread) are dropped rather than sent to a model that rejects them.
    """
    stored = (getattr(msg, "additional_kwargs", None) or {}).get(REASONING_REPLAY_KEY)
    if not isinstance(stored, dict) or stored.get("model") != model:
        return []
    items = stored.get("items")
    if not isinstance(items, list):
        return []
    return [
        item
        for item in items
        if isinstance(item, dict)
        and item.get("type") == "reasoning"
        and isinstance(item.get("encrypted_content"), str)
        and item.get("encrypted_content")
    ]


def _responses_usage_metadata(usage: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """LangChain usage_metadata from a Responses-API usage block.

    Responses uses ``input_tokens`` / ``output_tokens`` (falls back to the
    chat-completions keys for safety).
    """
    if not isinstance(usage, dict):
        return None
    try:
        prompt = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        completion = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
    except (TypeError, ValueError):
        return None
    if not (prompt or completion or total):
        return None
    # Cached prompt tokens ride in input_tokens_details on the Responses API
    # (prompt_tokens_details on chat completions). Surface them under the
    # LangChain key the AgentOS metrics callback reads, or the dashboard
    # records zero cache reads for every reasoning-model span. Same shape and
    # meaning as the chat route (cache_read is part of input_tokens).
    cached = _detail_count(usage.get("input_tokens_details"), "cached_tokens") or _detail_count(
        usage.get("prompt_tokens_details"), "cached_tokens"
    )
    return _usage_metadata(
        prompt,
        completion,
        total,
        cached=cached,
        reasoning=_detail_count(usage.get("output_tokens_details"), "reasoning_tokens"),
    )


def _content_to_text(content: Any) -> str:
    """Flatten LangChain message content to a plain string.

    LangGraph frequently carries content as a list of blocks
    (``[{"type": "text", "text": ...}]``). The Responses API rejects the
    ``text`` block type on ``input`` items (it wants ``input_text`` /
    ``output_text``), so we collapse blocks to their text — which the
    Responses API accepts as a plain string ``content`` for any role.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text") or block.get("content") or "")
            else:
                parts.append(str(block))
        return "".join(parts)
    return "" if content is None else str(content)


def _has_image_part(content: Any) -> bool:
    """True when the content carries at least one OpenAI ``image_url`` part."""
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("type") == "image_url"
        for block in content
    )


def _to_responses_user_content(content: Any) -> Any:
    """User-turn content for the Responses API, preserving attached images.

    Text-only content stays a flat string (see :func:`_content_to_text`). When
    images are present the parts must be sent as typed Responses items instead:
    ``input_text`` / ``input_image`` — the chat-completions ``text`` and
    ``image_url`` types are both rejected on ``input``.
    """
    if not _has_image_part(content):
        return _content_to_text(content)
    items: List[Dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            items.append({"type": "input_text", "text": str(block)})
        elif block.get("type") == "image_url":
            url = (block.get("image_url") or {}).get("url")
            if url:
                items.append({"type": "input_image", "image_url": url})
        else:
            text = block.get("text") or block.get("content") or ""
            if text:
                items.append({"type": "input_text", "text": text})
    return items


def _to_responses_input(
    messages: List[BaseMessage], replay_model: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Translate LangChain messages to Responses-API ``input`` items.

    Assistant tool calls become ``function_call`` items and ToolMessages become
    ``function_call_output`` items, matched by ``call_id``. Content is flattened
    to text (see :func:`_content_to_text`) so list-of-blocks content doesn't hit
    the Responses API's ``input_text``/``output_text`` type requirement — except
    for user turns carrying images, which are translated block-by-block so the
    attachments survive (see :func:`_to_responses_user_content`).

    ``replay_model`` (reasoning replay, off when None): encrypted reasoning
    items stored on an assistant tool-call message for that same deployment
    are emitted right before its ``function_call`` items -- the order the
    model produced them in. Only the current tool loop (messages after the
    last user turn) is replayed: the model discards reasoning from earlier
    turns anyway, so older items would cost bandwidth and nothing else.
    """
    cleaned = _strip_orphaned_tool_calls(messages)
    replay_from = len(cleaned)
    if replay_model:
        replay_from = 0
        for index, msg in enumerate(cleaned):
            if isinstance(msg, HumanMessage):
                replay_from = index + 1
    items: List[Dict[str, Any]] = []
    for position, msg in enumerate(cleaned):
        if isinstance(msg, SystemMessage):
            items.append({"role": "system", "content": _content_to_text(msg.content)})
        elif isinstance(msg, HumanMessage):
            items.append(
                {"role": "user", "content": _to_responses_user_content(msg.content)}
            )
        elif isinstance(msg, AIMessage):
            if position >= replay_from and msg.tool_calls:
                items.extend(_stored_replay_items(msg, replay_model or ""))
            text = _content_to_text(msg.content)
            if text:
                items.append({"role": "assistant", "content": text})
            for tc in msg.tool_calls or []:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc.get("id") or "",
                        "name": tc.get("name") or "",
                        "arguments": json.dumps(tc.get("args") or {}),
                    }
                )
        elif isinstance(msg, ToolMessage):
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": getattr(msg, "tool_call_id", "") or "",
                    # Same text as chat/completions sends (see tool_result_text).
                    "output": tool_result_text(msg.content),
                }
            )
        else:
            items.append(
                {
                    "role": "user",
                    "content": _to_responses_user_content(
                        getattr(msg, "content", msg)
                    ),
                }
            )
    return items


def _to_responses_tools(tools: Any) -> List[Dict[str, Any]]:
    """Flatten chat-format tools ({type, function:{...}}) to the Responses
    schema ({type: function, name, description, parameters}).

    Order is preserved exactly: the tool block is part of the cached prompt
    prefix and the caller owns its order.
    """
    out: List[Dict[str, Any]] = []
    for tool in tools or []:
        if isinstance(tool, dict) and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            out.append(
                {
                    "type": "function",
                    "name": fn.get("name"),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                }
            )
        else:
            out.append(tool)
    return out


def _to_responses_tool_choice(tool_choice: Any) -> Any:
    """Translate a chat tool_choice to the Responses form (flat name)."""
    if isinstance(tool_choice, dict) and isinstance(tool_choice.get("function"), dict):
        return {"type": "function", "name": tool_choice["function"].get("name")}
    return tool_choice


class ReasoningResponsesChatLLM(MsalChatLLM):
    """OpenAI reasoning model that calls the Responses API for visible thinking.

    Inherits MSAL auth + APIM subscription-key headers from
    :class:`MsalChatLLM`; only the request surface and parsing differ.
    """

    # Default when a caller sets none (P0-4). Callers that pass an effort --
    # AgentOS-Backend always does, per tier -- are unaffected. "high" made
    # every un-configured caller pay for the deepest reasoning on each step.
    reasoning_effort: str = "medium"
    # 'detailed' is deliberate (LB keep-alive, see _build_responses_payload).
    reasoning_summary: str = "detailed"
    responses_api_version: str = _DEFAULT_RESPONSES_API_VERSION
    # When False, reasoning params still improve the answer but the summary is
    # neither requested nor surfaced (keeps 'thinking' off without losing the
    # reasoning model).
    expose_reasoning: bool = True
    # Wire-level SSE transport. None = follow ROCKGPT_RESPONSES_STREAM (default
    # on). Streaming is what keeps the connection alive past the Azure LB idle
    # timeout in front of APIM: a buffered POST shows zero bytes for the whole
    # call and is reaped at ~230s(QA)/~300s(dev) regardless of client timeout.
    stream_transport: Optional[bool] = None
    # Reasoning replay (token-efficiency flag, default on). None = follow
    # TOKEN_OPT_REASONING_REPLAY. When on, requests are sent with store=false +
    # include=["reasoning.encrypted_content"]; the returned encrypted
    # reasoning rides on the AIMessage (additional_kwargs[REASONING_REPLAY_KEY])
    # and is sent back before the matching function_call items on the next
    # step of the same tool loop, so the model resumes its reasoning instead
    # of re-deriving it. Probed on the dev gateway 2026-10-16 (gpt-5.2: HTTP
    # 200 on replay, with or without id/summary).
    reasoning_replay: Optional[bool] = None

    @property
    def _llm_type(self) -> str:
        return "reasoning_responses_msal_chat"

    def _use_reasoning_replay(self) -> bool:
        configured = getattr(self, "reasoning_replay", None)
        if configured is not None:
            return bool(configured)
        return _env_flag(_REASONING_REPLAY_ENV_FLAG, True)

    def _responses_url(self) -> str:
        return (
            f"{self.api_base.rstrip('/')}/openai/responses"
            f"?api-version={self.responses_api_version}"
        )

    def _build_responses_payload(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]],
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        reasoning: Dict[str, Any] = {"effort": self.reasoning_effort}
        if self.expose_reasoning or self._use_wire_stream():
            # 'detailed' (not 'auto'): auto suppresses summaries for the short
            # reasoning bursts that make up most tool-calling steps.
            #
            # Requested whenever the transport streams, even with
            # expose_reasoning off: summary deltas are the only tokens on the
            # wire during a long thinking phase, and their arrival (plus the
            # gateway's keepalives) is what stops the LB idle timer from
            # reaping a high-effort call before the first output token.
            # Surfacing stays gated on expose_reasoning at parse time.
            reasoning["summary"] = self.reasoning_summary
        replay = self._use_reasoning_replay()
        payload: Dict[str, Any] = {
            "model": self.deployment_name,
            "input": _to_responses_input(
                messages, replay_model=self.deployment_name if replay else None
            ),
            "reasoning": reasoning,
        }
        if self.max_tokens:
            # None = no ceiling sent: the model's own maximum applies (128,000
            # on gpt-5.x), shared by reasoning and the visible reply.
            payload["max_output_tokens"] = self.max_tokens
        if kwargs.get("tools"):
            payload["tools"] = _to_responses_tools(kwargs["tools"])
        if kwargs.get("tool_choice"):
            payload["tool_choice"] = _to_responses_tool_choice(kwargs["tool_choice"])
        cache_key = _resolve_prompt_cache_key(
            getattr(self, "prompt_cache_key", None), kwargs
        )
        if cache_key:
            payload["prompt_cache_key"] = cache_key
        if replay:
            # Stateless: nothing is kept server-side, so the encrypted blob is
            # the only way back to the reasoning (previous_response_id would
            # also break on a gateway that spreads calls across regions).
            payload["store"] = False
            payload["include"] = ["reasoning.encrypted_content"]
        return payload

    def _parse_responses_result(
        self, data: Dict[str, Any], default_model: Optional[str] = None
    ) -> ChatResult:
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        invalid_tool_calls: List[Dict[str, Any]] = []
        # status "incomplete" (the response.incomplete event) = the reply
        # stopped early: incomplete_details.reason "max_output_tokens" is the
        # token limit, "content_filter" a filter.
        truncated = data.get("status") == "incomplete"
        for item in data.get("output", []) or []:
            itype = item.get("type")
            if itype == "message":
                for block in item.get("content", []) or []:
                    if isinstance(block, dict) and block.get("type") in (
                        "output_text",
                        "text",
                    ):
                        content_parts.append(block.get("text") or "")
            elif itype == "reasoning":
                for summ in item.get("summary", []) or []:
                    if isinstance(summ, dict):
                        reasoning_parts.append(summ.get("text") or "")
            elif itype == "function_call":
                call, invalid = parse_tool_call(
                    item.get("call_id") or item.get("id") or "",
                    item.get("name") or "",
                    item.get("arguments"),
                    truncated,
                )
                if call is not None:
                    tool_calls.append(call)
                else:
                    invalid_tool_calls.append(invalid)
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        additional_kwargs: Dict[str, Any] = (
            {"reasoning_content": reasoning}
            if reasoning and self.expose_reasoning
            else {}
        )
        if self._use_reasoning_replay():
            replay_items = _replayable_reasoning_items(data.get("output"))
            if replay_items:
                # Tagged with the deployment: encrypted reasoning is bound to
                # the model that produced it (see _stored_replay_items).
                additional_kwargs[REASONING_REPLAY_KEY] = {
                    "model": self.deployment_name,
                    "items": replay_items,
                }
        usage_metadata = _responses_usage_metadata(data.get("usage"))
        # llm_output reaches on_llm_end only for non-streamed calls; a streamed
        # call ends with the merged chunk message alone. Carry the gateway's
        # resolved model on the message too, so the final stream chunk hands it
        # on -- otherwise every streamed span is stored with model=NULL.
        model_name = data.get("model") or default_model
        response_metadata = {"model_name": model_name} if model_name else {}
        # The response id and how it ended, for tracing: status "incomplete"
        # with incomplete_details.reason "max_output_tokens" is a reply cut off
        # at the token limit, which otherwise looks like a normal success.
        for key in ("id", "status", "incomplete_details"):
            if data.get(key) is not None:
                response_metadata[key] = data[key]
        if truncated:
            # The chat/completions spelling, so callers check one key.
            reason = (data.get("incomplete_details") or {}).get("reason")
            response_metadata["finish_reason"] = (
                "length" if reason in (None, "max_output_tokens") else reason
            )
            response_metadata["truncated"] = True
        if usage_metadata is not None:
            message = AIMessage(
                content=content,
                tool_calls=tool_calls,
                invalid_tool_calls=invalid_tool_calls,
                additional_kwargs=additional_kwargs,
                usage_metadata=usage_metadata,
                response_metadata=response_metadata,
            )
        else:
            message = AIMessage(
                content=content,
                tool_calls=tool_calls,
                invalid_tool_calls=invalid_tool_calls,
                additional_kwargs=additional_kwargs,
                response_metadata=response_metadata,
            )
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={
                "token_usage": data.get("usage") or {},
                "model_name": model_name,
            },
        )

    def _use_wire_stream(self) -> bool:
        if self.stream_transport is not None:
            return bool(self.stream_transport)
        return _env_stream_enabled()

    def _post_responses(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        stream: bool,
        run_manager: Optional[Any] = None,
    ) -> requests.Response:
        """POST the payload; on a rejected parameter retry without it.

        The retry keeps a deployment that rejects reasoning params usable —
        the turn degrades to a plain (no-thinking) answer. Only a 400/422 that
        says a parameter was rejected is resent (see rejected_parameter);
        context length, content filter and other errors are raised as they
        are, reasoning intact. ``run_manager`` lets the run's callbacks count
        each re-send as an attempt.
        """
        deployment = self.deployment_name
        # Parameters this deployment rejected recently (and a resend without
        # them worked): leave them out from the start, see remember_rejections.
        if stream and is_remembered_rejection(deployment, "responses", "stream"):
            payload.pop("stream", None)
            stream = False
        if is_remembered_rejection(deployment, "responses", "replay_params"):
            payload.pop("store", None)
            payload.pop("include", None)
        if "reasoning" in payload and is_remembered_rejection(deployment, "responses", "reasoning"):
            payload.pop("reasoning", None)
            payload.pop("include", None)
        dropped: List[str] = []

        def send() -> requests.Response:
            timeout = _STREAM_TIMEOUT_SECONDS if stream else _REQUEST_TIMEOUT_SECONDS
            # 429/5xx/connect failures are retried in send_with_retry; the
            # 400/422 resends below are a separate decision.
            data = _dumps_payload(payload)
            return send_with_retry(
                lambda: gateway_post(
                    url,
                    headers=headers,
                    data=data,
                    verify=_resolve_verify(self.verify_ssl),
                    stream=stream,
                    timeout=timeout,
                ),
                run_manager,
                f"Responses API request to deployment {self.deployment_name}",
                # This route charges a request its characters / 4 against the
                # token rate limit (BE-0), so a 429 its size alone causes is final.
                request_chars=len(data),
                model=self.deployment_name,
            )

        response = send()
        injected = (
            rejected_parameter(response) if response.status_code in (400, 422) else None
        )
        if (
            stream
            and injected is not None
            and "stream_options" not in payload
            and (
                injected.startswith("stream_options")
                or (injected == "" and "stream_options" in (response.text or ""))
            )
        ):
            # BUG-2026-09-03: a gateway (QA's APIM V2) adds stream_options to
            # streamed /responses calls and the model rejects what we never
            # sent. Send this call buffered; callers already handle a JSON
            # reply to a streamed request. The cost is the gateway's idle cap
            # on a long buffered call, which is better than no answer.
            warn_once(
                logger,
                deployment,
                "injected-stream-options",
                "Responses API rejected stream_options, which this client does not send "
                "(added by the gateway), for deployment %s; sending streamed calls "
                "buffered. Gateway body: %s",
                deployment,
                (response.text or "")[:500],
            )
            notify_retry(run_manager)
            payload.pop("stream", None)
            stream = False
            dropped.append("stream")
            response = send()
        replayed = [
            item
            for item in payload.get("input") or []
            if isinstance(item, dict) and item.get("type") == "reasoning"
        ]
        if (
            response.status_code in (400, 422)
            and replayed
            and not resend_is_final(response)
        ):
            # Replayed reasoning that the server will not take back (expired
            # or foreign encrypted content): fall back to today's input. Not
            # a parameter error, so it is not gated on rejected_parameter, and
            # not remembered: it is about these items, not the deployment.
            logger.warning(
                "Responses API rejected %d replayed reasoning item(s) (HTTP %s) "
                "for deployment %s; retrying without them",
                len(replayed),
                response.status_code,
                self.deployment_name,
            )
            notify_retry(run_manager)
            payload["input"] = [
                item
                for item in payload["input"]
                if not (isinstance(item, dict) and item.get("type") == "reasoning")
            ]
            response = send()
        rejected = (
            resend_rejection(response) if response.status_code in (400, 422) else None
        )
        if (
            rejected is not None
            and ("store" in payload or "include" in payload)
            and (rejected in ("", "store") or rejected.startswith("include"))
        ):
            # A gateway that does not know the replay params (store=false +
            # include): send the request as it is with replay off.
            logger.warning(
                "Responses API rejected the reasoning-replay params (HTTP %s) for "
                "deployment %s; retrying without them",
                response.status_code,
                self.deployment_name,
            )
            notify_retry(run_manager)
            payload.pop("store", None)
            payload.pop("include", None)
            dropped.append("replay_params")
            response = send()
            rejected = (
                resend_rejection(response) if response.status_code in (400, 422) else None
            )
        if (
            rejected is not None
            and "reasoning" in payload
            and (rejected == "" or rejected.startswith("reasoning"))
        ):
            # Only when the body names reasoning (or names nothing): an
            # unrelated rejected parameter must not cost the call its thinking.
            logger.warning(
                "Responses API rejected reasoning (HTTP %s) for deployment %s; "
                "retrying without reasoning params",
                response.status_code,
                self.deployment_name,
            )
            notify_retry(run_manager)
            payload.pop("reasoning", None)
            # include=reasoning.encrypted_content is meaningless without
            # reasoning and may be what was rejected.
            payload.pop("include", None)
            dropped.append("reasoning")
            response = send()
        if not response.ok:
            logger.error(
                "ReasoningResponsesChatLLM HTTP %s for deployment %s. Body: %s",
                response.status_code,
                self.deployment_name,
                response.text[:2000],
            )
        elif dropped:
            remember_rejections(deployment, "responses", dropped)
        raise_for_gateway_status(response, model=deployment)
        return response

    @staticmethod
    def _iter_sse_data(response: requests.Response) -> Iterator[Dict[str, Any]]:
        """Yield each SSE ``data:`` payload as a parsed dict.

        ``event:`` lines are ignored on purpose — the Responses API repeats
        the event type inside the JSON as ``type``, which survives proxies
        that drop or reorder SSE field lines.
        """
        for raw in response.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            data = raw[5:].strip()
            if data == "[DONE]":
                return
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                logger.warning("Skipping unparseable SSE data line (%d bytes)", len(data))
                continue
            if isinstance(obj, dict):
                yield obj

    @staticmethod
    def _raise_stream_failure(obj: Dict[str, Any], model: Optional[str] = None) -> None:
        detail = (
            ((obj.get("response") or {}).get("error") or {}).get("message")
            or obj.get("message")
            or obj.get("type")
        )
        failure = f"Responses stream reported failure: {detail}"
        raise_if_stream_overflow(obj, failure, model)
        raise RuntimeError(failure)

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        url = self._responses_url()
        headers = self._build_headers()
        payload = self._build_responses_payload(messages, stop, kwargs)
        if not self._use_wire_stream():
            logger.debug(
                "ReasoningResponsesChatLLM POST %s (input=%d)",
                url,
                len(payload["input"]),
            )
            response = self._post_responses(
                url, headers, payload, stream=False, **run_manager_kwarg(run_manager)
            )
            return self._parse_responses_result(response.json(), self.deployment_name)

        # Wire-level streaming even for invoke(): the deltas are discarded but
        # their arrival resets the LB idle timer, which is what lets a long
        # reasoning call outlive the ~230s/~300s gateway cap. The final
        # ``response.completed`` event carries the complete response object,
        # so parsing is identical to the buffered path.
        payload["stream"] = True
        logger.debug(
            "ReasoningResponsesChatLLM POST %s stream=true (input=%d)",
            url,
            len(payload["input"]),
        )
        response = self._post_responses(
            url, headers, payload, stream=True, **run_manager_kwarg(run_manager)
        )
        if "text/event-stream" not in (response.headers.get("content-type") or ""):
            # A gateway that ignores "stream": true answers with plain JSON.
            return self._parse_responses_result(response.json(), self.deployment_name)
        final: Optional[Dict[str, Any]] = None
        with response:
            for obj in self._iter_sse_data(response):
                etype = obj.get("type") or ""
                if etype in ("response.completed", "response.incomplete"):
                    final = obj.get("response") or {}
                elif etype in ("response.failed", "error"):
                    self._raise_stream_failure(obj, self.deployment_name)
        if final is None:
            raise RuntimeError(
                "Responses stream ended without a completed event "
                f"(deployment {self.deployment_name})"
            )
        return self._parse_responses_result(final, self.deployment_name)

    # ------------------------------------------------------------------ #
    # Streaming. With wire streaming on (the default), chunks are emitted as
    # the gateway sends them: ``response.output_text.delta`` becomes a content
    # chunk and ``response.reasoning_summary_text.delta`` a reasoning chunk.
    # Reasoning rides in its OWN chunk (additional_kwargs['reasoning_content'])
    # — that is what makes it visible through ``astream_events`` ->
    # ``on_chat_model_stream``, the surface the app's SSE 'thinking' stream
    # iterates, and LangChain's chunk merge concatenates those strings so the
    # final message still carries the full reasoning text. Tool calls and
    # usage ride the last chunk (built from ``response.completed``) as
    # tool_call_chunks so LangGraph reconstructs them normally. With wire
    # streaming off, the buffered call is re-emitted as chunks (the
    # pre-gateway-fix behaviour).
    # ------------------------------------------------------------------ #
    def _wire_stream_chunks(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]],
        kwargs: Dict[str, Any],
        run_manager: Optional[Any] = None,
    ) -> Iterator[ChatGenerationChunk]:
        url = self._responses_url()
        headers = self._build_headers()
        payload = self._build_responses_payload(messages, stop, kwargs)
        payload["stream"] = True
        response = self._post_responses(
            url, headers, payload, stream=True, **run_manager_kwarg(run_manager)
        )
        if "text/event-stream" not in (response.headers.get("content-type") or ""):
            yield from self._result_to_chunks(
                self._parse_responses_result(response.json(), self.deployment_name)
            )
            return
        streamed_text = streamed_reasoning = False
        final: Optional[Dict[str, Any]] = None
        with response:
            for obj in self._iter_sse_data(response):
                etype = obj.get("type") or ""
                if etype == "response.output_text.delta":
                    delta = obj.get("delta") or ""
                    if delta:
                        streamed_text = True
                        yield ChatGenerationChunk(
                            message=AIMessageChunk(content=delta)
                        )
                elif (
                    etype == "response.reasoning_summary_text.delta"
                    and self.expose_reasoning
                ):
                    delta = obj.get("delta") or ""
                    if delta:
                        streamed_reasoning = True
                        yield ChatGenerationChunk(
                            message=AIMessageChunk(
                                content="",
                                additional_kwargs={"reasoning_content": delta},
                            )
                        )
                elif etype in ("response.completed", "response.incomplete"):
                    final = obj.get("response") or {}
                elif etype in ("response.failed", "error"):
                    self._raise_stream_failure(obj, self.deployment_name)
        if final is None:
            raise RuntimeError(
                "Responses stream ended without a completed event "
                f"(deployment {self.deployment_name})"
            )
        result = self._parse_responses_result(final, self.deployment_name)
        message = result.generations[0].message
        # The last chunk carries tool calls + usage. Text/reasoning are only
        # repeated here when no deltas arrived (a buffering gateway) — never
        # both ways, or the merged message would double its content.
        reasoning = message.additional_kwargs.get("reasoning_content")
        last_kwargs: Dict[str, Any] = (
            {"reasoning_content": reasoning}
            if reasoning and not streamed_reasoning
            else {}
        )
        if REASONING_REPLAY_KEY in message.additional_kwargs:
            # Last chunk only, like the model name: it appears exactly once,
            # so the chunk merge copies it rather than combining values.
            last_kwargs[REASONING_REPLAY_KEY] = message.additional_kwargs[
                REASONING_REPLAY_KEY
            ]
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="" if streamed_text else (message.content or ""),
                additional_kwargs=last_kwargs,
                tool_call_chunks=tool_call_chunks_for(message),
                usage_metadata=getattr(message, "usage_metadata", None),
                # Model rides the last chunk only: chunk merge concatenates
                # strings, so repeating it would corrupt the merged value.
                response_metadata=message.response_metadata,
            )
        )

    def _result_to_chunks(self, result: ChatResult):
        message = result.generations[0].message
        chunks = []
        reasoning = message.additional_kwargs.get("reasoning_content")
        if reasoning:
            chunks.append(
                ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        additional_kwargs={"reasoning_content": reasoning},
                    )
                )
            )
        tool_call_chunks = tool_call_chunks_for(message)
        replay = message.additional_kwargs.get(REASONING_REPLAY_KEY)
        chunks.append(
            ChatGenerationChunk(
                message=AIMessageChunk(
                    content=message.content or "",
                    additional_kwargs=(
                        {REASONING_REPLAY_KEY: replay} if replay else {}
                    ),
                    tool_call_chunks=tool_call_chunks,
                    usage_metadata=getattr(message, "usage_metadata", None),
                    response_metadata=message.response_metadata,
                )
            )
        )
        return chunks

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ):
        if self._use_wire_stream():
            chunks = self._wire_stream_chunks(
                messages, stop, kwargs, **run_manager_kwarg(run_manager)
            )
        else:
            chunks = iter(
                self._result_to_chunks(
                    self._generate(messages, stop, run_manager, **kwargs)
                )
            )
        for chunk in chunks:
            if run_manager is not None:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ):
        loop = asyncio.get_running_loop()
        # Executor threads start with an empty context; run each step in the
        # caller's so _build_headers sees its gateway attribution (x-rok-*).
        ctx = contextvars.copy_context()
        # The executor thread cannot await, so hand it the sync twin: that is
        # what lets a retry inside the blocking call reach the callbacks.
        sync_manager = getattr(run_manager, "get_sync", lambda: run_manager)()
        if self._use_wire_stream():
            # Drive the blocking SSE iterator from the executor one chunk at a
            # time so deltas surface as they arrive instead of after the call.
            gen = self._wire_stream_chunks(
                messages, stop, kwargs, **run_manager_kwarg(sync_manager)
            )
            sentinel = object()
            while True:
                chunk = await loop.run_in_executor(None, ctx.run, next, gen, sentinel)
                if chunk is sentinel:
                    break
                if run_manager is not None:
                    await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
                yield chunk
            return
        result = await loop.run_in_executor(
            None, ctx.run, lambda: self._generate(messages, stop, sync_manager, **kwargs)
        )
        for chunk in self._result_to_chunks(result):
            if run_manager is not None:
                await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk
