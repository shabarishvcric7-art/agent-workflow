"""Knowledge base (SOP) use, measurable from tool spans (ITMLEDSI-8939).

The knowledge base tools (``query_knowledge_graph``, ``get_graph_entities``,
``list_knowledge_graphs``, served by aos-mcp) answer with a JSON payload whose
``status`` says whether the call worked. The span used to read ``ok`` for a
failed payload, name the knowledge base only inside ``input_preview``, and
carry the KG service URL in the error text. This module turns a finished
knowledge base tool span into:

* ``kg_name`` -- the name as called (with the project prefix);
* ``kg_id`` -- ``knowledge_graphs.id`` for the span's project and that name,
  set by the metrics writer (:func:`resolve_kg_ids`), null only when no row
  matches;
* ``kg_status`` (``success`` / ``error``), ``kg_results_count`` and
  ``kg_answer_present`` on every knowledge base tool span;
* ``kg_error_category`` -- a short category instead of the raw error text;
* ``kg_source_document_ids`` -- ``kg.kg_document_results.result_id`` values the
  answer used (``query_knowledge_graph`` only; ids, never titles).

The span status becomes ``error`` whenever the payload status is ``error``.
Applied to live spans by the metrics callback and to spans a deployed
standalone app relays in, so both read the same.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

KG_TOOLS = frozenset(
    {"query_knowledge_graph", "get_graph_entities", "list_knowledge_graphs"}
)
#: Tools that name one knowledge base (``kg_name`` argument).
_NAMED_KG_TOOLS = frozenset({"query_knowledge_graph", "get_graph_entities"})

#: Categories aos-mcp reports (``error_category``), plus the ones inferred
#: here for an older aos-mcp or a failure before the tool ran.
ERROR_CATEGORIES = frozenset(
    {
        "not_found",
        "kg_service_unavailable",
        "kg_service_rejected",
        "invalid_input",
        "no_project",
        "internal_error",
    }
)

#: The KG service's answer when the graph query matched nothing.
_NO_MATCH_ANSWER = "no matching data found"

_KG_ATTRIBUTE_KEYS = (
    "kg_name",
    "kg_status",
    "kg_results_count",
    "kg_answer_present",
    "kg_error_category",
    "kg_source_document_ids",
)

_HTTP_STATUS_RE = re.compile(r"\b(4\d\d|5\d\d)\b")


def is_kg_tool(tool_name: Any) -> bool:
    return isinstance(tool_name, str) and tool_name in KG_TOOLS


def _parse_payload(text: Any) -> Optional[dict]:
    """The tool's JSON payload from its result or error text, if it is one."""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    # A ToolException's text may be prefixed ("Error: {...}").
    start = stripped.find("{")
    if start < 0:
        return None
    candidate = stripped[start:]
    try:
        parsed = json.loads(candidate)
    except ValueError:
        try:
            parsed = ast.literal_eval(candidate)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return None
    return parsed if isinstance(parsed, dict) else None


def tool_args(input_preview: Any) -> dict:
    """The call's arguments from the span's input preview (JSON or repr)."""
    parsed = _parse_payload(input_preview)
    return parsed or {}


def _category_from_text(text: str) -> str:
    """A short category from a raw error text (older aos-mcp, validation)."""
    lowered = text.lower()
    if "validation error" in lowered or "input should be" in lowered:
        return "invalid_input"
    match = _HTTP_STATUS_RE.search(lowered)
    if "not found" in lowered or (match and match.group(1) == "404"):
        return "not_found"
    if any(
        marker in lowered
        for marker in (
            "unreachable",
            "disconnected",
            "timed out",
            "timeout",
            "connection refused",
            "connecterror",
            "service unavailable",
        )
    ):
        return "kg_service_unavailable"
    if match:
        code = int(match.group(1))
        if code in (400, 422):
            return "invalid_input"
        return "kg_service_unavailable" if code >= 500 else "kg_service_rejected"
    if "no active project" in lowered:
        return "no_project"
    return "internal_error"


def _int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _results_count(tool_name: str, payload: dict) -> int:
    if tool_name == "query_knowledge_graph":
        count = _int_or_none(payload.get("results_count"))
        if count is not None:
            return count
        graph = payload.get("graph") or {}
        nodes = graph.get("nodes") if isinstance(graph, dict) else None
        return len(nodes) if isinstance(nodes, list) else 0
    if tool_name == "list_knowledge_graphs":
        count = _int_or_none(payload.get("count"))
        if count is not None:
            return count
        graphs = payload.get("knowledge_graphs")
        return len(graphs) if isinstance(graphs, list) else 0
    # get_graph_entities: nodes of one entity type, or the entity types.
    for key in ("nodes", "entity_types", "entities"):
        value = payload.get(key)
        if isinstance(value, list):
            return len(value)
    total = _int_or_none(payload.get("total") or payload.get("count"))
    return total or 0


def _answer_present(tool_name: str, payload: dict, results_count: int) -> bool:
    """Whether the call gave the agent something to answer from.

    ``query_knowledge_graph``: a non-empty answer that is not the KG service's
    "No matching data found". The browse and list tools have no answer text,
    so they count as answered when they returned at least one item.
    """
    if tool_name == "query_knowledge_graph":
        answer = payload.get("answer")
        if not isinstance(answer, str):
            return False
        text = answer.strip().rstrip(".").strip().lower()
        return bool(text) and text != _NO_MATCH_ANSWER
    return results_count > 0


def _source_document_ids(payload: dict) -> list[int]:
    ids: list[int] = []
    for value in payload.get("source_document_ids") or []:
        number = _int_or_none(value)
        if number is not None and number not in ids:
            ids.append(number)
    return ids


def kg_outcome(
    tool_name: str, result_text: Any, failed: bool
) -> dict[str, Any]:
    """The kg_* attributes for one finished call.

    ``failed`` is the framework's view (tool error / ToolMessage status
    error); a payload whose ``status`` is ``error`` is a failure either way.
    """
    payload = _parse_payload(result_text)
    status = (payload or {}).get("status")
    is_error = failed or status == "error"
    outcome: dict[str, Any] = {}
    if is_error:
        category = (payload or {}).get("error_category")
        if category not in ERROR_CATEGORIES:
            raw = (payload or {}).get("message") if payload else result_text
            category = _category_from_text(str(raw or ""))
        outcome.update(
            kg_status="error",
            kg_results_count=0,
            kg_answer_present=False,
            kg_error_category=category,
        )
        if tool_name == "query_knowledge_graph":
            outcome["kg_source_document_ids"] = []
        return outcome
    payload = payload or {}
    count = _results_count(tool_name, payload)
    outcome.update(
        kg_status="success",
        kg_results_count=count,
        kg_answer_present=_answer_present(tool_name, payload, count),
    )
    if tool_name == "query_knowledge_graph":
        outcome["kg_source_document_ids"] = _source_document_ids(payload)
    return outcome


def annotate_kg_span(
    span: dict[str, Any], result_text: Any = None, failed: bool = False
) -> None:
    """Apply the knowledge base outcome to a finished tool span, in place.

    ``result_text`` is the tool's result (or error) text; when omitted the
    span's own ``error`` / ``output_preview`` are read (a relayed span).
    Never raises: a span is still written if this fails.
    """
    try:
        tool_name = span.get("tool_name")
        if span.get("kind") != "tool" or not is_kg_tool(tool_name):
            return
        if result_text is None:
            failed = failed or span.get("status") == "error"
            result_text = span.get("error") if failed else span.get("output_preview")
            if failed and _parse_payload(result_text) is None:
                result_text = span.get("output_preview") or result_text
        attributes = {
            k: v
            for k, v in (span.get("attributes") or {}).items()
            if k not in _KG_ATTRIBUTE_KEYS and k != "kg_id"
        }
        if tool_name in _NAMED_KG_TOOLS:
            name = tool_args(span.get("input_preview")).get("kg_name")
            attributes["kg_name"] = (
                str(name)[:255] if isinstance(name, str) and name.strip() else None
            )
        outcome = kg_outcome(tool_name, result_text, failed)
        attributes.update(outcome)
        if outcome["kg_status"] == "error":
            category = outcome["kg_error_category"]
            span["status"] = "error"
            # The raw text can name the KG service's internal address; the
            # category is what the trace keeps.
            span["error"] = f"{tool_name} failed: {category}"
            span["output_preview"] = json.dumps(
                {"status": "error", "error_category": category}
            )
            attributes["error_type"] = attributes.get("error_type") or "ToolError"
        span["attributes"] = attributes
    except Exception:
        logger.debug("knowledge base span annotation failed", exc_info=True)


def resolve_kg_ids(span_rows: list[dict[str, Any]], session: Any) -> list[dict[str, Any]]:
    """Copies of ``span_rows`` with ``kg_id`` set on knowledge base spans.

    ``kg_id`` is ``knowledge_graphs.id`` for the span's project and the name
    as called, looked up once per (project, name) in the batch; null when no
    row matches. Rows are copied, never changed in place: the same dicts are
    also on the OTLP export queue. Fail-open: on a lookup error the rows go
    out without ``kg_id``.
    """
    wanted: set[tuple[int, str]] = set()
    for row in span_rows:
        attributes = row.get("attributes") or {}
        name = attributes.get("kg_name")
        project_id = _int_or_none(row.get("project_id") or attributes.get("project_id"))
        if (
            row.get("kind") == "tool"
            and row.get("tool_name") in _NAMED_KG_TOOLS
            and isinstance(name, str)
            and project_id is not None
            and "kg_id" not in attributes
        ):
            wanted.add((project_id, name))
    if not wanted:
        return span_rows
    try:
        from sqlalchemy import and_, or_, select

        from src.db.psql.schemas.builder.models import KnowledgeGraph

        found: dict[tuple[int, str], int] = {}
        conditions = [
            and_(
                KnowledgeGraph.project_id == project_id,
                KnowledgeGraph.graph_name == name,
            )
            for project_id, name in wanted
        ]
        rows = session.execute(
            select(
                KnowledgeGraph.id, KnowledgeGraph.project_id, KnowledgeGraph.graph_name
            ).where(or_(*conditions))
        ).all()
        for kg_id, project_id, name in rows:
            found[(int(project_id), name)] = int(kg_id)
    except Exception:
        logger.warning("knowledge base id lookup failed", exc_info=True)
        # A failed statement aborts the Postgres transaction; roll it back
        # (nothing has been added to the session yet) so the batch's own
        # writes still go through.
        try:
            session.rollback()
        except Exception:
            logger.debug("rollback after kg_id lookup failed", exc_info=True)
        return span_rows
    resolved: list[dict[str, Any]] = []
    for row in span_rows:
        attributes = row.get("attributes") or {}
        project_id = _int_or_none(row.get("project_id") or attributes.get("project_id"))
        name = attributes.get("kg_name")
        if (
            row.get("kind") == "tool"
            and row.get("tool_name") in _NAMED_KG_TOOLS
            and isinstance(name, str)
            and project_id is not None
            and "kg_id" not in attributes
        ):
            row = {
                **row,
                "attributes": {**attributes, "kg_id": found.get((project_id, name))},
            }
        resolved.append(row)
    return resolved
