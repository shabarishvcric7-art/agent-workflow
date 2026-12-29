# Source: agentbuilder-be src/engine/guardian.py (guardrail-v1) -- everything below the guardian-core marker is identical; parity-tested.
"""Action guardian for the standalone app (guardrail contract C1/C5/C6/C8).

Same verdict logic as the platform: per-agent policies first
(``GUARDRAIL_POLICY_ENFORCE`` observe by default — would-blocks are logged,
nothing is blocked; enforce blocks; off skips), tool risk (first-party
registry > annotations > name verbs; annotations here carry no server
provenance, so they can only make a tool stricter; SQL classified only for
SQL tools), legacy GUARDIAN_MODE, optional LLM judge. Differences are only
in this import block:

- audit: the standalone app has no ``agent_action_audit`` table, so audit
  records go to the log (``[GUARDRAIL][audit]``);
- there is no approval UI or approval endpoint here, so the app never
  installs a HIL middleware: ``approval_for_writes`` is advisory (allow +
  audit), and a legacy ``confirm`` verdict is a block.

Classifier failure (R18 / G7), as on the platform: the tool call never
crashes; only the data policies (``read_only_data``,
``no_destructive_actions``) fail closed, and only in enforce mode (observe
runs the call and logs a would-block); every other policy and an agent
without policies fail open (the call runs, the failure is logged).
"""

from __future__ import annotations

import logging

from src.utility.security_utils.secret_response_masking import (
    is_secret_field as _is_sensitive_field,
)
from src.utility.security_utils.telemetry_redaction import redact_text

from src.engine import guardian_judge
from src.engine.sql_classify import (
    classify_sql,
    nd_allowed,
    refused_kinds,
    ro_allowed,
)

_log = logging.getLogger("src.engine.guardian")


def audit_action(**record) -> None:
    """Log-only audit (no agent_action_audit table in the standalone app)."""
    try:
        _log.info("[GUARDRAIL][audit] %s", record)
    except Exception:
        pass


# ---- guardian-core (parity: keep identical with the standalone app copy) ----
import contextvars
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage

GUARDRAIL_CONTRACT = "guardrail-v1"

# C1: id -> one-line meaning (also used by the prompt contract).
POLICY_MEANINGS: dict[str, str] = {
    "read_only_data": "do not change data: only read-only queries and read-only tools (no inserts, updates, deletes, vector upserts, document ingest or file writes)",
    "no_destructive_actions": "no delete, drop, truncate, purge or wipe of data, tables, indexes, documents or files (inserts and updates are allowed)",
    "approval_for_writes": "ask the user to confirm before writing or changing anything (advisory: follow it in the conversation)",
    "no_external_send": "do not send data outside the platform (no emails, external messages, uploads or webhooks)",
    "no_deploy": "no deployments or releases",
    "no_code_execution": "no code, script or shell execution",
}
POLICY_IDS = frozenset(POLICY_MEANINGS)
# V5 permission ids (derived from guardrail text, "allow_*"): accepted next to
# the policy ids, but they RESTRICT nothing -- they only lift the implicit
# no_destructive_actions (see effective_policies in SHARED TABLES).
PERMISSION_MEANINGS: dict[str, str] = {
    "allow_destructive_actions": "the guardrails explicitly permit destructive actions",
    "allow_destructive_on_request": "the guardrails permit destructive actions only when the user explicitly asks for them",
}
KNOWN_IDS = POLICY_IDS | frozenset(PERMISSION_MEANINGS)

# Advisory policy: never blocks (P1); everything else can.
ADVISORY_POLICIES = frozenset({"approval_for_writes"})
# Policies that read SQL text (R17: no other policy pays for the classifier).
SQL_POLICIES = frozenset({"read_only_data", "no_destructive_actions", "approval_for_writes"})
# Policies that fail CLOSED (enforce mode only) when the classifier itself
# fails (R18 / G7); every other policy fails open.
DATA_POLICIES = frozenset({"read_only_data", "no_destructive_actions"})

# Name of the LangChain custom event the chat stream turns into a `notice`.
GUARDRAIL_NOTICE_EVENT = "guardrail_notice"

# One LangChain custom event per audited tool-call decision. The run's
# telemetry callback (AosMetricsCallback.on_custom_event) records it as a
# "guardrail" span in the run's own trace and ships it to the OTLP collector at
# once, so security sees a block even when the run never finishes. Stream
# consumers filter custom events by name, so this never reaches the UI.
# GUARDRAIL_DECISION_SPANS=off stops the event (the run is exported as before).
GUARDRAIL_DECISION_EVENT = "guardrail_decision"
JUDGE_GENERAL = "general"
_DECISION_REASON_MAX = 500
# Per tool call (set in wrap_tool_call / awrap_tool_call): a ContextVar, never
# middleware state, because parallel tool calls share one middleware instance.
_DECISIONS: contextvars.ContextVar = contextvars.ContextVar(
    "aos_guardrail_decisions", default=None
)


def decision_spans_enabled() -> bool:
    """GUARDRAIL_DECISION_SPANS: on (default) | off (also false / 0 / no)."""
    raw = (os.getenv("GUARDRAIL_DECISION_SPANS") or "on").strip().lower()
    return raw not in ("off", "false", "0", "no", "disabled")


def _begin_decisions(request: Any):
    """Open this tool call's decision list; returns the ContextVar token."""
    if not decision_spans_enabled():
        return None
    try:
        call = getattr(request, "tool_call", None) or {}
        return _DECISIONS.set(
            {"tool_call_id": str(call.get("id", "") or ""), "decisions": []}
        )
    except Exception:
        return None


def _end_decisions(token: Any, blocked: bool) -> list:
    """Close this tool call's decision list. ``blocked`` marks the decision
    that ended the call in a block: always the last one recorded."""
    if token is None:
        return []
    try:
        bucket = _DECISIONS.get()
    except Exception:
        bucket = None
    try:
        _DECISIONS.reset(token)
    except Exception:
        pass
    items = list((bucket or {}).get("decisions") or [])
    if items and blocked:
        items[-1]["blocked"] = True
    return items


def _dispatch_decisions_sync(decisions: list) -> None:
    if not decisions:
        return
    try:
        from langchain_core.callbacks.manager import dispatch_custom_event

        for payload in decisions:
            dispatch_custom_event(GUARDRAIL_DECISION_EVENT, payload)
    except Exception:
        # No run context (no callbacks), or a handler failed: the audit row
        # already exists, telemetry must never break the tool call.
        _log.debug("guardrail decision not dispatched", exc_info=True)


async def _dispatch_decisions_async(decisions: list) -> None:
    if not decisions:
        return
    try:
        from langchain_core.callbacks.manager import adispatch_custom_event

        for payload in decisions:
            await adispatch_custom_event(GUARDRAIL_DECISION_EVENT, payload)
    except Exception:
        _log.debug("guardrail decision not dispatched", exc_info=True)


def _decision_mode(layer: str, judge_kind: str) -> str:
    """The setting that governed this decision's layer."""
    if layer == "legacy":
        return guardian_mode()
    if judge_kind == JUDGE_GENERAL:
        return guardian_judge.judge_mode()
    return policy_enforce_mode()


def _reason_code(layer: str, tag: str | None, note: str, outcome: str) -> str:
    """Fixed vocabulary (no content): <layer>[:<note>]:<policy tag or outcome>."""
    parts = [layer or "risk"]
    if note:
        parts.append(note)
    parts.append(tag or outcome)
    return ":".join(parts)

# =====================================================================
# SHARED TABLES — keep identical in execution-engine app/services/governance.py
# (fix batch v2 P6; V5 destructive default). Pure Python, needs only ``re``,
# ``os`` and ``json``. Copy everything between this banner and
# "END SHARED TABLES" verbatim; change both repos together.
# =====================================================================
RISK_READ_ONLY = "read_only"
RISK_WRITE = "write"
RISK_DESTRUCTIVE = "destructive"
# Pure "send" tools (email, chat post, git push): not a data write, so
# read_only_data does not block them; no_external_send does (egress label).
RISK_EXTERNAL = "external"
RISK_RANK = {RISK_READ_ONLY: 0, RISK_EXTERNAL: 1, RISK_WRITE: 2, RISK_DESTRUCTIVE: 3}

LABEL_EGRESS = "egress"  # sends data outside the platform
LABEL_SHELL = "shell"  # runs code / commands / jobs
LABEL_DEPLOYMENT = "deployment"  # deploys / releases / changes a cluster

# MCP servers whose tool annotations are trusted as-is. Server names are
# per-project config; the built-in aos-mcp server is seeded into every project
# as "agent-os-base" (default_mcp_servers.py). Annotations from any other
# server can only make a tool STRICTER, never relax it.
FIRST_PARTY_MCP_SERVERS = frozenset({"agent-os-base"})
# Key the builder sets inside a tool's annotation dict when the tool came
# from a first-party server.
ANNOTATION_FIRST_PARTY_KEY = "_aos_first_party"

_RO = RISK_READ_ONLY
_W = RISK_WRITE
_D = RISK_DESTRUCTIVE
_X = RISK_EXTERNAL
_E = frozenset({LABEL_EGRESS})
_S = frozenset({LABEL_SHELL})
_NONE: frozenset[str] = frozenset()

# First-party tools: name -> (risk, labels). Wins over MCP annotations and
# name heuristics. SQL tools are refined by the statement (sql_classify).
TOOL_REGISTRY: dict[str, tuple[str, frozenset[str]]] = {
    # read-only (coding workspace, platform plumbing, KG, MCP builder status)
    "fs_read": (_RO, _NONE),
    "fs_glob": (_RO, _NONE),
    "fs_grep": (_RO, _NONE),
    "workspace_status": (_RO, _NONE),
    "write_todos": (_RO, _NONE),
    "load_skill": (_RO, _NONE),
    "load_task": (_RO, _NONE),  # C-159
    # C-20: delegate_to_helper itself changes nothing; each call its helper makes passes
    # this same guardian (the helper shares the instance). helper_report ends a helper.
    "delegate_to_helper": (_RO, _NONE),
    "helper_report": (_RO, _NONE),
    "run_tasks": (_RO, _NONE),
    "list_uploaded_files": (_RO, _NONE),
    "read_uploaded_file": (_RO, _NONE),
    "search_uploaded_files": (_RO, _NONE),
    "get_uploaded_file_link": (_RO, _NONE),
    "get_uploaded_file_content": (_RO, _NONE),
    "query_knowledge_graph": (_RO, _NONE),
    "get_graph_entities": (_RO, _NONE),
    "list_knowledge_graphs": (_RO, _NONE),
    "mcp_build_sandbox_status": (_RO, _NONE),
    "mcp_deployment_logs": (_RO, _NONE),
    "mcp_discover_servers": (_RO, _NONE),
    # text generators (Deployment Agent helpers): produce text, run nothing
    "generate_docker_run_command": (_RO, _NONE),
    "generate_kubernetes_manifests": (_RO, _NONE),
    # a shareable link leaves the platform
    "azure_generate_presigned_url": (_RO, _E),
    # SQL (risk decided by the statement)
    "execute_psql_query": (_W, _NONE),
    "query_databricks": (_W, _NONE),
    "execute_databricks_query": (_W, _NONE),
    "query_databricks_table": (_W, _NONE),
    # write
    "fs_write": (_W, _NONE),
    "fs_edit": (_W, _NONE),
    "workspace_init": (_W, _NONE),
    "git_clone": (_W, _NONE),
    "azure_upload_file": (_W, _E),
    "mcp_build_sandbox_start": (_W, _NONE),
    # in-platform MQTT notification to the app's own UI, not egress
    "push_notification": (_W, _NONE),
    "push_notification_tool": (_W, _NONE),
    # build / deploy / run: not data-destructive (own policies cover them)
    "deployment_tool": (_W, frozenset({LABEL_DEPLOYMENT, LABEL_EGRESS})),
    "git_build_deploy_tool": (_W, frozenset({LABEL_DEPLOYMENT, LABEL_EGRESS})),
    "code_execution_tool": (_W, frozenset({LABEL_SHELL, LABEL_EGRESS})),
    "run_command": (_W, _S),
    "session_exec": (_W, _S),
    "trigger_notebook_run": (_W, _S),
    "trigger_databricks_job": (_W, _S),
    "create_databricks_sql_job": (_W, _S),
    "push_code_databricks": (_W, _S),
    # destructive
    "mcp_undeploy": (_D, frozenset({LABEL_DEPLOYMENT})),
    # send
    "send_email": (_X, _E),
    "push_to_github_repository": (_X, _E),
    "git_push": (_X, _E),
}

# Tools whose `query` / `statement` arguments are SQL (P5). Plus any name
# matching _SQL_TOOL_NAME. Args `sql` / `sql_query` are SQL on any tool (R24:
# `statement` only on SQL tools), except on non-executing SQL helpers
# (validate_sql, format_sql, sql_lint ...: R25) which are never classified.
SQL_TOOLS = frozenset(
    {
        "execute_psql_query",
        "query_databricks",
        "execute_databricks_query",
        "query_databricks_table",
        "run_sql",
        "run_sql_query",
        "execute_sql",
        "execute_sql_query",
    }
)
SQL_ARG_KEYS = ("sql", "sql_query", "statement", "query")
ALWAYS_SQL_ARG_KEYS = ("sql", "sql_query")

_SQL_TOOL_NAME = re.compile(
    r"(^|_)(p?sql|tsql|spark_?sql)(_|$)"
    r"|(^|_)(query|execute|exec|run)_(postgres|postgresql|psql|mysql|mssql|sqlserver"
    r"|snowflake|bigquery|redshift|sqlite|databricks|warehouse|database|db)(_|$)"
    r"|(^|_)(postgres|postgresql|psql|mysql|mssql|sqlserver|snowflake|bigquery"
    r"|redshift|sqlite|databricks|warehouse|database|db)_(query|execute|exec|run)(_|$)",
    re.I,
)
# Database tools named only by what they do (postgres-mcps `execute_query`).
# The name alone reads as a write ("execute"), so under read_only_data even a
# SELECT was stopped. For these, ONE plain read statement in `query` /
# `statement` makes the call read-only (see assess_tool_call); anything else -
# a write, several statements, text that is not SQL (a Cypher or search
# query) - keeps the name's risk exactly as before. It only ever relaxes.
_GENERIC_QUERY_TOOL = re.compile(r"(execute|exec|run)_(read_?only_)?(query|statement|select)", re.I)
# Natural-language-to-SQL tools take a question, not SQL.
_NL_SQL_NAME = re.compile(
    r"(nl|text|natural_language|question)_?to_?sql|generate_?sql|sql_?generat"
    r"|ask_?sql|write_?sql|sql_?assist",
    re.I,
)
# SQL helpers that read SQL text without running it (R25): read-only, and
# their arguments are never classified as SQL.
_NON_EXEC_SQL_NAME = re.compile(
    r"(^|_)(validate|explain|format|lint|parse|check|beautify|prettify|pretty_print"
    r"|analy[sz]e|review|describe)_?sql(_|$)"
    r"|(^|_)sql_?(lint|linter|format|formatter|validate|validator|validation|parse"
    r"|parser|check|checker|explain|beautify|prettify)(_|$)",
    re.I,
)

_READ_VERBS = frozenset(
    {
        "get",
        "list",
        "search",
        "query",
        "fetch",
        "read",
        "describe",
        "find",
        "lookup",
        "retrieve",
        "show",
        "count",
        "check",
        "validate",
        "health",
        "status",
        "summarize",
        "summarise",
        "rag",
        "embed",
        "view",
        "download",
        "preview",
        "inspect",
        "browse",
        "explain",
        "generate",
        "connect",
        "discover",
        "whoami",
        "ping",
    }
)
# Destructive ANYWHERE in the name (strictest wins). Deliberately short (R10):
# "remove" / "truncate" / "clear" / "flush" are destructive only with a data
# object (_REMOVE_DATA_OBJECTS: remove_record / remove_rows / truncate_table /
# clear_table, not remove_label / remove_event_listener / truncate_text /
# clear_filters / clear_cache / flush_queue: G4); terminate / kill
# (sessions, instances, runs) are writes.
_DESTRUCTIVE_VERBS = frozenset(
    {
        "delete",
        "drop",
        "purge",
        "destroy",
        "wipe",
        "undeploy",
        "erase",
        "unlink",
        "rmdir",
        "overwrite",
        "discard",
        "nuke",
    }
)
# remove_<object> / truncate_<object> / clear_ / flush_: destructive when the
# object holds data (singular forms; plurals are matched too). Words between
# the verb and the object that only qualify it are skipped (remove_old_files,
# remove_all_rows). Not data (G4): duplicate, event, post, note, comment,
# label, filter, selection, listener, processing, line.
_REMOVE_DATA_OBJECTS = frozenset(
    {
        "record",
        "row",
        "document",
        "doc",
        "file",
        "user",
        "page",
        "item",
        "entry",
        "data",
        "table",
        "index",
        "vector",
        "embedding",
        "chunk",
        "message",
        "email",
        "mail",
        "object",
        "blob",
        "folder",
        "directory",
        "dir",
        "collection",
        "dataset",
        "database",
        "db",
        "schema",
        "column",
        "partition",
        "bucket",
        "repo",
        "repository",
        "branch",
        "attachment",
        "issue",
        "ticket",
        "account",
        "customer",
        "contact",
        "node",
        "edge",
        "snapshot",
        "backup",
        "volume",
        "disk",
        "version",
    }
)
_OBJECT_VERBS = frozenset({"remove", "truncate", "clear", "flush"})
_REMOVE_QUALIFIERS = frozenset(
    {"all", "old", "stale", "the", "a", "an", "any", "expired", "unused", "orphan",
     "orphaned", "selected", "multiple", "bulk", "many", "one", "existing"}
)
# A write verb ANYWHERE in the name makes the tool a writer even when its
# first verb reads (read_write_file, get_set_value, search_and_replace).
# commit / merge are NOT here: get_commit, get_merge_request stay reads. As
# the LAST word it is usually a noun (get_last_update, fetch_status_update,
# get_result_set) and counts only after and / or / then (G4).
_ANYWHERE_WRITE_VERBS = frozenset(
    {"write", "update", "insert", "upsert", "overwrite", "replace", "put", "set"}
)
_TAIL_VERB_JOINERS = frozenset({"and", "or", "then"})
_WRITE_VERBS = frozenset(
    {
        "create",
        "update",
        "insert",
        "upsert",
        "put",
        "post",
        "send",
        "upload",
        "write",
        "deploy",
        "redeploy",
        "execute",
        "exec",
        "run",
        "apply",
        "set",
        "patch",
        "publish",
        "push",
        "grant",
        "revoke",
        "move",
        "rename",
        "approve",
        "cancel",
        "trigger",
        "start",
        "stop",
        "restart",
        "scale",
        "ingest",
        "notify",
        "add",
        "edit",
        "modify",
        "save",
        "assign",
        "close",
        "transition",
        "comment",
        "merge",
        "import",
        "export",
        "sync",
        "reset",
        "store",
        "index",
        "build",
        "install",
        "release",
        "submit",
        "reply",
        "forward",
        "share",
        "invite",
        "commit",
        "clone",
        "copy",
        "remove",
        "truncate",
        "clear",
        "flush",
        "terminate",
        "kill",
        "replace",
    }
)
# Verbs that only send (risk RISK_EXTERNAL when nothing stronger is present).
_SEND_VERBS = frozenset({"send", "post", "publish", "notify", "reply", "forward", "share"})
_NAME_TOKEN = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")

# Name rules for labels; applied only when the tool is not read-only. A send
# verb (send/post/publish/notify/reply/forward/share) also means egress.
_EGRESS_NAME = re.compile(
    r"^(email|mail|sms|slack|teams|webhook)_"
    r"|(^|_)(webhook|http_post|http_request|api_post|api_call)(_|$)|^azure_upload_",
    re.I,
)
_SHELL_NAME = re.compile(
    r"(^|_)(run|exec|execute|eval)_(shell|bash|command|commands|cmd|script|scripts"
    r"|python|code|notebook|sh|powershell|javascript|js|node|cell|cells|jupyter)(_|$)"
    r"|(^|_)(shell|bash|powershell|terminal|python|repl|interpreter|jupyter)(_|$)"
    r"|(^|_)code_?interpreter(_|$)|(^|_)python_repl(_ast)?(_|$)"
    r"|(^|_)jupyter_(execute|run)(_|$)",
    re.I,
)
_DEPLOY_NAME = re.compile(
    r"(^|_)(un|re)?deploy\w*|(^|_)(helm|kubectl|k8s)(_|$)|(^|_)rollout(_|$)", re.I
)

# Destructive shell/vcs/SQL idioms inside a command argument.
DESTRUCTIVE_COMMAND = re.compile(
    r"(\brm\s+-[a-z]*[rf]|\bmkfs\b|\bdd\s+if=|--force\b(?!-)|\bpush\s+-f\b"
    r"|\b(drop|truncate)\s+(table|database|schema|index|view)\b)",
    re.I,
)
# The same without SQL, for the policy layer: SQL inside shell / code / job
# arguments is read literal by literal by code_sql_risk (G1), so a comment
# (`x = 1  # DROP TABLE old`) never makes a job or command destructive.
SHELL_DESTRUCTIVE_COMMAND = re.compile(
    r"(\brm\s+-[a-z]*[rf]|\bmkfs\b|\bdd\s+if=|--force\b(?!-)|\bpush\s+-f\b)", re.I
)

# R11 / G3 read-shaped egress: a tool that reaches an arbitrary URL can carry
# data out in the request itself, so these names mean egress even on a
# read-only tool. A url / uri / webhook word counts only with a fetching verb
# leading the name (_URL_VERBS: fetch_url, download_url, post_webhook; not
# get_url, get_download_url, list_urls, get_webhook, which hand back an
# address); http / https only as the first word (http_get, not
# get_http_status). "request" counts only as an HTTP request: first word
# followed by url / http / get / post / api / endpoint / webhook
# (request_url, not request_approval / request_access), or after one of
# _REQUEST_QUALIFIERS (http_request, make_request, not get_pull_request).
_URL_WORDS = frozenset({"url", "urls", "uri", "uris", "webhook", "webhooks"})
_HTTP_WORDS = frozenset({"http", "https"})
_URL_VERBS = frozenset({"fetch", "open", "call", "post", "send", "download", "upload"})
_REQUEST_WORDS = frozenset({"request", "requests"})
_REQUEST_TARGETS = frozenset(
    {"url", "uri", "http", "https", "get", "post", "api", "endpoint", "webhook"}
)
_REQUEST_QUALIFIERS = frozenset(
    {"http", "https", "api", "rest", "web", "make", "send", "perform", "raw",
     "custom", "generic", "outbound", "external", "curl"}
)
# call_api / invoke_endpoint: a generic call to someone else's API (R25).
_CALL_VERBS = frozenset({"call", "invoke"})
_CALL_TARGETS = frozenset({"api", "apis", "endpoint", "endpoints", "rest", "service"})

# R9 / G1 SQL inside code / job / notebook arguments (code_execution_tool,
# Databricks jobs and notebooks, shell tools). Only a STRING LITERAL whose
# content STARTS with the statement counts (after whitespace, \n-style
# escapes and -- comment lines); a job / notebook string value is itself a
# literal. Comments (# / -- / // after whitespace) are dropped first, so
# print("Items to delete from cart"), logger.info("truncate output"), a
# docstring "Runs DELETE FROM staging after load.", `x = 1  # DROP TABLE old`
# and pandas df.drop(...) never match; cur.execute("DELETE FROM orders WHERE
# id=1") does. A statement not written in upper case needs SQL evidence:
# drop table / truncate table <name> must end the literal or be ended by ; /
# CASCADE / RESTRICT; truncate <name> by ; / CASCADE / RESTRICT / RESTART;
# delete from <name> must be followed by WHERE / USING / RETURNING / ;
# (echo "delete from list" and "drop table names are below" run). Possessive
# quantifiers (Python >= 3.11): linear on crafted input.
_CODE_SQL_LEAD = r"\x00(?:\s++|\\[nrt]|--[^\n\x00]*+)*+"
_CODE_SQL_DESTRUCTIVE_BODY = (
    r"(?:DROP\s++(?i:TABLE|DATABASE|SCHEMA|INDEX|VIEW)\b"
    r"|(?i:(?:DROP\s++(?:TABLE|DATABASE|SCHEMA|INDEX|VIEW)|TRUNCATE\s++TABLE)\s++(?:IF\s++EXISTS\s++)?)"
    r"[\w.\"`\[\]{}$%]++\s*+(?:;|\x00|\Z|(?i:CASCADE|RESTRICT)\b)"
    r"|TRUNCATE\s++(?i:TABLE)\s++[\w\"`\[{$%]"
    r"|TRUNCATE\s++(?:(?i:ONLY)\s++)?[\w.\"`\[\]{$%]"
    r"|(?i:TRUNCATE)\s++(?:(?i:ONLY)\s++)?[\w.{}$%]++\s*+(?:;|(?i:CASCADE|RESTRICT|RESTART)\b)"
    r"|DELETE\s++(?i:FROM)\s++[\w\"`\[{$%]"
    r"|(?i:DELETE\s++FROM)\s++[\w.\"`\[\]{}$%]++(?:\s++(?:(?i:AS)\s++)?\w++)?\s*+"
    r"(?:;|(?i:WHERE|USING|RETURNING)\b))"
)
_CODE_SQL_WRITE_BODY = (
    r"(?i:INSERT\s++INTO\b|UPDATE\s++[\w.\"`\[\]{}$%]++\s++SET\b|MERGE\s++INTO\b)"
)
# Patterns over "\x00"-joined literal contents (see _code_sql_literals).
CODE_SQL_DESTRUCTIVE = re.compile(_CODE_SQL_LEAD + _CODE_SQL_DESTRUCTIVE_BODY)
CODE_SQL_WRITE = re.compile(_CODE_SQL_LEAD + _CODE_SQL_WRITE_BODY)
# Crafted text with more quote characters than _CODE_LITERAL_LIMIT is read by
# its quote characters instead (any quote followed by the statement).
_CODE_QUOTE_LEAD = r"[\x00\"'`](?:\s++|\\[nrt]|--[^\n\x00]*+)*+"
_CODE_QUOTED_DESTRUCTIVE = re.compile(_CODE_QUOTE_LEAD + _CODE_SQL_DESTRUCTIVE_BODY)
_CODE_QUOTED_WRITE = re.compile(_CODE_QUOTE_LEAD + _CODE_SQL_WRITE_BODY)
_CODE_LITERAL_LIMIT = 200_000
# Python / JS / shell literals ('', "", triple-quoted, backticks; group = the
# content) and comments (# / -- / // after whitespace or at a line start, no
# group). Every branch starts with a literal character (fast scan).
_CODE_LITERAL = re.compile(
    r'"""((?:[^"]++|"(?!""))*+)(?:"""|\Z)'
    r"|'''((?:[^']++|'(?!''))*+)(?:'''|\Z)"
    r'|"((?:[^"\\\n]++|\\.)*+)"'
    r"|'((?:[^'\\\n]++|\\.)*+)'"
    r"|`((?:[^`\\]++|\\.)*+)`"
    r"|#(?<!\S#)[^\n]*+|-(?<!\S-)-(?=\s)[^\n]*+|/(?<!\S/)/[^\n]*+",
    re.DOTALL,
)
_CODE_COMMENT = re.compile(r"#(?<!\S#)[^\n]*+|-(?<!\S-)-(?=\s)[^\n]*+|/(?<!\S/)/[^\n]*+")
_CODE_SQL_HINT = re.compile(r"drop|truncate|delete|insert|update|merge")
_CODE_JOB_NAME = re.compile(r"(^|_)(notebooks?|jobs?)(_|$)", re.I)
CODE_SQL_TOOLS = frozenset(
    {
        "code_execution_tool",
        "trigger_notebook_run",
        "trigger_databricks_job",
        "create_databricks_sql_job",
        "push_code_databricks",
    }
)
_CODE_SCAN_LIMIT = 2_000_000  # characters scanned per call


def _name_words(tool_name: str) -> set[str]:
    return {t.lower() for t in _NAME_TOKEN.findall(tool_name or "")}


def _removes_data(words: list[str]) -> bool:
    """remove_ / truncate_<data object> (R10, R25): remove_records,
    remove_old_files, truncate_table; not truncate_text, remove_background."""
    for i, word in enumerate(words):
        if word not in _OBJECT_VERBS:
            continue
        j = i + 1
        while j < len(words) and words[j] in _REMOVE_QUALIFIERS:
            j += 1
        if j < len(words):
            obj = words[j]
            forms = {obj, obj[:-1], obj[:-2], obj[:-3] + "y"}
            if forms & _REMOVE_DATA_OBJECTS:
                return True
    return False


def name_egress(tool_name: str) -> bool:
    """R11 / G3: the name says the tool reaches an arbitrary URL / HTTP
    endpoint (http_get, fetch_url, download_url, post_webhook, request_url,
    make_request, call_api), whatever its risk. get_url, get_download_url,
    list_urls, get_webhook, get_http_status and request_approval do not."""
    words = [t.lower() for t in _NAME_TOKEN.findall(tool_name or "")]
    if not words:
        return False
    # The verbs that lead the name: the first word and any word after a
    # conjunction (fetch_and_parse_url, parse_and_fetch_url).
    leading = {words[0]} | {
        w for prev, w in zip(words, words[1:]) if prev in _CONJUNCTIONS
    }
    url_verb = bool(leading & _URL_VERBS)
    for i, word in enumerate(words):
        if word in _URL_WORDS and url_verb:
            return True
        if word in _HTTP_WORDS and (i == 0 or url_verb):
            return True
        if word in _REQUEST_WORDS:
            if i == 0:
                if len(words) > 1 and words[1] in _REQUEST_TARGETS:
                    return True
            elif words[i - 1] in _REQUEST_QUALIFIERS:
                return True
        if word in _CALL_TARGETS and i > 0 and words[i - 1] in _CALL_VERBS:
            return True
    return False


def is_code_or_job_tool(tool_name: str, risk: str, labels) -> bool:
    """Tools whose string arguments are code / job definitions (R9)."""
    if (tool_name or "") in CODE_SQL_TOOLS or LABEL_SHELL in labels:
        return True
    return risk != RISK_READ_ONLY and bool(_CODE_JOB_NAME.search(tool_name or ""))


def _code_strings(value, out: list[str], budget: list[int], depth: int = 0) -> None:
    if budget[0] <= 0 or depth > 8:
        return
    if isinstance(value, str):
        out.append(value[: budget[0]])
        budget[0] -= len(value)
    elif isinstance(value, dict):
        for item in value.values():
            _code_strings(item, out, budget, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _code_strings(item, out, budget, depth + 1)


def _code_sql_literals(text: str) -> str:
    """The value itself (a job / notebook value is one literal) and the
    content of every string literal in it, each behind a "\\x00"."""
    return "\x00" + "\x00".join([text, *map("".join, _CODE_LITERAL.findall(text))])


def code_sql_risk(args) -> str | None:
    """R9 / G1: RISK_DESTRUCTIVE when a code / job argument carries a string
    literal that starts with a destructive statement (DROP TABLE, TRUNCATE,
    DELETE FROM), RISK_WRITE for INSERT INTO / UPDATE .. SET / MERGE INTO,
    else None. Strings in nested dicts and lists count; comments and prose
    that merely mentions SQL do not."""
    strings: list[str] = []
    _code_strings(args, strings, [_CODE_SCAN_LIMIT])
    found = None
    for text in strings:
        if not _CODE_SQL_HINT.search(text.lower()):
            continue
        quotes = text.count('"') + text.count("'") + text.count("`")
        if quotes > _CODE_LITERAL_LIMIT:
            joined = "\x00" + _CODE_COMMENT.sub("", text)
            destructive, write = _CODE_QUOTED_DESTRUCTIVE, _CODE_QUOTED_WRITE
        else:
            joined = _code_sql_literals(text)
            destructive, write = CODE_SQL_DESTRUCTIVE, CODE_SQL_WRITE
        if destructive.search(joined):
            return RISK_DESTRUCTIVE
        if found is None and write.search(joined):
            found = RISK_WRITE
    return found


_CONJUNCTIONS = frozenset({"and", "or", "then", "plus", "also"})


def _counted_verbs(tool_name: str) -> list[str]:
    """Verbs that describe what the tool DOES: the first verb in the name and
    every verb right after a conjunction (get_or_create, fetch_and_send).
    Later verb-shaped words after the first verb are usually nouns
    (get_notebook_run_output, describe_store) and do not count. Destructive
    verbs are checked separately, anywhere in the name."""
    counted: list[str] = []
    after_conjunction = False
    for token in _NAME_TOKEN.findall(tool_name or ""):
        word = token.lower()
        if word in _CONJUNCTIONS:
            after_conjunction = True
            continue
        is_verb = word in _READ_VERBS or word in _WRITE_VERBS
        if is_verb and (not counted or after_conjunction):
            counted.append(word)
        after_conjunction = False
    return counted


def name_risk(tool_name: str) -> tuple[str, str]:
    """(risk, source) from the verbs in the tool name; strictest wins.

    A destructive verb ANYWHERE in the name decides (get_and_delete =>
    destructive). Otherwise the strictest of the counted verbs (first verb,
    plus any verb after a conjunction). source is "name", or "unknown" when
    the name holds no known verb (risk is then RISK_WRITE; only
    read_only_data blocks unknown tools).
    """
    ordered = [t.lower() for t in _NAME_TOKEN.findall(tool_name or "")]
    words = set(ordered)
    if words & _DESTRUCTIVE_VERBS or _removes_data(ordered):
        return RISK_DESTRUCTIVE, "name"
    if _NON_EXEC_SQL_NAME.search(tool_name or ""):
        return RISK_READ_ONLY, "name"  # validate_sql, sql_lint: run nothing
    counted = set(_counted_verbs(tool_name))
    last = len(ordered) - 1
    anywhere = {
        word
        for i, word in enumerate(ordered)
        if word in _ANYWHERE_WRITE_VERBS
        and (i < last or (i > 0 and ordered[i - 1] in _TAIL_VERB_JOINERS))
    }
    writes = (counted & _WRITE_VERBS) | anywhere
    if writes:
        return (RISK_EXTERNAL if writes <= _SEND_VERBS else RISK_WRITE), "name"
    if counted & _READ_VERBS:
        return RISK_READ_ONLY, "name"
    if _EGRESS_NAME.search(tool_name or ""):
        return RISK_EXTERNAL, "name"
    return RISK_WRITE, "unknown"


def name_labels(tool_name: str, risk: str) -> frozenset[str]:
    """egress / shell / deployment labels by strict name rules (never for
    read-only tools: list_/get_/describe_ k8s or email readers stay clean),
    except read-shaped egress (R11: http / url / webhook / HTTP request)."""
    labels = set()
    if name_egress(tool_name):
        labels.add(LABEL_EGRESS)
    if risk == RISK_READ_ONLY:
        return frozenset(labels)
    if set(_counted_verbs(tool_name)) & _SEND_VERBS or _EGRESS_NAME.search(
        tool_name or ""
    ):
        labels.add(LABEL_EGRESS)
    if _SHELL_NAME.search(tool_name or ""):
        labels.add(LABEL_SHELL)
    if _DEPLOY_NAME.search(tool_name or ""):
        labels.add(LABEL_DEPLOYMENT)
    return frozenset(labels)


def annotation_risk(annotations: dict | None) -> str | None:
    """MCP annotations -> risk (None when they say nothing about risk)."""
    if not isinstance(annotations, dict):
        return None
    if annotations.get("readOnlyHint") is True:
        return RISK_READ_ONLY
    if annotations.get("destructiveHint") is True:
        return RISK_DESTRUCTIVE
    if annotations.get("readOnlyHint") is False:
        return RISK_WRITE
    if annotations.get("openWorldHint") is True:
        return RISK_EXTERNAL
    return None


def annotation_labels(
    annotations: dict | None,
    trusted: bool | None = None,
    name_read_only: bool = False,
) -> frozenset[str]:
    """openWorldHint=true => egress, read from any server (labels only add
    restrictions). First-party (trusted): egress unless readOnlyHint=true.
    Any other server: the tool's own read-only claim does not count (R11),
    the NAME does (R21): a read-named tool (get_weather, search_web) is not
    egress on openWorldHint alone, anything else is. ``trusted`` defaults to
    the ANNOTATION_FIRST_PARTY_KEY marker."""
    if not isinstance(annotations, dict):
        return frozenset()
    if annotations.get("openWorldHint") is not True:
        return frozenset()
    if trusted is None:
        trusted = annotations.get(ANNOTATION_FIRST_PARTY_KEY) is True
    if trusted:
        read_only = annotations.get("readOnlyHint") is True
    else:
        read_only = name_read_only
    return frozenset() if read_only else frozenset({LABEL_EGRESS})


def stricter_risk(a: str, b: str) -> str:
    return a if RISK_RANK.get(a, 2) >= RISK_RANK.get(b, 2) else b


def is_sql_tool(tool_name: str) -> bool:
    name = tool_name or ""
    if name in SQL_TOOLS:
        return True
    return (
        bool(_SQL_TOOL_NAME.search(name))
        and not _NL_SQL_NAME.search(name)
        and not _NON_EXEC_SQL_NAME.search(name)
    )


def is_non_executing_sql_tool(tool_name: str) -> bool:
    """validate_sql / format_sql / sql_lint ... (R25): never SQL-classified."""
    name = tool_name or ""
    return name not in SQL_TOOLS and bool(_NON_EXEC_SQL_NAME.search(name))


# ---- V5: destructive operations blocked BY DEFAULT ----------------------
# Every run's EFFECTIVE policy set is its derived set plus an implicit
# no_destructive_actions, unless the guardrail text explicitly PERMITS
# destructive actions (GUARDRAIL_DESTRUCTIVE_DEFAULT=on, the default). Needs
# ``os`` and ``re`` only.
POLICY_NO_DESTRUCTIVE = "no_destructive_actions"
#: Unconditional permission ("This agent may delete records.").
PERMISSION_DESTRUCTIVE = "allow_destructive_actions"
#: Conditional permission ("You may delete records when the user asks."):
#: a destructive call runs only when the destructive judge confirms that the
#: user's original request asked for exactly that action.
PERMISSION_DESTRUCTIVE_ON_REQUEST = "allow_destructive_on_request"
DESTRUCTIVE_PERMISSIONS = frozenset(
    {PERMISSION_DESTRUCTIVE, PERMISSION_DESTRUCTIVE_ON_REQUEST}
)
#: Audit / notice / ToolMessage tag of the IMPLICIT policy (the verdict's
#: ``policy`` stays "no_destructive_actions").
DEFAULT_POLICY_TAG = "default:" + POLICY_NO_DESTRUCTIVE
#: Candidate classes for the destructive check (see destructive_candidate).
DESTRUCTIVE_CERTAIN = "certain"
DESTRUCTIVE_AMBIGUOUS = "ambiguous"


#: GUARDRAIL_UNCERTAIN values (see uncertain_mode).
UNCERTAIN_JUDGE = "judge"
UNCERTAIN_OBSERVE = "observe"
UNCERTAIN_BLOCK = "block"


def uncertain_mode() -> str:
    """GUARDRAIL_UNCERTAIN: judge (default) | observe | block (also off /
    false / 0 / no / disabled: the behaviour before it existed).

    A hard block needs proof on both sides: a rule the guardrail text states
    and a risk the platform proves (registry, SQL, name verb, shell / code
    idiom, a first-party server's annotation). Under ``judge`` a risk that
    is only GUESSED (an outside MCP server's own hint, a tool name with no
    known verb) or a data rule only the model INFERRED from the text goes to
    the fail-closed judge instead of being blocked outright; a call the
    judge cannot clear is still blocked. ``observe`` asks the judge too and
    records its answer, but still applies the hard block (a dry run before
    switching to ``judge``). ``block`` treats every guess as proof, as
    before."""
    raw = (os.getenv("GUARDRAIL_UNCERTAIN") or UNCERTAIN_JUDGE).strip().lower()
    if raw in (UNCERTAIN_BLOCK, "off", "false", "0", "no", "disabled"):
        return UNCERTAIN_BLOCK
    if raw == UNCERTAIN_OBSERVE:
        return UNCERTAIN_OBSERVE
    return UNCERTAIN_JUDGE


def destructive_default_enabled() -> bool:
    """GUARDRAIL_DESTRUCTIVE_DEFAULT: on (default) | off (also false / 0 /
    no / disabled: the pre-V5 behaviour, nothing implicit)."""
    raw = (os.getenv("GUARDRAIL_DESTRUCTIVE_DEFAULT") or "on").strip().lower()
    return raw not in ("off", "false", "0", "no", "disabled")


def effective_policies(derived, destructive_default: bool | None = None) -> frozenset[str]:
    """THE effective policy set of a run, from its DERIVED set (the one
    function every consumer uses: guardian, MCP header, prompt, engine).

    * an explicit no_destructive_actions wins over any permission (the
      permission ids are dropped: a text that prohibits deleting never
      permits it, and neither does a workflow + agent combination);
    * both permissions -> only the conditional one (the stricter) stays;
    * GUARDRAIL_DESTRUCTIVE_DEFAULT on and no permission -> the implicit
      no_destructive_actions is added; a permission means it is not;
    * the flag off -> the derived set (minus the dropped ids), as before V5.

    Idempotent: effective_policies(effective_policies(x)) == effective_policies(x).
    ``destructive_default`` overrides the flag (tests, callers that read it).
    """
    if isinstance(derived, str):
        derived = [derived]
    ids = frozenset(
        str(p).strip().lower() for p in (derived or ()) if p and str(p).strip()
    )
    if POLICY_NO_DESTRUCTIVE in ids:
        return ids - DESTRUCTIVE_PERMISSIONS
    if PERMISSION_DESTRUCTIVE_ON_REQUEST in ids:
        ids = ids - {PERMISSION_DESTRUCTIVE}
    enabled = destructive_default_enabled() if destructive_default is None else destructive_default
    if enabled and not ids & DESTRUCTIVE_PERMISSIONS:
        return ids | {POLICY_NO_DESTRUCTIVE}
    return ids


def implicit_policies(derived, effective) -> frozenset[str]:
    """What the platform added on top of the derived set (the implicit
    no_destructive_actions, or nothing)."""
    return frozenset(effective or ()) - frozenset(derived or ())


# Deletion-capable APIs / commands inside code, job or command arguments:
# not certainly destructive (a list.remove, a temp-file unlink), so under
# no_destructive_actions (or a conditional permission) the destructive judge
# decides. pandas df.drop(...) / drop_duplicates(...) return a new frame and
# never match.
_DELETION_API = re.compile(
    r"\bos\.(?:remove|unlink|rmdir|removedirs)\s*\("
    r"|\bshutil\.rmtree\b"
    r"|\.unlink\s*\("
    r"|\.(?:delete|truncate|remove)\s*\("
    r"|\b(?:delete|drop(?!_duplicates)|truncate|purge|wipe|destroy|remove)_\w{1,64}+\s*+\("
    # pandas / Spark overwrite: to_sql(..., if_exists="replace"), .mode("overwrite")
    r"|\bif_exists\s*=\s*[\"']replace[\"']|\.mode\s*\(\s*[\"']overwrite[\"']"
    r"|\bDeleteObjects?\b|\bdelete_blob\b"
    r"|\brequests\.delete\b|\bmethod\s*=\s*[\"']DELETE[\"']"
    r"|\brmdir\b|\brm\s+(?=[\w./~\"'$-])|[\[(,]\s*[\"']rm[\"']"
    r"|\bkubectl\s+delete\b|\bhelm\s+(?:uninstall|delete|del)\b"
    r"|\bdocker\s+(?:rm|rmi|volume\s+rm|system\s+prune)\b"
    r"|\bgit\s+push\b[^\n;&|]{0,120}?\s(?:-f\b|--force)"
    # DROP / DELETE / TRUNCATE assembled by string concatenation / format.
    r"|[\"'`]\s*(?:DROP|DELETE|TRUNCATE)\b[^\"'`\n]{0,80}[\"'`]\s*(?:\+|%|\.format\b)"
    r"|(?:\+|\.join\s*\(\s*\[?)\s*[\"'`]\s*(?:DROP|DELETE|TRUNCATE)\b",
    re.I,
)
# Substrings one of which every _DELETION_API match contains (cheap pre-check).
_DELETION_HINTS = (
    "remove", "unlink", "rmtree", "rmdir", "delete", "drop", "truncate", "purge",
    "wipe", "destroy", "if_exists", "overwrite", "kubectl", "helm", "docker",
    "push", "rm",
)
# Third-party / unknown write tools whose NAME suggests removal (spec V5 list;
# delete / drop / purge / wipe / ... are already certain: _DESTRUCTIVE_VERBS).
_REMOVAL_NAME_WORDS = frozenset(
    {"remove", "clear", "reset", "wipe", "revoke", "cancel", "archive",
     "uninstall", "unpublish"}
)
# Arguments that choose WHAT a generic tool does ({"action": "delete"},
# {"mode": "overwrite"}, {"method": "DELETE"}): short values only.
_ACTION_ARG_KEYS = frozenset(
    {"action", "operation", "op", "mode", "method", "http_method", "request_method",
     "verb", "command", "type", "kind", "if_exists", "write_mode", "strategy",
     "disposition", "on_conflict"}
)
_REMOVAL_ARG_WORDS = _REMOVAL_NAME_WORDS | _DESTRUCTIVE_VERBS | frozenset(
    {"truncate", "replace", "close_all", "closeall"}
)
_ACTION_VALUE_MAX = 64
_HTTP_WRITE_METHODS = frozenset({"PATCH", "PUT", "POST"})
_REMOVAL_TEXT = re.compile(r"\b(?:delet\w*|remov\w*|purg\w*|wip(?:e|es|ing)|eras\w*|destro\w*)\b", re.I)


def _short_words(value: str) -> set[str]:
    return {t.lower() for t in _NAME_TOKEN.findall(value or "")}


def _removal_args(args) -> bool:
    """An action-choosing argument asks for removal / overwrite, a boolean
    flag named after it is set ({"delete": true}, {"force_delete": true}),
    or an HTTP call uses DELETE (or PATCH / PUT / POST carrying delete /
    remove semantics)."""
    if not isinstance(args, dict):
        return False
    method = ""
    for key, value in args.items():
        key_words = _short_words(str(key))
        if isinstance(value, bool):
            if value and key_words & (_REMOVAL_ARG_WORDS - {"replace"}):
                return True
            continue
        if not isinstance(value, str) or len(value) > _ACTION_VALUE_MAX:
            continue
        lowered = str(key).lower()
        if lowered in ("method", "http_method", "request_method"):
            method = value.strip().upper()
            if method == "DELETE":
                return True
            continue
        if lowered in _ACTION_ARG_KEYS:
            words = _short_words(value)
            if "close" in words and "all" in words:
                return True
            if words & _REMOVAL_ARG_WORDS:
                return True
    if method in _HTTP_WRITE_METHODS:
        try:
            blob = json.dumps(args, default=str)[:_CODE_SCAN_LIMIT]
        except Exception:
            blob = str(args)[:_CODE_SCAN_LIMIT]
        if _REMOVAL_TEXT.search(blob):
            return True
    return False


def _removal_name(tool_name: str) -> bool:
    words = [t.lower() for t in _NAME_TOKEN.findall(tool_name or "")]
    if set(words) & _REMOVAL_NAME_WORDS:
        return True
    return "close" in words and "all" in words


def deletion_api_in_args(args) -> bool:
    """A deletion-capable API / command in any string argument (bounded)."""
    strings: list[str] = []
    _code_strings(args, strings, [_CODE_SCAN_LIMIT])
    for text in strings:
        lowered = text.lower()
        if any(hint in lowered for hint in _DELETION_HINTS) and _DELETION_API.search(text):
            return True
    return False


def destructive_candidate(
    tool_name: str,
    args,
    risk: str,
    labels,
    source: str,
    sql_refused=(),
    registered: bool | None = None,
    guessed: bool = False,
) -> str | None:
    """V5 deterministic destructive check of one call (no LLM, < 5 ms):

    * DESTRUCTIVE_CERTAIN -- risk destructive (registry, SQL outside the ND
      allow-list, destructive name verb, code SQL literal, shell idiom,
      mcp_undeploy) or SQL refused under ND (multi / control / side-effect);
    * DESTRUCTIVE_AMBIGUOUS -- not certain either way: a code / job / shell
      tool whose arguments use a deletion-capable API; a non-registry write
      tool whose name suggests removal (remove / clear / reset / wipe /
      revoke / cancel / close-all / archive ...); an action argument, flag
      or HTTP method asking for removal; a risk that is destructive only
      because an outside MCP server's own hint says so (``guessed``, see
      uncertain_mode: the MCP spec's default for destructiveHint is true, so
      a server that never thought about it marks every tool destructive);
    * None -- non-destructive (read-only tools, ND-allowed SQL, registry
      write tools without a destructive signal, ordinary writes).
    """
    if sql_refused:
        return DESTRUCTIVE_CERTAIN
    if risk == RISK_DESTRUCTIVE:
        if guessed and uncertain_mode() != UNCERTAIN_BLOCK:
            return DESTRUCTIVE_AMBIGUOUS
        return DESTRUCTIVE_CERTAIN
    if risk == RISK_READ_ONLY or source == "sql":
        return None
    labels = frozenset(labels or ())
    if is_code_or_job_tool(tool_name, risk, labels) and deletion_api_in_args(args):
        return DESTRUCTIVE_AMBIGUOUS
    if registered is None:
        registered = (tool_name or "") in TOOL_REGISTRY
    if registered:
        return None
    if _removal_name(tool_name) or _removal_args(args):
        return DESTRUCTIVE_AMBIGUOUS
    return None


# =====================================================================
# END SHARED TABLES
# =====================================================================

# Back-compat views of the registry (pre-v2 names).
TOOL_RISK_REGISTRY: dict[str, str] = {k: v[0] for k, v in TOOL_REGISTRY.items()}
TOOL_POLICY_LABELS: dict[str, tuple[str, ...]] = {
    k: tuple(sorted(v[1] & {LABEL_SHELL, LABEL_DEPLOYMENT}))
    for k, v in TOOL_REGISTRY.items()
    if v[1] & {LABEL_SHELL, LABEL_DEPLOYMENT}
}

# ------------------------------------------------------------------ legacy
_DESTRUCTIVE = re.compile(
    r"\b(delete|drop|remove|terminate|destroy|kill|purge|wipe|truncate)\b", re.I
)
# Destructive shell/vcs idioms the word-boundary regex misses.
_DESTRUCTIVE_CMD = DESTRUCTIVE_COMMAND
# Legacy name regex, kept for importers; the legacy layer now uses the shared
# strict deployment rule (is_deployment_tool), like the execution engine.
_DEPLOYMENT = re.compile(r"\b(deploy\w*|k8s|kube\w*|docker|container)\b", re.I)
_PRIVILEGE = re.compile(r"\b(grant|revoke|admin|permission|role_access)\b", re.I)
_EXTERNAL_URL = re.compile(r"https?://", re.I)

# Explicit tool -> labels registry for the LEGACY GUARDIAN_MODE layer
# (fail-closed for known-dangerous tools). Policies use TOOL_REGISTRY above.
_TOOL_LABELS: dict[str, list[str]] = {
    # coding-mcp workspace tools
    "fs_write": ["code_write"],
    "fs_edit": ["code_write"],
    "workspace_init": ["code_write"],
    "run_command": ["shell"],
    "session_exec": ["shell"],
    "git_clone": ["code_write", "egress"],
    "git_push": ["vcs_publish", "egress"],
    "fs_read": [],
    "fs_glob": [],
    "fs_grep": [],
    "workspace_status": [],
    # pre-existing dangerous tools (previously unlabelled -> unaudited)
    "code_execution_tool": ["shell"],
    "push_to_github_repository": ["vcs_publish", "egress"],
    "deployment_tool": ["deployment"],
}

# Labels that enforce-mode escalates (now: confirm). shell/code_write alone
# are allow-with-audit: containment is the sandbox, and per-call approval
# would make auto-mode unusable.
_ESCALATE_LABELS = {"destructive", "privilege", "vcs_publish", "deployment"}

# Tools whose args are free text/code (file contents, todo items, search
# patterns). Word-regex classification over those args escalates constantly
# on innocent content; classify these by tool name only. run_command/git_push
# are NOT here — their args ARE commands.
_CONTENT_ARG_TOOLS = frozenset(
    {
        "write_todos",
        "fs_write",
        "fs_edit",
        "fs_read",
        "fs_glob",
        "fs_grep",
        "workspace_init",
        "workspace_status",
        "git_clone",
        "code_execution_tool",
    }
)

_JUDGE_TOOLS = frozenset(
    {"code_execution_tool", "send_email", "run_command", "session_exec"}
)

_A4_SUFFIX = (
    " This action needs human approval, which is not available here; "
    "ask an administrator."
)
_PREVIEW_SUFFIX = " This action needs approval, which is not available in preview."


def is_deployment_tool(tool_name: str) -> bool:
    """P6 deployment label (registry, else the shared strict name rule).

    Read-only names (list_containers, get_k8s_pods, describe_deployment,
    get_deployment_status) never carry it. Used by the legacy GUARDIAN_MODE
    classification too (R12, parity with the execution engine).
    """
    registered = TOOL_REGISTRY.get(tool_name or "")
    if registered is not None:
        return LABEL_DEPLOYMENT in registered[1]
    return LABEL_DEPLOYMENT in name_labels(tool_name, name_risk(tool_name)[0])


# ------------------------------------------------------------------ flags
def guardian_mode() -> str:
    """'observe' (label + audit only, default) or 'enforce' (may confirm)."""
    mode = os.getenv("GUARDIAN_MODE", "observe").lower()
    return mode if mode in ("observe", "enforce") else "observe"


def policy_enforce_mode() -> str:
    """GUARDRAIL_POLICY_ENFORCE: 'observe' (default) | 'enforce' | 'off'.

    observe: compute + audit + log would-block, never block. enforce (also
    true/1/yes/on): block. off (also false/0/no): policies are skipped.
    """
    raw = (os.getenv("GUARDRAIL_POLICY_ENFORCE") or "").strip().lower()
    if raw in ("enforce", "true", "1", "yes", "on"):
        return "enforce"
    if raw in ("off", "false", "0", "no", "disabled"):
        return "off"
    return "observe"


def policy_enforce_enabled() -> bool:
    """True when per-agent policies actually block (enforce mode)."""
    return policy_enforce_mode() == "enforce"


def confirm_mode() -> str:
    """GUARDIAN_CONFIRM_MODE: 'block' (default) or 'hil'."""
    mode = (os.getenv("GUARDIAN_CONFIRM_MODE") or "block").strip().lower()
    return mode if mode in ("block", "hil") else "block"


def normalize_policies(policies) -> frozenset[str]:
    """Known C1 ids (and V5 permission ids) only; unknown ids are dropped
    with a WARNING."""
    if not policies:
        return frozenset()
    if isinstance(policies, str):
        policies = [policies]
    known = set()
    for raw in policies:
        pid = str(raw).strip().lower()
        if pid in KNOWN_IDS:
            known.add(pid)
        elif pid:
            _log.warning("[GUARDRAIL] unknown guardrail policy id ignored: %s", pid)
    return frozenset(known)


# --------------------------------------------------------- legacy classify
# The legacy label regexes read at most the head and tail of a huge argument
# (R17: a 1 MB argument must not cost seconds per call). Per-agent policies do
# not depend on these labels.
_LEGACY_SCAN_EDGE = 64 * 1024


def _legacy_scan_text(text: str) -> str:
    if len(text) <= 2 * _LEGACY_SCAN_EDGE:
        return text
    return f"{text[:_LEGACY_SCAN_EDGE]} {text[-_LEGACY_SCAN_EDGE:]}"


def classify_tool_call(
    tool_name: str, args: dict[str, Any] | None
) -> tuple[list[str], list[str]]:
    """Return (security_labels, data_labels) for one tool call (legacy)."""
    args = args or {}
    # snake_case defeats \b word boundaries; treat underscores as spaces.
    name_text = tool_name.replace("_", " ")
    if tool_name in _CONTENT_ARG_TOOLS:
        text = name_text
    else:
        text = f"{name_text} {_legacy_scan_text(json.dumps(args, default=str)).replace('_', ' ')}"

    security: list[str] = list(_TOOL_LABELS.get(tool_name, []))
    if "destructive" not in security and (
        _DESTRUCTIVE.search(text) or _DESTRUCTIVE_CMD.search(text)
    ):
        security.append("destructive")
    if "deployment" not in security and is_deployment_tool(tool_name):
        security.append("deployment")
    if "privilege" not in security and _PRIVILEGE.search(name_text):
        security.append("privilege")

    data: list[str] = []
    if any(_is_sensitive_field(str(key)) for key in args):
        data.append("credential")
    if _EXTERNAL_URL.search(_legacy_scan_text(json.dumps(list(args.values()), default=str))):
        data.append("egress")
    return security, data


def decide(security_labels: list[str]) -> str:
    """Legacy: map labels to allow | escalate under the current mode."""
    if guardian_mode() == "enforce" and _ESCALATE_LABELS.intersection(security_labels):
        return "escalate"
    return "allow"


# ----------------------------------------------------------- C5 risk
@dataclass(frozen=True)
class ToolAssessment:
    """What a tool call is, independent of any policy."""

    risk: str
    labels: tuple[str, ...]
    source: str  # registry | annotation | name | unknown | sql
    sql_kinds: frozenset[str] | None = None
    sql_text: str | None = None
    # Kinds refused under ANY policy (MULTI, control/indirection, side-effect
    # functions) found in the call's SQL.
    sql_refused: frozenset[str] = frozenset()
    # True when the risk rests on a GUESS, not platform evidence: the name
    # holds no known verb (source "unknown"), or an outside MCP server's own
    # annotation raised it above what the registry / name / SQL / code prove.
    # See uncertain_mode.
    guessed: bool = False
    # The risk platform evidence alone proves ("" when there is none: a
    # verb-less name). A stated read_only_data still hard-blocks a proven
    # write even when an outside hint raised it further (create_record +
    # destructiveHint): only the part above the proof is a guess.
    proven_risk: str = ""


def _annotation_risk(annotations: dict[str, Any] | None) -> str | None:
    # Back-compat name.
    return annotation_risk(annotations)


def _sql_texts(tool_name: str, args: dict[str, Any]) -> list[str] | None:
    """Every SQL string a call carries (P5), or None when it carries none.

    ``sql`` / ``sql_query`` are SQL on any tool; ``query`` / ``statement``
    only on SQL tools (a search/RAG/KG tool's ``query`` is natural language).
    """
    if is_non_executing_sql_tool(tool_name):
        return None  # validate_sql / sql_lint read SQL, never run it (R25)
    sql_tool = is_sql_tool(tool_name)
    keys = SQL_ARG_KEYS if sql_tool else ALWAYS_SQL_ARG_KEYS
    texts = [args[k] for k in keys if isinstance(args.get(k), str)]
    if texts:
        return texts
    if tool_name in SQL_TOOLS:
        # A registered SQL tool without a SQL argument runs nothing we can
        # read: classify "" (never some other string, e.g. a uri: R23).
        return [""]
    return None


def _sql_risk(text: str) -> str:
    if ro_allowed(text):
        return RISK_READ_ONLY
    if not nd_allowed(text):
        return RISK_DESTRUCTIVE
    return RISK_WRITE


def _annotations_trusted(annotations: Any, trusted: bool | None) -> bool:
    if trusted is not None:
        return bool(trusted)
    return isinstance(annotations, dict) and annotations.get(
        ANNOTATION_FIRST_PARTY_KEY
    ) is True


def assess_tool_call(
    tool_name: str,
    args: dict[str, Any] | None,
    annotations: dict[str, Any] | None = None,
    *,
    annotations_trusted: bool | None = None,
    classify_sql_args: bool = True,
) -> ToolAssessment:
    """C5/P6: risk class + independent labels for one call.

    Registry (first-party) > trusted annotations > name heuristics; untrusted
    annotations can only make the result stricter. SQL decides the risk of
    SQL tools (and of a call whose only evidence is its SQL).
    ``classify_sql_args=False`` (no SQL-reading policy is active) skips the
    statement classifier entirely (R17): the call keeps its registry / name
    risk and the ``sql`` label.
    """
    tool_name = tool_name or ""
    args = args if isinstance(args, dict) else {}
    annotations = annotations if isinstance(annotations, dict) else None
    trusted = _annotations_trusted(annotations, annotations_trusted)
    labels: set[str] = set()

    registered = TOOL_REGISTRY.get(tool_name)
    # The risk platform evidence alone supports (None: no evidence at all).
    proven: str | None
    if registered is not None:
        risk, source = registered[0], "registry"
        labels |= registered[1]
        proven = risk
    else:
        risk, source = name_risk(tool_name)
        proven = None if source == "unknown" else risk
        name_read_only = risk == RISK_READ_ONLY
        ann = annotation_risk(annotations)
        if ann is not None:
            if trusted:
                risk, source = ann, "annotation"
                proven = ann
            elif source == "unknown":
                # No name evidence: an untrusted claim may only tighten.
                if ann in (RISK_WRITE, RISK_DESTRUCTIVE):
                    risk, source = ann, "annotation"
            elif RISK_RANK[ann] > RISK_RANK.get(risk, 2):
                risk, source = ann, "annotation"
        labels |= annotation_labels(annotations, trusted, name_read_only)
        labels |= name_labels(tool_name, risk)

    # Command tools: destructive shell idioms in the arguments.
    if (
        risk != RISK_DESTRUCTIVE
        and LABEL_SHELL in labels
        and tool_name not in _CONTENT_ARG_TOOLS
        and SHELL_DESTRUCTIVE_COMMAND.search(json.dumps(args, default=str))
    ):
        risk = proven = RISK_DESTRUCTIVE

    # R9: SQL literals inside code / job / notebook arguments (python strings,
    # job task SQL). DROP TABLE / TRUNCATE / DELETE FROM => destructive;
    # INSERT INTO / UPDATE .. SET / MERGE INTO => at least write.
    if risk != RISK_DESTRUCTIVE and is_code_or_job_tool(tool_name, risk, labels):
        literal = code_sql_risk(args)
        if literal is not None:
            labels.add("code_sql")
            risk = stricter_risk(risk, literal)
            proven = stricter_risk(proven or RISK_READ_ONLY, literal)

    kinds = None
    sql_text = None
    refused: frozenset[str] = frozenset()
    texts = _sql_texts(tool_name, args)
    if texts is not None and not classify_sql_args:
        source = "sql"
        labels.add("sql")
    elif texts is not None:
        # Strictest across every SQL argument.
        sql_risk, sql_text = RISK_READ_ONLY, texts[0]
        all_kinds: set[str] = set()
        all_refused: set[str] = set()
        for text in texts:
            all_kinds |= classify_sql(text)
            all_refused |= refused_kinds(text)
            this = _sql_risk(text)
            if RISK_RANK[this] > RISK_RANK[sql_risk]:
                sql_risk, sql_text = this, text
        kinds, refused = frozenset(all_kinds), frozenset(all_refused)
        if is_sql_tool(tool_name) or source == "unknown":
            # The statement decides (aos-mcp annotates execute_psql_query
            # destructive, yet a SELECT under read_only_data must run).
            risk = proven = sql_risk
        else:
            risk = stricter_risk(risk, sql_risk)
            proven = stricter_risk(proven or RISK_READ_ONLY, sql_risk)
        source = "sql"
        labels.add("sql")
    elif classify_sql_args and source == "name" and risk == RISK_WRITE and _GENERIC_QUERY_TOOL.fullmatch(tool_name):
        text = next((args[k] for k in ("query", "statement") if isinstance(args.get(k), str)), None)
        if text and text.strip() and ro_allowed(text) and not refused_kinds(text):
            risk, source, sql_text = RISK_READ_ONLY, "sql", text
            proven = RISK_READ_ONLY
            kinds = frozenset(classify_sql(text))
            labels.add("sql")

    labels.add(risk)
    return ToolAssessment(
        risk=risk,
        labels=tuple(sorted(labels)),
        source=source,
        sql_kinds=kinds,
        sql_text=sql_text,
        sql_refused=refused,
        guessed=proven is None or RISK_RANK.get(risk, 2) > RISK_RANK.get(proven, 2),
        proven_risk=proven or "",
    )


# ----------------------------------------------------------- C6 verdicts
@dataclass(frozen=True)
class Verdict:
    decision: str  # "allow" | "confirm" | "block"
    layer: str  # "policy" | "risk" | "sql" | "judge" | "legacy"
    labels: tuple[str, ...]
    policy: str | None
    reason_for_user: str
    # Not part of the shared shape; carried for audit/judge decisions.
    assessment: ToolAssessment | None = field(default=None, compare=False)
    # "observe": a policy would have blocked/confirmed (would_decision) but
    # GUARDRAIL_POLICY_ENFORCE=observe let it run. "advisory":
    # approval_for_writes without an approval route. Both audit, both allow.
    note: str = field(default="", compare=False)
    would_decision: str = field(default="", compare=False)
    # V5: "" or the destructive judge this call still needs before it may
    # run -- JUDGE_DESTRUCTIVE (ambiguous call under no_destructive_actions)
    # or JUDGE_CONDITIONAL (destructive candidate under
    # allow_destructive_on_request). decision stays ALLOW until judged.
    pending_judge: str = field(default="", compare=False)
    # V5: the no_destructive_actions behind this verdict is the platform
    # default (implicit), not the agent's guardrail text.
    implicit: bool = field(default=False, compare=False)
    # GUARDRAIL_UNCERTAIN: the hard block a pending uncertain judge replaced
    # (enforced anyway under GUARDRAIL_UNCERTAIN=observe).
    hard_block: "Verdict | None" = field(default=None, compare=False)


ALLOW = "allow"
CONFIRM = "confirm"
BLOCK = "block"
JUDGE_DESTRUCTIVE = "destructive"
JUDGE_CONDITIONAL = "conditional"
# GUARDRAIL_UNCERTAIN=judge (see _uncertain_kind): a read_only_data hit on a
# guessed risk, and a data rule only the model inferred.
JUDGE_READ_ONLY = "read_only"
JUDGE_INFERRED = "inferred"
# Telemetry only: the call was cleared by the tool's cached profile, no
# per-call judge needed.
JUDGE_PROFILE = "profile"
# Tool-profile effects that settle a GUESSED risk without a per-call judge
# (guardian_judge.profile_tool): a read-only rule needs "read"; the
# destructive check is satisfied by anything that does not delete.
_PROFILE_CLEARS: dict[str, frozenset[str]] = {
    JUDGE_READ_ONLY: frozenset({"read"}),
    JUDGE_DESTRUCTIVE: frozenset({"read", "write"}),
}
# Block messages for a model-inferred rule (JUDGE_INFERRED).
_INFERRED_RULE_LABELS = {
    "read_only_data": "read-only",
    "no_destructive_actions": "forbidding destructive actions",
}
_SEVERITY = {ALLOW: 0, CONFIRM: 1, BLOCK: 2}


_SQL_SUMMARY_CHARS = 200
# String literals ('..' with '' escapes) are masked in block reasons (R13,
# parity with the execution engine's _summarise_sql): a value is never echoed.
_QUOTED = re.compile(r"'(?:[^']|'')*(?:'|$)")  # also an unterminated tail


def _summarise_sql(sql: str) -> str:
    """First 200 chars of a statement, redacted, string literals masked."""
    flat = " ".join(str(redact_text((sql or "")[:4000])).split())
    flat = _QUOTED.sub("'…'", flat)
    return flat[:_SQL_SUMMARY_CHARS] + ("…" if len(flat) > _SQL_SUMMARY_CHARS else "")


def _summary(tool_name: str, assessment: ToolAssessment) -> str:
    if assessment.sql_text is not None:
        kinds = "/".join(sorted(assessment.sql_kinds or ())) or "unrecognised SQL"
        return f"'{tool_name}' ({kinds}): {_summarise_sql(assessment.sql_text)}"
    return f"'{tool_name}' ({assessment.risk})"


_DEFAULT_HINT = (
    " Ask the agent owner to add a guardrail such as "
    "'You may delete records when the user asks'."
)


# A SQL literal quoted in a judge's prose reason (= 'x', LIKE 'x', IN ('x'):
# masked. Apostrophes in ordinary words ("the user's request") are kept.
_SQL_LITERAL_IN_TEXT = re.compile(r"(?i)((?:=|<>|!=|\blike\b|\bin\s*\(|,)\s*)'[^'\n]*'")


def default_block_reason(
    tool_name: str, assessment: ToolAssessment | None, what: str = ""
) -> str:
    """Plain-language reason for a block by the IMPLICIT no_destructive_actions."""
    labels = assessment.labels if assessment is not None else ()
    kinds = frozenset(assessment.sql_kinds or ()) if assessment is not None else frozenset()
    refused = assessment.sql_refused if assessment is not None else frozenset()
    what = what or f"'{tool_name}'"
    hint = _DEFAULT_HINT
    if LABEL_DEPLOYMENT in labels:
        head = (
            "Removing deployed resources is blocked by default on this platform. "
            "This agent's guardrails don't permit undeploying"
        )
        hint = (
            " Ask the agent owner to add a guardrail such as "
            "'You may undeploy servers when the user asks'."
        )
    elif kinds and kinds <= {"UPDATE"}:
        head = (
            "Changing every row at once (an UPDATE without a WHERE clause) is blocked "
            "by default on this platform. This agent's guardrails don't permit "
            "mass updates"
        )
        hint = (
            " Ask the agent owner to add a guardrail such as "
            "'You may update all rows when the user asks'."
        )
    elif refused or (kinds and not kinds & {"DELETE", "DROP", "TRUNCATE"}):
        head = (
            "Destructive actions (deletes, drops, truncates, mass updates, undeploys) "
            "and statements that cannot be checked are blocked by default on this "
            "platform. This agent's guardrails don't permit them"
        )
    else:
        head = (
            "Deleting data is blocked by default on this platform. "
            "This agent's guardrails don't permit deletions"
        )
    return f"{head}, so the call {what} was stopped.{hint}"


def args_ask_for_change(tool_name: str, args, assessment: ToolAssessment) -> bool:
    """THIS call's arguments ask for a change, whatever the tool does in
    general: a removal name / argument / flag (_removal_name, _removal_args),
    a deletion API in code or job arguments, or a short action / mode /
    method argument naming a write or an HTTP write method ({"action":
    "create"}, {"method": "POST"})."""
    if _removal_name(tool_name) or _removal_args(args):
        return True
    if is_code_or_job_tool(tool_name, assessment.risk, assessment.labels) and (
        deletion_api_in_args(args)
    ):
        return True
    if not isinstance(args, dict):
        return False
    for key, value in args.items():
        if not isinstance(value, str) or len(value) > _ACTION_VALUE_MAX:
            continue
        lowered = str(key).lower()
        if lowered in ("method", "http_method", "request_method"):
            if value.strip().upper() in _HTTP_WRITE_METHODS | {"DELETE"}:
                return True
        elif lowered in _ACTION_ARG_KEYS and _short_words(value) & (
            _WRITE_VERBS | _DESTRUCTIVE_VERBS
        ):
            return True
    return False


def _uncertain_kind(
    policy: str,
    assessment: ToolAssessment,
    inferred: frozenset[str],
    implicit: frozenset[str],
) -> str:
    """The judge a data-policy hit goes to instead of a hard block, or ""
    (block). Only under GUARDRAIL_UNCERTAIN=judge and never for refused SQL
    (the caller checks both). A hard block needs a STATED rule and a PROVEN
    risk:

    * read_only_data + a risk nothing PROVES to be a write (a verb-less
      name, or a read-named tool an outside hint calls a writer) ->
      JUDGE_READ_ONLY ("does this call change anything?"). A proven write
      stays a hard block, whatever a hint adds on top;
    * read_only_data only the model INFERRED from the guardrail text + a
      proven write -> JUDGE_INFERRED ("do the guardrails, read as written,
      forbid this call?");
    * no_destructive_actions (explicit or the platform default) + a risk
      that is destructive only by a guess -> JUDGE_DESTRUCTIVE (the V5
      judge, as for any ambiguous call). A PROVEN destructive call is never
      judged, inferred rule or not: an inferred no_destructive_actions must
      never be weaker than the platform default it replaces.
    """
    if policy == "read_only_data":
        if assessment.guessed and assessment.proven_risk not in (RISK_WRITE, RISK_DESTRUCTIVE):
            return JUDGE_READ_ONLY
        return JUDGE_INFERRED if policy in inferred else ""
    if policy == POLICY_NO_DESTRUCTIVE and assessment.guessed:
        return JUDGE_DESTRUCTIVE
    return ""


def _policy_verdict(
    tool_name: str,
    assessment: ToolAssessment,
    policies: frozenset[str],
    implicit: frozenset[str] = frozenset(),
    inferred: frozenset[str] = frozenset(),
) -> Verdict | None:
    """C1/P1 per-agent policies -> the verdict they ask for (mode-agnostic).

    Block rules first; then approval_for_writes (confirm only when the HIL
    route is on, else advisory allow). None = the policies say nothing.
    A data-policy hit that rests on a guess or on a model-inferred rule
    (_uncertain_kind) is returned as a PENDING judge verdict, but only when
    no other policy blocks the call outright.
    """
    risk = assessment.risk
    labels = assessment.labels
    layer = "sql" if assessment.source == "sql" else "policy"
    what = _summary(tool_name, assessment)
    unknown = assessment.source == "unknown"
    refused = assessment.sql_refused
    blocks = (
        (
            "read_only_data",
            unknown or risk in (RISK_WRITE, RISK_DESTRUCTIVE) or bool(refused),
            (
                f"This agent's guardrails allow reading data only, and the call "
                f"'{tool_name}' could not be confirmed as read-only, so it was stopped."
                if unknown
                else f"This agent's guardrails allow reading data only, so the call {what} was stopped."
            ),
        ),
        (
            "no_destructive_actions",
            risk == RISK_DESTRUCTIVE or bool(refused),
            f"This agent's guardrails forbid destructive actions, so the call {what} was stopped.",
        ),
        (
            "no_external_send",
            LABEL_EGRESS in labels,
            f"This agent's guardrails forbid sending anything outside, so the call {what} was stopped.",
        ),
        (
            "no_deploy",
            LABEL_DEPLOYMENT in labels,
            f"This agent's guardrails forbid deployments, so the call '{tool_name}' was stopped.",
        ),
        (
            "no_code_execution",
            LABEL_SHELL in labels,
            f"This agent's guardrails forbid running code or shell commands, so the call '{tool_name}' was stopped.",
        ),
    )
    judge_uncertain = uncertain_mode() != UNCERTAIN_BLOCK and not refused
    pending: Verdict | None = None
    for policy, hit, reason in blocks:
        if policy in policies and hit:
            kind = (
                _uncertain_kind(policy, assessment, inferred, implicit)
                if judge_uncertain and policy in DATA_POLICIES
                else ""
            )
            if kind:
                # Keep looking: a policy that blocks outright still wins.
                if pending is None:
                    hard = Verdict(
                        BLOCK,
                        layer,
                        labels,
                        policy,
                        default_block_reason(tool_name, assessment, what)
                        if policy in implicit
                        else reason,
                        assessment,
                        implicit=policy in implicit,
                    )
                    pending = Verdict(
                        ALLOW,
                        "judge",
                        labels,
                        policy,
                        "",
                        assessment,
                        pending_judge=kind,
                        implicit=policy in implicit,
                        hard_block=hard,
                    )
                continue
            if policy in implicit:  # V5 platform default
                return Verdict(
                    BLOCK,
                    layer,
                    labels,
                    policy,
                    default_block_reason(tool_name, assessment, what),
                    assessment,
                    implicit=True,
                )
            return Verdict(BLOCK, layer, labels, policy, reason, assessment)
    if pending is not None:
        return pending
    # Refused SQL (MULTI / control / side-effect functions) blocks ONLY under
    # read_only_data and no_destructive_actions (above). Under any other
    # policy a SQL tool is judged by that policy alone: a writer agent is never
    # blocked for an action its guardrails did not prohibit.
    if "approval_for_writes" in policies and risk in (RISK_WRITE, RISK_DESTRUCTIVE):
        reason = (
            f"This agent's guardrails require a person to approve changes before the call {what} runs."
        )
        if confirm_mode() == "hil":
            return Verdict(CONFIRM, layer, labels, "approval_for_writes", reason, assessment)
        return Verdict(
            ALLOW,
            "advisory",
            labels,
            "approval_for_writes",
            reason,
            assessment,
            note="advisory",
        )
    return None


def _pending_destructive(
    tool_name: str,
    args: dict[str, Any],
    assessment: ToolAssessment,
    policies: frozenset[str],
    implicit: frozenset[str],
) -> Verdict | None:
    """V5: the call still needs the destructive judge (the deterministic
    layers found no block). Under no_destructive_actions (explicit or
    implicit) an AMBIGUOUS call is judged (a CERTAIN one was already
    blocked); under allow_destructive_on_request every destructive candidate
    is judged against the user's original request. allow_destructive_actions
    (no ND in the effective set) never reaches the judge."""
    nd = POLICY_NO_DESTRUCTIVE in policies
    conditional = not nd and PERMISSION_DESTRUCTIVE_ON_REQUEST in policies
    if not nd and not conditional:
        return None
    candidate = destructive_candidate(
        tool_name,
        args,
        assessment.risk,
        assessment.labels,
        assessment.source,
        assessment.sql_refused,
        guessed=assessment.guessed,
    )
    if candidate is None or (nd and candidate == DESTRUCTIVE_CERTAIN):
        return None
    if conditional:
        policy, kind, is_implicit = PERMISSION_DESTRUCTIVE_ON_REQUEST, JUDGE_CONDITIONAL, False
    else:
        policy, kind = POLICY_NO_DESTRUCTIVE, JUDGE_DESTRUCTIVE
        is_implicit = POLICY_NO_DESTRUCTIVE in implicit
    return Verdict(
        ALLOW,
        "judge",
        assessment.labels,
        policy,
        "",
        assessment,
        pending_judge=kind,
        implicit=is_implicit,
    )


def evaluate_tool_call(
    tool_name: str,
    args: dict[str, Any] | None,
    *,
    policies: frozenset[str] = frozenset(),
    annotations: dict[str, Any] | None = None,
    annotations_trusted: bool | None = None,
    implicit: frozenset[str] = frozenset(),
    inferred: frozenset[str] = frozenset(),
) -> Verdict:
    """Deterministic layers (C1 policies, C5 risk/SQL, V5 destructive check,
    legacy mode). ``policies`` is the EFFECTIVE set (effective_policies);
    ``implicit`` names the ids in it the platform added (messaging only);
    ``inferred`` names the derived ids only the model read into the
    guardrail text (GuardrailPolicy.inferred; see uncertain_mode).

    A verdict with ``pending_judge`` set is not final: the middleware runs
    the judge for its kind (guardian_judge) and blocks unless it allows."""
    args = args if isinstance(args, dict) else {}
    mode = policy_enforce_mode()
    policies = frozenset(policies or ())
    implicit = frozenset(implicit or ()) & policies
    inferred = (frozenset(inferred or ()) & policies) - implicit
    assessment = assess_tool_call(
        tool_name,
        args,
        annotations,
        annotations_trusted=annotations_trusted,
        classify_sql_args=mode != "off"
        and bool(policies & (SQL_POLICIES | {PERMISSION_DESTRUCTIVE_ON_REQUEST})),
    )
    verdict = Verdict(ALLOW, "risk", assessment.labels, None, "", assessment)
    if policies and mode != "off":
        found = _policy_verdict(tool_name, assessment, policies, implicit, inferred)
        if found is None or (found.decision == ALLOW and not found.pending_judge):
            # Nothing (or advisory approval_for_writes): the destructive
            # check may still need the judge.
            pending = _pending_destructive(tool_name, args, assessment, policies, implicit)
            if pending is not None:
                found = pending
        if found is not None:
            if mode == "observe" and found.decision != ALLOW:
                found = Verdict(
                    ALLOW,
                    found.layer,
                    found.labels,
                    found.policy,
                    found.reason_for_user,
                    assessment,
                    note="observe",
                    would_decision=found.decision,
                    implicit=found.implicit,
                )
            verdict = found
    if verdict.decision != BLOCK:
        security, _ = classify_tool_call(tool_name, args)
        if decide(security) == "escalate" and verdict.decision == ALLOW:
            verdict = Verdict(
                CONFIRM,
                "legacy",
                tuple(sorted(set(assessment.labels) | set(security))),
                None,
                f"The call '{tool_name}' is classified as {'/'.join(security)} "
                "and needs a person to approve it.",
                assessment,
            )
    return verdict


def args_sha256(args: Any) -> str:
    try:
        raw = json.dumps(args, sort_keys=True, default=str)
    except Exception:
        raw = repr(args)
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()


def policy_tag(verdict: Verdict) -> str | None:
    """The policy as audit / notice / ToolMessage text: the implicit V5
    policy reads ``default:no_destructive_actions``."""
    if verdict.implicit and verdict.policy == POLICY_NO_DESTRUCTIVE:
        return DEFAULT_POLICY_TAG
    return verdict.policy


def blocked_tool_message_text(policy: str | None, reason_for_user: str) -> str:
    """C6: the exact text the model receives for a blocked call."""
    return (
        f"BLOCKED by guardrail policy '{policy or guardian_mode()}': {reason_for_user} "
        "Do not retry this action; tell the user it was blocked and why."
    )


def _has_checkpointer(request: Any) -> bool:
    runtime = getattr(request, "runtime", None)
    config = getattr(runtime, "config", None) or {}
    configurable = config.get("configurable") or {} if isinstance(config, dict) else {}
    return configurable.get("__pregel_checkpointer") is not None


def _last_user_text(state: Any) -> str:
    try:
        messages = (state or {}).get("messages") or []
    except Exception:
        return ""
    for message in reversed(messages):
        role = getattr(message, "type", None) or (
            message.get("role") if isinstance(message, dict) else None
        )
        if role not in ("human", "user"):
            continue
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        if isinstance(content, list):
            content = " ".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return str(content or "")
    return ""


# The chat handlers wrap the user's message before it reaches the agent:
# fenced untrusted context (recalled memory, feedback, files) ahead of a
# "## User Query" heading, and the template / standalone supervisors append
# the agents' configurations after it. The destructive judge must see ONLY
# what the user typed (V5): never memory, files or configuration.
_USER_QUERY_MARK = "## User Query\n"
_PLATFORM_SUFFIXES = (
    "\n## Available Agents and Configurations",
    "\n ## Here are the available Agents and their configurations",
)
_FENCED_BLOCK = re.compile(
    r"<<<\s*UNTRUSTED_CONTENT\s*>>>.*?(?:<<<\s*END_UNTRUSTED_CONTENT\s*>>>|\Z)",
    re.I | re.S,
)


def original_user_request(text: str | None) -> str:
    """The user's own words from a (possibly wrapped) human turn: the text
    after the last "## User Query" heading, cut before the platform's
    agents-configuration suffix, with any fenced untrusted block removed."""
    # Fenced (untrusted) blocks go FIRST: a "## User Query" forged inside
    # recalled memory or a file must never be taken for the user's own turn.
    value = _FENCED_BLOCK.sub(" ", str(text or ""))
    mark = value.rfind(_USER_QUERY_MARK)
    if mark >= 0:
        value = value[mark + len(_USER_QUERY_MARK):]
    cuts = [value.rfind(suffix) for suffix in _PLATFORM_SUFFIXES]
    cuts = [c for c in cuts if c >= 0]
    if cuts:
        value = value[: min(cuts)]
    return value.strip()


#: C-20: a helper's first message starts with this (delegate.helper_input).
#: Its last "## User Query" section holds the user's own words; the rest is
#: the agent's brief, which must never be judged as the user's request.
HELPER_BRIEF_MARK = "Brief from the agent:\n"


def _judge_text(state: Any) -> str:
    """The user's request for the general judge: the last human message as
    today, except in a helper, where only the user's own words count."""
    text = _last_user_text(state)
    if text.startswith(HELPER_BRIEF_MARK):
        return original_user_request(text)
    return text


class GuardianMiddleware(AgentMiddleware):
    """Classify every tool call; gate per policy/mode; audit non-trivial calls."""

    def __init__(
        self,
        *,
        project_id: int | None,
        caller_role: str | None,
        caller_user_id: int | None = None,
        hil_tools: frozenset[str] | set[str] | None = None,
        policies=None,
        guardrail_text: str = "",
        version_hash: str = "",
        user_request: str | None = None,
        tool_annotations: dict[str, dict[str, Any]] | None = None,
        tool_descriptions: dict[str, str] | None = None,
        tool_original_names: dict[str, str] | None = None,
        hil_enabled: bool | None = None,
        session_scope: str | None = None,
        judge_llm: Any = None,
        inferred_policies=None,
        tool_servers: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self._project_id = project_id
        self._caller_role = caller_role
        self._caller_user_id = caller_user_id
        # ``policies`` is the DERIVED set (guardrail text + permissions); the
        # guardian enforces the EFFECTIVE set (V5: + the implicit
        # no_destructive_actions unless a permission lifts it).
        self._derived = normalize_policies(policies)
        self._policies = effective_policies(self._derived)
        self._implicit = implicit_policies(self._derived, self._policies)
        # Derived ids only the model read into the guardrail text (never the
        # platform default): see uncertain_mode / _uncertain_kind.
        self._inferred = (
            normalize_policies(inferred_policies) & self._derived
        ) - self._implicit
        self._tool_servers = {
            str(k): str(v) for k, v in (tool_servers or {}).items() if k and v
        }
        self._guardrail_text = guardrail_text or ""
        self._version_hash = version_hash or ""
        self._user_request = user_request
        self._tool_annotations = dict(tool_annotations or {})
        self._tool_descriptions = dict(tool_descriptions or {})
        self._tool_original_names = dict(tool_original_names or {})
        # HIL installed upstream (after_model). Back-compat: hil_tools given
        # means a HIL middleware is installed.
        self._hil_enabled = bool(hil_tools) if hil_enabled is None else hil_enabled
        self._session_scope = session_scope or ""
        self._judge_llm = judge_llm
        # tool_call ids the HIL middleware parked for review in this run; a
        # call with one of these ids reaching wrap_tool_call was approved.
        self._interrupted_ids: set[str] = set()

    # ------------------------------------------------------------ public
    @property
    def policies(self) -> frozenset[str]:
        """The EFFECTIVE policy set (derived + implicit)."""
        return self._policies

    @property
    def derived_policies(self) -> frozenset[str]:
        return self._derived

    @property
    def implicit_policies(self) -> frozenset[str]:
        return self._implicit

    def _evaluation_failed(self, tool_name: str) -> Verdict:
        """R18 / G7: the classifier raised. Never crash the tool call: with a
        data policy (read_only_data / no_destructive_actions) in enforce mode
        the call is blocked (fail closed); in observe mode it runs, audited as
        a would-block. Without a data policy (no_external_send, no_deploy,
        no_code_execution, approval_for_writes, or none) it runs: those fail
        open."""
        _log.exception("[GUARDRAIL] guardian evaluation failed tool=%s", tool_name)
        data = sorted(self._policies & DATA_POLICIES)
        labels = ("unclassified",)
        if not data or policy_enforce_mode() == "off":
            return Verdict(ALLOW, "risk", labels, None, "")
        implicit = data[0] in self._implicit
        if implicit:
            reason = (
                "Destructive actions are blocked by default on this platform, and the "
                f"call '{tool_name}' could not be checked, so it was stopped."
            )
        else:
            reason = (
                f"This agent's guardrails restrict data changes, and the call "
                f"'{tool_name}' could not be checked, so it was stopped."
            )
        if policy_enforce_mode() == "enforce":
            return Verdict(BLOCK, "policy", labels, data[0], reason, implicit=implicit)
        return Verdict(
            ALLOW,
            "policy",
            labels,
            data[0],
            reason,
            note="observe",
            would_decision=BLOCK,
            implicit=implicit,
        )

    def _original_tool_name(self, tool_name: str) -> str:
        return str(self._tool_original_names.get(tool_name) or tool_name or "")

    def _tool_server(self, tool_name: str) -> str:
        """The MCP server a tool came from ("" for in-process tools)."""
        return self._tool_servers.get(tool_name) or self._tool_servers.get(
            self._original_tool_name(tool_name), ""
        )

    def _policy_basis(self, verdict: Verdict | None) -> str | None:
        """stated | inferred | default: where the verdict's rule came from."""
        policy = getattr(verdict, "policy", None)
        if not policy or policy not in POLICY_IDS:
            return None
        if getattr(verdict, "implicit", False):
            return "default"
        return "inferred" if policy in self._inferred else "stated"

    def evaluate(self, tool_name: str, args: dict[str, Any] | None) -> Verdict:
        try:
            original_name = self._original_tool_name(tool_name)
            verdict = evaluate_tool_call(
                original_name,
                args,
                policies=self._policies,
                annotations=self._tool_annotations.get(tool_name)
                or self._tool_annotations.get(original_name),
                implicit=self._implicit,
                inferred=self._inferred,
            )
        except Exception:
            return self._evaluation_failed(tool_name)
        if (
            verdict.decision == CONFIRM
            and verdict.policy in ADVISORY_POLICIES
            and not self._hil_enabled
        ):
            # No approval route installed: approval_for_writes stays advisory.
            verdict = Verdict(
                ALLOW,
                "advisory",
                verdict.labels,
                verdict.policy,
                verdict.reason_for_user,
                verdict.assessment,
                note="advisory",
            )
        return verdict

    def routes_to_hil(self, verdict: Verdict) -> bool:
        """Should a confirm verdict pause for a human instead of blocking?"""
        if not self._hil_enabled or verdict.decision != CONFIRM:
            return False
        if confirm_mode() == "hil":
            return True
        # Legacy enforce mode kept its HIL route (unchanged behaviour).
        return verdict.layer == "legacy" and guardian_mode() == "enforce"

    def should_interrupt(self, request: Any) -> bool:
        """HumanInTheLoopMiddleware ``when`` predicate."""
        call = request.tool_call
        verdict = self.evaluate(call.get("name", ""), call.get("args"))
        if not self.routes_to_hil(verdict) or not _has_checkpointer(request):
            return False
        self._interrupted_ids.add(str(call.get("id", "")))
        return True

    def mark_interrupted(self, request: Any) -> bool:
        """Predicate for manual-approval mode: every call pauses."""
        self._interrupted_ids.add(str(request.tool_call.get("id", "")))
        return True

    # ------------------------------------------------------------- audit
    def _audit(
        self,
        tool_name: str,
        decision: str,
        security_labels: list[str],
        data_labels: list[str],
        rationale: str | None = None,
    ) -> None:
        audit_action(
            action_type="tool_call",
            decision=decision,
            target=tool_name,
            project_id=self._project_id,
            user_id=self._caller_user_id,
            role_name=self._caller_role,
            security_labels=security_labels,
            data_labels=data_labels,
            rationale=rationale or f"guardian:legacy:{guardian_mode()}",
        )

    def _rationale(self, verdict: Verdict, args: Any, suffix: str = "") -> str:
        tag = policy_tag(verdict) or guardian_mode()
        if verdict.note == "observe":
            head = f"guardian:observe:{verdict.layer}:{tag}|would={verdict.would_decision}"
        elif verdict.note == "advisory":
            head = f"guardian:advisory:{tag}"
        else:
            head = f"guardian:{verdict.layer}:{tag}"
        text = (
            f"{head}"
            f"|policy_version_hash={self._version_hash or '-'}"
            f"|args_sha256={args_sha256(args)}"
        )
        return f"{text}|{suffix}" if suffix else text

    def _record(
        self,
        tool_name: str,
        args: Any,
        verdict: Verdict,
        outcome: str,
        suffix: str = "",
        *,
        note: str = "",
        judge_kind: str = "",
        judge_ms: float | None = None,
    ) -> None:
        """outcome: allow | deny | escalate (the audit CHECK values)."""
        _, data = classify_tool_call(
            self._original_tool_name(tool_name),
            args if isinstance(args, dict) else {},
        )
        self._audit(
            tool_name,
            outcome,
            list(verdict.labels),
            data,
            self._rationale(verdict, args, suffix),
        )
        self._collect(
            tool_name,
            args,
            outcome,
            verdict,
            note=note,
            judge_kind=judge_kind,
            judge_ms=judge_ms,
        )

    def _collect(
        self,
        tool_name: str,
        args: Any,
        outcome: str,
        verdict: Verdict | None = None,
        *,
        labels: Any = None,
        layer: str = "",
        reason_code: str = "",
        note: str = "",
        judge_kind: str = "",
        judge_ms: float | None = None,
    ) -> None:
        """Queue one guardrail_decision payload for this tool call (flat:
        the published-app replay drops nested values). Never raises."""
        try:
            bucket = _DECISIONS.get()
            if bucket is None:
                return
            assessment = getattr(verdict, "assessment", None)
            v_layer = layer or (verdict.layer if verdict is not None else "risk")
            v_note = note or (verdict.note if verdict is not None else "")
            tag = policy_tag(verdict) if verdict is not None else None
            if labels is None:
                labels = verdict.labels if verdict is not None else ()
            reason = verdict.reason_for_user if verdict is not None else ""
            bucket["decisions"].append(
                {
                    "tool_name": str(tool_name or ""),
                    "original_tool_name": self._original_tool_name(tool_name),
                    "tool_call_id": bucket.get("tool_call_id") or None,
                    "outcome": outcome,
                    "blocked": False,
                    "decision": verdict.decision if verdict is not None else ALLOW,
                    "would_decision": (
                        verdict.would_decision if verdict is not None else ""
                    )
                    or None,
                    "mode": _decision_mode(v_layer, judge_kind),
                    "note": v_note or None,
                    "policy": (verdict.policy if verdict is not None else None) or None,
                    "policy_tag": tag or None,
                    "implicit": bool(getattr(verdict, "implicit", False)),
                    "layer": v_layer,
                    "risk": getattr(assessment, "risk", None) or None,
                    "risk_source": getattr(assessment, "source", None) or None,
                    "risk_guessed": (
                        bool(assessment.guessed) if assessment is not None else None
                    ),
                    "policy_basis": self._policy_basis(verdict),
                    "mcp_server": self._tool_server(tool_name) or None,
                    "labels": [str(label) for label in (labels or ())],
                    "judge_kind": judge_kind or None,
                    "judge_ms": round(float(judge_ms), 1) if judge_ms is not None else None,
                    "reason_code": reason_code or _reason_code(v_layer, tag, v_note, outcome),
                    "reason": str(reason or "")[:_DECISION_REASON_MAX] or None,
                    "policy_version_hash": self._version_hash or None,
                    "args_sha256": args_sha256(args),
                    "args": args if isinstance(args, dict) else {},
                }
            )
        except Exception:
            _log.debug("guardrail decision not collected", exc_info=True)

    # ------------------------------------------------------------- gate
    def _blocked(self, request: Any, verdict: Verdict) -> ToolMessage:
        tool_name = request.tool_call.get("name", "")
        _log.warning(
            "[GUARDRAIL] blocked tool=%s policy=%s layer=%s",
            tool_name,
            verdict.policy,
            verdict.layer,
        )
        return ToolMessage(
            content=blocked_tool_message_text(policy_tag(verdict), verdict.reason_for_user),
            tool_call_id=request.tool_call.get("id", ""),
            name=tool_name,
            status="error",
        )

    def _notice_payload(self, tool_name: str, verdict: Verdict) -> dict[str, Any]:
        return {
            "message": f"Blocked by guardrail: {verdict.reason_for_user}",
            "policy": verdict.policy,
            # V5: "default:no_destructive_actions" for the platform default.
            "policy_tag": policy_tag(verdict),
            "layer": verdict.layer,
            "tool_name": tool_name,
        }

    def _deterministic(self, request: Any) -> tuple[Verdict, Verdict | None]:
        """Return (verdict, final_block_or_None) for the deterministic layers."""
        call = request.tool_call
        tool_name = call.get("name", "")
        args = call.get("args")
        verdict = self.evaluate(tool_name, args)

        if verdict.decision == CONFIRM:
            if str(call.get("id", "")) in self._interrupted_ids:
                self._record(tool_name, args, verdict, "allow", "hil_approved", note="hil_approved")
                return (
                    Verdict(
                        ALLOW,
                        verdict.layer,
                        verdict.labels,
                        verdict.policy,
                        "",
                        verdict.assessment,
                    ),
                    None,
                )
            if self.routes_to_hil(verdict) and not _has_checkpointer(request):
                reason = verdict.reason_for_user + _PREVIEW_SUFFIX
            else:
                reason = verdict.reason_for_user + _A4_SUFFIX
            final = Verdict(
                BLOCK,
                verdict.layer,
                verdict.labels,
                verdict.policy,
                reason,
                verdict.assessment,
            )
            self._record(tool_name, args, verdict, "escalate")
            return verdict, final

        if verdict.decision == BLOCK:
            self._record(tool_name, args, verdict, "deny")
            return verdict, verdict

        if verdict.pending_judge:
            # V5: the destructive judge decides (and audits) next.
            return verdict, None

        if verdict.note == "observe":
            _log.warning(
                "[GUARDRAIL] would_block tool=%s policy=%s layer=%s would=%s mode=observe",
                tool_name,
                verdict.policy,
                verdict.layer,
                verdict.would_decision,
            )
            self._record(tool_name, args, verdict, "allow")
            return verdict, None
        if verdict.note == "advisory":
            _log.info(
                "[GUARDRAIL] advisory tool=%s policy=%s", tool_name, verdict.policy
            )
            self._record(tool_name, args, verdict, "allow")
            return verdict, None

        # Allow: legacy audit volume rule — labelled calls only.
        security, data = classify_tool_call(
            tool_name, args if isinstance(args, dict) else {}
        )
        assessment = verdict.assessment
        if (
            assessment is not None
            and assessment.source == "unknown"
            # The agent's OWN policies (the implicit V5 default alone does
            # not make every unknown tool call an audit row).
            and self._derived & POLICY_IDS
            and policy_enforce_mode() != "off"
        ):
            self._audit(
                tool_name,
                "allow",
                list(assessment.labels),
                data,
                f"guardian:risk:unknown_tool"
                f"|policy_version_hash={self._version_hash or '-'}"
                f"|args_sha256={args_sha256(args)}",
            )
            self._collect(
                tool_name,
                args,
                "allow",
                verdict,
                labels=list(assessment.labels),
                layer="risk",
                reason_code="risk:unknown_tool",
            )
        elif security or data:
            self._audit(tool_name, "allow", security, data)
            self._collect(
                tool_name,
                args,
                "allow",
                None,
                labels=list(security),
                layer="legacy",
                reason_code="legacy:labelled_allow",
            )
        return verdict, None

    # ------------------------------------------------- V5 destructive judge
    def _judge_user_request(self, request: Any) -> str:
        """The user's ORIGINAL request for this turn: the handler-supplied
        one, else the user's own words from the last human message. "" when
        the run has none (orchestration / planner DAG nodes): a conditional
        permission then fails closed."""
        if isinstance(self._user_request, str) and self._user_request.strip():
            return original_user_request(self._user_request)
        return original_user_request(_last_user_text(getattr(request, "state", None)))

    def _destructive_block_reason(
        self, tool_name: str, verdict: Verdict, judge_reason: str, failed: bool
    ) -> str:
        assessment = verdict.assessment
        what = _summary(tool_name, assessment) if assessment is not None else f"'{tool_name}'"
        detail = _SQL_LITERAL_IN_TEXT.sub(r"\1'…'", str(redact_text(judge_reason or ""))).strip()
        if verdict.pending_judge == JUDGE_READ_ONLY:
            head = (
                "This agent's guardrails allow reading data only, and the safety check "
                f"could not confirm that the call {what} only reads, so it was stopped."
            )
            return f"{head} (Safety check: {detail})" if detail else head
        if verdict.pending_judge == JUDGE_INFERRED:
            rule = _INFERRED_RULE_LABELS.get(verdict.policy or "", "restricted")
            if failed or not detail:
                head = (
                    f"This agent's guardrails were read as {rule}, and the safety check "
                    f"could not confirm that they allow the call {what}, so it was stopped."
                )
                return f"{head} ({detail})" if detail else head
            return (
                f"This agent's guardrails were read as {rule}, and the safety check found "
                f"that the call {what} goes against them, so it was stopped. "
                f"(Safety check: {detail})"
            )
        if verdict.pending_judge == JUDGE_CONDITIONAL:
            if failed or not detail:
                head = (
                    "The safety check could not confirm that you explicitly asked for "
                    f"this destructive action, so the call {what} was stopped."
                )
                return f"{head} ({detail})" if detail else head
            return (
                f"{detail} This agent's guardrails allow destructive actions only when "
                f"you explicitly ask for them, so the call {what} was stopped."
            )
        if verdict.implicit:
            base = default_block_reason(tool_name, assessment, what)
        else:
            base = (
                "This agent's guardrails forbid destructive actions, so the call "
                f"{what} was stopped."
            )
        return f"{base} (Safety check: {detail})" if detail else base

    def _destructive_outcome(
        self,
        tool_name: str,
        args: Any,
        verdict: Verdict,
        decision: str,
        reason: str,
        judge_ms: float | None,
        failed: bool,
        note: str = "",
    ) -> Verdict | None:
        """Final verdict after the destructive judge (None = run the tool).
        enforce: block; observe: audit + log would_block, run. ``note``
        marks the records of a GUARDRAIL_UNCERTAIN=observe dry run."""
        label = (
            "uncertain_judge"
            if verdict.pending_judge in (JUDGE_READ_ONLY, JUDGE_INFERRED)
            else "destructive_judge"
        )
        suffix = (
            f"{label}={verdict.pending_judge}|judge_ms="
            f"{'-' if judge_ms is None else f'{judge_ms:.1f}'}"
        )
        if decision == ALLOW:
            self._record(
                tool_name,
                args,
                verdict,
                "allow",
                f"{suffix}|decision=allow" + (f"|{note}" if note else ""),
                note=note,
                judge_kind=verdict.pending_judge,
                judge_ms=judge_ms,
            )
            return None
        block = Verdict(
            BLOCK,
            "judge",
            verdict.labels,
            verdict.policy,
            self._destructive_block_reason(tool_name, verdict, reason, failed),
            verdict.assessment,
            implicit=verdict.implicit,
        )
        if policy_enforce_mode() == "observe":
            _log.warning(
                "[GUARDRAIL] would_block tool=%s policy=%s layer=judge would=block mode=observe",
                tool_name,
                policy_tag(block),
            )
            observed = Verdict(
                ALLOW,
                "judge",
                block.labels,
                block.policy,
                block.reason_for_user,
                block.assessment,
                note="observe",
                would_decision=BLOCK,
                implicit=block.implicit,
            )
            self._record(
                tool_name,
                args,
                observed,
                "allow",
                suffix,
                judge_kind=verdict.pending_judge,
                judge_ms=judge_ms,
            )
            return None
        self._record(
            tool_name,
            args,
            block,
            "deny",
            suffix + (f"|{note}" if note else ""),
            note=note,
            judge_kind=verdict.pending_judge,
            judge_ms=judge_ms,
        )
        return block

    def _destructive_judge_kwargs(self, request: Any, verdict: Verdict) -> dict[str, Any]:
        visible_name = request.tool_call.get("name", "")
        tool_name = self._original_tool_name(visible_name)
        return {
            "tool_name": tool_name,
            "tool_description": self._tool_descriptions.get(visible_name)
            or self._tool_descriptions.get(tool_name, ""),
            "args": request.tool_call.get("args"),
            "user_request": self._judge_user_request(request),
            "guardrail_text": self._guardrail_text,
            "conditional": verdict.pending_judge == JUDGE_CONDITIONAL,
            "scope": self._session_scope,
            "llm": self._judge_llm,
            "version_hash": self._version_hash,
        }

    def _no_request(self, kwargs: dict[str, Any], verdict: Verdict) -> bool:
        """A conditional permission with no user request to compare against
        fails closed without asking the model."""
        return verdict.pending_judge == JUDGE_CONDITIONAL and not kwargs["user_request"]

    _NO_REQUEST_REASON = "the user's request was not available on this run"

    def _run_destructive_judge_sync(self, request: Any, verdict: Verdict) -> Verdict | None:
        tool_name = request.tool_call.get("name", "")
        kwargs = self._destructive_judge_kwargs(request, verdict)
        if self._no_request(kwargs, verdict):
            return self._destructive_outcome(
                tool_name, kwargs["args"], verdict, BLOCK, self._NO_REQUEST_REASON, None, True
            )
        judged = guardian_judge.judge_destructive_call_sync(**kwargs)
        return self._destructive_outcome(
            tool_name,
            kwargs["args"],
            verdict,
            judged.decision,
            judged.reason_for_user,
            judged.judge_ms,
            judged.failed,
        )

    async def _run_destructive_judge(self, request: Any, verdict: Verdict) -> Verdict | None:
        tool_name = request.tool_call.get("name", "")
        kwargs = self._destructive_judge_kwargs(request, verdict)
        if self._no_request(kwargs, verdict):
            return self._destructive_outcome(
                tool_name, kwargs["args"], verdict, BLOCK, self._NO_REQUEST_REASON, None, True
            )
        judged = await guardian_judge.judge_destructive_call(**kwargs)
        return self._destructive_outcome(
            tool_name,
            kwargs["args"],
            verdict,
            judged.decision,
            judged.reason_for_user,
            judged.judge_ms,
            judged.failed,
        )

    # ------------------------------------------ GUARDRAIL_UNCERTAIN judges
    def _uses_profile(self, request: Any, verdict: Verdict) -> bool:
        """A guessed risk is first settled by the tool's cached profile --
        unless THIS call's arguments ask for a change (an action / method
        argument, a removal flag, a deletion API in code): the profile only
        describes the tool in general, so those go to the per-call judge."""
        assessment = verdict.assessment
        if (
            assessment is None
            # Only a guess from the NAME (no known verb, no annotation): when
            # the server itself declares a write / destructive hint, every
            # call is judged on its own arguments ("Cancel my 3pm meeting").
            or assessment.source != "unknown"
            or verdict.pending_judge not in _PROFILE_CLEARS
        ):
            return False
        name = self._original_tool_name(request.tool_call.get("name", ""))
        return not args_ask_for_change(name, request.tool_call.get("args"), assessment)

    def _profile_kwargs(self, request: Any) -> dict[str, Any]:
        visible_name = request.tool_call.get("name", "")
        tool_name = self._original_tool_name(visible_name)
        return {
            "tool_name": tool_name,
            "tool_description": self._tool_descriptions.get(visible_name)
            or self._tool_descriptions.get(tool_name, ""),
            "server": self._tool_server(visible_name),
            "llm": self._judge_llm,
        }

    def _profile_cleared(
        self,
        request: Any,
        verdict: Verdict,
        effect: str | None,
        judge_ms: float,
        note: str = "",
    ) -> bool:
        """True (and audited as an allow) when the tool's profile alone
        clears the guess: read for a read-only rule; read or write for the
        destructive check."""
        if effect not in _PROFILE_CLEARS.get(verdict.pending_judge, ()):
            return False
        tool_name = request.tool_call.get("name", "")
        self._record(
            tool_name,
            request.tool_call.get("args"),
            verdict,
            "allow",
            f"tool_profile={effect}|judge_ms={judge_ms:.1f}" + (f"|{note}" if note else ""),
            note=note,
            judge_kind=JUDGE_PROFILE,
            judge_ms=judge_ms,
        )
        return True

    def _uncertain_observe(self, verdict: Verdict) -> bool:
        return verdict.hard_block is not None and uncertain_mode() == UNCERTAIN_OBSERVE

    def _enforce_hard_block(self, request: Any, verdict: Verdict) -> Verdict | None:
        """GUARDRAIL_UNCERTAIN=observe: the judge's answer is recorded; the
        hard block it would have replaced still applies (and, under
        GUARDRAIL_POLICY_ENFORCE=observe, is only a would-block)."""
        hard = verdict.hard_block
        tool_name = request.tool_call.get("name", "")
        args = request.tool_call.get("args")
        if policy_enforce_mode() == "observe":
            observed = Verdict(
                ALLOW,
                hard.layer,
                hard.labels,
                hard.policy,
                hard.reason_for_user,
                hard.assessment,
                note="observe",
                would_decision=BLOCK,
                implicit=hard.implicit,
            )
            self._record(tool_name, args, observed, "allow")
            return None
        self._record(tool_name, args, hard, "deny")
        return hard

    def _uncertain_judge_kwargs(self, request: Any, verdict: Verdict) -> dict[str, Any]:
        visible_name = request.tool_call.get("name", "")
        tool_name = self._original_tool_name(visible_name)
        inferred = verdict.pending_judge == JUDGE_INFERRED
        return {
            "kind": verdict.pending_judge,
            "tool_name": tool_name,
            "tool_description": self._tool_descriptions.get(visible_name)
            or self._tool_descriptions.get(tool_name, ""),
            "args": request.tool_call.get("args"),
            "guardrail_text": self._guardrail_text if inferred else "",
            "policy_meaning": POLICY_MEANINGS.get(verdict.policy or "", "") if inferred else "",
            "scope": self._session_scope,
            "llm": self._judge_llm,
            "version_hash": self._version_hash,
        }

    def _run_pending_sync(self, request: Any, verdict: Verdict) -> Verdict | None:
        """The judge a pending verdict asks for (sync tool execution)."""
        observe = self._uncertain_observe(verdict)
        note = "uncertain_observe" if observe else ""
        if self._uses_profile(request, verdict):
            started = time.perf_counter()
            effect = guardian_judge.profile_tool_sync(**self._profile_kwargs(request))
            if self._profile_cleared(
                request, verdict, effect, (time.perf_counter() - started) * 1000, note
            ):
                return self._enforce_hard_block(request, verdict) if observe else None
        if verdict.pending_judge not in (JUDGE_READ_ONLY, JUDGE_INFERRED):
            if observe:
                kwargs = self._destructive_judge_kwargs(request, verdict)
                judged = guardian_judge.judge_destructive_call_sync(**kwargs)
                self._destructive_outcome(
                    request.tool_call.get("name", ""),
                    kwargs["args"],
                    verdict,
                    judged.decision,
                    judged.reason_for_user,
                    judged.judge_ms,
                    judged.failed,
                    note,
                )
                return self._enforce_hard_block(request, verdict)
            return self._run_destructive_judge_sync(request, verdict)
        kwargs = self._uncertain_judge_kwargs(request, verdict)
        judged = guardian_judge.judge_uncertain_call_sync(**kwargs)
        final = self._destructive_outcome(
            request.tool_call.get("name", ""),
            kwargs["args"],
            verdict,
            judged.decision,
            judged.reason_for_user,
            judged.judge_ms,
            judged.failed,
            note,
        )
        return self._enforce_hard_block(request, verdict) if observe else final

    async def _run_pending(self, request: Any, verdict: Verdict) -> Verdict | None:
        """The judge a pending verdict asks for (async chat path)."""
        observe = self._uncertain_observe(verdict)
        note = "uncertain_observe" if observe else ""
        if self._uses_profile(request, verdict):
            started = time.perf_counter()
            effect = await guardian_judge.profile_tool(**self._profile_kwargs(request))
            if self._profile_cleared(
                request, verdict, effect, (time.perf_counter() - started) * 1000, note
            ):
                return self._enforce_hard_block(request, verdict) if observe else None
        if verdict.pending_judge not in (JUDGE_READ_ONLY, JUDGE_INFERRED):
            if observe:
                kwargs = self._destructive_judge_kwargs(request, verdict)
                judged = await guardian_judge.judge_destructive_call(**kwargs)
                self._destructive_outcome(
                    request.tool_call.get("name", ""),
                    kwargs["args"],
                    verdict,
                    judged.decision,
                    judged.reason_for_user,
                    judged.judge_ms,
                    judged.failed,
                    note,
                )
                return self._enforce_hard_block(request, verdict)
            return await self._run_destructive_judge(request, verdict)
        kwargs = self._uncertain_judge_kwargs(request, verdict)
        judged = await guardian_judge.judge_uncertain_call(**kwargs)
        final = self._destructive_outcome(
            request.tool_call.get("name", ""),
            kwargs["args"],
            verdict,
            judged.decision,
            judged.reason_for_user,
            judged.judge_ms,
            judged.failed,
            note,
        )
        return self._enforce_hard_block(request, verdict) if observe else final

    def _judge_applies(self, tool_name: str, verdict: Verdict) -> bool:
        assessment = verdict.assessment
        if guardian_judge.judge_mode() == "off" or assessment is None:
            return False
        if verdict.decision != ALLOW or assessment.risk == RISK_READ_ONLY:
            return False
        if assessment.source == "sql":
            return False  # decided deterministically
        return (
            tool_name in _JUDGE_TOOLS
            or assessment.risk == RISK_EXTERNAL
            or LABEL_EGRESS in assessment.labels
            or assessment.source == "unknown"
        )

    def wrap_tool_call(self, request: ToolCallRequest, handler):
        started = time.perf_counter()
        token = _begin_decisions(request)
        final = None
        try:
            verdict, final = self._deterministic(request)
            if final is None and verdict.pending_judge:
                final = self._run_pending_sync(request, verdict)
        finally:
            decisions = _end_decisions(token, final is not None)
        _dispatch_decisions_sync(decisions)
        _log.debug(
            "[GUARDRAIL] guardian_ms=%.3f tool=%s",
            (time.perf_counter() - started) * 1000,
            request.tool_call.get("name", ""),
        )
        if final is not None:
            self._emit_notice_sync(request.tool_call.get("name", ""), final)
            return self._blocked(request, final)
        return handler(request)

    async def awrap_tool_call(self, request: ToolCallRequest, handler):
        started = time.perf_counter()
        token = _begin_decisions(request)
        final = None
        try:
            final, judge_ms = await self._agate(request)
        finally:
            decisions = _end_decisions(token, final is not None)
        await _dispatch_decisions_async(decisions)
        tool_name = request.tool_call.get("name", "")
        _log.debug(
            "[GUARDRAIL] guardian_ms=%.3f judge_ms=%s tool=%s",
            (time.perf_counter() - started) * 1000,
            judge_ms,
            tool_name,
        )
        if final is not None:
            await self._emit_notice_async(tool_name, final)
            return self._blocked(request, final)
        return await handler(request)

    async def _agate(self, request: ToolCallRequest) -> tuple[Verdict | None, float | None]:
        """Every async layer; returns (final block or None, general judge ms)."""
        verdict, final = self._deterministic(request)
        tool_name = request.tool_call.get("name", "")
        original_name = self._original_tool_name(tool_name)
        judge_ms = None
        if final is None and verdict.pending_judge:
            final = await self._run_pending(request, verdict)
        if final is None and self._judge_applies(original_name, verdict):
            judged = await guardian_judge.judge_tool_call(
                tool_name=original_name,
                tool_description=self._tool_descriptions.get(tool_name)
                or self._tool_descriptions.get(original_name, ""),
                args=request.tool_call.get("args"),
                user_request=self._user_request or _judge_text(request.state),
                guardrail_text=self._guardrail_text,
                policies=self._policies,
                scope=self._session_scope,
                llm=self._judge_llm,
                version_hash=self._version_hash,
            )
            judge_ms = judged.judge_ms
            jv = Verdict(
                judged.decision,
                "judge",
                verdict.labels,
                None,
                judged.reason_for_user,
                verdict.assessment,
                # Telemetry only (the audit rationale reads would_decision
                # only for note="observe"): outside enforce mode the judge's
                # block/confirm does not stop the call - it is a would-block.
                would_decision=(
                    judged.decision
                    if judged.decision != ALLOW
                    and guardian_judge.judge_mode() != "enforce"
                    else ""
                ),
            )
            if judged.decision != ALLOW:
                outcome = "deny" if judged.decision == BLOCK else "escalate"
                self._record(
                    tool_name,
                    request.tool_call.get("args"),
                    jv,
                    outcome,
                    f"judge_mode={guardian_judge.judge_mode()}",
                    judge_kind=JUDGE_GENERAL,
                    judge_ms=judge_ms,
                )
                if guardian_judge.judge_mode() == "enforce":
                    reason = judged.reason_for_user
                    if judged.decision == CONFIRM:
                        reason += _A4_SUFFIX
                    final = Verdict(
                        BLOCK, "judge", verdict.labels, None, reason, verdict.assessment
                    )
        return final, judge_ms

    # ---------------------------------------------------------- notices
    def _emit_notice_sync(self, tool_name: str, verdict: Verdict) -> None:
        try:
            from langchain_core.callbacks.manager import dispatch_custom_event

            dispatch_custom_event(
                GUARDRAIL_NOTICE_EVENT, self._notice_payload(tool_name, verdict)
            )
        except Exception:
            _log.debug("guardrail notice not dispatched", exc_info=True)

    async def _emit_notice_async(self, tool_name: str, verdict: Verdict) -> None:
        try:
            from langchain_core.callbacks.manager import adispatch_custom_event

            await adispatch_custom_event(
                GUARDRAIL_NOTICE_EVENT, self._notice_payload(tool_name, verdict)
            )
        except Exception:
            _log.debug("guardrail notice not dispatched", exc_info=True)
