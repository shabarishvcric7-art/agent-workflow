"""Run-scoped identity for agent metrics.

A ``RunContext`` carries every id we know about the run being instrumented so
traces/spans/daily rollups can be attributed. All fields are optional except
the first three; ``extra`` holds free-form additions (e.g. plan_id, node_id).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class RunContext:
    """Identity/attribution for one instrumented agent run."""

    project_id: Optional[int]
    user_id: Optional[int]
    # agent_chat|agent_preview|template_chat|template_preview|hil_resume|agent_test|
    # orchestration|dag_run|planner|summarization|deployment|agent_eval_judge|
    # app_discovery_chat|data_discovery_catalog|mcp_build_plan|mcp_build_generate|
    # mcp_build_reuse_check|connector_create|connector_refine|connector_reuse|
    # platform_assistant|platform_assistant_save|platform_assistant_session|other
    entry_point: str
    agent_id: Optional[int] = None  # integer registry id when known
    agent_name: Optional[str] = None
    template_id: Optional[int] = None
    event_id: Optional[str] = None
    session_key: Optional[str] = None
    message_id: Optional[str] = None
    thread_id: Optional[str] = None
    # Stamped on every span's attributes (instrumentation fixes 8/9), so a
    # per-user or per-role query never has to join back to the trace.
    role_id: Optional[int] = None
    # Which snapshot of the workflow ran (fix 2); trace column + span attribute.
    template_version_id: Optional[int] = None
    # The workflow snapshot's version_number (0 = never published) and the
    # workflow's display name, so a dashboard needs no join to label a run.
    template_version_number: Optional[int] = None
    template_name: Optional[str] = None
    # The marketplace application (applications.id) the workflow is published
    # as, so an app's runs group without a join through the workflow.
    application_id: Optional[int] = None
    agent_version_id: Optional[int] = None
    # C-8: the agent snapshot's version_number (not agent_definition.version --
    # see the column comment on AgentTrace). Captured at run start so a config
    # edit mid-run cannot retro-label the trace.
    agent_version_number: Optional[int] = None
    # Evaluation: which test run / test case this turn executed. Both are set
    # for every graded turn so a trace joins straight to its case.
    test_run_id: Optional[str] = None
    test_case_id: Optional[str] = None
    # Judge runs only: the trace that was graded (always), the one span when a
    # single span was graded, and the judge agent's own registry id - the same
    # value as test_cases.judge_scores.judge.agent_id.
    judged_trace_id: Optional[str] = None
    judged_span_id: Optional[str] = None
    judge_agent_id: Optional[int] = None
    # Plain conversation identity (the composite thread_id stays as it is):
    # session_id is the browser visit, the same value as product events'
    # session_id; conversation_id is one chat with one agent or workflow; and
    # turn_number counts the turns of that conversation from 1.
    session_id: Optional[str] = None
    conversation_id: Optional[str] = None
    turn_number: Optional[int] = None
    # MCP Builder runs (oct-15 #11): which build, and the server / deployment
    # it already became, so builder spend joins back to what was built.
    mcp_build_id: Optional[str] = None
    mcp_server_id: Optional[int] = None
    deployment_id: Optional[str] = None
    # Connector creator runs (oct-15 #19-21): the draft, and the connector it is
    # or was published as, when known.
    connector_draft_id: Optional[str] = None
    connector_id: Optional[str] = None
    # Long-term memory of a chat turn (ITMLEDSI-8970): the resolved mode (off /
    # conversation / on_demand / always) and the turn source (chat / test /
    # eval). Set only by chat turns that resolve a mode; other entry points
    # leave both None.
    memory_mode: Optional[str] = None
    memory_source: Optional[str] = None
    # False for runs whose prompts hold connector fields, user descriptions or
    # generated code (the MCP Builder): spans keep timing, tokens and cost but
    # no input/output preview. Not an identity, so not in as_metadata.
    capture_previews: bool = True
    # The run root span's own name, for a run that is not an agent invocation
    # (the Platform Assistant's turn: ``platform_assistant.turn``). None keeps
    # ``invoke_agent <name>``. A label, not an identity: not in as_metadata.
    root_span_name: Optional[str] = None
    # tool name -> the MCP server that exposed it, built from the agent's
    # tools_names at build time. The fallback for a tool span's server when the
    # tool's own metadata does not carry one. Deliberately absent from
    # as_metadata below: it is a lookup table, not an identity of the run.
    tool_servers: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def as_metadata(self) -> dict[str, Any]:
        """Non-None fields as a flat dict for LangChain config metadata."""
        metadata: dict[str, Any] = {}
        for key in (
            "project_id",
            "user_id",
            "entry_point",
            "agent_id",
            "agent_name",
            "template_id",
            "event_id",
            "session_key",
            "message_id",
            "thread_id",
            "role_id",
            "template_version_id",
            "template_version_number",
            "template_name",
            "application_id",
            "agent_version_id",
            "agent_version_number",
            "test_run_id",
            "test_case_id",
            "judged_trace_id",
            "judged_span_id",
            "judge_agent_id",
            "session_id",
            "conversation_id",
            "turn_number",
            "mcp_build_id",
            "mcp_server_id",
            "deployment_id",
            "connector_draft_id",
            "connector_id",
        ):
            value = getattr(self, key)
            if value is not None:
                metadata[key] = value
        for key, value in (self.extra or {}).items():
            if value is not None:
                metadata.setdefault(key, value)
        return metadata
