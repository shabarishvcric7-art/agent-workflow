"""OTLP stand-in: the app exports nothing to a collector itself.

The platform exports each run it receives (``metrics_writer`` sends them), so
a second export from here would only duplicate them - and the target cluster
may not reach the collector anyway.
"""

from typing import Optional


def emit(trace_row: Optional[dict], span_rows: Optional[list] = None) -> None:
    """No-op; see the module docstring."""
    return None


def emit_decision(span_row: Optional[dict], *, trace_id=None, parent_span_id=None) -> bool:
    """No-op: the platform exports the app's guardrail spans when it replays the
    recorded run. False tells the callback the span was NOT sent, so it stays
    in the run for that replay."""
    return False
