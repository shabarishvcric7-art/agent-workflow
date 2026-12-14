"""Where the copied metrics callback hands a finished run: to the platform.

The callback calls ``metrics_writer.enqueue(trace, spans, rollups)`` exactly as
it does on the platform. Here that queues the run for ``telemetry_relay``;
daily rollups are dropped because the platform rebuilds them from the priced
spans.
"""

from typing import Any, Optional

from src.observability import telemetry_relay


class _RelayWriter:
    def enqueue(
        self,
        trace_row: Optional[dict[str, Any]],
        span_rows: Optional[list[dict[str, Any]]] = None,
        daily_rollups: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """Queue one run for the platform (never raises)."""
        telemetry_relay.enqueue(trace_row, span_rows or [])


metrics_writer = _RelayWriter()
