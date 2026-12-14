"""Per-turn notices for the final frame, raised from inside the agent graph.

The chat turn opens a holder (``start_turn``) before it runs the graph; the
graph's middleware runs in tasks and threads copied from that context, so they
see the same holder and append to it (``add``). The turn reads them back
(``collect``) into the ``done`` frame's ``notices``, next to the tool-server
notices. Outside a turn ``add`` is a no-op: a notice must never break a run.

The holder also counts the answer tokens streamed this turn (``mark_streamed``
/ ``streamed``): a model fallback is only safe before the first one.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any

_TURN: ContextVar[dict[str, Any] | None] = ContextVar("aos_turn_notices", default=None)


def start_turn() -> Token:
    return _TURN.set({"notices": [], "streamed": 0})


def end_turn(token: Token) -> None:
    try:
        _TURN.reset(token)
    except ValueError:  # reset from another context: leave it to be collected
        _TURN.set(None)


def add(notice: dict[str, Any]) -> None:
    """Record ``notice`` once per (code, text) for the current turn."""
    holder = _TURN.get()
    if holder is None:
        return
    key = (notice.get("code"), notice.get("text"))
    if any((n.get("code"), n.get("text")) == key for n in holder["notices"]):
        return
    holder["notices"].append({"severity": "warning", **notice})


def collect() -> list[dict[str, Any]]:
    holder = _TURN.get()
    return list(holder["notices"]) if holder else []


def mark_streamed() -> None:
    holder = _TURN.get()
    if holder is not None:
        holder["streamed"] += 1


def streamed() -> int:
    holder = _TURN.get()
    return holder["streamed"] if holder else 0
