"""Pricing stand-in: the app has no ``model_pricing`` table.

Every call is left unpriced (None), which the callback records honestly; the
platform prices each LLM span when the run reaches it.
"""

from typing import Any, Optional

NANO_PER_USD = 1_000_000_000


def compute_cost(
    model: Optional[str], usage: dict[str, Any]
) -> tuple[Optional[int], Optional[dict[str, Any]]]:
    """Unpriced here; see the module docstring."""
    return None, None


def usd(cost_nano: Optional[int]) -> Optional[float]:
    """Nanodollars -> USD float rounded to 6 decimal places (None-safe)."""
    if cost_nano is None:
        return None
    return round(cost_nano / NANO_PER_USD, 6)
