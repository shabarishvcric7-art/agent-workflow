"""Model catalog stand-in: the app has no ``model_catalog`` table.

The platform labels each LLM span's category and context window from its own
catalog when the run reaches it.
"""

from typing import Optional


def lookup(model: Optional[str]) -> tuple[Optional[str], Optional[int]]:
    """(model_category, context_window): unknown here."""
    return None, None
