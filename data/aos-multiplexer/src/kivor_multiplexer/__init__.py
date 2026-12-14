"""Deprecated import alias for :mod:`aos_multiplexer`.

The package was renamed ``kivor_multiplexer`` -> ``aos_multiplexer``. Consumers
are migrated one image at a time, so both names have to resolve during the
transition: agentbuilder-be and the generated standalone apps pin this
distribution by git ref, and an older ref importing ``kivor_multiplexer`` must
keep working against a newer build.

Every symbol re-exported here IS the object from ``aos_multiplexer`` — the same
class, not a subclass — so ``isinstance`` checks hold across both names.
The pre-rename class aliases (``KivorMultiplexer``, ``KivorMultiplexerError``)
are provided for the same reason.

Remove once no deployed consumer imports this name.
"""

import sys
import warnings

import aos_multiplexer as _aos
from aos_multiplexer import *  # noqa: F401,F403
from aos_multiplexer import AosMultiplexer, AosMultiplexerError

warnings.warn(
    "kivor_multiplexer is deprecated; import aos_multiplexer instead.",
    DeprecationWarning,
    stacklevel=2,
)

# Pre-rename class names.
KivorMultiplexer = AosMultiplexer
KivorMultiplexerError = AosMultiplexerError

# Make `from kivor_multiplexer.msal_provider import MsalChatLLM` resolve to the
# very same module objects, so submodule imports do not fork the class identity.
for _sub in (
    "attribution", "config", "core", "credential_parser", "exception",
    "factory", "msal_auth", "msal_provider", "reasoning",
):
    _mod = getattr(_aos, _sub, None)
    if _mod is None:
        import importlib
        _mod = importlib.import_module(f"aos_multiplexer.{_sub}")
    sys.modules[f"{__name__}.{_sub}"] = _mod

__all__ = [*_aos.__all__, "KivorMultiplexer", "KivorMultiplexerError"]
