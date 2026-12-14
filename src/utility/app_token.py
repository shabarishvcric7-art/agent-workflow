"""Verification of this deployment's external API token (the "app token").

AgentOS issues one token per deploy of the workflow and hands it, once, to the
workflow's owner. This app never sees the token itself: the deploy gives it
only the token's hex SHA-256 in ``APP_ACCESS_TOKEN_HASH``. An external caller
presents the token to ``POST /sessions``; the app hashes it, compares in
constant time, and on a match mints an ordinary session token that every other
endpoint already accepts as ``Authorization: Bearer``.

Nothing here can recover a token from the hash, so a leaked environment (or
image) does not leak a credential - except an app deployed with a run
schedule, which is also given the token (``APP_ACCESS_TOKEN``) so it can sign
its unattended runs in with it. Rotation is a redeploy from AgentOS, which
mints a new token and a new hash. The variable also accepts a comma-separated
list of hashes so an operator can keep the previous token valid during a
hand-over window.

The algorithm mirrors the platform's ``app_access_token.py`` exactly (hex
SHA-256 of the stripped token string); it is re-stated here because the
exported app imports nothing from the platform.
"""

from __future__ import annotations

import hashlib
import hmac
import os

APP_ACCESS_TOKEN_HASH_ENV = "APP_ACCESS_TOKEN_HASH"
#: The token itself. AgentOS sets it only on a deploy with a run schedule: at
#: each scheduled run nobody is signed in, so the app presents this token to
#: the platform for the run's credential. Absent on a plain deploy, which
#: therefore still never holds the token.
APP_ACCESS_TOKEN_ENV = "APP_ACCESS_TOKEN"


def app_access_token_fingerprint(token: str) -> str:
    """Hex SHA-256 of the token, the only form of it this app stores."""
    return hashlib.sha256((token or "").strip().encode("utf-8")).hexdigest()


def _configured_fingerprints() -> list[str]:
    raw = os.getenv(APP_ACCESS_TOKEN_HASH_ENV) or ""
    return [part.strip().lower() for part in raw.split(",") if part.strip()]


def app_access_tokens_enabled() -> bool:
    """False for an app deployed before tokens existed, or run outside AgentOS."""
    return bool(_configured_fingerprints())


def verify_app_access_token(presented: str) -> bool:
    """True when ``presented`` hashes to one of the configured fingerprints.

    Every configured fingerprint is compared, in constant time, whether or not
    an earlier one already matched, so the response time says nothing about
    which entry (if any) was hit.
    """
    if not presented or not presented.strip():
        return False
    candidate = app_access_token_fingerprint(presented)
    matched = False
    for expected in _configured_fingerprints():
        if hmac.compare_digest(candidate, expected):
            matched = True
    return matched
