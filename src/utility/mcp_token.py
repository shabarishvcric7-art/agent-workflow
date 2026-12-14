"""Encryption for the platform MCP credential carried inside the app session.

When a user launches this app from AgentOS, the platform issues an MCP session
token (an opaque login-token handle the first-party MCP servers verify against
the platform's Redis + RS256 JWT). The app must present it on every MCP tool
call — but the app's own session token is a signed-not-encrypted blob that is
readable in the browser (it travels as the ``login-token`` response header and
is seeded into sessionStorage). Embedding the platform handle in cleartext
would hand a platform-grade credential to any script running on the page.

So the handle is carried **encrypted**: Fernet (AES-128-CBC + HMAC-SHA256,
authenticated) under a key derived from ``APP_AUTH_SECRET`` with domain
separation from the session-signing use of that secret. The browser sees only
ciphertext; the app server decrypts per request when it builds the MCP client.

Failure behaviour is deliberate:
- ``cryptography`` missing  -> encrypt/decrypt return "" and log CRITICAL once;
  the app runs, MCP calls are denied platform-side (fail closed, not fail open).
- tampered/garbled claim    -> decrypt returns "" (Fernet authenticates).
- default APP_AUTH_SECRET   -> logged as a CRITICAL misconfiguration; the
  deploy service generates a per-app secret, so this firing means the app was
  started outside the platform deploy flow.
"""

import base64
import hashlib
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_SECRET = "standalone-export-secret"  # nosec B105 - sentinel, not a credential
_warned: dict[str, bool] = {"crypto": False, "secret": False}


def _fernet() -> Any:
    """Build the Fernet instance, or None when unavailable/misconfigured."""
    try:
        from cryptography.fernet import Fernet
    except ImportError:
        if not _warned["crypto"]:
            _warned["crypto"] = True
            logger.critical(
                "cryptography is not installed; the platform MCP credential "
                "cannot be carried in the app session. MCP tool calls will be "
                "DENIED until the image is rebuilt with requirements.txt intact."
            )
        return None

    # f091: this used to fall back to the template-public default and merely
    # log about it, so the MCP credential stayed decryptable by anyone holding
    # a copy of the template. Warning about a broken control is not the same as
    # having one: refuse instead.
    secret = (os.getenv("APP_AUTH_SECRET") or "").strip()
    if not secret or secret == _DEFAULT_SECRET:
        if not _warned["secret"]:
            _warned["secret"] = True
            logger.critical(
                "APP_AUTH_SECRET is unset or still the public template default "
                "- sessions would be forgeable and the MCP credential "
                "decryptable by anyone. MCP tool calls are DENIED. Deploy "
                "through the platform, which generates a per-app secret."
            )
        return None

    # Domain-separated from the session-signing use of APP_AUTH_SECRET so a
    # break of one use never becomes a break of the other.
    digest = hashlib.sha256(f"{secret}::mcp-token-encryption".encode()).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_mcp_token(handle: str) -> str:
    """Encrypt the platform MCP handle for storage in the app session claim."""
    if not handle:
        return ""
    fernet = _fernet()
    if fernet is None:
        return ""
    try:
        return fernet.encrypt(handle.encode("utf-8")).decode("ascii")
    except Exception:
        logger.exception("Failed to encrypt the platform MCP credential")
        return ""


def decrypt_mcp_token(claim: str) -> str:
    """Decrypt the ``mcp_tok`` session claim back to the platform handle.

    Returns "" for a missing, tampered, or undecryptable claim — the caller
    then simply builds an MCP client without a credential and the MCP servers
    deny, which is the intended fail-closed path.
    """
    if not claim:
        return ""
    fernet = _fernet()
    if fernet is None:
        return ""
    try:
        return fernet.decrypt(claim.encode("ascii")).decode("utf-8")
    except Exception:
        logger.warning("Discarding an mcp_tok session claim that failed decryption")
        return ""
