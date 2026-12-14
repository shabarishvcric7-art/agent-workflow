import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any

try:
    import bcrypt
except Exception:
    bcrypt = None


PASSWORD_ITERATIONS = 260000


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PASSWORD_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt}${digest}"


def verify_password(password: str, password_hash: str) -> bool:
    try:
        if password_hash.startswith("$2"):
            if bcrypt is None:
                return False
            return bcrypt.checkpw(
                password.encode("utf-8"), password_hash.encode("utf-8")
            )

        algorithm, iterations, salt, expected = password_hash.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            int(iterations),
        ).hex()
        return hmac.compare_digest(digest, expected)
    except Exception:
        return False


def _auth_secret() -> str:
    """The HMAC key for session tokens. No fallback (f091).

    This used to default to the literal string "standalone-export-secret" in
    both the mint and the verify path. That key is PUBLIC BY CONSTRUCTION -- it
    ships byte-identical in every customer export -- so anyone holding a copy of
    the template could forge ``base64({user_id, username, exp}).hmac`` offline
    and pass ``get_current_user``, which checks only that a ``user_id`` claim is
    present. Every logged-in user is treated as Admin, so that was a complete
    authentication bypass on ~30 endpoints of an internet-facing app.

    APP_AUTH_SECRET is now required. An export that has not been given one
    refuses to mint or accept tokens rather than accepting forged ones.
    """
    secret = (os.getenv("APP_AUTH_SECRET") or "").strip()
    if not secret:
        raise RuntimeError(
            "APP_AUTH_SECRET is not set. It signs every session token; without "
            "it this app cannot authenticate anyone safely. Generate one with "
            "`python -c \"import secrets; print(secrets.token_urlsafe(48))\"` "
            "and set it in the environment."
        )
    return secret


def create_access_token(
    payload: dict[str, Any], expires_in_seconds: int = 86400
) -> str:
    secret = _auth_secret()
    token_payload = {
        **payload,
        "exp": int(time.time()) + expires_in_seconds,
    }
    encoded_payload = (
        base64.urlsafe_b64encode(
            json.dumps(token_payload, separators=(",", ":")).encode("utf-8")
        )
        .decode("utf-8")
        .rstrip("=")
    )
    signature = hmac.new(
        secret.encode("utf-8"), encoded_payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return f"{encoded_payload}.{signature}"


def verify_access_token(token: str) -> dict[str, Any]:
    try:
        encoded_payload, signature = token.split(".", 1)
        secret = _auth_secret()
        expected = hmac.new(
            secret.encode("utf-8"), encoded_payload.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return {}

        padded_payload = encoded_payload + "=" * (-len(encoded_payload) % 4)
        payload = json.loads(
            base64.urlsafe_b64decode(padded_payload.encode("utf-8")).decode("utf-8")
        )
        if int(payload.get("exp", 0)) < int(time.time()):
            return {}
        return payload
    except Exception:
        return {}
