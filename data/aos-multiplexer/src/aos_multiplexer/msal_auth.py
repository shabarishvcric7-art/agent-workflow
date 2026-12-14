"""
MSAL token provider with in-process caching and thread-safe refresh.

Tokens are cached until (expires_in - 60) seconds to give a safe refresh
window before the token actually expires.
"""

import hashlib
import logging
import threading
import time
from typing import Dict, Optional, Tuple

import msal

from .credential_parser import MsalCredentials
from .exception import ConfigurationError

logger = logging.getLogger("aos_multiplexer.msal_auth")

# Microsoft identity scope suffix required for client-credential flow
_DEFAULT_SCOPE = ["/.default"]
_AUTHORITY_TEMPLATE = "https://login.microsoftonline.com/{tenant_id}"


class MsalTokenProvider:
    """
    Thread-safe MSAL token provider for the client-credential flow.

    One instance should be created per unique (client_id, tenant_id) pair
    and reused across requests to benefit from token caching.
    """

    def __init__(self, credentials: MsalCredentials, scope: Optional[list] = None):
        """
        Args:
            credentials: Parsed MSAL credentials.
            scope: OAuth2 scopes list. Defaults to ["/.default"].
        """
        self._credentials = credentials
        self._scope = scope or _DEFAULT_SCOPE
        self._lock = threading.Lock()
        self._token: Optional[str] = None
        self._expires_at: float = 0.0

        authority = _AUTHORITY_TEMPLATE.format(tenant_id=credentials.tenant_id)
        self._app = msal.ConfidentialClientApplication(
            client_id=credentials.client_id,
            authority=authority,
            client_credential=credentials.client_secret,
        )
        logger.debug(
            "MsalTokenProvider initialised for client_id=%s tenant_id=%s",
            credentials.client_id,
            credentials.tenant_id,
        )

    def get_token(self) -> str:
        """
        Return a valid Bearer token, refreshing it when close to expiry.

        Returns:
            Access token string.

        Raises:
            ConfigurationError: If MSAL token acquisition fails.
        """
        with self._lock:
            if self._token and time.monotonic() < self._expires_at:
                return self._token

            result = self._app.acquire_token_for_client(scopes=self._scope)

            if "access_token" not in result:
                error_desc = result.get("error_description", result.get("error", "unknown"))
                raise ConfigurationError(
                    f"MSAL token acquisition failed: {error_desc}"
                )

            self._token = result["access_token"]
            # Refresh 60 s before actual expiry
            expires_in = result.get("expires_in", 3600)
            self._expires_at = time.monotonic() + float(expires_in) - 60.0
            logger.debug("Acquired new MSAL token, expires in %s s", expires_in)
            return self._token


# One provider per (tenant, client, scope, secret) for the whole process. Every
# chat/embeddings client used to build its own MsalTokenProvider, and the
# ConfidentialClientApplication constructor makes a tenant-discovery HTTPS
# call -- several per agent turn -- and then fetched a fresh token the cached
# one would have served. The key holds a hash of the secret, never the secret.
_REAL_TOKEN_PROVIDER = MsalTokenProvider
_providers: Dict[Tuple[str, str, Tuple[str, ...], str], MsalTokenProvider] = {}
_providers_lock = threading.Lock()


def shared_token_provider(
    credentials: MsalCredentials, scope: Optional[list] = None
) -> MsalTokenProvider:
    """The process-wide token provider for these credentials and scope.

    Thread-safe; a rotated secret hashes differently and gets its own
    provider, so the old token is never served for the new secret.
    """
    provider_cls = MsalTokenProvider  # looked up now: tests replace this name
    if provider_cls is not _REAL_TOKEN_PROVIDER:
        # A replacement (a test stub): built per call and never cached, as
        # before 0.6.0, so it cannot leak into later clients.
        return provider_cls(credentials, scope=scope)
    scopes = tuple(scope or _DEFAULT_SCOPE)
    key = (
        credentials.tenant_id,
        credentials.client_id,
        scopes,
        hashlib.sha256(credentials.client_secret.encode("utf-8")).hexdigest(),
    )
    with _providers_lock:
        provider = _providers.get(key)
        if provider is None:
            # Built under the lock: concurrent first builds for one key would
            # otherwise each pay the discovery call. It happens once per key.
            provider = MsalTokenProvider(credentials, scope=list(scopes))
            _providers[key] = provider
        return provider
