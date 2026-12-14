"""
Parses MSAL credentials stored in the api_key column using XML-style delimiters.

Format expected in the api_key column:
    <client_id>VALUE</client_id><client_secret>VALUE</client_secret><tenant_id>VALUE</tenant_id><subscription_key>VALUE</subscription_key>

subscription_key is optional.
"""

import re
from dataclasses import dataclass
from typing import Optional

from .exception import ConfigurationError

_TAG_PATTERN = re.compile(r"<(\w+)>(.*?)</\1>", re.DOTALL)

MSAL_REQUIRED_TAGS = {"client_id", "client_secret", "tenant_id"}
MSAL_OPTIONAL_TAGS = {"subscription_key", "scope"}
MSAL_ALL_TAGS = MSAL_REQUIRED_TAGS | MSAL_OPTIONAL_TAGS


@dataclass(frozen=True)
class MsalCredentials:
    client_id: str
    client_secret: str
    tenant_id: str
    subscription_key: Optional[str] = None
    scope: Optional[str] = None


def is_msal_credential(api_key_str: str) -> bool:
    """Return True if the string contains MSAL XML delimiters."""
    if not api_key_str:
        return False
    return "<client_id>" in api_key_str and "<client_secret>" in api_key_str


def parse_msal_credentials(api_key_str: str) -> MsalCredentials:
    """
    Parse MSAL credentials from the api_key column value.

    Args:
        api_key_str: The raw value from the api_key column.

    Returns:
        MsalCredentials dataclass with parsed fields.

    Raises:
        ConfigurationError: If required tags are missing or malformed.
    """
    if not api_key_str:
        raise ConfigurationError("api_key is empty; cannot parse MSAL credentials.")

    parsed: dict = {}
    for match in _TAG_PATTERN.finditer(api_key_str):
        tag, value = match.group(1), match.group(2).strip()
        if tag in MSAL_ALL_TAGS:
            parsed[tag] = value

    missing = MSAL_REQUIRED_TAGS - set(parsed.keys())
    if missing:
        raise ConfigurationError(
            f"MSAL credential string is missing required tags: {missing}"
        )

    return MsalCredentials(
        client_id=parsed["client_id"],
        client_secret=parsed["client_secret"],
        tenant_id=parsed["tenant_id"],
        subscription_key=parsed.get("subscription_key"),
        scope=parsed.get("scope"),
    )
