"""Keep stored secrets out of API responses.

The database is the right place for a credential; a JSON response body is
not. Two separate mechanisms used to stand between them, and neither was a
boundary:

* ``encrypt_tool_config`` / ``decrypt_tool_config`` protect the value *at
  rest*. The read path decrypts, so anything that reads a record on behalf
  of a client hands back the live secret -- which is how a Pro code
  developer could read an Azure AD client secret out of
  ``GET /agents/configuration/{id}``.
* The UI marks these inputs ``type=password`` and hides them. That is a
  rendering choice, not an access control: the API returned the value
  regardless, and ``curl`` does not honour it.

So masking belongs at serialization, on every path that turns a stored
config into a response body. ``mask_secrets`` replaces each secret-typed
value with :data:`SECRET_MASK`, a sentinel that says "a value is set" and
nothing else.

The sentinel has to survive a round trip, because the UI reads a config,
edits one unrelated field and PUTs the whole object back. ``unmask_secrets``
is the other half: on save it restores every masked field from the stored
record, so an untouched secret keeps its value and the sentinel is never
persisted.

Detection is by field name, normalized and suffix-matched, plus any field a
JSON schema marks ``format: password`` or ``writeOnly: true``. Identifiers
that merely accompany a secret (``client_id``, ``tenant_id``) are NOT masked
-- they are not credentials, and the screens that configure an integration
need to show which identity is wired up.
"""

from __future__ import annotations

from typing import Any

#: What a client sees in place of a stored secret. Truthy and obviously not
#: a credential, so a UI can render "configured" without inventing a value,
#: and a copy-paste of it fails loudly rather than silently authenticating.
SECRET_MASK = "__set__"

#: Exact field names that hold a credential.
SECRET_FIELD_NAMES = frozenset(
    {
        "access_key",
        "access_token",
        "account_key",
        "api_key",
        "apikey",
        "auth_token",
        "authorization",
        "bearer_token",
        "client_secret",
        "connection_string",
        "credential",
        "credentials",
        "github_token",
        "id_token",
        "pat",
        "passphrase",
        "passwd",
        "password",
        "private_key",
        "refresh_token",
        "registry_password",
        "sas_token",
        "secret",
        "secret_access_key",
        "secret_key",
        "session_token",
        "shared_key",
        "subscription_key",
        "token",
    }
)

#: Suffixes, so a prefixed variant cannot slip through the exact set --
#: ``adls_client_secret``, ``github_pat_token``, ``storage_account_key``.
SECRET_FIELD_SUFFIXES = (
    "_access_key",
    "_account_key",
    "_api_key",
    "_apikey",
    "_connection_string",
    "_credential",
    "_credentials",
    "_passphrase",
    "_passwd",
    "_password",
    "_pat",
    "_private_key",
    "_sas_token",
    "_secret",
    "_secret_key",
    "_token",
)

#: Names that match the rules above but identify rather than authenticate.
#: An Azure application id or tenant id is public by design and is shown on
#: the integration screens, so masking it would break the UI while
#: protecting nothing.
NON_SECRET_FIELD_NAMES = frozenset(
    {
        "account_id",
        "app_id",
        "application_id",
        "auth_type",
        "client_id",
        "credential_type",
        "password_policy",
        "subscription_id",
        "tenant_id",
        "token_endpoint",
        "token_url",
    }
)

#: Prefixes on a DB-stored reference. Returning one leaks the Key Vault
#: secret name, so references are masked like the plaintext they stand for.
_REFERENCE_PREFIXES = ("keyvault:", "keyvault://", "encrypted:", "env:")


def normalize_field_name(name: Any) -> str:
    """Fold display-style keys ("Access Token", "client-secret") to snake_case."""
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def is_secret_field(
    name: Any, *, secret_names: frozenset[str] | set[str] = frozenset()
) -> bool:
    """True when a field of this name holds a credential.

    ``secret_names`` carries schema-declared fields (``format: password`` /
    ``writeOnly: true``) discovered by :func:`secret_fields_from_schema`, so a
    tool can mark a field secret under a name these rules would not guess.
    """
    normalized = normalize_field_name(name)
    if normalized in secret_names:
        return True
    if normalized in NON_SECRET_FIELD_NAMES:
        return False
    return normalized in SECRET_FIELD_NAMES or normalized.endswith(
        SECRET_FIELD_SUFFIXES
    )


def is_masked(value: Any) -> bool:
    """True for the sentinel a client echoes back in place of a secret."""
    return isinstance(value, str) and value.strip() == SECRET_MASK


def is_stored_reference(value: Any) -> bool:
    """True for a stored reference (``keyvault:``/``encrypted:``), not a value."""
    return isinstance(value, str) and value.startswith(_REFERENCE_PREFIXES)


def secret_fields_from_schema(schema: Any) -> set[str]:
    """Collect field names a JSON schema declares secret.

    Honours the two flags a tool-argument schema already uses to say "never
    read this back": ``{"format": "password"}`` and ``{"writeOnly": true}``.
    Walks ``properties``/``items``/``$defs`` and the composition keywords, so
    a nested or ``anyOf``-wrapped property is found too.
    """
    found: set[str] = set()

    def _declares_secret(field_schema: Any) -> bool:
        if not isinstance(field_schema, dict):
            return False
        if field_schema.get("format") == "password":
            return True
        if field_schema.get("writeOnly") is True:
            return True
        if field_schema.get("ui_type") == "password":
            return True
        return any(
            _declares_secret(variant)
            for key in ("anyOf", "oneOf", "allOf")
            for variant in (field_schema.get(key) or [])
        )

    def _walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
            return
        if not isinstance(node, dict):
            return
        properties = node.get("properties")
        if isinstance(properties, dict):
            for field_name, field_schema in properties.items():
                if _declares_secret(field_schema):
                    found.add(normalize_field_name(field_name))
                _walk(field_schema)
        for key in ("items", "additionalProperties", "$defs", "definitions"):
            _walk(node.get(key))
        for key in ("anyOf", "oneOf", "allOf"):
            _walk(node.get(key))

    _walk(schema)
    return found


def mask_secrets(
    config: Any,
    *,
    schema: Any = None,
    keep_references: bool = False,
    _secret_names: frozenset[str] | set[str] | None = None,
) -> Any:
    """Deep-copy ``config`` with every secret-typed value replaced by the sentinel.

    Empty values (``None``, ``""``) are left alone: "not configured" is not a
    secret, and a UI that rendered the sentinel for them would claim a
    credential exists where none does.

    ``keep_references`` passes ``keyvault:``/``encrypted:`` values through
    unmasked. Use it only where a response feeds a form that will be saved
    back and the reference has to survive the round trip (cloning an agent
    from a similar one); a reference is not a credential, but it does name a
    Key Vault secret, so masking it is the default.
    """
    secret_names = (
        _secret_names if _secret_names is not None else secret_fields_from_schema(schema)
    )

    def _recurse(value: Any) -> Any:
        return mask_secrets(
            value, keep_references=keep_references, _secret_names=secret_names
        )

    if isinstance(config, dict):
        masked: dict[Any, Any] = {}
        for key, value in config.items():
            if is_secret_field(key, secret_names=secret_names):
                if isinstance(value, (dict, list)):
                    # A secret-named container is still a container; mask the
                    # scalars inside rather than collapsing the shape.
                    masked[key] = _recurse(value)
                elif value in (None, "") or (
                    keep_references and is_stored_reference(value)
                ):
                    masked[key] = value
                else:
                    masked[key] = SECRET_MASK
            else:
                masked[key] = _recurse(value)
        return masked
    if isinstance(config, list):
        return [_recurse(item) for item in config]
    return config


def _lookup(record: dict[Any, Any], key: Any) -> Any:
    """Fetch ``key`` from ``record``, tolerating display-style key drift."""
    if key in record:
        return record[key]
    normalized = normalize_field_name(key)
    for stored_key, stored_value in record.items():
        if normalize_field_name(stored_key) == normalized:
            return stored_value
    return None


def unmask_secrets(incoming: Any, existing: Any) -> Any:
    """Restore masked fields in ``incoming`` from the stored ``existing`` record.

    A client that read a masked config and PUT it back must not overwrite the
    credential with the sentinel. Where the client sent the sentinel and the
    stored record has a value, the stored value wins; where the stored record
    has nothing, the field is dropped rather than persisted as ``__set__``.
    Everything else passes through untouched, so a genuinely edited secret is
    saved normally.
    """
    if isinstance(incoming, dict):
        existing_dict = existing if isinstance(existing, dict) else {}
        result: dict[Any, Any] = {}
        for key, value in incoming.items():
            stored = _lookup(existing_dict, key)
            if is_masked(value):
                if stored not in (None, ""):
                    result[key] = stored
                # else: drop -- never persist the sentinel as a credential.
                continue
            if isinstance(value, (dict, list)):
                result[key] = unmask_secrets(value, stored)
            else:
                result[key] = value
        return result
    if isinstance(incoming, list):
        existing_list = existing if isinstance(existing, list) else []
        return [
            unmask_secrets(
                item, existing_list[index] if index < len(existing_list) else None
            )
            for index, item in enumerate(incoming)
        ]
    return incoming


def find_secret_values(
    config: Any, *, schema: Any = None, allow_references: bool = False
) -> list[str]:
    """Paths of every secret-typed field still carrying a readable value.

    The assertion behind the "no secrets in a response" contract test: run it
    over a serialized response and it must come back empty.
    ``allow_references`` mirrors ``mask_secrets(keep_references=True)``.
    """
    secret_names = secret_fields_from_schema(schema)
    leaks: list[str] = []

    def _is_leak(key: Any, value: Any) -> bool:
        if not is_secret_field(key, secret_names=secret_names):
            return False
        if isinstance(value, (dict, list)) or value in (None, ""):
            return False
        if is_masked(value):
            return False
        return not (allow_references and is_stored_reference(value))

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                child = f"{path}.{key}" if path else str(key)
                if _is_leak(key, value):
                    leaks.append(child)
                else:
                    _walk(value, child)
        elif isinstance(node, list):
            for index, item in enumerate(node):
                _walk(item, f"{path}[{index}]")

    _walk(config, "")
    return leaks
