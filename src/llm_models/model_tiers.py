"""Per-agent model routing for the standalone export.

Trimmed mirror of agentbuilder-be ``src/llm_models/model_tiers.py``. The platform
resolves an agent's tier by querying ``model_catalog``; a standalone app has no
such table, so the export bakes ``model_name`` / ``model_category`` /
``reasoning_effort`` into ``template_config.json`` and this module works purely
from those values.

Keep ``_REASONING_FAMILIES`` and ``_SUPERVISOR_MODEL_PREFERENCE`` in sync with
the platform, or an agent will behave differently once exported.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

TIER_DEEP = "deep"
TIER_BASIC = "basic"

# model_catalog.model_category values that map to the deep-thinking tier.
DEEP_CATEGORIES = {"Deep Thinking", "Reasoning"}

# Reasoning-capable families reachable through the ROKGPT / Azure Foundry
# gateway. Chat-tuned variants (gpt-5-chat, ...) expose no reasoning API.
_REASONING_FAMILIES = (
    ("openai", re.compile(r"^(gpt-5|o[134])([.-]|$)")),
    ("anthropic", re.compile(r"^(anthropic[-_]+)?claude([.-]|$)")),
    ("deepseek", re.compile(r"^deepseek([.-]|$)")),
)

_VALID_REASONING_EFFORTS = {"minimal", "low", "medium", "high", "xhigh"}

# Transport check, deliberately separate from _REASONING_FAMILIES: a Claude
# model must use the Foundry route even when it is NOT treated as a reasoning
# model (thinking disabled, or a '-chat' variant the reasoning regex declines).
# The Azure-OpenAI deployments path serves no claude-* model and returns 404.
_ANTHROPIC_TRANSPORT_RE = re.compile(r"(^|[-_/])(anthropic|claude)([-_.]|$)")


def _is_claude(model_name: str | None) -> bool:
    """True when this deployment must go over the native Anthropic route."""
    if not model_name:
        return False
    return bool(_ANTHROPIC_TRANSPORT_RE.search(model_name.strip().lower()))

# Preference order for the supervisor's model when neither the workflow nor
# SUPERVISOR_DEFAULT_MODEL names one -- best first. Substring match on the
# lowercased model name; entries on one row rank equal (the newer version
# wins). A small variant ranks below every full-size model of any family.
# Same table as agentbuilder-be agentHandler._SUPERVISOR_MODEL_PREFERENCE.
_SUPERVISOR_MODEL_PREFERENCE = (
    ("claude-fable", "claude-mythos", "fable", "mythos"),
    ("claude-opus", "gpt-5"),
    ("o3", "claude-sonnet"),
    ("o1",),
    ("gpt-4.1",),
    ("gpt-4o",),
    ("claude",),
    ("gpt-4",),
    ("llama",),
)
_SMALL_MODEL_MARKERS = ("mini", "nano", "lite", "small", "haiku")


def tiers_enabled() -> bool:
    return os.getenv("ENABLE_DEEP_THINKING", "true").lower() in ("true", "1", "yes")


def show_thinking() -> bool:
    return os.getenv("SHOW_THINKING", "false").lower() in ("true", "1", "yes")


def reasoning_family(model_name: str | None) -> str | None:
    """Reasoning family ('openai' | 'anthropic' | 'deepseek'), or None."""
    if not model_name:
        return None
    name = model_name.strip().lower().replace(" ", "-")
    if "chat" in name:
        return None
    for family, pattern in _REASONING_FAMILIES:
        if pattern.match(name):
            return family
    return None


def is_reasoning_model(model_name: str | None) -> bool:
    return reasoning_family(model_name) is not None


def derive_tier(category: str | None) -> str:
    """Map a catalog category to a tier; unknown defaults to deep."""
    if category is None:
        return TIER_DEEP
    return TIER_DEEP if category in DEEP_CATEGORIES else TIER_BASIC


def reasoning_profile(
    model_name: str | None, tier: str, override_effort: str | None = None
) -> dict[str, Any] | None:
    """Reasoning params to apply, or None when the model cannot reason."""
    family = reasoning_family(model_name)
    if not family:
        return None
    normalized_override = (override_effort or "").strip().lower()
    if normalized_override in _VALID_REASONING_EFFORTS:
        effort = normalized_override
    else:
        effort = (
            "high"
            if tier == TIER_DEEP
            else os.getenv("BASIC_TIER_REASONING_EFFORT", "medium")
        )
    return {"reasoning_effort": effort, "family": family}


def _model_version(name: str) -> float:
    """``gpt-5.4`` -> 5.4, ``claude-opus-4-8`` -> 4.8; 0 when unversioned."""
    numbers = re.findall(r"\d+", name)
    if not numbers:
        return 0.0
    major = int(numbers[0])
    minor = int(numbers[1]) if len(numbers) > 1 and int(numbers[1]) < 100 else 0
    return major + minor / 100


def rank_model(name: str | None) -> tuple[int, float]:
    """Lower is better: (size and family tier, newer version first).

    The tier is 100 + family for a small variant (mini, nano, lite, small,
    haiku), so ``gpt-5.4-mini`` never outranks ``claude-sonnet`` or
    ``gpt-4.1``. Same as agentbuilder-be agentHandler._rank_model.
    """
    n = (name or "").lower().replace(" ", "-")
    if not n:
        return (999, 0)
    tier = next(
        (
            i
            for i, patterns in enumerate(_SUPERVISOR_MODEL_PREFERENCE)
            if any(p in n for p in patterns)
        ),
        len(_SUPERVISOR_MODEL_PREFERENCE),
    )
    small = any(s in n for s in _SMALL_MODEL_MARKERS)
    return (tier + (100 if small else 0), -_model_version(n))


def best_agent_model(model_names: list[str | None]) -> str | None:
    """The strongest model among the agents, or None when none are set."""
    names = [m for m in model_names if m]
    return min(names, key=rank_model) if names else None


# Context windows: same table and lookup as the platform (summarization
# trigger of the app's agents, and the metrics callback's context window).
# Context window (tokens) per model, matched on the NAME PREFIX of the
# lowercased model id; the longest matching prefix wins. Prefix rather than
# substring on purpose: a substring match let a two-character key like "o1"
# land anywhere inside an unrelated id, and it matched a family name buried in
# a longer unrelated one. A prefix is also what makes this table forward-
# compatible — a model the gateway starts serving tomorrow inherits its
# family's window from the shortest matching prefix (a new `gpt-5.6` picks up
# `gpt-5`, a new `claude-sonnet-4-7` picks up `claude-sonnet`) instead of
# silently dropping to the default.
#
# Drives the chat context-usage bar and, more importantly, the auto-
# summarization threshold in AgentBuilder (80% of this number). Under-stating
# a window makes long runs summarize early and lose fidelity for no reason;
# over-stating it overflows the model's real context before summarization
# fires. Under-stating is the safer error, so every family catch-all below is
# the SMALLEST window in that family.
#
# Anthropic figures are the published per-model context windows; note the
# 4.6-and-later generation moved to 1M while the 4.5-and-earlier generation
# (and Haiku 4.5) stayed at 200K, which is why "claude" alone cannot be 1M.
#
# None of these windows has been confirmed against the ROK gateway yet
# (CONTEXT-MANAGEMENT-GAPS-PLAN, BE-0 measures them). A measured correction is
# one line: change the row, or add the exact model id as its own row -- the
# longest prefix wins, and an exact row is never re-capped by the "-chat" rule
# below.
_MODEL_CONTEXT_WINDOWS = {
    # --- Anthropic: 1M generation -------------------------------------
    "claude-fable": 1_000_000,  # measured on the ROK gateway 2026-11-23 (BE-0)
    "claude-mythos": 1_000_000,
    "claude-opus-5": 1_000_000,  # measured on the ROK gateway 2026-11-23 (BE-0)
    "claude-opus-4-6": 1_000_000,  # measured on the ROK gateway 2026-11-23 (BE-0)
    "claude-opus-4-7": 1_000_000,
    "claude-opus-4-8": 1_000_000,
    "claude-sonnet-5": 1_000_000,  # measured on the ROK gateway 2026-11-23 (BE-0)
    "claude-sonnet-4-6": 1_000_000,  # measured on the ROK gateway 2026-11-23 (BE-0)
    # --- Anthropic: 200K generation -----------------------------------
    "claude-opus-4-1": 200_000,
    "claude-opus-4-5": 200_000,  # measured on the ROK gateway 2026-11-23 (BE-0)
    "claude-sonnet-4-5": 200_000,  # measured on the ROK gateway 2026-11-23 (BE-0)
    "claude-haiku": 200_000,  # measured on the ROK gateway 2026-11-23 (BE-0)
    # Family floors. A future claude-opus-4-9 or claude-sonnet-4-7 lands here
    # at 200K rather than at the default — conservative, and right for every
    # Claude model that is not explicitly listed above.
    "claude-opus": 200_000,
    "claude-sonnet": 200_000,
    "claude": 200_000,
    # --- OpenAI / Azure OpenAI ----------------------------------------
    # Chat-tuned variants are capped far below their reasoning siblings; the
    # cap is applied as a rule below rather than enumerated per version, so a
    # gpt-5.6-chat nobody has added yet still gets it.
    "gpt-chat": 128_000,
    "gpt-5": 400_000,  # bracketed by measurement, exact limit not stated
    "gpt-4.1": 1_047_576,  # measured on the ROK gateway 2026-11-23 (BE-0)
    "gpt-4o": 128_000,  # measured on the ROK gateway 2026-11-23 (BE-0)
    "gpt-4-turbo": 128_000,
    "gpt-4": 128_000,
    "gpt-35-turbo": 16_385,
    "gpt-3.5-turbo": 16_385,
    # o-series reasoning models. o1-mini is the exception in its family at
    # 128K, so it must sit ahead of the "o1" prefix.
    "o1-mini": 128_000,
    "o1": 200_000,  # measured on the ROK gateway 2026-11-23 (BE-0)
    "o3": 200_000,
    "o4": 200_000,
    # --- Meta ---------------------------------------------------------
    "llama-3.3": 131_072,  # measured on the ROK gateway 2026-11-23 (BE-0)
    "llama-3.1": 128_000,
    "llama-4": 128_000,
    "llama": 128_000,
    # --- DeepSeek (reachable via the Foundry route, see _REASONING_FAMILIES)
    "deepseek": 128_000,
}
_DEFAULT_CONTEXT_WINDOW = 128_000

# A chat-tuned variant ("-chat") is capped here regardless of what its family
# prefix says: gpt-5 reasoning models carry 400K, but gpt-5-chat and its
# siblings are 128K. Expressed as a rule so a future gpt-5.6-chat is capped
# without anyone remembering to add a row. Same signal reasoning_family()
# already uses to decide a '-chat' model cannot reason.
_CHAT_VARIANT_CONTEXT_WINDOW = 128_000

# Model names already reported as having no entry. A name is warned about
# once per process: this function runs on every agent build and on every
# metrics rollup, so an unguarded warning would repeat thousands of times a
# day and bury the one line that matters.
_WARNED_UNKNOWN_WINDOWS: set[str] = set()


def _normalize_model_name(model_name: str | None) -> str:
    """Lowercase id form of a model name, for prefix matching.

    Catalogs and gateways spell the same model several ways — "GPT 5.2 mini",
    "Anthropic claude-sonnet-4-6", "azure_openai/gpt-4o". Reduce all of them
    to the bare id so a prefix match is not defeated by the decoration.
    """
    name = (model_name or "").strip().lower().replace(" ", "-")
    if "/" in name:  # "provider/model" routing form
        name = name.rsplit("/", 1)[-1]
    for qualifier in ("anthropic-", "openai-", "azure-openai-", "meta-"):
        if name.startswith(qualifier):
            name = name[len(qualifier):]
            break
    return name


def _lookup_context_window(model_name: str | None) -> tuple[int, bool]:
    """(window, is_estimated) for a model name.

    ``is_estimated`` is True when the name matched no prefix at all and the
    default was applied — i.e. the number is a guess about a model this table
    has never heard of, not a published figure.
    """
    name = _normalize_model_name(model_name)
    if not name:
        return _DEFAULT_CONTEXT_WINDOW, True

    best_len = -1
    best_window = _DEFAULT_CONTEXT_WINDOW
    for prefix, window in _MODEL_CONTEXT_WINDOWS.items():
        if name.startswith(prefix) and len(prefix) > best_len:
            best_len = len(prefix)
            best_window = window

    if best_len >= 0:
        exact = best_len == len(name)
        if (
            not exact
            and "chat" in name.split("-")
            and best_window > _CHAT_VARIANT_CONTEXT_WINDOW
        ):
            return _CHAT_VARIANT_CONTEXT_WINDOW, False
        return best_window, False

    if name not in _WARNED_UNKNOWN_WINDOWS:
        _WARNED_UNKNOWN_WINDOWS.add(name)
        import logging

        logging.getLogger(__name__).warning(
            "No context window known for model %r; assuming %s tokens. Long "
            "runs on this model will auto-summarize at %s tokens, which is "
            "early if its real window is larger and too late if it is smaller. "
            "Add a prefix for it to _MODEL_CONTEXT_WINDOWS in "
            "src/llm_models/model_tiers.py.",
            model_name,
            _DEFAULT_CONTEXT_WINDOW,
            int(_DEFAULT_CONTEXT_WINDOW * 0.8),
        )
    return _DEFAULT_CONTEXT_WINDOW, True


def context_window_for_model(model_name: str | None) -> int:
    """Best-effort total context window (tokens) for a model name."""
    return _lookup_context_window(model_name)[0]


def context_window_is_estimated(model_name: str | None) -> bool:
    """True when the window above is the default, not a known figure."""
    return _lookup_context_window(model_name)[1]


# Largest single reply each model accepts: same table and lookup as the
# platform (test_standalone_model_output_length checks they are identical).
# Passed explicitly when a client is built, so the reply length never falls
# back to the bundled multiplexer's 4096 default. On the Responses API it is
# max_output_tokens (reasoning tokens included); on Claude, max_tokens
# (thinking budget included). EXACT names, not prefixes: a model missing here
# gets no ceiling from the app.
_MODEL_MAX_OUTPUT_TOKENS = {
    # Chat/completions (non-reasoning).
    "gpt-4.1": 32_768,
    "gpt-4.1-mini": 32_768,
    "gpt-4.1-nano": 32_768,
    "gpt-4o": 16_384,
    "gpt-4o-mini": 16_384,
    # Responses API (reasoning).
    "gpt-5": 128_000,
    "gpt-5-mini": 128_000,
    "gpt-5-nano": 128_000,
    "gpt-5.1": 128_000,
    "gpt-5.1-codex": 128_000,
    "gpt-5.1-codex-mini": 128_000,
    "gpt-5.1-codex-max": 128_000,
    "gpt-5.2": 128_000,
    "gpt-5.2-codex": 128_000,
    "gpt-5.4": 128_000,
    "gpt-5.4-mini": 128_000,
    "gpt-5.5": 128_000,
    "o1": 100_000,
    "o3-mini": 100_000,
    "o4-mini": 100_000,
    # Claude on the Foundry route.
    "claude-haiku-4-5": 64_000,
    "claude-sonnet-4-5": 64_000,
    "claude-opus-4-5": 64_000,
    "claude-sonnet-4-6": 128_000,
    "claude-opus-4-6": 128_000,
    "claude-opus-5": 128_000,
    "claude-opus-5-5": 128_000,
    "claude-opus-5-5-fast": 128_000,
    "claude-sonnet-5-5": 128_000,
    "claude-fable-5": 128_000,
}


def max_output_tokens_for_model(model_name: str | None) -> int | None:
    """The model's full output length, or None when not listed."""
    return _MODEL_MAX_OUTPUT_TOKENS.get(_normalize_model_name(model_name))


# Reply room the context guard keeps free, for the catalogue chat models with
# no row in _MODEL_MAX_OUTPUT_TOKENS (CONTEXT-MANAGEMENT-GAPS-PLAN, BE-6).
# Separate on purpose: that table is also the max_tokens the clients send and
# the model_catalog column, and these figures are the providers' published
# output lengths, not measured on the gateway. They are used only for window
# arithmetic (usable_input_tokens), never sent. EXACT names, like the table
# above; a measured correction is one line.
_MODEL_RESERVED_OUTPUT_TOKENS = {
    "claude-opus-4-1": 32_000,  # published by Anthropic, not measured on this gateway
    "llama-3.3-70b-instruct": 8_192,  # published by the host, not measured on this gateway
    "gpt-5-chat": 16_384,  # published by OpenAI, not measured on this gateway
    "gpt-5.2-chat": 16_384,  # published by OpenAI, not measured on this gateway
    "o1-mini": 65_536,  # published by OpenAI, not measured on this gateway
}


def reserved_output_tokens_for_model(model_name: str | None) -> int | None:
    """Tokens of the window kept for the reply: the model's output length
    (``max_output_tokens_for_model``), else its reserved-output row, else None."""
    listed = max_output_tokens_for_model(model_name)
    if listed:
        return listed
    return _MODEL_RESERVED_OUTPUT_TOKENS.get(_normalize_model_name(model_name))


def usable_input_tokens(model_name: str | None) -> int:
    """Room for the prompt: ``context_window - reserved output``. A model
    with no reserved entry reserves nothing."""
    window = context_window_for_model(model_name)
    reserved = reserved_output_tokens_for_model(model_name) or 0
    return window - reserved if window > reserved else window


def prompt_cache_key_for(agent_config: dict[str, Any]) -> str | None:
    """``agent:{id}:v{version}`` (``agent:{id}`` when the version is unknown):
    the same string as agentbuilder-be ``prompt_cache_key_for``, from the
    exported ``agent_id`` (and a version when the export carries one). One
    key per agent routes its calls to the same provider cache shard; an agent
    exported without an id gets none (CONTEXT-MANAGEMENT-GAPS-PLAN SA-4)."""
    def _plain(value: Any) -> bool:
        return isinstance(value, (int, str)) and not isinstance(value, bool) and str(value) != ""

    agent_id = (agent_config or {}).get("agent_id")
    if not _plain(agent_id):
        return None
    for key in ("version", "agent_version_number"):
        version = agent_config.get(key)
        if _plain(version):
            return f"agent:{agent_id}:v{version}"
    return f"agent:{agent_id}"


def apply_prompt_cache_key(llm: Any, agent_config: dict[str, Any], *, shared: Any = None) -> Any:
    """``llm`` with ``prompt_cache_key`` set when its class declares the field.

    Clients are cached per model and shared between agents, so when ``llm``
    is ``shared`` the key goes on a copy. ``APP_PROMPT_CACHE_KEY=false``
    leaves it unset. Never raises."""
    if llm is None:
        return llm
    try:
        from src.utility.memory_policy import env_bool

        if not env_bool("APP_PROMPT_CACHE_KEY", True):
            return llm
        if "prompt_cache_key" not in (getattr(type(llm), "model_fields", None) or {}):
            return llm
        key = prompt_cache_key_for(agent_config)
        if not key:
            return llm
        if shared is not None and llm is shared:
            llm = llm.model_copy()
        llm.prompt_cache_key = key
    except Exception:
        logger.debug("prompt_cache_key not applied", exc_info=True)
    return llm


def agent_model_name(agent_config: dict[str, Any]) -> str | None:
    """The model the builder picked for this agent, as baked by the export."""
    name = agent_config.get("model_name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return None


def _build_claude_llm(
    model_name: str,
    common: dict[str, Any],
    profile: dict[str, Any] | None,
    temperature: float,
):
    """Native Anthropic client for Claude, or None to keep the default LLM."""
    try:
        from src.llm_models.foundry_anthropic import (
            FoundryAnthropicChatLLM,
            thinking_budget_for_effort,
        )
    except ImportError:
        # App exported before Claude support shipped: keep the shared
        # default LLM rather than build a client that 404s on first use.
        logger.warning(
            "Model %s needs the native Anthropic client, which this app "
            "image predates. Falling back to the shared default LLM; "
            "redeploy the app to route Claude properly.",
            model_name,
        )
        return None
    kwargs = dict(common)
    if profile:
        kwargs["thinking_budget_tokens"] = thinking_budget_for_effort(
            profile["reasoning_effort"]
        )
        kwargs["expose_reasoning"] = show_thinking()
    else:
        kwargs["temperature"] = temperature
    return FoundryAnthropicChatLLM(**kwargs)


def _build_openai_reasoning_llm(
    model_name: str, common: dict[str, Any], profile: dict[str, Any]
):
    """Reasoning client for an OpenAI-family model.

    Returns None when this image's aos-multiplexer predates the reasoning
    client — the caller then falls through to plain chat rather than failing
    the agent.
    """
    try:
        from aos_multiplexer import ReasoningResponsesChatLLM as reasoning_cls
    except ImportError:
        # multiplexer < 0.4 has no reasoning client. Degrade to plain chat
        # rather than failing the agent, but say so — otherwise a reasoning
        # model looks configured while silently never producing thinking.
        logger.warning(
            "Model %s is reasoning-capable but this image ships a "
            "aos-multiplexer without ReasoningResponsesChatLLM (needs "
            ">=0.4). Falling back to plain chat; 'thinking' will stay empty.",
            model_name,
        )
        return None
    kwargs: dict[str, Any] = {
        **common,
        "reasoning_effort": profile["reasoning_effort"],
        "expose_reasoning": show_thinking(),
    }
    responses_version = os.getenv("ROCKGPT_RESPONSES_API_VERSION")
    if responses_version:
        kwargs["responses_api_version"] = responses_version
    return reasoning_cls(**kwargs)


def build_agent_llm(agent_config: dict[str, Any], temperature: float = 0.1):
    """Build the LLM for one agent's selected model, or None to fall back.

    Returns None whenever routing is impossible (no model recorded, or ROKGPT
    env credentials absent) so callers keep the shared default LLM.
    """
    model_name = agent_model_name(agent_config)
    if not model_name:
        return None

    api_base = os.environ.get("ROKGPT_API_BASE")
    api_key = os.environ.get("ROKGPT_API_KEY")
    if not (api_base and api_key):
        return None

    tier = (
        derive_tier(agent_config.get("model_category")) if tiers_enabled() else TIER_BASIC
    )
    profile = reasoning_profile(
        model_name, tier, agent_config.get("reasoning_effort")
    )
    common = {
        "api_base": api_base,
        "deployment_name": model_name,
        "api_version": os.environ.get("ROKGPT_API_VERSION", "2024-10-21"),
        "api_key_raw": api_key,
    }
    # Every family: the bundled multiplexer's 4096 default cut long replies.
    max_tokens = max_output_tokens_for_model(model_name)
    if max_tokens:
        common["max_tokens"] = max_tokens

    if _is_claude(model_name):
        # Claude is not served on the Azure-OpenAI deployments path (404) — it
        # only exists on the gateway's Foundry route in native Anthropic
        # schema. This branch is taken whether or not thinking is enabled, so
        # a claude agent can never fall through to MsalChatLLM below.
        return _build_claude_llm(model_name, common, profile, temperature)

    if profile and profile.get("family") == "openai":
        reasoning_llm = _build_openai_reasoning_llm(model_name, common, profile)
        if reasoning_llm is not None:
            return reasoning_llm

    from aos_multiplexer.msal_provider import MsalChatLLM

    # Reasoning models reject a custom temperature; non-reasoning ones need it.
    if profile is None:
        common["temperature"] = temperature
    return MsalChatLLM(**common)
