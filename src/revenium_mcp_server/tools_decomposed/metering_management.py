"""Consolidated AI metering management tool following MCP best practices.

This module consolidates enhanced_metering_tools.py into a single tool with unified architecture,
following the proven alert/source/customer/product/workflow management template.
"""

import asyncio
import hashlib
import json
import re
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
    cast,
)

if TYPE_CHECKING:
    from ..analytics.paging import PageInfo
    from ..auth.tenant_context import TenantContext
from loguru import logger

from mcp.types import TextContent, ImageContent, EmbeddedResource

from ..auth import AuthenticationError, auth_mode
from ..client import ReveniumAPIError, ReveniumClient
from ..agent_friendly import UnifiedResponseFormatter
from ..auth.tenant_scope import TenantScope, tenant_scope
from ..common.platform_paging import PLATFORM_MAX_PAGE_SIZE
from ..common.tool_surface import public_tool_for, tool_call
from ..common.tenant_scoped_store import TenantScopedStore
from ..common.usage_submission import (
    SEND_USAGE_INSTEAD,
    SUBMISSION_UNAVAILABLE_NOTE,
    nothing_runs_sentence,
    refuse_metering_write_without_metering_key,
    submission_text,
    without_refused_metering_writes,
)
from ..common.validation import (
    MAX_PAGE_INDEX,
    refuse_arguments_the_action_ignores,
    validate_pagination_params,
)
from ..endpoint_registry import configured_api_base_url, get_endpoint_path
from .unified_tool_base import ToolBase
from ..common.error_handling import (
    ErrorCodes,
    ToolError,
    api_error_refusal,
    create_structured_validation_error,
    create_structured_missing_parameter_error,
    raise_refusal,
)

# Performance monitoring removed - infrastructure monitoring handled externally
from ..core.response_cache import response_cache, cache_response
from ..introspection.metadata import ToolType, ToolCapability, ToolDependency, DependencyType
from ..trace_fields import extract_trace_fields
from ..common.money import render_exact_dollars


# Import Prometheus metrics if available
# Prometheus metrics removed - infrastructure monitoring handled externally


# Provider allowlist enforced on the submit_ai_transaction write path. It
# exists so arbitrary strings (typos included) cannot be persisted and then
# silently dropped by downstream analytics aggregation.
#
# The accepted set is the union of this static baseline and the provider names
# the platform's own AI-model catalog reports for the calling tenant (resolved
# by _prime_provider_validation), so the write path can never be narrower than
# what get_supported_providers advertises or what _handle_validate_model_provider
# greenlights. The baseline is also the fallback whenever the catalog cannot be
# fetched, which is why it enumerates the catalog names known at authoring time
# alongside the original documented enum rather than relying on the live fetch
# alone.
#
# Names are stored lower-case; every comparison uses provider.strip().lower()
# (the API persists upper-case but the docs and the catalog use lower-case).
_STATIC_PROVIDER_BASELINE: FrozenSet[str] = frozenset(
    {
        # Originally documented enum — kept for backward compatibility even
        # though several of these do not appear in the catalog today.
        "anthropic",
        "azure",
        "cohere",
        "google",
        "groq",
        "mistral",
        "openai",
        "together",
        # Provider names reported by the AI-model catalog.
        "azure_ai",
        "bedrock",
        "bedrock_mantle",
        "chatgpt",
        "databricks",
        "dataforseo",
        "exa_ai",
        "fal_ai",
        "gemini",
        "gmi",
        "google_pse",
        "novita",
        "openrouter",
        "parallel_ai",
        "perplexity",
        "serper",
        "tavily",
        "tencent",
        "vertex_ai",
        "vertex_ai-language-models",
        "vertex_ai-mistral_models",
        "watsonx",
    }
)

# A handful of representative names for rejection messages. The message must
# not enumerate the accepted set: it changes with the catalog, and steering the
# caller to the live listing action keeps the two from drifting apart again.
_PROVIDER_MESSAGE_EXAMPLES = ("openai", "anthropic", "bedrock", "gemini", "vertex_ai")

# Actions whose validation consults the provider allowlist. Only these refresh
# the catalog cache, so read-only actions never pay for the extra call.
_PROVIDER_VALIDATING_ACTIONS: FrozenSet[str] = frozenset({"submit_ai_transaction", "validate"})

_PROVIDER_CATALOG_TTL_SECONDS = 600

# Size of the model-listing scan _fetch_catalog_providers falls back to when the
# catalog's providers endpoint is unavailable, and of the one page
# get_supported_providers reads. A larger size is served as the platform's page
# cap anyway, so the scan only ever observes the first page. Providers beyond it are covered by
# _STATIC_PROVIDER_BASELINE and, for anything the platform added later, by the
# on-miss targeted lookup in _provider_priced_by_catalog — which filters
# server-side and therefore does not depend on where a provider's models happen
# to fall in the listing.
_PROVIDER_CATALOG_PAGE_SIZE = PLATFORM_MAX_PAGE_SIZE

# The catalog is fetched with the caller's own credentials and scoped to the
# caller's team, so the cache is keyed per tenant: one worker process serves
# many tenants in hosted mode and a process-wide entry would hand the first
# caller's catalog to everyone else inside the TTL window. The key is derived
# from the client rather than from the calling instance — an instance-identity
# key is a shape this repo has already paid for once (see the key-derivation
# notes in core/response_cache.py).
_ProviderCatalogKey = Tuple[str, str]
_provider_catalog_cache: Dict[_ProviderCatalogKey, Dict[str, Any]] = {}
_provider_catalog_lock = asyncio.Lock()

# The membership tests below are synchronous and have no client in hand, so the
# refresh binds the current request's cache key here for them to read. Each MCP
# request runs in its own task and therefore its own context copy, which is what
# keeps one request from reading another tenant's binding.
_provider_catalog_key_var: ContextVar[Optional[_ProviderCatalogKey]] = ContextVar(
    "metering_provider_catalog_key", default=None
)


def _provider_catalog_key(client: ReveniumClient) -> _ProviderCatalogKey:
    """Cache identity for a client: the upstream it talks to, and who it talks as.

    ``team_id`` is the discriminator that actually varies per tenant — the
    catalog request carries it as a query parameter, so two teams can legitimately
    see different model listings. ``base_url`` is paired with it because the same
    team id in two deployments is two unrelated catalogs. Neither the credential
    nor the user is part of the key: they do not change what the catalog returns,
    and keeping them out means one tenant's repeat callers still share a fetch.
    """

    def _attr(name: str) -> str:
        try:
            value = getattr(client, name)
        except Exception:
            return ""
        return str(value) if value is not None else ""

    return (_attr("base_url"), _attr("team_id"))


async def _fetch_catalog_providers(client: ReveniumClient) -> FrozenSet[str]:
    """Read the provider names the platform's AI-model catalog reports.

    The catalog's providers endpoint answers this authoritatively in a single
    call, so it is tried first; the one-page model scan below remains as the
    fallback for an upstream that does not serve that path yet.

    Returns an empty set when neither read works — the caller falls back to
    _STATIC_PROVIDER_BASELINE, so a catalog outage can never reject a
    transaction that would otherwise have been accepted.
    """
    try:
        # Typed as the wire shape rather than the client's annotation: a bare JSON
        # array is what the endpoint documents, but anything else (a HAL page, a
        # problem document) would contribute its keys as provider names, so an
        # unexpected shape is treated as unusable and handed to the scan below.
        provider_names: Any = await client.get_ai_model_providers()
        if isinstance(provider_names, (list, tuple)):
            return frozenset(
                name.strip().lower()
                for name in provider_names
                if isinstance(name, str) and name.strip()
            )
        logger.warning(
            "AI model provider list came back as "
            f"{type(provider_names).__name__}, expected an array"
        )
    except Exception as exc:
        logger.warning(f"Could not read the AI model provider list: {exc}")

    try:
        response = await client.get_ai_models(page=0, size=_PROVIDER_CATALOG_PAGE_SIZE)
        models = response.get("_embedded", {}).get("aIModelResourceList", [])
        providers = {
            model["provider"].strip().lower()
            for model in models
            if isinstance(model, dict)
            and isinstance(model.get("provider"), str)
            and model["provider"].strip()
        }
        return frozenset(providers)
    except Exception as exc:
        logger.warning(f"Could not read providers from the AI model catalog: {exc}")
        return frozenset()


def _prune_expired_catalog_entries(now: float) -> None:
    """Drop entries past their TTL so the per-tenant key space cannot grow unbounded."""
    for key in [
        key
        for key, entry in _provider_catalog_cache.items()
        if (now - entry["fetched_at"]) >= _PROVIDER_CATALOG_TTL_SECONDS
    ]:
        del _provider_catalog_cache[key]


async def _refresh_provider_catalog(client: ReveniumClient) -> FrozenSet[str]:
    """Refresh this client's catalog-provider cache entry, honoring the TTL.

    Also binds the entry's key for the synchronous membership tests, so callers
    must reach the accepted set through here (or through
    _prime_provider_validation) rather than reading the cache directly.

    A fetch that yields nothing (failure or an empty catalog) stamps the entry so
    the next caller does not retry immediately, but leaves any previously fetched
    names in place — one transient error must not narrow the accepted set
    mid-session.
    """
    key = _provider_catalog_key(client)
    _provider_catalog_key_var.set(key)
    async with _provider_catalog_lock:
        now = time.monotonic()
        entry = _provider_catalog_cache.get(key)
        if entry is not None and (now - entry["fetched_at"]) < _PROVIDER_CATALOG_TTL_SECONDS:
            return cast(FrozenSet[str], entry["providers"])

        previous = cast(FrozenSet[str], entry["providers"]) if entry is not None else frozenset()
        providers = await _fetch_catalog_providers(client)
        _prune_expired_catalog_entries(now)
        _provider_catalog_cache[key] = {
            "fetched_at": now,
            "providers": providers or previous,
        }
        return cast(FrozenSet[str], _provider_catalog_cache[key]["providers"])


def _cached_catalog_providers() -> FrozenSet[str]:
    """Catalog names cached for the tenant bound to the current request context.

    Deliberately does not re-check the TTL: the refresh at the top of the request
    already guaranteed freshness, and expiring mid-request would silently narrow
    the accepted set and reject a transaction that was valid moments earlier.
    """
    key = _provider_catalog_key_var.get()
    if key is None:
        return frozenset()
    entry = _provider_catalog_cache.get(key)
    if entry is None:
        return frozenset()
    return cast(FrozenSet[str], entry["providers"])


def _accepted_providers() -> FrozenSet[str]:
    """Provider names accepted on the write path, lower-case."""
    return _STATIC_PROVIDER_BASELINE | _cached_catalog_providers()


def _is_accepted_provider(provider: str) -> bool:
    """Case- and whitespace-insensitive membership test for the write path.

    Synchronous, so it can serve both validation paths. It answers from the
    baseline plus whatever _prime_provider_validation already resolved for this
    request — including a provider confirmed by the targeted lookup — and never
    performs I/O of its own.
    """
    return provider.strip().lower() in _accepted_providers()


def _remember_catalog_provider(key: _ProviderCatalogKey, provider: str) -> None:
    """Record a provider the catalog confirmed, for this tenant only.

    Only hits are recorded. Caching a miss would keep rejecting a provider for
    the rest of the TTL window even after the platform started pricing it.
    """
    entry = _provider_catalog_cache.get(key)
    if entry is None:
        _provider_catalog_cache[key] = {
            "fetched_at": time.monotonic(),
            "providers": frozenset({provider}),
        }
        return
    entry["providers"] = cast(FrozenSet[str], entry["providers"]) | {provider}


async def _provider_priced_by_catalog(client: ReveniumClient, provider: str) -> bool:
    """Ask the catalog directly whether it prices any model for this provider.

    The provider list the write path validates against can lag the catalog: the
    fallback scan only ever sees the first page (see _PROVIDER_CATALOG_PAGE_SIZE),
    and either read is at most one TTL window old. Without this lookup a provider
    the catalog prices would be rejected on the write path. The listing endpoint
    filters by provider server-side, so a single one-model page settles the
    question no matter where those models fall in the unfiltered listing.

    Returns False on any failure — the caller then falls back to the structured
    rejection, which is the behaviour that existed before this lookup.
    """
    try:
        response = await client.get_ai_models(page=0, size=1, provider=provider)
        models = response.get("_embedded", {}).get("aIModelResourceList", []) or []
        if models:
            return True
        total = response.get("page", {}).get("totalElements", 0)
        return isinstance(total, int) and total > 0
    except Exception as exc:
        logger.warning(f"Provider lookup against the AI model catalog failed: {exc}")
        return False


async def _prime_provider_validation(client: ReveniumClient, provider: Any) -> None:
    """Resolve the accepted provider set for this request, before any validator runs.

    Both validation paths (the async pipeline and the synchronous fast path) test
    membership without a client in hand, so the one place that has one does the
    I/O up front: refresh the tenant's catalog entry, and — only when the
    submitted value is not already accepted — confirm it with a targeted lookup.
    A confirmed provider is remembered for the tenant, so the validators reach
    the same verdict whichever path they take and no rejection is emitted before
    the catalog has had its say.
    """
    await _refresh_provider_catalog(client)
    if not isinstance(provider, str) or not provider.strip():
        return
    if _is_accepted_provider(provider):
        return
    normalized = provider.strip().lower()
    if await _provider_priced_by_catalog(client, normalized):
        _remember_catalog_provider(_provider_catalog_key(client), normalized)


def _invalid_provider_message(provider: str) -> str:
    """Rejection text: a few examples plus the steer to the live listing."""
    return (
        f"Invalid provider '{provider}'. Examples: "
        f"{', '.join(_PROVIDER_MESSAGE_EXAMPLES)}. "
        "Use get_supported_providers() to list valid providers."
    )


# BACK-3084 / BACK-3005: AI model price pins.
#
# `priceOverridden` and `priceOverrideReason` are READ-ONLY BY PLATFORM DESIGN.
# `AIModelResource` declares both with `Schema.AccessMode.READ_ONLY` and
# `@JsonView(Views.Read::class)`: a pin lives on a *global* model row shared by
# every tenant and is stamped by a platform operator
# (`revctl ai-model override set`, `AIModelService.stampOverride`), never
# through the API — the model endpoints authorise against the caller's own
# organization, so a tenant may not pin a row it shares. The two fields the
# API-drift report saw on the POST/PUT request schemas are readme.io
# write-view artifacts of the same read-only properties, not writable inputs.
#
# Consequence for this file: RENDER them, never accept them. The MCP exposes no
# AI-model write action at all (client.py only GETs
# /profitstream/v2/api/sources/ai/models), and
# tests/unit/test_metering_ai_model_price_override.py pins that. Do not add one
# that forwards either field.

# A server that predates BACK-3005 sends neither field. That is NOT the same
# answer as `priceOverridden: false`, so it must never render as "no": a cost
# figure reconciled against an invoice needs to know the difference between
# "this price tracks upstream" and "this server cannot tell you".
_PRICE_PIN_UNAVAILABLE = "unavailable (not reported by this server)"
_PRICE_PIN_NOT_OVERRIDDEN = "no (tracks upstream pricing)"
_PRICE_PIN_NO_REASON = "no reason recorded"


def _format_price_pin(model: Any) -> str:
    """Render one model's price-pin status for the AI model listings.

    Only a real boolean is an answer. `True` renders `yes - <reason>`, `False`
    renders the "no" wording, and EVERYTHING ELSE — absent, null, or any
    non-boolean the platform might send — renders the "unavailable" wording.
    That last clause is deliberate rather than defensive: these rows arrive
    straight off the HAL payload with no field coercion, so a string `"false"`
    is truthy in Python and would otherwise be rendered as a pinned price. The
    reason text is only ever printed alongside a boolean `True`; a reason
    attached to an uninterpretable flag says nothing a caller can rely on.
    """
    if not isinstance(model, dict):
        return _PRICE_PIN_UNAVAILABLE
    overridden = model.get("priceOverridden")
    if overridden is True:
        reason = model.get("priceOverrideReason")
        reason_text = str(reason).strip() if reason is not None else ""
        return f"yes - {reason_text or _PRICE_PIN_NO_REASON}"
    if overridden is False:
        return _PRICE_PIN_NOT_OVERRIDDEN
    if overridden is not None:
        logger.debug(
            "priceOverridden is not a boolean; rendering the price pin as "
            "unavailable",
            model_id=model.get("id"),
            price_overridden_repr=repr(overridden),
        )
    return _PRICE_PIN_UNAVAILABLE


_COST_DECIMALS = 6
_PRICE_PER_1K_DECIMALS = 4
_PRICE_PER_TOKEN_DECIMALS = 2


def _format_cost(amount: Any) -> str:
    return render_exact_dollars(amount, _COST_DECIMALS)


def _format_price_per_1k_tokens(price_per_token: float) -> str:
    return f"{render_exact_dollars(1000 * price_per_token, _PRICE_PER_1K_DECIMALS)} per 1K tokens"


def _catalog_providers(entries: List[Dict[str, Any]]) -> List[str]:
    """The distinct, non-blank providers of catalog rows, in catalog order."""
    providers: List[str] = []
    for entry in entries:
        provider = entry.get("provider") or ""
        if isinstance(provider, str) and provider.strip() and provider not in providers:
            providers.append(provider)
    return providers


def _format_cost_estimate(
    catalog_model: Dict[str, Any], input_tokens: int, output_tokens: int
) -> str:
    input_cost_per_token = float(catalog_model.get("inputCostPerToken", 0))
    output_cost_per_token = float(catalog_model.get("outputCostPerToken", 0))
    input_cost = input_tokens * input_cost_per_token
    output_cost = output_tokens * output_cost_per_token

    text = "# 💰 **Transaction Cost Estimate**\n\n"
    text += f"**Model**: {catalog_model.get('name')} ({catalog_model.get('provider')})\n\n"
    text += "### **Token Usage**\n"
    text += f"- **Input Tokens**: {input_tokens:,}\n"
    text += f"- **Output Tokens**: {output_tokens:,}\n"
    text += f"- **Total Tokens**: {input_tokens + output_tokens:,}\n\n"
    text += "### **Cost Breakdown**\n"
    text += (
        f"- **Input Cost**: {input_tokens:,} × {_format_price_per_token(input_cost_per_token)}"
        f" = **{_format_cost(input_cost)}**\n"
    )
    text += (
        f"- **Output Cost**: {output_tokens:,} × {_format_price_per_token(output_cost_per_token)}"
        f" = **{_format_cost(output_cost)}**\n"
    )
    text += f"- **Total Cost**: **{_format_cost(input_cost + output_cost)}**\n\n"

    if input_tokens > 0:
        text += "### **Reference Rates**\n"
        text += f"- **Input**: {_format_price_per_1k_tokens(input_cost_per_token)}\n"
        text += f"- **Output**: {_format_price_per_1k_tokens(output_cost_per_token)}\n\n"

    text += submission_text(
        "**💡 Ready to submit**: Use `submit_ai_transaction()` with these parameters",
        f"**To meter this usage**: {SEND_USAGE_INSTEAD}",
    )
    return text


def _unpriced_estimate_refusal(
    tool_name: str, model: str, provider: str, name_matches: List[Dict[str, Any]]
) -> str:
    """Why no estimate exists for a pair the catalog read did not price."""
    if not name_matches:
        search = tool_call(tool_name, "search_ai_models", query=model)
        return (
            f"**Model not in catalog**: {model} ({provider})\n\n"
            f"`{model}` is not in the AI model catalog for this tenant, so its cost "
            "cannot be estimated. The catalog was read successfully - this is an "
            "unknown model name, not a service failure.\n\n"
            f"**Tip**: Use `{search}` to find the name the catalog uses."
        )
    listed = ", ".join(f"`{p}`" for p in sorted(_catalog_providers(name_matches)))
    validate = tool_call(tool_name, "validate_model_provider", model=model, provider=provider)
    return (
        f"**Model/provider not in catalog**: {model} ({provider})\n\n"
        f"The AI model catalog carries `{model}`, but not for provider `{provider}` - "
        f"it lists {listed or 'no provider'}. The pair is unpriced, so its cost cannot "
        f"be estimated.\n\n**Tip**: Use `{validate}` after correcting the provider."
    )


def _format_price_per_token(price: Any) -> str:
    """A catalog price as "$X/token", plain decimals at any magnitude; n/a when the row has none."""
    if isinstance(price, str):
        try:
            price = float(price)
        except ValueError:
            return "n/a"
    rendered = render_exact_dollars(price, _PRICE_PER_TOKEN_DECIMALS)
    return "n/a" if rendered == "n/a" else f"{rendered}/token"


def _token_count(value: Any) -> Optional[int]:
    """A band bound as a whole number of tokens, or None when it is not one."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _prompt_size_range(band: Dict[str, Any]) -> str:
    """Which prompt sizes a band covers: larger than abovePromptTokens, at most throughPromptTokens.

    A bound that cannot be read as a whole number is named as not given rather
    than printed, and a band with neither bound readable says so.
    """
    above = _token_count(band.get("abovePromptTokens"))
    through = band.get("throughPromptTokens")
    ceiling = _token_count(through)
    if above is None:
        if ceiling is not None:
            return f"prompts through {ceiling:,} tokens, lower bound not given"
        return "prompt sizes not given"
    # The platform's pricing sync stores a band starting at the first token as -1.
    starts_at_first_token = above < 0
    if starts_at_first_token:
        if ceiling is not None:
            return f"prompts of at most {ceiling:,} tokens"
        return "every prompt" if through is None else "prompt sizes not given"
    if ceiling is not None:
        return f"prompts above {above:,} through {ceiling:,} tokens"
    if through is None:
        return f"prompts above {above:,} tokens"
    return f"prompts above {above:,} tokens, upper bound not given"


def _context_price_bands(model: Dict[str, Any], indent: str = "") -> str:
    """One bullet per contextPricing band; nothing when the model bills every prompt at its ordinary prices."""
    context_pricing = model.get("contextPricing")
    bands = context_pricing.get("bands") if isinstance(context_pricing, dict) else None
    if not isinstance(bands, list):
        return ""
    return "".join(
        f"{indent}- Long-prompt price ({_prompt_size_range(band)}): "
        f"Input {_format_price_per_token(band.get('inputCostPerToken'))}, "
        f"Output {_format_price_per_token(band.get('outputCostPerToken'))}\n"
        for band in bands
        if isinstance(band, dict)
    )


def _ai_model_row(model: Dict[str, Any]) -> str:
    """One AI catalog listing row: name, per-token prices, the price-pin status and any long-prompt prices.

    BACK-3084: a pinned price does not track the upstream rate card, so a cost
    figure built on it is only defensible if the pin is visible.
    """
    name = model.get("name", "Unknown")
    input_cost = _format_price_per_token(model.get("inputCostPerToken", "N/A"))
    output_cost = _format_price_per_token(model.get("outputCostPerToken", "N/A"))
    return (
        f"- **{name}** (Input: {input_cost}, Output: {output_cost}, "
        f"Price pinned: {_format_price_pin(model)})\n"
        f"{_context_price_bands(model, indent='  ')}"
    )


# The three answers an AI model listing can owe its caller, decided before any
# listing text is built. `ReveniumClient._extract_embedded_data` answers `[]`
# for every shape it does not recognise, so an `_embedded` block carrying no
# list value is indistinguishable from an empty catalog once it has run — and
# rendering a reshaped upstream response as a valid empty listing (worse, with
# a non-zero `page.totalElements` printed beside zero rows) is a wrong answer
# that reads like a real one. Classify the envelope first, then extract.
_AI_MODEL_ENVELOPE_ABSENT = "absent"
_AI_MODEL_ENVELOPE_MALFORMED = "malformed"
_AI_MODEL_ENVELOPE_COLLECTION = "collection"


def _classify_ai_model_envelope(response: Any) -> str:
    """Say which of the three answers an AI model catalog response supports."""
    if not isinstance(response, dict) or "_embedded" not in response:
        return _AI_MODEL_ENVELOPE_ABSENT
    embedded = response["_embedded"]
    if isinstance(embedded, dict) and any(
        isinstance(value, list) for value in embedded.values()
    ):
        return _AI_MODEL_ENVELOPE_COLLECTION
    return _AI_MODEL_ENVELOPE_MALFORMED


def _malformed_ai_model_envelope_error(response: Any, action: str) -> ToolError:
    """Structured error for an `_embedded` block that holds no collection."""
    embedded = response.get("_embedded") if isinstance(response, dict) else None
    observed = (
        sorted(embedded.keys()) if isinstance(embedded, dict) else type(embedded).__name__
    )
    return ToolError(
        message=(
            "The AI model catalog response is malformed: its `_embedded` block "
            "contains no model collection, so no catalog could be read. This is "
            "not an empty catalog - nothing was returned that could be counted."
        ),
        error_code=ErrorCodes.API_ERROR,
        field="_embedded",
        value=observed,
        suggestions=[
            "Retry the call - a reshaped or truncated response is usually transient",
            "If it persists, the upstream model listing has changed shape and the "
            f"`{action}` renderer needs updating rather than the call retried",
            "Do not read this as 'no models exist' - the catalog size is unknown here",
        ],
    )


def _empty_ai_model_page_note(page_info: Any) -> str:
    """Name the reported catalog total when a page came back with no rows.

    A page that returns no rows while `page.totalElements` reports thousands is
    a paging answer, not a catalog size — printing the total beside zero rows
    reads as a catalog that vanished.
    """
    total = page_info.get("totalElements") if isinstance(page_info, dict) else None
    if not isinstance(total, int) or total <= 0:
        return ""
    return (
        f"\n\nThe catalog reports **{total}** models in total, so this page is "
        "past the end of the results or was filtered empty upstream - the total "
        "is not the number of models on this page. Retry with `page: 0`."
    )


PROMETHEUS_METRICS_AVAILABLE = False

# Accepted transaction_id formats. The backend silently drops ids it does not
# recognize, so anything outside this whitelist must be rejected at the MCP
# boundary — otherwise submit returns "submitted" while the row never lands
# in the analytics pipeline.
#   - Internal: emitted by _generate_transaction_id (`tx_` + 12 lowercase hex)
#   - UUID:     standard 8-4-4-4-12 dashed form, case-insensitive
#   - UUID:     bare 32-char hex form, case-insensitive
# NOTE: intentionally case-sensitive — _generate_transaction_id always produces lowercase hex; uppercase tx_ ids are rejected by design.
_TX_ID_INTERNAL_RE = re.compile(r"^tx_[0-9a-f]{12}$")
_TX_ID_UUID_DASHED_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_TX_ID_UUID_BARE_RE = re.compile(r"^[0-9a-f]{32}$", re.IGNORECASE)

# Mapping from MCP argument names (snake_case) to completions API filter param names (camelCase).
# Used to build API query params for all three completions call sites.
# Verified 2026-08-28 against hypercurrent origin/develop
# AICompletionMetricController.list ("/completions"), which binds query, teamId,
# type, a Pageable and an AICompletionSearchParams @ParameterObject. Every name
# below is a field of that params class except operation_type -> operationType,
# which the endpoint does not yet declare; that is a gap on the API side, tracked
# by BACK-2782, not a name invented here.
_COMPLETIONS_FILTER_PARAM_MAP: Dict[str, str] = {
    # Date range (biggest performance win — avoids full-table scans)
    "start_date": "startDate",
    "end_date": "endDate",
    # Server-side free-text search: exact match on trace/transaction ID first,
    # falling back to partial match across agent, model, provider, error
    # reason and subscriber email.
    "query": "query",
    # Identity / tracing
    "transaction_id": "transactionId",
    "trace_id": "traceId",
    "trace_type": "traceType",
    "trace_name": "traceName",
    "agent": "agent",
    # Cost / performance ranges
    "total_cost_min": "totalCostMin",
    "total_cost_max": "totalCostMax",
    "request_duration_min": "requestDurationMin",
    "request_duration_max": "requestDurationMax",
    # Entity filters
    "organization_name": "organizationName",
    "subscriber_id": "subscriberId",
    "subscriber_email": "subscriberEmail",
    "subscription_id": "subscriptionId",
    "product_id": "productId",
    "credential_name": "credentialName",
    # Model / provider
    "provider": "provider",
    "model": "model",
    "model_source": "modelSource",
    # Token count ranges
    "input_token_count_min": "inputTokenCountMin",
    "input_token_count_max": "inputTokenCountMax",
    "output_token_count_min": "outputTokenCountMin",
    "output_token_count_max": "outputTokenCountMax",
    "reasoning_token_count_min": "reasoningTokenCountMin",
    "reasoning_token_count_max": "reasoningTokenCountMax",
    "cached_token_count_min": "cachedTokenCountMin",
    "cached_token_count_max": "cachedTokenCountMax",
    "total_token_count_min": "totalTokenCountMin",
    "total_token_count_max": "totalTokenCountMax",
    # Token cost ranges
    "input_token_cost_min": "inputTokenCostMin",
    "input_token_cost_max": "inputTokenCostMax",
    "output_token_cost_min": "outputTokenCostMin",
    "output_token_cost_max": "outputTokenCostMax",
    # Streaming performance
    "time_to_first_token_min": "timeToFirstTokenMin",
    "time_to_first_token_max": "timeToFirstTokenMax",
    "mediation_latency_min": "mediationLatencyMin",
    "mediation_latency_max": "mediationLatencyMax",
    # Quality / config
    "temperature_min": "temperatureMin",
    "temperature_max": "temperatureMax",
    "response_quality_score_min": "responseQualityScoreMin",
    "response_quality_score_max": "responseQualityScoreMax",
    "stop_reason": "stopReason",
    "task_type": "taskType",
    "system_fingerprint": "systemFingerprint",
    # Operational
    "operation_type": "operationType",
    "environment": "environment",
    "error_reason": "errorReason",
    # Scope of coding-assistant records (Claude Code, Gemini CLI, and similar).
    # See _DEFAULT_INCLUDE_CODING_ASSISTANTS for the default and its reasoning.
    "include_coding_assistants": "includeCodingAssistants",
}

#: The names lookup_recent_transactions reads its page size from, first match wins:
#: page_size is the documented name, and size is the paging argument the thin
#: manage_metering schema advertises to every caller.
_RECENT_PAGE_SIZE_KEYS = ("recent_page_size", "page_size", "size")

# DECISION (BACK-2785) - do not flip this back without reading the reasoning.
#
# The completions read actions (lookup_transactions, lookup_recent_transactions,
# analyze_recent_transactions) INCLUDE coding-assistant records by default, even
# though the backend's own default is the opposite: AICompletionSearchParams
# .includeCodingAssistants is declared `Boolean = false` and documented as
# "When false (default), coding assistant records are excluded from results."
#
# Why include:
#   - These actions are the ingestion-verification surface. They are what someone
#     reaches for to answer "did my Claude Code data actually arrive?", which is
#     exactly the moment a false negative is most expensive: a filtered view
#     reports "no transactions" for data that landed perfectly well.
#   - Insights runs are no reason to flip it: from platform release 2.30.0 they
#     leave coding-assistant spend out whatever the request says (the platform
#     ignores filterIncludeCodingAssistants, BACK-7588), and an analysis run is
#     not where anyone checks that ingested records arrived.
#   - Cost analytics in business_analytics is deliberately NOT changed by this.
#     It queries different endpoints that exclude attributed coding-assistant
#     cost from spend figures on purpose; that exclusion stays.
#
# Why send it explicitly rather than leaning on the backend default: the scope of
# the MCP's answer must not be inherited silently. Sending the value on every
# request means a backend-side default change cannot move the MCP's answer, and
# the scope is visible in the request instead of implied by its absence.
_DEFAULT_INCLUDE_CODING_ASSISTANTS = True

# Provider values of the coding assistants, from `includeCodingAssistantProviders` in the completions contract.
_CODING_ASSISTANT_PROVIDERS = frozenset(
    {"ClaudeCode", "ClaudeCowork", "CursorIde", "GeminiCli", "CodexCli", "GithubCopilot"}
)

# String spellings accepted for the boolean, mirroring preprocess_boolean_parameters
# so a direct (non-registry) call site behaves the same as an MCP client call.
_INCLUDE_CODING_ASSISTANTS_TRUE_STRINGS = frozenset(
    {"true", "1", "yes", "on", "enabled"}
)
_INCLUDE_CODING_ASSISTANTS_FALSE_STRINGS = frozenset(
    {"false", "0", "no", "off", "disabled"}
)


def _resolve_include_coding_assistants(arguments: Dict[str, Any]) -> bool:
    """Resolve the include_coding_assistants argument to an explicit boolean.

    Only an absent/None argument means "unset" - an explicit False is a real
    caller choice and must be forwarded as false, so this is never truthiness
    gated. An unrecognized value falls back to the default rather than being
    read as "exclude", because silently excluding is the failure mode this
    parameter exists to prevent.
    """
    raw = arguments.get("include_coding_assistants")
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        normalized = raw.strip().lower()
        if normalized in _INCLUDE_CODING_ASSISTANTS_TRUE_STRINGS:
            return True
        if normalized in _INCLUDE_CODING_ASSISTANTS_FALSE_STRINGS:
            return False
    return _DEFAULT_INCLUDE_CODING_ASSISTANTS


def _coding_assistant_providers_in(rows: Iterable[Mapping[str, Any]]) -> List[str]:
    """Sorted distinct coding-assistant providers present in the returned rows."""
    found = set()
    for row in rows:
        provider = row.get("provider") if isinstance(row, Mapping) else None
        if isinstance(provider, str) and provider in _CODING_ASSISTANT_PROVIDERS:
            found.add(provider)
    return sorted(found)


def _exact_id_lookup_scope_note() -> str:
    """Scope line for a lookup by transaction id or trace id, which the platform
    answers without applying the coding-assistant filter."""
    return (
        "**Scope**: a lookup by transaction id or trace id returns the record "
        "whether or not it comes from a coding assistant; "
        "include_coding_assistants has no effect on it.\n"
    )


def _coding_assistant_scope_note(
    include_coding_assistants: bool,
    returned_rows: Iterable[Mapping[str, Any]] = (),
    session_rows: Iterable[Mapping[str, Any]] = (),
    exact_id_lookup: bool = False,
) -> str:
    """One-line statement of which records the response covers.

    A user reading the response on its own must be able to tell whether
    coding-assistant records were in scope. With the flag false the platform
    still returns the assistants the team pays API rates for, so the note
    names the assistants actually present in `returned_rows` rather than
    claiming everything was excluded. `session_rows` are unwrapped session-store
    hits: the platform filter never saw them, so they are named separately.
    `exact_id_lookup` marks a lookup by transaction id or trace id, which the
    platform answers without applying the filter, so the flag is not offered.
    """
    if exact_id_lookup:
        return _exact_id_lookup_scope_note()
    if include_coding_assistants:
        return (
            "**Scope**: coding-assistant records (Claude Code, Gemini CLI, and similar) "
            "are INCLUDED. Pass include_coding_assistants=false to exclude assistants "
            "billed as seat subscriptions; assistants your team pays API rates for "
            "(apiRateProviders, readable with get_customers "
            "get_coding_assistant_billing_settings) stay in the results.\n"
        )
    providers = _coding_assistant_providers_in(returned_rows)
    if providers:
        note = (
            "**Scope**: include_coding_assistants=false was sent, but the platform "
            f"returned coding-assistant records from {', '.join(providers)}, because "
            "your team pays API rates for them (apiRateProviders, readable with "
            "get_customers get_coding_assistant_billing_settings). They are shown "
            "as returned. Pass include_coding_assistants=true to include every "
            "coding assistant."
        )
    else:
        note = (
            "**Scope**: coding assistants billed as seat subscriptions are EXCLUDED; "
            "assistants your team pays API rates for (apiRateProviders, readable with "
            "get_customers get_coding_assistant_billing_settings) are still included. "
            "Pass include_coding_assistants=true to include every coding assistant."
        )
    session_providers = _coding_assistant_providers_in(session_rows)
    if session_providers:
        note += (
            f" Records from {', '.join(session_providers)} were found among this "
            "session's own submissions, which the platform filter does not apply "
            "to, so they are shown as submitted."
        )
    return note + "\n"


# The prompt-cache token fields and their display labels, in the order the
# detail rendering shows them. THE ONLY PLACE THESE NAMES ARE ENUMERATED:
# _CACHE_TOKEN_FIELDS below is derived from this table rather than retyped, so
# a sixth cache field cannot be added to one list and forgotten in the other -
# which would either render a field the section never opens for, or track a
# field in the presence diagnostic that nothing prints.
#
# cacheCreationTokenCount is the platform's TOTAL cache-write count, and the 5m
# and 1h counts are the split of that total, not additions to it. Nothing here
# adds the tiers together or derives one from the others: the split is nullable
# on its own (BACK-1939 - a source that never reported it, or a call the
# platform could not resolve), so arithmetic on a partial split would invent a
# figure and present it as the platform's.
_CACHE_TOKEN_LABELS: Tuple[Tuple[str, str], ...] = (
    ("cacheReadTokenCount", "Cache Read Tokens"),
    ("cacheCreationTokenCount", "Cache Creation Tokens (total)"),
    ("cacheCreation5mTokenCount", "Cache Creation Tokens (5m TTL)"),
    ("cacheCreation1hTokenCount", "Cache Creation Tokens (1h TTL)"),
    ("cacheTtlSplitSource", "Cache TTL Split Source"),
)

# Reused by _format_cache_tokens (which fields open the section) and by the
# presence diagnostic, so the two surfaces cannot drift apart.
_CACHE_TOKEN_FIELDS: Tuple[str, ...] = tuple(field for field, _ in _CACHE_TOKEN_LABELS)

# What a field the platform did not return renders as. Never 0: a zero cache
# count is a real reading ("this call wrote nothing to the cache") and printing
# it for a field the response simply did not carry is the reconciliation error
# this section exists to prevent.
_CACHE_TOKEN_UNAVAILABLE = "unavailable"


# What the Session Tracking section renders, in order: the trace grouping
# first, then what the call was, then what it belongs to. `ticketId` is listed
# although the completions endpoint does not declare it yet (BACK-2640) - the
# name is fixed by the metering submission spec, so the row renders it the day
# the platform starts returning it.
_SESSION_TRACKING_LABELS: Tuple[Tuple[str, str], ...] = (
    ("traceId", "Trace ID"),
    ("traceType", "Trace Type"),
    ("traceName", "Trace Name"),
    ("parentTransactionId", "Parent Transaction ID"),
    ("operationType", "Operation Type"),
    ("operationSubtype", "Operation Subtype"),
    ("clientSurface", "Client Surface"),
    ("agenticJobId", "Agentic Job ID"),
    ("agenticJobName", "Agentic Job Name"),
    ("agenticJobType", "Agentic Job Type"),
    ("agenticJobVersion", "Agentic Job Version"),
    ("ticketId", "Ticket ID"),
    ("ccrSessionId", "Claude Code Cloud Session (client-reported)"),
)

# The prompt-context attributes as (submission argument, wire name, label).
# One table serves the submission payload, the dry-run echo, the read-back
# comparison and the full-detail Prompt Context section, so a field added here
# reaches all four.
_PROMPT_CONTEXT_FIELDS: Tuple[Tuple[str, str, str], ...] = (
    ("prompt_id", "promptId", "Prompt ID"),
    ("prompt_length", "promptLength", "Prompt Length"),
    ("query_source", "querySource", "Query Source"),
    ("speed", "speed", "Speed"),
    ("subagent_type", "subagentType", "Subagent Type"),
)
_PROMPT_CONTEXT_WIRE_NAMES: Dict[str, str] = {
    argument: wire_name for argument, wire_name, _ in _PROMPT_CONTEXT_FIELDS
}
_PROMPT_CONTEXT_LABELS: Tuple[Tuple[str, str], ...] = tuple(
    (wire_name, label) for _, wire_name, label in _PROMPT_CONTEXT_FIELDS
)


# Accepted spellings of the return_transaction_data detail level. `true` sits
# with `full` rather than with `summary`: a caller who asks for the transaction
# data the obvious way is asking for the record, and the summary answer
# withheld the trace grouping, cost and cache fields they came for (BACK-3222).
_RETURN_DATA_LEVELS: Dict[str, str] = {
    "no": "no",
    "false": "no",
    "0": "no",
    "none": "no",
    "summary": "summary",
    "yes": "summary",
    "1": "summary",
    "basic": "summary",
    "true": "full",
    "full": "full",
    "detailed": "full",
    "verbose": "full",
    "complete": "full",
    "all": "full",
}


def _normalize_return_data_level(arguments: Dict[str, Any]) -> str:
    """Normalize `return_transaction_data` to "no", "summary" or "full".

    Accepts the legacy boolean alongside the string enum; anything else falls
    back to "no" rather than guessing a detail level for a caller.
    """
    value = arguments.get("return_transaction_data", "no")

    if isinstance(value, bool):
        return "full" if value else "no"

    if isinstance(value, str):
        return _RETURN_DATA_LEVELS.get(value.lower().strip(), "no")

    return "no"


# Fields analyze_recent_transactions measures presence for. These are the
# RESPONSE spellings declared on AICompletionMetricResource in
# specs/openapi/hypercurrent.json, not the submission spellings, and that
# distinction is the whole point of the list: measured against the submission
# names, the report called `durationMs`, `organizationName`, `productName` and
# the nested `subscriber` object "missing from every transaction" while the
# values were sitting in the response under the names below - a data-loss
# verdict on data that arrived intact (BACK-2931).
_COMPLETIONS_REPORTED_FIELDS: Tuple[str, ...] = (
    "transactionId",
    "model",
    "provider",
    "inputTokenCount",
    "outputTokenCount",
    # Spliced rather than retyped so the diagnostic tracks exactly the fields
    # the detail rendering shows.
    *_CACHE_TOKEN_FIELDS,
    "requestDuration",
    "organization",
    "product",
    "subscriptionId",
    "taskType",
    "agent",
    "traceId",
    "traceType",
    "traceName",
    "clientSurface",
    "ccrSessionId",
    "responseQualityScore",
    "skillName",
    "skillSource",
    "skillKind",
    "skillPluginName",
    "skillMarketplaceName",
    "skillInvocationTrigger",
    "effort",
    *_PROMPT_CONTEXT_WIRE_NAMES.values(),
    "modelHost",
    "subscriberEmail",
    "subscriberId",
    "subscriberCredential",
    "subscriberEmailSource",
    "isStreamed",
    "stopReason",
    "requestTime",
    "responseTime",
    "completionStartTime",
    "timeToFirstToken",
)

# Submission field -> the name it reads back under, for every field whose two
# spellings differ. Reported verbatim so a caller comparing what they sent with
# what they see is not left to guess the mapping.
_COMPLETIONS_RESPONSE_FIELD_ALIASES: Dict[str, str] = {
    "duration_ms": "requestDuration",
    "organization_name": "organization",
    "product_name": "product",
    "subscriber.email": "subscriberEmail",
    "subscriber.id": "subscriberId",
    "subscriber.credential": "subscriberCredential",
    **{
        argument: wire_name
        for argument, wire_name in _PROMPT_CONTEXT_WIRE_NAMES.items()
        if argument != wire_name
    },
}

# Submission fields AICompletionMetricResource does not declare at all. A
# transaction carrying these can land perfectly and still never come back
# through a completions read, so the report names them apart rather than listing
# them as absent - "absent from every transaction" reads as data loss.
_COMPLETIONS_UNREADABLE_SUBMISSION_FIELDS: Tuple[str, ...] = ("ticket_id",)

# Envelope and bookkeeping keys that are not transaction data. Excluded from the
# untracked-field listing so it stays a list of payload fields.
_COMPLETIONS_REPORT_IGNORED_FIELDS: FrozenSet[str] = frozenset(
    {"_links", "id", "resourceType", "label", "created", "updated"}
)


def _extract_completions_filters(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Build completions API filter params from MCP arguments, omitting absent/None/empty values.

    includeCodingAssistants is the deliberate exception: it is always sent, using
    _DEFAULT_INCLUDE_CODING_ASSISTANTS when the caller did not choose a view.
    """
    filters = {
        api_key: arguments[arg_key]
        for arg_key, api_key in _COMPLETIONS_FILTER_PARAM_MAP.items()
        if arguments.get(arg_key) is not None and arguments.get(arg_key) != ""
    }
    filters["includeCodingAssistants"] = _resolve_include_coding_assistants(arguments)
    return filters


# Per-field length caps for the optional string fields. The generic limit is a
# local anti-injection guard; the named overrides are contract limits the
# platform enforces and must therefore be the values every validation path
# uses, or `validate` greenlights payloads that `submit_ai_transaction` rejects.
#   - ticket_id: metering spec AICompletionMetadataResource.ticketId maxLength
#   - skill_invocation_trigger: width of the column the platform persists it in;
#     an overlong value fails the whole metric at persistence, not just the field
#   - skill_name / skill_plugin_name / skill_marketplace_name: width of the
#     shared skill-catalog columns they are persisted in. The persistence step
#     runs fail-open, so an overlong value is not rejected — the catalog insert
#     fails silently and the transaction loses its skill attribution forever.
#   - effort / model_host / subscriber_email_source / entrypoint: metering spec
#     AICompletionMetadataResource.effort / .modelHost / .subscriberEmailSource
#     / .entrypoint maxLength — the API rejects the whole submission over them
#   - prompt_id / query_source / speed / subagent_type: hypercurrent
#     AICompletionMetadataResource @Size caps (BACK-3134), same whole-submission
#     rejection
_OPTIONAL_STRING_MAX_LENGTH = 500
_OPTIONAL_STRING_MAX_LENGTH_OVERRIDES: Dict[str, int] = {
    "ticket_id": 256,
    "skill_invocation_trigger": 32,
    "skill_name": 256,
    "skill_plugin_name": 256,
    "skill_marketplace_name": 256,
    "effort": 16,
    "model_host": 50,
    "subscriber_email_source": 20,
    "entrypoint": 64,
    "prompt_id": 64,
    "query_source": 128,
    "speed": 16,
    "subagent_type": 128,
}

# Completion provenance fields (metering spec AICompletionMetadataResource,
# submission only). They are what the OTLP ingestion path already carries as
# resource attributes; without them an agent-metered transaction lands in the
# unattributed-host bucket while an OTLP-ingested one for the same tenant does
# not. modelHost is the billing infrastructure (bedrock, vertex, anthropic) and
# is deliberately NOT the read-side model_source filter in
# _COMPLETIONS_FILTER_PARAM_MAP, which names the routing/aggregation layer
# (LITELLM, OPENROUTER). Values map to one canonical example each, reused by the
# pre-flight errors and the input schema descriptions.
_COMPLETION_PROVENANCE_EXAMPLES: Dict[str, str] = {
    "effort": "high",
    "model_host": "bedrock",
    "subscriber_email_source": "jwt",
    "entrypoint": "cli",
}

# The metering API stopped accepting organizationId / productId on the wire;
# the replacements are organizationName / productName. Both spellings stay
# declared on the MCP tool so a caller using the old one gets the rename
# instruction rather than an "unrecognized parameter" dead end.
_DEPRECATED_SUBMISSION_ALIASES: Dict[str, str] = {
    "organization_id": "organization_name",
    "product_id": "product_name",
}

# effort carries the vendor's reasoning-effort level. The vocabulary is
# deliberately open — vendor vocabularies differ and evolve, and an
# unrecognised but well-formed value is stored verbatim — so only the shape the
# platform enforces is checked here (hypercurrent AICompletionMetadataResource),
# never an allow-list, which would reject valid new levels.
_SHORT_SLUG_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_EFFORT_PATTERN = _SHORT_SLUG_PATTERN
_ENTRYPOINT_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")

# Prompt-context shapes, mirrored from hypercurrent AICompletionMetadataResource
# (BACK-3134), which rejects the whole submission over any one of them. As with
# effort, the vocabularies of speed, query_source and subagent_type are open
# (Claude Code emits new values as it evolves), so only the shape is checked.
# query_source and subagent_type take a wider class than the short slug because
# real values carry ':' and '.' (repl_main_thread:outputStyle:custom).
_CALL_ORIGIN_PATTERN = re.compile(r"^[A-Za-z0-9._:-]+$")
_PROMPT_CONTEXT_STRING_PATTERNS: Dict[str, "re.Pattern[str]"] = {
    "prompt_id": _SHORT_SLUG_PATTERN,
    "query_source": _CALL_ORIGIN_PATTERN,
    "speed": _SHORT_SLUG_PATTERN,
    "subagent_type": _CALL_ORIGIN_PATTERN,
}
# promptLength and retryNumber are Kotlin Ints on the platform: a larger value
# fails deserialization and 400s the submission as "Invalid JSON format". The
# other integer submission fields are Longs and carry tighter local caps.
_PLATFORM_INT_MAX = 2**31 - 1
_PROMPT_CONTEXT_EXAMPLES: Dict[str, Any] = {
    "prompt_id": "0f2b8a54-6c31-4d7e-9a10-b5c7d2e84f63",
    "prompt_length": 412,
    "query_source": "repl_main_thread",
    "speed": "fast",
    "subagent_type": "general-purpose",
}

# Closed vocabularies. skill_source and skill_kind land in a shared skill
# catalog row that is written once from whichever submission arrives first and
# is never rewritten by later ones, so an unlisted value is not a rejected
# transaction — it is a permanently wrong catalog entry for every tenant.
_SKILL_SOURCE_VALUES: Tuple[str, ...] = (
    "bundled",
    "projectSettings",
    "userSettings",
    "plugin",
)
_SKILL_KIND_VALUES: Tuple[str, ...] = ("workflow",)

# skill_invocation_trigger is free text upstream, but these are the labels the
# agent tooling emits — a different label simply never groups with them.
_SKILL_INVOCATION_TRIGGER_EXAMPLES: Tuple[str, ...] = (
    "user-slash",
    "claude-proactive",
    "nested-skill",
)

_SKILL_VOCABULARIES: Dict[str, Tuple[str, ...]] = {
    "skill_source": _SKILL_SOURCE_VALUES,
    "skill_kind": _SKILL_KIND_VALUES,
}


# Optional string fields inspected by the sync fast-path validator
# (MeteringTransactionManager._validate_transaction_inputs). Named here because
# the validation cache key is derived from the same list: a field the validator
# checks but the key ignores is a verdict that can be reused for a payload the
# validator would have rejected.
_SYNC_VALIDATED_OPTIONAL_STRING_FIELDS: Tuple[str, ...] = (
    "organization_name",
    "task_type",
    "agent",
    "stop_reason",
    "trace_id",
    "ticket_id",
    "skill_name",
    "skill_source",
    "skill_kind",
    "skill_plugin_name",
    "skill_marketplace_name",
    "skill_invocation_trigger",
    "effort",
    "model_host",
    "subscriber_email_source",
    "entrypoint",
)

# A count above 0 in any of these lets input_tokens be 0 (BACK-6573), so only
# prompt-cache counts belong here, never output-side counts such as reasoning.
_CACHE_TOKEN_ARGUMENTS: Tuple[str, ...] = ("cache_creation_tokens", "cache_read_tokens")

# Optional token counts beyond input and output, metered as sent and 0 when
# omitted. Validated by the output_tokens rule (>= 0, <= 10,000,000).
_TOKEN_DETAIL_FIELDS: Tuple[str, ...] = ("reasoning_tokens", *_CACHE_TOKEN_ARGUMENTS)


def _reports_cache_tokens(arguments: Dict[str, Any]) -> bool:
    """True when a cache count is above 0, so input 0 is a call served wholly from the cache."""
    return any(
        type(arguments.get(field)) is int and arguments[field] > 0
        for field in _CACHE_TOKEN_ARGUMENTS
    )


def _non_positive_input_error(value: int) -> str:
    return f"• input_tokens: Must be a positive integer (> 0), got {value}"


# Every field the sync fast-path validator reads. The validation cache key is
# built from exactly these, so a cached verdict can only be reused for a payload
# the validator would have judged identically.
_VALIDATION_CACHE_FIELDS: Tuple[str, ...] = (
    "model",
    "provider",
    "input_tokens",
    "output_tokens",
    "duration_ms",
    "subscriber",
    "is_streamed",
    *_SYNC_VALIDATED_OPTIONAL_STRING_FIELDS,
    *_PROMPT_CONTEXT_WIRE_NAMES,
)


def _optional_string_max_length(field: str) -> int:
    """Length cap for an optional string field, honoring contract overrides."""
    return _OPTIONAL_STRING_MAX_LENGTH_OVERRIDES.get(field, _OPTIONAL_STRING_MAX_LENGTH)


def _empty_string_refusal(field: str) -> str:
    """Refusal for a blank optional string, worded the same on every validation path."""
    return f"{field}: Cannot be empty"


def _slug_format_errors(
    arguments: Dict[str, Any], field: str, pattern: "re.Pattern[str]", allowed: str
) -> List[str]:
    """Shape errors for an open-vocabulary slug field, in the validation-report bullet format."""
    value = arguments.get(field)
    # fullmatch, never match: two traps compound in a `.match()` + `$` gate.
    # re.match only anchors the START of the string, and Python's `$` also
    # matches immediately before a single trailing newline — so "high\n" would
    # be accepted here and 400'd by the metering API. (Same bug, same fix:
    # revenium-python-sdk-internal#100.)
    if isinstance(value, str) and not pattern.fullmatch(value):
        return [f"• {field}: Invalid format '{value}', must match {pattern.pattern} ({allowed})"]
    return []


def _effort_format_errors(arguments: Dict[str, Any]) -> List[str]:
    """Shape errors for `effort`.

    Shared by every validation path so the standalone `validate` action reaches
    the same verdict as the submit path's structured pre-flight check. Only the
    shape is checked: the vocabulary is open by design.
    """
    return _slug_format_errors(
        arguments, "effort", _EFFORT_PATTERN, "letters, digits, underscore and hyphen only"
    )


def _entrypoint_format_errors(arguments: Dict[str, Any]) -> List[str]:
    """Shape errors for `entrypoint`, shared by every validation path like `effort`.

    The pattern also rejects a blank value: the metering spec treats null as
    "not reported" and rejects blank.
    """
    return _slug_format_errors(
        arguments,
        "entrypoint",
        _ENTRYPOINT_PATTERN,
        "letters, digits, dot, underscore and hyphen only",
    )


def _slug_violation(value: Any, pattern: "re.Pattern[str]", max_length: int) -> Optional[str]:
    """Why `value` is not a well-formed slug of at most `max_length` characters, or None."""
    if not isinstance(value, str):
        return f"Expected string, got {type(value).__name__}"
    if len(value) > max_length:
        return f"Too long (max {max_length} characters), got {len(value)}"
    if not pattern.fullmatch(value):
        return f"Invalid format '{value}', must match {pattern.pattern}"
    return None


def _prompt_length_violation(value: Any) -> Optional[str]:
    """Why `value` is not a non-negative character count, or None."""
    if isinstance(value, bool) or not isinstance(value, int):
        return f"Expected a non-negative integer character count, got {type(value).__name__}"
    if not 0 <= value <= _PLATFORM_INT_MAX:
        return f"Must be between 0 and {_PLATFORM_INT_MAX}, got {value}"
    return None


def _retry_number_violation(value: Any) -> Optional[str]:
    """Why `value` is not a retry count the platform can store, or None."""
    try:
        retry_number = int(value)
    except (ValueError, TypeError):
        return f"Expected integer, got {type(value).__name__}"
    if not 0 <= retry_number <= _PLATFORM_INT_MAX:
        return f"Must be between 0 and {_PLATFORM_INT_MAX}, got {retry_number}"
    return None


def _prompt_context_violations(arguments: Dict[str, Any]) -> List[Tuple[str, str]]:
    """(field, reason) for every prompt-context argument the platform would reject.

    Shared by every validation path so `validate`, the sync fast path and the
    submit pre-flight reach the same verdict. Absent fields are never violations.
    """
    violations = []
    for field, pattern in _PROMPT_CONTEXT_STRING_PATTERNS.items():
        value = arguments.get(field)
        reason = None if value is None else _slug_violation(
            value, pattern, _optional_string_max_length(field)
        )
        if reason:
            violations.append((field, reason))
    prompt_length = arguments.get("prompt_length")
    length_reason = None if prompt_length is None else _prompt_length_violation(prompt_length)
    if length_reason:
        violations.append(("prompt_length", length_reason))
    return violations


def _prompt_context_errors(arguments: Dict[str, Any]) -> List[str]:
    """Prompt-context violations in the bullet format of the validation reports."""
    return [f"• {field}: {reason}" for field, reason in _prompt_context_violations(arguments)]


_PROMPT_CONTEXT_DESCRIPTIONS: Dict[str, str] = {
    "prompt_id": "Opaque id of the human prompt that caused this call; several calls share one. Never the prompt text.",
    "query_source": "Which subsystem of the coding assistant issued this call (Claude Code: 'main', 'repl_main_thread', 'compact', 'subagent', or a subagent name).",
    "speed": "Speed mode this call ran in ('fast' or 'normal' for Claude Code).",
    "subagent_type": "Subagent type that made this call; distinct from agent, which names the coding assistant itself.",
}


def _prompt_context_input_schema() -> Dict[str, Dict[str, Any]]:
    """Input-schema properties for the prompt-context submission fields."""
    properties: Dict[str, Dict[str, Any]] = {
        field: {
            "type": "string",
            "description": (
                f"{_PROMPT_CONTEXT_DESCRIPTIONS[field]} "
                f"E.g. '{_PROMPT_CONTEXT_EXAMPLES[field]}'. "
                f"Max {_optional_string_max_length(field)} characters, must match {pattern.pattern}; "
                "open vocabulary, stored verbatim. Submission field for submit_ai_transaction."
            ),
        }
        for field, pattern in _PROMPT_CONTEXT_STRING_PATTERNS.items()
    }
    properties["prompt_length"] = {
        "type": "integer",
        "minimum": 0,
        "maximum": _PLATFORM_INT_MAX,
        "description": (
            "Character count of the human prompt that caused this call - a count, never the text. "
            f"E.g. {_PROMPT_CONTEXT_EXAMPLES['prompt_length']}. Submission field for submit_ai_transaction."
        ),
    }
    return properties


def _email_source_shape_errors(arguments: Dict[str, Any]) -> List[str]:
    """Reject an email address supplied as `subscriber_email_source`.

    The field records HOW the subscriber email was resolved (git, env,
    cli-flag), never the address itself — an address here persists PII into
    provenance metadata that is not treated as PII downstream. A short address
    like a@b.co fits the 20-char cap, so the cap alone cannot catch it; the
    '@' is the tell. Value withheld from the message (it is the PII).
    """
    value = arguments.get("subscriber_email_source")
    if isinstance(value, str) and "@" in value:
        return [
            "• subscriber_email_source: looks like an email address (contains '@'); "
            "this field records how the email was resolved — use a source label "
            "like 'git', 'env' or 'cli-flag', never the address itself"
        ]
    return []


def _skill_vocabulary_errors(arguments: Dict[str, Any]) -> List[str]:
    """Closed-vocabulary errors for the skill attribution fields.

    Shared by every validation path so the standalone `validate` action reaches
    the same verdict as the submit path's structured pre-flight checks.
    """
    errors = []
    for field, accepted in _SKILL_VOCABULARIES.items():
        value = arguments.get(field)
        if isinstance(value, str) and value not in accepted:
            errors.append(
                f"• {field}: Invalid value '{value}', must be one of: {', '.join(accepted)}"
            )
    return errors


class TransactionSearchFailed(Exception):
    """A transaction search that did not complete.

    Distinct from an empty search: "not found" is only true of a search that
    completed. `pages_searched` is how many pages answered before `page` failed.
    `platform_failed` is True when the platform did not answer (an error
    status, refused access, a timeout) and False when the search failed on
    its own side, for example reading an answer it could not parse.
    """

    def __init__(
        self,
        transaction_id: str,
        page: Optional[int],
        pages_searched: int,
        cause: Exception,
        platform_failed: bool = True,
    ) -> None:
        super().__init__(str(cause) or type(cause).__name__)
        self.transaction_id = transaction_id
        self.page = page
        self.pages_searched = pages_searched
        self.cause = cause
        self.platform_failed = platform_failed


# Upper bounds for one lookup_transactions call. A batch is searched in rounds:
# every id still pending is searched once per round, at most
# _LOOKUP_SEARCH_CONCURRENCY at a time, with one pause of retry_interval between
# rounds, and the pauses of one call never add up to more than the wait budget
# (itself at most _LOOKUP_MAX_WAIT_SECONDS). A caller value outside a bound is
# clamped and the answer names the change.
_LOOKUP_MAX_IDS = 50
_LOOKUP_MAX_ROUNDS = 10
_LOOKUP_MAX_RETRY_INTERVAL = 60
_LOOKUP_MAX_WAIT_SECONDS = 300
_LOOKUP_MAX_PAGES = 10
_LOOKUP_MAX_PAGE_SIZE = PLATFORM_MAX_PAGE_SIZE
_LOOKUP_SEARCH_CONCURRENCY = 5
_LOOKUP_DEFAULT_ROUNDS = 3
_LOOKUP_DEFAULT_RETRY_INTERVAL = 15
_LOOKUP_DEFAULT_PAGES = 10
# Every page filters by transactionId, so a full page costs nothing extra.
_LOOKUP_DEFAULT_PAGE_SIZE = PLATFORM_MAX_PAGE_SIZE
_RECENT_DEFAULT_PAGE_SIZE = 20
_RECENT_LOOKUP_ACTION = "lookup_recent_transactions"
_RECENT_ANALYSIS_ACTION = "analyze_recent_transactions"


def _recent_transactions_page(arguments: Dict[str, Any]) -> int:
    """The page lookup_recent_transactions reads, bounded like every other paged list."""
    page = arguments.get("page")
    if page is None:
        return 0
    return int(validate_pagination_params({"page": page}, action=_RECENT_LOOKUP_ACTION)["page"])


def _refuse_a_page_on_the_recent_analysis(arguments: Dict[str, Any]) -> None:
    refuse_arguments_the_action_ignores(
        _RECENT_ANALYSIS_ACTION,
        arguments,
        ("page",),
        honoured_by=(_RECENT_LOOKUP_ACTION,),
        known_actions=(_RECENT_ANALYSIS_ACTION,),
        alternative=(
            "It always samples the newest transactions: widen the sample with page_size, "
            f"or read an older page with {_RECENT_LOOKUP_ACTION}"
        ),
    )


def _recent_transactions_paging_lines(
    paging: "PageInfo", rows_on_page: int, page: int, page_size: int
) -> str:
    """The platform total and whether more pages follow, read from the HAL page object."""
    lines = _recent_transactions_total_line(paging)
    if paging.number is not None and paging.total_pages is not None:
        if paging.next_number is not None:
            lines += _more_available_line(paging.next_number, page_size, "", "for next page")
        return lines
    if rows_on_page == page_size:
        missing = "page count" if paging.total_pages is None else "page number"
        lines += _more_available_line(
            page + 1, page_size, f"possibly; the platform sent no {missing}. ", "to check"
        )
    return lines


def _recent_transactions_total_line(paging: "PageInfo") -> str:
    from ..analytics.paging import counted

    transactions = (
        None
        if paging.total_elements is None
        else counted(paging.total_elements, "transaction", "transactions")
    )
    pages = None if paging.total_pages is None else counted(paging.total_pages, "page", "pages")
    if transactions is None and pages is None:
        return "**Total**: not reported by the platform\n"
    if transactions is None:
        return f"**Total**: transaction count not reported, on {pages}\n"
    if pages is None:
        return f"**Total**: {transactions}\n"
    return f"**Total**: {transactions} on {pages}\n"


def _more_available_line(next_page: int, page_size: int, hedge: str, purpose: str) -> str:
    if next_page > MAX_PAGE_INDEX:
        return (
            f"**More Available**: {hedge}Further rows are past page {MAX_PAGE_INDEX}, the last page "
            "this tool can read; narrow the filters (start_date and end_date, model, provider) "
            "to reach them\n"
        )
    return (
        f"**More Available**: {hedge}Use page={next_page} with page_size={page_size} and the "
        f"same filters {purpose}\n"
    )


def _empty_recent_transactions_page(paging: "PageInfo", page: int, page_size: int) -> str:
    """Why a page holds no rows: none match, or the page is past the platform's last one."""
    from ..analytics.paging import PageInfo, counted, past_last_page_sentence

    if paging.total_pages is None or page < max(paging.total_pages, 1):
        return "No transactions found for the specified page.\n"
    requested = PageInfo(number=page, size=page_size, total_pages=paging.total_pages)
    total = (
        "transactions (count not reported)"
        if paging.total_elements is None
        else counted(paging.total_elements, "transaction", "transactions")
    )
    return past_last_page_sentence(requested, total, "and the same filters") + "\n"


_JSON_TYPE_LABELS = ((bool, "true/false"), ((int, float), "a number"), (dict, "an object"))


def _json_type_label(value: Any) -> str:
    """Name a value's type the way the JSON caller wrote it, not as Python sees it."""
    for python_types, label in _JSON_TYPE_LABELS:
        if isinstance(value, python_types):
            return label
    return "an unsupported value"


def _lookup_ids_from(raw: Any) -> List[str]:
    """The non-blank string ids in a transaction_ids argument, deduplicated in request order."""
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        raise create_structured_validation_error(
            message=(
                "transaction_ids must be a list of transaction id strings, or one id "
                f"as a string; got {_json_type_label(raw)}."
            ),
            field="transaction_ids",
            value=_json_type_label(raw),
            suggestions=[
                "Send transaction_ids as a list, e.g. transaction_ids=['tx_abc123', 'tx_def456']",
                "A single id may be sent as a string, e.g. transaction_ids='tx_abc123'",
            ],
        )
    return list(dict.fromkeys(tid for tid in raw if isinstance(tid, str) and tid.strip()))


def _lookup_int_setting(arguments: Dict[str, Any], field: str) -> Optional[int]:
    """Return the caller's whole-number value for `field`, or None when not sent.

    A bool is refused even though it is an int in Python: `max_retries=True`
    is a caller mistake, not one round.
    """
    value = arguments.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise create_structured_validation_error(
            message=f"{field} must be a whole number; got {value!r}.",
            field=field,
            value=value,
            suggestions=[f"Pass {field} as an integer, for example {field}=3"],
        )
    return int(value)


def _clamp_lookup_setting(
    field: str, value: int, low: int, high: int, adjustments: List[str]
) -> int:
    """Clamp a caller-sent lookup setting into [low, high], recording any change."""
    if value > high:
        adjustments.append(f"{field} {value} is above the limit of {high}; used {high}")
        return high
    if value < low:
        adjustments.append(f"{field} {value} is below the minimum of {low}; used {low}")
        return low
    return value


def _lookup_page_range(
    arguments: Dict[str, Any], adjustments: List[str]
) -> Union[int, List[int]]:
    """Resolve `search_page_range`: a page count, or a [start, end] pair of pages."""
    value = arguments.get("search_page_range")
    if value is None:
        return _LOOKUP_DEFAULT_PAGES
    if isinstance(value, int) and not isinstance(value, bool):
        return _clamp_lookup_setting(
            "search_page_range", value, 1, _LOOKUP_MAX_PAGES, adjustments
        )
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
        and 0 <= value[0] <= value[1]
    ):
        start, end = value
        if end - start + 1 > _LOOKUP_MAX_PAGES:
            used = [start, start + _LOOKUP_MAX_PAGES - 1]
            adjustments.append(
                f"search_page_range [{start}, {end}] covers {end - start + 1} pages, "
                f"above the limit of {_LOOKUP_MAX_PAGES}; used {used}"
            )
            return used
        return [start, end]
    raise create_structured_validation_error(
        message=(
            "search_page_range must be a page count or a [start, end] pair of page "
            f"numbers with 0 <= start <= end; got {value!r}."
        ),
        field="search_page_range",
        value=value,
        suggestions=[
            f"Pass a page count from 1 to {_LOOKUP_MAX_PAGES}, for example search_page_range=5",
            "Or pass a range, for example search_page_range=[0, 4]",
        ],
    )


class MeteringTransactionManager:
    """Internal manager for AI transaction metering operations."""

    MAX_SESSION_TRANSACTIONS = 1000

    def __init__(self) -> None:
        """Initialize metering transaction manager."""
        self.transaction_store: TenantScopedStore[Dict[str, Any]] = TenantScopedStore(
            max_entries=self.MAX_SESSION_TRANSACTIONS
        )

        # Performance optimization: Cache for validation results
        self._validation_cache: Dict[str, bool] = {}
        self._cache_max_size = 1000

        # Request-scoped cache for data access optimization
        self._request_cache: Dict[str, Any] = {}

        # Performance tracking
        self._operation_times: Dict[str, List[float]] = {
            "submit": [],
            "verify": [],
            "status": [],
            "validate": [],
        }

    def _generate_transaction_id(self) -> str:
        """Generate a unique transaction ID."""
        return f"tx_{uuid.uuid4().hex[:12]}"

    def _validate_transaction_id_format(self, transaction_id: Any) -> None:
        """Reject transaction_ids the backend will silently drop.

        Auto-generated ids always satisfy this — only ids the caller supplied
        are checked. The error envelope carries field/value/examples so the
        caller can fix their input without inspecting a server-side traceback.
        """
        if not isinstance(transaction_id, str) or not transaction_id:
            raise ToolError(
                message="transaction_id must be a non-empty string (UUID or 'tx_' + 12 hex chars)",
                error_code=ErrorCodes.VALIDATION_ERROR,
                field="transaction_id",
                value=transaction_id,
                suggestions=[
                    "Pass a UUID (e.g. '550e8400-e29b-41d4-a716-446655440000')",
                    "Or omit transaction_id entirely so submit_ai_transaction auto-generates one",
                ],
            )
        if (
            _TX_ID_INTERNAL_RE.match(transaction_id)
            or _TX_ID_UUID_DASHED_RE.match(transaction_id)
            or _TX_ID_UUID_BARE_RE.match(transaction_id)
        ):
            return
        raise ToolError(
            message=(
                f"transaction_id '{transaction_id}' is not a recognized format; "
                "the backend silently drops unrecognized ids, so the row would "
                "not be persisted."
            ),
            error_code=ErrorCodes.VALIDATION_ERROR,
            field="transaction_id",
            value=transaction_id,
            suggestions=[
                "Pass a UUID (8-4-4-4-12 dashed or 32-char bare hex)",
                "Or omit transaction_id and let submit_ai_transaction auto-generate one",
            ],
            examples={
                "valid_uuid_dashed": "550e8400-e29b-41d4-a716-446655440000",
                "valid_uuid_bare": "550e8400e29b41d4a716446655440000",
                "valid_internal": "tx_a1b2c3d4e5f6",
            },
        )

    def _transaction_ids_match(self, stored_id: Optional[str], search_id: str) -> bool:
        """Universal transaction ID matching that supports any format.

        This method enables universal transaction lookup regardless of transaction creation method:
        - Internal format: tx_abc123def456
        - OpenAI format: chatcmpl-BqjY5Wj0dcnSRHm1BTr1OCBZj3o8u
        - Anthropic format: claude-3-5-sonnet-20241022-abc123
        - Any other external format from middleware or bulk import

        Args:
            stored_id: Transaction ID as stored in the API
            search_id: Transaction ID being searched for

        Returns:
            True if the IDs match, False otherwise
        """
        if not stored_id or not search_id:
            return False

        # Exact match (most common case)
        if stored_id == search_id:
            return True

        # Case-insensitive match for robustness
        if stored_id.lower() == search_id.lower():
            return True

        # Additional format-specific matching could be added here if needed
        # For now, exact matching (case-sensitive and case-insensitive) covers
        # the universal transaction ID format support requirement

        return False

    def clear_request_cache(self) -> None:
        """Clear request-scoped cache for new request."""
        self._request_cache.clear()

    def get_request_cached(self, key: str) -> Any:
        """Get value from request-scoped cache."""
        return self._request_cache.get(key)

    def set_request_cached(self, key: str, value: Any) -> None:
        """Set value in request-scoped cache."""
        self._request_cache[key] = value

    def _iso_utc(self, dt: Optional[datetime] = None) -> str:
        """Generate ISO UTC timestamp."""
        dt = dt or datetime.now(timezone.utc)
        return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    def _validate_timestamp_format(self, timestamp_str: str, field_name: str) -> None:
        """Validate timestamp format (ISO UTC with milliseconds) and raise structured error if invalid.

        Args:
            timestamp_str: Timestamp string to validate
            field_name: Name of the field for error reporting

        Raises:
            create_structured_validation_error: If timestamp format is invalid
        """
        if not isinstance(timestamp_str, str):
            raise create_structured_validation_error(
                message=(
                    f"🕒 Invalid {field_name}: Expected string, "
                    f"got {type(timestamp_str).__name__}"
                ),
                field=field_name,
                value=timestamp_str,
                suggestions=[
                    "Provide timestamp as a string in ISO UTC format",
                    "Format must be: YYYY-MM-DDTHH:MM:SS.sssZ",
                    "Example: '2025-03-02T15:30:45.123Z'",
                    "Or omit the field to use auto-population",
                ],
                examples={
                    "valid_format": "2025-03-02T15:30:45.123Z",
                    "auto_population": "Don't provide the field to auto-generate current time",
                    "iso_utc_examples": [
                        "2025-03-02T15:30:45.123Z",
                        "2025-12-25T09:15:30.456Z",
                        "2025-01-01T00:00:00.000Z",
                    ],
                },
            )

        # Check for basic ISO format with Z suffix
        if not timestamp_str.endswith("Z"):
            raise create_structured_validation_error(
                message=f"🕒 Invalid {field_name}: Must end with 'Z' for UTC timezone",
                field=field_name,
                value=timestamp_str,
                suggestions=[
                    "Add 'Z' suffix to indicate UTC timezone",
                    "Format must be: YYYY-MM-DDTHH:MM:SS.sssZ",
                    "Example: '2025-03-02T15:30:45.123Z'",
                    "Or omit the field to use auto-population",
                ],
                examples={
                    "correct_format": (
                        timestamp_str + "Z"
                        if not timestamp_str.endswith("Z")
                        else "2025-03-02T15:30:45.123Z"
                    ),
                    "invalid_formats": [
                        "2025-03-02T15:30:45.123",  # Missing Z
                        "2025-03-02T15:30:45.123+00:00",  # Wrong timezone format
                        "2025-03-02 15:30:45",  # Wrong format
                    ],
                },
            )

        try:
            # Try to parse the timestamp
            # Remove Z and add +00:00 for parsing
            parse_str = timestamp_str.replace("Z", "+00:00")
            datetime.fromisoformat(parse_str)
        except ValueError as e:
            raise create_structured_validation_error(
                message=f"🕒 Invalid {field_name} format: {str(e)}",
                field=field_name,
                value=timestamp_str,
                suggestions=[
                    "Use ISO UTC format with milliseconds: YYYY-MM-DDTHH:MM:SS.sssZ",
                    "Ensure date and time components are valid",
                    "Check for typos in the timestamp string",
                    "Or omit the field to use auto-population",
                ],
                examples={
                    "valid_format": "2025-03-02T15:30:45.123Z",
                    "format_breakdown": {
                        "year": "2025",
                        "month": "03 (01-12)",
                        "day": "02 (01-31)",
                        "hour": "15 (00-23)",
                        "minute": "30 (00-59)",
                        "second": "45 (00-59)",
                        "milliseconds": "123 (000-999)",
                        "timezone": "Z (UTC)",
                    },
                },
            )

    def _process_timestamp_field(
        self, arguments: Dict[str, Any], field_name: str, now_time: str
    ) -> str:
        """Process a timestamp field with validation and auto-population.

        Args:
            arguments: Arguments dictionary
            field_name: Name of the timestamp field
            now_time: Current time to use as fallback

        Returns:
            Validated timestamp string or auto-populated current time

        Raises:
            create_structured_validation_error: If provided timestamp format is invalid
        """
        provided_timestamp = arguments.get(field_name)

        if provided_timestamp is not None:
            # Validate provided timestamp format - this will raise structured error if invalid
            self._validate_timestamp_format(provided_timestamp, field_name)
            logger.info(f"Using provided {field_name}: {provided_timestamp}")
            return str(provided_timestamp)
        else:
            # Auto-populate with current time
            logger.debug(f"Auto-populating {field_name} with current time")
            return now_time

    def _backfilled_timestamp(
        self,
        arguments: Dict[str, Any],
        field_name: str,
        offset_from_request_ms: int,
        now_time: str,
    ) -> str:
        """The caller's value for field_name, else request_time plus the offset, else now."""
        request_time = arguments.get("request_time")
        if arguments.get(field_name) is None and request_time is not None:
            return self._offset_from_request_time(request_time, offset_from_request_ms)
        return self._process_timestamp_field(arguments, field_name, now_time)

    def _offset_from_request_time(self, request_time: str, offset_ms: int) -> str:
        """request_time (already validated) plus offset_ms, as ISO UTC with 'Z'."""
        dt = datetime.fromisoformat(request_time.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return self._iso_utc(dt + timedelta(milliseconds=offset_ms))

    def _track_operation_time(self, operation: str, execution_time_ms: float) -> None:
        """Track operation execution time for performance monitoring."""
        # Map actions to operation categories
        operation_map = {
            "submit_ai_transaction": "submit",
            "lookup_transactions": "lookup",
            "get_transaction_status": "status",
            "validate": "validate",
        }

        op_category = operation_map.get(operation, "other")

        if op_category in self._operation_times:
            self._operation_times[op_category].append(execution_time_ms)

            # Keep only recent measurements for memory efficiency
            if len(self._operation_times[op_category]) > 100:
                self._operation_times[op_category] = self._operation_times[op_category][-50:]

    def _get_cache_key(self, data: Dict[str, Any]) -> str:
        """Generate cache key for validation results.

        The key covers the COMPLETE validated argument set
        (_VALIDATION_CACHE_FIELDS), not just the core five: a key built from a
        subset hands a cached verdict to a payload that differs exactly where
        the validator would have disagreed — one valid transaction warmed the
        cache and every provenance variant of it inherited "valid" without
        being looked at.

        Canonical JSON of the field/value pairs sorted by field name, hashed so
        the key stays short and bounded regardless of value sizes. Sorting by
        name (which is unique) never compares values, so unorderable types are
        safe; `default=repr` keeps anything JSON cannot encode from raising.
        """
        items = [(field, data[field]) for field in _VALIDATION_CACHE_FIELDS if field in data]
        items.sort(key=lambda item: item[0])
        canonical = json.dumps(items, sort_keys=True, default=repr)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _cache_validation_result(self, data: Dict[str, Any], result: bool) -> None:
        """Cache validation result for performance."""
        if len(self._validation_cache) >= self._cache_max_size:
            # Remove oldest entries (simple FIFO)
            keys_to_remove = list(self._validation_cache.keys())[:100]
            for key in keys_to_remove:
                del self._validation_cache[key]

        cache_key = self._get_cache_key(data)
        self._validation_cache[cache_key] = result

    def _get_cached_validation(self, data: Dict[str, Any]) -> Optional[bool]:
        """Get cached validation result if available."""
        cache_key = self._get_cache_key(data)
        return self._validation_cache.get(cache_key)

    def _validate_transaction_inputs(self, arguments: Dict[str, Any]) -> bool:
        """Validate and sanitize transaction inputs for security."""
        # Performance optimization: Check cache first
        cached_result = self._get_cached_validation(arguments)
        if cached_result is not None:
            return cached_result

        try:
            # Validate required numeric fields with enhanced type conversion
            for field in ["input_tokens", "output_tokens", "duration_ms"]:
                if field in arguments:
                    value = arguments[field]

                    # Try to convert to integer if it's a string
                    if isinstance(value, str):
                        try:
                            value = int(value)
                            # Update the arguments with the converted value
                            arguments[field] = value
                        except ValueError:
                            logger.warning(f"Cannot convert {field} to integer: {value}")
                            return False
                    elif not isinstance(value, int):
                        logger.warning(f"Invalid type for {field}: {type(value).__name__}")
                        return False

                    # Check for negative values
                    if value < 0:
                        logger.warning(f"Negative value for {field}: {value}")
                        return False

                    # Security: Prevent extremely large values that could cause issues
                    if value > 10_000_000:  # 10M tokens/ms seems reasonable upper bound
                        logger.warning(f"Suspiciously large {field}: {value}")
                        return False

            # Validate string fields
            for field in ["model", "provider"]:
                if field in arguments:
                    value = arguments[field]
                    if not isinstance(value, str) or not value.strip():
                        logger.warning(f"Invalid {field}: {value}")
                        return False
                    # Security: Prevent injection attempts
                    if len(value) > 200 or any(char in value for char in ["<", ">", '"', "'", "&"]):
                        logger.warning(f"Potentially malicious {field}: {value}")
                        return False

            # Mirror the provider check performed in the async pipeline's
            # _validate_string_fields. The two validation paths exist in
            # parallel today (async pipeline for the real submit path, sync
            # method for the fast/test path) and must stay in lock-step, which
            # is why both resolve the accepted set through _is_accepted_provider.
            provider_value = arguments.get("provider")
            if isinstance(provider_value, str) and provider_value.strip():
                if not _is_accepted_provider(provider_value):
                    logger.warning(_invalid_provider_message(provider_value))
                    return False

            # Validate optional fields
            for field in _SYNC_VALIDATED_OPTIONAL_STRING_FIELDS:
                if field in arguments and arguments[field] is not None:
                    value = arguments[field]
                    if not isinstance(value, str):
                        logger.warning(f"Invalid type for {field}: {type(value)}")
                        return False
                    if not value.strip():
                        logger.warning(f"Rejected {_empty_string_refusal(field)}")
                        return False
                    # Security: Prevent injection and limit length.
                    #
                    # These logs stay VALUE-FREE for every field. The values are
                    # caller-supplied and can be personal data — the plainest
                    # case is subscriber_email_source, which wants a source
                    # label ('jwt', 'git') and caps at 20 characters, so the
                    # ordinary misuse is passing the subscriber's actual email
                    # address, which a value-echoing log would then write to
                    # WARNING. Field name, reason and length are what an
                    # operator needs to act; the value is not.
                    max_length = _optional_string_max_length(field)
                    if len(value) > max_length:
                        logger.warning(
                            f"Rejected {field}: too long (max {max_length} characters, "
                            f"got {len(value)}); value withheld"
                        )
                        return False
                    if any(char in value for char in ["<", ">", '"', "'", "&"]):
                        logger.warning(
                            f"Rejected {field}: contains forbidden characters "
                            f"(<, >, \", ', &) (length {len(value)}); value withheld"
                        )
                        return False

            vocabulary_errors = _skill_vocabulary_errors(arguments)
            if vocabulary_errors:
                logger.warning(f"Rejected skill attribution: {'; '.join(vocabulary_errors)}")
                return False

            effort_errors = (
                _effort_format_errors(arguments)
                + _entrypoint_format_errors(arguments)
                + _email_source_shape_errors(arguments)
            )
            if effort_errors:
                logger.warning(f"Rejected completion provenance: {'; '.join(effort_errors)}")
                return False

            prompt_context_violations = _prompt_context_violations(arguments)
            if prompt_context_violations:
                rejected = ", ".join(field for field, _ in prompt_context_violations)
                logger.warning(f"Rejected prompt context: {rejected}; values withheld")
                return False

            # Validate subscriber object if provided
            if "subscriber" in arguments and arguments["subscriber"] is not None:
                subscriber = arguments["subscriber"]
                if not isinstance(subscriber, dict):
                    logger.warning(f"Invalid subscriber type: {type(subscriber)}")
                    return False

                # Validate subscriber.id
                if "id" in subscriber and subscriber["id"] is not None:
                    if not isinstance(subscriber["id"], str) or not subscriber["id"].strip():
                        logger.warning(f"Invalid subscriber.id: {subscriber['id']}")
                        return False
                    if len(subscriber["id"]) > 500:
                        logger.warning(f"Subscriber.id too long: {len(subscriber['id'])}")
                        return False

                # Validate subscriber.email
                if "email" in subscriber and subscriber["email"] is not None:
                    if not isinstance(subscriber["email"], str) or not subscriber["email"].strip():
                        logger.warning(f"Invalid subscriber.email: {subscriber['email']}")
                        return False
                    if len(subscriber["email"]) > 500:
                        logger.warning(f"Subscriber.email too long: {len(subscriber['email'])}")
                        return False

                # Validate subscriber.credential object if provided
                if "credential" in subscriber and subscriber["credential"] is not None:
                    credential = subscriber["credential"]
                    if not isinstance(credential, dict):
                        logger.warning(f"Invalid subscriber.credential type: {type(credential)}")
                        return False

                    # Validate credential.name
                    if "name" in credential and credential["name"] is not None:
                        if (
                            not isinstance(credential["name"], str)
                            or not credential["name"].strip()
                        ):
                            logger.warning(
                                f"Invalid subscriber.credential.name: {credential['name']}"
                            )
                            return False
                        if len(credential["name"]) > 500:
                            logger.warning(
                                f"Subscriber.credential.name too long: {len(credential['name'])}"
                            )
                            return False

                    # Validate credential.value
                    if "value" in credential and credential["value"] is not None:
                        if not isinstance(credential["value"], str):
                            logger.warning(
                                f"Invalid subscriber.credential.value: {credential['value']}"
                            )
                            return False
                        if len(credential["value"]) > 500:
                            logger.warning(
                                f"Subscriber.credential.value too long: {len(credential['value'])}"
                            )
                            return False

            # Validate boolean fields
            if "is_streamed" in arguments and arguments["is_streamed"] is not None:
                if not isinstance(arguments["is_streamed"], bool):
                    logger.warning(f"Invalid is_streamed: {arguments['is_streamed']}")
                    return False

            # Cache the successful validation result
            self._cache_validation_result(arguments, True)
            return True

        except Exception as e:
            logger.error(f"Error validating transaction inputs: {e}")
            # Cache the failed validation result
            self._cache_validation_result(arguments, False)
            return False

    def _check_for_old_subscriber_format(self, arguments: Dict[str, Any]) -> Optional[str]:
        """Check for old subscriber format usage and provide migration guidance."""
        old_fields = []
        migration_guidance = []

        # Check for old subscriber fields
        if "subscriber_email" in arguments:
            old_fields.append("subscriber_email")
            migration_guidance.append(
                f"subscriber_email: '{arguments['subscriber_email']}' → "
                f"subscriber.email: '{arguments['subscriber_email']}'"
            )

        if "subscriber_id" in arguments:
            old_fields.append("subscriber_id")
            migration_guidance.append(
                f"subscriber_id: '{arguments['subscriber_id']}' → "
                f"subscriber.id: '{arguments['subscriber_id']}'"
            )

        if "subscriber_credential_name" in arguments:
            old_fields.append("subscriber_credential_name")
            migration_guidance.append(
                f"subscriber_credential_name: '{arguments['subscriber_credential_name']}' → "
                f"subscriber.credential.name: '{arguments['subscriber_credential_name']}'"
            )

        if "subscriber_credential" in arguments:
            old_fields.append("subscriber_credential")
            migration_guidance.append(
                f"subscriber_credential: '{arguments['subscriber_credential']}' → "
                f"subscriber.credential.value: '{arguments['subscriber_credential']}'"
            )

        if old_fields:
            # Build new subscriber object example
            new_subscriber = {}
            if "subscriber_id" in arguments:
                new_subscriber["id"] = arguments["subscriber_id"]
            if "subscriber_email" in arguments:
                new_subscriber["email"] = arguments["subscriber_email"]
            if "subscriber_credential_name" in arguments or "subscriber_credential" in arguments:
                credential = {}
                if "subscriber_credential_name" in arguments:
                    credential["name"] = arguments["subscriber_credential_name"]
                if "subscriber_credential" in arguments:
                    credential["value"] = arguments["subscriber_credential"]
                if credential:
                    new_subscriber["credential"] = credential

            error_msg = """⚠️ CRITICAL: **SUBSCRIBER FORMAT CHANGED**

The subscriber data structure has been updated. The old individual fields are no longer supported.

**❌ Old format detected**: {', '.join(old_fields)}

**✅ New format required**: Use a single 'subscriber' object

**Migration Guide**:
{chr(10).join(f"• {guide}" for guide in migration_guidance)}

**✅ Correct format**:
```json
"subscriber": {json.dumps(new_subscriber, indent=2)}
```

**Example with your data**:
```json
{{
  "action": "submit_ai_transaction",
  "model": "your-model",
  "provider": "your-provider",
  "input_tokens": 1500,
  "output_tokens": 800,
  "duration_ms": 2500,
  "subscriber": {json.dumps(new_subscriber, indent=2)}
}}
```

**💡 Quick Fix**: Replace the old fields with the subscriber object structure shown above."""

            return error_msg

        return None

    def _validate_field_combinations(self, arguments: Dict[str, Any]) -> List[str]:
        """Progressive validation for field combinations with specific guidance."""
        warnings = []

        # Check for potentially problematic combinations
        has_quality_score = (
            "response_quality_score" in arguments
            and arguments["response_quality_score"] is not None
        )
        has_streaming = "is_streamed" in arguments and arguments["is_streamed"] is not None
        has_timestamps = any(
            field in arguments and arguments[field] is not None
            for field in ["request_time", "response_time", "completion_start_time"]
        )
        has_subscriber = "subscriber" in arguments and arguments["subscriber"] is not None
        has_attribution = any(
            field in arguments and arguments[field] is not None
            for field in ["organization_name", "task_type", "agent"]
        )

        # Provide progressive guidance based on field combinations
        if has_quality_score and not has_streaming:
            warnings.append(
                "💡 Consider adding 'is_streamed' field when tracking response quality "
                "for complete performance metrics"
            )

        if has_streaming and arguments.get("is_streamed") and not has_timestamps:
            warnings.append(
                "💡 For streamed responses, consider adding 'completion_start_time' "
                "for accurate streaming metrics"
            )

        if has_subscriber and not has_attribution:
            warnings.append(
                "💡 When using subscriber attribution, consider adding 'organization_name' "
                "and 'task_type' for complete billing context"
            )

        if has_attribution and not has_subscriber:
            warnings.append(
                "💡 For enterprise attribution, consider adding 'subscriber' object "
                "for user-level tracking"
            )

        if has_timestamps and not all(
            field in arguments for field in ["request_time", "response_time"]
        ):
            warnings.append(
                "💡 When providing timestamps, include both 'request_time' and 'response_time' "
                "for complete timing data"
            )

        # Check for advanced field combinations
        has_task_tracking = any(
            field in arguments and arguments[field] is not None for field in ["trace_id"]
        )
        has_product_billing = any(
            field in arguments and arguments[field] is not None
            for field in ["product_name", "subscription_id"]
        )

        if has_task_tracking and not has_attribution:
            warnings.append(
                "💡 Task tracking fields work best with organization attribution "
                "(organization_name, task_type)"
            )

        if has_product_billing and not has_subscriber:
            warnings.append(
                "💡 Product billing fields should include subscriber information "
                "for accurate revenue attribution"
            )

        return warnings

    async def _validate_fast_checks(self, arguments: Dict[str, Any]) -> Optional[str]:
        """Fast validation checks that can fail early to save processing time.

        Args:
            arguments: Transaction arguments to validate

        Returns:
            Error message if validation fails, None if passes
        """

        # Check 1: Old subscriber format (most common error)
        old_format_error = self._check_for_old_subscriber_format(arguments)
        if old_format_error:
            # Performance metrics recording removed - handled by external monitoring
            return old_format_error

        # Check 2: Invalid task_id field (API compatibility)
        if "task_id" in arguments:
            return (
                "⚠️ **Unsupported field: task_id**\n\n"
                "The 'task_id' field is not supported by the Revenium API — it "
                "was removed from the wire contract and is silently ignored "
                "(no error is returned).\n\n"
                "**Remove this field**: task_id\n\n"
                "**Use trace_id instead**: For session/conversation tracking, use 'trace_id'\n\n"
                "**Example**:\n"
                "```json\n"
                "{\n"
                '  "trace_id": "conv_session_001",  // Use this\n'
                '  // "task_id": "task_001"        // Remove this\n'
                "}\n"
                "```\n\n"
                "**Quick Fix**: Replace 'task_id' with 'trace_id' for tracking purposes."
            )

        # Check 3: Required fields presence (fast check)
        required_fields = ["model", "provider", "input_tokens", "output_tokens", "duration_ms"]
        missing_fields = []
        for field in required_fields:
            if field not in arguments or arguments[field] is None:
                missing_fields.append(field)

        if missing_fields:
            return (
                "⚠️ CRITICAL: **MISSING REQUIRED FIELDS**\n\n"
                f"The following required fields are missing: {', '.join(missing_fields)}\n\n"
                f"**Required fields**: {', '.join(required_fields)}\n\n"
                "**Quick Fix**: Add all required fields to your request."
            )

        # Check 4: Basic type validation for critical fields (fast check)
        if not isinstance(arguments.get("model"), str):
            return "⚠️ CRITICAL: **INVALID TYPE: model**\n\nThe 'model' field must be a string."

        if not isinstance(arguments.get("provider"), str):
            return "🚨 **INVALID TYPE: provider** 🚨\n\nThe 'provider' field must be a string."

        # All fast checks passed
        # Performance metrics recording removed - handled by external monitoring
        return None

    async def _validate_required_fields(self, arguments: Dict[str, Any]) -> List[str]:
        """Async validation for required fields."""
        errors = []
        required_fields = ["model", "provider", "input_tokens", "output_tokens", "duration_ms"]

        for field in required_fields:
            if field not in arguments or arguments[field] is None:
                errors.append(f"• {field}: Required field is missing")
            elif isinstance(arguments[field], str) and arguments[field].strip() == "":
                errors.append(f"• {field}: Cannot be empty string")

        return errors

    async def _validate_numeric_fields(self, arguments: Dict[str, Any]) -> List[str]:
        """Async validation for numeric fields."""
        errors = []

        for field in [
            "input_tokens",
            "output_tokens",
            "duration_ms",
            *_TOKEN_DETAIL_FIELDS,
        ]:
            if field in arguments:
                value = arguments[field]
                original_value = value

                if isinstance(value, str):
                    try:
                        value = int(value)
                        arguments[field] = value
                    except ValueError:
                        errors.append(f"• {field}: Cannot convert '{original_value}' to integer")
                        continue
                elif isinstance(value, bool) or not isinstance(value, int):
                    errors.append(f"• {field}: Expected integer, got {type(value).__name__}")
                    continue

                if field == "input_tokens":
                    if value < 0:
                        errors.append(_non_positive_input_error(value))
                        continue
                elif value < 0:
                    errors.append(f"• {field}: Must be non-negative (>= 0), got {value}")
                    continue

                if value > 10_000_000:
                    errors.append(f"• {field}: Value too large ({value}), maximum is 10,000,000")
                    continue

        # After the loop: string cache counts are converted to int only inside it.
        input_tokens = arguments.get("input_tokens")
        if type(input_tokens) is int and input_tokens == 0 and not _reports_cache_tokens(arguments):
            errors.append(_non_positive_input_error(0))

        return errors

    async def _validate_string_fields(self, arguments: Dict[str, Any]) -> List[str]:
        """Async validation for string fields."""
        errors = []

        # Validate required string fields
        for field in ["model", "provider"]:
            if field in arguments:
                value = arguments[field]
                if not isinstance(value, str):
                    errors.append(f"• {field}: Expected string, got {type(value).__name__}")
                    continue
                if not value.strip():
                    errors.append(f"• {field}: Cannot be empty")
                    continue
                # Security: Prevent injection attempts
                if len(value) > 200:
                    errors.append(f"• {field}: Too long (max 200 characters)")
                    continue
                if any(char in value for char in ["<", ">", '"', "'", "&"]):
                    errors.append(f"• {field}: Contains invalid characters")
                    continue

        # Enforce the provider allowlist on the write path. Without this,
        # arbitrary strings (including typos) were persisted silently and
        # corrupted downstream analytics aggregation.
        provider_value = arguments.get("provider")
        if isinstance(provider_value, str) and provider_value.strip():
            if not _is_accepted_provider(provider_value):
                errors.append(f"• provider: {_invalid_provider_message(provider_value)}")

        return errors

    async def _validate_optional_fields(self, arguments: Dict[str, Any]) -> List[str]:
        """Async validation for optional fields."""
        errors = []

        # Get usage_metadata early for consistent access throughout validation
        usage_metadata = arguments.get("usage_metadata") if isinstance(arguments.get("usage_metadata"), dict) else None

        # Validate optional string fields (non-trace fields - top-level only)
        optional_string_fields = [
            "organization_name",
            "task_type",
            "agent",
            "stop_reason",
            "trace_id",
            "product_name",
            "subscription_id",
            "error_reason",
            "ticket_id",
            "skill_name",
            "skill_source",
            "skill_kind",
            "skill_plugin_name",
            "skill_marketplace_name",
            "skill_invocation_trigger",
            "effort",
            "model_host",
            "subscriber_email_source",
            "entrypoint",
        ]
        for field in optional_string_fields:
            if field in arguments and arguments[field] is not None:
                value = arguments[field]
                if not isinstance(value, str):
                    errors.append(f"• {field}: Expected string, got {type(value).__name__}")
                    continue
                if not value.strip():
                    errors.append(f"• {_empty_string_refusal(field)}")
                    continue
                # Security: Prevent injection and limit length
                max_length = _optional_string_max_length(field)
                if len(value) > max_length:
                    errors.append(
                        f"• {field}: Too long (max {max_length} characters), got {len(value)}"
                    )
                    continue
                if any(char in value for char in ["<", ">", '"', "'", "&"]):
                    errors.append(f"• {field}: Contains invalid characters (<, >, \", ', &)")
                    continue

        errors.extend(_skill_vocabulary_errors(arguments))
        errors.extend(_effort_format_errors(arguments))
        errors.extend(_entrypoint_format_errors(arguments))
        errors.extend(_email_source_shape_errors(arguments))
        errors.extend(_prompt_context_errors(arguments))

        # Validate trace string fields from BOTH top-level AND usage_metadata
        # These fields support both snake_case and camelCase aliases
        trace_string_fields = {
            "environment": ["environment"],
            "region": ["region"],
            "credential_alias": ["credential_alias", "credentialAlias"],
            "trace_name": ["trace_name", "traceName"],
            "parent_transaction_id": ["parent_transaction_id", "parentTransactionId", "parentSpanId"],
            "transaction_name": ["transaction_name", "transactionName"],
            "operation_subtype": ["operation_subtype", "operationSubtype"],
        }

        for canonical_name, aliases in trace_string_fields.items():
            value = None
            source = None

            # Check top-level arguments first (all aliases)
            for alias in aliases:
                if alias in arguments and arguments[alias] is not None:
                    value = arguments[alias]
                    source = alias
                    break

            # Check usage_metadata if not found in top-level
            if value is None and usage_metadata:
                for alias in aliases:
                    if alias in usage_metadata and usage_metadata[alias] is not None:
                        value = usage_metadata[alias]
                        source = f"usage_metadata.{alias}"
                        break

            # Validate the value if found
            if value is not None:
                if not isinstance(value, str):
                    errors.append(f"• {source}: Expected string, got {type(value).__name__}")
                elif not value.strip():
                    errors.append(f"• {source}: Cannot be empty")
                elif len(value) > 500:
                    errors.append(f"• {source}: Too long (max 500 characters), got {len(value)}")
                elif any(char in value for char in ["<", ">", '"', "'", "&"]):
                    errors.append(f"• {source}: Contains invalid characters (<, >, \", ', &)")

        # Validate operation_type from BOTH top-level AND usage_metadata
        operation_type_value = None
        operation_type_source = None

        # Check top-level arguments (snake_case and camelCase)
        for key in ["operation_type", "operationType"]:
            if key in arguments and arguments[key] is not None:
                operation_type_value = arguments[key]
                operation_type_source = key
                break

        # Check usage_metadata if not found in top-level
        if operation_type_value is None and usage_metadata:
            for key in ["operation_type", "operationType"]:
                if key in usage_metadata and usage_metadata[key] is not None:
                    operation_type_value = usage_metadata[key]
                    operation_type_source = f"usage_metadata.{key}"
                    break

        if operation_type_value is not None:
            if not isinstance(operation_type_value, str):
                errors.append(f"• {operation_type_source}: Expected string, got {type(operation_type_value).__name__}")
            elif not operation_type_value.strip():
                errors.append(f"• {operation_type_source}: Cannot be empty")
            # Note: operation_type values are not restricted to a fixed set anymore
            # The API accepts various operation types and validation is handled server-side

        # Validate trace_type with special constraints
        # Check all possible sources: top-level (snake_case and camelCase) and usage_metadata
        trace_type_value = None
        trace_type_source = None

        # Check top-level arguments (snake_case and camelCase)
        for key in ["trace_type", "traceType"]:
            if key in arguments and arguments[key] is not None:
                trace_type_value = arguments[key]
                trace_type_source = key
                break

        # Check usage_metadata if not found in top-level
        if trace_type_value is None and usage_metadata:
            for key in ["trace_type", "traceType"]:
                if key in usage_metadata and usage_metadata[key] is not None:
                    trace_type_value = usage_metadata[key]
                    trace_type_source = f"usage_metadata.{key}"
                    break

        if trace_type_value is not None:
            if not isinstance(trace_type_value, str):
                errors.append(f"• {trace_type_source}: Expected string, got {type(trace_type_value).__name__}")
            elif len(trace_type_value) > 128:
                errors.append(f"• {trace_type_source}: Too long (max 128 characters), got {len(trace_type_value)}")
            elif not all(c.isalnum() or c in "-_" for c in trace_type_value):
                errors.append(f"• {trace_type_source}: Only alphanumeric, hyphens, and underscores allowed")

        # Validate retry_number as integer
        # Check all possible sources: top-level (snake_case and camelCase) and usage_metadata
        retry_number_value = None
        retry_number_source = None

        # Check top-level arguments (snake_case and camelCase)
        for key in ["retry_number", "retryNumber"]:
            if key in arguments and arguments[key] is not None:
                retry_number_value = arguments[key]
                retry_number_source = key
                break

        # Check usage_metadata if not found in top-level
        if retry_number_value is None and usage_metadata:
            for key in ["retry_number", "retryNumber"]:
                if key in usage_metadata and usage_metadata[key] is not None:
                    retry_number_value = usage_metadata[key]
                    retry_number_source = f"usage_metadata.{key}"
                    break

        retry_reason = (
            None if retry_number_value is None else _retry_number_violation(retry_number_value)
        )
        if retry_reason:
            errors.append(f"• {retry_number_source}: {retry_reason}")

        return errors

    async def _validate_boolean_fields(self, arguments: Dict[str, Any]) -> List[str]:
        """Async validation for boolean fields."""
        errors = []

        if "is_streamed" in arguments and arguments["is_streamed"] is not None:
            value = arguments["is_streamed"]
            if isinstance(value, str):
                # Try to convert string to boolean
                if value.lower() in ["true", "1", "yes"]:
                    arguments["is_streamed"] = True
                elif value.lower() in ["false", "0", "no"]:
                    arguments["is_streamed"] = False
                else:
                    errors.append(f"• is_streamed: Cannot convert '{value}' to boolean")
            elif not isinstance(value, bool):
                errors.append(f"• is_streamed: Expected boolean, got {type(value).__name__}")

        return errors

    async def _validate_float_fields(self, arguments: Dict[str, Any]) -> List[str]:
        """Async validation for float fields."""
        errors = []

        if (
            "response_quality_score" in arguments
            and arguments["response_quality_score"] is not None
        ):
            value = arguments["response_quality_score"]
            try:
                # Convert to float if it's a string
                if isinstance(value, str):
                    value = float(value)
                    arguments["response_quality_score"] = value
                elif not isinstance(value, (int, float)):
                    errors.append(
                        f"• response_quality_score: Expected number, got {type(value).__name__}"
                    )
                else:
                    # Validate range 0.0 to 1.0
                    if value < 0.0 or value > 1.0:
                        errors.append(
                            f"• response_quality_score: Must be between 0.0 and 1.0, got {value}"
                        )
            except (ValueError, TypeError):
                errors.append(f"• response_quality_score: Cannot convert '{value}' to number")

        return errors

    async def _validate_timestamp_fields(self, arguments: Dict[str, Any]) -> List[str]:
        """Async validation for timestamp fields."""
        errors = []

        timestamp_fields = ["request_time", "response_time", "completion_start_time"]
        for field in timestamp_fields:
            if field in arguments and arguments[field] is not None:
                value = arguments[field]
                if not isinstance(value, str):
                    errors.append(f"• {field}: Expected ISO UTC string, got {type(value).__name__}")
                    continue

                # Check for basic ISO format with Z suffix
                if not value.endswith("Z"):
                    errors.append(f"• {field}: Must end with 'Z' for UTC timezone, got '{value}'")
                    continue

                try:
                    # Try to parse the timestamp
                    parse_str = value.replace("Z", "+00:00")
                    datetime.fromisoformat(parse_str)
                except ValueError:
                    errors.append(
                        f"• {field}: Invalid ISO UTC format, "
                        f"expected 'YYYY-MM-DDTHH:MM:SS.sssZ', got '{value}'"
                    )
                    continue

        return errors

    async def _validate_special_fields(self, arguments: Dict[str, Any]) -> List[str]:
        """Async validation for special fields like time_to_first_token."""
        errors = []

        # Validate time_to_first_token
        if "time_to_first_token" in arguments and arguments["time_to_first_token"] is not None:
            value = arguments["time_to_first_token"]
            try:
                if isinstance(value, str):
                    value = int(value)
                    arguments["time_to_first_token"] = value
                elif isinstance(value, bool) or not isinstance(value, int):
                    errors.append(
                        f"• time_to_first_token: Expected integer, got {type(value).__name__}"
                    )
                else:
                    if value < 0:
                        errors.append(
                            f"• time_to_first_token: Must be non-negative (>= 0), got {value}"
                        )
                    elif value > 60000:
                        errors.append(
                            f"• time_to_first_token: Too large ({value}ms), maximum is 60,000ms"
                        )
            except (ValueError, TypeError):
                errors.append(f"• time_to_first_token: Cannot convert '{value}' to integer")

        return errors

    async def _validate_field_combinations_async(self, arguments: Dict[str, Any]) -> List[str]:
        """Async validation for field combinations."""
        # For now, delegate to the synchronous version
        # In the future, this could include async UCM validation
        return self._validate_field_combinations(arguments)

    @cache_response("validation", ttl_seconds=600)  # Cache validation results for 10 minutes
    async def _validate_transaction_inputs_async(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Async version of transaction validation with smart ordering and concurrent processing."""
        try:
            # Phase 1: Fast validation checks (fail fast for common errors)
            fast_validation_errors = await self._validate_fast_checks(arguments)
            if fast_validation_errors:
                # Performance metrics recording removed - handled by external monitoring
                return {"valid": False, "message": fast_validation_errors}

            # Phase 2: Concurrent detailed validation (only if fast checks pass)
            validation_tasks = [
                self._validate_required_fields(arguments),
                self._validate_numeric_fields(arguments),
                self._validate_string_fields(arguments),
                self._validate_optional_fields(arguments),
                self._validate_boolean_fields(arguments),
                self._validate_float_fields(arguments),
                self._validate_timestamp_fields(arguments),
                self._validate_special_fields(arguments),
            ]

            # Execute all detailed validations concurrently
            validation_results = await asyncio.gather(*validation_tasks, return_exceptions=True)

            # Performance metrics recording removed - handled by external monitoring

            # Collect all errors from validation results
            errors = []
            for result in validation_results:
                if isinstance(result, Exception):
                    logger.error(f"Validation task failed: {result}")
                    errors.append(f"• Validation error: {str(result)}")
                elif isinstance(result, list):
                    errors.extend(result)

            # Progressive validation for field combinations (async)
            combination_warnings = await self._validate_field_combinations_async(arguments)

            if errors:
                # Create comprehensive error message with field-by-field guidance
                error_count = len(errors)
                error_summary = (
                    f"⚠️ CRITICAL: **{error_count} Validation Error"
                    f"{'s' if error_count > 1 else ''} Found**"
                )

                # Group errors by category for better organization
                field_errors = []
                format_errors = []
                range_errors = []

                for error in errors:
                    if "Expected" in error or "got" in error:
                        format_errors.append(error)
                    elif "Must be" in error or "between" in error or "positive" in error:
                        range_errors.append(error)
                    else:
                        field_errors.append(error)

                detailed_message = f"{error_summary}\n\n"

                if format_errors:
                    detailed_message += "**Format Issues:**\n" + "\n".join(format_errors) + "\n\n"

                if range_errors:
                    detailed_message += (
                        "**📊 Value Range Issues:**\n" + "\n".join(range_errors) + "\n\n"
                    )

                if field_errors:
                    detailed_message += "**⚠️ Field Issues:**\n" + "\n".join(field_errors) + "\n\n"

                # Add helpful guidance based on error types
                detailed_message += "**💡 Quick Fixes:**\n"
                if any("response_quality_score" in error for error in errors):
                    detailed_message += (
                        "• response_quality_score: Use values between 0.0 (poor) and 1.0 (excellent)\n"
                    )
                if any("timestamp" in error or "time" in error for error in errors):
                    detailed_message += (
                        "• Timestamps: Use ISO UTC format like '2025-06-16T15:30:45.123Z'\n"
                    )
                if any("boolean" in error for error in errors):
                    detailed_message += "• Booleans: Use true/false, 'true'/'false', or 1/0\n"
                if any("string" in error for error in errors):
                    detailed_message += "• Strings: Ensure non-empty text without special characters (<, >, \", ', &)\n"
                if any("integer" in error for error in errors):
                    detailed_message += (
                        "• Numbers: input_tokens must be > 0, or 0 with "
                        "cache_read_tokens or cache_creation_tokens above 0; "
                        "output_tokens and duration_ms must be >= 0\n"
                    )

                detailed_message += "\n**📚 Get Help:**\n"
                detailed_message += "• Use get_examples() to see working examples\n"
                detailed_message += "• Use get_capabilities() to see all field requirements\n"
                detailed_message += (
                    "• Use parse_natural_language(text='subscriber migration') for migration help\n"
                )
                detailed_message += _validate_before_sending_hint()

                return {"valid": False, "message": detailed_message}

            # Return success with progressive guidance
            # Performance metrics recording removed - handled by external monitoring

            success_message = "All inputs are valid"
            if combination_warnings:
                success_message += "\n\n**🔍 Progressive Enhancement Suggestions:**\n" + "\n".join(
                    combination_warnings
                )
                success_message += "\n\n**Note:** These are optimization suggestions, not errors. Your transaction will work as-is."

            return {"valid": True, "message": success_message}

        except Exception as e:
            # Performance metrics recording removed - handled by external monitoring
            logger.error(f"Error in async validation: {e}")
            return {"valid": False, "message": f"Validation error: {str(e)}"}

    async def _validate_transaction_inputs_with_details(
        self, arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate transaction input data with detailed error messages (async optimized)."""
        try:
            errors = []

            # Check for old subscriber format first
            old_format_error = self._check_for_old_subscriber_format(arguments)
            if old_format_error:
                return {"valid": False, "message": old_format_error}

            # Check for invalid task_id field (removed from API)
            if "task_id" in arguments:
                return {
                    "valid": False,
                    "message": "⚠️ **Unsupported field: task_id**\n\n"
                    "The 'task_id' field is not supported by the Revenium API — it was removed from the wire contract and is silently ignored (no error is returned).\n\n"
                    "**Remove this field**: task_id\n\n"
                    "**Use trace_id instead**: For session/conversation tracking, use 'trace_id'\n\n"
                    "**Example**:\n"
                    "```json\n"
                    "{\n"
                    '  "trace_id": "conv_session_001",  // Use this\n'
                    '  // "task_id": "task_001"        // Remove this\n'
                    "}\n"
                    "```\n\n"
                    "**Quick Fix**: Replace 'task_id' with 'trace_id' for tracking purposes.",
                }

            for field in ["input_tokens", "output_tokens", "duration_ms"]:
                if field in arguments:
                    value = arguments[field]
                    original_value = value

                    if isinstance(value, str):
                        try:
                            value = int(value)
                            arguments[field] = value
                        except ValueError:
                            errors.append(
                                f"• {field}: Cannot convert '{original_value}' to integer"
                            )
                            continue
                    elif isinstance(value, bool) or not isinstance(value, int):
                        errors.append(f"• {field}: Expected integer, got {type(value).__name__}")
                        continue

                    if field == "input_tokens":
                        if value <= 0:
                            errors.append(
                                f"• {field}: Must be a positive integer (> 0), got {value}"
                            )
                            continue
                    elif value < 0:
                        errors.append(f"• {field}: Must be non-negative (>= 0), got {value}")
                        continue

                    if value > 10_000_000:
                        errors.append(
                            f"• {field}: Value too large ({value}), maximum is 10,000,000"
                        )
                        continue

            # Validate string fields
            for field in ["model", "provider"]:
                if field in arguments:
                    value = arguments[field]
                    if not isinstance(value, str):
                        errors.append(f"• {field}: Expected string, got {type(value).__name__}")
                        continue
                    if not value.strip():
                        errors.append(f"• {field}: Cannot be empty")
                        continue
                    # Security: Prevent injection attempts
                    if len(value) > 200:
                        errors.append(f"• {field}: Too long (max 200 characters)")
                        continue
                    if any(char in value for char in ["<", ">", '"', "'", "&"]):
                        errors.append(f"• {field}: Contains invalid characters")
                        continue

            # Validate operation_type field (critical for API compatibility)
            if "operation_type" in arguments and arguments["operation_type"] is not None:
                value = arguments["operation_type"]
                if not isinstance(value, str):
                    errors.append(f"• operation_type: Expected string, got {type(value).__name__}")
                elif not value.strip():
                    errors.append("• operation_type: Cannot be empty")
                elif value not in ["CHAT", "COMPLETION", "EMBEDDING", "FINE_TUNING", "MODERATION"]:
                    errors.append(
                        f"• operation_type: Invalid value '{value}', must be one of: CHAT, COMPLETION, EMBEDDING, FINE_TUNING, MODERATION"
                    )

            # Validate boolean fields
            if "is_streamed" in arguments and arguments["is_streamed"] is not None:
                value = arguments["is_streamed"]
                if isinstance(value, str):
                    # Try to convert string to boolean
                    if value.lower() in ["true", "1", "yes"]:
                        arguments["is_streamed"] = True
                    elif value.lower() in ["false", "0", "no"]:
                        arguments["is_streamed"] = False
                    else:
                        errors.append(f"• is_streamed: Cannot convert '{value}' to boolean")
                elif not isinstance(value, bool):
                    errors.append(f"• is_streamed: Expected boolean, got {type(value).__name__}")

            # Validate optional string fields with proper length and character validation
            optional_string_fields = [
                "organization_name",
                "task_type",
                "agent",
                "stop_reason",
                "trace_id",
                "product_name",
                "subscription_id",
                "error_reason",
                "ticket_id",
                "skill_name",
                "skill_source",
                "skill_kind",
                "skill_plugin_name",
                "skill_marketplace_name",
                "skill_invocation_trigger",
                "effort",
                "model_host",
                "subscriber_email_source",
                "entrypoint",
            ]
            for field in optional_string_fields:
                if field in arguments and arguments[field] is not None:
                    value = arguments[field]
                    if not isinstance(value, str):
                        errors.append(f"• {field}: Expected string, got {type(value).__name__}")
                        continue
                    if not value.strip():
                        errors.append(f"• {_empty_string_refusal(field)}")
                        continue
                    # Security: Prevent injection and limit length
                    max_length = _optional_string_max_length(field)
                    if len(value) > max_length:
                        errors.append(
                            f"• {field}: Too long (max {max_length} characters), got {len(value)}"
                        )
                        continue
                    if any(char in value for char in ["<", ">", '"', "'", "&"]):
                        errors.append(f"• {field}: Contains invalid characters (<, >, \", ', &)")
                        continue

            errors.extend(_skill_vocabulary_errors(arguments))
            errors.extend(_effort_format_errors(arguments))
            errors.extend(_entrypoint_format_errors(arguments))
            errors.extend(_email_source_shape_errors(arguments))
            errors.extend(_prompt_context_errors(arguments))

            # Validate response_quality_score (critical missing validation!)
            if (
                "response_quality_score" in arguments
                and arguments["response_quality_score"] is not None
            ):
                value = arguments["response_quality_score"]
                try:
                    # Convert to float if it's a string
                    if isinstance(value, str):
                        value = float(value)
                        arguments["response_quality_score"] = value
                    elif not isinstance(value, (int, float)):
                        errors.append(
                            f"• response_quality_score: Expected number, got {type(value).__name__}"
                        )
                    else:
                        # Validate range 0.0 to 1.0
                        if value < 0.0 or value > 1.0:
                            errors.append(
                                f"• response_quality_score: Must be between 0.0 and 1.0, got {value}"
                            )

                except (ValueError, TypeError):
                    errors.append(f"• response_quality_score: Cannot convert '{value}' to number")

            # Validate timestamp fields (critical missing validation!)
            timestamp_fields = ["request_time", "response_time", "completion_start_time"]
            for field in timestamp_fields:
                if field in arguments and arguments[field] is not None:
                    value = arguments[field]
                    if not isinstance(value, str):
                        errors.append(
                            f"• {field}: Expected ISO UTC string, got {type(value).__name__}"
                        )
                        continue

                    # Check for basic ISO format with Z suffix
                    if not value.endswith("Z"):
                        errors.append(
                            f"• {field}: Must end with 'Z' for UTC timezone, got '{value}'"
                        )
                        continue

                    try:
                        # Try to parse the timestamp
                        parse_str = value.replace("Z", "+00:00")
                        datetime.fromisoformat(parse_str)
                    except ValueError:
                        errors.append(
                            f"• {field}: Invalid ISO UTC format, expected 'YYYY-MM-DDTHH:MM:SS.sssZ', got '{value}'"
                        )
                        continue

            # Validate time_to_first_token
            if "time_to_first_token" in arguments and arguments["time_to_first_token"] is not None:
                value = arguments["time_to_first_token"]
                try:
                    if isinstance(value, str):
                        value = int(value)
                        arguments["time_to_first_token"] = value
                    elif isinstance(value, bool) or not isinstance(value, int):
                        errors.append(
                            f"• time_to_first_token: Expected integer, got {type(value).__name__}"
                        )
                    else:
                        if value < 0:
                            errors.append(
                                f"• time_to_first_token: Must be non-negative (>= 0), got {value}"
                            )
                        elif value > 60000:
                            errors.append(
                                f"• time_to_first_token: Too large ({value}ms), maximum is 60,000ms"
                            )

                except (ValueError, TypeError):
                    errors.append(f"• time_to_first_token: Cannot convert '{value}' to integer")

            # Progressive validation for field combinations (async)
            combination_warnings = await self._validate_field_combinations_async(arguments)

            if errors:
                # Create comprehensive error message with field-by-field guidance
                error_count = len(errors)
                error_summary = (
                    f"🚨 **{error_count} Validation Error{'s' if error_count > 1 else ''} Found**"
                )

                # Group errors by category for better organization
                field_errors = []
                format_errors = []
                range_errors = []

                for error in errors:
                    if "Expected" in error or "got" in error:
                        format_errors.append(error)
                    elif "Must be" in error or "between" in error or "positive" in error:
                        range_errors.append(error)
                    else:
                        field_errors.append(error)

                detailed_message = f"{error_summary}\n\n"

                if format_errors:
                    detailed_message += (
                        "**🔧 Format Issues:**\n" + "\n".join(format_errors) + "\n\n"
                    )

                if range_errors:
                    detailed_message += (
                        "**📊 Value Range Issues:**\n" + "\n".join(range_errors) + "\n\n"
                    )

                if field_errors:
                    detailed_message += "**⚠️ Field Issues:**\n" + "\n".join(field_errors) + "\n\n"

                # Add helpful guidance based on error types
                detailed_message += "**💡 Quick Fixes:**\n"
                if any("response_quality_score" in error for error in errors):
                    detailed_message += "• response_quality_score: Use values between 0.0 (poor) and 1.0 (excellent)\n"
                if any("timestamp" in error or "time" in error for error in errors):
                    detailed_message += (
                        "• Timestamps: Use ISO UTC format like '2025-06-16T15:30:45.123Z'\n"
                    )
                if any("boolean" in error for error in errors):
                    detailed_message += "• Booleans: Use true/false, 'true'/'false', or 1/0\n"
                if any("string" in error for error in errors):
                    detailed_message += "• Strings: Ensure non-empty text without special characters (<, >, \", ', &)\n"
                if any("integer" in error for error in errors):
                    detailed_message += (
                        "• Numbers: input_tokens must be > 0; output_tokens and "
                        "duration_ms must be >= 0\n"
                    )

                detailed_message += "\n**📚 Get Help:**\n"
                detailed_message += "• Use get_examples() to see working examples\n"
                detailed_message += "• Use get_capabilities() to see all field requirements\n"
                detailed_message += (
                    "• Use parse_natural_language(text='subscriber migration') for migration help\n"
                )
                detailed_message += _validate_before_sending_hint()

                return {"valid": False, "message": detailed_message}

            # Return success with progressive guidance
            success_message = "All inputs are valid"
            if combination_warnings:
                success_message += "\n\n**🔍 Progressive Enhancement Suggestions:**\n" + "\n".join(
                    combination_warnings
                )
                success_message += "\n\n**Note:** These are optimization suggestions, not errors. Your transaction will work as-is."

            return {"valid": True, "message": success_message}

        except Exception as e:
            logger.error(f"Error in detailed validation: {e}")
            return {"valid": False, "message": f"Validation error: {str(e)}"}

    def _sanitize_for_logging(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize data for safe logging by removing sensitive information."""
        import copy

        sanitized = copy.deepcopy(data)

        # Remove or mask sensitive fields
        sensitive_fields = [
            "subscriberCredential",
            "credential_value",
            "api_key",
            "subscriberCredentialName",
            "credential_name",
        ]

        for field in sensitive_fields:
            if field in sanitized:
                if sanitized[field]:
                    # Mask the value but keep some info for debugging
                    sanitized[field] = (
                        f"***{str(sanitized[field])[-4:]}"
                        if len(str(sanitized[field])) > 4
                        else "***"
                    )

        # Handle nested subscriber credential object
        if "subscriber" in sanitized and isinstance(sanitized["subscriber"], dict):
            if "credential" in sanitized["subscriber"] and isinstance(
                sanitized["subscriber"]["credential"], dict
            ):
                if "value" in sanitized["subscriber"]["credential"]:
                    value = sanitized["subscriber"]["credential"]["value"]
                    if value:
                        sanitized["subscriber"]["credential"]["value"] = (
                            f"***{str(value)[-4:]}" if len(str(value)) > 4 else "***"
                        )

        return sanitized

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics for monitoring."""
        stats = {}

        for operation, times in self._operation_times.items():
            if times:
                stats[operation] = {
                    "count": len(times),
                    "avg_ms": sum(times) / len(times),
                    "min_ms": min(times),
                    "max_ms": max(times),
                    "last_ms": times[-1] if times else 0,
                }
            else:
                stats[operation] = {"count": 0, "avg_ms": 0, "min_ms": 0, "max_ms": 0, "last_ms": 0}

        # Add cache statistics
        stats["validation_cache"] = {
            "size": len(self._validation_cache),
            "max_size": self._cache_max_size,
            "hit_rate": self._calculate_cache_hit_rate(),
        }

        return stats

    def _calculate_cache_hit_rate(self) -> float:
        """Calculate cache hit rate for performance monitoring."""
        # This is a simplified calculation - in production you'd track hits/misses
        if len(self._validation_cache) > 0:
            return min(100.0, (len(self._validation_cache) / self._cache_max_size) * 100)
        return 0.0

    # Performance monitoring decorator removed - infrastructure monitoring handled externally
    def reject_deprecated_submission_aliases(self, arguments: Dict[str, Any]) -> None:
        """Reject the deprecated submission aliases up-front.

        The metering API stopped accepting `organizationId` / `productId` on the
        wire, so accepting the snake_case aliases silently would lose data —
        surface a clear error pointing callers at the new field names.

        Called from the live submit, the dry-run branch and the validate action
        of MeteringManagement.handle_action, so that a payload a dry run or
        validate calls valid cannot fail on submit (and vice versa).
        """
        for old_name, new_name in _DEPRECATED_SUBMISSION_ALIASES.items():
            if old_name in arguments:
                raise create_structured_validation_error(
                    message=(
                        f"{old_name!r} is no longer accepted — the metering API "
                        f"stopped accepting this field. Use {new_name!r} instead."
                    ),
                    field=old_name,
                    value=arguments.get(old_name),
                    suggestions=[
                        f"Rename `{old_name}` to `{new_name}` in your tool call.",
                        f"`{new_name}` is accepted by submit_ai_transaction and is "
                        "carried through to the metering payload.",
                        "See BACK-1456 for the migration context.",
                    ],
                )

    def reject_what_submit_refuses(self, arguments: Dict[str, Any]) -> None:
        """Run the deprecated-alias and transaction-id refusals the live submit runs first.

        Every pre-flight path (dry run, validate, the field-validation tool's
        validate_test_data) calls this, so none of them calls valid a payload
        the submit refuses.
        """
        self.reject_deprecated_submission_aliases(arguments)
        self.reject_unrecognized_transaction_id(arguments)

    def reject_unrecognized_transaction_id(self, arguments: Dict[str, Any]) -> None:
        """Reject a caller-supplied transaction_id the backend would drop.

        Called from the live submit, the dry-run branch and the validate action
        of MeteringManagement.handle_action, so neither a dry run nor validate
        calls valid an id the live submit refuses.
        """
        if arguments.get("transaction_id") is not None:
            self._validate_transaction_id_format(arguments["transaction_id"])

    async def submit_transaction(
        self,
        client: ReveniumClient,
        arguments: Dict[str, Any],
        scope: TenantScope,
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> Dict[str, Any]:
        # UCM-only validation - let the API handle required field validation
        # No hardcoded required fields - API will validate based on UCM capabilities
        logger.info("Transaction submission validation delegated to API based on UCM capabilities")

        self.reject_deprecated_submission_aliases(arguments)

        # Security validation: Sanitize and validate inputs (async optimized)
        validation_result = await self._validate_transaction_inputs_async(arguments, ctx=ctx)
        if not validation_result["valid"]:
            raise create_structured_validation_error(
                message=f"⚠️ CRITICAL: Transaction validation failed - {validation_result['message']}",
                field="transaction_data",
                value=arguments,
                suggestions=[
                    "⚠️ CRITICAL: Always verify model/provider combinations using AI models tools before sending transactions",
                    "Use validate_model_provider() to check if your model/provider combination is supported",
                    "Use get_capabilities() to see all required and optional fields",
                    "Ensure all required fields (model, provider, input_tokens, output_tokens, duration_ms) are provided",
                    "Check that input_tokens is greater than zero, or zero with cache_read_tokens or cache_creation_tokens above zero, and that output_tokens and duration_ms are not negative",
                ],
                examples={
                    "valid_transaction": {
                        "model": "gpt-4",
                        "provider": "OPENAI",
                        "input_tokens": 1500,
                        "output_tokens": 800,
                        "duration_ms": 2500,
                    },
                    "validation_workflow": [
                        "list_ai_models()",
                        "validate_model_provider(model='gpt-4', provider='OPENAI')",
                        "submit_ai_transaction(model='gpt-4', provider='OPENAI', input_tokens=1500, output_tokens=800, duration_ms=2500)",
                    ],
                },
            )

        user_supplied_id = arguments.get("transaction_id")
        self.reject_unrecognized_transaction_id(arguments)
        transaction_id = user_supplied_id or self._generate_transaction_id()

        # Build payload with required fields matching the API format
        now_time = self._iso_utc()

        # Handle time_to_first_token with smart defaults and validation
        time_to_first_token = arguments.get("time_to_first_token")
        if time_to_first_token is not None:
            try:
                time_to_first_token = int(time_to_first_token)
                if time_to_first_token < 0:
                    raise create_structured_validation_error(
                        message="🕒 Invalid time_to_first_token: Must be non-negative (>= 0)",
                        field="time_to_first_token",
                        value=time_to_first_token,
                        suggestions=[
                            "Provide a positive integer value in milliseconds",
                            "Typical values range from 50ms to 5000ms",
                            "Or omit the field to auto-calculate from duration_ms",
                            "Auto-calculation uses 10% of total duration as default",
                        ],
                        examples={
                            "valid_values": [100, 500, 1000, 2500],
                            "auto_calculation": f"Auto-calculated: {int(arguments['duration_ms']) // 10}ms (10% of {arguments['duration_ms']}ms)",
                            "usage": "time_to_first_token=500  # 500 milliseconds",
                        },
                    )
                logger.info(f"Using provided time_to_first_token: {time_to_first_token}ms")
            except (ValueError, TypeError):
                raise create_structured_validation_error(
                    message=f"🕒 Invalid time_to_first_token format: Cannot convert '{time_to_first_token}' to integer",
                    field="time_to_first_token",
                    value=time_to_first_token,
                    suggestions=[
                        "Provide an integer value in milliseconds",
                        "Remove quotes if you provided a string number",
                        "Or omit the field to auto-calculate from duration_ms",
                        "Auto-calculation uses 10% of total duration as default",
                    ],
                    examples={
                        "valid_format": 500,  # Integer, not string
                        "invalid_format": "500",  # String
                        "auto_calculation": f"Auto-calculated: {int(arguments['duration_ms']) // 10}ms (10% of {arguments['duration_ms']}ms)",
                    },
                )
        else:
            # Auto-calculate as 10% of total duration (reasonable default for streaming)
            time_to_first_token = int(arguments["duration_ms"]) // 10
            logger.debug(f"Auto-calculated time_to_first_token: {time_to_first_token}ms")

        # Process timestamp fields with validation and auto-population. A given
        # request_time anchors the omitted response and completion-start times,
        # so a backfilled transaction is not recorded as finishing now.
        request_time = self._process_timestamp_field(arguments, "request_time", now_time)
        response_time = self._backfilled_timestamp(
            arguments, "response_time", int(arguments["duration_ms"]), now_time
        )
        completion_start_time = self._backfilled_timestamp(
            arguments, "completion_start_time", time_to_first_token, now_time
        )

        # ticketId is capped by the API (metering spec
        # AICompletionMetadataResource.ticketId maxLength, mirrored in
        # _OPTIONAL_STRING_MAX_LENGTH_OVERRIDES) — reject client-side so agents
        # get a structured pre-flight error instead of an API 400.
        ticket_id_max = _optional_string_max_length("ticket_id")
        ticket_id_value = arguments.get("ticket_id")
        if isinstance(ticket_id_value, str) and len(ticket_id_value) > ticket_id_max:
            raise create_structured_validation_error(
                message=(
                    f"ticket_id too long: {len(ticket_id_value)} characters "
                    f"(max {ticket_id_max})"
                ),
                field="ticket_id",
                value=f"{ticket_id_value[:32]}... ({len(ticket_id_value)} chars)",
                suggestions=[
                    "Provide the ticket identifier only (e.g. 'JIRA-1234'), not a description",
                    f"Trim the value to at most {ticket_id_max} characters",
                    "Or omit ticket_id if no ticket applies to this transaction",
                ],
                examples={"valid_format": "JIRA-1234", "max_length": ticket_id_max},
            )

        # skillInvocationTrigger is persisted in a much narrower column than the
        # rest of the attribution fields. An overlong value does not fail just
        # the field — the write of the whole metric fails downstream, well after
        # this call has reported success — so it has to be caught here.
        trigger_max = _optional_string_max_length("skill_invocation_trigger")
        trigger_value = arguments.get("skill_invocation_trigger")
        if isinstance(trigger_value, str) and len(trigger_value) > trigger_max:
            raise create_structured_validation_error(
                message=(
                    f"skill_invocation_trigger too long: {len(trigger_value)} characters "
                    f"(max {trigger_max})"
                ),
                field="skill_invocation_trigger",
                value=f"{trigger_value[:32]}... ({len(trigger_value)} chars)",
                suggestions=[
                    "Use a short trigger label, not a description of the invocation",
                    f"Trim the value to at most {trigger_max} characters",
                    "Or omit skill_invocation_trigger when the trigger is unknown",
                ],
                examples={
                    "common_values": list(_SKILL_INVOCATION_TRIGGER_EXAMPLES),
                    "max_length": trigger_max,
                },
            )

        # skillName, skillPluginName and skillMarketplaceName are persisted in
        # 256-character skill-catalog columns, and the catalog write runs
        # fail-open downstream: an overlong value is never rejected — the
        # insert fails silently and the transaction loses its skill attribution
        # permanently while this call still reports success. Reject it here.
        for catalog_field in ("skill_name", "skill_plugin_name", "skill_marketplace_name"):
            catalog_max = _optional_string_max_length(catalog_field)
            catalog_value = arguments.get(catalog_field)
            if isinstance(catalog_value, str) and len(catalog_value) > catalog_max:
                raise create_structured_validation_error(
                    message=(
                        f"{catalog_field} too long: {len(catalog_value)} characters "
                        f"(max {catalog_max})"
                    ),
                    field=catalog_field,
                    value=f"{catalog_value[:32]}... ({len(catalog_value)} chars)",
                    suggestions=[
                        "Use the short name only, not a description",
                        f"Trim the value to at most {catalog_max} characters",
                        f"Or omit {catalog_field} if it does not apply to this transaction",
                    ],
                    examples={"valid_format": "portfolio-analyzer", "max_length": catalog_max},
                )

        # skillSource and skillKind feed a shared skill catalog row that is
        # written once from the first submission naming the skill and is never
        # rewritten, so an unlisted value here is not a rejected transaction —
        # it is a permanently wrong catalog entry.
        for skill_field, accepted_values in _SKILL_VOCABULARIES.items():
            skill_value = arguments.get(skill_field)
            if isinstance(skill_value, str) and skill_value not in accepted_values:
                raise create_structured_validation_error(
                    message=(
                        f"Invalid {skill_field}: '{skill_value}' is not an accepted value, "
                        f"must be one of: {', '.join(accepted_values)}"
                    ),
                    field=skill_field,
                    value=skill_value,
                    suggestions=[
                        f"Use one of the accepted values: {', '.join(accepted_values)}",
                        "Values are case-sensitive and are not free text",
                        f"Or omit {skill_field} when the value is unknown",
                    ],
                    examples={
                        "accepted_values": list(accepted_values),
                        "valid_format": accepted_values[0],
                    },
                )

        # effort, modelHost and subscriberEmailSource are capped by the metering
        # spec (AICompletionMetadataResource maxLength, mirrored in
        # _OPTIONAL_STRING_MAX_LENGTH_OVERRIDES) — reject client-side so agents
        # get a structured pre-flight error instead of an API 400.
        email_source_value = arguments.get("subscriber_email_source")
        if isinstance(email_source_value, str) and "@" in email_source_value:
            # PII gate before the length gate: a short address (a@b.co) fits the
            # cap, so the cap alone cannot catch it. Value withheld — it IS the PII.
            raise create_structured_validation_error(
                message=(
                    "subscriber_email_source looks like an email address "
                    "(contains '@'); value withheld"
                ),
                field="subscriber_email_source",
                value="(withheld: value contains '@')",
                suggestions=[
                    "Record how the email was resolved, never the address itself",
                    "Use a short source label such as 'git', 'env' or 'cli-flag'",
                    "Or omit subscriber_email_source when provenance is unknown",
                ],
                examples={"valid_format": _COMPLETION_PROVENANCE_EXAMPLES["subscriber_email_source"]},
            )
        for provenance_field, provenance_example in _COMPLETION_PROVENANCE_EXAMPLES.items():
            provenance_max = _optional_string_max_length(provenance_field)
            provenance_value = arguments.get(provenance_field)
            if isinstance(provenance_value, str) and len(provenance_value) > provenance_max:
                suggestions = [
                    f"Use the short {provenance_field} label only "
                    f"(e.g. '{provenance_example}'), not a description",
                    f"Trim the value to at most {provenance_max} characters",
                    f"Or omit {provenance_field} when it does not apply to this transaction",
                ]
                if provenance_field == "subscriber_email_source":
                    # It records how the email was resolved, never an address:
                    # an address both breaks the cap and leaks PII into a
                    # field that is not treated as PII downstream.
                    suggestions.insert(
                        1, "Record how the email was resolved, never the address itself"
                    )
                raise create_structured_validation_error(
                    message=(
                        f"{provenance_field} too long: {len(provenance_value)} characters "
                        f"(max {provenance_max})"
                    ),
                    field=provenance_field,
                    value=f"{provenance_value[:32]}... ({len(provenance_value)} chars)",
                    suggestions=suggestions,
                    examples={
                        "valid_format": provenance_example,
                        "max_length": provenance_max,
                    },
                )

        # The effort vocabulary is open, but its shape is not: the platform
        # enforces _EFFORT_PATTERN, so a value carrying spaces or punctuation is
        # rejected upstream after this call has reported success.
        if _effort_format_errors(arguments):
            raise create_structured_validation_error(
                message=(
                    f"Invalid effort: '{arguments.get('effort')}' must match "
                    f"{_EFFORT_PATTERN.pattern}"
                ),
                field="effort",
                value=arguments.get("effort"),
                suggestions=[
                    "Use letters, digits, underscore or hyphen only - no spaces or punctuation",
                    "Any well-formed value is accepted: vendor effort vocabularies differ "
                    "and unrecognised levels are stored verbatim",
                    "Or omit effort when the model reports no reasoning effort",
                ],
                examples={
                    "valid_format": _COMPLETION_PROVENANCE_EXAMPLES["effort"],
                    "pattern": _EFFORT_PATTERN.pattern,
                    "max_length": _optional_string_max_length("effort"),
                },
            )

        self._reject_invalid_entrypoint(arguments)
        self._reject_invalid_prompt_context(arguments)

        # Build payload matching EXACT Revenium API requirements
        payload = {
            "transactionId": transaction_id,
            "model": arguments["model"],
            "provider": arguments["provider"],
            "inputTokenCount": int(arguments["input_tokens"]),
            "outputTokenCount": int(arguments["output_tokens"]),
            "totalTokenCount": int(arguments["input_tokens"]) + int(arguments["output_tokens"]),
            "requestDuration": int(arguments["duration_ms"]),
            "costType": "AI",
            "stopReason": arguments.get("stop_reason", "END"),
            "isStreamed": arguments.get("is_streamed", False),
            "operationType": arguments.get("operation_type", "CHAT"),
            "reasoningTokenCount": int(arguments.get("reasoning_tokens", 0)),
            "cacheCreationTokenCount": int(arguments.get("cache_creation_tokens", 0)),
            "cacheReadTokenCount": int(arguments.get("cache_read_tokens", 0)),
            "timeToFirstToken": time_to_first_token,
            "requestTime": request_time,
            "responseTime": response_time,
            "completionStartTime": completion_start_time,
        }

        # Add optional fields if provided (matching API format)
        optional_fields = {
            "organizationName": arguments.get("organization_name"),
            "productName": arguments.get("product_name"),
            "taskType": arguments.get("task_type"),
            "agent": arguments.get("agent"),
            "errorReason": arguments.get("error_reason"),
            "traceId": arguments.get("trace_id"),
            "subscriptionId": arguments.get("subscription_id"),
            "responseQualityScore": arguments.get("response_quality_score"),
            # Ticket + skill attribution (nullable, optional — omitted when
            # absent so existing submissions keep byte-identical payloads).
            # Deliberately NOT routed through trace_fields.extract_trace_fields:
            # that helper applies env-var fallbacks, and skill attribution must
            # stay per-call opt-in or every transaction inherits a stale skill.
            "ticketId": arguments.get("ticket_id"),
            "skillName": arguments.get("skill_name"),
            "skillSource": arguments.get("skill_source"),
            "skillKind": arguments.get("skill_kind"),
            "skillPluginName": arguments.get("skill_plugin_name"),
            "skillMarketplaceName": arguments.get("skill_marketplace_name"),
            "skillInvocationTrigger": arguments.get("skill_invocation_trigger"),
            # Completion provenance (nullable, optional). Same opt-in contract
            # as the ticket/skill fields and for the same reason: these vary per
            # call, so an env-var fallback would stamp a stale host or effort on
            # every subsequent transaction.
            "effort": arguments.get("effort"),
            "modelHost": arguments.get("model_host"),
            "subscriberEmailSource": arguments.get("subscriber_email_source"),
            "entrypoint": arguments.get("entrypoint"),
            **{
                wire_name: arguments.get(argument)
                for argument, wire_name in _PROMPT_CONTEXT_WIRE_NAMES.items()
            },
        }

        # Add non-None optional fields
        for key, value in optional_fields.items():
            if value is not None:
                payload[key] = value

        # Extract and add trace fields (10 tracing fields for distributed tracing)
        # Extracted from arguments, with env var fallback on a local server only
        # Note: trace fields from usage_metadata CAN override default operationType
        # as per the distributed tracing design (user-provided values take precedence)
        trace_fields = extract_trace_fields(arguments)
        for key, value in trace_fields.items():
            payload[key] = value

        # Handle new subscriber object structure
        if "subscriber" in arguments and arguments["subscriber"] is not None:
            subscriber = arguments["subscriber"]
            subscriber_payload = {}

            # Add subscriber.id if provided
            if "id" in subscriber and subscriber["id"] is not None:
                subscriber_payload["id"] = subscriber["id"]

            # Add subscriber.email if provided
            if "email" in subscriber and subscriber["email"] is not None:
                subscriber_payload["email"] = subscriber["email"]

            # Add subscriber.credential object if provided
            if "credential" in subscriber and subscriber["credential"] is not None:
                credential = subscriber["credential"]
                credential_payload = {}

                if "name" in credential and credential["name"] is not None:
                    credential_payload["name"] = credential["name"]

                if "value" in credential and credential["value"] is not None:
                    credential_payload["value"] = credential["value"]

                if credential_payload:
                    subscriber_payload["credential"] = credential_payload

            # Add subscriber object to payload if it has any fields
            if subscriber_payload:
                payload["subscriber"] = subscriber_payload

        # Submit transaction to metering API with caching
        endpoint = "/meter/v2/ai/completions"

        # Debug: Log the exact payload being sent (sanitized for security)
        sanitized_payload = self._sanitize_for_logging(payload)
        logger.info(f"Submitting transaction to {endpoint}")
        logger.info(f"Payload structure: {json.dumps(sanitized_payload, indent=2, default=str)}")

        # Check cache for identical submissions (rare but possible for retries)
        cache_key = f"submit_{hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]}"
        cached_response = await response_cache.get_cached_response("api", cache_key, ctx=ctx)

        if cached_response is not None:
            logger.debug("Using cached API response for transaction submission")
            response = cached_response
        else:
            try:
                response = await client.post(endpoint, data=payload)
                if not isinstance(response, dict):
                    response = {}
                logger.info(f"📡 API Response status: {response.get('status', 'unknown')}")
                logger.debug(f"📡 Full API Response: {response}")
                # Cache successful responses for 5 minutes (for retry scenarios)
                if response:
                    await response_cache.set_cached_response(
                        "api", cache_key, response, ttl_seconds=300, ctx=ctx
                    )
            except Exception as api_error:
                logger.error(f"❌ API submission failed: {api_error}")
                logger.error(f"📦 Failed payload: {sanitized_payload}")
                raise

        self.transaction_store.put(
            scope,
            transaction_id,
            {
                "payload": payload,
                "timestamp": datetime.now(timezone.utc),
                "verified": False,
                "submitted": True,
            },
        )

        return {
            "transaction_id": transaction_id,
            "status": "submitted",
            "model": arguments["model"],
            "provider": arguments["provider"],
            "tokens": f"{arguments['input_tokens']} input + {arguments['output_tokens']} output",
            "duration_ms": arguments["duration_ms"],
        }

    def _reject_invalid_entrypoint(self, arguments: Dict[str, Any]) -> None:
        """Raise a structured error for an entrypoint the platform would 400, blank included."""
        if not _entrypoint_format_errors(arguments):
            return
        raise create_structured_validation_error(
            message=(
                f"Invalid entrypoint: '{arguments['entrypoint']}' must match "
                f"{_ENTRYPOINT_PATTERN.pattern}"
            ),
            field="entrypoint",
            value=arguments["entrypoint"],
            suggestions=[
                "Use letters, digits, dot, underscore or hyphen only - no spaces",
                "Any well-formed value is accepted: the launch-surface vocabulary is open",
                "Omit entrypoint when the launch surface is unknown - a blank value is rejected",
            ],
            examples={
                "valid_format": _COMPLETION_PROVENANCE_EXAMPLES["entrypoint"],
                "pattern": _ENTRYPOINT_PATTERN.pattern,
                "max_length": _optional_string_max_length("entrypoint"),
            },
        )

    def _reject_invalid_prompt_context(self, arguments: Dict[str, Any]) -> None:
        """Raise a structured error naming the first prompt-context field the platform would 400."""
        violations = _prompt_context_violations(arguments)
        if not violations:
            return
        field, reason = violations[0]
        example = _PROMPT_CONTEXT_EXAMPLES[field]
        raise create_structured_validation_error(
            message=f"Invalid {field}: {reason}",
            field=field,
            value=arguments.get(field),
            suggestions=[
                f"Send {field} in the shape the platform accepts, e.g. {example!r}",
                "The vocabulary is open: any well-formed value is stored verbatim",
                f"Or omit {field} when the source does not report it",
            ],
            examples={"valid_format": example},
        )

    async def get_transaction_status(
        self, arguments: Dict[str, Any], scope: TenantScope
    ) -> Dict[str, Any]:
        """Get status of a specific transaction."""
        transaction_id = arguments.get("transaction_id")

        if not transaction_id:
            raise create_structured_missing_parameter_error(
                parameter_name="transaction_id",
                action="get_transaction_status",
                examples={
                    "usage": "get_transaction_status(transaction_id='<transaction_id>')",
                    "valid_format": "Transaction ID from submit_ai_transaction response",
                    "example_values": ["tx_abc123def456", "tx_9a72259e8eba", "tx_c6e0f783c0c9"],
                },
            )

        stored_data = self.transaction_store.get(scope, transaction_id)
        if stored_data is not None:
            return {
                "transaction_id": transaction_id,
                "found": True,
                "submitted_at": stored_data["timestamp"].isoformat(),
                "verified": stored_data.get("verified", False),
                "model": stored_data["payload"].get("model", "Unknown"),
                "provider": stored_data["payload"].get("provider", "Unknown"),
            }
        else:
            return {
                "transaction_id": transaction_id,
                "found": False,
                "message": "Transaction not found in this session"
                + submission_text("", f". {_session_only_status_note(transaction_id)}"),
            }

    def _validate_lookup_parameters(self, raw_transaction_ids: Any) -> List[str]:
        """Return the ids lookup_transactions searches, or raise a structured refusal.

        A single id sent as a string is looked up as a one-item list. Blank and
        non-string entries are dropped and duplicates collapse to their first
        occurrence, in request order.

        Raises:
            ToolError: If transaction_ids is not a list or string, is empty, or is too long
        """
        transaction_ids = _lookup_ids_from(raw_transaction_ids)
        if len(transaction_ids) > _LOOKUP_MAX_IDS:
            raise create_structured_validation_error(
                message=(
                    f"lookup_transactions takes at most {_LOOKUP_MAX_IDS} transaction ids "
                    f"per call; got {len(transaction_ids)}."
                ),
                field="transaction_ids",
                value=len(transaction_ids),
                suggestions=[
                    f"Split the ids into batches of {_LOOKUP_MAX_IDS} and look up each "
                    "batch in its own call"
                ],
            )
        if not transaction_ids:
            raise create_structured_missing_parameter_error(
                parameter_name="transaction_ids",
                action="lookup_transactions",
                examples={
                    "usage": "lookup_transactions(transaction_ids=['tx_abc123'])",
                    "batch_usage": "lookup_transactions(transaction_ids=['tx_abc123', 'tx_def456'])",
                    "with_retries": "lookup_transactions(transaction_ids=['tx_abc123'], max_retries=5)",
                    "valid_format": "Transaction IDs from submit_ai_transaction response",
                    "example_values": ["tx_abc123def456", "tx_9a72259e8eba", "tx_c6e0f783c0c9"],
                    "description": "Unified transaction lookup with automatic optimization",
                },
            )
        return transaction_ids

    def _check_session_store(
        self, transaction_ids: Optional[List[str]], scope: TenantScope
    ) -> Tuple[Dict[str, Any], List[str]]:
        """Check local session store for transaction data.

        Searches the local session store for transaction data and returns
        found transactions along with remaining IDs that need API lookup.

        Args:
            transaction_ids: List of transaction IDs to check, or None for all unverified
            scope: Organization whose submissions are searched

        Returns:
            Tuple of (found_transactions_dict, remaining_ids_for_api_search)
        """
        if transaction_ids:
            found_in_session = {
                tid: self.transaction_store.get(scope, tid)
                for tid in transaction_ids
                if self.transaction_store.contains(scope, tid)
            }
            remaining_ids = [tid for tid in transaction_ids if tid not in found_in_session]
        else:
            found_in_session = {
                tid: data
                for tid, data in self.transaction_store.items(scope)
                if not data.get("verified", False)
            }
            remaining_ids = []

        return found_in_session, remaining_ids

    def _process_batch_result(
        self, result: Any, transaction_id: str, operation_name: str
    ) -> Dict[str, Any]:
        """Process individual batch result using extracted patterns."""
        if isinstance(result, Exception):
            # Extract exception handling pattern from lines 1543-1550
            logger.error(
                f"❌ {operation_name.capitalize()} task failed for {transaction_id}: {result}"
            )
            return {
                "transaction_id": transaction_id,
                "found": False,
                "error": str(result),
                "source": "error",
            }
        elif isinstance(result, dict):
            # Extract successful result handling
            return result
        else:
            # Extract unexpected result handling from lines 1573-1580
            logger.error(f"❌ Unexpected result type for {transaction_id}: {type(result)}")
            return {
                "transaction_id": transaction_id,
                "found": False,
                "error": f"Unexpected result type: {type(result)}",
                "source": "error",
            }

    def _build_result_entry(
        self,
        transaction_id: str,
        found: bool,
        source: str,
        transaction_data: Optional[Dict[str, Any]] = None,
        search_metadata: Optional[Dict[str, Any]] = None,
        attempts: int = 1,
        message: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build individual lookup result entry.

        Creates a standardized result dictionary for a single transaction lookup
        with consistent structure and metadata.

        Args:
            transaction_id: Transaction ID that was searched
            found: Whether transaction was found
            source: "session" or "api" - where transaction was found
            transaction_data: Complete transaction data when found
            search_metadata: Search statistics and details
            attempts: Number of retry attempts made
            message: Error message when not found

        Returns:
            Dict with result entry following proven pattern
        """
        # Extract base structure from lines 2039-2042
        result = {
            "transaction_id": transaction_id,
            "found": found,
            "source": source,
            "attempts": attempts,
        }

        # Extract conditional fields from transaction lookup pattern
        if found and transaction_data:
            result["transaction_data"] = transaction_data

        if search_metadata:
            result["search_metadata"] = search_metadata

        # Extract error message pattern from lines 2048-2050
        if not found and message:
            result["message"] = message

        return result

    def _build_lookup_response(
        self, results: List[Dict[str, Any]], configuration: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build unified lookup response.

        Creates a comprehensive response with summary statistics and detailed
        results for all requested transactions.

        Args:
            results: List of result dictionaries for each transaction
            configuration: Request parameters used

        Returns:
            Dict with unified response format combining both tools' strengths
        """
        # Extract summary calculation pattern from transaction lookup logic
        total_requested = len(results)
        found_count = sum(1 for r in results if r.get("found", False))
        missing_count = total_requested - found_count

        # Calculate source breakdown (new unified feature)
        session_count = sum(1 for r in results if r.get("source") == "session" and r.get("found"))
        api_count = sum(1 for r in results if r.get("source") == "api" and r.get("found"))

        # Extract proven response structure from transaction lookup pattern
        return {
            "results": results,
            "summary": {
                "total_requested": total_requested,
                "found_count": found_count,
                "missing_count": missing_count,
                "sources": {"session": session_count, "api": api_count},
            },
            "configuration": configuration,
        }

    def _normalize_return_data_parameter(self, arguments: Dict[str, Any]) -> str:
        """Normalize `return_transaction_data`; see `_normalize_return_data_level`."""
        return _normalize_return_data_level(arguments)

    def _extract_lookup_parameters(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Extract and validate lookup_transactions parameters.

        Every setting has an upper bound (the `_LOOKUP_*` constants). A value the
        caller sent outside a bound is clamped and a sentence naming the change
        goes into `adjustments`, which the answer repeats.

        Sending any of `max_retries`, `retry_interval` or `wait_seconds` turns
        polling on. `wait_seconds` is the wait budget (the most seconds of
        pauses between rounds); sent alone it also sets the number of rounds
        that fit in it. Without it the budget is the pauses `max_retries`
        rounds take.
        """
        transaction_ids = self._validate_lookup_parameters(arguments.get("transaction_ids"))

        adjustments: List[str] = []
        sent_rounds = _lookup_int_setting(arguments, "max_retries")
        sent_interval = _lookup_int_setting(arguments, "retry_interval")
        sent_page_size = _lookup_int_setting(arguments, "page_size")
        sent_wait = _lookup_int_setting(arguments, "wait_seconds")

        retry_interval = (
            _LOOKUP_DEFAULT_RETRY_INTERVAL
            if sent_interval is None
            else _clamp_lookup_setting(
                "retry_interval", sent_interval, 0, _LOOKUP_MAX_RETRY_INTERVAL, adjustments
            )
        )
        wait_seconds: Optional[int] = None
        if sent_wait is not None:
            wait_seconds = _clamp_lookup_setting(
                "wait_seconds", sent_wait, 0, _LOOKUP_MAX_WAIT_SECONDS, adjustments
            )
        if sent_rounds is not None:
            max_retries = _clamp_lookup_setting(
                "max_retries", sent_rounds, 1, _LOOKUP_MAX_ROUNDS, adjustments
            )
        elif wait_seconds is not None:
            # One search, then one more after each pause that fits in the wait.
            needed_rounds = 1 + wait_seconds // max(retry_interval, 1)
            max_retries = min(needed_rounds, _LOOKUP_MAX_ROUNDS)
            if needed_rounds > _LOOKUP_MAX_ROUNDS:
                adjustments.append(
                    f"wait_seconds {wait_seconds} at retry_interval {retry_interval} needs "
                    f"{needed_rounds} searches, above the limit of {_LOOKUP_MAX_ROUNDS}; "
                    f"searched at most {_LOOKUP_MAX_ROUNDS} times, waiting at most "
                    f"{(_LOOKUP_MAX_ROUNDS - 1) * retry_interval}s"
                )
        else:
            max_retries = _LOOKUP_DEFAULT_ROUNDS
        # Without wait_seconds the wait is the pauses max_retries rounds take:
        # (3 - 1) x 15 = 30 s with the defaults.
        wait_budget = (
            wait_seconds
            if wait_seconds is not None
            else min((max_retries - 1) * retry_interval, _LOOKUP_MAX_WAIT_SECONDS)
        )
        page_size = (
            _LOOKUP_DEFAULT_PAGE_SIZE
            if sent_page_size is None
            else _clamp_lookup_setting(
                "page_size", sent_page_size, 1, _LOOKUP_MAX_PAGE_SIZE, adjustments
            )
        )
        search_page_range = _lookup_page_range(arguments, adjustments)

        return {
            "transaction_ids": transaction_ids,
            "check_session_first": True,  # Always check session first as internal optimization
            # The polling wait, whether sent or derived. It and max_retries
            # only apply when retry_on_empty is on; a plain lookup searches
            # once without waiting (the echo's `polling` says which)
            "wait_seconds": wait_budget,
            "max_retries": max_retries,
            "retry_interval": retry_interval,
            # Polling for a not-yet-visible transaction (the post-submit
            # verification flow) is opt-in via the explicit retry knobs; a
            # plain lookup of a missing id must return promptly.
            "retry_on_empty": any(
                sent is not None for sent in (sent_rounds, sent_interval, sent_wait)
            ),
            "search_page_range": search_page_range,
            "page_size": page_size,
            "early_termination": arguments.get("early_termination", True),
            "return_transaction_data": self._normalize_return_data_parameter(arguments),
            "filters": _extract_completions_filters(arguments),
            "adjustments": adjustments,
        }

    def _build_configuration_object(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Build configuration object for response transparency."""
        return {
            "wait_seconds": params["wait_seconds"],
            "max_retries": params["max_retries"],
            "retry_interval": params["retry_interval"],
            "search_page_range": params["search_page_range"],
            "page_size": params["page_size"],
            "early_termination": params["early_termination"],
            # False for a plain lookup: one search, no wait, whatever
            # wait_seconds and max_retries say
            "polling": params.get("retry_on_empty", False),
            "adjustments": params.get("adjustments", []),
        }



    async def _process_session_results(
        self, transaction_ids: List[str], scope: TenantScope
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Process session store results and return formatted entries.

        Always checks session store first as internal optimization.
        """
        results = []

        # Always check session store first (internal optimization)
        found_in_session, remaining_ids = self._check_session_store(transaction_ids, scope)

        # Process session store results
        for tid, transaction_data in found_in_session.items():
            result_entry = self._build_result_entry(
                transaction_id=tid,
                found=True,
                source="session",
                transaction_data=transaction_data,
                attempts=1,
            )
            results.append(result_entry)

        return results, remaining_ids

    def _build_api_result_entry(
        self,
        tid: str,
        success: bool,
        transaction_data: Any,
        search_metadata: Dict[str, Any],
        attempts: int,
    ) -> Dict[str, Any]:
        """Build result entry for API search results."""
        if success and transaction_data:
            return self._build_result_entry(
                transaction_id=tid,
                found=True,
                source="api",
                transaction_data=transaction_data,
                search_metadata=search_metadata,
                attempts=attempts,
            )
        else:
            # Build not found entry with helpful message
            message = f"Transaction {tid} not found"
            if search_metadata and "transactions_examined" in search_metadata:
                message = f"Transaction {tid} not found in {search_metadata['transactions_examined']:,} transactions across {search_metadata.get('pages_searched', 0)} pages"

            return self._build_result_entry(
                transaction_id=tid,
                found=False,
                source="api",
                search_metadata=search_metadata,
                attempts=attempts,
                message=message,
            )

    async def _pause(self, seconds: int) -> None:
        """Wait between lookup rounds."""
        await asyncio.sleep(seconds)

    async def _search_lookup_id(
        self,
        client: ReveniumClient,
        tid: str,
        params: Dict[str, Any],
        semaphore: asyncio.Semaphore,
    ) -> Dict[str, Any]:
        """Search one id for a lookup round; never raises, so one id cannot sink gather.

        The outcome's `kind` is "found", "empty" (a completed search that did
        not find the id), "failed" (the search did not complete; see
        `TransactionSearchFailed`) or "raise" (an auth failure or other
        ToolError, re-raised unchanged after the round).
        """
        async with semaphore:
            try:
                data, metadata = await self._search_transaction_pages(
                    client,
                    tid,
                    params["search_page_range"],
                    params["page_size"],
                    params["early_termination"],
                    filters=params.get("filters"),
                )
            except (ToolError, PermissionError, AuthenticationError) as e:
                return {"kind": "raise", "error": e}
            except TransactionSearchFailed as e:
                return {"kind": "failed", "error": e}
            except Exception as e:
                return {
                    "kind": "failed",
                    "error": TransactionSearchFailed(
                        tid, page=None, pages_searched=0, cause=e, platform_failed=False
                    ),
                }
        if data:
            return {"kind": "found", "data": data, "metadata": metadata or {}}
        return {"kind": "empty", "metadata": metadata or {}}

    async def _process_api_results(
        self, client: ReveniumClient, remaining_ids: List[str], params: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Search the platform for the ids the session store did not hold.

        Searches in rounds: every pending id once per round (concurrently, at
        most `_LOOKUP_SEARCH_CONCURRENCY` at a time), then one pause of
        `retry_interval` before the next round. Polling stops when nothing is
        pending, when polling is off (a plain lookup searches once), when an id
        failed this round, after `max_retries` rounds, or when the next pause
        would take the call past its wait budget. The budget counts pauses only.
        Results come back in request order.
        """
        if not remaining_ids:
            return []

        rounds = params.get("max_retries", 1) if params.get("retry_on_empty", False) else 1
        retry_interval = params.get("retry_interval", 0)
        wait_budget = params.get("wait_seconds", (rounds - 1) * retry_interval)
        semaphore = asyncio.Semaphore(_LOOKUP_SEARCH_CONCURRENCY)

        outcomes: Dict[str, Dict[str, Any]] = {}
        attempts = dict.fromkeys(remaining_ids, 0)
        pending = list(remaining_ids)
        slept = 0
        stopped_by_budget = False
        stopped_by_failure = False

        for round_number in range(1, rounds + 1):
            logger.info(
                f"🔍 Lookup round {round_number}/{rounds}: searching {len(pending)} transaction(s)"
            )
            round_outcomes = await asyncio.gather(
                *(self._search_lookup_id(client, tid, params, semaphore) for tid in pending)
            )
            for tid, outcome in zip(pending, round_outcomes):
                attempts[tid] += 1
                outcomes[tid] = outcome
            searched_this_round = pending
            pending = [tid for tid in pending if outcomes[tid]["kind"] == "empty"]

            if not pending or round_number == rounds:
                break
            if any(outcomes[tid]["kind"] in ("failed", "raise") for tid in searched_this_round):
                # The call answers with an error either way; the ids still
                # pending are reported as unfinished, not as missing.
                stopped_by_failure = True
                break
            if slept + retry_interval > wait_budget:
                stopped_by_budget = True
                break
            logger.info(
                f"⏳ {len(pending)} transaction(s) not visible yet, searching again in {retry_interval}s"
            )
            await self._pause(retry_interval)
            slept += retry_interval

        for tid in remaining_ids:
            if outcomes[tid]["kind"] == "raise":
                raise outcomes[tid]["error"]

        results: List[Dict[str, Any]] = []
        for tid in remaining_ids:
            outcome = outcomes[tid]
            if outcome["kind"] == "failed":
                failure: TransactionSearchFailed = outcome["error"]
                entry = self._build_result_entry(
                    transaction_id=tid,
                    found=False,
                    source="api",
                    attempts=attempts[tid],
                    message=f"Transaction {tid} lookup failed: {failure}",
                )
                entry["search_failure"] = {
                    "cause": str(failure),
                    "page": failure.page,
                    "pages_searched": failure.pages_searched,
                    "platform_failed": failure.platform_failed,
                }
            else:
                entry = self._build_api_result_entry(
                    tid,
                    outcome["kind"] == "found",
                    outcome.get("data"),
                    outcome["metadata"],
                    attempts[tid],
                )
                if stopped_by_budget and outcome["kind"] == "empty":
                    entry["message"] += f"; stopped polling after {slept}s, the wait budget"
                if stopped_by_failure and outcome["kind"] == "empty":
                    entry["polling_unfinished"] = True
                    entry["message"] += (
                        f"; polling stopped after {attempts[tid]} of {rounds} searches "
                        "because another id's search failed"
                    )
            results.append(entry)

        return results

    async def lookup_transactions(
        self,
        client: ReveniumClient,
        arguments: Dict[str, Any],
        scope: TenantScope,
    ) -> Dict[str, Any]:
        """Unified transaction lookup with automatic optimization.

        Efficiently finds transactions using internal session cache and comprehensive API search.
        """
        # Extract and validate parameters
        params = self._extract_lookup_parameters(arguments)

        # Build configuration for response transparency
        configuration = self._build_configuration_object(params)

        # Phase 1: Process session store results (always check session first)
        session_results, remaining_ids = await self._process_session_results(
            params["transaction_ids"], scope
        )

        # Phase 2: Process API search results
        api_results = await self._process_api_results(client, remaining_ids, params)

        # Combine all results
        all_results = session_results + api_results

        # A search the platform did not answer is not a "not found"
        if any(r.get("search_failure") for r in all_results):
            raise self._lookup_failure_error(all_results)

        # Build final unified response using extracted response builder
        return self._build_lookup_response(all_results, configuration)

    def _lookup_failure_error(self, results: List[Dict[str, Any]]) -> ToolError:
        """The error a lookup answers with when the platform failed for some ids.

        Names each failed id with its cause (and how far its search got), then
        what the lookup could still establish for the other ids.
        """
        failed = [r for r in results if r.get("search_failure")]
        found = [r["transaction_id"] for r in results if r.get("found")]
        missing = [r for r in results if not r.get("found") and not r.get("search_failure")]
        not_found = [r["transaction_id"] for r in missing if not r.get("polling_unfinished")]
        unfinished = [r["transaction_id"] for r in missing if r.get("polling_unfinished")]
        platform_failed = all(r["search_failure"]["platform_failed"] for r in failed)
        lines = [
            f"Transaction lookup failed for {len(failed)} of {len(results)}: "
            + ("the platform did not answer." if platform_failed else "the search did not complete.")
        ]
        for r in failed:
            failure = r["search_failure"]
            line = f"- {r['transaction_id']}: {failure['cause']}"
            if not failure["platform_failed"]:
                line += " (the platform answered, but the lookup could not read the answer)"
            if failure["pages_searched"] > 0:
                line += (
                    f" (incomplete: {failure['pages_searched']} page(s) searched "
                    f"before page {failure['page']} failed)"
                )
            lines.append(line)
        lines.append(f"Found: {', '.join(found) or 'none'}")
        lines.append(f"Not found: {', '.join(not_found) or 'none'}")
        if unfinished:
            lines.append(
                "Not found yet, polling stopped early by the failure: " + ", ".join(unfinished)
            )
        return ToolError(
            message="\n".join(lines),
            error_code=ErrorCodes.API_ERROR,
            field="transaction_ids",
            value=[r["transaction_id"] for r in failed],
            suggestions=[
                "Retry the lookup for the failed ids and any not found yet; the platform may have been briefly unavailable",
                "A 403 means this API key cannot read the team's completions; check the key's team and permissions",
            ],
        )

    async def _search_transaction_pages(
        self,
        client: ReveniumClient,
        transaction_id: str,
        search_page_range: Union[int, Tuple[int, int]] = _LOOKUP_DEFAULT_PAGES,
        page_size: int = _LOOKUP_DEFAULT_PAGE_SIZE,
        early_termination: bool = True,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """Search across multiple pages for a specific transaction with comprehensive auto-pagination.

        This method implements efficient transaction search with maximum API efficiency,
        searching at most `_LOOKUP_MAX_PAGES` pages of up to `_LOOKUP_MAX_PAGE_SIZE` transactions per API call. Every request
        carries transactionId, so the platform filters by id server-side.
        When filters are provided (especially startDate/endDate or transactionId), the API
        narrows results server-side, dramatically reducing pages needed.

        Args:
            client: Revenium API client
            transaction_id: Transaction ID to search for
            search_page_range: Pages to search - int for 0 to N-1, tuple for (start, end) range
            page_size: Transactions per API call (default: `_LOOKUP_DEFAULT_PAGE_SIZE`, the platform's page cap)
            early_termination: Stop searching when transaction is found (default: True)
            filters: Optional dict of camelCase API filter params (e.g. startDate, provider).
                     Passing transactionId here enables direct API lookup instead of page scanning.

        Returns:
            Tuple of (transaction_data, search_metadata) where:
            - transaction_data: Dict with transaction info if found, None if not found
            - search_metadata: Dict with search statistics and results

        Raises:
            TransactionSearchFailed: A page the platform did not answer. An empty
                page ends the search as not found; a failed one is not an answer.
            ToolError / PermissionError / AuthenticationError: Auth failures,
                unchanged.
        """
        endpoint = get_endpoint_path("completions")

        # Short-circuit: if transactionId or traceId is in filters, the API can
        # resolve the lookup directly — no need to scan multiple pages.
        if filters and ("transactionId" in filters or "traceId" in filters):
            search_page_range = 1  # only page 0

        # Parse search range
        if isinstance(search_page_range, int):
            start_page, end_page = 0, search_page_range - 1
        else:
            start_page, end_page = search_page_range

        total_pages_searched = 0
        total_transactions_examined = 0
        transaction_found = None

        logger.info(f"🔍 Starting comprehensive transaction search for {transaction_id}")
        logger.info(
            f"📊 Search scope: pages {start_page}-{end_page} ({end_page - start_page + 1} pages), {page_size} transactions per page"
        )
        logger.info(
            f"🎯 Maximum search capacity: {(end_page - start_page + 1) * page_size:,} transactions"
        )

        for page in range(start_page, end_page + 1):
            page_answered = False
            try:
                params = {
                    "teamId": client.team_id,
                    "page": page,
                    "size": page_size,
                    "sort": "timestamp,desc",
                }
                # Apply any caller-supplied filters (date range, provider, model, etc.)
                if filters:
                    params.update(filters)
                # Always scope to the specific transaction — lets the API do the filtering
                # instead of scanning every record on the page.
                params["transactionId"] = transaction_id

                logger.debug(f"🔍 Searching page {page} (size: {page_size})")
                response = await client.get(endpoint, params=params)
                page_answered = True
                if not isinstance(response, dict):
                    response = {}

                # Handle both possible response structures
                transactions_list: List[Any] = []
                if (
                    "_embedded" in response
                    and "aICompletionMetricResourceList" in response["_embedded"]
                ):
                    transactions_list = response["_embedded"]["aICompletionMetricResourceList"]
                elif "content" in response:
                    transactions_list = response["content"]

                # If no transactions on this page, we've reached the end
                if not transactions_list:
                    logger.info(f"📄 Reached end of data at page {page}")
                    break

                page_transaction_count = len(transactions_list)
                total_transactions_examined += page_transaction_count
                total_pages_searched += 1

                # Search for the target transaction in this page with universal ID format support
                for transaction in transactions_list:
                    stored_transaction_id = transaction.get("transactionId")
                    if self._transaction_ids_match(stored_transaction_id, transaction_id):
                        transaction_found = transaction
                        logger.info(
                            f"✅ Transaction {transaction_id} found on page {page} (stored as: {stored_transaction_id})"
                        )

                        if early_termination:
                            logger.info("🎯 Early termination enabled - stopping search")
                            break

                # If found and early termination enabled, stop searching
                if transaction_found and early_termination:
                    break

                # Log progress for longer searches
                if page % 10 == 0 and page > 0:
                    logger.info(
                        f"📊 Search progress: {total_pages_searched} pages, {total_transactions_examined:,} transactions examined"
                    )

                # Check if we've reached the last page according to API
                page_info = response.get("page", {})
                if page >= page_info.get("totalPages", 1) - 1:
                    logger.info(
                        f"📄 Reached API's last page ({page_info.get('totalPages', 1)} total pages)"
                    )
                    break

            except (ToolError, PermissionError, AuthenticationError):
                raise
            except Exception as e:
                logger.warning(f"❌ Failed to search page {page}: {e}")
                raise TransactionSearchFailed(
                    transaction_id=transaction_id,
                    page=page,
                    pages_searched=total_pages_searched,
                    cause=e,
                    platform_failed=not page_answered,
                ) from e

        # Compile search metadata
        search_metadata = {
            "pages_searched": total_pages_searched,
            "transactions_examined": total_transactions_examined,
            "search_range": f"pages {start_page}-{end_page}",
            "page_size": page_size,
            "early_termination": early_termination,
            "found": transaction_found is not None,
        }

        logger.info(
            f"🏁 Search complete: {total_pages_searched} pages, {total_transactions_examined:,} transactions examined"
        )

        return transaction_found, search_metadata


class MeteringValidator:
    """Internal manager for metering validation."""

    def __init__(self, transaction_manager: Any = None) -> None:
        """Initialize metering validator.

        Args:
            transaction_manager: Shared transaction manager instance for consistent validation
        """
        self.transaction_manager = transaction_manager

    async def validate_transaction(
        self, arguments: Dict[str, Any], *, ctx: Optional["TenantContext"] = None
    ) -> Dict[str, Any]:
        if not self.transaction_manager:
            self.transaction_manager = MeteringTransactionManager()

        try:
            validation_result = await self.transaction_manager._validate_transaction_inputs_async(
                arguments, ctx=ctx
            )

            if validation_result["valid"]:
                return {
                    "valid": True,
                    "errors": [],
                    "warnings": [],
                    "message": submission_text(
                        "All transaction data is valid and ready for submission.",
                        f"All transaction data is valid. {SEND_USAGE_INSTEAD}",
                    ),
                }
            else:
                return {
                    "valid": False,
                    "errors": [validation_result["message"]],
                    "warnings": [],
                    "message": validation_result["message"],
                }
        except Exception as e:
            logger.error(f"Error in transaction validation: {e}")
            return {
                "valid": False,
                "errors": [str(e)],
                "warnings": [],
                "message": f"Validation error: {str(e)}",
            }


# The write has already succeeded, so the advisory must not hold its
# confirmation behind the client's full timeout and retries. Exact-match catalog
# searches measured 0.15-0.47 s on dev (2026-10-28); 3 s is several times that.
_LIVE_SUBMIT_CATALOG_TIMEOUT_SECONDS = 3.0

_UNPRICED_SUBMIT_NOTE = (
    "\n\n**Stored Unpriced**: the platform accepted this transaction but stored "
    "it with a total cost of $0.00. Every transaction for this model/provider "
    "pair is stored at $0 until the pair is priced in the AI model catalog."
)


def _submitted_transaction_text(result: Dict[str, Any], unpriced_warning: str) -> str:
    """Render a live submit's answer, flagging a pair the catalog cannot price."""
    text = (
        "✅ **Transaction Submitted Successfully**\n\n"
        f"**Transaction ID:** `{result['transaction_id']}`\n"
        f"**Model:** {result['model']}\n"
        f"**Provider:** {result['provider']}\n"
        f"**Tokens:** {result['tokens']}\n"
        f"**Duration:** {result['duration_ms']}ms\n\n"
        f"**Status:** {result['status']}"
    )
    if unpriced_warning:
        text += unpriced_warning + _UNPRICED_SUBMIT_NOTE
    return text


def _submission_capability() -> ToolCapability:
    return ToolCapability(
        name="AI Transaction Submission",
        description="Submit AI transaction data to Revenium metering API",
        parameters={
            "model": "str (required) - AI model used",
            "provider": "str (required) - AI provider",
            "input_tokens": "int (required) - Input token count; includes the cache read for OpenAI, Azure OpenAI, xAI, Groq and Gemini models, excludes it for Anthropic",
            "output_tokens": "int (required) - Output token count",
            "duration_ms": "int (required) - Request duration",
        },
        examples=[
            "submit_ai_transaction(model='<model>', provider='<provider>', input_tokens=1500, output_tokens=800, duration_ms=2500)",
            "submit_ai_transaction(model='<model>', provider='<provider>', input_tokens=3000, output_tokens=1200, duration_ms=5000, organization_name='acme-corp')",
        ],
    )


_VALIDATE_EXAMPLE = 'validate(model="<model>", provider="<provider>", input_tokens=3000, output_tokens=1200, duration_ms=5000)'

_SUBMIT_QUICK_START = f"""### **Submit AI Usage**
```bash
submit_ai_transaction(model="<model>", provider="<provider>", input_tokens=1500, output_tokens=800, duration_ms=2500)
{_VALIDATE_EXAMPLE}
```"""

_CHECK_QUICK_START = f"""### **Check AI Usage**
{SUBMISSION_UNAVAILABLE_NOTE}
```bash
{_VALIDATE_EXAMPLE}
```"""


def _usage_quick_start() -> str:
    return submission_text(_SUBMIT_QUICK_START, _CHECK_QUICK_START)


def _first_next_step() -> str:
    return submission_text(
        "1. Use `submit_ai_transaction(...)` to track AI usage\n",
        "1. Send AI usage from a Revenium SDK or middleware set up with a metering API key\n",
    )


def _validate_before_sending_hint() -> str:
    return submission_text(
        "• Check field compatibility with validate() before submit_ai_transaction()",
        "• Check field compatibility with validate() before sending usage from a Revenium SDK or middleware",
    )


_EXPLICIT_TIMESTAMPS_PAYLOAD = (
    '  "model": "claude-3-sonnet-20240229",\n'
    '  "provider": "ANTHROPIC",\n'
    '  "input_tokens": 2000,\n'
    '  "output_tokens": 1200,\n'
    '  "duration_ms": 3500,\n'
    '  "request_time": "2025-03-02T15:30:45.123Z",\n'
    '  "response_time": "2025-03-02T15:30:48.623Z",\n'
    '  "completion_start_time": "2025-03-02T15:30:45.623Z",\n'
    '  "time_to_first_token": 500\n'
)

_SUBMISSION_TIMESTAMP_GUIDE = (
    "**TIMESTAMP FIELD GUIDANCE**\n\n"
    "I detected you're asking about timestamp handling in AI metering transactions!\n\n"
    "## **Two Usage Patterns**\n\n"
    "### **Auto-Population (Recommended)**\n"
    "**When to use**: Real-time AI usage tracking, most common scenarios\n"
    "**How**: Don't provide any timestamp fields - system auto-generates them\n"
    "```json\n"
    "{\n"
    '  "action": "submit_ai_transaction",\n'
    '  "model": "gpt-4",\n'
    '  "provider": "OPENAI",\n'
    '  "input_tokens": 1500,\n'
    '  "output_tokens": 800,\n'
    '  "duration_ms": 2500\n'
    "  // All timestamps auto-generated with current UTC time\n"
    "}\n"
    "```\n\n"
    "### **Explicit Control (External Integration)**\n"
    "**When to use**: External system integration, historical data import, testing\n"
    "**How**: Provide timestamp fields in ISO UTC format\n"
    "```json\n"
    "{\n"
    '  "action": "submit_ai_transaction",\n'
    f"{_EXPLICIT_TIMESTAMPS_PAYLOAD}"
    "}\n"
    "```\n\n"
    "## **Available Timestamp Fields**\n"
    "- `request_time` - When AI request was made (auto-populated if not provided)\n"
    "- `response_time` - When AI response was generated (auto-populated if not provided)\n"
    "- `completion_start_time` - Streaming start time (auto-populated if not provided)\n"
    "- `time_to_first_token` - Time to first token in ms (auto-calculated if not provided)\n\n"
    "## **⚠️ Format Requirements**\n"
    "- **Format**: ISO UTC with milliseconds\n"
    '- **Example**: `"2025-03-02T15:30:45.123Z"`\n'
    "- **Must end with 'Z'** for UTC timezone\n"
    "- **Invalid formats** automatically fall back to auto-generation\n\n"
    "## **Smart Validation**\n"
    "- System validates provided timestamps\n"
    "- Invalid formats trigger auto-population fallback\n"
    "- Mix explicit and auto-populated fields as needed\n"
    "- Logs show which timestamps were provided vs auto-generated\n\n"
    "**Use `get_examples()` to see complete timestamp usage patterns!**"
)


def _payload_check_timestamp_guide() -> str:
    validate = tool_call("manage_metering", "validate")
    return (
        "**TIMESTAMP FIELD GUIDANCE**\n\n"
        "I detected you're asking about timestamp handling in AI metering transactions!\n\n"
        "## **Two Usage Patterns**\n\n"
        f"Both examples are payload checks: validate records nothing. {SEND_USAGE_INSTEAD}\n\n"
        "### **Timestamps Left Out**\n"
        "**Checks a payload for**: Real-time AI usage tracking, most common scenarios\n"
        "**How**: Leave out every timestamp field - validate checks the rest of the payload "
        "and generates no timestamps\n"
        "```json\n"
        "{\n"
        '  "action": "validate",\n'
        '  "model": "gpt-4",\n'
        '  "provider": "OPENAI",\n'
        '  "input_tokens": 1500,\n'
        '  "output_tokens": 800,\n'
        '  "duration_ms": 2500\n'
        "}\n"
        "```\n\n"
        "### **Explicit Control (External Integration)**\n"
        "**Checks a payload for**: External system integration, historical data import, testing\n"
        "**How**: Provide timestamp fields in ISO UTC format\n"
        "```json\n"
        "{\n"
        '  "action": "validate",\n'
        f"{_EXPLICIT_TIMESTAMPS_PAYLOAD}"
        "}\n"
        "```\n\n"
        "## **Available Timestamp Fields**\n"
        "- `request_time` - When AI request was made\n"
        "- `response_time` - When AI response was generated\n"
        "- `completion_start_time` - Streaming start time\n"
        "- `time_to_first_token` - Time to first token in ms\n\n"
        "## **⚠️ Format Requirements**\n"
        "- **Format**: ISO UTC with milliseconds\n"
        '- **Example**: `"2025-03-02T15:30:45.123Z"`\n'
        "- **Must end with 'Z'** for UTC timezone\n"
        "- **Invalid formats** are reported as validation errors\n\n"
        "## **What validate Checks**\n"
        "- Each timestamp field you provide must be an ISO UTC string ending in 'Z'\n"
        "- `time_to_first_token`, when provided, must be a whole number of milliseconds "
        "from 0 to 60,000\n"
        "- A timestamp field you leave out is neither checked nor filled in\n\n"
        f"**Check your own payload, timestamp fields included, with `{validate}` before you "
        "send it from a Revenium SDK or middleware.**"
    )


def _timestamp_guide() -> str:
    return submission_text(_SUBMISSION_TIMESTAMP_GUIDE, _payload_check_timestamp_guide())


def _session_only_status_note(transaction_id: str) -> str:
    lookup = tool_call("manage_metering", "lookup_transactions", transaction_ids=[transaction_id])
    return (
        "get_transaction_status reads only the transactions this server submitted, and with "
        f"your Revenium sign-in this server submits none; {lookup} finds a transaction sent "
        "from a Revenium SDK or middleware."
    )


def _examples_without_submission() -> str:
    validate = tool_call("manage_metering", "validate")
    integration_code = tool_call("manage_metering", "get_examples", example_type="integration_code")
    return (
        "# **AI Metering Examples**\n\n"
        f"{SUBMISSION_UNAVAILABLE_NOTE}\n\n"
        f"- Check a transaction payload without sending it: `{validate}` with the "
        "model, provider, input_tokens, output_tokens and duration_ms fields.\n"
        f"- Code that sends usage with a metering API key: `{integration_code}`."
    )


_TOOL_DESCRIPTION_WITHOUT_SUBMISSION = (
    "Look up AI transactions metered by Revenium and check a transaction payload with validate. "
    "Receive guidance for writing new integrations to Revenium's AI metering API using python and typescript. "
    "Key actions: lookup_transactions (requires transaction IDs), lookup_recent_transactions (browse without IDs), "
    "get_integration_guide, list_ai_models, validate. Supports Python and JavaScript integration examples. "
    f"{SUBMISSION_UNAVAILABLE_NOTE} Use get_capabilities() for full guidance."
)


class MeteringManagement(ToolBase):
    """Consolidated AI metering management tool with comprehensive capabilities."""

    tool_name = "manage_metering"
    tool_description = (
        "Submit AI transaction metering metadata and lookup existing AI transactions metered by Revenium. "
        "Receive guidance for writing new integrations to Revenium's AI metering API using python and typescript. "
        "Key actions: submit_ai_transaction, lookup_transactions (requires transaction IDs), lookup_recent_transactions (browse without IDs), "
        "get_integration_guide, list_ai_models, validate. Supports Python and JavaScript integration examples. "
        "Use get_capabilities() for full guidance."
    )
    business_category = "Metering and Analytics Tools"
    tool_type = ToolType.UTILITY
    tool_version = "2.0.0"

    def _published_tool_description(self) -> str:
        return submission_text(self.tool_description, _TOOL_DESCRIPTION_WITHOUT_SUBMISSION)

    async def _get_quick_start_guide(self) -> List[str]:
        if not await self._get_actions_of_called_tool():
            return [nothing_runs_sentence(self.public_tool_name)]
        return await super()._get_quick_start_guide()

    def __init__(self, ucm_helper: Any = None) -> None:
        """Initialize metering management tool.

        Args:
            ucm_helper: UCM integration helper for capability management
        """
        super().__init__(ucm_helper)
        self.formatter = UnifiedResponseFormatter("manage_metering")
        self.transaction_manager = MeteringTransactionManager()
        self.validator = MeteringValidator(self.transaction_manager)  # Share transaction manager

    def _normalize_return_data_parameter(self, arguments: Dict[str, Any]) -> str:
        """Normalize `return_transaction_data`; see `_normalize_return_data_level`."""
        return _normalize_return_data_level(arguments)

    async def handle_action(
        self,
        action: str,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle metering management actions with response caching."""
        refuse_metering_write_without_metering_key(self.tool_name, action)
        scope = tenant_scope(ctx)
        try:
            # Clear request-scoped caches for fresh request
            response_cache.clear_request_cache()
            self.transaction_manager.clear_request_cache()

            client = await self.get_client(ctx=ctx)

            # Provider validation derives from the platform's AI-model catalog.
            # Resolve it here, with this request's client, so the validators
            # deeper in the call chain stay synchronous and need no client
            # plumbed through them.
            if action in _PROVIDER_VALIDATING_ACTIONS:
                await _prime_provider_validation(client, arguments.get("provider"))

            # Route to appropriate handler
            if action == "submit_ai_transaction":
                # The deprecated-alias and transaction-id checks run before the
                # dry_run split so both branches return the same verdict on
                # them.
                self.transaction_manager.reject_what_submit_refuses(arguments)

                # Handle dry_run mode for transaction submission
                dry_run = arguments.get("dry_run", False)
                if dry_run:
                    # Validate transaction data without submitting
                    validation_result = await self.validator.validate_transaction(arguments, ctx=ctx)
                    if validation_result["valid"]:
                        # Same catalog check the validate action runs, on the
                        # same payload: a dry run that answers "ready to submit"
                        # for a model or pairing validate calls incomplete would
                        # be the divergence this branch exists to prevent.
                        model_warning = await self._catalog_advisory(client, arguments)

                        # Build comprehensive dry-run output including optional fields
                        dry_run_text = "🧪 **DRY RUN MODE - Transaction Validation**\n\n"
                        if model_warning:
                            dry_run_text += (
                                "**Validation Incomplete**: every field is well formed, "
                                "but the transaction is not ready to submit\n\n"
                            )
                        else:
                            dry_run_text += (
                                "✅ **Validation Successful**: Transaction data is valid and ready for submission\n\n"
                            )
                        dry_run_text += "**Would Submit:**\n"
                        dry_run_text += f"- **Model:** {arguments.get('model', 'N/A')}\n"
                        dry_run_text += f"- **Provider:** {arguments.get('provider', 'N/A')}\n"
                        dry_run_text += (
                            f"- **Input Tokens:** {arguments.get('input_tokens', 'N/A')}\n"
                        )
                        dry_run_text += (
                            f"- **Output Tokens:** {arguments.get('output_tokens', 'N/A')}\n"
                        )
                        dry_run_text += f"- **Duration:** {arguments.get('duration_ms', 'N/A')}ms\n"

                        # Add optional fields if provided
                        optional_fields_display = [
                            ("subscription_id", "Subscription ID"),
                            ("response_quality_score", "Response Quality Score"),
                            ("organization_name", "Organization Name"),
                            ("product_name", "Product Name"),
                            ("task_type", "Task Type"),
                            ("agent", "Agent"),
                            ("trace_id", "Trace ID"),
                            ("error_reason", "Error Reason"),
                            ("ticket_id", "Ticket ID"),
                            ("skill_name", "Skill Name"),
                            ("skill_source", "Skill Source"),
                            ("skill_kind", "Skill Kind"),
                            ("skill_plugin_name", "Skill Plugin Name"),
                            ("skill_marketplace_name", "Skill Marketplace Name"),
                            ("skill_invocation_trigger", "Skill Invocation Trigger"),
                            ("effort", "Effort"),
                            ("model_host", "Model Host"),
                            ("subscriber_email_source", "Subscriber Email Source"),
                            ("entrypoint", "Entrypoint"),
                            ("reasoning_tokens", "Reasoning Tokens"),
                            ("cache_creation_tokens", "Cache Creation Tokens"),
                            ("cache_read_tokens", "Cache Read Tokens"),
                            *(
                                (argument, label)
                                for argument, _, label in _PROMPT_CONTEXT_FIELDS
                            ),
                        ]

                        for field_key, field_label in optional_fields_display:
                            if field_key in arguments and arguments[field_key] is not None:
                                dry_run_text += f"- **{field_label}:** {arguments[field_key]}\n"

                        # Add subscriber information if provided
                        if "subscriber" in arguments and arguments["subscriber"] is not None:
                            subscriber = arguments["subscriber"]
                            dry_run_text += "- **Subscriber:**\n"
                            if "id" in subscriber and subscriber["id"]:
                                dry_run_text += f"  - ID: {subscriber['id']}\n"
                            if "email" in subscriber and subscriber["email"]:
                                dry_run_text += f"  - Email: {subscriber['email']}\n"
                            if "credential" in subscriber and subscriber["credential"]:
                                credential = subscriber["credential"]
                                if "name" in credential and credential["name"]:
                                    dry_run_text += f"  - Credential Name: {credential['name']}\n"

                        if model_warning:
                            dry_run_text += model_warning + "\n"
                        dry_run_text += "\n**Dry Run:** True (no actual submission performed)"

                        return [TextContent(type="text", text=dry_run_text)]
                    else:
                        errors_text = "\n".join(
                            [f"• {error}" for error in validation_result["errors"]]
                        )
                        raise_refusal(
                            "🧪 **DRY RUN MODE - Validation Failed**\n\n"
                            f"❌ **Errors Found:**\n{errors_text}\n\n"
                            "**Dry Run:** True (fix errors before actual submission)"
                        )

                result = await self.transaction_manager.submit_transaction(
                    client, arguments, scope, ctx=ctx
                )
                catalog_warning = await self._bounded_catalog_advisory(
                    client, arguments
                )
                return [
                    TextContent(
                        type="text",
                        text=_submitted_transaction_text(result, catalog_warning),
                    )
                ]

            elif action == "get_transaction_status":
                result = await self.transaction_manager.get_transaction_status(arguments, scope)
                if result["found"]:
                    return [
                        TextContent(
                            type="text",
                            text="**Transaction Status**\n\n"
                            f"**Transaction ID:** `{result['transaction_id']}`\n"
                            "**Found:** Yes\n"
                            f"**Submitted At:** {result['submitted_at']}\n"
                            f"**Verified:** {'Yes' if result['verified'] else 'No'}\n"
                            f"**Model:** {result['model']}\n"
                            f"**Provider:** {result['provider']}",
                        )
                    ]
                else:
                    return [
                        TextContent(
                            type="text",
                            text="**Transaction Not Found**\n\n"
                            f"**Transaction ID:** `{result['transaction_id']}`\n"
                            f"**Found:** No\n\n{result['message']}",
                        )
                    ]

            elif action == "validate":
                # The same refusals the submit runs first; their ToolError
                # propagates as it does from submit, never as "Validation Failed".
                self.transaction_manager.reject_what_submit_refuses(arguments)
                result = await self.validator.validate_transaction(arguments, ctx=ctx)
                if result["valid"]:
                    # Field validation passing is not the same as the model
                    # being one the catalog can price. Saying "valid" for a
                    # model validate_model_provider() reports as not found is
                    # the disagreement callers act on, so the unknown-model case
                    # is named here instead of being hidden behind a tick.
                    model_warning = await self._catalog_advisory(client, arguments)
                    if model_warning:
                        response_text = "**Validation Incomplete**\n\n"
                        response_text += (
                            "Every field is well formed, but the transaction is not "
                            "ready to submit."
                        )
                        response_text += model_warning
                    else:
                        response_text = "✅ **Validation Successful**\n\n"
                        response_text += result["message"]
                    return [TextContent(type="text", text=response_text)]
                else:
                    return [
                        TextContent(
                            type="text", text=f"❌ **Validation Failed**\n\n{result['message']}"
                        )
                    ]
            elif action == "lookup_transactions":
                result = await self.transaction_manager.lookup_transactions(
                    client, arguments, scope
                )

                found_results = result.get("results", [])
                found_count = sum(1 for r in found_results if r.get("found"))
                session_count = sum(
                    1 for r in found_results if r.get("found") and r.get("source") == "session"
                )
                api_count = sum(
                    1 for r in found_results if r.get("found") and r.get("source") == "api"
                )
                result["summary"]["found_count"] = found_count
                result["summary"]["sources"] = {"session": session_count, "api": api_count}

                # Format unified response for display
                response_text = "**Transaction Lookup Results**\n\n"
                response_text += (
                    f"**Summary**: {result['summary']['found_count']}/{result['summary']['total_requested']} "
                    f"transactions found\n"
                )
                response_text += (
                    f"**Sources**: {result['summary']['sources']['session']} session, "
                    f"{result['summary']['sources']['api']} API\n"
                )
                response_text += _exact_id_lookup_scope_note()
                response_text += "\n"

                # Extract and normalize return_transaction_data parameter
                return_transaction_data = self._normalize_return_data_parameter(arguments)

                # Display individual results
                for i, transaction_result in enumerate(result["results"], 1):
                    response_text += (
                        f"**{i}. Transaction {transaction_result['transaction_id']}**\n"
                    )
                    if transaction_result["found"]:
                        response_text += f"✅ **Found** (source: {transaction_result['source']})\n"

                        # Show transaction data based on consolidated parameter
                        if return_transaction_data in ["summary", "full"] and "transaction_data" in transaction_result:
                            data = self._unwrap_session_transaction(
                                transaction_result["transaction_data"]
                            )

                            # Use shared method for core fields display
                            response_text += self._format_transaction_summary(
                                data,
                                include_timestamp=False,
                                include_trace_type=return_transaction_data != "full",
                            )

                            # Show additional fields only in full mode
                            if return_transaction_data == "full":
                                response_text += self._format_full_transaction_details(data)
                    else:
                        response_text += (
                            f"❌ **Not Found** (searched via {transaction_result['source']})\n"
                        )
                        if "message" in transaction_result:
                            response_text += f"- {transaction_result['message']}\n"
                    response_text += "\n"

                for adjustment in result.get("configuration", {}).get("adjustments", []):
                    response_text += f"**Adjusted**: {adjustment}\n"

                return [TextContent(type="text", text=response_text)]
            elif action == "lookup_recent_transactions":
                recent_text = await self._handle_lookup_recent_transactions(
                    client, arguments
                )
                return [TextContent(type="text", text=recent_text)]
            elif action == "analyze_recent_transactions":
                return await self._handle_analyze_recent_transactions(
                    client, arguments
                )
            elif action == "get_capabilities":
                return await self._handle_get_capabilities(ctx=ctx)
            elif action == "get_examples":
                return await self._handle_get_examples(arguments)
            elif action == "get_agent_summary":
                return await self._handle_get_agent_summary()
            elif action == "parse_natural_language":
                return await self._handle_parse_natural_language(arguments)
            # AI Models Discovery Actions
            elif action == "list_ai_models":
                return await self._handle_list_ai_models(arguments, ctx=ctx)
            elif action == "search_ai_models":
                return await self._handle_search_ai_models(arguments, ctx=ctx)
            elif action == "get_supported_providers":
                return await self._handle_get_supported_providers(arguments, ctx=ctx)
            elif action == "validate_model_provider":
                return await self._handle_validate_model_provider(arguments, ctx=ctx)
            elif action == "estimate_transaction_cost":
                return await self._handle_estimate_transaction_cost(arguments, ctx=ctx)
            # Integration Support Actions
            elif action == "get_api_endpoints":
                return await self._handle_get_api_endpoints()
            elif action == "get_authentication_details":
                return await self._handle_get_authentication_details()
            elif action == "get_response_formats":
                return await self._handle_get_response_formats()
            elif action == "get_integration_config":
                return await self._handle_get_integration_config(arguments)
            elif action == "get_rate_limits":
                return await self._handle_get_rate_limits()
            elif action == "get_integration_guide":
                return await self._handle_get_integration_guide(arguments)
            # Tiered Capability Actions (Progressive Discovery)
            elif action == "get_submission_capabilities":
                return await self._handle_get_submission_capabilities()
            elif action == "get_lookup_capabilities":
                return await self._handle_get_lookup_capabilities()
            elif action == "get_integration_capabilities":
                return await self._handle_get_integration_capabilities()
            elif action == "get_validation_capabilities":
                return await self._handle_get_validation_capabilities()
            elif action == "get_field_documentation":
                return await self._handle_get_field_documentation()
            elif action == "get_business_rules":
                return await self._handle_get_business_rules()
            else:
                # Use structured error for unknown action
                raise ToolError(
                    message=f"Unknown action '{action}' is not supported",
                    error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                    field="action",
                    value=action,
                    suggestions=[
                        "⚠️ CRITICAL: Always verify model/provider combinations using AI models tools before sending transactions",
                        "Use get_capabilities() to see all available actions and validation requirements",
                        "Check the action name for typos",
                        "Use get_examples() to see working examples",
                        "For AI metering, start with validate() to test your transaction data",
                    ],
                    examples={
                        "transaction_actions": [
                            "submit_ai_transaction",
                            "lookup_transactions",
                            "get_transaction_status",
                        ],
                        "validation_actions": ["validate", "validate_model_provider"],
                        "discovery_actions": [
                            "get_capabilities",
                            "get_examples",
                            "get_agent_summary",
                        ],
                        "ai_models_actions": [
                            "list_ai_models",
                            "search_ai_models",
                            "get_supported_providers",
                        ],
                        "cost_actions": ["estimate_transaction_cost"],
                        "example_workflow": {
                            "step_1": "search_ai_models(query='gpt')",
                            "step_2": "validate_model_provider(model='gpt-4o', provider='openai')",
                            "step_3": "submit_ai_transaction(model='gpt-4o', provider='openai', input_tokens=1500, output_tokens=800, duration_ms=2500)",
                            "step_4": "lookup_transactions(transaction_ids=['tx_abc123'])",
                        },
                    },
                )

        except Exception as e:
            logger.error(f"Error in metering management: {e}")
            # Re-raise Exception to be handled by standardized_tool_execution
            raise e

    async def _handle_lookup_recent_transactions(
        self,
        client: ReveniumClient,
        arguments: Dict[str, Any],
    ) -> str:
        page = _recent_transactions_page(arguments)
        page_size_key = next(
            (key for key in _RECENT_PAGE_SIZE_KEYS if arguments.get(key) is not None),
            "page_size",
        )
        page_size = arguments.get(page_size_key, _RECENT_DEFAULT_PAGE_SIZE)
        # Set default to "summary" for recent transactions lookup
        if "return_transaction_data" not in arguments:
            arguments = arguments.copy()
            arguments["return_transaction_data"] = "summary"
        return_transaction_data = self._normalize_return_data_parameter(arguments)

        if not isinstance(page_size, int) or not 1 <= page_size <= _LOOKUP_MAX_PAGE_SIZE:
            raise create_structured_validation_error(
                message=(
                    f"Invalid {page_size_key} parameter: {page_size}. "
                    f"Must be an integer between 1 and {_LOOKUP_MAX_PAGE_SIZE}."
                ),
                field=page_size_key,
                value=page_size,
                suggestions=[
                    "Use page_size=20 for default pagination",
                    "Use page_size=10 for smaller pages",
                    f"Maximum page_size is {_LOOKUP_MAX_PAGE_SIZE}"
                ],
                examples={
                    "default": "lookup_recent_transactions(page_size=20)",
                    "small_pages": "lookup_recent_transactions(page_size=10)",
                    "valid_range": f"1-{_LOOKUP_MAX_PAGE_SIZE}"
                }
            )

        # Extract completions API filter params from arguments
        filters = _extract_completions_filters(arguments)

        transactions, paging = await self._fetch_recent_transactions_paginated(
            client, page, page_size, filters=filters
        )

        response_text = "**Recent Transactions**\n\n"
        response_text += f"**Page**: {page} (size: {page_size})\n"
        response_text += f"**Found**: {len(transactions)} transactions\n"
        response_text += _recent_transactions_paging_lines(
            paging, len(transactions), page, page_size
        )
        response_text += _coding_assistant_scope_note(
            bool(filters.get("includeCodingAssistants")),
            transactions,
            exact_id_lookup=bool(filters and ("transactionId" in filters or "traceId" in filters)),
        )
        response_text += "\n"

        # Display transaction data based on detail level
        if not transactions:
            response_text += _empty_recent_transactions_page(paging, page, page_size)
        else:
            for i, transaction in enumerate(transactions, 1):
                response_text += f"**{i}. Transaction {transaction.get('transactionId', 'N/A')}**\n"

                if return_transaction_data in ["summary", "full"]:
                    # Use shared method for core fields display (includes timestamp for recent transactions)
                    response_text += self._format_transaction_summary(
                        transaction,
                        include_timestamp=True,
                        include_trace_type=return_transaction_data != "full",
                    )

                    if return_transaction_data == "full":
                        response_text += self._format_full_transaction_details(transaction)
                elif return_transaction_data == "no":
                    response_text += "- **Status**: Found\n"

                response_text += "\n"

        return response_text

    async def _fetch_recent_transactions_paginated(
        self,
        client: ReveniumClient,
        page: int = 0,
        page_size: int = 20,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], "PageInfo"]:
        """Fetch recent transactions with pagination support.

        Args:
            client: Revenium API client
            page: Page number (0-based)
            page_size: Number of transactions per page (max 100)
            filters: Optional camelCase API filter params (startDate, endDate, provider, etc.)

        Returns:
            The page's transactions and the platform's HAL page object
        """
        endpoint = get_endpoint_path("completions")
        params = {
            "teamId": client.team_id,
            "page": page,
            "size": page_size,
            "sort": "timestamp,desc",
        }
        if filters:
            params.update(filters)

        logger.info(f"🔍 Fetching recent transactions: page {page}, size {page_size}")
        response = await client.get(endpoint, params=params)
        if not isinstance(response, dict):
            response = {}

        # Handle both possible response structures
        transactions: List[Any] = []
        if (
            "_embedded" in response
            and "aICompletionMetricResourceList" in response["_embedded"]
        ):
            # New API structure with _embedded
            transactions = response["_embedded"]["aICompletionMetricResourceList"]
        elif "content" in response:
            # Legacy API structure with content
            transactions = response["content"]

        # Imported here: the analytics package loads the capability manager, which is
        # still initialising when the tool modules load (see common/change_history.py).
        from ..analytics.paging import PageInfo

        logger.info(f"📊 Retrieved {len(transactions)} transactions for page {page}")
        return transactions, PageInfo.from_envelope(response)

    @staticmethod
    def _unwrap_session_transaction(data: Any) -> Any:
        """Return the transaction fields, unwrapping a session-store entry.

        A transaction found in `MeteringTransactionManager.transaction_store` -
        the just-submitted case, before the platform has it queryable - is
        stored as a bookkeeping wrapper (`payload`, `timestamp`, `verified`,
        `submitted`) rather than as the record itself. Handing that wrapper to
        the formatters means every `data.get("model")`, `data.get("totalCost")`
        and `data.get("cacheReadTokenCount")` misses, so a session hit rendered
        a "Found" line with nothing under it: the verification path that exists
        precisely to show what was just submitted showed none of it.

        The submitted payload already carries the API's own request-body
        spellings (`cacheCreationTokenCount`, `cacheReadTokenCount`,
        `inputTokenCount`, ...), which for these fields are the response
        spellings too, so unwrapping is all the read path needs. An API record
        has no `submitted` marker and is returned untouched.
        """
        if not isinstance(data, dict):
            return data
        payload = data.get("payload")
        if data.get("submitted") and isinstance(payload, dict):
            return payload
        return data

    def _format_full_transaction_details(self, data: Dict[str, Any]) -> str:
        """Format comprehensive transaction details for full detail mode.

        Orchestrates all field sections while maintaining single responsibility.
        Each section is handled by a dedicated helper method.

        Args:
            data: Transaction data dictionary from API response

        Returns:
            Formatted string with comprehensive transaction details
        """
        details = ""

        # Add each section using dedicated helper methods
        details += self._format_cost_breakdown(data)
        details += self._format_cache_tokens(data)
        details += self._format_reasoning_tokens(data)
        details += self._format_model_execution(data)
        details += self._format_performance_metrics(data)
        details += self._format_attribution_details(data)
        details += self._format_session_tracking(data)
        details += self._format_prompt_context(data)
        details += self._format_quality_streaming(data)
        details += self._format_timestamps(data)

        return details

    def _format_cost_breakdown(self, data: Dict[str, Any]) -> str:
        """Format cost breakdown section with rate calculations.

        Every gate here is an explicit `is not None` check rather than a
        truthiness test. A cost of exactly 0.0 is a real, meaningful value on
        this endpoint - the platform stores it when a transaction was re-rated
        to free - and a truthy gate would silently drop the whole section for
        exactly the transactions a user is asking about.
        """
        cost_fields = [
            'inputTokenCost', 'outputTokenCost', 'totalCost', 'listCost', 'clientReportedCost'
        ]
        if not any(data.get(field) is not None for field in cost_fields):
            return ""

        details = "- **Cost Breakdown**:\n"

        input_cost = data.get('inputTokenCost')
        if input_cost is not None:
            # `or 0`, not a .get default: the API can carry an explicit null
            # tokenCount next to a 0.0 cost, and None > 0 is a TypeError — a
            # nullable zero-cost row must render, not abort the whole detail.
            input_tokens = data.get('inputTokenCount') or 0
            rate = input_cost / input_tokens if input_tokens > 0 else 0
            details += f"  - **Input Cost**: {_format_cost(input_cost)} ({input_tokens} tokens × {_format_price_per_token(rate)})\n"

        output_cost = data.get('outputTokenCost')
        if output_cost is not None:
            output_tokens = data.get('outputTokenCount') or 0
            rate = output_cost / output_tokens if output_tokens > 0 else 0
            details += f"  - **Output Cost**: {_format_cost(output_cost)} ({output_tokens} tokens × {_format_price_per_token(rate)})\n"

        if data.get('totalCost') is not None:
            details += f"  - **Total Cost**: {_format_cost(data.get('totalCost'))}\n"

        list_cost = data.get('listCost')
        if list_cost is not None:
            details += (
                f"  - **List Cost**: {_format_cost(list_cost)} "
                "(pre-discount: the cost before a negotiated provider discount; "
                "Total Cost above is the billed figure)\n"
            )

        # clientReportedCost is populated only when the platform re-rated the
        # transaction against the tenant's own rate card, replacing what the
        # client sent. It is the answer to "why does this cost differ from what
        # my coding assistant reported", so it is labelled as the superseded
        # figure and never presented as a peer of the billed total. No
        # difference or discount is derived: a null clientReportedCost means
        # "not re-rated", not "zero delta", so the arithmetic would mislabel
        # the majority of transactions.
        client_reported_cost = data.get('clientReportedCost')
        if client_reported_cost is not None:
            details += (
                f"  - **Client-Reported Cost**: {_format_cost(client_reported_cost)} "
                "(reported by the client before the platform re-rated this "
                "transaction; Total Cost above is the billed figure)\n"
            )

        return details

    def _format_cache_tokens(self, data: Dict[str, Any]) -> str:
        """Format the prompt-cache token section (BACK-3087).

        Someone reconciling cached traffic against a vendor invoice needs the
        cache figures the platform holds, and until this section existed the
        detail rendering carried none of them - not the two long-standing
        counts, and not the 5-minute / 1-hour cache-write split BACK-1939
        added.

        Three rules, each of them a way a caller could otherwise be misled:

        * A field the response did not carry renders as
          `_CACHE_TOKEN_UNAVAILABLE`, never as 0. Every one of these is
          nullable, and a zero cache-write count is a real reading, so
          defaulting the missing case to 0 would tell a reconciler this call
          wrote nothing to the cache when the truth is that nobody reported.
        * The tiers are never summed and no tier is ever derived from another.
          `cacheCreationTokenCount` is the platform's own total; the 5m and 1h
          counts are its split.
        * When both tiers and the total are present but the tiers do not add
          up to it, the discrepancy is stated rather than hidden. Silently
          showing three numbers that do not reconcile is worse than showing
          them with the gap named.

        The section is gated on at least one of the five being present, like
        every other section here: a transaction that touched no cache at all
        would otherwise gain five `unavailable` lines that say nothing.
        """
        if not any(data.get(field) is not None for field in _CACHE_TOKEN_FIELDS):
            return ""

        details = "- **Cache Tokens**:\n"

        missing_any = False
        for field, label in _CACHE_TOKEN_LABELS:
            value = data.get(field)
            if value is None:
                missing_any = True
                details += f"  - **{label}**: {_CACHE_TOKEN_UNAVAILABLE}\n"
            else:
                details += f"  - **{label}**: {value}\n"

        total = data.get("cacheCreationTokenCount")
        five_minute = data.get("cacheCreation5mTokenCount")
        one_hour = data.get("cacheCreation1hTokenCount")
        if (
            isinstance(total, (int, float))
            and not isinstance(total, bool)
            and isinstance(five_minute, (int, float))
            and not isinstance(five_minute, bool)
            and isinstance(one_hour, (int, float))
            and not isinstance(one_hour, bool)
            and five_minute + one_hour != total
        ):
            details += (
                f"  - **Split Check**: the 5m and 1h counts add up to "
                f"{five_minute + one_hour}, which differs from the platform's "
                f"cache-creation total of {total}. Both are shown as reported; "
                "the total is the figure the platform bills against.\n"
            )

        if missing_any:
            details += (
                f"  - **Note**: `{_CACHE_TOKEN_UNAVAILABLE}` means the platform "
                "returned no value for that field on this transaction - not "
                "that the value is zero.\n"
            )

        return details

    def _format_reasoning_tokens(self, data: Dict[str, Any]) -> str:
        """Format the reasoning-token count a submit stores (BACK-4794).

        A top-level line, not part of the cache section: reasoning tokens are
        not a cache figure. 0 is a real reading and renders; an absent or null
        count renders nothing rather than a 0 nobody reported.
        """
        count = data.get("reasoningTokenCount")
        if count is None:
            return ""
        return f"- **Reasoning Tokens**: {count}\n"

    def _format_model_execution(self, data: Dict[str, Any]) -> str:
        """Format where the model actually ran and how hard it was asked to think.

        modelHost is the billing infrastructure that served the call (bedrock,
        vertex, anthropic) and is distinct from `provider`, which names the
        model vendor - the two differ whenever a model is resold. effort is the
        reasoning level the model was asked for; its vocabulary is open, so the
        value is rendered verbatim rather than mapped to a fixed set.

        Both are nullable, so both are gated on `is not None`.
        """
        execution_fields = ['modelHost', 'effort']
        if not any(data.get(field) is not None for field in execution_fields):
            return ""

        details = "- **Model Execution**:\n"

        if data.get('modelHost') is not None:
            details += f"  - **Model Host**: {data.get('modelHost')}\n"

        if data.get('effort') is not None:
            details += f"  - **Reasoning Effort**: {data.get('effort')}\n"

        return details

    def _format_performance_metrics(self, data: Dict[str, Any]) -> str:
        """Format performance metrics section with proper units.

        Each metric is gated on `is not None`, like `_format_cost_breakdown`: a
        0 ms time to first token (a non-streamed call) or a 0 duration is a
        reported value, and a truthy gate would hide it as if it were missing.
        """
        perf_fields = ['requestDuration', 'timeToFirstToken', 'tokensPerMinute']
        if not any(data.get(field) is not None for field in perf_fields):
            return ""

        details = "- **Performance Metrics**:\n"

        if data.get('requestDuration') is not None:
            details += f"  - **Duration**: {data.get('requestDuration')}ms\n"

        if data.get('timeToFirstToken') is not None:
            details += f"  - **Time to First Token**: {data.get('timeToFirstToken')}ms\n"

        if data.get('tokensPerMinute') is not None:
            details += f"  - **Tokens per Minute**: {data.get('tokensPerMinute')}\n"

        return details

    def _format_attribution_details(self, data: Dict[str, Any]) -> str:
        """Format attribution section with nested object safety and subscriber information."""
        # Check for both traditional attribution fields and subscriber fields
        attr_fields = ['taskType', 'agent', 'organization', 'product', 'subscriptionId']
        subscriber_fields = ['subscriberEmail', 'subscriberId', 'subscriberCredential', 'subscriber']

        # subscriberEmailSource joins the gate on an explicit `is not None`
        # check: it records how the email was resolved and is populated on
        # transactions whose subscriberEmail itself is null, so it must be able
        # to open this section on its own.
        has_attribution = any(data.get(field) for field in attr_fields + subscriber_fields)
        if not has_attribution and data.get('subscriberEmailSource') is None:
            return ""

        details = "- **Attribution**:\n"

        if data.get('taskType'):
            details += f"  - **Task Type**: {data.get('taskType')}\n"

        if data.get('agent'):
            details += f"  - **Agent**: {data.get('agent')}\n"

        if data.get('organization'):
            org = data['organization']
            if isinstance(org, dict):
                org_display = f"{org.get('label', org.get('name', 'N/A'))} ({org.get('name', 'N/A')}, {org.get('id', 'N/A')})"
            else:
                org_display = str(org)
            details += f"  - **Organization**: {org_display}\n"

        if data.get('product'):
            prod = data['product']
            if isinstance(prod, dict):
                prod_display = f"{prod.get('label', prod.get('name', 'N/A'))} ({prod.get('name', 'N/A')}, {prod.get('id', 'N/A')})"
            else:
                prod_display = str(prod)
            details += f"  - **Product**: {prod_display}\n"

        if data.get('subscriptionId'):
            details += f"  - **Subscription**: {data.get('subscriptionId')}\n"

        # Add subscriber information to attribution section
        subscriber_added = False

        # Check for flat field format (actual API response structure)
        subscriber_email = data.get('subscriberEmail')
        subscriber_id = data.get('subscriberId')
        subscriber_credential = data.get('subscriberCredential')

        if subscriber_email:
            details += f"  - **Subscriber Email**: {subscriber_email}\n"
            subscriber_added = True

        # Rendered independently of subscriberEmail, and deliberately without
        # setting subscriber_added: the source names a resolution mechanism
        # (never an address), so it must not suppress the nested-subscriber
        # fallback below when it is the only flat field present.
        subscriber_email_source = data.get('subscriberEmailSource')
        if subscriber_email_source is not None:
            details += f"  - **Subscriber Email Source**: {subscriber_email_source}\n"

        if subscriber_id:
            details += f"  - **Subscriber ID**: {subscriber_id}\n"
            subscriber_added = True

        if subscriber_credential:
            if isinstance(subscriber_credential, dict):
                cred_name = subscriber_credential.get('label', subscriber_credential.get('name', 'N/A'))
            else:
                cred_name = subscriber_credential
            details += f"  - **Subscriber Credential Name**: {cred_name}\n"
            subscriber_added = True

        # Check for nested object format (documentation examples) if flat fields not found
        if not subscriber_added:
            nested_subscriber = data.get('subscriber')
            if nested_subscriber and isinstance(nested_subscriber, dict):
                if nested_subscriber.get('email'):
                    details += f"  - **Subscriber Email**: {nested_subscriber.get('email')}\n"

                if nested_subscriber.get('id'):
                    details += f"  - **Subscriber ID**: {nested_subscriber.get('id')}\n"

                if nested_subscriber.get('credential'):
                    cred = nested_subscriber['credential']
                    if isinstance(cred, dict):
                        cred_name = cred.get('name', 'N/A')
                        details += f"  - **Subscriber Credential Name**: {cred_name}\n"

        return details

    def _format_session_tracking(self, data: Dict[str, Any]) -> str:
        """Format the session tracking section.

        A field the row does not carry is left out entirely rather than
        rendered as 0 or N/A: every one of these is a free-form identifier the
        caller either chose or did not, and a placeholder reads like a value
        the platform stored.
        """
        lines = "".join(
            f"  - **{label}**: {data.get(field)}\n"
            for field, label in _SESSION_TRACKING_LABELS
            if data.get(field)
        )
        if not lines:
            return ""

        return "- **Session Tracking**:\n" + lines

    def _format_prompt_context(self, data: Dict[str, Any]) -> str:
        """Format the prompt-context section: which prompt caused the call and who issued it.

        Gated on presence, not truthiness: a promptLength of 0 is a reported
        count, while a field the row does not carry is left out rather than
        rendered as 0 or N/A.
        """
        lines = "".join(
            f"  - **{label}**: {data[field]}\n"
            for field, label in _PROMPT_CONTEXT_LABELS
            if data.get(field) is not None and data.get(field) != ""
        )
        if not lines:
            return ""

        return "- **Prompt Context**:\n" + lines

    def _format_quality_streaming(self, data: Dict[str, Any]) -> str:
        """Format quality and streaming section with proper boolean formatting."""
        quality_fields = ['responseQualityScore', 'isStreamed', 'stopReason']
        if not any(data.get(field) is not None for field in quality_fields):
            return ""

        details = "- **Quality & Streaming**:\n"

        if data.get('responseQualityScore') is not None:
            details += f"  - **Quality Score**: {data.get('responseQualityScore')}\n"

        if data.get('isStreamed') is not None:
            details += f"  - **Streamed Response**: {str(data.get('isStreamed')).lower()}\n"

        if data.get('stopReason'):
            details += f"  - **Stop Reason**: {data.get('stopReason')}\n"

        return details

    def _format_timestamps(self, data: Dict[str, Any]) -> str:
        """Format timestamps section."""
        timestamp_fields = ['requestTime', 'responseTime', 'completionStartTime']
        if not any(data.get(field) for field in timestamp_fields):
            return ""

        details = "- **Timestamps**:\n"

        if data.get('requestTime'):
            details += f"  - **Request Time**: {data.get('requestTime')}\n"

        if data.get('responseTime'):
            details += f"  - **Response Time**: {data.get('responseTime')}\n"

        if data.get('completionStartTime'):
            details += f"  - **Completion Start**: {data.get('completionStartTime')}\n"

        return details

    def _format_subscriber_details(self, data: Dict[str, Any]) -> str:
        """Format subscriber details section with credential obfuscation.

        Handles both nested subscriber object and flat field formats from API.
        """
        details = ""

        # Check for flat field format (actual API response structure)
        subscriber_email = data.get('subscriberEmail')
        subscriber_id = data.get('subscriberId')
        subscriber_credential = data.get('subscriberCredential')

        # Check for nested object format (documentation examples)
        nested_subscriber = data.get('subscriber')

        # Use flat fields if available, otherwise try nested format
        if subscriber_email or subscriber_id or subscriber_credential:
            details = "- **Subscriber Attribution**:\n"

            if subscriber_email:
                details += f"  - **Email**: {subscriber_email}\n"

            if subscriber_id:
                details += f"  - **ID**: {subscriber_id}\n"

            if subscriber_credential:
                if isinstance(subscriber_credential, dict):
                    cred_name = subscriber_credential.get('label', subscriber_credential.get('name', 'N/A'))
                    # Security: Do NOT include credential value
                    details += f"  - **Credential Name**: {cred_name}\n"
                else:
                    details += f"  - **Credential Name**: {subscriber_credential}\n"

        elif nested_subscriber and isinstance(nested_subscriber, dict):
            details = "- **Subscriber Attribution**:\n"

            if nested_subscriber.get('email'):
                details += f"  - **Email**: {nested_subscriber.get('email')}\n"

            if nested_subscriber.get('id'):
                details += f"  - **ID**: {nested_subscriber.get('id')}\n"

            if nested_subscriber.get('credential'):
                cred = nested_subscriber['credential']
                if isinstance(cred, dict):
                    cred_name = cred.get('name', 'N/A')
                    # Security: Do NOT include credential value
                    details += f"  - **Credential Name**: {cred_name}\n"

        return details

    def _format_transaction_summary(
        self,
        transaction_data: Dict[str, Any],
        include_timestamp: bool = False,
        include_trace_type: bool = True,
    ) -> str:
        """Format core transaction fields for summary display.

        Extracts common summary formatting logic to eliminate code duplication
        between lookup_transactions and lookup_recent_transactions.

        Args:
            transaction_data: Transaction data dictionary from API response
            include_timestamp: Whether to include request time field
            include_trace_type: Whether to include the trace type line; the
                full rendering passes False because Session Tracking carries it

        Returns:
            Formatted string with core transaction fields
        """
        summary = ""
        summary += f"- **Model**: {transaction_data.get('model', 'N/A')}\n"
        summary += f"- **Provider**: {transaction_data.get('provider', 'N/A')}\n"
        summary += f"- **Input Tokens**: {transaction_data.get('inputTokenCount', 'N/A')}\n"
        summary += f"- **Output Tokens**: {transaction_data.get('outputTokenCount', 'N/A')}\n"

        # The summary is what a lookup returns by default, and "which
        # traceType did the platform store for this workflow?" is answerable
        # from it only if the value is here. Shown only when the row carries
        # one, so untraced transactions keep the six-field summary; the full
        # rendering that follows the summary carries it in Session Tracking.
        trace_type = transaction_data.get('traceType')
        if include_trace_type and trace_type:
            summary += f"- **Trace Type**: {trace_type}\n"

        if include_timestamp:
            summary += f"- **Request Time**: {transaction_data.get('requestTime', 'N/A')}\n"

        return summary

    async def _handle_get_capabilities(
        self,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        # Get UCM capabilities if available for API-verified data (with caching)
        ucm_capabilities = None
        if self.ucm_helper:
            try:
                logger.info("Metering Management: UCM helper available, fetching capabilities...")

                # Check cache for UCM capabilities
                ucm_cache_key = "ucm_metering_capabilities"
                cached_ucm = await response_cache.get_cached_response("ucm", ucm_cache_key, ctx=ctx)

                if cached_ucm is not None:
                    logger.debug("Using cached UCM capabilities")
                    ucm_capabilities = cached_ucm
                else:
                    ucm_capabilities = await self.ucm_helper.ucm.get_capabilities("metering")
                    # Cache UCM capabilities for 15 minutes
                    if ucm_capabilities:
                        await response_cache.set_cached_response(
                            "ucm", ucm_cache_key, ucm_capabilities, ttl_seconds=900, ctx=ctx
                        )

                logger.info(
                    f"Metering Management: Got UCM capabilities with "
                    f"{len(ucm_capabilities.get('providers', []))} providers"
                )
            except ToolError:
                # Re-raise ToolError exceptions without modification
                # This preserves helpful error messages with specific suggestions
                raise
            except Exception as e:
                logger.warning(f"Failed to get UCM metering capabilities, using static data: {e}")
        else:
            logger.info(
                "⚠️ Metering Management: No UCM helper available, using static capabilities"
            )

        # Build enhanced capabilities with UCM data and migration guidance
        capabilities_text = await self._build_enhanced_capabilities_text(ucm_capabilities)

        # Note: Migration guidance removed as legacy fields are no longer supported in MCP interface
        migration_guidance = ""

        # BACK-3170: this tool's advertised MCP schema lists only action, the
        # paging parameters and a params object, so the per-action names have
        # to be documented here.
        return [
            TextContent(type="text", text=capabilities_text + migration_guidance),
            *await self.parameter_reference_block(),
        ]

    async def _handle_analyze_recent_transactions(
        self,
        client: ReveniumClient,
        arguments: Dict[str, Any],
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Analyze recent transactions from Revenium reporting API to identify field mapping issues.

        Upstream failures are deliberately NOT caught here. This handler used to
        wrap its whole body in `except Exception` and return the failure as
        ordinary TextContent, so an API, auth or policy failure reached the
        caller as a successful tool result with prose about it - a failed
        analysis indistinguishable from a real one. The sibling completions
        reads (`_handle_lookup_recent_transactions`, and
        `MeteringTransactionManager.lookup_transactions` behind
        `lookup_transactions`) let the error propagate to `handle_action`, which
        re-raises for `standardized_tool_execution` so the result carries
        isError. This one does the same.
        """
        _refuse_a_page_on_the_recent_analysis(arguments)
        # Sample size. `recent_page_size` can still arrive through the params
        # bag, but only _handle_lookup_recent_transactions honours it.
        adjustments: List[str] = []
        sample_size = _clamp_lookup_setting(
            "page_size", arguments.get("page_size", _RECENT_DEFAULT_PAGE_SIZE), 1, _LOOKUP_MAX_PAGE_SIZE, adjustments
        )
        adjusted = "".join(f"**Adjusted:** {adjustment}\n" for adjustment in adjustments)

        # Delegate to the shared paginated fetch helper to avoid duplicating
        # request construction, filter application, and response-structure parsing.
        endpoint = get_endpoint_path("completions")  # Retained for report output below
        filters = _extract_completions_filters(arguments)
        transactions, _ = await self._fetch_recent_transactions_paginated(
            client, page=0, page_size=sample_size, filters=filters or None
        )
        scope_note = _coding_assistant_scope_note(
            bool(filters.get("includeCodingAssistants")),
            transactions,
            exact_id_lookup=bool(filters and ("transactionId" in filters or "traceId" in filters)),
        )
        sampled = len(transactions)

        total_found = len(transactions)

        if total_found == 0:
            return [
                TextContent(
                    type="text",
                    text=(
                        "**No Recent Transactions**\n\n"
                        + adjusted
                        + scope_note
                        + "\nThe reporting API returned no transactions for this page and "
                        "filter set. "
                        + submission_text(
                            "Submit some test transactions first using `submit_ai_transaction()`.",
                            SEND_USAGE_INSTEAD,
                        )
                    ),
                )
            ]

        # Presence, sample values and untracked extras, all measured against
        # the RESPONSE spellings in _COMPLETIONS_REPORTED_FIELDS.
        present_counts: Dict[str, int] = dict.fromkeys(
            _COMPLETIONS_REPORTED_FIELDS, 0
        )
        field_samples: Dict[str, List[str]] = {}
        untracked_fields: List[str] = []

        for index, tx in enumerate(transactions):
            for field in _COMPLETIONS_REPORTED_FIELDS:
                if tx.get(field) is None:
                    continue
                present_counts[field] += 1
                if index < 3:
                    field_samples.setdefault(field, []).append(str(tx[field])[:100])

            for field in tx.keys():
                if (
                    field not in present_counts
                    and field not in _COMPLETIONS_REPORT_IGNORED_FIELDS
                    and field not in untracked_fields
                ):
                    untracked_fields.append(field)

        absent_fields = [f for f in _COMPLETIONS_REPORTED_FIELDS if not present_counts[f]]

        report = "# **Recent Transactions Field Analysis**\n\n"
        report += f"**Analysis Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
        report += f"**Transactions Sampled:** {sampled}\n"
        report += adjusted
        report += f"**Transactions Analyzed:** {total_found}\n"
        report += f"**API Endpoint:** `{endpoint}`\n"
        report += scope_note + "\n"
        report += (
            "\nField names below are the ones this endpoint returns, which differ from the "
            "submission field names for some values - see **Submission Field Names** at the "
            "end of the report.\n"
        )

        # Field presence summary
        report += "\n## **Field Presence Summary**\n\n"
        report += "| **Field** | **Present** | **Absent** | **Percentage** |\n"
        report += "|-----------|-------------|------------|----------------|\n"

        for field in _COMPLETIONS_REPORTED_FIELDS:
            present = present_counts[field]
            percentage = present / total_found * 100
            status_icon = "✅" if percentage > 80 else "⚠️" if percentage > 0 else "❌"
            report += (
                f"| {status_icon} `{field}` | {present} | {total_found - present} "
                f"| {percentage:.1f}% |\n"
            )

        # Subscriber attribution. The submission API takes a nested
        # `subscriber` object; this endpoint returns the same values flat,
        # so the counts are read from the flat names.
        report += "\n## **Subscriber Attribution**\n\n"
        for label, field in (
            ("subscriberEmail", "subscriberEmail"),
            ("subscriberId", "subscriberId"),
            ("subscriberCredential", "subscriberCredential"),
            ("subscriberEmailSource", "subscriberEmailSource"),
        ):
            present = present_counts[field]
            report += (
                f"- **{label}:** {present}/{total_found} "
                f"({present / total_found * 100:.1f}%)\n"
            )
        report += (
            "\nSubmitted as `subscriber={\"email\": ..., \"id\": ..., "
            "\"credential\": {...}}`; read back flat under the names above.\n"
        )

        if absent_fields:
            report += "\n## **Absent From Every Transaction In The Sample**\n\n"
            for field in absent_fields:
                report += f"- `{field}`\n"
            report += (
                "\nThese fields are declared on this endpoint's response, so an absent "
                "field means the sampled transactions did not carry a value - not that "
                "the value was lost. Widen the sample or filter to the transactions you "
                "submitted before treating it as a gap.\n"
            )

        report += "\n## **Not Readable Through This Endpoint**\n\n"
        for field in _COMPLETIONS_UNREADABLE_SUBMISSION_FIELDS:
            report += f"- `{field}`\n"
        report += (
            "\nThe submission API accepts these and this endpoint's response does not "
            "declare them, so a transaction carrying them can land correctly and still "
            "never show them here. Their absence is not evidence of anything.\n"
        )

        if untracked_fields:
            report += "\n## **Returned But Not Tracked By This Report**\n\n"
            for field in untracked_fields:
                report += f"- `{field}`\n"
            report += (
                "\nThe API returned these; this report does not measure them. Use "
                "`lookup_recent_transactions(return_transaction_data='full')` to read "
                "their values.\n"
            )

        if field_samples:
            report += "\n## **Sample Field Values**\n\n"
            for field, samples in field_samples.items():
                report += f"**{field}:**\n"
                for position, sample in enumerate(samples[:3], start=1):
                    report += f"  {position}. `{sample}`\n"
                report += "\n"

        missing_core = [
            field
            for field in ("model", "provider", "inputTokenCount", "outputTokenCount")
            if not present_counts[field]
        ]
        if missing_core:
            report += "\n## **Core Billing Fields Absent**\n\n"
            report += (
                f"`{', '.join(missing_core)}` carried no value in any of the "
                f"{total_found} sampled transactions. These are required for cost "
                "calculation, so records without them are not billable. Check the "
                "submitting integration rather than this endpoint.\n"
            )

        report += "\n## **Submission Field Names**\n\n"
        report += "Where a submitted field is returned under a different name:\n\n"
        for submitted, returned in _COMPLETIONS_RESPONSE_FIELD_ALIASES.items():
            report += f"- `{submitted}` (submitted) -> `{returned}` (returned)\n"

        return [TextContent(type="text", text=report)]

    async def _build_enhanced_capabilities_text(
        self, ucm_capabilities: Optional[Dict[str, Any]]
    ) -> str:
        """Build concise capabilities overview with navigation to detailed help."""
        return await self._build_concise_capabilities_overview(ucm_capabilities)

    async def _build_concise_capabilities_overview(
        self, ucm_capabilities: Optional[Dict[str, Any]]
    ) -> str:
        """Build concise capabilities overview with navigation to detailed help.

        Extracts core content from existing response while targeting <1,500 tokens.
        Preserves essential text and provides navigation to detailed capabilities.
        """
        text = """# **AI Metering Management Capabilities**

## **AI METERING OVERVIEW**

### **What AI Metering Is**
- **Usage tracking** for AI model consumption (tokens, requests, costs)
- **Billing foundation** that connects AI usage to customer charges
- **Attribution system** for enterprise usage tracking and cost allocation

### **Key Concepts**
- **Transactions** represent individual AI API calls with usage data
- **Verification** ensures submitted data appears in reporting systems
- **Attribution** connects usage to customers, products, and billing
- **Validation** prevents data quality issues and billing errors

## **Quick Start Commands**

""" + _usage_quick_start() + """

### **Lookup & Track**
```bash
lookup_transactions(transaction_ids=["tx_abc123"])             # Find specific transactions by ID
lookup_recent_transactions()                                   # Browse recent transactions (no IDs needed)
lookup_recent_transactions(page=1, page_size=10)              # Get specific page of recent transactions
analyze_recent_transactions()                                  # Field-by-field report on the latest transactions
get_transaction_status(transaction_id="tx_abc123")             # Check local transaction status
```
## **Detailed Capabilities**

For guidance on specific workflows, use these focused capability actions:

### **Submission & Validation**
- **`get_submission_capabilities`** - Complete field specifications, validation rules, and submission examples
- **`get_validation_capabilities`** - Business rules, critical warnings, and field validation requirements

### **Transaction Management**
- **`get_lookup_capabilities`** - Transaction lookup methods, detail control, and pagination optimization
- **`get_field_documentation`** - Complete field specifications and compatibility matrix

### **Integration Support**
- **`get_integration_capabilities`** - API integration guide with code examples for Python and JavaScript
- **`get_business_rules`** - Detailed validation requirements and critical warnings

### **Quick Navigation Examples**
```bash
# For transaction submission guidance
get_submission_capabilities()

# For transaction lookup overview
get_lookup_capabilities()

# For assistance integrating directly to Revenium's API
get_integration_capabilities()

# For complete field documentation
get_field_documentation()
```"""

        # Add UCM-enhanced providers if available (condensed)
        if ucm_capabilities and "providers" in ucm_capabilities:
            text += "\n\n## **Supported Providers**\n"
            providers = ucm_capabilities["providers"][:5]  # Show first 5 providers
            for provider in providers:
                text += f"- **{provider}**\n"
            if len(ucm_capabilities["providers"]) > 5:
                text += f"- ... and {len(ucm_capabilities['providers']) - 5} more\n"
        else:
            # Provide actionable guidance for users
            text += "\n\n## **Supported Providers**\n"
            text += "View available AI providers and their supported models:\n\n"
            text += "**Commands:**\n"
            text += '- List all providers: `get_metering(action="get_supported_providers")`\n'
            text += '- Search by provider: `get_metering(action="search_ai_models", query="anthropic")`\n'

        # Add UCM-enhanced models if available (condensed)
        if ucm_capabilities and "models" in ucm_capabilities:
            text += "\n\n## **Supported Models**\n"
            models = ucm_capabilities["models"]
            provider_count = 0
            for provider, model_list in models.items():
                if provider_count >= 2:  # Show only first 2 providers
                    break
                text += f"### {provider}\n"
                for model in model_list[:3]:  # Show first 3 models per provider
                    text += f"- **{model}**\n"
                if len(model_list) > 3:
                    text += f"- ... and {len(model_list) - 3} more\n"
                provider_count += 1
            if len(models) > 2:
                text += f"- ... and {len(models) - 2} more providers\n"
        else:
            # Provide actionable guidance for users
            text += "\n\n## **Supported Models**\n"
            text += "View available AI models and their pricing information:\n\n"
            text += "**Commands:**\n"
            text += '- List all models: `get_metering(action="list_ai_models")`\n'

        text += "\n\n## **Next Steps**\n"
        text += _first_next_step()
        text += "2. Use `lookup_transactions()` to find specific transactions by ID\n"
        text += "3. Use `lookup_recent_transactions()` to browse recent transactions without IDs\n"
        text += "4. Use detailed capability actions above for specific guidance\n"
        text += "5. Review examples with `get_examples()`"

        return text

    async def _build_submission_capabilities_content(
        self, ucm_capabilities: Optional[Dict[str, Any]]
    ) -> str:
        """Build AI submission capabilities content

        Extracts and organizes content for submission capabilities:
        Required/Optional Fields, Field Compatibility Matrix, Subscriber Object Structure,
        basic submission examples, validation rules.
        """
        text = """# **AI Transaction Submission Capabilities**

## **Required Fields**
- `model` (required) - AI model identifier
- `provider` (required) - AI provider name
- `input_tokens` (required) - Number of input tokens, as the provider reports them: include the cache read for OpenAI, Azure OpenAI, xAI, Groq and Gemini models (their prompt count, which Revenium nets the read out of); exclude it for Anthropic
- `output_tokens` (required) - Number of output tokens
- `duration_ms` (required) - Request duration in milliseconds

## **Optional Fields**
- `organization_name` (optional) - Customer organization name
- `task_type` (optional) - Type of AI operation
- `agent` (optional) - AI agent identifier
- `trace_id` (optional) - Session/conversation tracking ID
- `product_name` (optional) - Product using the AI service
- `subscription_id` (optional) - Subscription reference
- `response_quality_score` (optional) - Quality score 0.0-1.0
- `stop_reason` (optional) - Completion stop reason
- `error_reason` (optional) - Error description if request failed
- `is_streamed` (optional) - Whether response was streamed
- `subscriber` (object) - Subscriber information with nested structure
- `ticket_id` (optional) - External ticket/issue ID for cost attribution
- `skill_name` (optional) - Agent skill that produced the request
- `skill_source` (optional) - Where the skill was loaded from (closed set)
- `skill_kind` (optional) - Kind of skill invoked (closed set)
- `skill_plugin_name` (optional) - Plugin providing the skill
- `skill_marketplace_name` (optional) - Marketplace the skill came from
- `skill_invocation_trigger` (optional) - What triggered the invocation
- `effort` (optional) - Reasoning effort the model was asked for
- `model_host` (optional) - Billing infrastructure hosting the model
- `subscriber_email_source` (optional) - How the subscriber email was resolved
- `entrypoint` (optional) - How the coding assistant was launched, e.g. `cli` or `sdk-py`
- `prompt_id` (optional) - Opaque id of the human prompt that caused the call (never the prompt text)
- `prompt_length` (optional) - Character count of that prompt (a count only, never the text)
- `query_source` (optional) - Which subsystem of the coding assistant issued the call
- `speed` (optional) - Speed mode the call ran in, e.g. `fast` or `normal`
- `subagent_type` (optional) - Subagent type that made the call, e.g. `general-purpose`
- `reasoning_tokens` (optional) - Reasoning tokens, sent as `reasoningTokenCount`; 0 when omitted
- `cache_creation_tokens` (optional) - Prompt-cache write tokens, sent as `cacheCreationTokenCount`; 0 when omitted
- `cache_read_tokens` (optional) - Prompt-cache read tokens, sent as `cacheReadTokenCount`; 0 when omitted

### **Field Validation Rules**

#### **Required Fields**
- `model`: Non-empty string, must be validated model/provider pair using validate_model_provider() action
- `provider`: Same validation as `model`
- `input_tokens`
- `output_tokens`
- `duration_ms`

#### **Optional String Fields**
- `organization_name`, `task_type`, `agent`, `stop_reason`, `trace_id`, `product_name`, `subscription_id`, `error_reason`:
  - Type: String
  - Length: 1-500 characters
  - Invalid chars: `<`, `>`, `"`, `'`, `&`
- `ticket_id`: String, 1-256 characters (e.g. `JIRA-1234`)
- `skill_name`, `skill_plugin_name`, `skill_marketplace_name`: String, 1-256 characters
- `skill_invocation_trigger`: String, 1-32 characters — commonly `user-slash`, `claude-proactive`, `nested-skill`
- `skill_source`: One of `bundled`, `projectSettings`, `userSettings`, `plugin` (case-sensitive)
- `skill_kind`: `workflow`, or omitted
- `effort`: String, 1-16 characters matching `^[A-Za-z0-9_-]+$` (e.g. `high`) — open vocabulary, any well-formed value is stored verbatim
- `model_host`: String, 1-50 characters (e.g. `bedrock`, `vertex`, `anthropic`)
- `subscriber_email_source`: String, 1-20 characters — how the email was resolved (e.g. `jwt`), never an email address
- `entrypoint`: String, 1-64 characters matching `^[A-Za-z0-9._-]+$` (e.g. `cli`) — open vocabulary; omit it rather than sending a blank value
- `prompt_id`: String, 1-64 characters matching `^[A-Za-z0-9_-]+$` (e.g. a UUID)
- `speed`: String, 1-16 characters matching `^[A-Za-z0-9_-]+$` (e.g. `fast`) — open vocabulary
- `query_source`, `subagent_type`: String, 1-128 characters matching `^[A-Za-z0-9._:-]+$` (e.g. `repl_main_thread`, `general-purpose`) — open vocabulary
- `prompt_length`: Non-negative integer (character count)
- `reasoning_tokens`, `cache_creation_tokens`, `cache_read_tokens`: Non-negative integer (≥ 0, ≤ 10,000,000)
- `response_quality_score`: Float between 0.0 and 1.0 (inclusive)
- `is_streamed`: Boolean (true/false, accepts string conversion)
- `time_to_first_token`: Non-negative integer in milliseconds (≥ 0, ≤ 60,000ms)

#### **Timestamp Fields**
- `request_time`, `response_time`, `completion_start_time`:
  - Format: ISO UTC with milliseconds
  - Example: `"2025-06-16T15:30:45.123Z"`
  - Must end with 'Z' for UTC timezone
  - Auto-fallback: Invalid formats use current system time
```

## **Quick Start Submission Examples**

""" + _usage_quick_start() + """

### **Complete Example**
```json
{
  "model": "gpt-4o", "provider": "openai",
  "input_tokens": 3247, "output_tokens": 1856, "duration_ms": 4250,
  "organization_name": "stratton-oakmont-financial",
  "task_type": "portfolio_risk_analysis",
  "agent": "QuantAnalyst_AI_v2.1",
  "subscriber": {
    "id": "sub_so_trading_001",
    "email": "trading.desk@strattonoakmont.com",
    "credential": {"name": "api_key_trading_platform"}
  },
  "product_name": "trading_platform_v2",
  "subscription_id": "sub_enterprise_trading",
  "response_quality_score": 0.94,
  "ticket_id": "JIRA-1234",
  "skill_name": "portfolio-analyzer",
  "skill_source": "plugin",
  "skill_kind": "workflow",
  "skill_plugin_name": "quant-tools",
  "skill_marketplace_name": "internal-catalog",
  "skill_invocation_trigger": "user-slash",
  "effort": "high",
  "model_host": "bedrock",
  "subscriber_email_source": "jwt",
  "entrypoint": "cli",
  "prompt_id": "0f2b8a54-6c31-4d7e-9a10-b5c7d2e84f63",
  "prompt_length": 412,
  "query_source": "repl_main_thread",
  "speed": "fast",
  "subagent_type": "general-purpose"
}
```

## **Next Steps**
""" + _first_next_step() + """2. Validate fields using `validate()` before submission
3. Add customer attribution fields for enriched analytics or usage-based billing
4. Review examples with `get_examples()`"""

        return text

    async def _build_lookup_capabilities_content(
        self, ucm_capabilities: Optional[Dict[str, Any]]
    ) -> str:
        """Build lookup capabilities content with preserved text from original implementation.

        Extracts and organizes content for lookup capabilities:
        Transaction Lookup with Detail Control, Enhanced Auto-Pagination Guidelines,
        performance characteristics, lookup examples and best practices.
        """
        text = """# **Metering Transaction Lookup Capabilities**

## **Lookup & Track**
```bash
lookup_transactions(transaction_ids=["tx_abc123"])             # Find specific transactions by ID
lookup_transactions(transaction_ids=["tx_abc123", "tx_def456"]) # Batch lookup by IDs
lookup_transactions(transaction_ids="tx_abc123")               # One id may also be sent as a plain string
lookup_recent_transactions()                                   # Browse recent transactions (no IDs needed)
lookup_recent_transactions(page=1, page_size=10)              # Get specific page of recent transactions
analyze_recent_transactions()                                  # Field-by-field report on the latest transactions
get_transaction_status(transaction_id="tx_abc123")             # Check local transaction status
get_agent_summary()                                            # Get tool overview
```

## **Transaction Lookup with Detail Control**
Summary: return_transaction_data accepts values of no, summary, or full and returns
increasingly verbose responses for the respective choices. Boolean `true` and the
string `"true"` select `full` - asking for the transaction data returns the whole
record, not the summary.

```json
{
  "action": "lookup_transactions",
  "transaction_ids": ["tx_abc123"],
  "return_transaction_data": "no"
}
```
*This example returns only verification status (✅ Found/❌ Not Found)*

### **Session Tracking (full detail only)**
`return_transaction_data="full"` (or `true`) renders a **Session Tracking** section
carrying every trace, operation and job identifier the transaction holds:
`traceId`, `traceType`, `traceName`, `parentTransactionId`, `operationType`,
`operationSubtype`, `clientSurface`, `agenticJobId`, `agenticJobName`,
`agenticJobType`, `agenticJobVersion`, `ticketId` and `ccrSessionId`. `clientSurface` names the
first-party app that sent a coding-assistant call (`claude-code` for the
terminal CLI, `claude-code-desktop` for the desktop app). `ccrSessionId` is the
client-reported Claude Code cloud session that made the call, absent for calls
made on the developer's own machine. A field the
transaction does not carry is omitted rather than shown as 0 or N/A.
`traceType` also appears in the summary rendering whenever the transaction
carries one.

### **Prompt Context (full detail only)**
`return_transaction_data="full"` (or `true`) renders a **Prompt Context** section
carrying `promptId`, `promptLength`, `querySource`, `speed` and `subagentType`:
which human prompt caused the call, how long it was, which subsystem issued it,
the speed mode it ran in and the subagent type that made it. A field the
transaction does not carry is omitted rather than shown as 0 or N/A.

### **Cache Tokens (full detail only)**
`return_transaction_data="full"` adds a **Cache Tokens** section carrying
`cacheReadTokenCount`, `cacheCreationTokenCount` and, where the platform resolved the
prompt-cache write split, `cacheCreation5mTokenCount`, `cacheCreation1hTokenCount` and
`cacheTtlSplitSource` (which says whether the split was reported by the client, derived
from its cost, or left unresolved). The 5m and 1h counts are a split OF the cache-creation
total, not additions to it, and are never summed here. A field the platform did not return
reads `unavailable` rather than 0, so a call nobody reported a split for is not mistaken
for one that wrote nothing to the cache.

## **Pagination**

- **Revenium API supports up to 100 transactions per request**
- **lookup_transactions filters by transaction id on the server and searches at most 10 pages**

### **Unified Lookup Best Practices**
```bash
# OPTIMAL: Single transaction lookup
lookup_transactions(transaction_ids=["tx_abc123"])       # Automatically optimized

# BATCH: Multiple transaction lookup (at most 50 ids per call)
lookup_transactions(transaction_ids=["tx_abc", "tx_de"]) # Every id searched together, once per round

# CUSTOM: Lookup with custom settings
lookup_transactions(transaction_ids=["tx_abc123"], max_retries=5)
```
## **Search Options**
- `search_page_range` (integer or array) - Pages to search for lookup_transactions:
  - Integer: Search pages 0 to N-1 (e.g., 5 = first 5 pages)
  - Array: Search specific range [start, end] (e.g., [10, 19] = pages 10-19)
  - Default: 10 pages, and at most 10: a larger value is lowered to 10 and the answer says so
  - The lookup filters by transaction id on the server, so the first page normally holds the match; a range that starts past page 0 skips it
  - The range applies only without a `transaction_id` or `trace_id` filter: with either, only page 0 is searched
- `page_size` (integer) - Transactions per API call (1-100, default: 100):
- `early_termination` (boolean) - Stop searching when target transaction found:
  - true: Stop immediately when transaction found (faster)
  - false: Search all specified pages (complete coverage)
  - Default: true (for lookup_transactions)
- `return_transaction_data` (string|boolean) - Transaction data detail level:
  - "no": Show only verification status (✅ Found/❌ Not Found) - default
  - "summary": Show core fields (Model, Provider, Input/Output Tokens, plus Trace Type when the transaction carries one)
  - "full": Show comprehensive details including metadata, costs, attribution, cache tokens, reasoning tokens, session tracking (traceId, traceType, traceName, parentTransactionId, operationType, operationSubtype, clientSurface, agenticJobId, agenticJobName, agenticJobType, agenticJobVersion, ticketId, ccrSessionId) and prompt context (promptId, promptLength, querySource, speed, subagentType)
  - Boolean support: true="full", false="no"
- `wait_seconds` (integer) - Most seconds a lookup spends waiting between searches for a transaction not visible yet; turns polling on (0-300):
  - Sent alone, it also sets how many searches fit in it at retry_interval (default 15 s)
  - When not sent, the wait is the pauses max_retries rounds take at retry_interval: (3 - 1) × 15 = 30 seconds by default, at most 300
  - A lookup that sends none of max_retries, retry_interval or wait_seconds searches once and does not wait

### **Quick Recent Transaction Lookup**
```json
{
  "action": "lookup_transactions",
  "transaction_ids": ["tx_abc123def456"],
  "page_size": 100,
  "search_page_range": 5
}
```
### **Widest Transaction Search**
```json
{
  "action": "lookup_transactions",
  "transaction_ids": ["tx_abc123def456"],
  "page_size": 100,
  "search_page_range": 10,
  "early_termination": true
}
```
*Searches pages 0-9 (up to 1,000 transactions, the most one lookup searches) with early termination. The lookup filters by transaction id on the server, so the first page normally holds the match. A range that starts past page 0, such as [20, 29], skips that page and answers Not Found for a transaction that exists.*

## **Recent Transactions Lookup (No IDs Required)**
Browse recent transactions without needing specific transaction IDs. Perfect for discovery and monitoring.

### **Basic Recent Transaction Lookup**
```json
{
  "action": "lookup_recent_transactions"
}
```
*Gets the first 20 recent transactions with summary details*

### **Paginated Recent Transaction Lookup**
```json
{
  "action": "lookup_recent_transactions",
  "page": 1,
  "page_size": 10
}
```
*Gets the second page with 10 transactions per page*

### **Detailed Recent Transaction Lookup**
```json
{
  "action": "lookup_recent_transactions",
  "page_size": 5,
  "return_transaction_data": "full"
}
```
*Gets 5 recent transactions with comprehensive details*

### **Parameters for Recent Transactions**
- `page` (optional): Page number (0-based, 0-""" + str(MAX_PAGE_INDEX) + """, default: 0); a larger page is refused before any request. The answer prints the platform's total and, when more pages follow, the next page to read
- `page_size` (optional): Transactions per page (1-100, default: 20); `size` is read the same way when `page_size` is not sent
- `return_transaction_data` (optional): Detail level - "no", "summary", "full" (default: "summary"); boolean true selects "full"
- `include_coding_assistants` (optional): Include coding-assistant records such as Claude Code and Gemini CLI (default: true)

## **Field Analysis of Recent Transactions**
`analyze_recent_transactions` reports on the *shape* of the records the reporting API is
returning, not on spend. It reads one page of recent transactions and, for every field this
MCP submits, states how many of them carry a value, with sample values, a breakdown of the
nested `subscriber` and `subscriber.credential` objects, the fields absent from every record
and any fields the API returned that this MCP does not expect. Use it to answer "is my
attribution actually landing?" - it is a data-quality check, not an analytics aggregation
(use `get_business_analytics` for cost and usage figures).

```json
{
  "action": "analyze_recent_transactions",
  "page_size": 50
}
```
*Analyzes the 50 most recent transactions*

### **Parameters for Field Analysis**
- `page_size` (optional): Number of transactions to sample (1-100, default: 20)
- `page` is not read: the sample is always the newest transactions, and a `page` sent here is refused; read an older page with `lookup_recent_transactions`
- `include_coding_assistants` (optional): Include coding-assistant records such as Claude Code and Gemini CLI (default: true)
- Server-side filters narrow the sample before it is analyzed. The ones this tool accepts are `query`, `model`, `provider`, `organization_name`, `agent`, `task_type`, `stop_reason`, `error_reason`, `trace_id`, `transaction_id` and `subscription_id` - a name outside that list (a date range, for one) is rejected before the action runs, so it is not offered here

### **Coding-Assistant Scope**
`lookup_transactions`, `lookup_recent_transactions` and `analyze_recent_transactions` INCLUDE
coding-assistant records (Claude Code, Gemini CLI, and similar) by default, matching what the
AI insights tool returns, so a check of whether coding-assistant data arrived cannot answer "no"
for data that landed.
Pass `include_coding_assistants=false` to exclude assistants billed as seat subscriptions;
assistants your team pays API rates for (`apiRateProviders`, readable with `get_customers`
get_coding_assistant_billing_settings) stay in the results. A lookup by transaction id or
trace id (`lookup_transactions`, or a `transaction_id` or `trace_id` filter) returns the record
whatever the flag says. Every response from these actions states which records were in scope.

## **Next Steps**
1. Use `lookup_transactions()` to find and verify transactions
2. Optimize search parameters based on transaction age and volume
3. Use `return_transaction_data` parameter to control detail level ("no", "summary", "full")
4. Monitor performance characteristics for large-scale lookups"""

        return text

    async def _build_integration_capabilities_content(
        self, ucm_capabilities: Optional[Dict[str, Any]]
    ) -> str:
        """Build integration capabilities content with preserved text from original implementation.

        Extracts and organizes content for integration capabilities:
        Integration Support section, technical implementation actions, supported languages,
        integration features, quick start guidance.
        """
        api_base_url = configured_api_base_url()
        text = """# **API Integration Capabilities**

## **Integration Support**

### **Technical Implementation Actions**
Complete technical details for building API integrations with Revenium's AI metering API:

- **`get_api_endpoints`** - API endpoint URLs, HTTP methods, and request formats
- **`get_authentication_details`** - Authentication headers, environment variables, and security practices
- **`get_response_formats`** - Success/error response schemas and status codes
- **`get_integration_config`** - Environment setup guidance and configuration examples
- **`get_rate_limits`** - Rate limiting information and retry strategies
- **`get_integration_guide`** - Step-by-step integration guidance with working code examples

### **Supported Languages**
- **Python** (primary)
- **JavaScript**

### **Integration Features**
- **Production-ready code templates** that work without modification

**💡 Quick Start**: Use `get_integration_guide(language="python")` for complete implementation guidance

## **Environment Setup**

### **Authentication Configuration**
```bash
# Create .env file with required variables
cat > .env << EOF
REVENIUM_API_KEY="your_api_key_here"
REVENIUM_BASE_URL='""" + api_base_url + """'  # Optional
EOF
```

### **Python Integration Example**
```python
import asyncio
import aiohttp
import os
from typing import Dict, Any

class ReveniumMeteringClient:
    def __init__(self):
        self.api_key = os.getenv("REVENIUM_API_KEY")
        self.base_url = os.getenv("REVENIUM_BASE_URL", '""" + api_base_url + """')

    async def submit_transaction(self, transaction_data: Dict[str, Any]) -> Dict[str, Any]:
        # the metering API uses x-api-key; Bearer is for the app host /api/v2
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json"
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/meter/v2/ai/completions",
                json=transaction_data,
                headers=headers
            ) as response:
                return await response.json()

# Usage example
async def main():
    client = ReveniumMeteringClient()

    transaction = {
        "model": "gpt-4o",
        "provider": "openai",
        "inputTokenCount": 1500,
        "outputTokenCount": 800,
        "requestDuration": 2500,
        "requestTime": "2024-01-01T00:00:00Z",
        "completionStartTime": "2024-01-01T00:00:01Z",
        "responseTime": "2024-01-01T00:00:02Z",
        "stopReason": "stop",
        "organizationName": "your-org-name",
        "taskType": "text_generation"
    }

    result = await client.submit_transaction(transaction)
    print(f"Transaction submitted: {result}")

if __name__ == "__main__":
    asyncio.run(main())
```

### **JavaScript Integration Example**
```javascript
const axios = require('axios');

class ReveniumMeteringClient {
    constructor() {
        this.apiKey = process.env.REVENIUM_API_KEY;
        this.baseUrl = process.env.REVENIUM_BASE_URL || '""" + api_base_url + """';
    }

    async submitTransaction(transactionData) {
        // the metering API uses x-api-key; Bearer is for the app host /api/v2
        const headers = {
            'x-api-key': this.apiKey,
            'Content-Type': 'application/json'
        };

        try {
            const response = await axios.post(
                `${this.baseUrl}/meter/v2/ai/completions`,
                transactionData,
                { headers }
            );
            return response.data;
        } catch (error) {
            console.error('Transaction submission failed:', error.response?.data || error.message);
            throw error;
        }
    }
}

// Usage example
async function main() {
    const client = new ReveniumMeteringClient();

    const transaction = {
        model: 'gpt-4o',
        provider: 'openai',
        inputTokenCount: 1500,
        outputTokenCount: 800,
        requestDuration: 2500,
        requestTime: '2024-01-01T00:00:00Z',
        completionStartTime: '2024-01-01T00:00:01Z',
        responseTime: '2024-01-01T00:00:02Z',
        stopReason: 'stop',
        organizationName: 'your-org-name',
        taskType: 'text_generation'
    };

    try {
        const result = await client.submitTransaction(transaction);
        console.log('Transaction submitted:', result);
    } catch (error) {
        console.error('Failed to submit transaction:', error);
    }
}

main();
```

## **Next Steps**
1. Use `get_integration_guide(language="python")` for complete implementation
2. Set up environment variables for authentication
3. Implement error handling and retry logic
4. Test integration with `validate()` action"""

        return text

    async def _build_validation_capabilities_content(
        self, ucm_capabilities: Optional[Dict[str, Any]]
    ) -> str:
        """Build validation capabilities content with preserved text from original implementation.

        Extracts and organizes content for validation capabilities (600-800 tokens):
        CRITICAL VALIDATION REQUIREMENTS, Business Rules section, Model/Provider validation,
        field validation rules.
        """
        text = """# **Field Validation & Data Format Requirements**

## **Field Validation Rules**

### **Required Fields**
- `model`: String, AI model identifier (max 200 chars)
- `provider`: String, AI provider name (max 200 chars)
- `input_tokens`: Integer (≤ 10,000,000), above 0. 0 is accepted only when `cache_read_tokens` or `cache_creation_tokens` is above 0, as an Anthropic call served wholly from the prompt cache reports it. As the provider reports them: include the cache read for OpenAI, Azure OpenAI, xAI, Groq and Gemini models (their prompt count, which Revenium nets the read out of); exclude it for Anthropic
- `output_tokens`: Integer (≥ 0, ≤ 10,000,000) - zero is accepted (embeddings and errored calls legitimately return no output)
- `duration_ms`: Integer (≥ 0, ≤ 10,000,000) - zero is accepted (republished and synthetic traces carry no measured duration)

### **Optional Fields**
- `reasoning_tokens`: Integer (≥ 0, ≤ 10,000,000) - 0 when omitted
- `cache_creation_tokens`: Integer (≥ 0, ≤ 10,000,000) - 0 when omitted
- `cache_read_tokens`: Integer (≥ 0, ≤ 10,000,000) - 0 when omitted
- **String fields**: `organization_name`, `task_type`, `agent`, `trace_id`, `product_name`, `subscription_id`, `stop_reason`
  - Length: 1-500 chars, no `<>\"'&`
- **Capped string fields**: `ticket_id` (1-256 chars), `skill_name` / `skill_plugin_name` / `skill_marketplace_name` (1-256 chars), `skill_invocation_trigger` (1-32 chars)
- **Closed-vocabulary fields**: `skill_source` (`bundled`, `projectSettings`, `userSettings`, `plugin`), `skill_kind` (`workflow`)
- **Completion provenance fields**: `effort` (1-16 chars, `^[A-Za-z0-9_-]+$`, open vocabulary), `model_host` (1-50 chars, e.g. `bedrock`), `subscriber_email_source` (1-20 chars, how the email was resolved — never an address), `entrypoint` (1-64 chars, `^[A-Za-z0-9._-]+$`, how the coding assistant was launched)
- **Prompt-context fields**: `prompt_id` (1-64 chars, `^[A-Za-z0-9_-]+$`), `prompt_length` (non-negative integer), `query_source` / `subagent_type` (1-128 chars, `^[A-Za-z0-9._:-]+$`), `speed` (1-16 chars, `^[A-Za-z0-9_-]+$`) — open vocabularies, shape-checked only
- **Numeric fields**: `response_quality_score` (float 0.0-1.0), `time_to_first_token` (integer ≤ 60,000ms)
- **Boolean fields**: `is_streamed` (true/false, string conversion supported)

### **Timestamp Format**
- Format: ISO UTC with milliseconds `"2025-06-16T15:30:45.123Z"`
- Fields: `request_time`, `response_time`, `completion_start_time`
- Auto-populated if not provided (from `request_time` + `duration_ms` / `time_to_first_token` when `request_time` is given, else the current time)

### **Subscriber Object**
```json
"subscriber": {
  "id": "string (optional)",
  "email": "string (optional)",
  "credential": {"name": "string", "value": "string (max 500 chars)"}
}
```

## **Validation Commands**

### **Pre-Submission**
```bash
# Validate complete transaction
validate(model="gpt-4o", provider="openai", input_tokens=3000, output_tokens=1200, duration_ms=5000)

# Validate model/provider combination
validate_model_provider(model="gpt-4o", provider="openai")
```

### **Discovery**
```bash
search_ai_models(query="gpt")          # Search models
get_supported_providers()              # List providers
list_ai_models()                       # List all models
```

Both listings report **Price pinned** per model: `yes` (with the reason) when a
platform-curated override pins the prices so they no longer track the upstream
price list, `no` when they track upstream, `unavailable` when the server does not
report the flag. The pin is read-only here - it is set by a platform operator.

## **Common Validation Errors**

### **Field Errors**
- **Token Counts**: `input_tokens` > 0, or 0 when `cache_read_tokens` or `cache_creation_tokens` is above 0; `output_tokens` ≥ 0
- **Duration**: Milliseconds ≥ 0
- **String Format**: Remove `<>\"'&` characters
- **Timestamp**: Use ISO UTC format with 'Z'
- **Type Mismatch**: Ensure correct data types
- **Range**: Check limits (tokens ≤ 10M, quality ≤ 1.0)

## **Best Practices**
1. Use `validate()` before submission
2. Implement client-side validation
3. Handle errors gracefully with retry logic
4. Monitor error patterns for quality improvements

**Note**: For critical model/provider business rules, see `get_business_rules`"""

        return text

    async def _build_field_documentation_content(
        self, ucm_capabilities: Optional[Dict[str, Any]]
    ) -> str:
        """Build field documentation content with preserved text from original implementation.

        Extracts and organizes content for field documentation (1,000-1,200 tokens):
        Complete field specifications, timestamp fields documentation, pagination control fields,
        detailed field compatibility matrix.
        """
        text = """# **Complete Field Documentation**

## **Required Fields**
- `model` (string) - AI model identifier (max 200 chars)
- `provider` (string) - AI provider name (max 200 chars)
- `input_tokens` (integer) - Input tokens (> 0, ≤ 10,000,000), or 0 when `cache_read_tokens` or `cache_creation_tokens` is above 0. As the provider reports them: include the cache read for OpenAI, Azure OpenAI, xAI, Groq and Gemini models (their prompt count, which Revenium nets the read out of); exclude it for Anthropic
- `output_tokens` (integer) - Output tokens (≥ 0, ≤ 10,000,000); zero is accepted for embeddings and errored calls
- `duration_ms` (integer) - Duration in milliseconds (≥ 0, ≤ 10,000,000); zero is accepted

## **Optional Fields**
- `organization_name`, `task_type`, `agent`, `trace_id`, `product_name`, `subscription_id`, `stop_reason`, `error_reason` (string, 1-500 chars, no `< > " ' &`)
- `ticket_id` (string, 1-256 chars) - external ticket/issue ID, e.g. `JIRA-1234`
- `skill_name`, `skill_plugin_name`, `skill_marketplace_name` (string, 1-256 chars)
- `skill_invocation_trigger` (string, 1-32 chars) - commonly `user-slash`, `claude-proactive`, `nested-skill`
- `skill_source` (string) - one of `bundled`, `projectSettings`, `userSettings`, `plugin`
- `skill_kind` (string) - `workflow`, or omitted
- `effort` (string, 1-16 chars, `^[A-Za-z0-9_-]+$`) - reasoning effort asked for, e.g. `high`; open vocabulary
- `model_host` (string, 1-50 chars) - billing infrastructure, e.g. `bedrock`, `vertex`, `anthropic`
- `subscriber_email_source` (string, 1-20 chars) - how the subscriber email was resolved, e.g. `jwt`; never an email address
- `entrypoint` (string, 1-64 chars, `^[A-Za-z0-9._-]+$`) - how the coding assistant was launched, e.g. `cli`; open vocabulary
- `prompt_id` (string, 1-64 chars, `^[A-Za-z0-9_-]+$`) - opaque id of the prompt that caused the call
- `prompt_length` (integer, ≥ 0) - character count of that prompt
- `query_source` (string, 1-128 chars, `^[A-Za-z0-9._:-]+$`) - subsystem that issued the call, e.g. `repl_main_thread`
- `speed` (string, 1-16 chars, `^[A-Za-z0-9_-]+$`) - speed mode, e.g. `fast`
- `subagent_type` (string, 1-128 chars, `^[A-Za-z0-9._:-]+$`) - subagent type, e.g. `general-purpose`
- `response_quality_score` (float, 0.0-1.0)
- `is_streamed` (boolean)
- `time_to_first_token` (integer, ≤ 60,000ms)
- `reasoning_tokens`, `cache_creation_tokens`, `cache_read_tokens` (integer, ≥ 0, ≤ 10,000,000) - reasoning and prompt-cache token counts, sent as `reasoningTokenCount`, `cacheCreationTokenCount`, `cacheReadTokenCount`; 0 when omitted

## **Subscriber Object**
```json
"subscriber": {
  "id": "string (optional)",
  "email": "string (optional)",
  "credential": {"name": "string", "value": "string (max 500 chars)"}
}
```

## **Timestamp Fields**
- `request_time`, `response_time`, `completion_start_time` (string)
- Format: `"2025-06-16T15:30:45.123Z"` (ISO UTC with 'Z')
- Auto-populated if not provided: with `request_time` given, an omitted `response_time` is `request_time` + `duration_ms` and an omitted `completion_start_time` is `request_time` + `time_to_first_token`; otherwise each is the current time

## **Pagination Control**
- `search_page_range` (integer/array) - Pages to search (default: 10, at most 10)
- `page_size` (integer) - Transactions per call (1-100, default: 100)
- `early_termination` (boolean) - Stop when found (default: true)
- `return_transaction_data` (string|boolean) - Detail level: "no" (default), "summary", "full"; true="full"
- `wait_seconds` (integer) - Most seconds a lookup waits between searches; turns polling on (0-300; when not sent, the pauses max_retries rounds take, 30 by default; a lookup that sends none of max_retries, retry_interval or wait_seconds searches once and does not wait)

## **Field Groups**
- **Basic**: `model`, `provider`, `input_tokens`, `output_tokens`, `duration_ms`
- **Attribution**: + `organization_name`, `task_type`, `agent`
- **Quality**: + `response_quality_score`, `is_streamed`, `stop_reason`, `error_reason`
- **Session**: + `trace_id`
- **Billing**: + `product_name`, `subscription_id`, `subscriber`
- **Ticket / Skill**: + `ticket_id`, `skill_name`, `skill_source`, `skill_kind`, `skill_plugin_name`, `skill_marketplace_name`, `skill_invocation_trigger`
- **Completion provenance**: + `effort`, `model_host`, `subscriber_email_source`, `entrypoint`
- **Prompt context**: + `prompt_id`, `prompt_length`, `query_source`, `speed`, `subagent_type`
- **Timestamps**: + `request_time`, `response_time`, `completion_start_time`

## **Validation**
- String fields: 1-500 chars, no `<>\"'&`
- Tokens/duration: Integers; `input_tokens` > 0, or 0 when `cache_read_tokens` or `cache_creation_tokens` is above 0; `output_tokens` and `duration_ms` ≥ 0
- Quality score: 0.0-1.0 float
- Timestamps: ISO UTC with 'Z'

Use `validate()` before submission."""

        return text

    async def _build_business_rules_content(
        self, ucm_capabilities: Optional[Dict[str, Any]]
    ) -> str:
        """Build business rules content with preserved text from original implementation.

        Extracts and organizes content for business rules (800-1,000 tokens):
        Business rules, critical warnings, validation requirements,
        model/provider compatibility requirements.
        """
        text = """# **Business Rules & Critical Requirements**

## **CRITICAL AI MODEL VALIDATION PROCESS**

### **Model/Provider Validation**
- **CRITICAL**: Model and provider MUST match supported combinations from AI models endpoint
- **CONSEQUENCE**: Unsupported combinations result in inaccurate cost calculations in Revenium
- **REQUIREMENT**: Always verify model/provider support before sending transactions

### **Verification Process**
1. Search models: `search_ai_models(query="gpt")` or `search_ai_models(query="anthropic")`
2. List providers: `get_supported_providers()`
3. Validate: `validate_model_provider(model="gpt-4o", provider="openai")`
4. Submit: `submit_ai_transaction(model="gpt-4o", provider="openai", ...)`

## **Business Rules**
- Follow AI Model Validation Process above
- `input_tokens` must be a positive integer (> 0), or 0 when `cache_read_tokens` or `cache_creation_tokens` is above 0
- `output_tokens` and `duration_ms` must be non-negative integers (≥ 0): embeddings return no output tokens and republished traces carry no measured duration, and both are metered as-is
- Attribution fields enable customer billing and cost allocation
- Transaction verification ensures data integrity

## **Field Validation**
- **Required**: `model`, `provider`, `input_tokens`, `output_tokens`, `duration_ms`
- **String fields**: 1-500 chars, no `<>\"'&`
- **Token counts**: `input_tokens` > 0, or 0 when `cache_read_tokens` or `cache_creation_tokens` is above 0 (≤ 10,000,000); `output_tokens` (≥ 0, ≤ 10,000,000)
- **Duration**: Milliseconds (≥ 0, ≤ 10,000,000)
- **Quality score**: Float 0.0-1.0
- **Timestamps**: ISO UTC with 'Z' (e.g., "2025-06-16T15:30:45.123Z")
- **Booleans**: true/false (string conversion supported)

## **Next Steps**
1. Use `validate_model_provider()` to verify combinations
2. Use `validate()` to check transaction data before submission
3. Implement validation in your application
4. Monitor validation errors and adjust accordingly"""

        return text

    # AI Models Discovery Action Handlers
    async def _handle_list_ai_models(
        self,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle list AI models action."""
        try:
            # BACK-1313: coerce page/size before they reach arithmetic; raises
            # structured ToolError on bad input instead of letting a Python
            # TypeError leak through (audit finding C.4).
            arguments = validate_pagination_params(arguments, action="list_ai_models")
            client = await self.get_client(ctx=ctx)
            page = arguments.get("page", 0)
            size = arguments.get("size", 20)

            # Get AI models from API
            response = await client.get_ai_models(page=page, size=size)

            # BACK-3084: read the HAL list through the client's key-agnostic
            # helper instead of indexing `aIModelResourceList` literally, the
            # way the rest of the codebase reads embedded collections — but
            # classify the envelope FIRST. The helper answers `[]` for every
            # shape it does not recognise, so all three cases have to be
            # separated before it runs: no `_embedded` at all is the historical
            # "no models found" answer; an `_embedded` block carrying no
            # collection is a malformed upstream response and must never render
            # as a catalog; only a real list is rendered.
            envelope = _classify_ai_model_envelope(response)
            if envelope == _AI_MODEL_ENVELOPE_MALFORMED:
                raise _malformed_ai_model_envelope_error(response, "list_ai_models")

            if envelope == _AI_MODEL_ENVELOPE_COLLECTION:
                models = client._extract_embedded_data(response)
                page_info = response.get("page", {})
                total_models = page_info.get("totalElements", len(models))

                # A recognised collection can still be empty — a page past the
                # end of the results, most often. That is not a catalog, so it
                # must not be rendered as one with `totalElements` printed
                # beside zero rows.
                if not models:
                    return [
                        TextContent(
                            type="text",
                            text=(
                                "**No AI models found on this page**\n\n"
                                "The API returned a model collection with no "
                                "entries." + _empty_ai_model_page_note(page_info)
                            ),
                        )
                    ]

                # Group models by provider
                providers: Dict[str, List[Dict[str, Any]]] = {}
                for model in models:
                    provider = model.get("provider", "Unknown")
                    if provider not in providers:
                        providers[provider] = []
                    providers[provider].append(model)

                # Build response text
                text = f"# **AI Models List** (Page {page + 1})\n\n"
                text += f"**Total Models Found**: {total_models}\n"
                text += f"**Providers**: {len(providers)}\n\n"

                for provider, provider_models in providers.items():
                    text += f"## **{provider}** ({len(provider_models)} models)\n"
                    text += "".join(_ai_model_row(model) for model in provider_models)
                    text += "\n"

                text += (
                    "**Price pinned**: `yes` means the price is pinned by a "
                    "platform-curated override and no longer tracks the upstream "
                    "price list; `no` means it tracks upstream; "
                    "`unavailable` means this server does not report the flag. "
                    "Pins are set by a platform operator and are read-only here.\n"
                )
                text += '**💡 Tip**: Use `search_ai_models(query="<provider>")` to find specific models\n'

                return [TextContent(type="text", text=text)]
            else:
                return [
                    TextContent(
                        type="text",
                        text="❌ **No AI models found**\n\nThe API response did not contain any models.",
                    )
                ]

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except ReveniumAPIError as e:
            raise api_error_refusal(e, "listing AI models") from e

    async def _handle_search_ai_models(
        self,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle search AI models action using list and filter approach."""
        try:
            # BACK-1313: coerce page/size at the action boundary (audit C.4).
            arguments = validate_pagination_params(arguments, action="search_ai_models")
            query = arguments.get("query")
            if not query:
                raise create_structured_missing_parameter_error(
                    parameter_name="query",
                    action="search_ai_models",
                    examples={
                        "usage": 'search_ai_models(query="<search_term>")',
                        "examples": [
                            'search_ai_models(query="gpt")',
                            'search_ai_models(query="anthropic")',
                        ],
                        "provider_searches": [
                            'search_ai_models(query="openai")',
                            'search_ai_models(query="anthropic")',
                        ],
                        "model_searches": [
                            'search_ai_models(query="gpt-4")',
                            'search_ai_models(query="claude")',
                        ],
                    },
                )

            client = await self.get_client(ctx=ctx)
            page = arguments.get("page", 0)
            size = arguments.get("size", 20)

            response = await client.search_ai_models(query=query, page=page, size=size)

            # BACK-3084: same three-way envelope classification as
            # _handle_list_ai_models, for the same reason — a reshaped
            # `_embedded` block must not be reported as "no matches", which is
            # an answer about the catalog rather than about the response.
            envelope = _classify_ai_model_envelope(response)
            if envelope == _AI_MODEL_ENVELOPE_MALFORMED:
                raise _malformed_ai_model_envelope_error(response, "search_ai_models")

            if envelope == _AI_MODEL_ENVELOPE_COLLECTION:
                models = client._extract_embedded_data(response)
                page_info = response.get("page", {})
                total_elements = page_info.get("totalElements", len(models))
                total_pages = page_info.get("totalPages", 1)

                if not models:
                    return [
                        TextContent(
                            type="text",
                            text=f'No models found for query: "{query}"\n\n'
                            "**Suggestions**:\n"
                            "- Try a broader search term\n"
                            '- Search by provider name (e.g., "openai", "anthropic")\n'
                            "- Use `list_ai_models()` to see all available models"
                            + _empty_ai_model_page_note(page_info),
                        )
                    ]

                text = "# **AI Models Search Results**\n\n"
                text += f'**Query**: "{query}"\n'
                text += f"**Results Found**: {total_elements} total ({len(models)} on page {page + 1} of {total_pages})\n\n"

                for model in models:
                    name = model.get("name", "Unknown")
                    provider = model.get("provider", "Unknown")
                    model_id = model.get("id", "Unknown")
                    input_cost = model.get("inputCostPerToken", "N/A")
                    output_cost = model.get("outputCostPerToken", "N/A")

                    text += f"## **{name}** ({provider})\n"
                    text += f"- **ID**: {model_id}\n"
                    text += f"- **Input Cost**: {_format_price_per_token(input_cost)}\n"
                    text += f"- **Output Cost**: {_format_price_per_token(output_cost)}\n"
                    text += _context_price_bands(model)
                    # BACK-3084: read-only price-pin status (see _format_price_pin).
                    text += f"- **Price Pinned**: {_format_price_pin(model)}\n"

                    features = []
                    if model.get("supportFunctionCalling"):
                        features.append("Function Calling")
                    if model.get("supportsVision"):
                        features.append("Vision")
                    if model.get("supportsPromptCaching"):
                        features.append("Prompt Caching")

                    if features:
                        text += f"- **Features**: {', '.join(features)}\n"
                    text += "\n"

                text += (
                    "**Price pinned**: `yes` means a platform-curated override pins "
                    "this model's prices, so they do not track the upstream price "
                    "list; `no` means they track upstream; `unavailable` means this "
                    "server does not report the flag. The pin is read-only here.\n\n"
                )

                return [TextContent(type="text", text=text)]
            else:
                return [
                    TextContent(
                        type="text",
                        text=f'No results found for query: "{query}"',
                    )
                ]

        except ReveniumAPIError as e:
            raise api_error_refusal(e, "searching AI models") from e

    async def _handle_get_supported_providers(
        self,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get supported providers action."""
        try:
            # arguments parameter is required by interface but not used in this method
            _ = arguments  # Acknowledge the parameter to avoid linter warnings
            client = await self.get_client(ctx=ctx)

            response = await client.get_ai_models(page=0, size=_PROVIDER_CATALOG_PAGE_SIZE)

            if "_embedded" in response and "aIModelResourceList" in response["_embedded"]:
                models = response["_embedded"]["aIModelResourceList"]

                # The upstream caps the page below the requested size, so
                # len(models) is the size of one page, never the catalog total.
                # The true total rides on the paging block of this same
                # response - the sibling _handle_list_ai_models reads it from
                # there too. Reporting the page size as the total told callers
                # that most of the supported catalog was unsupported.
                page_info = response.get("page", {}) if isinstance(response, dict) else {}
                total_models = page_info.get("totalElements", len(models))
                is_sample = isinstance(total_models, int) and total_models > len(models)

                # Extract unique providers with model counts
                provider_stats: Dict[str, Dict[str, Any]] = {}
                for model in models:
                    provider = model.get("provider", "Unknown")
                    if provider not in provider_stats:
                        provider_stats[provider] = {"count": 0, "models": [], "features": set()}
                    provider_stats[provider]["count"] += 1
                    provider_stats[provider]["models"].append(model.get("name", "Unknown"))

                    # Track features
                    if model.get("supportFunctionCalling"):
                        provider_stats[provider]["features"].add("Function Calling")
                    if model.get("supportsVision"):
                        provider_stats[provider]["features"].add("Vision")
                    if model.get("supportsPromptCaching"):
                        provider_stats[provider]["features"].add("Prompt Caching")

                # Build response
                text = "# 🏢 **Supported AI Providers**\n\n"
                text += f"**Total Models**: {total_models}\n"
                if is_sample:
                    text += (
                        f"**Providers In This Sample**: {len(provider_stats)} "
                        f"(from the first {len(models)} of {total_models} models; the platform "
                        f"serves at most {PLATFORM_MAX_PAGE_SIZE} models a page)\n\n"
                    )
                    text += (
                        "**Note**: the breakdown below is a sample of the catalog, not the "
                        "complete provider list. A model missing from it is not unsupported - "
                        'use `search_ai_models(query="<model>")` or '
                        "`validate_model_provider(model=..., provider=...)` to check a specific "
                        "model before concluding it is unavailable.\n\n"
                    )
                else:
                    text += f"**Total Providers**: {len(provider_stats)}\n\n"

                count_label = "Models In This Sample" if is_sample else "Models Available"
                for provider, stats in sorted(provider_stats.items()):
                    text += f"## **{provider}**\n"
                    text += f"- **{count_label}**: {stats['count']}\n"

                    # Show sample models
                    sample_models = stats["models"][:3]
                    text += f"- **Sample Models**: {', '.join(sample_models)}"
                    if len(stats["models"]) > 3:
                        text += f" (and {len(stats['models']) - 3} more)"
                    text += "\n"

                    # Show features
                    if stats["features"]:
                        text += f"- **Features**: {', '.join(sorted(stats['features']))}\n"
                    text += "\n"

                text += '**💡 Tip**: Use `search_ai_models(query="<provider>")` to see all models from a specific provider\n'
                text += '**💡 Tip**: Use `validate_model_provider(model="<model>", provider="<provider>")` to check compatibility'

                return [TextContent(type="text", text=text)]
            else:
                return [
                    TextContent(
                        type="text",
                        text="❌ **No providers found**\n\nThe API response did not contain any models.",
                    )
                ]

        except ReveniumAPIError as e:
            raise api_error_refusal(e, "getting supported providers") from e

    async def _bounded_catalog_advisory(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> str:
        """The catalog advisory for an already-stored transaction, or nothing if it is slow."""
        try:
            return await asyncio.wait_for(
                self._catalog_advisory(client, arguments),
                timeout=_LIVE_SUBMIT_CATALOG_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.debug("Catalog check after a live submit timed out")
            return ""

    async def _exact_catalog_entries(
        self, client: ReveniumClient, model: str
    ) -> Optional[List[Dict[str, Any]]]:
        """Catalog rows whose whole name is `model`, or None when the catalog cannot be read.

        exactMatch makes the platform compare the whole name instead of running
        a substring search, whose first page can miss a name many others
        contain (gpt-5 matches hundreds of rows). Only a search envelope with
        no `_embedded` block is an empty match (the platform's empty HAL page);
        an `_embedded` block without the model collection is unreadable.
        """
        response: Any = await client.search_ai_models(
            query=model, page=0, size=100, exactMatch=True
        )
        if not isinstance(response, dict):
            return None
        if _classify_ai_model_envelope(response) == _AI_MODEL_ENVELOPE_ABSENT:
            return []
        embedded = response["_embedded"]
        found = embedded.get("aIModelResourceList") if isinstance(embedded, dict) else None
        if not isinstance(found, list):
            return None
        # `or ""` rather than a get() default: the catalog can carry a row with
        # an explicit null name, and the default only covers a missing key.
        return [
            entry
            for entry in found
            if isinstance(entry, dict) and (entry.get("name") or "").lower() == model.lower()
        ]

    async def _catalog_advisory(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> str:
        """Check a submission payload's model/provider pair against the catalog.

        The single catalog check behind the `validate` action and
        `submit_ai_transaction`, dry run and live, so no two of them can return
        different verdicts for the same payload. It answers the same
        question `validate_model_provider` answers: is there a catalog entry
        with this model name, and does one of them carry this provider.

        Advisory only: it never flips the verdict - the submit path deliberately
        accepts models the catalog has not listed yet - and a catalog that
        cannot be read produces no warning, so an outage is never reported as a
        bad model name. Returns an empty string when there is nothing to say.

        A non-empty return means the pair is unpriced: the live submit appends
        `_UNPRICED_SUBMIT_NOTE` (stored at $0.00) to it, so only return text
        for a model/provider pair the catalog cannot price.
        """
        model = arguments.get("model")
        if not isinstance(model, str) or not model.strip():
            return ""

        try:
            name_matches = await self._exact_catalog_entries(client, model)
        except Exception as exc:  # pragma: no cover - advisory lookup only
            logger.debug(f"Catalog check for '{model}' failed: {exc}")
            return ""
        if name_matches is None:
            # The catalog could not be read. Stay quiet rather than blame the
            # model name for a service problem.
            return ""

        provider = arguments.get("provider")
        provider_text = provider if isinstance(provider, str) and provider.strip() else "<provider>"
        check_call = (
            f'`validate_model_provider(model="{model}", provider="{provider_text}")`'
        )

        if not name_matches:
            return (
                f"\n\n**Warning**: `{model}` is not in the AI model catalog for this "
                "tenant, so the model/provider pair is unverified and its cost cannot "
                f"be calculated accurately. Run {check_call} and correct the name "
                "before metering it."
            )

        if not isinstance(provider, str) or not provider.strip():
            # No provider to compare - the name is in the catalog, nothing to say.
            return ""

        catalog_providers = _catalog_providers(name_matches)
        if any(p.lower() == provider.lower() for p in catalog_providers):
            return ""

        # The name is priced, but not for this provider. validate_model_provider
        # rejects exactly this pair, so staying silent here would put the two
        # validators back in disagreement.
        listed = ", ".join(f"`{p}`" for p in sorted(catalog_providers)) or "no provider"
        return (
            f"\n\n**Warning**: the AI model catalog carries `{model}`, but not for "
            f"provider `{provider}` - it lists {listed}. The pair is unpriced, so its "
            f"cost cannot be calculated accurately. Run {check_call} and correct the "
            "provider before metering it."
        )

    async def _closest_model_matches(
        self, client: ReveniumClient, model: str, limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Best-effort did-you-mean candidates for a model name nothing matched.

        One extra catalog search on the leading segment of the name (the model
        family, e.g. `gpt` from `gpt-4oo`), which is where the common typo
        lives. Returns an empty list rather than raising: the caller is already
        reporting a not-found result and must not turn a suggestion lookup into
        a failure.
        """
        prefix = re.split(r"[-_.:/ ]", model.strip(), maxsplit=1)[0]
        if len(prefix) < 3 or prefix.lower() == model.strip().lower():
            return []

        try:
            response = await client.search_ai_models(query=prefix, page=0, size=limit)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug(f"Closest-match lookup for '{model}' failed: {exc}")
            return []

        envelope: Any = response
        if not isinstance(envelope, dict):
            return []
        embedded = envelope.get("_embedded")
        if not isinstance(embedded, dict):
            return []
        candidates = embedded.get("aIModelResourceList") or []
        return [c for c in candidates if isinstance(c, dict)][:limit]

    async def _handle_validate_model_provider(
        self,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle validate model provider action."""
        try:
            model = arguments.get("model")
            provider = arguments.get("provider")

            if not model or not provider:
                missing_params = []
                if not model:
                    missing_params.append("model")
                if not provider:
                    missing_params.append("provider")

                raise ToolError(
                    message=f"Missing required parameters: {', '.join(missing_params)}",
                    error_code=ErrorCodes.MISSING_PARAMETER,
                    field="parameters",
                    value={"model": model, "provider": provider},
                    suggestions=[
                        "Provide both model and provider parameters",
                        "Use search_ai_models() to find valid model names",
                        "Use get_supported_providers() to see available providers",
                        "Model and provider must match supported combinations",
                    ],
                    examples={
                        "usage": 'validate_model_provider(model="<model>", provider="<provider>")',
                        "openai_example": 'validate_model_provider(model="gpt-4o", provider="openai")',
                        "anthropic_example": 'validate_model_provider(model="claude-3-sonnet-20240229", provider="anthropic")',
                        "microsoft_example": 'validate_model_provider(model="gpt-4o", provider="microsoft")',
                    },
                )

            client = await self.get_client(ctx=ctx)

            # exactMatch makes the server compare the whole model name
            # case-insensitively instead of running a substring search. The
            # provider is still compared below: the name alone matching would
            # greenlight a gpt-4o/ANTHROPIC pairing the catalog never prices.
            response = await client.search_ai_models(
                query=model, page=0, size=100, exactMatch=True
            )
            embedded = response.get("_embedded") if isinstance(response, dict) else None
            if not (isinstance(embedded, dict) and embedded.get("aIModelResourceList")):
                # No model carries that exact name. Re-run as a substring search
                # so the "did you mean" branch below still has candidates.
                response = await client.search_ai_models(query=model, page=0, size=100)

            # A well-formed envelope that carries no models is an empty catalog
            # match - a model name nobody has - not a retrieval failure. Only a
            # response that is not a search envelope at all means the models
            # service could not be read; that is the one case the
            # retrieval-failure text belongs to.
            envelope: Any = response
            if not isinstance(envelope, dict):
                raise_refusal(
                    "❌ **Validation failed**\n\nUnable to retrieve models from API for validation.",
                    error_code=ErrorCodes.API_ERROR,
                )

            embedded = envelope.get("_embedded")
            models: List[Dict[str, Any]] = []
            if isinstance(embedded, dict):
                models = embedded.get("aIModelResourceList") or []

            exact_match = None
            partial_matches = []

            for api_model in models:
                api_model_name = (api_model.get("name") or "").lower()
                api_provider = (api_model.get("provider") or "").lower()

                if api_model_name == model.lower() and api_provider == provider.lower():
                    exact_match = api_model
                    break
                elif api_model_name == model.lower() or api_provider == provider.lower():
                    partial_matches.append(api_model)

            if exact_match:
                text = "✅ **Valid Model/Provider Combination**\n\n"
                text += f"**Model**: {exact_match.get('name')}\n"
                text += f"**Provider**: {exact_match.get('provider')}\n"
                text += f"**Model ID**: {exact_match.get('id')}\n\n"
                text += "**Cost Information**:\n"
                text += f"- Input: {_format_price_per_token(exact_match.get('inputCostPerToken'))}\n"
                text += f"- Output: {_format_price_per_token(exact_match.get('outputCostPerToken'))}\n"
                text += _context_price_bands(exact_match) + "\n"
                text += "**✅ Ready for metering transactions**"

                return [TextContent(type="text", text=text)]

            elif partial_matches:
                text = "❌ **Invalid Model/Provider Combination**\n\n"
                text += f"**Requested**: {model} ({provider})\n\n"
                text += "**Did you mean one of these?**\n"

                for match in partial_matches[:5]:
                    text += f"- **{match.get('name')}** ({match.get('provider')})\n"

                text += f'\n**💡 Tip**: Use `search_ai_models(query="{model}")` to see all matching models'

                return [TextContent(type="text", text=text)]

            else:
                # Reached both when the catalog returned candidates that match
                # neither the name nor the provider, and when it returned
                # nothing at all. Either way the model is not in the catalog:
                # say so, and name the model, rather than blaming the service.
                closest = (
                    list(models)[:5]
                    if models
                    else await self._closest_model_matches(client, model)
                )
                text = "❌ **Model/Provider Not Found**\n\n"
                text += f"**Requested**: {model} ({provider})\n\n"
                text += (
                    f"No model named `{model}` exists in the AI model catalog "
                    "for this tenant. The catalog was read successfully - this "
                    "is an unknown model name, not a service failure.\n\n"
                )
                if closest:
                    text += "**Closest catalog entries**:\n"
                    for candidate in closest:
                        text += (
                            f"- **{candidate.get('name')}** "
                            f"({candidate.get('provider')})\n"
                        )
                    text += "\n"
                text += "**Suggestions**:\n"
                text += "- Use `list_ai_models()` to see all available models\n"
                text += "- Use `get_supported_providers()` to see all providers\n"
                text += "- Check spelling and try again"

                return [TextContent(type="text", text=text)]


        except ReveniumAPIError as e:
            raise api_error_refusal(e, "validating model/provider") from e

    async def _handle_estimate_transaction_cost(
        self,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle estimate transaction cost action."""
        try:
            model = arguments.get("model")
            provider = arguments.get("provider")
            input_tokens = arguments.get("input_tokens", 0)
            output_tokens = arguments.get("output_tokens", 0)

            if not model or not provider:
                missing_params = []
                if not model:
                    missing_params.append("model")
                if not provider:
                    missing_params.append("provider")

                raise create_structured_missing_parameter_error(
                    parameter_name=", ".join(missing_params),
                    action="estimate_transaction_cost",
                    examples={
                        "usage": 'estimate_transaction_cost(model="<model>", provider="<provider>", input_tokens=1000, output_tokens=500)',
                        "openai_example": 'estimate_transaction_cost(model="gpt-4o", provider="OPENAI", input_tokens=1500, output_tokens=800)',
                        "anthropic_example": 'estimate_transaction_cost(model="claude-3-sonnet-20240229", provider="ANTHROPIC", input_tokens=2000, output_tokens=1200)',
                    },
                )

            try:
                input_tokens = int(input_tokens)
                output_tokens = int(output_tokens)
            except (ValueError, TypeError):
                raise create_structured_validation_error(
                    message="Token counts must be valid integers",
                    field="token_counts",
                    value={
                        "input_tokens": arguments.get("input_tokens"),
                        "output_tokens": arguments.get("output_tokens"),
                    },
                    suggestions=[
                        "Provide positive integer values for input_tokens and output_tokens",
                        "Token counts must be greater than 0",
                        "Use numeric values without quotes or decimal points",
                    ],
                    examples={
                        "valid_usage": 'estimate_transaction_cost(model="gpt-4o", provider="OPENAI", input_tokens=1500, output_tokens=800)',
                        "valid_tokens": {"input_tokens": 1500, "output_tokens": 800},
                        "invalid_tokens": {"input_tokens": "1500", "output_tokens": "800.5"},
                    },
                )

            client = await self.get_client(ctx=ctx)
            name_matches = await self._exact_catalog_entries(client, model)
            if name_matches is None:
                raise_refusal(
                    "❌ **Cost estimation failed**\n\nUnable to retrieve model pricing from API.",
                    error_code=ErrorCodes.API_ERROR,
                )
            target_model = next(
                (
                    entry
                    for entry in name_matches
                    if (entry.get("provider") or "").lower() == provider.lower()
                ),
                None,
            )
            if target_model is None:
                raise_refusal(
                    _unpriced_estimate_refusal(self.tool_name, model, provider, name_matches),
                    error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                    field="model",
                    value=model,
                )
            return [
                TextContent(
                    type="text",
                    text=_format_cost_estimate(target_model, input_tokens, output_tokens),
                )
            ]

        except ReveniumAPIError as e:
            raise api_error_refusal(e, "estimating transaction cost") from e

    async def _handle_get_examples(
        self, arguments: Optional[Dict[str, Any]] = None
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get examples action with comprehensive financial services examples and integration code templates."""
        if arguments is None:
            arguments = {}

        example_type = arguments.get("example_type", "default")
        language = arguments.get("language", "python")

        # Handle integration code examples
        if example_type == "integration_code":
            return await self._handle_integration_code_examples(language)

        if not auth_mode.usage_submission_available():
            return [TextContent(type="text", text=_examples_without_submission())]

        # Default examples (existing functionality)
        return [
            TextContent(
                type="text",
                text="# **AI Metering Examples**\n\n"
                "## **Financial Services Use Cases (Realistic Examples)**\n\n"
                "### **1. Portfolio Risk Analysis - Basic Transaction**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "gpt-4o",\n'
                '  "provider": "openai",\n'
                '  "input_tokens": 3247,\n'
                '  "output_tokens": 1856,\n'
                '  "duration_ms": 4250,\n'
                '  "organization_name": "stratton-oakmont-financial",\n'
                '  "task_type": "portfolio_risk_analysis",\n'
                '  "agent": "QuantAnalyst_AI_v2.1",\n'
                '  "response_quality_score": 0.94\n'
                "}\n"
                "```\n\n"
                "### **2. Market Sentiment Analysis - With Subscriber Attribution**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "gpt-4o",\n'
                '  "provider": "openai",\n'
                '  "input_tokens": 4125,\n'
                '  "output_tokens": 2340,\n'
                '  "duration_ms": 5800,\n'
                '  "organization_name": "stratton-oakmont-financial",\n'
                '  "task_type": "market_sentiment_analysis",\n'
                '  "agent": "MarketIntel_AI_v3.2",\n'
                '  "subscriber": {\n'
                '    "id": "sub_so_trading_001",\n'
                '    "email": "trading.desk@strattonoakmont.com",\n'
                '    "credential": {\n'
                '      "name": "api_key_trading_platform"\n'
                "    }\n"
                "  },\n"
                '  "trace_id": "conv_market_analysis_20250616",\n'
                '  "response_quality_score": 0.91\n'
                "}\n"
                "```\n\n"
                "### **3. Algorithmic Trading Strategy - Comprehensive Enterprise Transaction**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "gpt-4o",\n'
                '  "provider": "openai",\n'
                '  "input_tokens": 5680,\n'
                '  "output_tokens": 3120,\n'
                '  "duration_ms": 7200,\n'
                '  "organization_name": "stratton-oakmont-financial",\n'
                '  "task_type": "algorithmic_trading_strategy",\n'
                '  "agent": "AlgoTrader_AI_v4.1",\n'
                '  "subscriber": {\n'
                '    "id": "sub_so_quant_team",\n'
                '    "email": "quant.team@strattonoakmont.com",\n'
                '    "credential": {\n'
                '      "name": "algo_trading_api_key"\n'
                "    }\n"
                "  },\n"
                '  "product_name": "trading_platform_v2",\n'
                '  "subscription_id": "sub_enterprise_trading",\n'
                '  "trace_id": "conv_financial_analysis",\n'
                '  "response_quality_score": 0.96,\n'
                '  "is_streamed": false,\n'
                '  "stop_reason": "END"\n'
                "}\n"
                "```\n\n"
                "## **Quick Start Examples (Basic Usage)**\n\n"
                "### **1. Simple OpenAI GPT-4 Transaction**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "gpt-4o",\n'
                '  "provider": "openai",\n'
                '  "input_tokens": 1500,\n'
                '  "output_tokens": 800,\n'
                '  "duration_ms": 2500\n'
                "}\n"
                "```\n\n"
                "### **2. Anthropic Claude Transaction**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "claude-3-5-sonnet-20241022",\n'
                '  "provider": "anthropic",\n'
                '  "input_tokens": 2000,\n'
                '  "output_tokens": 1200,\n'
                '  "duration_ms": 3500,\n'
                '  "cache_creation_tokens": 1024,\n'
                '  "cache_read_tokens": 4096\n'
                "}\n"
                "```\n\n"
                "### **3. Google Gemini Transaction**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "gemini-1.5-pro",\n'
                '  "provider": "google",\n'
                '  "input_tokens": 1000,\n'
                '  "output_tokens": 600,\n'
                '  "duration_ms": 1800\n'
                "}\n"
                "```\n\n"
                "## **Field Combination Examples (Tested & Working)**\n\n"
                "### **Basic + Organization Attribution**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "gpt-4o",\n'
                '  "provider": "openai",\n'
                '  "input_tokens": 1500,\n'
                '  "output_tokens": 800,\n'
                '  "duration_ms": 2500,\n'
                '  "organization_name": "acme-corp",\n'
                '  "task_type": "customer_support",\n'
                '  "agent": "SupportBot_v2.1"\n'
                "}\n"
                "```\n\n"
                "### **Quality Tracking + Streaming Metadata**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "gpt-4o",\n'
                '  "provider": "openai",\n'
                '  "input_tokens": 2500,\n'
                '  "output_tokens": 1200,\n'
                '  "duration_ms": 4000,\n'
                '  "response_quality_score": 0.92,\n'
                '  "is_streamed": true,\n'
                '  "stop_reason": "END",\n'
                '  "trace_id": "conv_quality_test_001"\n'
                "}\n"
                "```\n\n"
                "### **Full Enterprise Attribution (All Compatible Fields)**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "gpt-4o",\n'
                '  "provider": "openai",\n'
                '  "input_tokens": 3500,\n'
                '  "output_tokens": 2000,\n'
                '  "duration_ms": 6000,\n'
                '  "organization_name": "enterprise-client",\n'
                '  "task_type": "data_analysis",\n'
                '  "agent": "DataAnalyst_AI_v3.0",\n'
                '  "product_name": "analytics_platform",\n'
                '  "subscription_id": "sub_enterprise_pro",\n'
                '  "trace_id": "conv_enterprise_session",\n'
                '  "response_quality_score": 0.95,\n'
                '  "is_streamed": false,\n'
                '  "stop_reason": "END"\n'
                "}\n"
                "```\n\n"
                "## **Subscriber Object Examples**\n"
                "```json\n"
                "// Minimal subscriber with just ID\n"
                '"subscriber": {\n'
                '  "id": "sub_12345"\n'
                "}\n\n"
                "// Subscriber with email only\n"
                '"subscriber": {\n'
                '  "email": "user@company.com"\n'
                "}\n\n"
                "// Full subscriber with credential\n"
                '"subscriber": {\n'
                '  "id": "sub_12345",\n'
                '  "email": "user@company.com",\n'
                '  "credential": {\n'
                '    "name": "api_token",\n'
                '    "value": "token_xyz789"\n'
                "  }\n"
                "}\n"
                "```\n\n"
                "## **Transaction Verification Examples**\n\n"
                "### **Standard Transaction Lookup (Recommended)**\n"
                "```json\n"
                "{\n"
                '  "action": "lookup_transactions",\n'
                '  "transaction_ids": ["tx_abc123"]\n'
                "}\n"
                "```\n\n"
                "### **Batch Transaction Lookup**\n"
                "```json\n"
                "{\n"
                '  "action": "lookup_transactions",\n'
                '  "transaction_ids": ["tx_abc123", "tx_def456"]\n'
                "}\n"
                "```\n\n"
                "### **Comprehensive Lookup (With Retries)**\n"
                "```json\n"
                "{\n"
                '  "action": "lookup_transactions",\n'
                '  "transaction_ids": ["tx_abc123"],\n'
                '  "max_retries": 5,\n'
                '  "retry_interval": 20\n'
                "}\n"
                "```\n\n"
                "### **Batch Lookup with Custom Settings**\n"
                "```json\n"
                "{\n"
                '  "action": "lookup_transactions",\n'
                '  "transaction_ids": ["tx_abc123", "tx_def456"],\n'
                '  "search_page_range": 10\n'
                "}\n"
                "```\n\n"
                "### **Lookup with Custom Settings**\n"
                "```json\n"
                "{\n"
                '  "action": "lookup_transactions",\n'
                '  "transaction_ids": ["tx_abc123"],\n'
                '  "max_retries": 5,\n'
                '  "early_termination": true\n'
                "}\n"
                "```\n\n"
                "### **Performance Optimized Lookup**\n"
                "```json\n"
                "{\n"
                '  "action": "lookup_transactions",\n'
                '  "transaction_ids": ["tx_abc123"],\n'
                '  "page_size": 100,\n'
                '  "search_page_range": 2\n'
                "}\n"
                "```\n"
                "*Searches up to 2 pages; the server filters by id, so the match is normally on the first*\n\n"
                "### **Comprehensive Historical Lookup**\n"
                "```json\n"
                "{\n"
                '  "action": "lookup_transactions",\n'
                '  "transaction_ids": ["tx_abc123"],\n'
                '  "page_size": 100,\n'
                '  "search_page_range": 10,\n'
                '  "max_retries": 5\n'
                "}\n"
                "```\n"
                f"*Searches up to {_LOOKUP_MAX_PAGES * _LOOKUP_MAX_PAGE_SIZE:,} transactions ({_LOOKUP_MAX_PAGES} pages × {_LOOKUP_MAX_PAGE_SIZE:,}), the most one lookup searches*\n\n"
                "**🚀 Performance Notes:**\n"
                f"- **Server-side filtering**: The lookup filters by transaction id on the server and searches at most {_LOOKUP_MAX_PAGES} pages\n"
                f"- **Batches**: Up to {_LOOKUP_MAX_IDS} ids per call, all searched together once per round, with one pause between rounds\n"
                f"- **Maximum efficiency**: {_LOOKUP_MAX_PAGE_SIZE} transactions per API call (the platform's page cap)\n"
                "- **Smart search**: Early termination when transactions found\n"
                "- **Historical coverage**: Comprehensive search across transaction history\n\n"
                "## **Pagination Performance Guide**\n\n"
                "### **Quick Searches (Recent Transactions)**\n"
                "**Use Case**: Looking for transactions from last few minutes/hours\n"
                "**Parameters**: `page_size: 50-100`, `search_page_range: 2-5`\n"
                "**Example**: `page_size: 100, search_page_range: 3` = 300 transactions\n"
                "**Performance**: Fast response, minimal API calls\n\n"
                "### **Standard Searches (Recent Days)**\n"
                "**Use Case**: Looking for transactions from last few days\n"
                "**Parameters**: `page_size: 100`, `search_page_range: 5`\n"
                "**Example**: `page_size: 100, search_page_range: 5` = 500 transactions\n"
                "**Performance**: Balanced speed and coverage\n\n"
                "### **Comprehensive Searches (Historical)**\n"
                "**Use Case**: Deep historical lookup or large-scale verification\n"
                f"**Parameters**: `page_size: {_LOOKUP_MAX_PAGE_SIZE}`, `search_page_range: {_LOOKUP_MAX_PAGES}` (the limits)\n"
                f"**Example**: `page_size: {_LOOKUP_MAX_PAGE_SIZE}, search_page_range: {_LOOKUP_MAX_PAGES}` = {_LOOKUP_MAX_PAGES * _LOOKUP_MAX_PAGE_SIZE:,} transactions\n"
                "**Performance**: Maximum coverage, optimal API efficiency\n\n"
                "## **Transaction Lookup and Status**\n\n"
                "### **Single Transaction Lookup (Recommended)**\n"
                "```json\n"
                "{\n"
                '  "action": "lookup_transactions",\n'
                '  "transaction_ids": ["tx_abc123def456"]\n'
                "}\n"
                "```\n\n"
                "### **Quick Recent Transaction Lookup (Performance Optimized)**\n"
                "```json\n"
                "{\n"
                '  "action": "lookup_transactions",\n'
                '  "transaction_ids": ["tx_abc123def456"],\n'
                '  "page_size": 100,\n'
                '  "search_page_range": 5\n'
                "}\n"
                "```\n"
                "*Searches up to 5 pages; the server filters by id, so the match is normally on the first*\n\n"
                "### **Widest Transaction Search**\n"
                "```json\n"
                "{\n"
                '  "action": "lookup_transactions",\n'
                '  "transaction_ids": ["tx_abc123def456"],\n'
                '  "page_size": 100,\n'
                f'  "search_page_range": {_LOOKUP_MAX_PAGES},\n'
                '  "early_termination": true\n'
                "}\n"
                "```\n"
                f"*Searches pages 0-{_LOOKUP_MAX_PAGES - 1} (up to {_LOOKUP_MAX_PAGES * _LOOKUP_MAX_PAGE_SIZE:,} transactions, the most one lookup searches) with early termination. "
                "The lookup filters by transaction id on the server, so the first page normally holds the match. "
                "A range that starts past page 0, such as [20, 29], skips that page and answers Not Found for a transaction that exists.*\n\n"
                "### **Check Local Transaction Status**\n"
                "```json\n"
                "{\n"
                '  "action": "get_transaction_status",\n'
                '  "transaction_id": "tx_abc123def456"\n'
                "}\n"
                "```\n\n"
                "### **Field Analysis of Recent Transactions**\n"
                "```json\n"
                "{\n"
                '  "action": "analyze_recent_transactions",\n'
                '  "page_size": 50\n'
                "}\n"
                "```\n"
                "*Reports which fields the reporting API is actually returning across the 50 most\n"
                "recent transactions, with sample values and a `subscriber` / `credential`\n"
                "breakdown - a data-quality check on attribution, not a spend report*\n\n"
                "## **AI Models Discovery**\n\n"
                "### **List Available Models**\n"
                "```json\n"
                "{\n"
                '  "action": "list_ai_models",\n'
                '  "page": 0,\n'
                '  "size": 20\n'
                "}\n"
                "```\n"
                "*Each model reports `Price pinned` - `yes` (with the reason) when a\n"
                "platform-curated override pins its prices instead of tracking the upstream\n"
                "price list, `no` when it tracks upstream, `unavailable` when the server does\n"
                "not report the flag. Read-only: pins are set by a platform operator, not\n"
                "through this tool*\n\n"
                "### **Search for Specific Models**\n"
                "```json\n"
                "{\n"
                '  "action": "search_ai_models",\n'
                '  "query": "gpt"\n'
                "}\n"
                "```\n\n"
                "### **Validate Model/Provider Combination**\n"
                "```json\n"
                "{\n"
                '  "action": "validate_model_provider",\n'
                '  "model": "gpt-4",\n'
                '  "provider": "OPENAI"\n'
                "}\n"
                "```\n\n"
                "### **Estimate Transaction Cost**\n"
                "```json\n"
                "{\n"
                '  "action": "estimate_transaction_cost",\n'
                '  "model": "gpt-4",\n'
                '  "provider": "OPENAI",\n'
                '  "input_tokens": 1500,\n'
                '  "output_tokens": 800\n'
                "}\n"
                "```\n\n"
                "## **🕒 Timestamp Usage Examples**\n\n"
                "### **Auto-Populated Timestamps (Recommended)**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "gpt-4",\n'
                '  "provider": "OPENAI",\n'
                '  "input_tokens": 1500,\n'
                '  "output_tokens": 800,\n'
                '  "duration_ms": 2500\n'
                "  // Timestamps auto-generated: request_time, response_time, completion_start_time\n"
                "  // time_to_first_token auto-calculated from duration_ms\n"
                "}\n"
                "```\n\n"
                "### **Explicit Timestamp Control (External Integration)**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "claude-3-sonnet-20240229",\n'
                '  "provider": "ANTHROPIC",\n'
                '  "input_tokens": 2000,\n'
                '  "output_tokens": 1200,\n'
                '  "duration_ms": 3500,\n'
                '  "request_time": "2025-03-02T15:30:45.123Z",\n'
                '  "response_time": "2025-03-02T15:30:48.623Z",\n'
                '  "completion_start_time": "2025-03-02T15:30:45.623Z",\n'
                '  "time_to_first_token": 500\n'
                "}\n"
                "```\n\n"
                "### **Mixed Approach (Some Explicit, Some Auto)**\n"
                "```json\n"
                "{\n"
                '  "action": "submit_ai_transaction",\n'
                '  "model": "gemini-pro",\n'
                '  "provider": "GOOGLE",\n'
                '  "input_tokens": 1000,\n'
                '  "output_tokens": 600,\n'
                '  "duration_ms": 1800,\n'
                '  "request_time": "2025-03-02T15:30:45.123Z"\n'
                "  // response_time = request_time + duration_ms, completion_start_time = request_time + time_to_first_token\n"
                "  // time_to_first_token will be auto-calculated (180ms)\n"
                "}\n"
                "```\n\n"
                "## **Usage Tips**\n\n"
                "1. **Always validate model/provider combinations** using `validate_model_provider()` before submitting transactions\n"
                "2. **Use the subscriber object format** - the old separate fields are no longer supported\n"
                "3. **Include attribution metadata** for enterprise usage tracking\n"
                "4. **Lookup transactions** using `lookup_transactions()` to find and verify transactions\n"
                "5. **Use AI models discovery** to find supported models and get cost estimates\n"
                "6. **Timestamp auto-population** - Don't provide timestamps for real-time usage (recommended)\n"
                "7. **Explicit timestamps** - Only provide when integrating external systems or importing historical data\n"
                "8. **Timestamp format** - Must be ISO UTC with milliseconds ending in 'Z' (e.g., \"2025-03-02T15:30:45.123Z\")\n\n"
                "## **Complete Financial Services Workflow**\n\n"
                "```bash\n"
                "# 1. Discover available models for financial analysis\n"
                'search_ai_models(query="gpt-4")\n'
                "# Returns: List of GPT-4 models with providers and costs\n\n"
                "# 2. Validate model/provider combination\n"
                'validate_model_provider(model="gpt-4o", provider="openai")\n'
                '# Returns: {"valid": true, "cost_info": {"input_cost": 0.0000025, "output_cost": 0.00001}}\n\n'
                "# 3. Submit financial analysis transaction\n"
                "submit_ai_transaction(\n"
                '  model="gpt-4o", \n'
                '  provider="openai", \n'
                "  input_tokens=4125, \n"
                "  output_tokens=2340, \n"
                "  duration_ms=5800,\n"
                '  organization_name="stratton-oakmont-financial",\n'
                '  task_type="market_sentiment_analysis",\n'
                '  agent="MarketIntel_AI_v3.2",\n'
                '  subscriber={"id": "sub_so_trading_001", "email": "trading.desk@strattonoakmont.com"}\n'
                ")\n"
                '# Returns: {"transaction_id": "tx_9162844a6068", "status": "submitted"}\n\n'
                "# 4. Lookup and verify transaction (unified approach)\n"
                'lookup_transactions(transaction_ids=["tx_9162844a6068"])\n'
                '# Returns: {"results": [{"transaction_id": "tx_9162844a6068", "found": true, "source": "api"}], "summary": {"found_count": 1}}\n\n'
                "# 6. Check local transaction status (optional)\n"
                'get_transaction_status(transaction_id="tx_9162844a6068")\n'
                '# Returns: {"found": true, "verified": true, "model": "gpt-4o", "provider": "openai"}\n'
                "```\n\n"
                "## **Field Compatibility Guidelines**\n\n"
                "### **Safe Field Combinations (Tested)**\n"
                "- **Basic Required**: model, provider, input_tokens, output_tokens, duration_ms\n"
                "- **Organization Attribution**: + organization_name, task_type, agent\n"
                "- **Quality Tracking**: + response_quality_score, is_streamed, stop_reason\n"
                "- **Session Tracking**: + trace_id\n"
                "- **Billing Attribution**: + product_name, subscription_id, subscriber\n"
                "- **Timestamp Control**: + request_time, response_time, completion_start_time, time_to_first_token\n\n"
                "### **⚠️ Validation Rules**\n"
                "- **response_quality_score**: Must be 0.0-1.0\n"
                "- **is_streamed**: Boolean (true/false)\n"
                "- **Timestamps**: ISO UTC format ending in 'Z' (e.g., \"2025-06-16T15:30:45.123Z\")\n"
                "- **String fields**: Non-empty, max 500 characters, no special characters (<, >, \", ', &)\n"
                "- **Token counts**: `input_tokens` > 0, or 0 when `cache_read_tokens` "
                "or `cache_creation_tokens` is above 0; `output_tokens` >= 0 "
                "(zero is valid for embeddings and errored calls)\n"
                "- **Duration**: Milliseconds >= 0\n\n"
                "### **Integration Guide Examples**\n"
                "```bash\n"
                "# Get comprehensive implementation guidance\n"
                'get_integration_guide(language="python")     # Python integration with working code\n'
                'get_integration_guide(language="javascript") # JavaScript/Node.js with official packages\n'
                "```\n\n"
                "### **Troubleshooting Tips**\n"
                "- **Validation errors**: Use validate() action to test before submit_ai_transaction()\n"
                f"- **Missing transactions**: Increase wait_seconds (try 60-90s, at most {_LOOKUP_MAX_WAIT_SECONDS}) and max_retries (3-5, at most {_LOOKUP_MAX_ROUNDS})\n"
                "- **Field conflicts**: Check field compatibility matrix above\n"
                "- **Subscriber format**: Use new object structure, not individual fields\n"
                "- **Model/provider**: Always validate combination with validate_model_provider() first",
            )
        ]

    async def _handle_integration_code_examples(
        self, language: str
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle integration code examples for different programming languages."""
        if language.lower() == "python":
            return await self._get_python_integration_examples()
        elif language.lower() == "javascript":
            return await self._get_javascript_integration_examples()
        else:
            # Default to Python with language note
            return await self._get_python_integration_examples()

    async def _get_python_integration_examples(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Get Python integration code examples."""
        api_base_url = configured_api_base_url()
        return [
            TextContent(
                type="text",
                text="# 🐍 **Python Integration Code Examples**\n\n"
                "## **Complete Production-Ready Client**\n\n"
                "### **Basic Async Client with aiohttp**\n"
                "```python\n"
                "import os\n"
                "import asyncio\n"
                "import aiohttp\n"
                "import json\n"
                "from typing import Dict, Any, Optional, List\n"
                "from datetime import datetime\n"
                "import logging\n\n"
                "class ReveniumMeteringClient:\n"
                '    """Production-ready Revenium metering client with error handling."""\n'
                "    \n"
                "    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):\n"
                "        self.api_key = api_key or os.getenv('REVENIUM_API_KEY')\n"
                "        self.base_url = base_url or os.getenv('REVENIUM_BASE_URL', '" + api_base_url + "')\n"
                "        self.timeout = int(os.getenv('REVENIUM_TIMEOUT', '30'))\n"
                "        \n"
                "        if not self.api_key:\n"
                "            raise ValueError('REVENIUM_API_KEY environment variable or api_key parameter required')\n"
                "        \n"
                "        self.headers = {\n"
                "            'Authorization': f'Bearer {self.api_key}',\n"
                "            'x-api-key': self.api_key,\n"
                "            'Content-Type': 'application/json',\n"
                "            'User-Agent': 'ReveniumPythonClient/1.0.0'\n"
                "        }\n"
                "        \n"
                "        # Setup logging\n"
                "        self.logger = logging.getLogger(__name__)\n"
                "    \n"
                "    async def submit_transaction(self, transaction_data: Dict[str, Any]) -> Dict[str, Any]:\n"
                '        """Submit AI transaction with comprehensive error handling."""\n'
                "        url = f'{self.base_url}/meter/v2/ai/completions'\n"
                "        \n"
                "        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:\n"
                "            try:\n"
                "                async with session.post(url, json=transaction_data, headers=self.headers) as response:\n"
                "                    response_data = await response.json()\n"
                "                    \n"
                "                    if response.status == 201:\n"
                "                        self.logger.info(f'Transaction submitted: {response_data.get(\"transaction_id\")}')\n"
                "                        return response_data\n"
                "                    elif response.status == 400:\n"
                "                        raise ValidationError(f'Validation failed: {response_data.get(\"message\")}')\n"
                "                    elif response.status == 401:\n"
                "                        raise AuthenticationError('Invalid API key')\n"
                "                    elif response.status == 429:\n"
                "                        retry_after = int(response.headers.get('Retry-After', 60))\n"
                "                        raise RateLimitError(f'Rate limited. Retry after {retry_after} seconds')\n"
                "                    else:\n"
                "                        raise APIError(f'API Error {response.status}: {response_data}')\n"
                "                        \n"
                "            except aiohttp.ClientError as e:\n"
                "                raise ConnectionError(f'Network error: {e}')\n"
                "    \n"
                "    async def lookup_transactions(self, transaction_ids: List[str]) -> Dict[str, Any]:\n"
                '        """Unified transaction lookup with automatic optimization."""\n'
                "        url = f'{self.base_url}/profitstream/v2/api/sources/metrics/ai/completions'\n"
                "        params = {}\n"
                "        \n"
                "        if transaction_ids:\n"
                "            params['transaction_ids'] = ','.join(transaction_ids)\n"
                "        if since:\n"
                "            params['since'] = since\n"
                "        \n"
                "        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:\n"
                "            async with session.get(url, params=params, headers=self.headers) as response:\n"
                "                if response.status == 200:\n"
                "                    return await response.json()\n"
                "                else:\n"
                "                    error_data = await response.json()\n"
                "                    raise APIError(f'Verification failed {response.status}: {error_data}')\n\n"
                "# Custom exceptions\n"
                "class ReveniumError(Exception):\n"
                '    """Base exception for Revenium client errors."""\n'
                "    pass\n\n"
                "class ValidationError(ReveniumError):\n"
                '    """Raised when request validation fails."""\n'
                "    pass\n\n"
                "class AuthenticationError(ReveniumError):\n"
                '    """Raised when authentication fails."""\n'
                "    pass\n\n"
                "class RateLimitError(ReveniumError):\n"
                '    """Raised when rate limit is exceeded."""\n'
                "    pass\n\n"
                "class APIError(ReveniumError):\n"
                '    """Raised for general API errors."""\n'
                "    pass\n"
                "```\n\n"
                "## **Usage Examples**\n\n"
                "### **Basic Usage**\n"
                "```python\n"
                "import asyncio\n"
                "from revenium_client import ReveniumMeteringClient\n\n"
                "async def main():\n"
                "    # Initialize client\n"
                "    client = ReveniumMeteringClient()\n"
                "    \n"
                "    # Submit transaction\n"
                "    transaction = {\n"
                "        'model': 'gpt-4o',\n"
                "        'provider': 'openai',\n"
                "        'inputTokenCount': 1500,\n"
                "        'outputTokenCount': 800,\n"
                "        'requestDuration': 2500,\n"
                "        'requestTime': '2024-01-01T00:00:00Z',\n"
                "        'completionStartTime': '2024-01-01T00:00:01Z',\n"
                "        'responseTime': '2024-01-01T00:00:02Z',\n"
                "        'stopReason': 'stop',\n"
                "        'organizationName': 'my-org',\n"
                "        'taskType': 'text_generation'\n"
                "    }\n"
                "    \n"
                "    try:\n"
                "        result = await client.submit_transaction(transaction)\n"
                "        print(f'Success: {result[\"transaction_id\"]}')\n"
                "        \n"
                "        # Lookup transaction\n"
                "        lookup_result = await client.lookup_transactions([result['transaction_id']])\n"
                "        print(f'Lookup result: {lookup_result}')\n"
                "        \n"
                "    except ValidationError as e:\n"
                "        print(f'Validation error: {e}')\n"
                "    except RateLimitError as e:\n"
                "        print(f'Rate limited: {e}')\n"
                "        # Implement retry logic here\n"
                "    except Exception as e:\n"
                "        print(f'Error: {e}')\n\n"
                "if __name__ == '__main__':\n"
                "    asyncio.run(main())\n"
                "```\n\n"
                "### **Production Usage with Retry Logic**\n"
                "```python\n"
                "import asyncio\n"
                "import random\n"
                "from typing import Dict, Any\n\n"
                "async def submit_with_retry(client: ReveniumMeteringClient, \n"
                "                           transaction: Dict[str, Any], \n"
                "                           max_retries: int = 3) -> Dict[str, Any]:\n"
                '    """Submit transaction with exponential backoff retry."""\n'
                "    for attempt in range(max_retries):\n"
                "        try:\n"
                "            return await client.submit_transaction(transaction)\n"
                "        except RateLimitError as e:\n"
                "            if attempt == max_retries - 1:\n"
                "                raise\n"
                "            # Exponential backoff with jitter\n"
                "            delay = (2 ** attempt) + random.uniform(0, 1)\n"
                "            await asyncio.sleep(min(delay, 60))\n"
                "        except (ValidationError, AuthenticationError):\n"
                "            # Don't retry validation or auth errors\n"
                "            raise\n"
                "        except Exception as e:\n"
                "            if attempt == max_retries - 1:\n"
                "                raise\n"
                "            await asyncio.sleep(2 ** attempt)\n\n"
                "async def batch_submit_transactions(client: ReveniumMeteringClient,\n"
                "                                  transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:\n"
                '    """Submit multiple transactions concurrently."""\n'
                "    semaphore = asyncio.Semaphore(10)  # Limit concurrent requests\n"
                "    \n"
                "    async def submit_one(transaction):\n"
                "        async with semaphore:\n"
                "            return await submit_with_retry(client, transaction)\n"
                "    \n"
                "    tasks = [submit_one(tx) for tx in transactions]\n"
                "    return await asyncio.gather(*tasks, return_exceptions=True)\n"
                "```\n\n"
                "### **Environment Setup**\n"
                "```bash\n"
                "# .env file\n"
                "REVENIUM_API_KEY=rev_your_api_key_here\n"
                "REVENIUM_BASE_URL=" + api_base_url + "\n"
                "REVENIUM_TIMEOUT=30\n"
                "```\n\n"
                "```bash\n"
                "# Install dependencies\n"
                "pip install aiohttp python-dotenv\n"
                "```\n\n"
                "**💡 Next Steps**: Use `get_authentication_details()` for complete setup guidance\n",
            )
        ]

    async def _get_javascript_integration_examples(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Get JavaScript integration code examples."""
        api_base_url = configured_api_base_url()
        return [
            TextContent(
                type="text",
                text="# **JavaScript/Node.js Integration Examples**\n\n"
                "## **Complete Production-Ready Client**\n\n"
                "### **Modern ES6+ Client with fetch**\n"
                "```javascript\n"
                "const fetch = require('node-fetch'); // npm install node-fetch\n"
                "const { performance } = require('perf_hooks');\n\n"
                "class ReveniumMeteringClient {\n"
                "    constructor(apiKey = null, baseUrl = null) {\n"
                "        this.apiKey = apiKey || process.env.REVENIUM_API_KEY;\n"
                "        this.baseUrl = baseUrl || process.env.REVENIUM_BASE_URL || '" + api_base_url + "';\n"
                "        this.timeout = parseInt(process.env.REVENIUM_TIMEOUT || '30000');\n"
                "        \n"
                "        if (!this.apiKey) {\n"
                "            throw new Error('REVENIUM_API_KEY environment variable or apiKey parameter required');\n"
                "        }\n"
                "        \n"
                "        this.headers = {\n"
                "            'Authorization': `Bearer ${this.apiKey}`,\n"
                "            'x-api-key': this.apiKey,\n"
                "            'Content-Type': 'application/json',\n"
                "            'User-Agent': 'ReveniumNodeClient/1.0.0'\n"
                "        };\n"
                "    }\n"
                "    \n"
                "    async submitTransaction(transactionData) {\n"
                "        const url = `${this.baseUrl}/meter/v2/ai/completions`;\n"
                "        \n"
                "        try {\n"
                "            const controller = new AbortController();\n"
                "            const timeoutId = setTimeout(() => controller.abort(), this.timeout);\n"
                "            \n"
                "            const response = await fetch(url, {\n"
                "                method: 'POST',\n"
                "                headers: this.headers,\n"
                "                body: JSON.stringify(transactionData),\n"
                "                signal: controller.signal\n"
                "            });\n"
                "            \n"
                "            clearTimeout(timeoutId);\n"
                "            const responseData = await response.json();\n"
                "            \n"
                "            if (response.status === 201) {\n"
                "                console.log(`Transaction submitted: ${responseData.transaction_id}`);\n"
                "                return responseData;\n"
                "            } else if (response.status === 400) {\n"
                "                throw new ValidationError(`Validation failed: ${responseData.message}`);\n"
                "            } else if (response.status === 401) {\n"
                "                throw new AuthenticationError('Invalid API key');\n"
                "            } else if (response.status === 429) {\n"
                "                const retryAfter = parseInt(response.headers.get('Retry-After') || '60');\n"
                "                throw new RateLimitError(`Rate limited. Retry after ${retryAfter} seconds`);\n"
                "            } else {\n"
                "                throw new APIError(`API Error ${response.status}: ${JSON.stringify(responseData)}`);\n"
                "            }\n"
                "            \n"
                "        } catch (error) {\n"
                "            if (error.name === 'AbortError') {\n"
                "                throw new Error(`Request timeout after ${this.timeout}ms`);\n"
                "            }\n"
                "            throw error;\n"
                "        }\n"
                "    }\n"
                "    \n"
                "    async verifyTransactions(transactionIds = null, since = null) {\n"
                "        const url = new URL(`${this.baseUrl}/profitstream/v2/api/sources/metrics/ai/completions`);\n"
                "        \n"
                "        if (transactionIds) {\n"
                "            url.searchParams.append('transaction_ids', transactionIds.join(','));\n"
                "        }\n"
                "        if (since) {\n"
                "            url.searchParams.append('since', since);\n"
                "        }\n"
                "        \n"
                "        const response = await fetch(url.toString(), {\n"
                "            method: 'GET',\n"
                "            headers: this.headers\n"
                "        });\n"
                "        \n"
                "        if (response.status === 200) {\n"
                "            return await response.json();\n"
                "        } else {\n"
                "            const errorData = await response.json();\n"
                "            throw new APIError(`Verification failed ${response.status}: ${JSON.stringify(errorData)}`);\n"
                "        }\n"
                "    }\n"
                "}\n\n"
                "// Custom error classes\n"
                "class ReveniumError extends Error {\n"
                "    constructor(message) {\n"
                "        super(message);\n"
                "        this.name = this.constructor.name;\n"
                "    }\n"
                "}\n\n"
                "class ValidationError extends ReveniumError {}\n"
                "class AuthenticationError extends ReveniumError {}\n"
                "class RateLimitError extends ReveniumError {}\n"
                "class APIError extends ReveniumError {}\n\n"
                "module.exports = {\n"
                "    ReveniumMeteringClient,\n"
                "    ValidationError,\n"
                "    AuthenticationError,\n"
                "    RateLimitError,\n"
                "    APIError\n"
                "};\n"
                "```\n\n"
                "## **Usage Examples**\n\n"
                "### **Basic Usage**\n"
                "```javascript\n"
                "const { ReveniumMeteringClient } = require('./revenium-client');\n\n"
                "async function main() {\n"
                "    try {\n"
                "        // Initialize client\n"
                "        const client = new ReveniumMeteringClient();\n"
                "        \n"
                "        // Submit transaction\n"
                "        const transaction = {\n"
                "            model: 'gpt-4o',\n"
                "            provider: 'openai',\n"
                "            inputTokenCount: 1500,\n"
                "            outputTokenCount: 800,\n"
                "            requestDuration: 2500,\n"
                "            requestTime: '2024-01-01T00:00:00Z',\n"
                "            completionStartTime: '2024-01-01T00:00:01Z',\n"
                "            responseTime: '2024-01-01T00:00:02Z',\n"
                "            stopReason: 'stop',\n"
                "            organizationName: 'my-org',\n"
                "            taskType: 'text_generation'\n"
                "        };\n"
                "        \n"
                "        const result = await client.submitTransaction(transaction);\n"
                "        console.log(`Success: ${result.transaction_id}`);\n"
                "        \n"
                "        // Verify transaction\n"
                "        const verification = await client.verifyTransactions([result.transaction_id]);\n"
                "        console.log('Verified:', verification);\n"
                "        \n"
                "    } catch (error) {\n"
                "        if (error instanceof ValidationError) {\n"
                "            console.error('Validation error:', error.message);\n"
                "        } else if (error instanceof RateLimitError) {\n"
                "            console.error('Rate limited:', error.message);\n"
                "        } else {\n"
                "            console.error('Error:', error.message);\n"
                "        }\n"
                "    }\n"
                "}\n\n"
                "main().catch(console.error);\n"
                "```\n\n"
                "### **Environment Setup**\n"
                "```bash\n"
                "# .env file\n"
                "REVENIUM_API_KEY=rev_your_api_key_here\n"
                "REVENIUM_BASE_URL=" + api_base_url + "\n"
                "REVENIUM_TIMEOUT=30000\n"
                "```\n\n"
                "```bash\n"
                "# Install dependencies\n"
                "npm install node-fetch dotenv\n"
                "```\n\n"
                "**Next Steps**: Use `get_rate_limits()` for retry strategies\n",
            )
        ]

    async def _get_java_integration_examples(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Get Java integration code examples."""
        api_base_url = configured_api_base_url()
        return [
            TextContent(
                type="text",
                text="# **Java Integration Examples**\n\n"
                "## **Complete Production-Ready Client**\n\n"
                "### **Modern Java Client with HttpClient**\n"
                "```java\n"
                "import java.net.http.HttpClient;\n"
                "import java.net.http.HttpRequest;\n"
                "import java.net.http.HttpResponse;\n"
                "import java.net.URI;\n"
                "import java.time.Duration;\n"
                "import java.util.Map;\n"
                "import java.util.List;\n"
                "import java.util.Optional;\n"
                "import com.fasterxml.jackson.databind.ObjectMapper;\n"
                "import com.fasterxml.jackson.core.type.TypeReference;\n\n"
                "public class ReveniumMeteringClient {\n"
                "    private final String apiKey;\n"
                "    private final String baseUrl;\n"
                "    private final HttpClient httpClient;\n"
                "    private final ObjectMapper objectMapper;\n"
                "    private final Duration timeout;\n"
                "    \n"
                "    public ReveniumMeteringClient(String apiKey, String baseUrl) {\n"
                "        this.apiKey = Optional.ofNullable(apiKey)\n"
                '            .orElse(System.getenv("REVENIUM_API_KEY"));\n'
                "        this.baseUrl = Optional.ofNullable(baseUrl)\n"
                '            .orElse(Optional.ofNullable(System.getenv("REVENIUM_BASE_URL"))\n'
                '                .orElse("' + api_base_url + '"));\n'
                "        this.timeout = Duration.ofSeconds(\n"
                '            Integer.parseInt(Optional.ofNullable(System.getenv("REVENIUM_TIMEOUT"))\n'
                '                .orElse("30")));\n'
                "        \n"
                "        if (this.apiKey == null || this.apiKey.isEmpty()) {\n"
                "            throw new IllegalArgumentException(\n"
                '                "REVENIUM_API_KEY environment variable or apiKey parameter required");\n'
                "        }\n"
                "        \n"
                "        this.httpClient = HttpClient.newBuilder()\n"
                "            .connectTimeout(timeout)\n"
                "            .build();\n"
                "        this.objectMapper = new ObjectMapper();\n"
                "    }\n"
                "    \n"
                "    public Map<String, Object> submitTransaction(Map<String, Object> transactionData) \n"
                "            throws ReveniumException {\n"
                "        try {\n"
                "            String jsonBody = objectMapper.writeValueAsString(transactionData);\n"
                "            \n"
                "            HttpRequest request = HttpRequest.newBuilder()\n"
                '                .uri(URI.create(baseUrl + "/meter/v2/ai/completions"))\n'
                "                .timeout(timeout)\n"
                '                .header("Authorization", "Bearer " + apiKey)\n'
                '                .header("x-api-key", apiKey)\n'
                '                .header("Content-Type", "application/json")\n'
                '                .header("User-Agent", "ReveniumJavaClient/1.0.0")\n'
                "                .POST(HttpRequest.BodyPublishers.ofString(jsonBody))\n"
                "                .build();\n"
                "            \n"
                "            HttpResponse<String> response = httpClient.send(request, \n"
                "                HttpResponse.BodyHandlers.ofString());\n"
                "            \n"
                "            Map<String, Object> responseData = objectMapper.readValue(\n"
                "                response.body(), new TypeReference<Map<String, Object>>() {});\n"
                "            \n"
                "            switch (response.statusCode()) {\n"
                "                case 201:\n"
                '                    System.out.println("Transaction submitted: " + \n'
                '                        responseData.get("transaction_id"));\n'
                "                    return responseData;\n"
                "                case 400:\n"
                '                    throw new ValidationException("Validation failed: " + \n'
                '                        responseData.get("message"));\n'
                "                case 401:\n"
                '                    throw new AuthenticationException("Invalid API key");\n'
                "                case 429:\n"
                '                    String retryAfter = response.headers().firstValue("Retry-After")\n'
                '                        .orElse("60");\n'
                '                    throw new RateLimitException("Rate limited. Retry after " + \n'
                '                        retryAfter + " seconds");\n'
                "                default:\n"
                '                    throw new APIException("API Error " + response.statusCode() + \n'
                '                        ": " + response.body());\n'
                "            }\n"
                "            \n"
                "        } catch (Exception e) {\n"
                "            if (e instanceof ReveniumException) {\n"
                "                throw e;\n"
                "            }\n"
                '            throw new ReveniumException("Request failed: " + e.getMessage(), e);\n'
                "        }\n"
                "    }\n"
                "}\n\n"
                "// Custom exception classes\n"
                "public class ReveniumException extends Exception {\n"
                "    public ReveniumException(String message) {\n"
                "        super(message);\n"
                "    }\n"
                "    \n"
                "    public ReveniumException(String message, Throwable cause) {\n"
                "        super(message, cause);\n"
                "    }\n"
                "}\n\n"
                "public class ValidationException extends ReveniumException {\n"
                "    public ValidationException(String message) {\n"
                "        super(message);\n"
                "    }\n"
                "}\n\n"
                "public class AuthenticationException extends ReveniumException {\n"
                "    public AuthenticationException(String message) {\n"
                "        super(message);\n"
                "    }\n"
                "}\n\n"
                "public class RateLimitException extends ReveniumException {\n"
                "    public RateLimitException(String message) {\n"
                "        super(message);\n"
                "    }\n"
                "}\n\n"
                "public class APIException extends ReveniumException {\n"
                "    public APIException(String message) {\n"
                "        super(message);\n"
                "    }\n"
                "}\n"
                "```\n\n",
            )
        ]

    async def _handle_get_agent_summary(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get agent summary action with structured overview and clear call-to-action."""
        return [
            TextContent(
                type="text",
                text="# **AI Transaction Metering Management**\n\n"
                f"{self.public_tool_name} looks up previously submitted AI transactions, validates transaction data before submission, and gives the documentation for AI usage tracking and billing. "
                + submission_text(
                    f"Submitting an AI transaction to Revenium for metering is served by {public_tool_for(self.tool_name, 'submit_ai_transaction')}.\n\n",
                    f"{SUBMISSION_UNAVAILABLE_NOTE}\n\n",
                )
                + "## **Capabilities Overview**\n\n"
                "### **Core Operations**\n"
                + submission_text(
                    "• **Transaction Submission**: Submit AI usage data with comprehensive metadata for billing and attribution\n"
                )
                + "• **Transaction Lookup**: Find and verify previously submitted transactions with flexible search options\n"
                "• **Data Validation**: Validate transaction data and model/provider combinations before submission\n\n"
                "### **Discovery & Integration**\n"
                "• **AI Models Discovery**: Search and validate supported AI models and providers\n"
                "• **API Integration**: Get technical implementation guidance with code examples\n"
                "• **Field Documentation**: Access complete field specifications and validation rules\n\n"
                "### **Business & Compliance**\n"
                "• **Business Rules**: Understand critical validation requirements and compliance rules\n"
                "• **Enterprise Attribution**: Track usage by organization, product, and subscriber\n"
                "• **Quality Monitoring**: Monitor AI performance with quality scores and metrics\n\n"
                "## **Quick Start**\n"
                "```bash\n"
                "# 1. Validate model/provider combination\n"
                'validate_model_provider(model="gpt-4o", provider="openai")\n\n'
                + submission_text(
                    "# 2. Submit AI transaction\n"
                    'submit_ai_transaction(model="gpt-4o", provider="openai", input_tokens=1500, output_tokens=800, duration_ms=2500)\n\n',
                    "# 2. Check a transaction payload\n"
                    'validate(model="gpt-4o", provider="openai", input_tokens=1500, output_tokens=800, duration_ms=2500)\n\n',
                )
                + "# 3. Lookup transaction\n"
                'lookup_transactions(transaction_ids=["tx_abc123"])\n'
                "```\n\n"
                "## **Detailed Capabilities**\n"
                "For comprehensive guidance on specific workflows, use these focused capability actions:\n\n"
                "• **`get_submission_capabilities`** - Complete field specifications and submission examples\n"
                "• **`get_lookup_capabilities`** - Transaction lookup methods and optimization\n"
                "• **`get_integration_capabilities`** - API integration guide with code examples\n"
                "• **`get_validation_capabilities`** - Field validation rules and data format requirements\n"
                "• **`get_field_documentation`** - Complete field specifications and compatibility matrix\n"
                "• **`get_business_rules`** - Critical validation requirements and business logic\n\n"
                "**For more information on any of these capabilities, use the actions above.**"
            )
        ]

    async def _handle_parse_natural_language(
        self, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle natural language parsing for subscriber migration guidance and timestamp usage."""
        text = arguments.get("text", "").lower()
        description = arguments.get("description", "").lower()
        query = f"{text} {description}".strip()

        # Check for timestamp-related queries
        timestamp_indicators = [
            "timestamp",
            "time",
            "request_time",
            "response_time",
            "completion_start_time",
            "time_to_first_token",
            "auto populate",
            "auto-populate",
            "explicit time",
            "iso utc",
            "timestamp format",
            "external system",
            "integration testing",
            "historical data",
            "when to provide time",
            "timestamp validation",
        ]

        # Check for old subscriber format mentions in natural language
        old_format_indicators = [
            "subscriber_email",
            "subscriber_id",
            "subscriber_credential",
            "subscriber email",
            "subscriber id",
            "subscriber credential",
            "separate subscriber fields",
            "individual subscriber",
            "old subscriber format",
            "subscriber fields",
        ]

        detected_timestamp_query = any(indicator in query for indicator in timestamp_indicators)
        detected_old_format = any(indicator in query for indicator in old_format_indicators)

        if detected_timestamp_query:
            return [TextContent(type="text", text=_timestamp_guide())]
        elif detected_old_format:
            return [
                TextContent(
                    type="text",
                    text="⚠️ **SUBSCRIBER FORMAT MIGRATION REQUIRED** ⚠️\n\n"
                    "I detected you're asking about the old subscriber format. "
                    "The subscriber data structure has been updated!\n\n"
                    "**❌ Old format (no longer supported)**:\n"
                    "```json\n"
                    "{\n"
                    '  "subscriber_email": "user@company.com",\n'
                    '  "subscriber_id": "sub_12345",\n'
                    '  "subscriber_credential_name": "api_key",\n'
                    '  "subscriber_credential": "***YOUR_API_KEY***"\n'
                    "}\n"
                    "```\n\n"
                    "**✅ New format (required)**:\n"
                    "```json\n"
                    "{\n"
                    '  "subscriber": {\n'
                    '    "id": "sub_12345",\n'
                    '    "email": "user@company.com",\n'
                    '    "credential": {\n'
                    '      "name": "api_key",\n'
                    '      "value": "***YOUR_API_KEY***"\n'
                    "    }\n"
                    "  }\n"
                    "}\n"
                    "```\n\n"
                    "**Key Changes**:\n"
                    "• All subscriber data is now nested under a single `subscriber` object\n"
                    "• Credential information is nested under `subscriber.credential`\n"
                    "• All fields are optional within the subscriber object\n"
                    "• You can include just `id`, just `email`, or both with optional credential\n\n"
                    "**Migration Examples**:\n"
                    "```json\n"
                    "// Minimal - just ID\n"
                    '"subscriber": { "id": "sub_12345" }\n\n'
                    "// Email only\n"
                    '"subscriber": { "email": "user@company.com" }\n\n'
                    "// Full with credential\n"
                    '"subscriber": {\n'
                    '  "id": "sub_12345",\n'
                    '  "email": "user@company.com",\n'
                    '  "credential": {\n'
                    '    "name": "api_token",\n'
                    '    "value": "token_xyz"\n'
                    "  }\n"
                    "}\n"
                    "```\n\n"
                    "Use `get_examples()` to see complete transaction examples with the new format!",
                )
            ]
        else:
            return [
                TextContent(
                    type="text",
                    text="**Natural Language Processing**\n\n"
                    "I can help you understand the AI metering API structure, migration guidance, and timestamp handling.\n\n"
                    "**What I can help with**:\n"
                    "• Subscriber format migration (old → new structure)\n"
                    "• Timestamp field usage and validation\n"
                    "• Transaction parameter guidance\n"
                    "• API structure explanations\n"
                    "• Example generation\n\n"
                    "**Try asking about**:\n"
                    '• "How do I migrate subscriber_email to new format?"\n'
                    '• "What\'s the new subscriber structure?"\n'
                    '• "How do timestamps work in AI metering?"\n'
                    '• "When should I provide explicit timestamps?"\n'
                    '• "What\'s the timestamp format requirement?"\n'
                    '• "Show me transaction examples"\n'
                    '• "How do I submit AI transactions?"\n\n'
                    "Or use `get_examples()` and `get_capabilities()` for comprehensive documentation!",
                )
            ]

    # Metadata Provider Implementation
    async def _get_tool_capabilities(self) -> List[ToolCapability]:
        """Get metering tool capabilities."""
        submission = [_submission_capability()] if auth_mode.usage_submission_available() else []
        return [
            *submission,
            ToolCapability(
                name="Transaction Lookup by ID",
                description="Find specific transactions by their IDs. Requires transaction IDs and searches efficiently using session cache and API search.",
                parameters={
                    "transaction_ids": f"list (required) - Transaction IDs to lookup, at most {_LOOKUP_MAX_IDS} per call",
                    "max_retries": f"int (optional) - Search rounds for ids not visible yet (default: {_LOOKUP_DEFAULT_ROUNDS}, 1-{_LOOKUP_MAX_ROUNDS})",
                    "retry_interval": f"int (optional) - Seconds between search rounds (default: {_LOOKUP_DEFAULT_RETRY_INTERVAL}, 0-{_LOOKUP_MAX_RETRY_INTERVAL})",
                    "wait_seconds": f"int (optional) - Most seconds of waiting between searches; turns polling on (0-{_LOOKUP_MAX_WAIT_SECONDS})",
                    "search_page_range": f"int|array (optional) - Pages to search (default: {_LOOKUP_DEFAULT_PAGES}, at most {_LOOKUP_MAX_PAGES})",
                    "page_size": f"int (optional) - Transactions per page (default: {_LOOKUP_DEFAULT_PAGE_SIZE}, at most {_LOOKUP_MAX_PAGE_SIZE})",
                    "early_termination": "bool (optional) - Stop when found (default: true)",
                    "include_coding_assistants": "bool (optional) - Accepted, but has no effect: a lookup by transaction id returns the record whether or not it comes from a coding assistant",
                },
                examples=[
                    "lookup_transactions(transaction_ids=['tx_abc123'])  # Single transaction lookup",
                    "lookup_transactions(transaction_ids=['tx_abc123', 'tx_def456'])  # Batch lookup",
                    "lookup_transactions(transaction_ids=['tx_abc123'], max_retries=5)  # With custom retries",
                ],
            ),
            ToolCapability(
                name="Browse Recent Transactions",
                description="Browse recent transactions with pagination. No transaction IDs required - perfect for discovery and monitoring.",
                parameters={
                    "page": (
                        f"int (optional) - Page number for pagination (0-based, 0-{MAX_PAGE_INDEX}, default: 0); "
                        "the answer prints the platform total and the next page when more follow"
                    ),
                    "page_size": "int (optional) - Number of transactions per page (1-100, default: 20); size is read the same way when page_size is not sent",
                    "return_transaction_data": "str|bool (optional) - Detail level: 'no', 'summary', 'full' (default: 'summary'); true selects 'full'",
                    "include_coding_assistants": "bool (optional) - Include coding-assistant records such as Claude Code and Gemini CLI (default: true)",
                },
                examples=[
                    "lookup_recent_transactions()  # Get first 20 recent transactions",
                    "lookup_recent_transactions(page=1, page_size=10)  # Get next 10 transactions",
                    "lookup_recent_transactions(return_transaction_data='full')  # Get detailed transaction data",
                    "lookup_recent_transactions(include_coding_assistants=False)  # Exclude assistants billed as seat subscriptions",
                ],
            ),
            ToolCapability(
                name="Recent Transaction Field Analysis",
                description=(
                    "Report which fields the reporting API is returning across a sample of recent "
                    "transactions - presence counts, sample values, a subscriber/credential breakdown, "
                    "fields absent from every record, and fields returned that this tool does not expect. "
                    "A data-quality check on attribution, not a spend report. It always samples the "
                    "newest transactions and refuses a page; lookup_recent_transactions reads older pages."
                ),
                parameters={
                    "page_size": "int (optional) - Number of transactions to sample (1-100, default: 20)",
                    "include_coding_assistants": "bool (optional) - Include coding-assistant records such as Claude Code and Gemini CLI (default: true)",
                },
                examples=[
                    "analyze_recent_transactions()  # Analyze the 20 most recent transactions",
                    "analyze_recent_transactions(page_size=100)  # Widen the sample",
                    "analyze_recent_transactions(provider='openai')  # Narrow the sample server-side",
                ],
            ),
            ToolCapability(
                name="Status Tracking",
                description="Check status of individual transactions (local session data only)",
                parameters={"transaction_id": "str (required) - Transaction ID to check"},
                examples=["get_transaction_status(transaction_id='tx_abc123def456')"],
            ),
        ]

    async def _get_supported_actions(self) -> List[str]:
        """Get supported actions."""
        return without_refused_metering_writes(self.tool_name, [
            "submit_ai_transaction",
            "lookup_transactions",
            "lookup_recent_transactions",
            "analyze_recent_transactions",
            "get_transaction_status",
            "validate",
            "get_capabilities",
            "get_examples",
            "get_agent_summary",
            "parse_natural_language",
            # AI Models Discovery Actions
            "list_ai_models",
            "search_ai_models",
            "get_supported_providers",
            "validate_model_provider",
            "estimate_transaction_cost",
            # Integration Support Actions
            "get_api_endpoints",
            "get_authentication_details",
            "get_response_formats",
            "get_integration_config",
            "get_rate_limits",
            "get_integration_guide",
            # Tiered Capability Actions (Progressive Discovery)
            "get_submission_capabilities",
            "get_lookup_capabilities",
            "get_integration_capabilities",
            "get_validation_capabilities",
            "get_field_documentation",
            "get_business_rules",
        ])

    async def _get_input_schema(self) -> Dict[str, Any]:
        """Single source of truth for manage_metering schema."""
        schema = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": await self._get_supported_actions(),
                    "description": submission_text(
                        "Action to perform - submit_ai_transaction for basic usage, get_capabilities for full guidance",
                        "Action to perform - get_capabilities for full guidance",
                    ),
                },
                # Core Transaction Fields (required for submit_ai_transaction)
                "model": {
                    "type": "string",
                    "description": "AI model name (e.g., 'gpt-4o', 'claude-3-5-sonnet-20241022') - required for submit_ai_transaction. Also used as a search filter for lookup_recent_transactions and analyze_recent_transactions.",
                },
                "provider": {
                    "type": "string",
                    "description": "AI provider (e.g., 'openai', 'anthropic') - required for submit_ai_transaction. Also used as a search filter for lookup_recent_transactions and analyze_recent_transactions.",
                },
                "input_tokens": {
                    "type": "integer",
                    "description": "Input tokens, with the cache read for OpenAI, Azure, xAI, Groq, Gemini; without it for Anthropic. Required for submit_ai_transaction (> 0, <= 10M; 0 only with cache_read_tokens or cache_creation_tokens above 0)",
                },
                "output_tokens": {
                    "type": "integer",
                    "description": "Number of output tokens - required for submit_ai_transaction (>= 0, <= 10,000,000; zero is valid for embeddings and errored calls)",
                },
                "duration_ms": {
                    "type": "integer",
                    "description": "Request duration in milliseconds - required for submit_ai_transaction (>= 0, <= 10,000,000)",
                },
                "reasoning_tokens": {
                    "type": "integer",
                    "description": "Reasoning tokens for submit_ai_transaction, sent as reasoningTokenCount (>= 0, <= 10,000,000); defaults to 0 when omitted",
                },
                "cache_creation_tokens": {
                    "type": "integer",
                    "description": "Prompt-cache write tokens for submit_ai_transaction, sent as cacheCreationTokenCount (>= 0, <= 10,000,000); defaults to 0 when omitted",
                },
                "cache_read_tokens": {
                    "type": "integer",
                    "description": "Prompt-cache read tokens for submit_ai_transaction, sent as cacheReadTokenCount (>= 0, <= 10,000,000); defaults to 0 when omitted",
                },
                # Enterprise Attribution Fields (optional)
                "organization_name": {
                    "type": "string",
                    "description": "Customer organization name for enterprise billing attribution. Also used as a search filter for lookup_recent_transactions and analyze_recent_transactions.",
                },
                "product_name": {
                    "type": "string",
                    "description": "Product name for billing attribution on submit_ai_transaction.",
                },
                "subscriber": {
                    "type": "object",
                    "description": "Subscriber object with id, email, and optional credential for billing attribution",
                },
                "trace_id": {
                    "type": "string",
                    "description": "Unique identifier for conversation/session tracking. Also used as a search filter for lookup_recent_transactions (finds all spans in a trace).",
                },
                "task_type": {
                    "type": "string",
                    "description": "Classification of AI operation for reporting and analytics. Also used as a search filter for lookup_recent_transactions.",
                },
                # Ticket + Skill Attribution Fields (optional, submission only —
                # the completions search endpoint exposes no ticket/skill filters)
                "ticket_id": {
                    "type": "string",
                    "description": f"External ticket or issue ID for cost attribution (e.g. 'JIRA-123', 'LINEAR-456'). Max {_optional_string_max_length('ticket_id')} characters. Submission field for submit_ai_transaction.",
                },
                "skill_name": {
                    "type": "string",
                    "description": f"Name of the agent skill that produced the request (e.g. 'portfolio-analyzer'). Max {_optional_string_max_length('skill_name')} characters. Submission field for submit_ai_transaction.",
                },
                "skill_source": {
                    "type": "string",
                    "description": f"Where the skill was loaded from. Accepted values only: {', '.join(_SKILL_SOURCE_VALUES)}. Case-sensitive - the value is persisted in a shared skill catalog, so an unlisted value is rejected.",
                },
                "skill_kind": {
                    "type": "string",
                    "description": f"Kind of skill invoked. Accepted values only: {', '.join(_SKILL_KIND_VALUES)}. Omit when the skill is not a workflow.",
                },
                "skill_plugin_name": {
                    "type": "string",
                    "description": f"Name of the plugin providing the skill - applies when skill_source is 'plugin'. Max {_optional_string_max_length('skill_plugin_name')} characters.",
                },
                "skill_marketplace_name": {
                    "type": "string",
                    "description": f"Name of the marketplace the skill or plugin was obtained from. Max {_optional_string_max_length('skill_marketplace_name')} characters.",
                },
                "skill_invocation_trigger": {
                    "type": "string",
                    "description": f"What triggered the skill invocation. Max {_optional_string_max_length('skill_invocation_trigger')} characters; common values: {', '.join(_SKILL_INVOCATION_TRIGGER_EXAMPLES)}.",
                },
                # Completion provenance fields (optional, submission only —
                # the completions search endpoint exposes no filters for them)
                "effort": {
                    "type": "string",
                    "description": f"Reasoning effort the model was asked for (e.g. '{_COMPLETION_PROVENANCE_EXAMPLES['effort']}'). Max {_optional_string_max_length('effort')} characters, must match {_EFFORT_PATTERN.pattern}. The vocabulary is open - vendor levels differ and any well-formed value is stored verbatim. Submission field for submit_ai_transaction.",
                },
                "model_host": {
                    "type": "string",
                    "description": f"Billing infrastructure hosting the model (e.g. '{_COMPLETION_PROVENANCE_EXAMPLES['model_host']}', 'vertex', 'anthropic') - what separates spend for the same model name. Max {_optional_string_max_length('model_host')} characters. Submission field for submit_ai_transaction; distinct from the model_source search filter, which names the routing layer.",
                },
                "subscriber_email_source": {
                    "type": "string",
                    "description": f"How the subscriber email was resolved (e.g. '{_COMPLETION_PROVENANCE_EXAMPLES['subscriber_email_source']}'), never an email address. Max {_optional_string_max_length('subscriber_email_source')} characters. Submission field for submit_ai_transaction.",
                },
                "entrypoint": {
                    "type": "string",
                    "description": f"How the coding assistant was launched (e.g. '{_COMPLETION_PROVENANCE_EXAMPLES['entrypoint']}', 'sdk-py', 'claude-vscode'). Max {_optional_string_max_length('entrypoint')} characters, must match {_ENTRYPOINT_PATTERN.pattern}; open vocabulary, stored verbatim. Omit it when unknown - a blank value is rejected. Submission field for submit_ai_transaction.",
                },
                **_prompt_context_input_schema(),
                # Pagination and Search Control Parameters
                "search_page_range": {
                    "type": ["integer", "array"],
                    "description": f"Pages to search for lookup_transactions. Integer for 0 to N-1 pages (e.g., 5 = first 5 pages), or [start, end] array for specific range (e.g., [10, 19]). Default {_LOOKUP_DEFAULT_PAGES} pages, at most {_LOOKUP_MAX_PAGES}: a larger value is lowered to {_LOOKUP_MAX_PAGES} and the answer says so. The lookup filters by transaction id on the server, so the first page normally holds the match, and a range that starts past page 0 skips it. The range applies only without a transaction_id or trace_id filter: with either, only page 0 is searched.",
                },
                "page_size": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        f"Transactions per API call for pagination. For lookup_transactions: 1-{_LOOKUP_MAX_PAGE_SIZE} "
                        f"(the platform serves at most {PLATFORM_MAX_PAGE_SIZE} rows a page), default {_LOOKUP_DEFAULT_PAGE_SIZE}; "
                        "a value outside the range is moved to the nearest limit and the answer says so. "
                        f"For the two recent-transactions actions the endpoint also caps a page at {_LOOKUP_MAX_PAGE_SIZE}: "
                        "lookup_recent_transactions also reads `size` when page_size is not sent (page_size wins when both are sent) "
                        f"and refuses a value above {_LOOKUP_MAX_PAGE_SIZE} (default {_RECENT_DEFAULT_PAGE_SIZE}); "
                        f"analyze_recent_transactions reads only page_size, moves it into 1-{_LOOKUP_MAX_PAGE_SIZE} "
                        f"and the answer says so (default {_RECENT_DEFAULT_PAGE_SIZE})."
                    ),
                },
                "early_termination": {
                    "type": "boolean",
                    "description": "Stop searching when target transaction is found (for lookup_transactions). Default: true for efficiency",
                },
                # Verification Control Parameters
                "return_transaction_data": {
                    "oneOf": [
                        {"type": "boolean", "description": "true=full, false=no"},
                        {"type": "string", "enum": ["no", "summary", "full"]}
                    ],
                    "default": "no",
                    "description": "Transaction data detail level: 'no' (status only), 'summary' (core fields plus trace type), 'full' (all metadata, including the session tracking identifiers). Boolean true selects 'full', false selects 'no'.",
                },
                "wait_seconds": {
                    "type": "integer",
                    "description": f"Most seconds a lookup spends waiting between searches for a transaction not visible yet; turns polling on. 0-{_LOOKUP_MAX_WAIT_SECONDS}. Sent alone, it also sets how many searches fit in it at retry_interval. When not sent, the wait is the pauses max_retries rounds take at retry_interval (({_LOOKUP_DEFAULT_ROUNDS} - 1) x {_LOOKUP_DEFAULT_RETRY_INTERVAL} = {(_LOOKUP_DEFAULT_ROUNDS - 1) * _LOOKUP_DEFAULT_RETRY_INTERVAL} seconds by default, at most {_LOOKUP_MAX_WAIT_SECONDS}). A lookup that sends none of max_retries, retry_interval or wait_seconds searches once and does not wait. A value outside the range is moved to the nearest limit and the answer says so - used with lookup_transactions",
                },
                # Integration Guide Parameters
                "language": {
                    "type": "string",
                    "description": "Programming language for integration guide (e.g., 'python', 'javascript', 'java') - used with get_integration_guide",
                },
                "use_case": {
                    "type": "string",
                    "description": "Use case for integration guide (e.g., 'ai_transaction_submission') - used with get_integration_guide",
                },
                "example_type": {
                    "type": "string",
                    "description": "Type of examples to retrieve (e.g., 'integration_code', 'default') - used with get_examples",
                },
                "text": {
                    "type": "string",
                    "description": "Natural language query for guidance - used with parse_natural_language",
                },
                "description": {
                    "type": "string",
                    "description": "Additional description for natural language queries - used with parse_natural_language",
                },
                # Unified Transaction Lookup Parameters (lookup_transactions)
                "transaction_ids": {
                    "anyOf": [
                        {"type": "array", "items": {"type": "string"}, "maxItems": _LOOKUP_MAX_IDS},
                        {"type": "string"},
                    ],
                    "description": f"Array of transaction IDs to lookup - required for lookup_transactions, at most {_LOOKUP_MAX_IDS} per call (split larger batches). A single id may also be sent as a plain string.",
                },
                "max_retries": {
                    "type": "integer",
                    "description": f"Search rounds for transactions not visible yet (default: {_LOOKUP_DEFAULT_ROUNDS}, 1-{_LOOKUP_MAX_ROUNDS}); turns polling on. Every pending id is searched once per round. A value outside the range is moved to the nearest limit and the answer says so - used with lookup_transactions",
                },
                "retry_interval": {
                    "type": "integer",
                    "description": f"Seconds between search rounds (default: {_LOOKUP_DEFAULT_RETRY_INTERVAL}, 0-{_LOOKUP_MAX_RETRY_INTERVAL}); 0 means back-to-back rounds, at most {_LOOKUP_MAX_ROUNDS}; turns polling on. A value outside the range is moved to the nearest limit and the answer says so - used with lookup_transactions",
                },
                # Recent Transactions Lookup Parameters (lookup_recent_transactions)
                "page": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_PAGE_INDEX,
                    "description": (
                        f"Page number for pagination (0-based, 0-{MAX_PAGE_INDEX}, default: 0) - used with "
                        "lookup_recent_transactions, which refuses a larger page; analyze_recent_transactions "
                        "always samples the newest transactions and refuses a page"
                    ),
                },
                # Search Filters for lookup_recent_transactions and analyze_recent_transactions.
                # All filters are sent directly to the completions API; only non-None values are included.
                # Date range (biggest performance win — narrows result set server-side)
                "start_date": {
                    "type": "string",
                    "description": "Filter transactions on or after this ISO 8601 timestamp (e.g. '2026-03-10T00:00:00-06:00'). Used with lookup_recent_transactions and analyze_recent_transactions.",
                },
                "end_date": {
                    "type": "string",
                    "description": "Filter transactions on or before this ISO 8601 timestamp. Used with lookup_recent_transactions and analyze_recent_transactions.",
                },
                # Server-side free-text search
                "query": {
                    "type": "string",
                    "description": "Server-side search term: matches trace/transaction ID exactly first, then falls back to partial match across agent, model, provider, error reason and subscriber email. Used with lookup_recent_transactions and analyze_recent_transactions.",
                },
                # Coding-assistant scope
                "include_coding_assistants": {
                    "type": "boolean",
                    "description": "Whether coding-assistant records (Claude Code, Gemini CLI, and similar) are in scope. Default: true - this MCP includes them so transaction lookups agree with the AI insights tool. Pass false to exclude assistants billed as seat subscriptions, matching the raw API default; assistants your team pays API rates for (apiRateProviders) stay in the results. Used with lookup_recent_transactions and analyze_recent_transactions. A lookup by transaction id or trace id (lookup_transactions, or a transaction_id or trace_id filter) returns the record whatever this flag says.",
                },
                # Cost / performance ranges
                "total_cost_min": {
                    "type": "number",
                    "description": "Minimum total transaction cost (inclusive). e.g. 0.5 for ≥$0.50.",
                },
                "total_cost_max": {
                    "type": "number",
                    "description": "Maximum total transaction cost (inclusive).",
                },
                "request_duration_min": {
                    "type": "integer",
                    "description": "Minimum request duration in milliseconds (inclusive).",
                },
                "request_duration_max": {
                    "type": "integer",
                    "description": "Maximum request duration in milliseconds (inclusive).",
                },
                # Entity filters (organization_name is declared above in the Enterprise
                # Attribution section — it is dual-use for submission and filtering).
                "subscriber_id": {
                    "type": "string",
                    "description": "Filter by subscriber ID.",
                },
                "subscriber_email": {
                    "type": "string",
                    "description": "Filter by subscriber email address.",
                },
                "subscription_id": {
                    "type": "string",
                    "description": "Filter by subscription ID.",
                },
                "product_id": {
                    "type": "string",
                    "description": "Filter by product ID.",
                },
                "credential_name": {
                    "type": "string",
                    "description": "Filter by credential name.",
                },
                # Model / provider (see also "provider" above — dual-use for submission and filtering)
                "model_source": {
                    "type": "string",
                    "description": "Filter by model source.",
                },
                # Token count ranges
                "input_token_count_min": {
                    "type": "integer",
                    "description": "Minimum input token count (inclusive).",
                },
                "input_token_count_max": {
                    "type": "integer",
                    "description": "Maximum input token count (inclusive).",
                },
                "output_token_count_min": {
                    "type": "integer",
                    "description": "Minimum output token count (inclusive).",
                },
                "output_token_count_max": {
                    "type": "integer",
                    "description": "Maximum output token count (inclusive).",
                },
                "reasoning_token_count_min": {
                    "type": "integer",
                    "description": "Minimum reasoning token count (inclusive).",
                },
                "reasoning_token_count_max": {
                    "type": "integer",
                    "description": "Maximum reasoning token count (inclusive).",
                },
                "cached_token_count_min": {
                    "type": "integer",
                    "description": "Minimum cached token count (inclusive).",
                },
                "cached_token_count_max": {
                    "type": "integer",
                    "description": "Maximum cached token count (inclusive).",
                },
                "total_token_count_min": {
                    "type": "integer",
                    "description": "Minimum total token count across all token types (inclusive).",
                },
                "total_token_count_max": {
                    "type": "integer",
                    "description": "Maximum total token count across all token types (inclusive).",
                },
                # Token cost ranges
                "input_token_cost_min": {
                    "type": "number",
                    "description": "Minimum input token cost (inclusive).",
                },
                "input_token_cost_max": {
                    "type": "number",
                    "description": "Maximum input token cost (inclusive).",
                },
                "output_token_cost_min": {
                    "type": "number",
                    "description": "Minimum output token cost (inclusive).",
                },
                "output_token_cost_max": {
                    "type": "number",
                    "description": "Maximum output token cost (inclusive).",
                },
                # Submission timestamps and streaming/quality flags. BACK-3170:
                # declared here because this is the reference get_capabilities
                # renders, and the advertised MCP schema no longer lists them.
                "request_time": {
                    "type": "string",
                    "description": "ISO 8601 UTC timestamp ('Z'-suffixed) of when the request was sent. Auto-populated for submit_ai_transaction when omitted; send it with response_time when you have real timings.",
                },
                "response_time": {
                    "type": "string",
                    "description": "ISO 8601 UTC timestamp ('Z'-suffixed) of when the response completed. When omitted for submit_ai_transaction it is request_time plus duration_ms if request_time is given, otherwise the current time.",
                },
                "completion_start_time": {
                    "type": "string",
                    "description": "ISO 8601 UTC timestamp ('Z'-suffixed) of the first streamed token. Worth sending for streamed responses. When omitted it is request_time plus time_to_first_token if request_time is given, otherwise the current time.",
                },
                "is_streamed": {
                    "type": "boolean",
                    "description": "Whether the response was streamed. Submission field for submit_ai_transaction.",
                },
                "response_quality_score": {
                    "type": "number",
                    "description": "Caller-assigned quality rating for the response (0.0-1.0). Submission field for submit_ai_transaction; pair it with is_streamed when tracking quality on streamed calls.",
                },
                "transaction_id": {
                    "type": "string",
                    "description": "A single transaction id — a UUID or 'tx_' + 12 lowercase hex characters. Filters lookup_transactions and verify_transaction; on submit_ai_transaction it overrides the auto-generated id.",
                },
                "organization_id": {
                    "type": "string",
                    "description": "Deprecated spelling of organization_name; declared only so the submit path can answer it with the rename message. Use organization_name.",
                },
                # Streaming performance
                "time_to_first_token": {
                    "type": "integer",
                    "description": "Time to first token in milliseconds (>= 0, <= 60000). Auto-calculated from duration_ms if not provided.",
                },
                "time_to_first_token_min": {
                    "type": "integer",
                    "description": "Minimum time-to-first-token in milliseconds (inclusive).",
                },
                "time_to_first_token_max": {
                    "type": "integer",
                    "description": "Maximum time-to-first-token in milliseconds (inclusive).",
                },
                "mediation_latency_min": {
                    "type": "integer",
                    "description": "Minimum mediation latency in milliseconds (inclusive).",
                },
                "mediation_latency_max": {
                    "type": "integer",
                    "description": "Maximum mediation latency in milliseconds (inclusive).",
                },
                # Quality / config ranges
                "temperature_min": {
                    "type": "number",
                    "description": "Minimum temperature value (inclusive).",
                },
                "temperature_max": {
                    "type": "number",
                    "description": "Maximum temperature value (inclusive).",
                },
                "response_quality_score_min": {
                    "type": "number",
                    "description": "Minimum response quality score (inclusive).",
                },
                "response_quality_score_max": {
                    "type": "number",
                    "description": "Maximum response quality score (inclusive).",
                },
                # Quality / operational text filters (also used for submission)
                "stop_reason": {
                    "type": "string",
                    "description": "Stop reason value (e.g. 'END', 'stop'). Used as filter for lookup_recent_transactions and as a submission field.",
                },
                "operation_type": {
                    "type": "string",
                    "description": "Operation type (e.g. 'CHAT', 'COMPLETION'). Used as filter for lookup_recent_transactions and as a submission field.",
                },
                "agent": {
                    "type": "string",
                    "description": "Agent name/identifier. Used as filter for lookup_recent_transactions and as a submission field.",
                },
                "system_fingerprint": {
                    "type": "string",
                    "description": "System fingerprint value. Used as filter for lookup_recent_transactions and as a submission field.",
                },
                # Operational filters
                "error_reason": {
                    "type": "string",
                    "description": "Filter by error reason string to find failed transactions.",
                },
                # Distributed Tracing Fields (optional, for observability)
                "environment": {
                    "type": "string",
                    "description": "Deployment environment (e.g., 'production', 'staging', 'development'). Falls back to REVENIUM_ENVIRONMENT, ENVIRONMENT, or DEPLOYMENT_ENV env vars on a local server only; the hosted server never fills it. Also used as a search filter for lookup_recent_transactions.",
                },
                "region": {
                    "type": "string",
                    "description": "Cloud region or data center (e.g., 'us-east-1', 'eu-west-1'). Falls back to REVENIUM_REGION, AWS_REGION, AZURE_REGION, or GCP_REGION env vars on a local server only; the hosted server never fills it.",
                },
                "credential_alias": {
                    "type": "string",
                    "description": "Human-readable credential name (e.g., 'prod-api-key'). Falls back to REVENIUM_CREDENTIAL_ALIAS env var on a local server only; the hosted server never fills it.",
                },
                "trace_type": {
                    "type": "string",
                    "description": "Categorical identifier for grouping similar workflows (e.g., 'customer-support', 'document-analysis'). Max 128 chars, alphanumeric/hyphens/underscores only. Also used as a search filter for lookup_recent_transactions.",
                },
                "trace_name": {
                    "type": "string",
                    "description": "Human-readable label for trace instances (e.g., 'Support Chat Session'). Max 256 chars, auto-truncates if longer. Also used as a search filter for lookup_recent_transactions.",
                },
                "parent_transaction_id": {
                    "type": "string",
                    "description": "Parent transaction reference for distributed tracing. Also accepts 'parentSpanId' or 'parentTransactionId'.",
                },
                "transaction_name": {
                    "type": "string",
                    "description": "Human-friendly operation name (e.g., 'Generate Response'). Also accepts 'transactionName'.",
                },
                "operation_subtype": {
                    "type": "string",
                    "description": "Additional operation context (e.g., 'function_call', 'web_search', 'sql_query').",
                },
                "retry_number": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": _PLATFORM_INT_MAX,
                    "description": "Retry attempt number (0 = first attempt, 1 = first retry, etc.).",
                },
                "usage_metadata": {
                    "type": "object",
                    "description": "Nested object containing trace fields. All trace fields can be passed here as an alternative to top-level arguments.",
                },

                # Note: Full field list available in get_capabilities() and get_examples()
                # Note: All timestamp, quality, verification, and discovery fields supported
                # Note: System handles validation and field compatibility transparently
            },
            "required": [
                "action"
            ],  # User-centric - only action required, other fields depend on action
            "additionalProperties": True,  # Allow all supported fields for maximum flexibility
        }
        return schema

    async def _get_tool_dependencies(self) -> List[ToolDependency]:
        """Get tool dependencies."""
        return [
            ToolDependency(
                tool_name="manage_customers",
                dependency_type=DependencyType.ENHANCES,
                description="Metering can be attributed to customer organizations and subscribers",
                conditional=True,
            ),
            ToolDependency(
                tool_name="manage_products",
                dependency_type=DependencyType.ENHANCES,
                description="Transactions can be associated with specific products",
                conditional=True,
            ),
        ]

    # Integration Support Action Handlers
    async def _handle_get_api_endpoints(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get API endpoints action - provides complete API endpoint information."""
        api_base_url = configured_api_base_url()
        return [
            TextContent(
                type="text",
                text="# **Revenium API Endpoints**\n\n"
                "## **API Configuration**\n\n"
                "### **Configured Environment**\n"
                "- **Base URL**: `" + api_base_url + "`\n"
                "- **Timeout**: 30 seconds (configurable via REVENIUM_TIMEOUT)\n"
                "- **SSL/TLS**: Required (HTTPS only)\n"
                "- **Content-Type**: `application/json`\n\n"
                "### **Custom Configuration**\n"
                "- **Base URL**: Configurable via `REVENIUM_BASE_URL` environment variable\n"
                "- **Use Case**: Custom deployments or specific routing requirements\n\n"
                "## **AI Metering Endpoints**\n\n"
                "### **1. Submit AI Transaction**\n"
                "```http\n"
                "POST {base_url}/meter/v2/ai/completions\n"
                "Content-Type: application/json\n"
                "Authorization: Bearer {REVENIUM_API_KEY}\n"
                "x-api-key: {REVENIUM_API_KEY}\n"
                "```\n\n"
                "**Purpose**: Submit AI usage transaction for metering and billing\n"
                "**Request Body**: JSON with transaction data (see get_examples for schemas)\n"
                "**Response**: 201 Created with transaction_id\n"
                "**Timeout**: 30 seconds\n"
                "**Rate Limit**: 1,000 requests/minute\n\n"
                "### **2. List / Verify Transactions**\n"
                "```http\n"
                # completions new_path is TBD in endpoint_registry; currently routes to legacy path
                "GET {base_url}/profitstream/v2/api/sources/metrics/ai/completions?teamId={team_id}&page=0&size=20\n"
                "x-api-key: {REVENIUM_API_KEY}\n"
                "```\n\n"
                "**Purpose**: List metered AI transactions (verification, audits)\n"
                "**Query Parameters**:\n"
                "- `teamId` (required): hashed team ID matching the API key's team — "
                "discover yours via `GET /profitstream/v2/api/users/me`. The MCP injects "
                "this automatically on its own calls; direct REST callers must supply it "
                "(omitting it returns 400 'Missing request parameter: teamId')\n"
                "- `page` (optional): page number, 0-based\n"
                "- `size` (optional): page size\n"
                "- `sort` (optional): sort specification\n"
                "- `query` (optional): server-side search — exact trace/transaction ID "
                "match first, then partial match across agent, model, provider, error "
                "reason and subscriber email\n"
                "- Optional camelCase filters: `startDate`, `endDate`, `transactionId`, "
                "`traceId`, `agent`, `organizationName`, `subscriberEmail`, `provider`, "
                "`model`, and more — the full set matches `lookup_transactions` filters "
                "(see get_field_documentation)\n"
                "- `includeCodingAssistants` (optional): the API defaults this to false, "
                "which drops coding assistants billed as seat subscriptions (assistants "
                "the team pays API rates for stay). The MCP always sends it "
                "explicitly and defaults it to true; direct REST callers must set it "
                "themselves to see the same records\n"
                "**Response**: 200 OK with a paginated transaction list\n"
                "**Timeout**: 30 seconds\n"
                "**Rate Limit**: 100 requests/minute\n\n"
                "### **3. Get Transaction Status**\n"
                "```http\n"
                # completions new_path is TBD in endpoint_registry; currently routes to legacy path
                "GET {base_url}/profitstream/v2/api/sources/metrics/ai/completions/{id}\n"
                "x-api-key: {REVENIUM_API_KEY}\n"
                "```\n\n"
                "**Purpose**: Get detailed status of a specific transaction\n"
                "**Path Parameters**: `id` - the transaction identifier\n"
                "**Response**: 200 OK with transaction details\n"
                "**Timeout**: 30 seconds\n"
                "**Rate Limit**: 100 requests/minute\n\n"
                "## **AI Models Discovery Endpoints**\n\n"
                "### **4. List AI Models**\n"
                "```http\n"
                "GET {base_url}/profitstream/v2/api/sources/ai/models?teamId={team_id}&page=0&size=20\n"
                "Authorization: Bearer {REVENIUM_API_KEY}\n"
                "x-api-key: {REVENIUM_API_KEY}\n"
                "```\n\n"
                "**Purpose**: Get paginated list of supported AI models\n"
                "**Query Parameters**:\n"
                "- `teamId` (required): Your team/organization ID\n"
                "- `page` (optional): Page number (default: 0)\n"
                "- `size` (optional): Page size (default: 20, max: 100)\n"
                "**Response**: 200 OK with model list\n\n"
                "### **5. Search AI Models**\n"
                "```http\n"
                "GET {base_url}/profitstream/v2/api/sources/ai/models?query={search_term}&teamId={team_id}&page=0&size=20\n"
                "Authorization: Bearer {REVENIUM_API_KEY}\n"
                "x-api-key: {REVENIUM_API_KEY}\n"
                "```\n\n"
                "**Purpose**: Search for AI models by name or provider\n"
                "**Query Parameters**:\n"
                "- `query` (required): Search term (model name, provider, etc.)\n"
                "- `teamId` (required): Your team/organization ID\n"
                "- `page` (optional): Page number (default: 0)\n"
                "- `size` (optional): Page size (default: 20, max: 100)\n"
                "**Response**: 200 OK with matching models\n\n"
                "## **Request Headers**\n\n"
                "### **By Endpoint Type**\n"
                "Analytics endpoints use `Authorization: Bearer {REVENIUM_API_KEY}`; "
                "all other endpoints (metering, model discovery, transaction "
                "verification) use `x-api-key: {REVENIUM_API_KEY}` — the same key "
                "value either way. Sending both headers on every request is the "
                "simplest approach: each endpoint reads the one it requires.\n"
                "```http\n"
                "Authorization: Bearer {REVENIUM_API_KEY}\n"
                "x-api-key: {REVENIUM_API_KEY}\n"
                "Content-Type: application/json\n"
                "```\n\n"
                "### **Optional Headers**\n"
                "```http\n"
                "User-Agent: YourApp/1.0.0\n"
                "X-Request-ID: unique-request-identifier\n"
                "Accept: application/json\n"
                "```\n\n"
                "## **Environment Configuration**\n\n"
                "### **Environment Variables**\n"
                "```bash\n"
                "# Add to .env file:\n"
                "# Required\n"
                "REVENIUM_API_KEY=rev_your_api_key_here\n\n"
                "# Optional\n"
                "REVENIUM_BASE_URL=" + api_base_url + "\n"
                "REVENIUM_TIMEOUT=30\n"
                "```\n\n"
                "### **URL Construction Examples**\n"
                "```python\n"
                "import os\n\n"
                "base_url = os.getenv('REVENIUM_BASE_URL', '" + api_base_url + "')\n"
                "submit_url = f'{base_url}/meter/v2/ai/completions'\n"
                "verify_url = f'{base_url}/profitstream/v2/api/sources/metrics/ai/completions'\n"
                "models_url = f'{base_url}/profitstream/v2/api/sources/ai/models'\n"
                "```\n\n"
                "## **Connection Best Practices**\n\n"
                "### **HTTP Client Configuration**\n"
                "- **Connection Pooling**: Use persistent connections for better performance\n"
                "- **Timeout Settings**: Set both connection and read timeouts\n"
                "- **Retry Logic**: Implement exponential backoff for transient failures\n"
                "- **SSL Verification**: Always verify SSL certificates in production\n\n"
                "### **Error Handling**\n"
                "- **4xx Errors**: Client errors (authentication, validation)\n"
                "- **5xx Errors**: Server errors (retry with exponential backoff)\n"
                "- **Network Errors**: Connection timeouts, DNS failures\n"
                "- **Rate Limiting**: 429 status code with Retry-After header\n\n"
                "**Next Steps**: Use `get_authentication_details()` for complete auth setup\n\n"
                "**Note**: Endpoint specifications are current as of tool version. "
                "Always verify against the latest API documentation for production deployments.",
            )
        ]

    async def _handle_get_authentication_details(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get authentication details action - provides complete authentication specifications."""
        api_base_url = configured_api_base_url()
        return [
            TextContent(
                type="text",
                text="# **Revenium API Authentication**\n\n"
                "## **Authentication Method**\n\n"
                "Revenium uses **API-key authentication** sent via an HTTP header. "
                "Which header authenticates depends on the endpoint:\n\n"
                "- **Analytics endpoints** (AI Insights / analytics): "
                "`Authorization: Bearer {REVENIUM_API_KEY}`\n"
                "- **All other endpoints** (metering submission, model discovery, "
                "transaction verification, etc.): `x-api-key: {REVENIUM_API_KEY}`\n\n"
                "The **same** `REVENIUM_API_KEY` value is used for both headers. "
                "Sending only the header the endpoint does not accept returns "
                "**403 Forbidden** — e.g. `Authorization: Bearer` alone against a "
                "metering endpoint fails. The simplest approach is to send **both** "
                "headers on every request: each endpoint reads the one it requires, "
                "so the examples below include both.\n\n"
                "**Security**: HTTPS required for all requests\n"
                "**Key Format**: `rev_` prefix followed by 32 alphanumeric characters\n\n"
                "## **Required HTTP Headers**\n\n"
                "### **By Endpoint Type**\n\n"
                "**Analytics endpoints** (AI Insights / analytics):\n"
                "```http\n"
                "Authorization: Bearer {REVENIUM_API_KEY}\n"
                "Content-Type: application/json\n"
                "```\n\n"
                "**All other endpoints** (metering, model discovery, verification):\n"
                "```http\n"
                "x-api-key: {REVENIUM_API_KEY}\n"
                "Content-Type: application/json\n"
                "```\n\n"
                "### **Send Both (works for every endpoint)**\n"
                "```http\n"
                "Authorization: Bearer {REVENIUM_API_KEY}\n"
                "x-api-key: {REVENIUM_API_KEY}\n"
                "Content-Type: application/json\n"
                "```\n\n"
                "### **Complete Header Example**\n"
                "```http\n"
                "POST /meter/v2/ai/completions HTTP/1.1\n"
                "Host: " + urlparse(api_base_url).netloc + "\n"
                "Authorization: Bearer rev_abc123def456ghi789jkl012mno345pq\n"
                "x-api-key: rev_abc123def456ghi789jkl012mno345pq\n"
                "Content-Type: application/json\n"
                "User-Agent: MyApp/1.0.0\n"
                "Accept: application/json\n"
                "```\n\n"
                "## **Environment Variables**\n\n"
                "### **Required Configuration**\n"
                "```bash\n"
                "# Primary API key (REQUIRED)\n"
                "REVENIUM_API_KEY=rev_your_32_character_api_key_here\n"
                "```\n\n"
                "**API Key Details**:\n"
                "- **Format**: `rev_[a-zA-Z0-9]{32}`\n"
                "- **Example**: `rev_abc123def456ghi789jkl012mno345pq`\n"
                "- **Length**: 36 characters total (rev_ + 32 chars)\n"
                "- **Case Sensitive**: Yes\n"
                "- **Where to Find**: Revenium Dashboard → Settings → API Keys\n\n"
                "### **Optional Configuration**\n"
                "```bash\n"
                "# Custom API base URL (OPTIONAL)\n"
                "REVENIUM_BASE_URL=" + api_base_url + "\n\n"
                "# Request timeout in seconds (OPTIONAL)\n"
                "REVENIUM_TIMEOUT=30\n\n"
                "# Team ID — required for AI model discovery endpoints\n"
                "REVENIUM_TEAM_ID=your_team_id\n"
                "# Owner ID for advanced features (OPTIONAL)\n"
                "REVENIUM_OWNER_ID=your_owner_id\n"
                "```\n\n"
                "## **Authentication Implementation Examples**\n\n"
                "### **Python with aiohttp**\n"
                "```python\n"
                "import os\n"
                "import aiohttp\n\n"
                "api_key = os.getenv('REVENIUM_API_KEY')\n"
                "if not api_key:\n"
                "    raise ValueError('REVENIUM_API_KEY environment variable required')\n\n"
                "headers = {\n"
                "    'Authorization': f'Bearer {api_key}',\n"
                "    'x-api-key': api_key,\n"
                "    'Content-Type': 'application/json'\n"
                "}\n\n"
                "async with aiohttp.ClientSession(headers=headers) as session:\n"
                "    async with session.post(url, json=data) as response:\n"
                "        result = await response.json()\n"
                "```\n\n"
                "### **Python with requests**\n"
                "```python\n"
                "import os\n"
                "import requests\n\n"
                "api_key = os.getenv('REVENIUM_API_KEY')\n"
                "headers = {\n"
                "    'Authorization': f'Bearer {api_key}',\n"
                "    'x-api-key': api_key,\n"
                "    'Content-Type': 'application/json'\n"
                "}\n\n"
                "response = requests.post(url, json=data, headers=headers)\n"
                "result = response.json()\n"
                "```\n\n"
                "### **JavaScript/Node.js**\n"
                "```javascript\n"
                "const apiKey = process.env.REVENIUM_API_KEY;\n"
                "if (!apiKey) {\n"
                "    throw new Error('REVENIUM_API_KEY environment variable required');\n"
                "}\n\n"
                "const headers = {\n"
                "    'Authorization': `Bearer ${apiKey}`,\n"
                "    'x-api-key': apiKey,\n"
                "    'Content-Type': 'application/json'\n"
                "};\n\n"
                "const response = await fetch(url, {\n"
                "    method: 'POST',\n"
                "    headers: headers,\n"
                "    body: JSON.stringify(data)\n"
                "});\n"
                "```\n\n"
                "## **Authentication Error Responses**\n\n"
                "### **401 Unauthorized - Invalid API Key**\n"
                "```json\n"
                "{\n"
                '  "error": "unauthorized",\n'
                '  "message": "Invalid or missing API key",\n'
                '  "timestamp": "2025-06-22T15:30:45.123Z"\n'
                "}\n"
                "```\n\n"
                "**Common Causes**:\n"
                "- Missing `Authorization` header\n"
                "- Missing `x-api-key` header\n"
                "- Invalid API key format\n"
                "- Expired or revoked API key\n\n"
                "### **403 Forbidden - Insufficient Permissions**\n"
                "```json\n"
                "{\n"
                '  "error": "forbidden",\n'
                '  "message": "API key lacks required permissions for this operation",\n'
                '  "required_permissions": ["metering:write"],\n'
                '  "timestamp": "2025-06-22T15:30:45.123Z"\n'
                "}\n"
                "```\n\n"
                "**Common Causes**:\n"
                "- API key doesn't have metering permissions\n"
                "- API key restricted to specific operations\n"
                "- Team/organization access restrictions\n\n"
                "### **429 Rate Limited**\n"
                "```json\n"
                "{\n"
                '  "error": "rate_limit_exceeded",\n'
                '  "message": "Too many requests. Please retry after 60 seconds.",\n'
                '  "retry_after": 60,\n'
                '  "limit": 1000,\n'
                '  "remaining": 0,\n'
                '  "reset_time": "2025-06-22T15:31:45.123Z"\n'
                "}\n"
                "```\n\n"
                "## **API Key Management**\n\n"
                "### **Obtaining API Keys**\n"
                "1. **Login** to Revenium Dashboard\n"
                "2. **Navigate** to Settings → API Keys\n"
                "3. **Create** new API key with appropriate permissions\n"
                "4. **Copy** the key immediately (shown only once)\n"
                "5. **Store** securely in environment variables\n\n"
                "### **API Key Permissions**\n"
                "Required permissions for metering operations:\n"
                "- **`metering:read`** - View transaction data\n"
                "- **`metering:write`** - Submit transactions\n"
                "- **`models:read`** - Access AI models data\n\n"
                "### **API Key Security**\n"
                "- **Scope**: Limit permissions to minimum required\n"
                "- **Environment**: Use different keys for dev/staging/prod\n"
                "- **Rotation**: Rotate keys every 90 days\n"
                "- **Monitoring**: Monitor usage for anomalies\n"
                "- **Revocation**: Immediately revoke compromised keys\n\n"
                "## **Security Best Practices**\n\n"
                "### **✅ DO**\n"
                "- Store API keys in environment variables\n"
                "- Use secure key management systems (AWS Secrets Manager, etc.)\n"
                "- Implement proper error handling for auth failures\n"
                "- Monitor API key usage and set up alerts\n"
                "- Use HTTPS for all requests\n"
                "- Validate SSL certificates\n"
                "- Implement request timeouts\n"
                "- Log authentication events (without exposing keys)\n\n"
                "### **❌ DON'T**\n"
                "- Hardcode API keys in source code\n"
                "- Commit API keys to version control\n"
                "- Share API keys via email or chat\n"
                "- Use production keys in development\n"
                "- Ignore authentication errors\n"
                "- Skip SSL certificate validation\n"
                "- Log API keys in plain text\n\n"
                "## **Troubleshooting Authentication**\n\n"
                "### **Common Issues**\n"
                '1. **"Invalid API key" errors**\n'
                "   - Verify key format (starts with 'rev_')\n"
                "   - Check for extra spaces or newlines\n"
                "   - Confirm key is active in dashboard\n\n"
                '2. **"Forbidden" errors**\n'
                "   - Check API key permissions\n"
                "   - Verify team/organization access\n"
                "   - Contact admin for permission updates\n\n"
                '3. **"Rate limited" errors**\n'
                "   - Implement exponential backoff\n"
                "   - Check rate limit headers\n"
                "   - Consider request batching\n\n"
                "### **Testing Authentication**\n"
                "```bash\n"
                "# Test API key with curl\n"
                'curl -H "Authorization: Bearer $REVENIUM_API_KEY" \\\n'
                '     -H "x-api-key: $REVENIUM_API_KEY" \\\n'
                '     -H "Content-Type: application/json" \\\n'
                '     "' + api_base_url + '/profitstream/v2/api/sources/ai/models?teamId=$REVENIUM_TEAM_ID&page=0&size=1"\n'
                "```\n\n"
                "**Next Steps**: Use `get_response_formats()` to understand API responses\n\n"
                "**Note**: Authentication requirements are current as of tool version. "
                "Always verify against the latest API documentation for production use.",
            )
        ]

    async def _handle_get_response_formats(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get response formats action - documents complete API response formats."""
        return [
            TextContent(
                type="text",
                text="# **Revenium API Response Formats**\n\n"
                "## **Success Response Formats**\n\n"
                "### **201 Created - Transaction Submitted Successfully**\n"
                "**Endpoint**: `POST /meter/v2/ai/completions`\n\n"
                "```json\n"
                "{\n"
                '  "transaction_id": "tx_9162844a6068f2b1",\n'
                '  "status": "submitted",\n'
                '  "timestamp": "2025-06-22T15:30:45.123Z",\n'
                '  "estimated_cost": 0.0125,\n'
                '  "processing_time_ms": 245\n'
                "}\n"
                "```\n\n"
                "**Field Descriptions**:\n"
                "- `transaction_id`: Unique identifier (format: tx_[16 hex chars])\n"
                "- `status`: Processing status (submitted|processing|completed|failed)\n"
                "- `timestamp`: ISO 8601 UTC timestamp with milliseconds\n"
                "- `estimated_cost`: Estimated cost in USD (optional)\n"
                "- `processing_time_ms`: Server processing time in milliseconds\n\n"
                "### **200 OK - Transaction Verification**\n"
                # completions new_path is TBD; currently routes to legacy path regardless of REVENIUM_USE_NEW_ANALYTICS_API flag
                "**Endpoint**: `GET /profitstream/v2/api/sources/metrics/ai/completions`\n\n"
                "```json\n"
                "{\n"
                '  "verified_transactions": [\n'
                "    {\n"
                '      "transaction_id": "tx_9162844a6068f2b1",\n'
                '      "status": "processed",\n'
                '      "submitted_at": "2025-06-22T15:30:45.123Z",\n'
                '      "processed_at": "2025-06-22T15:31:00.456Z",\n'
                '      "final_cost": 0.0127,\n'
                '      "billing_status": "billed"\n'
                "    }\n"
                "  ],\n"
                '  "total_verified": 1,\n'
                '  "total_requested": 1,\n'
                '  "verification_timestamp": "2025-06-22T15:32:15.789Z"\n'
                "}\n"
                "```\n\n"
                "**Field Descriptions**:\n"
                "- `verified_transactions`: Array of verified transaction objects\n"
                "- `status`: Current processing status\n"
                "- `submitted_at`: Original submission timestamp\n"
                "- `processed_at`: Processing completion timestamp\n"
                "- `final_cost`: Actual calculated cost (may differ from estimate)\n"
                "- `billing_status`: Billing processing status\n\n"
                "### **200 OK - AI Models List**\n"
                "**Endpoint**: `GET /profitstream/v2/api/sources/ai/models`\n\n"
                "```json\n"
                "{\n"
                '  "_embedded": {\n'
                '    "aIModelResourceList": [\n'
                "      {\n"
                '        "id": "model_123",\n'
                '        "name": "gpt-4o",\n'
                '        "provider": "openai",\n'
                '        "inputCostPerToken": 0.000005,\n'
                '        "outputCostPerToken": 0.000015,\n'
                '        "supportFunctionCalling": true,\n'
                '        "supportsVision": true,\n'
                '        "supportsPromptCaching": false,\n'
                '        "maxTokens": 128000,\n'
                '        "contextWindow": 128000\n'
                "      }\n"
                "    ]\n"
                "  },\n"
                '  "page": {\n'
                '    "size": 20,\n'
                '    "totalElements": 156,\n'
                '    "totalPages": 8,\n'
                '    "number": 0\n'
                "  }\n"
                "}\n"
                "```\n\n"
                "## **Error Response Formats**\n\n"
                "### **400 Bad Request - Validation Errors**\n"
                "```json\n"
                "{\n"
                '  "error": "validation_failed",\n'
                '  "message": "Request validation failed",\n'
                '  "timestamp": "2025-06-22T15:30:45.123Z",\n'
                '  "path": "/meter/v2/ai/completions",\n'
                '  "details": {\n'
                '    "field_errors": [\n'
                "      {\n"
                '        "field": "input_tokens",\n'
                '        "error": "Must be a positive integer",\n'
                '        "value": -100,\n'
                '        "constraint": "min=1, max=10000000"\n'
                "      },\n"
                "      {\n"
                '        "field": "model",\n'
                '        "error": "Model not found or unsupported",\n'
                '        "value": "invalid-model",\n'
                '        "suggestion": "Use list_ai_models() to see supported models"\n'
                "      }\n"
                "    ],\n"
                '    "validation_summary": {\n'
                '      "total_errors": 2,\n'
                '      "critical_errors": 1,\n'
                '      "warnings": 0\n'
                "    }\n"
                "  }\n"
                "}\n"
                "```\n\n"
                "**Common Validation Errors**:\n"
                "- Invalid token counts (negative, zero, or too large)\n"
                "- Unsupported model/provider combinations\n"
                "- Invalid field formats (timestamps, emails, etc.)\n"
                "- Missing required fields\n"
                "- Field length violations\n\n"
                "### **401 Unauthorized - Authentication Failed**\n"
                "```json\n"
                "{\n"
                '  "error": "unauthorized",\n'
                '  "message": "Authentication failed",\n'
                '  "timestamp": "2025-06-22T15:30:45.123Z",\n'
                '  "details": {\n'
                '    "reason": "invalid_api_key",\n'
                '    "provided_key_format": "rev_***...***",\n'
                '    "suggestions": [\n'
                "      \"Verify API key format (should start with 'rev_')\",\n"
                '      "Check for extra spaces or newlines",\n'
                '      "Ensure key is active in dashboard"\n'
                "    ]\n"
                "  }\n"
                "}\n"
                "```\n\n"
                "### **403 Forbidden - Insufficient Permissions**\n"
                "```json\n"
                "{\n"
                '  "error": "forbidden",\n'
                '  "message": "Insufficient permissions for this operation",\n'
                '  "timestamp": "2025-06-22T15:30:45.123Z",\n'
                '  "details": {\n'
                '    "required_permissions": ["metering:write"],\n'
                '    "current_permissions": ["metering:read"],\n'
                '    "api_key_id": "key_***...***",\n'
                '    "suggestions": [\n'
                '      "Contact administrator to update API key permissions",\n'
                '      "Use a different API key with write permissions",\n'
                '      "Check team/organization access settings"\n'
                "    ]\n"
                "  }\n"
                "}\n"
                "```\n\n"
                "### **404 Not Found - Resource Not Found**\n"
                "```json\n"
                "{\n"
                '  "error": "not_found",\n'
                '  "message": "Requested resource not found",\n'
                '  "timestamp": "2025-06-22T15:30:45.123Z",\n'
                '  "details": {\n'
                '    "resource_type": "transaction",\n'
                '    "resource_id": "tx_nonexistent123",\n'
                '    "suggestions": [\n'
                '      "Verify transaction ID format",\n'
                '      "Check if transaction was submitted successfully",\n'
                '      "Use lookup_transactions() to search for transaction by ID",\n'
                '      "Use lookup_recent_transactions() if you want a list of all recent transactions"\n'
                "    ]\n"
                "  }\n"
                "}\n"
                "```\n\n"
                "### **429 Too Many Requests - Rate Limited**\n"
                "```json\n"
                "{\n"
                '  "error": "rate_limit_exceeded",\n'
                '  "message": "Rate limit exceeded. Please retry after specified delay.",\n'
                '  "timestamp": "2025-06-22T15:30:45.123Z",\n'
                '  "details": {\n'
                '    "limit": 1000,\n'
                '    "remaining": 0,\n'
                '    "reset_time": "2025-06-22T15:31:45.123Z",\n'
                '    "retry_after": 60,\n'
                '    "window": "1 minute",\n'
                '    "suggestions": [\n'
                '      "Implement exponential backoff retry logic",\n'
                '      "Consider request batching to reduce call frequency",\n'
                '      "Monitor rate limit headers in responses"\n'
                "    ]\n"
                "  }\n"
                "}\n"
                "```\n\n"
                "### **500 Internal Server Error - Server Issues**\n"
                "```json\n"
                "{\n"
                '  "error": "internal_server_error",\n'
                '  "message": "An unexpected server error occurred",\n'
                '  "timestamp": "2025-06-22T15:30:45.123Z",\n'
                '  "details": {\n'
                '    "request_id": "req_abc123def456ghi789",\n'
                '    "error_code": "DB_CONNECTION_TIMEOUT",\n'
                '    "suggestions": [\n'
                '      "Retry the request after a brief delay",\n'
                '      "Implement exponential backoff for server errors",\n'
                '      "Contact support if error persists with request_id"\n'
                "    ]\n"
                "  }\n"
                "}\n"
                "```\n\n"
                "## **Response Headers**\n\n"
                "### **Standard Headers (All Responses)**\n"
                "```http\n"
                "Content-Type: application/json; charset=utf-8\n"
                "X-Request-ID: req_abc123def456ghi789\n"
                "X-Response-Time: 245ms\n"
                "Date: Fri, 22 Jun 2025 15:30:45 GMT\n"
                "```\n\n"
                "### **Rate Limiting Headers**\n"
                "```http\n"
                "X-RateLimit-Limit: 1000\n"
                "X-RateLimit-Remaining: 999\n"
                "X-RateLimit-Reset: 1719067845\n"
                "X-RateLimit-Window: 60\n"
                "```\n\n"
                "**Header Descriptions**:\n"
                "- `X-RateLimit-Limit`: Maximum requests per time window\n"
                "- `X-RateLimit-Remaining`: Requests remaining in current window\n"
                "- `X-RateLimit-Reset`: Unix timestamp when limit resets\n"
                "- `X-RateLimit-Window`: Time window in seconds\n\n"
                "### **Error-Specific Headers**\n"
                "```http\n"
                "# For 429 Rate Limited responses\n"
                "Retry-After: 60\n\n"
                "# For 503 Service Unavailable responses\n"
                "Retry-After: 300\n\n"
                "# For authentication errors\n"
                'WWW-Authenticate: Bearer realm="Revenium API"\n'
                "```\n\n"
                "## **Response Processing Guidelines**\n\n"
                "### **Success Response Handling**\n"
                "```python\n"
                "async def handle_success_response(response):\n"
                "    if response.status == 201:\n"
                "        data = await response.json()\n"
                "        transaction_id = data['transaction_id']\n"
                "        print(f'Transaction submitted: {transaction_id}')\n"
                "        return data\n"
                "    elif response.status == 200:\n"
                "        data = await response.json()\n"
                "        return data\n"
                "```\n\n"
                "### **Error Response Handling**\n"
                "```python\n"
                "async def handle_error_response(response):\n"
                "    error_data = await response.json()\n"
                "    error_type = error_data.get('error')\n"
                "    message = error_data.get('message')\n"
                "    \n"
                "    if response.status == 400:\n"
                "        # Handle validation errors\n"
                "        field_errors = error_data.get('details', {}).get('field_errors', [])\n"
                "        for field_error in field_errors:\n"
                "            print(f\"Field {field_error['field']}: {field_error['error']}\")\n"
                "    elif response.status == 429:\n"
                "        # Handle rate limiting\n"
                "        retry_after = error_data.get('details', {}).get('retry_after', 60)\n"
                "        await asyncio.sleep(retry_after)\n"
                "    elif response.status >= 500:\n"
                "        # Handle server errors with exponential backoff\n"
                "        request_id = error_data.get('details', {}).get('request_id')\n"
                '        print(f"Server error (request_id: {request_id}): {message}")\n'
                "```\n\n"
                "### **Response Validation**\n"
                "```python\n"
                "def validate_response_format(data, expected_fields):\n"
                '    """Validate response contains expected fields."""\n'
                "    missing_fields = []\n"
                "    for field in expected_fields:\n"
                "        if field not in data:\n"
                "            missing_fields.append(field)\n"
                "    \n"
                "    if missing_fields:\n"
                '        raise ValueError(f"Missing expected fields: {missing_fields}")\n'
                "    \n"
                "    return True\n"
                "```\n\n"
                "## **Content-Type Handling**\n\n"
                "### **Request Content-Type**\n"
                "- **Required**: `application/json` for all POST/PUT requests\n"
                "- **Character Encoding**: UTF-8 (default)\n"
                "- **JSON Format**: Valid JSON with proper escaping\n\n"
                "### **Response Content-Type**\n"
                "- **Standard**: `application/json; charset=utf-8`\n"
                "- **Error Responses**: Always JSON format\n"
                "- **Empty Responses**: May have `application/json` with empty body\n\n"
                "**Next Steps**: Use `get_rate_limits()` for rate limiting details\n\n"
                "**Note**: Response formats are current as of tool version. "
                "Always validate against the latest API documentation for production use.",
            )
        ]

    async def _handle_get_integration_config(
        self, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get integration config action - provides environment setup guidance."""
        api_base_url = configured_api_base_url()
        language = arguments.get("language", "python")
        return [
            TextContent(
                type="text",
                text="# **Integration Configuration**\n\n"
                "## **Environment Setup**\n\n"
                "### **Required Environment Variables**\n\n"
                "**REVENIUM_API_KEY**\n"
                "- Description: Your Revenium API key for authentication\n"
                "- Format: `rev_[a-zA-Z0-9]{32}`\n"
                "- Example: `rev_abc123def456ghi789jkl012mno345pq`\n"
                "- Where to find: Revenium Dashboard > Settings > API Keys\n\n"
                "### **Optional Environment Variables**\n\n"
                "**REVENIUM_BASE_URL**\n"
                "- Description: Custom API base URL\n"
                "- Default: `" + api_base_url + "`\n"
                "- Use cases: Testing, On-premise deployments\n\n"
                "**REVENIUM_TIMEOUT**\n"
                "- Description: Request timeout in seconds\n"
                "- Default: 30\n"
                "- Type: Integer\n\n"
                f"## **{language.title()} Configuration**\n\n"
                "### **.env File**\n"
                "```bash\n"
                "# Revenium API Configuration\n"
                "REVENIUM_API_KEY=rev_your_key_here\n"
                "REVENIUM_BASE_URL=" + api_base_url + "\n"
                "REVENIUM_TIMEOUT=30\n"
                "```\n\n"
                "### **Code Example**\n"
                "```python\n"
                "import os\n"
                "from typing import Optional\n\n"
                "# Load configuration from environment\n"
                "api_key = os.getenv('REVENIUM_API_KEY')\n"
                "base_url = os.getenv('REVENIUM_BASE_URL', '" + api_base_url + "')\n"
                "timeout = int(os.getenv('REVENIUM_TIMEOUT', '30'))\n\n"
                "if not api_key:\n"
                "    raise ValueError('REVENIUM_API_KEY environment variable is required')\n\n"
                "# HTTP headers for API requests\n"
                "headers = {\n"
                "    'Authorization': f'Bearer {api_key}',\n"
                "    'Content-Type': 'application/json',\n"
                "    'x-api-key': api_key\n"
                "}\n"
                "```\n\n"
                "## **Security Best Practices**\n\n"
                "1. **Never hardcode API keys** in source code\n"
                "2. **Use environment variables** or secure key management systems\n"
                "3. **Rotate API keys regularly** (recommended: every 90 days)\n"
                "4. **Use different keys** for different environments (dev/staging/prod)\n"
                "5. **Monitor API key usage** for suspicious activity\n"
                "6. **Restrict API key permissions** to minimum required scope\n\n"
                "## **Troubleshooting**\n\n"
                "### **Common Issues**\n"
                "- **401 Unauthorized**: Check API key format and validity\n"
                "- **403 Forbidden**: Verify API key has required permissions\n"
                "- **Connection Timeout**: Check network connectivity and timeout settings\n"
                "- **SSL Errors**: Ensure proper SSL/TLS configuration\n\n"
                "### **Debugging Tips**\n"
                "- Enable request logging to see full HTTP requests/responses\n"
                "- Verify environment variables are loaded correctly\n"
                "- Test with a simple API call first (e.g., get capabilities)\n"
                "- Check API key permissions in Revenium Dashboard\n\n"
                "**Note**: Configuration requirements may change. Always refer to "
                "the latest documentation for current setup instructions.",
            )
        ]

    async def _handle_get_rate_limits(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get rate limits action - provides API rate limiting information."""
        return [
            TextContent(
                type="text",
                text="# **API Rate Limits**\n\n"
                "## **Rate Limit Overview**\n\n"
                "Revenium API implements rate limiting to ensure fair usage and system stability.\n\n"
                "### **Transaction Submission Limits**\n"
                "- **Requests per minute**: 1,000\n"
                "- **Requests per hour**: 50,000\n"
                "- **Burst limit**: 100 requests in 10 seconds\n"
                "- **Concurrent requests**: 10\n\n"
                "### **Verification Limits**\n"
                "- **Requests per minute**: 100\n"
                "- **Requests per hour**: 5,000\n\n"
                "## **Rate Limit Headers**\n\n"
                "API responses include rate limit information:\n\n"
                "```http\n"
                "X-RateLimit-Limit: 1000\n"
                "X-RateLimit-Remaining: 999\n"
                "X-RateLimit-Reset: 1640995200\n"
                "```\n\n"
                "- **X-RateLimit-Limit**: Maximum requests allowed per time window\n"
                "- **X-RateLimit-Remaining**: Requests remaining in current window\n"
                "- **X-RateLimit-Reset**: Unix timestamp when limit resets\n\n"
                "## **Rate Limit Exceeded Response**\n\n"
                "When rate limit is exceeded, you'll receive:\n\n"
                "```http\n"
                "HTTP/1.1 429 Too Many Requests\n"
                "Content-Type: application/json\n"
                "Retry-After: 60\n\n"
                "{\n"
                '  "error": "rate_limit_exceeded",\n'
                '  "message": "Rate limit exceeded. Please retry after 60 seconds.",\n'
                '  "retry_after": 60\n'
                "}\n"
                "```\n\n"
                "## **Retry Strategies**\n\n"
                "### **Exponential Backoff**\n"
                "```python\n"
                "import time\n"
                "import random\n\n"
                "def exponential_backoff_retry(func, max_retries=5):\n"
                "    for attempt in range(max_retries):\n"
                "        try:\n"
                "            return func()\n"
                "        except RateLimitError as e:\n"
                "            if attempt == max_retries - 1:\n"
                "                raise\n"
                "            \n"
                "            # Exponential backoff with jitter\n"
                "            delay = (2 ** attempt) + random.uniform(0, 1)\n"
                "            time.sleep(min(delay, 60))  # Cap at 60 seconds\n"
                "```\n\n"
                "### **Rate Limit Specific Handling**\n"
                "```python\n"
                "def handle_rate_limit(response):\n"
                "    if response.status_code == 429:\n"
                "        retry_after = int(response.headers.get('Retry-After', 60))\n"
                "        print(f'Rate limited. Waiting {retry_after} seconds...')\n"
                "        time.sleep(retry_after)\n"
                "        return True  # Retry the request\n"
                "    return False\n"
                "```\n\n"
                "## **Best Practices**\n\n"
                "1. **Monitor rate limit headers** in every response\n"
                "2. **Implement exponential backoff** for 429 responses\n"
                "3. **Use batch operations** when possible to reduce request count\n"
                "4. **Implement circuit breaker pattern** for sustained errors\n"
                "5. **Cache responses** when appropriate to reduce API calls\n"
                "6. **Distribute load** across multiple time windows\n"
                "7. **Use connection pooling** to reduce connection overhead\n\n"
                "## **Rate Limit Optimization**\n\n"
                "### **Batch Processing**\n"
                "- Submit multiple transactions in a single request when supported\n"
                "- Group verification requests by time ranges\n\n"
                "### **Intelligent Scheduling**\n"
                "- Spread requests evenly across time windows\n"
                "- Avoid burst patterns that quickly exhaust limits\n\n"
                "### **Caching Strategy**\n"
                "- Cache static data (model lists, provider information)\n"
                "- Use conditional requests with ETags when available\n\n"
                "**Note**: Rate limits may be adjusted based on usage patterns and "
                "system capacity. Monitor the API documentation for updates.",
            )
        ]

    async def _handle_get_integration_guide(
        self, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get integration guide action - provides comprehensive integration guidance."""
        language = arguments.get("language", "python")
        use_case = arguments.get("use_case", "ai_transaction_submission")

        # Validate supported languages
        if language.lower() == "java":
            from ..common.error_handling import (
                create_structured_validation_error,
                raise_structured_error,
            )

            error = create_structured_validation_error(
                message="Java integration guide is not supported",
                field="language",
                value=language,
                suggestions=[
                    "Use language='python' for comprehensive Python integration guidance",
                    "Use language='javascript' for Node.js integration guidance with official package references",
                    "Supported languages are: python, javascript",
                ],
                examples={
                    "python_guide": "get_integration_guide(language='python')",
                    "javascript_guide": "get_integration_guide(language='javascript')",
                    "supported_languages": ["python", "javascript"],
                },
            )
            raise_structured_error(error)

        # Route to language-specific implementations
        if language.lower() == "javascript":
            return await self._get_javascript_integration_guide(use_case)
        else:
            # Default to Python (includes "python" and any other values)
            return await self._get_python_integration_guide(use_case)

    async def _get_python_integration_guide(
        self, use_case: str
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Get Python-specific integration guide."""
        api_base_url = configured_api_base_url()
        return [
            TextContent(
                type="text",
                text="# **Complete Integration Guide**\n\n"
                f"## **Python Integration for {use_case.replace('_', ' ').title()}**\n\n"
                "### **Prerequisites**\n\n"
                "1. **Revenium API Key** - Get from Dashboard > Settings > API Keys\n"
                "2. **Python 3.8+** - Required for async/await support\n"
                "3. **HTTP Client Library** - `aiohttp` recommended for async operations\n\n"
                "```bash\n"
                "pip install aiohttp python-dotenv\n"
                "```\n\n"
                "### **Step 1: Environment Setup**\n\n"
                "Create `.env` file:\n"
                "```bash\n"
                "REVENIUM_API_KEY=rev_your_key_here\n"
                "REVENIUM_BASE_URL=" + api_base_url + "\n"
                "```\n\n"
                "### **Step 2: Basic Client Implementation**\n\n"
                "```python\n"
                "import os\n"
                "import aiohttp\n"
                "import asyncio\n"
                "from typing import Dict, Any, Optional\n"
                "from dotenv import load_dotenv\n\n"
                "load_dotenv()\n\n"
                "class ReveniumMeteringClient:\n"
                "    def __init__(self):\n"
                "        self.api_key = os.getenv('REVENIUM_API_KEY')\n"
                "        self.base_url = os.getenv('REVENIUM_BASE_URL', '" + api_base_url + "')\n"
                "        \n"
                "        if not self.api_key:\n"
                "            raise ValueError('REVENIUM_API_KEY environment variable required')\n"
                "        \n"
                "        self.headers = {\n"
                "            'Authorization': f'Bearer {self.api_key}',\n"
                "            'Content-Type': 'application/json',\n"
                "            'x-api-key': self.api_key\n"
                "        }\n\n"
                "    async def submit_transaction(self, transaction_data: Dict[str, Any]) -> Dict[str, Any]:\n"
                '        """Submit AI transaction for metering."""\n'
                "        url = f'{self.base_url}/meter/v2/ai/completions'\n"
                "        \n"
                "        async with aiohttp.ClientSession() as session:\n"
                "            async with session.post(url, json=transaction_data, headers=self.headers) as response:\n"
                "                if response.status == 201:\n"
                "                    return await response.json()\n"
                "                elif response.status == 429:\n"
                "                    retry_after = int(response.headers.get('Retry-After', 60))\n"
                "                    raise RateLimitError(f'Rate limited. Retry after {retry_after} seconds')\n"
                "                else:\n"
                "                    error_data = await response.json()\n"
                "                    raise APIError(f'API Error {response.status}: {error_data}')\n"
                "```\n\n"
                "### **Step 3: Error Handling**\n\n"
                "```python\n"
                "class APIError(Exception):\n"
                "    pass\n\n"
                "class RateLimitError(APIError):\n"
                "    pass\n\n"
                "async def submit_with_retry(client, transaction_data, max_retries=3):\n"
                '    """Submit transaction with automatic retry logic."""\n'
                "    for attempt in range(max_retries):\n"
                "        try:\n"
                "            return await client.submit_transaction(transaction_data)\n"
                "        except RateLimitError as e:\n"
                "            if attempt == max_retries - 1:\n"
                "                raise\n"
                "            await asyncio.sleep(2 ** attempt)  # Exponential backoff\n"
                "        except APIError as e:\n"
                "            print(f'API Error on attempt {attempt + 1}: {e}')\n"
                "            if attempt == max_retries - 1:\n"
                "                raise\n"
                "```\n\n"
                "### **Step 4: Complete Example**\n\n"
                "```python\n"
                "async def main():\n"
                "    client = ReveniumMeteringClient()\n"
                "    \n"
                "    # Example transaction data\n"
                "    transaction = {\n"
                "        'model': 'gpt-4o',\n"
                "        'provider': 'openai',\n"
                "        'inputTokenCount': 1500,\n"
                "        'outputTokenCount': 800,\n"
                "        'requestDuration': 2500,\n"
                "        'requestTime': '2024-01-01T00:00:00Z',\n"
                "        'completionStartTime': '2024-01-01T00:00:01Z',\n"
                "        'responseTime': '2024-01-01T00:00:02Z',\n"
                "        'stopReason': 'stop',\n"
                "        'organizationName': 'my-org',\n"
                "        'taskType': 'text_generation'\n"
                "    }\n"
                "    \n"
                "    try:\n"
                "        result = await submit_with_retry(client, transaction)\n"
                "        print(f'Transaction submitted: {result[\"transaction_id\"]}')\n"
                "    except Exception as e:\n"
                "        print(f'Failed to submit transaction: {e}')\n\n"
                "if __name__ == '__main__':\n"
                "    asyncio.run(main())\n"
                "```\n\n"
                "### **Step 5: Testing and Validation**\n\n"
                "1. **Test with staging environment** first\n"
                "2. **Verify transactions appear** in Revenium Dashboard\n"
                "3. **Test error handling** with invalid data\n"
                "4. **Monitor rate limits** during high-volume testing\n"
                "5. **Validate cost calculations** match expected values\n\n"
                "### **Production Considerations**\n\n"
                "1. **Connection Pooling**: Use persistent HTTP connections\n"
                "2. **Logging**: Implement comprehensive request/response logging\n"
                "3. **Monitoring**: Track API response times and error rates\n"
                "4. **Circuit Breaker**: Implement circuit breaker for API failures\n"
                "5. **Graceful Degradation**: Handle API unavailability gracefully\n\n"
                "### **Additional Resources**\n\n"
                "- **API Documentation**: Latest endpoint specifications\n"
                "- **Model Validation**: Use AI models tools to verify compatibility\n"
                "- **Dashboard**: Monitor transactions and costs in real-time\n"
                "- **Support**: Contact support for integration assistance\n\n"
                "**Note**: This guide provides a foundation for integration. "
                "Customize based on your specific requirements and architecture.",
            )
        ]

    async def _get_javascript_integration_guide(
        self, use_case: str
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Get JavaScript/Node.js-specific integration guide with official package references."""
        api_base_url = configured_api_base_url()
        return [
            TextContent(
                type="text",
                text="# **Complete Integration Guide**\n\n"
                f"## **JavaScript/Node.js Integration for {use_case.replace('_', ' ').title()}**\n\n"
                "### **🚀 Official Revenium Node.js Package (Recommended)**\n\n"
                "**For production use, install Revenium's official Node.js package:**\n"
                "📦 **`@revenium/middleware`** - https://www.npmjs.com/package/@revenium/middleware\n\n"
                "```bash\n"
                "npm install @revenium/middleware\n"
                "```\n\n"
                "The official package provides:\n"
                "- ✅ **Production-ready implementations** with full TypeScript support\n"
                "- ✅ **Comprehensive up-to-date examples** maintained by the Revenium team\n"
                "- ✅ **Latest API compatibility** and automatic updates\n\n"
                "**⚠️ Important**: Always obtain the latest examples and implementation guidance from the `@revenium/middleware` package above, as it is continuously updated with the most current API specifications and best practices.\n\n"
                "### **Basic Integration Overview**\n\n"
                "For basic integration concepts, the general approach involves:\n\n"
                "1. **Install `@revenium/middleware`** from npm\n"
                "2. **Configure API credentials** using environment variables\n"
                "3. **Add small code snippet to wrap normal AI calls with Revenium metering**\n"
                "### **Environment Setup**\n\n"
                "```bash\n"
                "# Environment variables read by @revenium/middleware\n"
                "REVENIUM_METERING_API_KEY=rev_your_key_here\n"
                "REVENIUM_METERING_BASE_URL=" + api_base_url + "\n"
                "```\n\n"
                "### **Next Steps**\n\n"
                "1. **Visit Revenium**: https://app.revenium.ai and review the get connected section\n"
                "2. **Review the latest documentation** and examples provided there\n"
                "3. **Install `@revenium/middleware`**\n"
                "4. **Follow the official integration examples** for your specific use case\n\n"
                "### **Support Resources**\n\n"
                "- **Get Connected**: https://app.revenium.ai\n"
                "- **API Documentation**: Latest endpoint specifications\n"
                "- **Dashboard**: Monitor transactions and costs in real-time\n"
                "- **Support**: Contact support for integration assistance\n\n"
                "**Note**: This MCP tool provides Python-focused integration guidance. "
                "For JavaScript/Node.js, refer to the `@revenium/middleware` README on npm for the most current and comprehensive implementation examples.",
            )
        ]

    # Tiered Capability Action Handlers (Progressive Discovery)
    async def _handle_get_submission_capabilities(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get submission capabilities action - provides complete field specifications, validation rules, and submission examples."""
        # Get UCM capabilities if available (following established pattern)
        ucm_capabilities = None
        if self.ucm_helper:
            try:
                ucm_capabilities = await self.ucm_helper.ucm.get_capabilities("metering")
            except Exception:
                # Use static content if UCM unavailable
                pass

        content = await self._build_submission_capabilities_content(ucm_capabilities)
        return [TextContent(type="text", text=content)]

    async def _handle_get_lookup_capabilities(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get lookup capabilities action - provides transaction lookup methods, detail control, and pagination optimization."""
        # Get UCM capabilities if available (following established pattern)
        ucm_capabilities = None
        if self.ucm_helper:
            try:
                ucm_capabilities = await self.ucm_helper.ucm.get_capabilities("metering")
            except Exception:
                # Use static content if UCM unavailable
                pass

        content = await self._build_lookup_capabilities_content(ucm_capabilities)
        return [TextContent(type="text", text=content)]

    async def _handle_get_integration_capabilities(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get integration capabilities action - provides API integration guide with code examples for Python and JavaScript."""
        # Get UCM capabilities if available (following established pattern)
        ucm_capabilities = None
        if self.ucm_helper:
            try:
                ucm_capabilities = await self.ucm_helper.ucm.get_capabilities("metering")
            except Exception:
                # Use static content if UCM unavailable
                pass

        content = await self._build_integration_capabilities_content(ucm_capabilities)
        return [TextContent(type="text", text=content)]

    async def _handle_get_validation_capabilities(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get validation capabilities action - provides business rules, critical warnings, and field validation requirements."""
        # Get UCM capabilities if available (following established pattern)
        ucm_capabilities = None
        if self.ucm_helper:
            try:
                ucm_capabilities = await self.ucm_helper.ucm.get_capabilities("metering")
            except Exception:
                # Use static content if UCM unavailable
                pass

        content = await self._build_validation_capabilities_content(ucm_capabilities)
        return [TextContent(type="text", text=content)]

    async def _handle_get_field_documentation(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get field documentation action - provides complete field specifications and compatibility matrix."""
        # Get UCM capabilities if available (following established pattern)
        ucm_capabilities = None
        if self.ucm_helper:
            try:
                ucm_capabilities = await self.ucm_helper.ucm.get_capabilities("metering")
            except Exception:
                # Use static content if UCM unavailable
                pass

        content = await self._build_field_documentation_content(ucm_capabilities)
        return [TextContent(type="text", text=content)]

    async def _handle_get_business_rules(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get business rules action - provides detailed validation requirements and critical warnings."""
        # Get UCM capabilities if available (following established pattern)
        ucm_capabilities = None
        if self.ucm_helper:
            try:
                ucm_capabilities = await self.ucm_helper.ucm.get_capabilities("metering")
            except Exception:
                # Use static content if UCM unavailable
                pass

        content = await self._build_business_rules_content(ucm_capabilities)
        return [TextContent(type="text", text=content)]


# Create consolidated instance for backward compatibility
# Note: UCM-enhanced instances are created in introspection registration
# Module-level instantiation removed to prevent UCM warnings during import
# metering_management = MeteringManagement(ucm_helper=None)
