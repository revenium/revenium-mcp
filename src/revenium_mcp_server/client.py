"""Revenium API client for making HTTP requests to the platform API.

This module provides an async HTTP client wrapper for interacting with
Revenium's platform API endpoints.

Copyright (c) 2024 Revenium
Licensed under the MIT License. See LICENSE file for details.
"""

import asyncio
import json
import os
import re
import uuid as _uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Optional, Required, Set, Tuple, TypedDict, Union, cast
from urllib.parse import quote, urljoin

import httpx
from loguru import logger

from .api_field_mapper import APIFieldMapper
from .auth import AuthConfig, AuthenticationError, get_auth_config, get_bearer_auth_headers
from .auth.caller_scope import ScopedLogin
from .auth.credential_refusals import note_refused_key
from .auth.scoped_caller_policy import refuses_request
from .auth.scoped_login_refusal import (
    OVERSIZED_REACH_CODE,
    OVERSIZED_REACH_STATUS,
    ScopedLoginRefused,
    names_a_feature_gate,
    refusal_before_sending,
    refusal_from_platform,
    refusal_of_an_oversized_reach,
    running_action_is_closed,
    running_action_words_a_feature_gate,
)
from .change_reason_contract import CHANGE_REASON_FIELD, normalized_change_reason
from .config_store import get_config_store, get_config_value
from .endpoint_registry import (
    DEFAULT_APP_BASE_URL,
    KNOWN_APP_BASE_URLS,
    get_endpoint_config,
    get_endpoint_path,
    is_production_platform,
    paired_app_base_url,
    pairing_example,
    requires_new_api_flag,
)
from .exceptions import AlertToolsError
from .log_context import (
    MIN_MASKED_SECRET_LENGTH,
    mask_secret_values,
    redact_headers,
    redact_secrets,
    secret_field_values,
)
from .logging_config import async_operation_context
from .platform_api_key import RefusedApiKeyError
from .platform_lockout import lockout_message, platform_lockouts, stated_wait_seconds


# SeatUtilizationService.MAX_RANGE_DAYS upstream. The server rejects a span of
# MORE than this many days, so a 366-day window is still legal (unlike the
# PR-health window, whose bound is exclusive). Shared with the tool layer so the
# pre-flight check and the client guard cannot drift apart.
SEAT_UTILIZATION_MAX_RANGE_DAYS = 366


class PrHealthSettingsPayload(TypedDict, total=False):
    """PUT body for a team's PR-health settings, under the API's wire names.

    Only the threshold pair is required; the server leaves every other stored
    field unchanged when it is absent from the body.
    """

    agingDays: Required[int]
    rottingDays: Required[int]
    assistedOnly: bool
    automationPatterns: List[str]
    cutoffDate: str
    excludedRepos: List[str]


class PrHealthDigestSettingsPayload(TypedDict, total=False):
    """PUT body for a team's PR-health digest settings, under the API's wire names.

    Every field is optional: the server leaves an absent or null field unchanged,
    a list replaces the stored one and an empty list clears it.
    """

    enabled: bool
    rottingAlertEnabled: bool
    dayOfWeek: str
    hourOfDay: int
    timezone: str
    slackConfigurationIds: List[str]
    emailAddresses: List[str]


def _new_idempotency_key() -> str:
    """Return a fresh UUID4 string for use as an Idempotency-Key header.

    Generated once per client-method call; the same key flows through any
    transient retries inside _request_with_retry, so the backend dedupes
    correctly when the network blips mid-request.
    """
    return str(_uuid.uuid4())


# A read that met a server error is resent at most once (Jason's D12): repeated
# resends multiplied across page walks and the tool-level rerun.
READ_SERVER_ERROR_RETRIES = 1


IDEMPOTENCY_KEY_HEADER = "Idempotency-Key"

_RECORD_ID_REQUIRED = (
    "A record id is required: an empty id would address the whole collection "
    "instead of one record"
)

# Verified on dev 2026-10-22: the value is case-sensitive (ADVISORY is
# ignored), and the platform drops the advisory rows whenever ruleId is sent.
ENFORCEMENT_RULES_ADVISORY_INCLUDE = "advisory"
ENFORCEMENT_RULES_NOTIFY_ONLY_INCLUDE = "notify-only"


def _retries_for(method: str, configured: int, headers: Optional[Dict[str, str]] = None) -> int:
    if method.upper() == "GET":
        return min(configured, READ_SERVER_ERROR_RETRIES)
    if headers and IDEMPOTENCY_KEY_HEADER in headers:
        return configured
    # A write the platform may already have committed is never resent without
    # a key it can dedupe on (BACK-4841).
    return 0


def _idempotency_headers(key: Optional[str] = None) -> Dict[str, str]:
    return {IDEMPOTENCY_KEY_HEADER: key if key is not None else _new_idempotency_key()}


class RetriedErrors:
    """The last platform error a retry answered, for a caller that cuts reads short."""

    def __init__(self) -> None:
        self.last: Optional["ReveniumAPIError"] = None


_retried_errors: ContextVar[Optional[RetriedErrors]] = ContextVar("retried_errors", default=None)


@contextmanager
def recording_retried_errors() -> Iterator[RetriedErrors]:
    """Record the errors _request_with_retry retries within this context."""
    record = RetriedErrors()
    token = _retried_errors.set(record)
    try:
        yield record
    finally:
        _retried_errors.reset(token)


def _note_retried_error(error: "ReveniumAPIError") -> None:
    record = _retried_errors.get()
    if record is not None:
        record.last = error


class ConnectionPoolConfig:
    """Configuration for HTTP connection pooling."""

    def __init__(
        self,
        max_keepalive_connections: Optional[int] = None,
        max_connections: Optional[int] = None,
        keepalive_expiry: Optional[float] = None,
        timeout: Optional[float] = None,
        enable_http2: Optional[bool] = None,
    ) -> None:
        """Initialize connection pool configuration.

        Args:
            max_keepalive_connections: Maximum keepalive connections
            max_connections: Maximum total connections
            keepalive_expiry: Keepalive expiry time in seconds
            timeout: Request timeout in seconds
            enable_http2: Whether to enable HTTP/2 support
        """
        # Use environment variables or defaults
        self.max_keepalive_connections = max_keepalive_connections or int(
            os.getenv("REVENIUM_HTTP_MAX_KEEPALIVE", "50")
        )
        self.max_connections = max_connections or int(
            os.getenv("REVENIUM_HTTP_MAX_CONNECTIONS", "200")
        )
        self.keepalive_expiry = keepalive_expiry or float(
            os.getenv("REVENIUM_HTTP_KEEPALIVE_EXPIRY", "60.0")
        )
        self.timeout = timeout or float(os.getenv("REVENIUM_HTTP_TIMEOUT", "30.0"))

        # Auto-detect HTTP/2 support if not explicitly set
        if enable_http2 is None:
            try:
                import h2  # noqa: F401

                self.enable_http2 = True
                logger.debug("HTTP/2 support auto-detected")
            except ImportError:
                self.enable_http2 = False
                logger.debug("HTTP/2 support not available, using HTTP/1.1")
        else:
            self.enable_http2 = enable_http2


@lru_cache(maxsize=1)
def get_shared_http_client(config: Optional[ConnectionPoolConfig] = None) -> httpx.AsyncClient:
    """Get a shared HTTP client instance with configurable connection pooling.

    This singleton pattern ensures all ReveniumClient instances share the same
    connection pool, reducing overhead and improving performance.

    Args:
        config: Connection pool configuration. If None, uses default config.

    Returns:
        Shared httpx.AsyncClient instance with connection pooling optimization
    """
    if config is None:
        config = ConnectionPoolConfig()

    client = httpx.AsyncClient(
        timeout=httpx.Timeout(config.timeout),
        # Configurable connection pooling for enterprise performance
        limits=httpx.Limits(
            max_keepalive_connections=config.max_keepalive_connections,
            max_connections=config.max_connections,
            keepalive_expiry=config.keepalive_expiry,
        ),
        # Enable HTTP/2 based on configuration
        http2=config.enable_http2,
        # Connection pool optimization
        transport=httpx.AsyncHTTPTransport(
            retries=0, verify=True  # We handle retries at application level
        ),
    )

    logger.info(
        f"Initialized shared HTTP client with connection pooling: "
        f"keepalive={config.max_keepalive_connections}, "
        f"max_conn={config.max_connections}, "
        f"keepalive_expiry={config.keepalive_expiry}s, "
        f"timeout={config.timeout}s, "
        f"http2={config.enable_http2}"
    )
    return client


async def close_shared_http_client() -> None:
    """Close the shared HTTP client.

    This should be called during application shutdown to properly close
    the shared connection pool.
    """
    # Clear the cache to get the client instance
    if get_shared_http_client.cache_info().currsize > 0:
        client = get_shared_http_client()
        await client.aclose()
        # Clear the cache so a new client will be created if needed
        get_shared_http_client.cache_clear()
        logger.info("Shared HTTP client closed and cache cleared")


UNPAIRED_ANALYTICS_HOST = "UNPAIRED_ANALYTICS_HOST"

# specs/openapi/isotope.json declares UNAUTHORIZED as every analytics route's 401 code
# (the key or token is missing or invalid) and FORBIDDEN as its generic 403 code (the
# credential may not make this request). Every other code it declares names a handler's
# own cause. Only from the unpaired production analytics host is a generic code read as
# that host turning away another platform's key; elsewhere FORBIDDEN refuses one request.
GENERIC_REFUSAL_CODES = frozenset({"UNAUTHORIZED", "FORBIDDEN"})
GENERIC_REFUSAL_STATUSES = (401, 403)
REJECTED_CREDENTIAL_STATUS = 401
PERMISSION_REFUSAL_STATUS = 403
PERMISSION_REFUSAL_CODE = "FORBIDDEN"


def _json_body_of(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _code_named_by(body: Any) -> Any:
    """The ``code`` a refusal body names, or None when the body is not a JSON object."""
    return body.get("code") if isinstance(body, dict) else None


def _names_a_code(code: Any) -> bool:
    """Whether a refusal's ``code`` is text that names something; any other value is read as no code."""
    return isinstance(code, str) and bool(code)


def _may_refuse_the_key(status_code: int, body: Any) -> bool:
    """A 401, or a 403 whose body names no cause of its own, may mean the key itself is refused.

    The legacy API answers a revoked, unknown, suspended or expired key with a
    403 that names no code, the same shape as some permission refusals; a 403
    that names a code (``FORBIDDEN`` included) is about this one request.
    """
    if status_code == REJECTED_CREDENTIAL_STATUS:
        return True
    return status_code == PERMISSION_REFUSAL_STATUS and not _names_a_code(_code_named_by(body))


def _lists_coded_errors(body: Any) -> bool:
    """Whether a refusal body's ``errors`` list names a code, such as PERSON_NOT_RECORDED.

    Such a refusal is the platform's own instruction, quoting the caller's values, so a
    value that happens to contain "json" or "format" must not turn it into a generic
    data-format refusal.
    """
    errors = body.get("errors") if isinstance(body, dict) else None
    return isinstance(errors, list) and any(
        isinstance(entry, dict) and _names_a_code(entry.get("code")) for entry in errors
    )


def _names_a_generic_refusal(status_code: Optional[int], code: Any) -> bool:
    return (
        isinstance(code, str)
        and code in GENERIC_REFUSAL_CODES
        and status_code in GENERIC_REFUSAL_STATUSES
    )


class ReveniumAPIError(Exception):
    """Exception raised for Revenium API errors."""

    _platform_text: Optional[str] = None

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        response_data: Optional[Dict] = None,
        code: Optional[str] = None,
        platform_text: Optional[str] = None,
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.response_data = response_data
        self.code = code
        self._platform_text = platform_text
        super().__init__(self.message)

    @property
    def names_a_missing_id(self) -> bool:
        """The platform holds no record under the id: a 404, or a 400 that cannot decode it."""
        if self.status_code == 404:
            return True
        return (
            self.status_code == 400
            and "failed to decode hashed id" in str(self.response_data).lower()
        )

    @property
    def answers_an_unmapped_route(self) -> bool:
        """A 404 for a path the platform maps no route to, as a release before the endpoint answers.

        Valid only for routes served by the platform's v2 controllers whose every
        own 404 is a NotFoundException or NotFoundAccessDeniedException carrying a
        message: the change-history routes, unpaid totals by organization and the
        people-directory search. The
        v2 ``ErrorHandler`` renders those as an ApiError whose ``message`` names
        what is missing. A path no controller maps falls outside that
        package-scoped handler to Spring Boot's default error body, which has no
        message. The platform answers problem+json only on its chat routes, so on
        these routes a problem body is never its own not-found either.
        """
        return self.status_code == 404 and not self._api_error_names_what_is_missing

    @property
    def _api_error_names_what_is_missing(self) -> bool:
        body = self.response_data.get("error_data") if isinstance(self.response_data, dict) else None
        message = body.get("message") if isinstance(body, dict) else None
        return isinstance(message, str) and bool(message.strip())

    @property
    def blames_unpaired_analytics_host(self) -> bool:
        """The analytics read went to the production analytics host for a non-production
        platform, so the message carries the configuration fix, not a platform answer."""
        return self.code == UNPAIRED_ANALYTICS_HOST

    @property
    def rejects_the_credential(self) -> bool:
        """The platform rejected the API key or token itself (HTTP 401), so every
        request sent with it is refused the same way."""
        return self.status_code == REJECTED_CREDENTIAL_STATUS

    @property
    def refuses_permission(self) -> bool:
        """The credential may not make this request: a 403 whose body, JSON or
        problem, names ``FORBIDDEN``. It says nothing about any other request, and
        an unpaired analytics host answering the same way is that host's refusal instead."""
        return (
            self.status_code == PERMISSION_REFUSAL_STATUS
            and self._body_code == PERMISSION_REFUSAL_CODE
            and not self.blames_unpaired_analytics_host
        )

    @property
    def platform_code(self) -> Any:
        """The ``code`` the refusal body names, or None."""
        return self._body_code

    @property
    def lists_coded_errors(self) -> bool:
        """Whether the refusal body's ``errors`` list names a code (``_lists_coded_errors``)."""
        return _lists_coded_errors(self._refusal_body)

    @property
    def _body_code(self) -> Any:
        return _code_named_by(self._refusal_body)

    @property
    def _refusal_body(self) -> Any:
        """The platform's refusal body: ``error_data`` when wrapped, else ``response_data`` itself."""
        if not isinstance(self.response_data, dict):
            return None
        return self.response_data.get("error_data", self.response_data)

    @property
    def platform_message(self) -> str:
        """The platform's own error text, before ``_request`` rewrites it into guidance."""
        if self._platform_text is not None:
            return self._platform_text
        body = self.response_data.get("error_data") if isinstance(self.response_data, dict) else None
        if body is not None:
            return _sanitize_error_text(ReveniumClient._format_error_response(body))
        return self.message.removeprefix(f"HTTP {self.status_code}: ")


class AnalyticsHostMisconfiguredError(ValueError):
    """The analytics host this server is configured with cannot be sent a request."""


class OrganizationNameUnresolvedError(ValueError):
    """An organization name the search cannot turn into exactly one id."""

    def __init__(self, message: str, matched_ids: Optional[List[Any]] = None) -> None:
        self.message = message
        self.matched_ids = list(matched_ids or [])
        super().__init__(message)


# BACK-1313: HTTP error sanitizers. The dev backend sometimes returns plain-text
# error bodies with a Python dict-repr suffix (`<msg> - {'error': '<msg>'}`)
# and an internal `Error ID: <name>_<digits>` token. Both leak framework
# internals to the caller. The sanitizers strip the leak shapes before the
# message reaches ReveniumAPIError.
_DICT_REPR_SUFFIX = re.compile(
    r"\s*-\s*\{['\"]error['\"]\s*:\s*['\"][^'\"\n]*['\"]\s*\}\s*$",
)
_INTERNAL_ERROR_ID = re.compile(r"\s*Error ID:\s*\w+_\d+\s*\n?")


def _strip_dict_repr_suffix(text: str) -> str:
    """Drop a trailing `- {'error': '<...>'}` Python dict-repr from `text`.

    Conservative: only strips when the trailing brace block is a single-key
    `'error'` dict (single- or double-quoted). Set/tuple reprs and dicts with
    other keys are not stripped — the audit-observed leak shape is the
    duplicated-error shape.
    """
    return _DICT_REPR_SUFFIX.sub("", text)


def _strip_internal_error_id(text: str) -> str:
    """Drop an `Error ID: <name>_<digits>` token from anywhere in `text`.

    If stripping the Error ID would leave an empty string (i.e. the body was
    nothing but the Error ID token), preserve the original text so callers
    don't receive a completely opaque error envelope.
    """
    stripped = _INTERNAL_ERROR_ID.sub(" ", text).strip()
    return stripped if stripped else text.strip()


# BACK-2941: a fully qualified Java/Kotlin class name in an upstream error body.
# Spring's type-conversion failures quote the target type in full — e.g.
# `io.hypercurrent.profitstream.model.entity.ExecutionStatus` — and echoing that
# verbatim publishes internal implementation naming to anyone who can call this
# server. Requires at least two lowercase package segments before a CamelCase
# tail so ordinary prose and hostnames are left alone.
_FQ_CLASS_NAME_PATTERN = r"\b(?:[a-z][a-z0-9_]*\.){2,}(?P<simple_name>[A-Z][A-Za-z0-9_$]*)\b"

# BACK-7507: a refusal can quote the caller's email address for them to send back
# verbatim (PERSON_NOT_RECORDED), and `jane.doe.Smith@acme.com` has a class name's
# shape up to the @. An address is matched first and kept whole; a Java object's
# `pkg.Type@1a2b3c` identity has no dotted domain, so it is still shortened.
# Every character RFC 5322 allows in an unquoted local part, so no valid address is cut.
_EMAIL_LOCAL_PART_CHARACTER = r"[\w.!#$%&'*+/=?^`{|}~\-]"
_EMAIL_ADDRESS_PATTERN = (
    rf"(?<!{_EMAIL_LOCAL_PART_CHARACTER}){_EMAIL_LOCAL_PART_CHARACTER}+@[\w\-]+(?:\.[\w\-]+)+"
)
_EMAIL_ADDRESS_OR_FQ_CLASS_NAME = re.compile(rf"(?P<address>{_EMAIL_ADDRESS_PATTERN})|{_FQ_CLASS_NAME_PATTERN}")

# BACK-2941: the shape Spring uses when a request parameter cannot be bound.
_TYPE_CONVERSION_FAILURE = re.compile(
    r"failed to convert (?:value of type .*? to required type|from type)",
    re.IGNORECASE,
)
_REJECTED_VALUE = re.compile(r"for value \[([^\]]*)\]")


def _strip_internal_class_names(text: str) -> str:
    """Replace fully qualified internal class names with their simple names.

    `io.hypercurrent.profitstream.model.entity.ExecutionStatus` becomes
    `ExecutionStatus`, which still tells the caller which field was rejected
    without publishing the backend's package layout. An email address is left whole.
    """
    return _EMAIL_ADDRESS_OR_FQ_CLASS_NAME.sub(
        lambda match: match["address"] or match["simple_name"], text
    )


_LOGGED_RESPONSE_TEXT_LIMIT = 1000


def _head(text: Optional[str]) -> Optional[str]:
    return text[:_LOGGED_RESPONSE_TEXT_LIMIT] if text else None


_FIELDLESS_DETAIL_KEY = "error"


def _detail_text(key: str, text: str) -> str:
    """One ``details`` entry of a refusal, naming its field unless the text already starts with it."""
    if key == _FIELDLESS_DETAIL_KEY or re.match(rf"{re.escape(key)}[\s:]", text, re.IGNORECASE):
        return text
    return f"{key}: {text}"


def _sanitize_error_text(text: str) -> str:
    """Apply the HTTP-error sanitizers in the right order.

    Internal Error ID first (it can appear as a leading line), then the
    dict-repr suffix (anchored at end), then fully qualified internal class
    names anywhere in what is left. All three helpers are idempotent.
    """
    return _strip_internal_class_names(_strip_dict_repr_suffix(_strip_internal_error_id(text)))


_TIMEOUT_PHASES: Dict[type, Tuple[str, str]] = {
    httpx.ReadTimeout: ("read", "the platform did not answer"),
    httpx.WriteTimeout: ("write", "could not finish sending"),
    httpx.ConnectTimeout: ("connect", "could not connect to the platform for"),
    httpx.PoolTimeout: ("pool", "no free connection to the platform for"),
}


def _transport_failure_message(
    error: httpx.RequestError, method: str, endpoint: str, timeout: Any
) -> str:
    """The caller-facing text for a request that never got an HTTP answer.

    httpx raises its timeouts with no message, so the text names the
    operation, the phase that ran out and the wait the client applied.
    """
    error_type = type(error).__name__
    phase = _TIMEOUT_PHASES.get(type(error))
    if phase is None:
        return f"Request failed: {str(error) or error_type}"
    attribute, wording = phase
    seconds = getattr(timeout, attribute, None)
    wait = (
        f" within {seconds:g} seconds"
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool)
        else ""
    )
    return f"Request failed: {wording} {method} {endpoint}{wait} ({error_type})"


_PROBLEM_ERRORS_SHOWN = 10
_PROBLEM_OPTIONS_SHOWN = 20
_PROBLEM_RECEIVED_MAX_CHARS = 100
_PROBLEM_LINE_MAX_CHARS = 300


def _more_suffix(total: int, shown: int) -> str:
    return f", and {total - shown} more" if total > shown else ""


def _problem_received_text(received: Any) -> Optional[str]:
    if received is None:
        return "null"
    if isinstance(received, (str, int, float, bool)):
        text = str(received)
    else:
        try:
            text = json.dumps(received)
        except (TypeError, ValueError):
            return None
    return text[:_PROBLEM_RECEIVED_MAX_CHARS]


def _problem_error_field(entry: Dict[str, Any]) -> str:
    path = entry.get("path")
    if isinstance(path, list):
        return ".".join(str(part) for part in path)
    for candidate in (path, entry.get("field")):
        if candidate not in (None, ""):
            return str(candidate)
    return ""


def _problem_error_line(entry: Dict[str, Any]) -> str:
    field = _problem_error_field(entry)
    message = str(entry.get("message") or "invalid value")
    details: List[str] = []
    if "received" in entry:
        received = _problem_received_text(entry["received"])
        if received is not None:
            details.append(f"received: {received}")
    options = entry.get("options")
    if isinstance(options, list) and options:
        shown = ", ".join(str(option) for option in options[:_PROBLEM_OPTIONS_SHOWN])
        details.append(
            f"accepted values: {shown}"
            f"{_more_suffix(len(options), _PROBLEM_OPTIONS_SHOWN)}"
        )
    line = f"- {field}: {message}" if field else f"- {message}"
    if details:
        line = f"{line} ({'; '.join(details)})"
    if len(line) > _PROBLEM_LINE_MAX_CHARS:
        return f"{line[: _PROBLEM_LINE_MAX_CHARS - 3]}..."
    return line


def _problem_details_message(problem: Any, status_code: int) -> str:
    """The caller-facing text of an RFC 7807 refusal.

    The summary (`detail`, else `title`) followed by one line per entry of the
    analytics service's `errors` list, so the caller learns which field was
    refused, what was received and which values are accepted. The text is
    sanitized like every other HTTP error. Never raises:
    this runs while the error is being built, and a failure here would replace
    the refusal's status and code with an unexpected-error wrapper.
    """
    if not isinstance(problem, dict):
        return f"HTTP {status_code}"
    summary = _sanitize_error_text(
        str(problem.get("detail") or problem.get("title") or f"HTTP {status_code}")
    )
    try:
        errors = problem.get("errors")
        if not isinstance(errors, list):
            return summary
        entries = [entry for entry in errors if isinstance(entry, dict)]
        lines = [_problem_error_line(entry) for entry in entries[:_PROBLEM_ERRORS_SHOWN]]
        if len(entries) > _PROBLEM_ERRORS_SHOWN:
            lines.append(f"- and {len(entries) - _PROBLEM_ERRORS_SHOWN} more")
    except Exception:
        return summary
    return _sanitize_error_text("\n".join([summary, *lines]))


# The organizations list narrows by `query` server side, so an exact name is
# normally on the first page; the cap bounds a loose query that matches many.
_ORGANIZATION_NAME_SCAN_MAX_PAGES = 10


class ReveniumClient:
    """Async HTTP client for Revenium Platform API."""

    _SEGMENT_RESOURCE_MAP: Dict[str, Tuple[str, str]] = {
        "products": ("Product", "Products"),
        "sources": ("Source", "Sources"),
        "subscriptions": ("Subscription", "Subscriptions"),
        "users": ("User", "Users"),
        "subscribers": ("Subscriber", "Subscribers"),
        "credentials": ("Credential", "Credentials"),
        "organizations": ("Organization", "Organizations"),
        "teams": ("Team", "Teams"),
        "tools": ("Tool", "Tools"),
        "anomaly": ("Anomaly", "Anomalies"),
        "anomalies": ("Anomaly", "Anomalies"),
        "alert": ("Alert", "Alerts"),
        "alerts": ("Alert", "Alerts"),
        "metering-element-definitions": ("Metering Element", "Metering Elements"),
        "metering": ("Metering", "Metering"),
        "configurations": ("Configuration", "Configurations"),
        "slack": ("Slack Configuration", "Slack Configurations"),
    }

    def __init__(self, auth_config: Optional[AuthConfig] = None):
        """Initialize the Revenium API client.

        Args:
            auth_config: Authentication configuration. If not provided, will load from environment.
        """
        self._auth_config = auth_config
        self._auth_config_loaded = auth_config is not None

        # Use shared HTTP client for optimal connection pooling performance
        self.client = get_shared_http_client()

        # Update client headers with auth configuration
        # Note: We update headers on each request rather than modifying the shared client
        # to avoid conflicts between different auth configurations

        if self._auth_config_loaded:
            logger.info(
                f"Initialized Revenium client with base URL: {self.auth_config.base_url} (using shared connection pool)"
            )
        else:
            logger.info("Initialized Revenium client with delayed auth configuration loading")

    @property
    def auth_config(self) -> AuthConfig:
        """Get the auth configuration, loading it if necessary."""
        if not self._auth_config_loaded:
            try:
                self._auth_config = get_auth_config()
                self._auth_config_loaded = True
                logger.info(
                    f"Loaded auth configuration with base URL: {self._auth_config.base_url}"
                )
            except RefusedApiKeyError as refusal:
                from .common.auth_response_envelope import auth_error_to_tool_error

                logger.error(f"Failed to load auth configuration: {refusal}")
                raise auth_error_to_tool_error(str(refusal)) from refusal
            except AuthenticationError as exc:
                from .common.auth_response_envelope import (
                    auth_error_to_tool_error,
                    auth_scope_unresolved_to_tool_error,
                    platform_lockout_to_tool_error,
                )

                store = get_config_store()
                seconds_left = store.discovery_lockout_seconds()
                if seconds_left is not None or store.discovery_rate_limited():
                    logger.warning(
                        "Failed to load auth configuration: team discovery held by a "
                        "platform lockout",
                        seconds_left=seconds_left,
                    )
                    raise platform_lockout_to_tool_error(seconds_left) from exc

                exc_msg = str(exc)
                if "REVENIUM_TEAM_ID" in exc_msg:
                    logger.error(
                        "Failed to load auth configuration: API key present but team scope unresolved"
                    )
                    raise auth_scope_unresolved_to_tool_error() from exc

                logger.error(f"Failed to load auth configuration: {exc_msg}")
                raise auth_error_to_tool_error("missing credential") from exc
            except Exception as e:
                logger.error(f"Failed to load auth configuration: {e}")
                raise ValueError(f"Authentication configuration required but not available: {e}")

        # At this point, _auth_config should be loaded
        if self._auth_config is None:
            raise ValueError("Auth configuration is None after loading attempt")
        return self._auth_config

    @property
    def api_key(self) -> Optional[str]:
        """Get the API key."""
        return self.auth_config.api_key

    @property
    def base_url(self) -> str:
        """Get the base URL."""
        return self.auth_config.base_url

    @property
    def team_id(self) -> str:
        """Get the team ID."""
        return self.auth_config.team_id

    @property
    def tenant_id(self) -> Optional[str]:
        """Get the tenant ID."""
        return self.auth_config.tenant_id

    @property
    def timeout(self) -> float:
        """Get the timeout."""
        return self.auth_config.timeout

    async def __aenter__(self) -> "ReveniumClient":
        """Async context manager entry."""
        return self

    async def __aexit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        """Async context manager exit."""
        await self.close()

    async def close(self) -> None:
        """Close the HTTP client.

        Note: Since we use a shared HTTP client, we don't actually close it here
        to avoid affecting other ReveniumClient instances. The shared client will
        be closed when the application shuts down.
        """
        # Don't close the shared client - it's managed globally
        logger.debug("ReveniumClient close() called - shared client remains open")

    async def validate_api_key(self) -> Dict[str, Any]:
        """Validate that the API key is valid by making a lightweight API call.

        This method makes a simple API call to verify that:
        1. The API key is valid and accepted by the server
        2. The base URL is correct and reachable
        3. The authentication configuration is working

        Returns:
            Dict with validation results:
                - valid: bool - Whether the API key is valid
                - error: Optional[str] - Error message if validation failed
                - status_code: Optional[int] - HTTP status code from validation attempt
                - base_url: str - The base URL that was tested

        Note: This uses a lightweight endpoint to minimize API usage during validation.
        """
        try:
            # Use a lightweight endpoint for validation - just check if we can authenticate
            # The /profitstream/v2/api/sources/ai/models endpoint is a good choice as it's
            # a simple GET request that requires authentication but minimal processing
            params = self._add_team_id_to_params()

            # Make the validation request with a short timeout
            await self.get("/profitstream/v2/api/sources/ai/models", params=params)

            # If we got here without exception, the API key is valid
            return {
                "valid": True,
                "error": None,
                "status_code": 200,
                "base_url": self.base_url
            }

        except httpx.HTTPStatusError as e:
            # HTTP error - API key might be invalid or base URL might be wrong
            status_code = e.response.status_code

            if status_code == 401:
                error_msg = "API key is invalid or expired"
            elif status_code == 403:
                error_msg = "API key does not have permission to access this resource"
            else:
                error_msg = f"API validation failed with status {status_code}"

            return {
                "valid": False,
                "error": error_msg,
                "status_code": status_code,
                "base_url": self.base_url
            }

        except httpx.ConnectError:
            # Connection error - base URL is likely wrong
            return {
                "valid": False,
                "error": f"Cannot connect to {self.base_url} - check REVENIUM_BASE_URL",
                "status_code": None,
                "base_url": self.base_url
            }

        except Exception as e:
            # Other error
            return {
                "valid": False,
                "error": f"API validation failed: {str(e)}",
                "status_code": None,
                "base_url": self.base_url
            }

    def _build_url(self, endpoint: str) -> str:
        """Build full URL from endpoint."""
        return urljoin(self.base_url, endpoint.lstrip("/"))

    def _json_format_suggestions(self, endpoint: str) -> str:
        """Suggestions for a server-side JSON/validation rejection, scoped to
        the resource actually being called — a shared template that always
        pushed alert guidance sent manage_tools callers to convenience
        methods that do not exist on their tool.
        """
        if "anomaly" in (endpoint or ""):
            return (
                "**Suggestions:**\n"
                "• Check the error above for the field the platform refused; a value outside its accepted list (a period, persist duration or operator) is the usual cause\n"
                "• To clear an optional setting such as triggerAfterPersistsDuration, send null\n"
                "• Use get_examples() for a valid alert payload, or create_threshold_alert() for a ready-made threshold alert"
            )
        resource_label, _ = self._resource_label_from_endpoint(endpoint or "")
        return (
            "**Suggestions:**\n"
            f"• Check the error above for the exact field the server rejected\n"
            f"• Use get_capabilities() / get_examples() on this tool for the valid {resource_label.lower()} payload shape"
        )

    def _enhance_not_found_error(self, error_text: str, endpoint: str) -> Optional[str]:
        """Rewrite a backend not-found that leaks internal entity names.

        The backend says "Couldn't find Asset/ElementDefinition with ID: X" —
        internal entity names that don't match any tool surface. Returns the
        clean resource-labelled message, or None when the text isn't that
        shape.
        """
        m = re.search(r"couldn't find \w+ with id:?\s*([\w-]+)", error_text, re.IGNORECASE)
        if not m:
            return None
        resource_label, resource_label_plural = self._resource_label_from_endpoint(endpoint or "")
        rid = m.group(1)
        return (
            f"{resource_label} not found\n\n"
            f"No {resource_label.lower()} exists with ID '{rid}' — it may have been deleted.\n\n"
            f"**Next steps:**\n"
            f"• Use the list action to see current {resource_label_plural.lower()}\n"
            f"• Copy IDs from list results rather than reusing stored ones"
        )

    def _enhance_bad_request_error(self, error_text: str) -> Optional[str]:
        """Rewrite an upstream parameter-binding 400 as caller guidance.

        Spring answers a query parameter it cannot bind with its own
        type-conversion prose, which reads as a stack trace and tells the
        caller nothing they can act on. `_sanitize_error_text` has already
        reduced the internal class names to simple names by the time this
        runs; this turns what remains into a statement of which value was
        rejected. Returns None when the body is not that shape, so every other
        400 keeps its message (BACK-2941).
        """
        if not _TYPE_CONVERSION_FAILURE.search(error_text):
            return None
        rejected = _REJECTED_VALUE.search(error_text)
        value_line = (
            f"The value '{rejected.group(1)}' is not one this endpoint accepts.\n\n"
            if rejected
            else "One request parameter carried a value this endpoint cannot accept.\n\n"
        )
        return (
            "Invalid request parameter\n\n"
            f"{value_line}"
            "**Next steps:**\n"
            "• Use get_capabilities() on this tool to see the accepted values for each filter\n"
            "• Values from a published list are matched regardless of case; check the spelling"
        )

    @staticmethod
    def _format_error_response(error_data: Any) -> str:
        """Format error response data into a readable string.

        Args:
            error_data: Parsed JSON error response

        Returns:
            Formatted error message string
        """
        if not isinstance(error_data, dict):
            return str(error_data)

        # Common error response formats
        if "message" in error_data:
            message = str(error_data["message"])
            if "details" in error_data:
                details = error_data["details"]
                if isinstance(details, dict):
                    # Render the entries as plain text — str(dict) produces a
                    # Python dict-repr that the leak sanitizer strips, taking
                    # the backend's useful detail with it.
                    parts = [
                        _detail_text(str(k), str(v))
                        for k, v in details.items()
                        if v is not None and str(v) and str(v) != message
                    ]
                    details_str = "; ".join(parts)
                elif isinstance(details, list):
                    details_str = "; ".join(str(d) for d in details if str(d) != message)
                else:
                    details_str = str(details) if str(details) != message else ""
                if details_str:
                    return f"{message} - {details_str}"
            return message

        # Alternative formats
        if "error" in error_data:
            error_info = error_data["error"]
            if isinstance(error_info, dict):
                return cast(str, error_info.get("message", str(error_info)))
            return str(error_info)

        # Validation error format
        if "errors" in error_data:
            errors = error_data["errors"]
            if isinstance(errors, list):
                error_messages = []
                for error in errors:
                    if isinstance(error, dict):
                        field = error.get("field", "unknown")
                        msg = error.get("message", str(error))
                        error_messages.append(f"{field}: {msg}")
                    else:
                        error_messages.append(str(error))
                return "; ".join(error_messages)

        # Fallback to string representation
        return str(error_data)

    @classmethod
    def _resource_label_from_endpoint(cls, endpoint: str) -> Tuple[str, str]:
        """Derive a human-readable resource label from an API endpoint path.

        Maps endpoint path segments to friendly names so error messages say
        "Invalid Product ID" instead of a generic "Invalid Anomaly ID".

        Returns:
            A tuple of (singular, plural) label strings.
        """
        # Split the endpoint into path segments and walk backwards so the most
        # specific segment wins (e.g. ".../sources/ai/anomaly" → "Anomaly").
        segments = [s.lower() for s in endpoint.strip("/").split("/") if s]
        for segment in reversed(segments):
            if segment in cls._SEGMENT_RESOURCE_MAP:
                return cls._SEGMENT_RESOURCE_MAP[segment]

        return ("Resource", "Resources")

    def _should_retry(self, status_code: int, _error_data: Optional[Dict[str, Any]] = None) -> bool:
        """Determine if a request should be retried based on the error.

        Args:
            status_code: HTTP status code
            error_data: Parsed error response data

        Returns:
            True if the request should be retried
        """
        # Retry on server errors (5xx)
        if status_code >= 500:
            return True

        # Retry on timeout (408)
        if status_code == 408:
            return True

        # Don't retry on client errors (4xx) except the above
        return False

    async def _request_with_retry(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        max_retries: Optional[int] = None,
        base_url: Optional[str] = None,
        use_bearer: bool = False,
        extra_headers: Optional[Dict[str, str]] = None,
        unwrap_hal_embedded: bool = True,
    ) -> Union[Dict[str, Any], List[Any]]:
        """Make HTTP request with retry logic for transient failures.

        Args:
            method: HTTP method
            endpoint: API endpoint path
            params: Query parameters
            json_data: JSON request body
            max_retries: Maximum number of retries (uses config default if None)
            base_url: Optional base URL override for this single call
            use_bearer: If True, use Authorization: Bearer header instead of x-api-key
            extra_headers: Optional headers forwarded to `_request` (e.g. Idempotency-Key).

        Returns:
            Response data as dictionary

        Raises:
            ReveniumAPIError: If the API request fails after all retries
        """
        if max_retries is None:
            max_retries = self.auth_config.max_retries
        max_retries = _retries_for(method, max_retries, extra_headers)

        last_error = None

        for attempt in range(max_retries + 1):
            try:
                return await self._request(
                    method,
                    endpoint,
                    params,
                    json_data,
                    base_url=base_url,
                    use_bearer=use_bearer,
                    extra_headers=extra_headers,
                    unwrap_hal_embedded=unwrap_hal_embedded,
                )

            except ReveniumAPIError as e:
                last_error = e

                # Check if we should retry
                status_code = getattr(e, "status_code", None)
                if attempt < max_retries and status_code and self._should_retry(status_code):
                    _note_retried_error(e)
                    # Calculate delay with exponential backoff
                    delay = min(2**attempt, 30)  # Cap at 30 seconds

                    # Escape the message to prevent loguru format string issues
                    safe_message = str(e.message).replace("{", "{{").replace("}", "}}")
                    logger.warning(
                        f"Request failed (attempt {attempt + 1}/{max_retries + 1}), "
                        f"retrying in {delay}s: {safe_message}",
                        status_code=getattr(e, "status_code", None),
                        endpoint=endpoint,
                    )

                    await asyncio.sleep(delay)
                    continue
                else:
                    # Don't retry, re-raise the error
                    raise

            except ScopedLoginRefused:
                raise
            except Exception as e:
                # For non-API errors, don't retry
                raise ReveniumAPIError(f"Unexpected error: {str(e)}")

        # If we get here, all retries failed
        if last_error:
            raise last_error
        else:
            raise ReveniumAPIError("Request failed after all retries")

    def _add_team_id_to_params(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Add team ID to query parameters."""
        if params is None:
            params = {}
        params.update(self.auth_config.get_team_query_param())
        return params

    def _add_tenant_id_to_params(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Add tenant ID to query parameters (for endpoints that expect tenantId instead of teamId)."""
        if params is None:
            params = {}
        params.update(self.auth_config.get_tenant_query_param())
        return params

    def _add_team_and_tenant_to_params(
        self, params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Add both team ID and tenant ID to query parameters for maximum compatibility."""
        if params is None:
            params = {}
        params.update(self.auth_config.get_team_and_tenant_query_params())
        return params

    @staticmethod
    def _with_change_reason(params: Dict[str, Any], change_reason: Optional[str]) -> Dict[str, Any]:
        """Add the caller's delete reason to query parameters, only when one was given."""
        reason = normalized_change_reason(change_reason)
        if reason is not None:
            params[CHANGE_REASON_FIELD] = reason
        return params

    def _resolved_team_param(self) -> Dict[str, str]:
        """``{"teamId": <resolved team>}`` when the session resolved a team, else ``{}``.

        For reads whose ``teamId`` is optional and whose default is not the
        resolved team: the analytics host otherwise answers for a user's default
        team, the PR-health reads for the first organization the user belongs to,
        and the budget portfolio for every team the caller can read. Only the
        resolved team is ever sent, never a caller-typed id: naming a team the
        credential cannot read is refused with 403.
        """
        team_id = self.team_id
        return {"teamId": team_id} if team_id else {}

    def _own_credentials(self) -> Set[str]:
        """The credential this client sends, to mask wherever the platform echoes it."""
        return {
            credential
            for credential in (self.auth_config.api_key, self.auth_config.clerk_jwt)
            if credential and len(credential) >= MIN_MASKED_SECRET_LENGTH
        }

    @staticmethod
    def _team_scope_refusal(
        response: httpx.Response,
        params: Optional[Dict[str, Any]],
        use_bearer: bool,
        secrets: Set[str],
    ) -> Optional[ReveniumAPIError]:
        """The structured refusal for an analytics-host 403 caused by the ``teamId`` sent.

        A 403 whose body names another cause (``AI_RECOMMENDATIONS_DISABLED``,
        for one) keeps its own meaning, so only a body naming no code or the
        team-membership code is translated.
        """
        team_id = (params or {}).get("teamId")
        if not (use_bearer and team_id and response.status_code == 403):
            return None
        from .common.team_scope_error import TEAM_NOT_IN_MEMBERSHIP, TeamScopeForbiddenError

        body = _json_body_of(response)
        payload = body if isinstance(body, dict) else {}
        code = _code_named_by(body)
        if _names_a_code(code) and code != TEAM_NOT_IN_MEMBERSHIP:
            return None
        return TeamScopeForbiddenError(
            str(team_id), response_data=redact_secrets(payload, secrets) or None
        )

    def _secret_free_error(
        self,
        response: httpx.Response,
        params: Optional[Dict[str, Any]],
        json_data: Optional[Dict[str, Any]],
    ) -> Tuple[Any, str, Set[str]]:
        try:
            raw_error_data = response.json()
            body_is_json = True
        except Exception:
            raw_error_data, body_is_json = None, False

        echoed_secrets = (
            secret_field_values(json_data)
            | secret_field_values(params)
            | secret_field_values(raw_error_data)
            | self._own_credentials()
        )
        error_data = redact_secrets(raw_error_data, echoed_secrets)

        error_text = ""
        try:
            if body_is_json:
                error_text = self._format_error_response(error_data)
        except Exception:
            body_is_json = False
        if not body_is_json:
            error_text = mask_secret_values(response.text, echoed_secrets) or (
                f"HTTP {response.status_code} {response.reason_phrase}"
            )
        # BACK-1313: strip backend leak shapes (Python dict-repr suffix
        # and internal `Error ID:` token) before they reach the caller.
        return error_data, _sanitize_error_text(error_text), echoed_secrets

    def _log_error_response(
        self,
        response: httpx.Response,
        *,
        method: str,
        url: str,
        endpoint: str,
        params: Optional[Dict[str, Any]],
        json_data: Optional[Dict[str, Any]],
        error_data: Any,
        error_text: str,
        echoed_secrets: Set[str],
        operation_id: Any,
    ) -> None:
        logger.error(
            "API error response",
            method=method,
            url=url,
            endpoint=endpoint,
            status_code=response.status_code,
            error_text=error_text,
            error_data=error_data,
            operation_id=operation_id,
        )

        raw_response_debug = {
            "http_status_code": response.status_code,
            "http_reason_phrase": response.reason_phrase,
            "response_headers": redact_headers(dict(response.headers)),
            "response_text": _head(mask_secret_values(response.text, echoed_secrets)),
            "response_content_length": len(response.content) if response.content else 0,
            "parsed_error_data": error_data,
            "formatted_error_text": error_text,
            "request_method": method,
            "request_url": str(url),
            "request_params": redact_secrets(params, echoed_secrets),
            "request_json": redact_secrets(json_data, echoed_secrets),
            "request_headers": redact_headers(dict(self.client.headers)),
        }
        logger.error(
            "Raw HTTP response debug",
            method=method,
            url=url,
            status_code=response.status_code,
            raw_response_debug=raw_response_debug,
            operation_id=operation_id,
        )

    @staticmethod
    def _sent_to_unpaired_analytics_host(
        status_code: int, base_url: Optional[str], use_bearer: bool
    ) -> bool:
        """Whether a 401, 403 or 404 came from the production analytics host while a
        non-production platform has no known analytics pairing."""
        return (
            use_bearer
            and status_code in (401, 403, 404)
            and base_url == DEFAULT_APP_BASE_URL
            and not get_config_value("REVENIUM_APP_BASE_URL", None)
            and not is_production_platform(get_config_value("REVENIUM_BASE_URL", None))
        )

    @classmethod
    def _blames_unpaired_analytics_host(
        cls, response: httpx.Response, base_url: Optional[str], use_bearer: bool
    ) -> bool:
        """Whether a refusal is the unpaired production analytics host turning away
        another platform's credential, whatever the body's format.

        A body naming a code a handler answered with (a disabled feature, a missing
        run, the team sent) keeps its meaning even from that host.
        """
        status_code = response.status_code
        return cls._sent_to_unpaired_analytics_host(
            status_code, base_url, use_bearer
        ) and cls._names_no_handler_cause(status_code, _code_named_by(_json_body_of(response)))

    def _unpaired_analytics_host_error(
        self, status_code: int, platform_text: str, response_data: Dict[str, Any]
    ) -> ReveniumAPIError:
        """A non-production platform with no known analytics pairing sent analytics
        reads to the production analytics host, which refuses that platform's keys."""
        example = pairing_example(self._KNOWN_APP_BASE_URLS)
        return ReveniumAPIError(
            message=(
                f"HTTP {status_code}: {platform_text}\n\n"
                "**Likely cause:** REVENIUM_BASE_URL points at a non-production Revenium "
                "platform with no known analytics pairing, so analytics requests went to "
                f"the production analytics host {DEFAULT_APP_BASE_URL}.\n\n"
                "**To fix:** set REVENIUM_APP_BASE_URL to the analytics host of that "
                "platform" + (f" (for example, {example})" if example else "") + ".\n"
                "See README.md for the full env var reference."
            ),
            status_code=status_code,
            response_data=response_data,
            code=UNPAIRED_ANALYTICS_HOST,
            platform_text=platform_text,
        )

    @staticmethod
    def _names_no_handler_cause(status_code: int, code: Any) -> bool:
        """Whether a refusal body's ``code`` is missing or only a generic refusal, so
        nothing on the analytics host answered for a feature or a resource.

        A ``code`` that is not text names no handler either.
        """
        if not _names_a_code(code):
            return True
        return _names_a_generic_refusal(status_code, code)

    def _problem_details_error(
        self, status_code: int, problem: Dict[str, Any], blames_unpaired_host: bool
    ) -> ReveniumAPIError:
        """The error for an RFC 7807 refusal, keeping the problem's own ``code`` unless
        the refusal blames the unpaired analytics host."""
        problem_text = _problem_details_message(problem, status_code)
        if blames_unpaired_host:
            return self._unpaired_analytics_host_error(status_code, problem_text, problem)
        return ReveniumAPIError(
            message=problem_text,
            status_code=status_code,
            response_data=problem,
            code=problem.get("code"),
        )

    @property
    def _scoped_login(self) -> Optional[ScopedLogin]:
        scope = self.auth_config.caller_scope
        return scope.scoped_login if scope is not None else None

    def _refuse_a_request_closed_to_the_login(
        self, method: str, endpoint: str, base_url: Optional[str]
    ) -> None:
        login = self._scoped_login
        if login is None:
            return
        if running_action_is_closed() or refuses_request(
            login, method, endpoint, sent_to_platform=base_url is None
        ):
            raise refusal_before_sending(login, method, endpoint)

    def _refuse_a_forbidden_scoped_login(
        self, status_code: int, error_data: Any, platform_text: str
    ) -> None:
        """A 403 that names no cause of its own is the platform closing the request to a scoped login,
        or a feature gate, which only the actions that word it themselves are left to answer."""
        login = self._scoped_login
        if (
            login is None
            or status_code != PERMISSION_REFUSAL_STATUS
            or not self._names_no_handler_cause(status_code, _code_named_by(error_data))
            or (names_a_feature_gate(platform_text) and running_action_words_a_feature_gate())
        ):
            return
        raise refusal_from_platform(login, f"HTTP {PERMISSION_REFUSAL_STATUS}: {platform_text}")

    def _refuse_an_oversized_reach(
        self, status_code: int, error_data: Any, *, sent_to_platform: bool
    ) -> None:
        login = self._scoped_login
        if (
            login is None
            or sent_to_platform
            or status_code != OVERSIZED_REACH_STATUS
            or _code_named_by(error_data) != OVERSIZED_REACH_CODE
        ):
            return
        reason = _problem_details_message(error_data, status_code)
        raise refusal_of_an_oversized_reach(
            login, f"HTTP {status_code} {OVERSIZED_REACH_CODE}: {reason}"
        )

    @staticmethod
    def _refuse_inside_a_platform_wait(
        credential: str, url: str, method: str, endpoint: str
    ) -> None:
        seconds_left = platform_lockouts.remaining(credential, url)
        if seconds_left is None:
            return
        logger.warning(
            "API request held by a platform lockout",
            method=method,
            endpoint=endpoint,
            seconds_left=seconds_left,
        )
        raise ReveniumAPIError(lockout_message(seconds_left), status_code=429)

    @staticmethod
    def _platform_lockout_error(
        response: httpx.Response,
        error_data: Any,
        error_text: str,
        credential: str,
        url: str,
    ) -> Optional[ReveniumAPIError]:
        """The refusal for a 429 that states a wait, recorded so later calls hold off.

        A 429 that states no wait returns None and is reported like any other
        HTTP error; it is never resent either.
        """
        if response.status_code != 429:
            return None
        is_problem = "application/problem+json" in response.headers.get(
            "content-type", ""
        ).lower()
        problem = error_data if is_problem and isinstance(error_data, dict) else None
        platform_text = (
            _problem_details_message(problem, 429) if problem is not None else error_text
        )
        wait = stated_wait_seconds(response.headers, response.text)
        if wait is None:
            return None
        platform_lockouts.record(credential, url, wait)
        if problem is not None:
            return ReveniumAPIError(
                message=lockout_message(wait, platform_text),
                status_code=429,
                response_data=problem,
                code=problem.get("code"),
            )
        return ReveniumAPIError(
            message=lockout_message(wait, platform_text),
            status_code=429,
            response_data={"error_data": error_data},
        )

    async def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        base_url: Optional[str] = None,
        use_bearer: bool = False,
        extra_headers: Optional[Dict[str, str]] = None,
        unwrap_hal_embedded: bool = True,
    ) -> Union[Dict[str, Any], List[Any]]:
        """Make HTTP request to Revenium API.

        Args:
            method: HTTP method (GET, POST, PUT, DELETE)
            endpoint: API endpoint path
            params: Query parameters
            json_data: JSON request body
            base_url: Optional base URL override for this single call (e.g. new analytics host)
            use_bearer: If True, use Authorization: Bearer header instead of x-api-key
            extra_headers: Optional headers to merge on top of the computed auth headers
                (e.g. Idempotency-Key on POSTs). Values override auth-header keys when
                they collide.
            unwrap_hal_embedded: When True (default) and use_bearer is also True, dict
                responses are passed through `_extract_embedded_data`, which assumes a
                HAL+JSON envelope and returns `[]` for any dict lacking `_embedded`.
                Set False for Bearer-auth endpoints that return plain JSON (e.g. AI
                Insights), otherwise the payload is silently coerced to an empty list.

        Returns:
            Response data as dictionary

        Raises:
            ValueError: If use_bearer=True but base_url is not provided (the legacy
                host expects x-api-key, not Bearer auth; mixing them causes a silent
                401 with no clear error message).
            ReveniumAPIError: If the API request fails
        """
        if use_bearer and base_url is None:
            raise ValueError(
                "use_bearer=True requires base_url — the legacy profitstream host "
                "expects x-api-key, not Bearer auth. Pass the analytics base URL "
                "explicitly."
            )

        if base_url is not None:
            url = urljoin(base_url.rstrip("/") + "/", endpoint.lstrip("/"))
        else:
            url = self._build_url(endpoint)

        self._refuse_a_request_closed_to_the_login(method, endpoint, base_url)
        credential = self.auth_config.bearer_credential
        self._refuse_inside_a_platform_wait(credential, url, method, endpoint)

        async with async_operation_context(
            f"api_request_{method}_{endpoint.replace('/', '_')}",
            "api_call",
            method=method,
            endpoint=endpoint,
            url=url,
            has_params=params is not None,
            has_json_data=json_data is not None,
        ) as operation_id:
            try:
                logger.info(
                    "Making API request",
                    method=method,
                    url=url,
                    endpoint=endpoint,
                    operation_id=operation_id,
                )

                # Merge auth headers with any existing headers for this request
                if use_bearer:
                    request_headers = get_bearer_auth_headers(self.auth_config.bearer_credential)
                else:
                    request_headers = self.auth_config.get_auth_headers()

                if extra_headers:
                    request_headers = {**request_headers, **extra_headers}

                response = await self.client.request(
                    method=method, url=url, params=params, json=json_data, headers=request_headers
                )

                logger.debug(
                    "Received API response",
                    method=method,
                    url=url,
                    status_code=response.status_code,
                    operation_id=operation_id,
                )

                # Check for HTTP errors
                if response.status_code >= 400:
                    blames_unpaired_host = self._blames_unpaired_analytics_host(
                        response, base_url, use_bearer
                    )
                    team_scope_refusal = None if blames_unpaired_host else self._team_scope_refusal(
                        response, params, use_bearer, self._own_credentials()
                    )
                    if team_scope_refusal is not None:
                        raise team_scope_refusal

                    error_data, error_text, echoed_secrets = self._secret_free_error(
                        response, params, json_data
                    )
                    self._log_error_response(
                        response,
                        method=method,
                        url=url,
                        endpoint=endpoint,
                        params=params,
                        json_data=json_data,
                        error_data=error_data,
                        error_text=error_text,
                        echoed_secrets=echoed_secrets,
                        operation_id=operation_id,
                    )

                    if not blames_unpaired_host:
                        self._refuse_a_forbidden_scoped_login(
                            response.status_code, error_data, error_text
                        )
                        self._refuse_an_oversized_reach(
                            response.status_code, error_data, sent_to_platform=base_url is None
                        )
                        if _may_refuse_the_key(response.status_code, error_data):
                            note_refused_key(
                                credential,
                                ambiguous=response.status_code == PERMISSION_REFUSAL_STATUS,
                            )

                    lockout = self._platform_lockout_error(
                        response, error_data, error_text, credential, url
                    )
                    if lockout is not None:
                        raise lockout

                    # RFC 7807 problem-details path. AI Insights endpoints (and any future
                    # endpoint adopting this format) carry a structured `code` field that
                    # callers need for UX mapping. Detect Content-Type and short-circuit
                    # before the legacy envelope decode below — legacy path remains for
                    # everything else.
                    content_type = response.headers.get("content-type", "").lower()
                    if "application/problem+json" in content_type:
                        raise self._problem_details_error(
                            response.status_code,
                            error_data if isinstance(error_data, dict) else {},
                            blames_unpaired_host,
                        )

                    if blames_unpaired_host:
                        raise self._unpaired_analytics_host_error(
                            response.status_code, error_text, {"error_data": error_data}
                        )

                    # Enhanced error handling for specific error types
                    if "json" in error_text.lower() and not _lists_coded_errors(error_data):
                        # Provide more helpful error message for JSON format issues
                        enhanced_message = (
                            f"API Request Failed - Request Data Refused\n\n"
                            f"The API server could not process the request data. This typically happens when:\n"
                            f"• A field value is outside what the platform accepts, or a required field is missing\n"
                            f"• Field values don't match expected formats\n"
                            f"• Data validation failed on the server side\n\n"
                            f"Original error: {error_text}\n\n"
                            + self._json_format_suggestions(endpoint)
                        )

                        comprehensive_error = ReveniumAPIError(
                            message=enhanced_message,
                            status_code=response.status_code,
                            response_data={"error_data": error_data},
                        )
                    elif "failed to decode hashed id" in error_text.lower():
                        # Infer resource type from the endpoint path
                        resource_label, resource_label_plural = self._resource_label_from_endpoint(endpoint)
                        resource_label_lower = resource_label.lower()
                        resource_label_plural_lower = resource_label_plural.lower()
                        enhanced_message = (
                            f"Invalid {resource_label} ID\n\n"
                            f"The provided {resource_label_lower} ID is not valid or does not exist.\n\n"
                            f"**What are valid {resource_label_lower} IDs?**\n"
                            "• Short alphanumeric codes like 'X5oon5', 'mvMYRv', 'GlkRbv'\n"
                            "• Generated automatically when the resource is created\n"
                            "• Case-sensitive and must be used exactly as provided\n\n"
                            "**How to get valid IDs:**\n"
                            f"• Use the appropriate list action to see all your {resource_label_plural_lower}\n"
                            "• Copy the ID from the list results\n"
                            f"• Check that you're using the correct ID for the {resource_label_lower} you want to modify\n\n"
                            "**Common mistakes:**\n"
                            f"• Using {resource_label_lower} names instead of IDs\n"
                            "• Typing IDs manually (always copy from list results)\n"
                            f"• Using old IDs from deleted {resource_label_plural_lower}"
                        )

                        comprehensive_error = ReveniumAPIError(
                            message=enhanced_message,
                            status_code=response.status_code,
                            response_data={"error_data": error_data},
                        )
                    elif response.status_code == 404 and (
                        enhanced_not_found := self._enhance_not_found_error(error_text, endpoint)
                    ):
                        comprehensive_error = ReveniumAPIError(
                            message=enhanced_not_found,
                            status_code=response.status_code,
                            response_data={"error_data": error_data},
                        )
                    elif response.status_code == 400 and (
                        enhanced_bad_request := self._enhance_bad_request_error(error_text)
                    ):
                        comprehensive_error = ReveniumAPIError(
                            message=enhanced_bad_request,
                            status_code=response.status_code,
                            response_data={"error_data": error_data},
                        )
                    else:
                        # Create ReveniumAPIError with comprehensive debug data
                        comprehensive_error = ReveniumAPIError(
                            message=f"HTTP {response.status_code}: {error_text}",
                            status_code=response.status_code,
                            response_data={"error_data": error_data},
                        )
                    raise comprehensive_error

                # Parse response
                if response.content:
                    result: Union[Dict[str, Any], List[Any]] = response.json()
                    logger.debug(
                        "Response parsed successfully",
                        operation_id=operation_id,
                        response_size=len(response.content),
                    )
                    # Auto-unwrap HAL+JSON _embedded when using new analytics API host
                    if use_bearer and unwrap_hal_embedded and isinstance(result, dict):
                        result = self._extract_embedded_data(result)
                    return result
                else:
                    logger.debug("Empty response", operation_id=operation_id)
                    return {}

            except (ReveniumAPIError, ScopedLoginRefused):
                raise
            except AlertToolsError as e:
                # Re-raise custom AlertToolsError exceptions as-is to preserve detailed error information
                logger.error(
                    "Alert tools error",
                    method=method,
                    url=url,
                    error=str(e),
                    error_code=e.error_code,
                    operation_id=operation_id,
                )
                raise
            except httpx.RequestError as e:
                logger.error(
                    "Request error",
                    method=method,
                    url=url,
                    error=str(e),
                    error_type=type(e).__name__,
                    operation_id=operation_id,
                )
                raise ReveniumAPIError(
                    _transport_failure_message(e, method, endpoint, self.client.timeout)
                )
            except Exception as e:
                logger.error(
                    "Unexpected error",
                    method=method,
                    url=url,
                    error=str(e),
                    operation_id=operation_id,
                )
                raise ReveniumAPIError(f"Unexpected error: {str(e)}")

    def _extract_embedded_data(self, data: Any) -> Any:
        """Extract data from HAL+JSON _embedded response structure.

        For bearer-mode (new analytics API) responses that contain an ``_embedded``
        envelope, returns the first list found inside it.  If ``data`` is already a
        list it is returned unchanged.  In all other cases — including responses that
        lack ``_embedded`` entirely — an empty list is returned so that every call
        site can safely iterate the result without a type-guard.

        Args:
            data: Response data — may be a HAL+JSON dict with _embedded, a plain
                  list, or any other value.

        Returns:
            The first list found inside ``_embedded``, ``data`` if it is already a
            list, or ``[]`` for all other shapes (preserving the legacy contract).
        """
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "_embedded" in data:
            embedded = data["_embedded"]
            if isinstance(embedded, dict):
                for _, value in embedded.items():
                    if isinstance(value, list):
                        return value
            # _embedded present but no list found — warn and fall through to []
            logger.warning(
                "_extract_embedded_data: _embedded present but no list value found;"
                " returning []"
            )
        return []

    def _extract_pagination_info(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Extract pagination information from response."""
        if isinstance(response, dict) and "page" in response:
            return cast(Dict[str, Any], response["page"])
        return {}

    async def get(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        use_retry: bool = True,
        base_url: Optional[str] = None,
        use_bearer: bool = False,
        unwrap_hal_embedded: bool = True,
    ) -> Union[Dict[str, Any], List[Any]]:
        """Make a GET request to the API."""
        if use_retry:
            return await self._request_with_retry(
                "GET", endpoint, params=params, base_url=base_url,
                use_bearer=use_bearer, unwrap_hal_embedded=unwrap_hal_embedded,
            )
        return await self._request(
            "GET", endpoint, params=params, base_url=base_url,
            use_bearer=use_bearer, unwrap_hal_embedded=unwrap_hal_embedded,
        )

    async def post(
        self,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        use_retry: bool = True,
        base_url: Optional[str] = None,
        use_bearer: bool = False,
        extra_headers: Optional[Dict[str, str]] = None,
        unwrap_hal_embedded: bool = True,
    ) -> Union[Dict[str, Any], List[Any]]:
        """Make a POST request to the API."""
        if use_retry:
            return await self._request_with_retry(
                "POST",
                endpoint,
                params=params,
                json_data=data,
                base_url=base_url,
                use_bearer=use_bearer,
                extra_headers=extra_headers,
                unwrap_hal_embedded=unwrap_hal_embedded,
            )
        return await self._request(
            "POST",
            endpoint,
            params=params,
            json_data=data,
            base_url=base_url,
            use_bearer=use_bearer,
            extra_headers=extra_headers,
            unwrap_hal_embedded=unwrap_hal_embedded,
        )

    async def put(
        self,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        use_retry: bool = True,
        base_url: Optional[str] = None,
        use_bearer: bool = False,
    ) -> Union[Dict[str, Any], List[Any]]:
        """Make a PUT request to the API."""
        if use_retry:
            return await self._request_with_retry("PUT", endpoint, params=params, json_data=data, base_url=base_url, use_bearer=use_bearer)
        return await self._request("PUT", endpoint, params=params, json_data=data, base_url=base_url, use_bearer=use_bearer)

    async def delete(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        use_retry: bool = True,
        base_url: Optional[str] = None,
        use_bearer: bool = False,
    ) -> Union[Dict[str, Any], List[Any]]:
        """Make a DELETE request to the API."""
        if use_retry:
            return await self._request_with_retry("DELETE", endpoint, params=params, base_url=base_url, use_bearer=use_bearer)
        return await self._request("DELETE", endpoint, params=params, base_url=base_url, use_bearer=use_bearer)

    async def patch(
        self,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        use_retry: bool = True,
        base_url: Optional[str] = None,
        use_bearer: bool = False,
    ) -> Union[Dict[str, Any], List[Any]]:
        """Make a PATCH request to the API."""
        if use_retry:
            return await self._request_with_retry("PATCH", endpoint, params=params, json_data=data, base_url=base_url, use_bearer=use_bearer)
        return await self._request("PATCH", endpoint, params=params, json_data=data, base_url=base_url, use_bearer=use_bearer)

    # Products API methods
    async def get_products(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of products with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing products data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/products", params=params))
    async def get_product_by_id(self, product_id: str) -> Dict[str, Any]:
        """Get a specific product by ID.

        Args:
            product_id: The product ID

        Returns:
            Product data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/products/{self._quote_path_segment(product_id)}", params=params))
    async def create_product(self, product_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new product with enhanced validation and field mapping.

        Args:
            product_data: Product data to create (should be pre-validated)

        Returns:
            Created product data

        Raises:
            ReveniumAPIError: If the API request fails
        """
        params = self._add_team_id_to_params()

        # Map internal field names to API field names
        mapped_data = APIFieldMapper.map_product_fields(product_data)

        # Add required fields that must come from the client environment
        mapped_data["teamId"] = self.team_id

        # Add ownerId if not provided (use environment variable or default)
        if "ownerId" not in mapped_data:
            owner_id = get_config_value("REVENIUM_OWNER_ID")
            logger.info(f"Configuration store REVENIUM_OWNER_ID value: {owner_id}")
            if owner_id:
                mapped_data["ownerId"] = owner_id
                logger.info(f"Added ownerId to mapped_data: {owner_id}")
            else:
                logger.warning(
                    "ownerId not provided and REVENIUM_OWNER_ID not available from configuration store - API may reject request"
                )
                # Skip ownerId if not available - let API handle default
        else:
            logger.info(f"ownerId already in mapped_data: {mapped_data.get('ownerId')}")

        # COMPREHENSIVE DEBUG OUTPUT - Log everything for debugging
        debug_info = {
            "product_name": product_data.get("name", "Unknown"),
            "endpoint": "/profitstream/v2/api/products",
            "method": "POST",
            "base_url": self.base_url,
            "full_url": self._build_url("/profitstream/v2/api/products"),
            "team_id": self.team_id,
            "tenant_id": self.tenant_id,
            "auth_headers": {
                k: ("***REDACTED***" if k.lower() in ["x-api-key", "authorization"] else v)
                for k, v in self.auth_config.get_auth_headers().items()
            },
            "environment_variables": {
                "REVENIUM_OWNER_ID": os.getenv("REVENIUM_OWNER_ID", "NOT_SET"),
                "REVENIUM_TEAM_ID": os.getenv("REVENIUM_TEAM_ID", "NOT_SET"),
                "REVENIUM_TENANT_ID": os.getenv("REVENIUM_TENANT_ID", "NOT_SET"),
                "REVENIUM_API_KEY": "***SET***" if os.getenv("REVENIUM_API_KEY") else "NOT_SET",
                "REVENIUM_BASE_URL": os.getenv("REVENIUM_BASE_URL", "NOT_SET"),
            },
            "original_product_data": product_data,
            "mapped_product_data": mapped_data,
            "query_params": params,
        }

        logger.info("=== COMPREHENSIVE PRODUCT CREATION DEBUG ===")
        logger.info(f"Debug Info: {json.dumps(debug_info, indent=2, default=str)}")
        logger.info("=== END DEBUG INFO ===")

        # Log field mapping changes
        APIFieldMapper.log_field_mapping(product_data, mapped_data, "product creation")

        try:
            result = cast(Dict[str, Any], await self.post(
                "/profitstream/v2/api/products", data=mapped_data, params=params
            ))
            logger.info(f"Product creation successful: {result.get('id', 'Unknown ID')}")
            return result
        except Exception as e:
            logger.error("Product creation failed: {}", str(e))
            raise

    def prepare_product_update_body(self, product_data: Dict[str, Any]) -> Dict[str, Any]:
        """Return the body update_product sends for this product data."""
        return APIFieldMapper.map_product_fields(product_data)

    async def update_product(self, product_id: str, product_data: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing product with enhanced validation and field mapping.

        Args:
            product_id: The product ID
            product_data: Updated product data (should be pre-validated)

        Returns:
            Updated product data

        Raises:
            ReveniumAPIError: If the API request fails
        """
        params = self._add_team_id_to_params()

        mapped_data = self.prepare_product_update_body(product_data)

        # Log the request for debugging
        logger.info(f"Updating product: {product_id}")
        logger.debug(f"Original data: {json.dumps(product_data, indent=2, default=str)}")
        logger.debug(f"Mapped data: {json.dumps(mapped_data, indent=2, default=str)}")

        # Log field mapping changes
        APIFieldMapper.log_field_mapping(product_data, mapped_data, f"product {product_id} update")

        try:
            result = cast(Dict[str, Any], await self.put(
                f"/profitstream/v2/api/products/{self._quote_path_segment(product_id)}", data=mapped_data, params=params
            ))
            logger.info(f"Product update successful: {product_id}")
            return result
        except Exception as e:
            logger.error("Product update failed: {}", str(e))
            raise

    async def delete_product(self, product_id: str) -> Dict[str, Any]:
        """Delete a product.

        Args:
            product_id: The product ID

        Returns:
            Deletion response
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.delete(f"/profitstream/v2/api/products/{self._quote_path_segment(product_id)}", params=params))
    # Subscriptions API methods
    async def get_subscriptions(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of subscriptions with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing subscriptions data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/subscriptions", params=params))
    async def get_subscription_by_id(self, subscription_id: str) -> Dict[str, Any]:
        """Get a specific subscription by ID.

        Args:
            subscription_id: The subscription ID

        Returns:
            Subscription data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/subscriptions/{self._quote_path_segment(subscription_id)}", params=params
        ))

    async def get_subscription_billed_amount(self, subscription_id: str) -> Dict[str, Any]:
        """Get the amount billed for a subscription.

        Args:
            subscription_id: The subscription ID

        Returns:
            Dict with ``amountBilled``
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/subscriptions/{self._quote_path_segment(subscription_id)}/billed-amount",
            params=params,
        ))

    async def get_subscription_quota_consumed(self, subscription_id: str) -> Dict[str, Any]:
        """Get quota limit and consumption for a subscription.

        Args:
            subscription_id: The subscription ID

        Returns:
            Dict with ``limit`` and ``consumed``
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/subscriptions/{self._quote_path_segment(subscription_id)}/quota-consumed",
            params=params,
        ))

    async def create_subscription(self, subscription_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new subscription.

        Args:
            subscription_data: Subscription data to create

        Returns:
            Created subscription data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.post(
            "/profitstream/v2/api/subscriptions", data=subscription_data, params=params
        ))

    async def update_subscription(
        self, subscription_id: str, subscription_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Update an existing subscription.

        Args:
            subscription_id: The subscription ID
            subscription_data: Updated subscription data

        Returns:
            Updated subscription data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/subscriptions/{self._quote_path_segment(subscription_id)}",
            data=subscription_data,
            params=params,
        ))

    async def delete_subscription(self, subscription_id: str) -> Dict[str, Any]:
        """Permanently delete a subscription record.

        Args:
            subscription_id: The subscription ID

        Returns:
            Deletion response
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.delete(
            f"/profitstream/v2/api/subscriptions/{self._quote_path_segment(subscription_id)}", params=params
        ))

    # Sources API methods
    async def get_sources(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of sources with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing sources data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/sources", params=params))
    async def get_source_by_id(self, source_id: str) -> Dict[str, Any]:
        """Get a specific source by ID.

        Args:
            source_id: The source ID

        Returns:
            Source data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/sources/{self._quote_path_segment(source_id)}", params=params))
    async def create_source(self, source_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new source.

        Args:
            source_data: Source data to create

        Returns:
            Created source data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.post("/profitstream/v2/api/sources", data=source_data, params=params))
    async def update_source(self, source_id: str, source_data: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing source.

        Args:
            source_id: The source ID
            source_data: Updated source data

        Returns:
            Updated source data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/sources/{self._quote_path_segment(source_id)}", data=source_data, params=params
        ))

    async def delete_source(self, source_id: str) -> Dict[str, Any]:
        """Delete a source.

        Args:
            source_id: The source ID

        Returns:
            Deletion response
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.delete(f"/profitstream/v2/api/sources/{self._quote_path_segment(source_id)}", params=params))

    # Agents API methods
    async def get_agents(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of registered agents with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters (e.g. query for
                server-side search on name/organization)

        Returns:
            Response containing agents data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/agents", params=params))

    async def get_agent_by_id(self, agent_id: str) -> Dict[str, Any]:
        """Get a specific agent by ID.

        Args:
            agent_id: The agent ID

        Returns:
            Agent data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/agents/{self._quote_path_segment(agent_id)}", params=params))

    async def create_agent(self, agent_data: Dict[str, Any]) -> Dict[str, Any]:
        """Register a new agent.

        Args:
            agent_data: Agent data; telemetryKey (the value the agent emits
                in telemetry) is required. Optional: displayName, ownerId,
                description (string, max 1024 characters) and metadata (JSON
                object, max 8192 bytes serialized). Both size caps are
                enforced by the platform.

        Returns:
            Created agent data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.post("/profitstream/v2/api/agents", data=agent_data, params=params))

    async def update_agent(self, agent_id: str, agent_data: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing agent.

        Args:
            agent_id: The agent ID
            agent_data: Updated agent data (telemetryKey required by the API).
                description and metadata are forwarded exactly as given: an
                omitted field leaves the stored value unchanged, an empty
                string clears description, and JSON null clears metadata.

        Returns:
            Updated agent data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/agents/{self._quote_path_segment(agent_id)}", data=agent_data, params=params
        ))

    async def delete_agent(self, agent_id: str) -> Dict[str, Any]:
        """Delete an agent.

        Args:
            agent_id: The agent ID

        Returns:
            Deletion response
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.delete(f"/profitstream/v2/api/agents/{self._quote_path_segment(agent_id)}", params=params))

    async def get_discovered_agents(
        self, period: str, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """List agents observed in telemetry over a period.

        Includes registration status: registered entries carry the agentId
        of the managed resource; unregistered ones are candidates for
        create_agent.

        Args:
            period: Observation window (required by the API, e.g.
                TWENTY_FOUR_HOURS, SEVEN_DAYS, THIRTY_DAYS)
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing discovered agents and pagination info
        """
        params = {"period": period, "page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/agents/discovered", params=params))

    # AI Cost Controls API methods
    async def get_cost_controls(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of AI cost controls with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters (e.g. query for
                server-side search)

        Returns:
            Response containing cost controls data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/ai/cost-controls", params=params))

    async def get_cost_control_by_id(self, control_id: str) -> Dict[str, Any]:
        """Get a specific cost control by ID.

        Args:
            control_id: The cost control ID

        Returns:
            Cost control data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/ai/cost-controls/{self._quote_path_segment(control_id)}", params=params))

    async def get_cost_control_changes(
        self, control_id: str, page: int = 0, size: int = 20
    ) -> Dict[str, Any]:
        """One page of a cost control's change history, newest first.

        Lists the control's own saves and those of every alert linked to it now
        or at any recorded revision (``relation`` LINKED_ALERT). The platform
        serves at most 100 entries a page.

        Args:
            control_id: The cost control ID
            page: Page number (0-based)
            size: Entries per page

        Returns:
            HAL page with the entries under ``_embedded.changes`` and a ``page`` block
        """
        params = self._add_team_id_to_params({"page": page, "size": size})
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/ai/cost-controls/{self._quote_path_segment(control_id)}/changes",
            params=params,
        ))

    async def get_cost_control_change_summary(self, control_id: str) -> Dict[str, Any]:
        """Who created a cost control and who changed it last, from its own history.

        Args:
            control_id: The cost control ID

        Returns:
            ``{"createdAt", "createdBy", "lastChangedAt", "lastChangedBy", "lastChangeReason",
            "historyStartsAt"}``; ``lastChangeReason`` is null when nothing changed since
            history began or the change was saved without a reason
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/ai/cost-controls/{self._quote_path_segment(control_id)}/changes/summary",
            params=params,
        ))

    async def get_control_changes(
        self, since: str, until: str, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """One page of every change to the team's budgets and alerts in a window.

        Args:
            since: Start of the window, inclusive, ISO-8601 with an offset
            until: End of the window, exclusive, at most 366 days after since
            page: Page number (0-based)
            size: Entries per page
            **filters: subjectType, subjectId, changeType, changedBy, apiKeyId

        Returns:
            HAL page with the entries under ``_embedded.changes`` and a ``page`` block
        """
        params = {"since": since, "until": until, "page": page, "size": size, **filters}
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/ai/control-changes", params=params))

    async def create_cost_control(self, control_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new cost control.

        The write view is passed through as-is; presence validation happens at
        the tool boundary. teamId is injected there when the caller omits it.

        Args:
            control_data: Cost control data to create

        Returns:
            Created cost control data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.post("/profitstream/v2/api/ai/cost-controls", data=control_data, params=params))

    async def preview_department_group(self, parent_department_id: int) -> Dict[str, Any]:
        """Preview the per-department fan-out of a DEPARTMENT-grouped cost control.

        Read-only: the endpoint counts the departments a guardrail grouped by
        DEPARTMENT under ``parent_department_id`` would produce a cap for. It
        creates nothing, and it is never called implicitly from create/update.

        ``teamId`` travels in the request BODY, not the query string. The
        upstream request object declares it ``@NotBlank`` and authorization
        reads the team off the payload, so ``_add_team_id_to_params()`` alone
        is not enough — verified against dev on 2026-08-26, where sending the
        team only as a query parameter answers
        ``400 {"teamId": "teamId is required"}``.

        Args:
            parent_department_id: Raw numeric department id (NOT a hashid) whose
                descendants are counted. ``get_customers(action=
                'list_departments')`` is the lookup that yields these ids.

        Returns:
            ``{"targetCount": int, "targets": [ResourceMetadata]}``

        Raises:
            ReveniumAPIError: 403/422 when the tenant lacks the department budget
                feature; the tool boundary translates that into an explanation.
        """
        body = {"teamId": self.team_id, "parentDepartmentId": parent_department_id}
        return cast(
            Dict[str, Any],
            await self.post("/profitstream/v2/api/ai/cost-controls/department-group-preview", data=body),
        )

    async def get_cost_control_filter_values(self, dimension: str = "PROVIDER") -> Dict[str, Any]:
        """List the values a cost-control filter on ``dimension`` accepts for the team.

        Upstream lists PROVIDER only and answers any other dimension with 400.
        A platform released before the endpoint existed answers 404.

        Args:
            dimension: The filter dimension to list

        Returns:
            ``{"dimension": str, "values": [{"value", "label", "covers"}]}``
        """
        params = self._add_team_id_to_params({"dimension": dimension})
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/ai/filter-values", params=params))

    async def update_cost_control(self, control_id: str, control_data: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing cost control.

        PATCH is a partial update server-side, so the caller's fields are
        passed through unchanged (no fetch-and-merge is needed as it is for
        the full-replacement PUT resources).

        Args:
            control_id: The cost control ID
            control_data: Fields to update (partial)

        Returns:
            Updated cost control data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.patch(
            f"/profitstream/v2/api/ai/cost-controls/{self._quote_path_segment(control_id)}", data=control_data, params=params
        ))

    async def delete_cost_control(
        self, control_id: str, change_reason: Optional[str] = None
    ) -> Dict[str, Any]:
        """Delete a cost control.

        Args:
            control_id: The cost control ID
            change_reason: Why it is deleted, recorded on the change history; sent only when given

        Returns:
            Deletion response
        """
        params = self._with_change_reason(self._add_team_id_to_params(), change_reason)
        return cast(Dict[str, Any], await self.delete(f"/profitstream/v2/api/ai/cost-controls/{self._quote_path_segment(control_id)}", params=params))

    async def get_enforcement_events(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """List cost-control enforcement events with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters — since, until, ruleId,
                level, mode, query, groupBy, groupValue, transactionId

        Returns:
            Response containing enforcement events and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/ai/enforcement-events", params=params))

    async def get_enforcement_events_summary(self, **filters: Any) -> Dict[str, Any]:
        """Count the enforcement events matching a filter, by outcome.

        Takes the same filters as ``get_enforcement_events`` and no paging:
        the answer is a single object of counts, not a page.

        ``level`` and ``mode`` are accepted for query-string compatibility
        with the list and deliberately NOT applied to the counts upstream, so
        a tier or mode selector leaves them where they were instead of zeroing
        the buckets it excludes.

        Args:
            **filters: since, until, ruleId, level, mode, query, groupBy,
                groupValue, transactionId, or one of subscriber and departmentId
                to count one person's or one department's events rule by rule

        Returns:
            ``{"blocked": int, "warned": int, "wouldBlock": int,
            "distinctAffected": int, "resolvedSince": str, "resolvedUntil": str}``;
            with subscriber or departmentId, ``distinctAffected`` is null and
            ``atLeast`` (and for a department ``perPersonScope``) is added
        """
        params = self._add_team_id_to_params(dict(filters))
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/ai/enforcement-events/summary", params=params
        ))

    async def get_enforcement_events_history(self, **filters: Any) -> Dict[str, Any]:
        """Bucket the enforcement events matching a filter over time.

        Takes the same filters as ``get_enforcement_events`` plus ``bucket``
        and ``zone``, and no paging: the answer is one object carrying every
        bar. A bucket with no events is absent rather than returned as a zero.

        Args:
            **filters: since, until, ruleId, level, mode, query, groupBy,
                groupValue, transactionId, bucket, zone

        Returns:
            ``{"buckets": [...], "zone": str, "resolvedSince": str,
            "resolvedUntil": str}``
        """
        params = self._add_team_id_to_params(dict(filters))
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/ai/enforcement-events/history", params=params
        ))

    async def get_enforcement_events_affected(self, **filters: Any) -> Dict[str, Any]:
        """List the people and objects the matching enforcement events name.

        Takes the same filters as ``get_enforcement_events`` plus
        ``affectedSearch``, and no paging: the rows are capped upstream and
        somebody below the cap is reached with ``affectedSearch`` rather than
        by asking for a second page, which is why ``total`` and not a page
        count is what says whether the list is showing everybody.

        Args:
            **filters: since, until, ruleId, level, mode, query, groupBy,
                groupValue, transactionId, affectedSearch

        Returns:
            ``{"rows": [...], "total": int, "resolvedSince": str,
            "resolvedUntil": str}``
        """
        params = self._add_team_id_to_params(dict(filters))
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/ai/enforcement-events/affected", params=params
        ))

    async def get_enforcement_rules(
        self,
        rule_id: Optional[str] = None,
        include_advisory: bool = False,
        include_notify_only: bool = False,
    ) -> Dict[str, Any]:
        """Get the compiled enforcement rules for the current team.

        The team id is the path parameter (not a query param) for this
        endpoint; it comes from the client's configured team_id.

        Args:
            rule_id: Optional rule hashid sent as ``ruleId``, narrowing the
                answer to at most that one rule. An id no rule on the team
                carries answers 200 with an empty ``rules`` list rather than
                404, so an empty answer to a narrowed read means "no such
                rule", not "no rules on this team".
            include_advisory: Send ``include=advisory`` so the answer also
                carries the team's notify-only per-person budgets, after the
                cost-control rows, as rows whose ``action`` is NOTIFY and whose
                ``source`` is ANOMALY. Such a row never blocks. The server
                ignores the flag whenever ``ruleId`` is sent, so the two are
                refused together rather than answered with no advisory rows.
            include_notify_only: Send ``include=notify-only`` so the answer
                also carries the budgets that only notify (``notifyOnly``
                true), which a request without it never sees. Honoured beside
                ``ruleId``. With ``include_advisory`` both names go in one
                comma-separated ``include`` value.

        Returns:
            Compiled enforcement rules, e.g. {"rules": [...], "compiledAt": ...}
        """
        if rule_id is not None and include_advisory:
            raise ValueError(
                "advisory rows are served only on the whole-team read; drop rule_id"
            )
        params: Dict[str, Any] = {}
        if rule_id is not None:
            params["ruleId"] = rule_id
        included = [
            name
            for name, wanted in (
                (ENFORCEMENT_RULES_ADVISORY_INCLUDE, include_advisory),
                (ENFORCEMENT_RULES_NOTIFY_ONLY_INCLUDE, include_notify_only),
            )
            if wanted
        ]
        if included:
            params["include"] = ",".join(included)
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/ai/enforcement-rules/{self._quote_path_segment(self.team_id)}", params=params
        ))

    async def get_enforcement_rule_roster(
        self,
        rule_id: str,
        page: int = 0,
        size: int = 20,
        search: Optional[str] = None,
        band: Optional[str] = None,
        sort: Optional[str] = None,
        dimension: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Page one grouped rule's roster: who it measures and where each sits.

        The team id is the path parameter, as it is for ``get_enforcement_rules``;
        ``ruleId`` is a REQUIRED query parameter here, because a roster belongs
        to one rule. A rule that groups on nothing has no roster and the
        endpoint answers 404 rather than an empty page.

        Args:
            rule_id: Rule hashid whose roster to read
            page: Page number (0-based)
            size: Rows per page
            search: Case-insensitive substring over a row's key, label and email
            band: BLOCKED, WARNED, UNDER or ALL
            sort: PERCENT, SPEND, NAME or LAST_EVENT
            dimension: SUBSCRIBER or DEPARTMENT — a guard, not a selector: one
                that does not match the rule's own grouping is refused

        Returns:
            ``{"rows": [...], "total": int, "threshold": float,
            "blockedCount": int, "warnedCount": int, "underCount": int, ...}``
        """
        params: Dict[str, Any] = {"ruleId": rule_id, "page": page, "size": size}
        for name, value in (("search", search), ("band", band), ("sort", sort), ("dimension", dimension)):
            if value is not None:
                params[name] = value
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/ai/enforcement-rules/{self._quote_path_segment(self.team_id)}/roster", params=params
        ))

    async def get_enforcement_coverage(
        self,
        subscriber: Optional[str] = None,
        department_id: Optional[int] = None,
        blocked_now_offset: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Read which rules apply to one person or one department and which block now.

        The same read the Check limits page makes, with the caller's own credential, so the
        platform decides what the caller may check. Exactly one of the two subjects is sent;
        the platform answers both or neither with 400.

        Args:
            subscriber: An email address or an opaque subscriber id, sent as ``subscriber``
            department_id: A numeric department id, sent as ``departmentId``
            blocked_now_offset: Department mode: where ``blockedNow.first`` starts, sent as
                ``blockedNowOffset``

        Returns:
            The coverage answer as the platform sent it (``subject``, ``verdict``,
            ``stack``, ...), with ``verdict.blockingRules`` in enforcement order.
        """
        params: Dict[str, Any] = {}
        if subscriber is not None:
            params["subscriber"] = subscriber
        if department_id is not None:
            params["departmentId"] = department_id
        if blocked_now_offset is not None:
            params["blockedNowOffset"] = blocked_now_offset
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/ai/enforcement-rules/{self._quote_path_segment(self.team_id)}/coverage", params=params
        ))

    async def get_blocked_people(
        self,
        offset: Optional[int] = None,
        department_id: Optional[int] = None,
        sort: Optional[str] = None,
        direction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Read one page of everyone a budget is blocking right now (operationId list_blocked_people).

        The team id is the path segment, as on ``get_enforcement_coverage``; each query
        parameter is sent only when given, so the platform's own defaults apply otherwise.

        Args:
            offset: Where the page of 25 starts, sent as ``offset``
            department_id: Only this department and its sub-departments, sent as ``departmentId``
            sort: person, department, budget, used, limit or resets
            direction: asc or desc

        Returns:
            The BlockedPeopleAnswer as the platform sent it.
        """
        params: Dict[str, Any] = {
            name: value
            for name, value in (
                ("offset", offset),
                ("departmentId", department_id),
                ("sort", sort),
                ("direction", direction),
            )
            if value is not None
        }
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/ai/enforcement-rules/{self._quote_path_segment(self.team_id)}/blocked-people",
            params=params,
        ))

    # Invoices API methods
    async def get_unpaid_invoice_totals(self) -> Dict[str, Any]:
        """Get the count and total outstanding amount of unpaid invoices.

        Aggregates UNPAID (full amount) and PARTIALLY_PAID (outstanding
        balance) invoices owned by the team, server-side.

        Returns:
            Dict with ``count`` and ``totalAmount``
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/invoices/unpaid-totals", params=params
        ))

    async def get_unpaid_invoice_totals_by_organization(
        self,
        query: Optional[str] = None,
        currency: Optional[str] = None,
        page: int = 0,
        size: int = 20,
    ) -> Dict[str, Any]:
        """Get one page of what each consuming organization owes the team on unpaid invoices.

        The platform orders the rows by balance, highest first, then by name,
        and ignores ``sort``, so none is sent. An organization that owes
        nothing is listed with a zero total.

        Args:
            query: Keeps the organizations whose name contains it, ignoring case
            currency: Currency of the invoices to total; the platform defaults to USD
            page: Page number (0-based)
            size: Number of organizations per page

        Returns:
            Paginated HAL response; rows live under
            ``_embedded.organizationUnpaidTotalResourceList``, each with
            ``organization`` (id, label) and ``totalAmount``.
        """
        params: Dict[str, Any] = self._add_team_id_to_params({"page": page, "size": size})
        if query is not None:
            params["query"] = query
        if currency is not None:
            params["currency"] = currency
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/invoices/unpaid-totals/organizations", params=params
        ))

    # Claude Enterprise seat census (BillingAnalyticsController)
    async def get_seat_utilization(
        self, from_date: str, to_date: str, team_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get the daily Claude Enterprise seat census for a team.

        All three query parameters are required by the endpoint, but teamId is
        a hashid no caller can guess, so it defaults from the client's ambient
        auth context via ``_add_team_id_to_params`` — the same resolution
        ``get_unpaid_invoice_totals`` uses. An explicit ``team_id`` overrides
        it; it is last in the signature precisely because it is the optional
        one, even though the wire contract marks it required.

        The response is a flat SeatUtilizationResponse — a single ``days``
        array of SeatUtilizationDay objects — with no HAL ``_embedded``
        envelope and no pagination. Every count on a day is nullable: the
        vendor withholds the seat and invite figures for an RBAC-group-scoped
        query, so an absent count is not a zero. An organization with no
        Claude Enterprise credential answers 200 with an EMPTY ``days`` array
        rather than an error.

        The endpoint answers 400 when fromDate is after toDate and when the
        span exceeds SEAT_UTILIZATION_MAX_RANGE_DAYS; both are re-checked here
        so a direct client caller gets the constraint instead of an opaque
        upstream failure (the tool layer pre-checks the same two rules and
        raises a structured error first).

        Args:
            from_date: First UTC day to return, inclusive (ISO ``yyyy-MM-dd``)
            to_date: Last UTC day to return, inclusive (ISO ``yyyy-MM-dd``)
            team_id: Optional team hashid overriding the ambient team

        Returns:
            Flat seat-census payload: ``{"days": [...]}``
        """
        self._validate_seat_utilization_range(from_date, to_date)
        params: Dict[str, Any] = {"fromDate": from_date, "toDate": to_date}
        # Ambient team first, explicit override second: _add_team_id_to_params
        # uses dict.update and would otherwise clobber the caller's choice.
        params = self._add_team_id_to_params(params)
        if team_id:
            params["teamId"] = team_id
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/billing/seats", params=params
        ))

    @staticmethod
    def _validate_seat_utilization_range(from_date: str, to_date: str) -> None:
        """Raise ValueError for the two ranges the seat endpoint 400s on.

        Silently skips validation when either bound is not an ISO calendar
        date: the shape complaint belongs to whichever layer parsed it, and
        the API will name the offending parameter itself.
        """
        try:
            # strptime, not date.fromisoformat: 3.11+ widened fromisoformat to
            # accept compact forms like '20260817' that the API then rejects.
            start = datetime.strptime(from_date, "%Y-%m-%d").date()
            end = datetime.strptime(to_date, "%Y-%m-%d").date()
        except (TypeError, ValueError):
            return
        if start > end:
            raise ValueError(f"fromDate ({start}) must not be after toDate ({end})")
        if (end - start).days > SEAT_UTILIZATION_MAX_RANGE_DAYS:
            raise ValueError(
                f"The requested seat-utilization range must not exceed "
                f"{SEAT_UTILIZATION_MAX_RANGE_DAYS} days"
            )

    async def get_invoices(
        self, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """List invoices with page-numbered pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters forwarded as query params
                (e.g. invoiceNumber, startDate, endDate, states, payStates,
                startingAmount, endingAmount)

        Returns:
            Paginated HAL response; items live under ``_embedded.invoiceResourceList``.
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/invoices", params=params
        ))

    async def get_refunds(
        self, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """List refunds with page-numbered pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters forwarded as query params
                (e.g. startDate, endDate, minimum, maximum, query)

        Returns:
            Paginated HAL response; the embedded collection key is resolved by
            ``_extract_embedded_data`` (no refunds on the dev tenant to verify it).
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/refunds", params=params
        ))

    async def get_period_charges(self, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """List period charges with keyset/cursor pagination.

        This endpoint is NOT page-numbered: it returns a top-level ``hasMore``
        flag and an opaque ``cursor``. To page forward, pass the previous
        response's ``cursor`` back in via ``**filters``; there is deliberately
        no ``page`` parameter.

        Args:
            size: Number of items per page
            **filters: Additional query params (e.g. invoiceId, startDate,
                endDate, cursor)

        Returns:
            Top-level dict with ``_embedded.periodChargeResourceList``,
            ``hasMore`` and ``cursor``.
        """
        params: Dict[str, Any] = {"size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/period-charges", params=params
        ))

    # Skills usage API methods
    async def get_skills(
        self, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """List the team's skills with their aggregated usage.

        Doubles as the skill catalog and the cost-by-skill report: each entry
        carries totalCost / callCount / traceCount for the requested window.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional query params forwarded as-is (``period``,
                ``sort``)

        Returns:
            Paginated HAL response; items live under
            ``_embedded.skillUsageResourceList``.
        """
        params: Dict[str, Any] = {"page": page, "size": size}
        params.update(filters)
        # teamId is a required query parameter on both skills operations —
        # omitting it is a 400, not an unscoped read.
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/skills", params=params
        ))

    async def get_skill_by_id(self, skill_id: str, **filters: Any) -> Dict[str, Any]:
        """Get usage detail for a single skill.

        Args:
            skill_id: The skill identifier (Revenium hashid)
            **filters: Additional query params forwarded as-is (``period``)

        Returns:
            Flat skill-usage resource (no HAL envelope around the single item).
        """
        params: Dict[str, Any] = {**filters}
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/skills/{self._quote_path_segment(skill_id)}", params=params
        ))

    # Developer PR-health report API methods
    async def get_vcs_pr_health(
        self,
        source: str,
        start_date: str,
        end_date: str,
        department_id: Optional[int] = None,
        include_descendants: Optional[bool] = None,
        include_attribution_coverage: bool = False,
    ) -> Dict[str, Any]:
        """Get the PR-health report for the team the session resolved.

        All three window parameters are required by the endpoint. ``teamId`` is
        optional upstream, and without it a signed-in user gets the first
        organization they belong to, so ``_vcs_window_params`` always sends the
        resolved team. A department narrows within that organization; one
        outside it answers 404.

        The response is a flat VcsPrHealthResponse (source, startDate, endDate,
        the echoed agingDays/rottingDays, the applied cutoff, excluded
        repositories and department scope, totals, engineers, oldest) - there is
        no HAL ``_embedded`` envelope and no pagination.

        The endpoint answers 400 when startDate is after endDate and when the
        window spans 366 days or more; both are pre-checked at the tool layer so
        the caller gets the constraint rather than an opaque upstream failure.

        Args:
            source: VCS source - ``github`` or ``gitlab``
            start_date: Start of the closed/merged window (ISO ``yyyy-MM-dd``)
            end_date: End of the closed/merged window, inclusive (ISO ``yyyy-MM-dd``)
            department_id: Department to narrow every figure to (omit for the whole organization)
            include_descendants: Also cover the department's descendants; needs department_id
            include_attribution_coverage: Ask for the attributionCoverage block, which the
                platform fills only for source github; sent only when true

        Returns:
            Flat PR-health report payload
        """
        params = self._vcs_window_params(
            source, start_date, end_date,
            includeAttributionCoverage=True if include_attribution_coverage else None,
            **self._vcs_department_params(department_id, include_descendants),
        )
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/billing/users/vcs-pr-health", params=params
        ))

    def _vcs_window_params(
        self, source: str, start_date: str, end_date: str, **optional: Any
    ) -> Dict[str, Any]:
        """Build the window triple, the optional params that were set and the resolved team.

        Every VCS report read is team-scoped by the resolved team (see
        ``get_vcs_pr_health``); a caller-typed team id is never added here.
        """
        return self._vcs_source_params(
            source, startDate=start_date, endDate=end_date, **optional
        )

    def _vcs_source_params(self, source: str, **optional: Any) -> Dict[str, Any]:
        """Build the source, the optional params that were set and the resolved team.

        Used directly by the PR-health reads whose window is optional or absent.
        """
        params: Dict[str, Any] = {"source": source}
        params.update({name: value for name, value in optional.items() if value is not None})
        params.update(self._resolved_team_param())
        return params

    @staticmethod
    def _vcs_department_params(
        department_id: Optional[int], include_descendants: Optional[bool]
    ) -> Dict[str, Any]:
        return {"departmentId": department_id, "includeDescendants": include_descendants}

    async def get_vcs_pr_health_engineers(
        self,
        source: str,
        start_date: str,
        end_date: str,
        page: Optional[int] = None,
        size: Optional[int] = None,
        sort_by: Optional[str] = None,
        sort_dir: Optional[str] = None,
        department_id: Optional[int] = None,
        include_descendants: Optional[bool] = None,
        assisted_only: Optional[bool] = None,
        q: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get one server-sorted page of the PR-health report's engineer rows.

        Team-scoped like ``get_vcs_pr_health``. The response is a flat page
        (page, size, totalElements, totalPages, sortBy, sortDir, engineers) whose
        rows match the report's engineers[] exactly. ``q`` keeps the engineers
        whose login or mapped email contains it, case-insensitively.
        """
        params = self._vcs_window_params(
            source, start_date, end_date,
            page=page, size=size, sortBy=sort_by, sortDir=sort_dir,
            assistedOnly=assisted_only, q=q,
            **self._vcs_department_params(department_id, include_descendants),
        )
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/billing/users/vcs-pr-health/engineers", params=params
        ))

    async def get_vcs_pr_health_prs(
        self,
        source: str,
        start_date: str,
        end_date: str,
        author: str,
        department_id: Optional[int] = None,
        include_descendants: Optional[bool] = None,
        assisted_only: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Get the pull requests behind one engineer's PR-health row.

        Team-scoped like ``get_vcs_pr_health``. ``author`` is required by the
        endpoint (it answers 400 without it) and is the provider login exactly as
        the report's engineers[].authorLogin spells it. The response carries
        bucket counts plus ``open`` and ``closedUnmerged`` lists, each capped
        upstream and flagged by ``openTruncated`` / ``closedUnmergedTruncated``.
        """
        params = self._vcs_window_params(
            source, start_date, end_date,
            author=author, assistedOnly=assisted_only,
            **self._vcs_department_params(department_id, include_descendants),
        )
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/billing/users/vcs-pr-health/prs", params=params
        ))

    async def get_vcs_pr_health_pull_requests(
        self,
        source: str,
        start_date: str,
        end_date: str,
        bucket: Optional[str] = None,
        author: Optional[str] = None,
        page: Optional[int] = None,
        size: Optional[int] = None,
        sort_by: Optional[str] = None,
        sort_dir: Optional[str] = None,
        department_id: Optional[int] = None,
        include_descendants: Optional[bool] = None,
        assisted_only: Optional[bool] = None,
        cause: Optional[str] = None,
        repo: Optional[str] = None,
        ticket: Optional[str] = None,
        triaged: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get one page of the flat, bucketed pull-request list behind the PR-health report.

        Team-scoped like ``get_vcs_pr_health``. The response is a flat page
        (page, size, totalElements, totalPages, sortBy, sortDir, pullRequests).
        Without ``bucket`` the list holds every bucket except AUTOMATION.
        ``cause`` selects one action-queue cause instead and answers 400 together
        with ``bucket``; ``triaged`` is EXCLUDE upstream when omitted, which
        leaves out the pull requests the team dismissed or snoozed.
        """
        params = self._vcs_window_params(
            source, start_date, end_date,
            bucket=bucket, author=author, page=page, size=size,
            sortBy=sort_by, sortDir=sort_dir, assistedOnly=assisted_only,
            cause=cause, repo=repo, ticket=ticket, triaged=triaged,
            **self._vcs_department_params(department_id, include_descendants),
        )
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/billing/users/vcs-pr-health/pull-requests", params=params
        ))

    async def get_vcs_pr_health_repositories(self, source: str) -> Dict[str, Any]:
        """Get the repositories holding open pull requests, with their open count and exclusion flag.

        Team-scoped like ``get_vcs_pr_health``. Unlike the other PR-health
        reads it takes no window and no department: the endpoint declares
        ``source`` and ``teamId`` only, and deliberately ignores the team's cutoff, exclusions
        and automation patterns so an excluded repository is still listed.
        """
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/billing/users/vcs-pr-health/repositories",
            params={"source": source, **self._resolved_team_param()},
        ))

    async def get_vcs_pr_health_breakdown(
        self,
        source: str,
        start_date: str,
        end_date: str,
        group_by: str,
        page: Optional[int] = None,
        size: Optional[int] = None,
        sort_by: Optional[str] = None,
        sort_dir: Optional[str] = None,
        department_id: Optional[int] = None,
        include_descendants: Optional[bool] = None,
        assisted_only: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Get one page of the PR-health figures grouped by repository, engineer or department.

        GET /v2/api/billing/users/vcs-pr-health/breakdown. Team-scoped like
        ``get_vcs_pr_health``; the window is required and bounded the same way.
        ``groupBy`` (repo|engineer|department) is required; ``sortBy``
        (rottingPrs, the default, closedUnmerged, openPrs, name or share),
        ``sortDir``, ``page`` and ``size`` (default 5, 1..200, 400 above) page
        the rows. 200 (application/json) is a flat page: the echoed request and
        thresholds, page/size/totalElements/totalPages, rows[] (key, label, the
        five counts plus pricedRottingPrs/pricedClosedUnmerged, and per group
        noMergesInWindow, mappedEmail/prsInWindow/activeMappedEmail or
        departmentId/directMembersOnly), whole totals and departmentAvailable.
        No dollars are returned. 400, 401, 403, 404 (department) and 500 answer
        application/json ApiError.
        """
        params = self._vcs_window_params(
            source, start_date, end_date,
            groupBy=group_by, page=page, size=size, sortBy=sort_by, sortDir=sort_dir,
            assistedOnly=assisted_only,
            **self._vcs_department_params(department_id, include_descendants),
        )
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/billing/users/vcs-pr-health/breakdown", params=params
        ))

    async def get_vcs_pr_health_queue(
        self,
        source: str,
        per_cause: Optional[int] = None,
        sort_by: Optional[str] = None,
        sort_dir: Optional[str] = None,
        author: Optional[str] = None,
        repo: Optional[str] = None,
        ticket: Optional[str] = None,
        triaged: Optional[str] = None,
        department_id: Optional[int] = None,
        include_descendants: Optional[bool] = None,
        assisted_only: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Get the PR-health action queue: open pull requests grouped by why they need a decision.

        GET /v2/api/billing/users/vcs-pr-health/queue. Team-scoped like
        ``get_vcs_pr_health`` but with no window: the queue holds open pull
        requests only. One group per cause in a fixed order, empty groups
        included, each with its first ``perCause`` rows (default 8, 1..50, 400
        above) in the requested order and its whole totalElements. ``sortBy`` is
        inactivity (default), age, repo, author or review; ``triaged`` is
        EXCLUDE upstream when omitted. 200 (application/json) echoes the
        thresholds, authorGoneDays and every filter next to groups[]. 400, 401,
        403, 404 (department) and 500 answer application/json ApiError.
        """
        params = self._vcs_source_params(
            source,
            perCause=per_cause, sortBy=sort_by, sortDir=sort_dir, author=author,
            repo=repo, ticket=ticket, triaged=triaged, assistedOnly=assisted_only,
            **self._vcs_department_params(department_id, include_descendants),
        )
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/billing/users/vcs-pr-health/queue", params=params
        ))

    async def get_vcs_pr_health_trend(
        self,
        source: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        granularity: Optional[str] = None,
        department_id: Optional[int] = None,
        include_descendants: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Get the PR-health trend: closed-unmerged and at-risk counts per day, week or month.

        GET /v2/api/billing/users/vcs-pr-health/trend. Team-scoped like
        ``get_vcs_pr_health``. Without startDate and endDate the buckets are the
        26 calendar weeks ending with the current one; with them (both or
        neither, at most 366 days, startDate not after endDate, else a 400)
        ``granularity`` picks day (at most 92 days), week (the default) or month.
        ``includeBasis`` is declared and not sent. 200 (application/json) echoes
        the window, granularity, rottingDays, cutoffDate, pricedSince and
        historyStart next to weeks[] (weekStart, asOf, complete, covered, each
        count with its AI-assisted part and its priced part). No dollars are
        returned. 400, 401, 403, 404 (department) and 500 answer
        application/json ApiError.
        """
        params = self._vcs_source_params(
            source,
            startDate=start_date, endDate=end_date, granularity=granularity,
            **self._vcs_department_params(department_id, include_descendants),
        )
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/billing/users/vcs-pr-health/trend", params=params
        ))

    async def get_vcs_pr_health_follow_through(
        self,
        source: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        department_id: Optional[int] = None,
        include_descendants: Optional[bool] = None,
        assisted_only: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Get whether the pull requests PR Health flagged as rotting got fixed.

        GET /v2/api/billing/users/vcs-pr-health/follow-through. Team-scoped like
        ``get_vcs_pr_health``. Without startDate and endDate every flag ever
        taken counts; with them (both or neither, at most 366 days, else a 400)
        only flags taken on those UTC days. 200 (application/json): since,
        flaggedPrs/flaggedMerged/flaggedClosed/flaggedOpen, atRiskThen and
        atRiskNow ({prs, estimatedDollars}), basisThen and basisNow (cost per
        merged pull request, null rather than 0 when it has no basis), and the
        echoed scope. 400, 401, 403, 404 (department) and 500 answer
        application/json ApiError.
        """
        params = self._vcs_source_params(
            source,
            startDate=start_date, endDate=end_date, assistedOnly=assisted_only,
            **self._vcs_department_params(department_id, include_descendants),
        )
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/billing/users/vcs-pr-health/follow-through", params=params
        ))

    async def get_vcs_prs(
        self,
        source: str,
        start_date: str,
        end_date: str,
        granularity: Optional[str] = None,
        group_by: Optional[str] = None,
        include_members: Optional[bool] = None,
        email: Optional[str] = None,
        include_pull_requests: Optional[bool] = None,
        pr_limit: Optional[int] = None,
        pr_offset: Optional[int] = None,
        include_first_merged_on_by_vendor: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Get the merged pull-request report, per login or per repository.

        Team-scoped like ``get_vcs_pr_health``. The response is flat and
        always carries ``syncScope``, which is what tells a tenant with no VCS
        credential apart from one with a quiet window. The platform silently
        ignores ``includeMembers``, ``email`` and ``includePullRequests`` unless
        ``groupBy=repository``; the tool layer rejects them instead.
        ``includeFirstMergedOnByVendor`` adds ``firstMergedOnByVendor``, each
        coding tool's first day in the window with a merged pull request marked
        as made with it; a platform release without it ignores the parameter.
        """
        params = self._vcs_window_params(
            source, start_date, end_date,
            granularity=granularity, groupBy=group_by, includeMembers=include_members,
            email=email, includePullRequests=include_pull_requests,
            prLimit=pr_limit, prOffset=pr_offset,
            includeFirstMergedOnByVendor=include_first_merged_on_by_vendor,
        )
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/billing/users/vcs-prs", params=params
        ))

    # Provider metering-coverage report API methods
    async def get_provider_coverage(
        self,
        period: str = "30d",
        provider: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get the provider metering-coverage report (metered vs. provider-billed spend).

        Read from the analytics host's ``billing_coverage`` route (BACK-4916),
        resolved through ``endpoint_registry``. That route reads the metered
        half from ClickHouse and hands it to the platform's coverage service,
        which computes the report; the platform's own GET, which scans Postgres
        for the metered half and takes seconds or times out on a large team, is
        never called. The body is the platform's coverage report, passed through
        unparsed, so it has the shape the platform GET returned.

        ``teamId`` is the resolved team: the route answers a user token for the
        user's default team without it. ``period`` takes ``24h``, ``7d``,
        ``30d``, ``90d`` or ``custom``, and is sent lower-cased because the
        route matches the names exactly where the platform compared them
        lower-cased. It is not gated on a local enum: the route refuses any
        other value with a 400 that lists the accepted ones. ``custom`` requires
        ``startDate`` and ``endDate`` as ISO instants, of which the platform
        keeps the UTC calendar day, end day included; the other periods ignore
        them. The handler turns calendar dates into those instants
        (``utc_instant_bounds`` in ``analytics_window``). ``provider``
        optionally narrows the report to one provider.

        The route takes no ``apiKey``. The platform GET declares one and ignores
        it (BACK-2959): a real credential id and a nonsense one returned the
        same organization-wide report on dev, so no per-key coverage exists to
        offer.

        The response is a flat coverage report (state, aggregateRatio,
        hiddenSpend, trend, confidence, byProvider[]) with no HAL ``_embedded``
        envelope and no pagination, so it is read with
        ``unwrap_hal_embedded=False``.

        Args:
            period: Comparison window (default ``30d``)
            provider: Optional provider filter (e.g. ``anthropic``); omit for all providers
            start_date: First instant of a ``custom`` period (ISO-8601)
            end_date: Last instant of a ``custom`` period (ISO-8601)

        Returns:
            Flat coverage-report payload, returned unchanged
        """
        params: Dict[str, Any] = {**self._resolved_team_param(), "period": period.lower()}
        if provider is not None:
            params["provider"] = provider
        if start_date is not None:
            params["startDate"] = start_date
        if end_date is not None:
            params["endDate"] = end_date
        route = get_endpoint_config("billing_coverage")
        if route.new_path is None:
            raise RuntimeError("the billing_coverage registry entry names no analytics route")
        if requires_new_api_flag("billing_coverage"):
            raise RuntimeError(
                "the billing_coverage registry entry does not route to the configured analytics host"
            )
        return cast(Dict[str, Any], await self.get(
            route.new_path,
            params=params,
            base_url=route.new_base_url,
            use_bearer=True,
            unwrap_hal_embedded=False,
        ))

    # Tenant ingestion diagnostics API methods
    def _require_tenant_id(self) -> str:
        """Return the tenant id from auth config, or fail with guidance.

        The tenant-scoped ingestion endpoints take the tenant id as a path
        segment; it is normally auto-discovered from the API key.
        """
        tenant_id = self.tenant_id
        if not tenant_id:
            raise ValueError(
                "tenant id is not available from the auth context — set "
                "REVENIUM_TENANT_ID or let auto-discovery resolve it before "
                "calling tenant-scoped endpoints"
            )
        return tenant_id

    async def get_ingestion_failures(
        self, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """List strict-ingestion rejections for the current tenant.

        Newest-first, paginated; each entry carries the failure timestamp,
        structured error details and the (prompt-redacted) original payload.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters (e.g. errorCode)

        Returns:
            Paginated response of ingestion failures
        """
        tenant_id = self._require_tenant_id()
        params = {"page": page, "size": size}
        params.update(filters)
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/tenants/{self._quote_path_segment(tenant_id)}/ingestion-failures", params=params
        ))

    async def set_strict_ingestion_mode(
        self, enabled: bool, allow_ticket_jobs: Optional[bool] = None
    ) -> Dict[str, Any]:
        """Toggle strict ingestion mode for the current tenant.

        When enabled, AI ingestion rejects transactions that reference
        entities (Product, Subscriber, Credential, Consuming Organization)
        which do not already exist for the tenant, instead of auto-creating
        them. Strict mode also suppresses the coding-assistant enricher's
        ticket-grain Jobs unless the tenant opts back in.

        Args:
            enabled: Desired strict-ingestion-mode state
            allow_ticket_jobs: Whether ticket-grain Job creation stays on
                while strict mode is enabled. None omits the field, which the
                API reads as "leave the tenant's current setting unchanged" —
                an explicit False would overwrite an existing opt-in. The
                server refuses True together with enabled=False, and clears
                the stored opt-in whenever strict mode is turned off.

        Returns:
            The updated tenant resource (includes strictIngestionMode and
            strictIngestionAllowTicketJobs)
        """
        tenant_id = self._require_tenant_id()
        body: Dict[str, Any] = {"strictIngestionMode": enabled}
        if allow_ticket_jobs is not None:
            body["allowTicketJobs"] = allow_ticket_jobs
        return cast(Dict[str, Any], await self.patch(
            f"/profitstream/v2/api/tenants/{self._quote_path_segment(tenant_id)}/strict-ingestion-mode",
            data=body,
        ))

    async def set_attribution_detail_text(self, enabled: bool) -> Dict[str, Any]:
        """Toggle free-text attribution detail for the current tenant.

        When enabled, the tenant accepts and serves the free-text ``reason`` on
        coding-assistant session attributions. When disabled — the platform
        default — a POST carrying a reason still succeeds and still records the
        attribution: the server stores null for the text and flags the response
        so the caller knows its note was not kept. Turning it off takes effect
        on the read path immediately and does NOT delete text already stored.
        Structured attribution (ticket, source, subscriber, repository, branch,
        timing) is unaffected in either state.

        Args:
            enabled: Desired attribution-detail-text state

        Returns:
            The updated tenant resource (includes attributionDetailTextEnabled).
            This response is the only place the platform reports the flag:
            GET /v2/api/tenants/{id} is hidden from the published contract, so
            there is no documented read-only endpoint to check it against — the
            sibling strict-ingestion-mode PATCH echoes the same field. The
            hidden route still answered on dev when this was written and is
            deliberately left unwrapped: an undocumented route can be withdrawn
            without a contract change.
        """
        tenant_id = self._require_tenant_id()
        return cast(Dict[str, Any], await self.patch(
            f"/profitstream/v2/api/tenants/{self._quote_path_segment(tenant_id)}/attribution-detail-text",
            data={"attributionDetailTextEnabled": enabled},
        ))

    async def set_usage_billing(self, enabled: bool) -> Dict[str, Any]:
        """Switch usage-based billing on or off for the tenant.

        Off hides the tenant's billing screens (invoices, payment methods, plan
        and subscription screens) and stops the platform rating the tenant's
        usage: AI product usage, its platform usage and ``/v2/events`` produce
        no usage line items. AI metrics are still recorded. Usage that arrives
        while the flag is off is never rated later, so turning it back on rates
        usage from that moment only. Subscription charges and tool-event line
        items are unaffected. The platform default is on.

        Args:
            enabled: Desired state of usage-based billing for the tenant

        Returns:
            The updated tenant resource (includes usageBillingEnabled and the
            sibling tenant flags). Unlike those siblings, usageBillingEnabled
            can also be read without a write: see get_users_me.

        Raises:
            ReveniumAPIError: 403 unless the key is a platform admin or the
                tenant's own tenant admin. The platform deliberately gates this
                toggle more tightly than the other tenant toggles, which also
                admit an organization admin (PRODUCT-3245).
        """
        tenant_id = self._require_tenant_id()
        return cast(Dict[str, Any], await self.patch(
            f"/profitstream/v2/api/tenants/{self._quote_path_segment(tenant_id)}/usage-billing",
            data={"usageBillingEnabled": enabled},
        ))

    async def get_users_me(self) -> Dict[str, Any]:
        """Return the user resource behind the configured credentials.

        Its ``tenant`` stub carries ``usageBillingEnabled``, which makes this
        the one published read path for a tenant flag: the tenant GET is hidden
        from the contract. The stub describes the key's own tenant, which is
        not necessarily the configured ``tenant_id`` the toggles write to.
        """
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/users/me"))

    # Squads API methods
    #
    # Squads are groupings of agents observed in telemetry — the read-only
    # observability continuation of the agents story. Every route requires
    # teamId (canViewOrganization) and accepts an optional `period` filter
    # (server default applies when omitted).
    async def get_squads(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """List squads observed in telemetry (squad entities).

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters (e.g. period)

        Returns:
            Response containing squad entities and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/squads/entities", params=params))

    async def get_squad_executions(
        self, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """List squad executions across all squads (global).

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters (e.g. period, squadName,
                status)

        Returns:
            Response containing squad executions and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/squads", params=params))

    async def get_squad_entity_executions(
        self, squad_id: str, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """List executions scoped to a single squad entity.

        Args:
            squad_id: The squad entity ID
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters (e.g. period)

        Returns:
            Response containing the squad's executions and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/squads/entities/{self._quote_path_segment(squad_id)}/executions", params=params
        ))

    async def get_squad_detail(self, squad_id: str, **filters: Any) -> Dict[str, Any]:
        """Get the detail resource for a single squad.

        Args:
            squad_id: The squad ID
            **filters: Additional filter parameters (e.g. period)

        Returns:
            Squad detail resource
        """
        params = dict(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/squads/{self._quote_path_segment(squad_id)}", params=params))

    async def get_squad_timeline(self, squad_id: str, **filters: Any) -> Dict[str, Any]:
        """Get the execution timeline for a single squad.

        Args:
            squad_id: The squad ID
            **filters: Additional filter parameters (e.g. period)

        Returns:
            Squad timeline resource with an ordered events list
        """
        params = dict(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/squads/{self._quote_path_segment(squad_id)}/timeline", params=params
        ))

    # Customer Management API methods

    # Users API methods
    async def get_users(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of users with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing users data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        # Users endpoint requires teamId (not tenantId like organizations)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/users", params=params))
    async def get_user_by_id(self, user_id: str) -> Dict[str, Any]:
        """Get a specific user by ID.

        Args:
            user_id: The user ID

        Returns:
            User data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/users/{self._quote_path_segment(user_id)}", params=params))
    async def get_user_by_email(self, email: str) -> Dict[str, Any]:
        """Get a user by email address through the lookup-by-email endpoint.

        The platform has no email path segment for users; the lookup reads the
        email as a query value and answers 404 when nobody matches.

        Args:
            email: The user's email address; surrounding spaces are ignored

        Returns:
            User data
        """
        return await self.lookup_user_by_email(email.strip())

    async def lookup_user_by_email(self, email: str) -> Dict[str, Any]:
        """Look up a user by exact email match via the lookup-by-email endpoint.

        Args:
            email: The user's email address (passed as a query parameter)

        Returns:
            Full user resource
        """
        params = self._add_team_id_to_params({"email": email})
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/users/lookup-by-email", params=params))
    async def create_user(self, user_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new user.

        Args:
            user_data: User data to create

        Returns:
            Created user data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.post("/profitstream/v2/api/users", data=user_data, params=params))
    async def update_user(self, user_id: str, user_data: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing user.

        Args:
            user_id: The user ID
            user_data: Updated user data

        Returns:
            Updated user data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/users/{self._quote_path_segment(user_id)}", data=user_data, params=params
        ))

    async def delete_user(self, user_id: str) -> Dict[str, Any]:
        """Delete a user.

        Args:
            user_id: The user ID

        Returns:
            Deletion response
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.delete(f"/profitstream/v2/api/users/{self._quote_path_segment(user_id)}", params=params))
    async def get_current_user(self) -> Dict[str, Any]:
        """Get the user associated with the current security context.

        Returns:
            Current user data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/users/current", params=params))
    # Subscribers API methods
    async def get_subscribers(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of subscribers with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing subscribers data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        # Subscribers endpoint requires teamId (not tenantId)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/subscribers", params=params))
    async def get_subscriber_by_id(self, subscriber_id: str) -> Dict[str, Any]:
        """Get a specific subscriber by ID.

        Args:
            subscriber_id: The subscriber ID

        Returns:
            Subscriber data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/subscribers/{self._quote_path_segment(subscriber_id)}", params=params))
    async def get_subscriber_by_email(self, email: str) -> Dict[str, Any]:
        """Get a subscriber by email address through the lookup-by-email endpoint.

        The platform has no email path segment for subscribers; the lookup reads the
        email as a query value and answers 404 when nobody matches.

        Args:
            email: The subscriber's email address; surrounding spaces are ignored

        Returns:
            Subscriber data
        """
        return await self.lookup_subscriber_by_email(email.strip())

    async def lookup_subscriber_by_email(self, email: str) -> Dict[str, Any]:
        """Look up a subscriber by exact email match via the lookup-by-email endpoint.

        Args:
            email: The subscriber's email address (passed as a query parameter)

        Returns:
            Full subscriber resource
        """
        params = self._add_team_id_to_params({"email": email})
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/subscribers/lookup-by-email", params=params))
    async def create_subscriber(self, subscriber_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new subscriber.

        Args:
            subscriber_data: Subscriber data to create

        Returns:
            Created subscriber data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.post(
            "/profitstream/v2/api/subscribers", data=subscriber_data, params=params
        ))

    async def update_subscriber(
        self, subscriber_id: str, subscriber_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Update an existing subscriber.

        Args:
            subscriber_id: The subscriber ID
            subscriber_data: Updated subscriber data

        Returns:
            Updated subscriber data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/subscribers/{self._quote_path_segment(subscriber_id)}", data=subscriber_data, params=params
        ))

    async def delete_subscriber(self, subscriber_id: str) -> Dict[str, Any]:
        """Delete a subscriber.

        Args:
            subscriber_id: The subscriber ID

        Returns:
            Deletion response
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.delete(f"/profitstream/v2/api/subscribers/{self._quote_path_segment(subscriber_id)}", params=params))
    # Credentials API methods
    async def get_credentials(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of credentials with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing credentials data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/credentials", params=params))

    async def get_credentials_by_organization(
        self, organization_id: str, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """List the credentials attached to one organization (BACK-2958).

        Same credential resources as ``get_credentials``, scoped by the owning
        organization instead of by the caller's team. The organization id is a
        path segment, following the ``get_job_by_id`` shape; the remaining
        parameters are the pageable plus the ``query`` search the operation
        declares.

        No ``teamId`` here, deliberately. The operation declares only
        ``organizationId`` (path), ``query``, ``page``, ``size`` and ``sort``,
        and it scopes itself from the organization in the path. Injecting the
        team id the way every team-scoped method does would put an undeclared
        parameter on the wire — the exact failure
        ``tests/unit/test_openapi_contract.py::TestClientParamsAreDeclared``
        exists to catch — so the injection is omitted rather than forgotten.

        Tenant scoping is enforced server-side, not here: hypercurrent's
        ``CredentialController.listByOrganization`` carries
        ``@PreAuthorize("@authz.canManageOrganization(#organizationId)")``, so
        an organization the caller's team does not manage is refused before
        the service runs. Checked against origin/develop on 2026-09-03; a
        local pre-check would duplicate that gate with a weaker copy.

        Live dev 2026-09-03: for organization ``OQNBA6J`` this returned six
        credentials where the team-scoped ``/credentials`` listing returned
        five, so the two views are not interchangeable — this one answers
        "what does this organization hold", which the team listing cannot.

        Args:
            organization_id: Organization whose credentials to list
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional declared query parameters (``query``, ``sort``)

        Returns:
            Paginated HAL response containing the organization's credentials
        """
        params: Dict[str, Any] = {"page": page, "size": size}
        params.update(filters)
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/credentials/by-organization/{self._quote_path_segment(organization_id)}", params=params
        ))

    async def get_credential_by_id(self, credential_id: str) -> Dict[str, Any]:
        """Get a specific credential by ID.

        Args:
            credential_id: The credential ID

        Returns:
            Credential data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/credentials/{self._quote_path_segment(credential_id)}", params=params))
    async def create_credential(self, credential_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new subscriber credential.

        Args:
            credential_data: Credential data to create with the following structure:
                - label (str, required): Display name for the credential
                - name (str, required): Internal name (typically same as label)
                - subscriberId (str, required): ID of the subscriber
                - teamId (str, required): Team identifier (auto-populated)
                - externalId (str, required): External credential identifier
                - externalSecret (str, required): Secret/password for the credential
                - organizationId (str, required): ID of the organization
                - tags (array, optional): List of tags for categorization
                - subscriptionIds (array, optional): List of subscription IDs to associate

        Returns:
            Created credential data
        """
        # Ensure teamId is set from environment
        if "teamId" not in credential_data:
            credential_data["teamId"] = self.team_id

        return cast(Dict[str, Any], await self.post("/profitstream/v2/api/credentials", data=credential_data))
    async def update_credential(
        self, credential_id: str, credential_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Update an existing subscriber credential.

        Args:
            credential_id: The credential ID to update
            credential_data: Updated credential data with the same structure as create_credential

        Returns:
            Updated credential data
        """
        # Ensure teamId is set from environment
        if "teamId" not in credential_data:
            credential_data["teamId"] = self.team_id

        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/credentials/{self._quote_path_segment(credential_id)}", data=credential_data
        ))

    async def delete_credential(self, credential_id: str) -> Dict[str, Any]:
        """Delete a subscriber credential.

        Args:
            credential_id: The credential ID to delete

        Returns:
            Deletion confirmation
        """
        return cast(Dict[str, Any], await self.delete(f"/profitstream/v2/api/credentials/{self._quote_path_segment(credential_id)}"))
    # Helper methods for credential management
    async def resolve_subscriber_email_to_id(self, email: str) -> Optional[str]:
        """Resolve a subscriber email to the subscriber's id.

        Asks the platform's lookup-by-email endpoint, so every subscriber is
        reachable, not only those on the first page of the list.

        Args:
            email: Subscriber email address

        Returns:
            The subscriber's `id`, or None when no subscriber has that email.

        Raises:
            ReveniumAPIError: Any refusal other than the lookup's 404, so an
                outage is never reported as "not found".
        """
        try:
            subscriber: Any = await self.lookup_subscriber_by_email(email)
        except ReveniumAPIError as e:
            if e.status_code == 404:
                return None
            raise
        if not isinstance(subscriber, dict):
            return None
        return cast(Optional[str], subscriber.get("id"))

    async def resolve_organization_name_to_id(self, name: str) -> Optional[str]:
        """Resolve an exact organization name to the organization's id.

        Pages through the organizations list narrowed by `query`, up to
        `_ORGANIZATION_NAME_SCAN_MAX_PAGES` pages, matching the name exactly.

        Args:
            name: Organization name

        Returns:
            The organization's id, or None when no organization has that name.

        Raises:
            OrganizationNameUnresolvedError: When two organizations share the
                name, or when the scan stops at the page cap with pages unread
                so the name cannot be confirmed unique or found.
            ReveniumAPIError: On any platform refusal.
        """
        # Imported here: the common package imports this module while loading.
        from .common.platform_paging import PLATFORM_MAX_PAGE_SIZE

        matches: List[Any] = []
        page = 0
        scan_complete = False
        while page < _ORGANIZATION_NAME_SCAN_MAX_PAGES:
            response = await self.get_organizations(
                page=page, size=PLATFORM_MAX_PAGE_SIZE, query=name
            )
            matches.extend(
                org.get("id")
                for org in self._extract_embedded_data(response)
                if org.get("name") == name
            )
            total_pages = self._extract_pagination_info(response).get("totalPages") or 1
            page += 1
            if page >= total_pages:
                scan_complete = True
                break
        if len(matches) > 1:
            raise OrganizationNameUnresolvedError(
                f"{len(matches)} organizations are named '{name}' "
                f"(ids: {', '.join(str(org_id) for org_id in matches)}); "
                "pass organizationId to choose one",
                matched_ids=matches,
            )
        if not scan_complete:
            raise OrganizationNameUnresolvedError(
                f"Organization lookup for '{name}' stopped after "
                f"{_ORGANIZATION_NAME_SCAN_MAX_PAGES} pages and could not confirm "
                "the name is unique or found; pass organizationId instead",
                matched_ids=matches,
            )
        return cast(Optional[str], matches[0]) if matches else None

    # Organizations API methods
    async def get_organizations(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of organizations with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing organizations data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        # Organizations endpoint requires tenantId (not teamId)
        params = self._add_tenant_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/organizations", params=params))
    async def get_organization_by_id(self, organization_id: str) -> Dict[str, Any]:
        """Get a specific organization by ID.

        Args:
            organization_id: The organization ID

        Returns:
            Organization data
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/organizations/{self._quote_path_segment(organization_id)}", params=params
        ))

    async def create_organization(self, organization_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new organization.

        Args:
            organization_data: Organization data to create

        Returns:
            Created organization data
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.post(
            "/profitstream/v2/api/organizations", data=organization_data, params=params
        ))

    async def update_organization(
        self, organization_id: str, organization_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Update an existing organization.

        Args:
            organization_id: The organization ID
            organization_data: Updated organization data

        Returns:
            Updated organization data
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/organizations/{self._quote_path_segment(organization_id)}",
            data=organization_data,
            params=params,
        ))

    async def delete_organization(self, organization_id: str) -> Dict[str, Any]:
        """Delete an organization.

        Args:
            organization_id: The organization ID

        Returns:
            Deletion response
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.delete(
            f"/profitstream/v2/api/organizations/{self._quote_path_segment(organization_id)}", params=params
        ))

    async def get_organization_tags(self, organization_id: str) -> Dict[str, Any]:
        """Get all tags associated with an organization.

        Args:
            organization_id: The organization ID

        Returns:
            Organization tags data
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/organizations/{self._quote_path_segment(organization_id)}/tags", params=params
        ))

    # Teams API methods
    async def get_teams(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of teams with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing teams data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        # Teams endpoint requires tenantId instead of teamId
        params = self._add_tenant_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/teams", params=params))
    async def get_team_by_id(self, team_id: str) -> Dict[str, Any]:
        """Get a specific team by ID.

        Args:
            team_id: The team ID

        Returns:
            Team data
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}", params=params))
    async def create_team(self, team_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new team.

        Args:
            team_data: Team data to create

        Returns:
            Created team data
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.post("/profitstream/v2/api/teams", data=team_data, params=params))
    async def update_team(self, team_id: str, team_data: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing team.

        Args:
            team_id: The team ID
            team_data: Updated team data

        Returns:
            Updated team data
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}", data=team_data, params=params
        ))

    async def delete_team(self, team_id: str) -> Dict[str, Any]:
        """Delete a team.

        Args:
            team_id: The team ID

        Returns:
            Deletion response
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.delete(f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}", params=params))
    async def get_team_tags(self, team_id: str) -> Dict[str, Any]:
        """Get all tags associated with a team.

        Args:
            team_id: The team ID

        Returns:
            Team tags data
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/tags", params=params))

    async def get_team_marketplace_settings(self, team_id: str) -> Dict[str, Any]:
        """Get the team's internal (company-owned) plugin marketplace settings.

        Args:
            team_id: The team ID

        Returns:
            Marketplace settings data carrying an internalMarketplaceNames array
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/marketplaces", params=params
        ))

    async def update_team_marketplace_settings(
        self, team_id: str, settings: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Replace the team's internal plugin marketplace settings.

        The endpoint is a full replacement of internalMarketplaceNames, not a merge:
        any name absent from *settings* is dropped, and the API then re-classifies
        plugin-sourced skills from the dropped marketplaces from ORGANIZATION back to
        THIRD_PARTY. Callers must send the complete intended list.

        The resource exposes no version or ETag, so a read-merge-write around it is not
        atomic; the only conflict signal the endpoint documents is a 409.

        Args:
            team_id: The team ID
            settings: Full settings payload, e.g. {"internalMarketplaceNames": [...]}

        Returns:
            Updated marketplace settings data
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/marketplaces",
            data=settings,
            params=params,
        ))

    async def get_team_pr_health_settings(self, team_id: str) -> Dict[str, Any]:
        """Get the team's PR-health settings.

        The response carries the *effective* thresholds: the platform substitutes
        its own defaults when the team has never configured them. cutoffDate is
        the team's own date only, null when it has none (cutoffDateIsDefault is
        then true); PR-health counts then start at defaultCountsSince, six months
        before today (UTC).

        Args:
            team_id: The team ID

        Returns:
            Settings data carrying agingDays, rottingDays, assistedOnly,
            automationPatterns, builtInAutomationPatterns, cutoffDate,
            cutoffDateIsDefault, defaultCountsSince, defaultCutoffDate and
            excludedRepos
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/pr-health", params=params
        ))

    async def update_team_pr_health_settings(
        self, team_id: str, settings: PrHealthSettingsPayload
    ) -> Dict[str, Any]:
        """Update the team's PR-health settings.

        The threshold pair is a full replacement: both agingDays and rottingDays
        are non-nullable with no server-side defaults, so a body carrying only one
        of them fails deserialization and the API answers 400. Nothing is silently
        reset — the write simply does not land. Callers must send the complete
        pair, read-merged from a prior GET when they only mean to change one.

        Every other field is optional: the server leaves assistedOnly,
        automationPatterns, cutoffDate and excludedRepos unchanged when they are
        absent or null, and an empty list clears automationPatterns or
        excludedRepos. builtInAutomationPatterns, cutoffDateIsDefault,
        defaultCountsSince and defaultCutoffDate are read-only echoes.

        The server also enforces agingDays < rottingDays and clamps both fields
        to 1..365; violating either is a 400.

        The resource exposes no version or ETag, so a read-merge-write around it
        is not atomic. Callers can only detect a lost update after the fact, by
        comparing the echoed pair against the pair they sent; a write that
        interleaves between the read and this PUT is still overwritten. Closing
        that window needs a server-side precondition — an ETag with
        If-Match, or a version field the PUT rejects when stale — which the
        endpoint does not offer today and which is out of scope for this client.

        Args:
            team_id: The team ID
            settings: The complete threshold pair plus any optional fields to change

        Returns:
            Updated PR-health settings data
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/pr-health",
            data=dict(settings),
            params=params,
        ))

    async def get_team_pr_health_digest_settings(self, team_id: str) -> Dict[str, Any]:
        """Get the team's PR-health weekly digest and rotting alert settings.

        GET /v2/api/teams/{id}/settings/pr-health/digest (operationId
        get_team_pr_health_digest_settings); the only parameter is the path id.
        200 answers application/json PrHealthDigestSettingsResource; 400, 401,
        403, 404 and 500 answer an application/json ApiError, and 409, 422, 429
        and 504 a */* ApiError.

        Before anything is saved both switches are off, the day is MONDAY at hour
        9 and timezone is null. nextSendAt and nextAlertAt are UTC and null while
        off. rottingDays is the team's PR-health threshold, which the alert uses;
        it is read-only here.

        Args:
            team_id: The team ID

        Returns:
            Digest settings carrying enabled, rottingAlertEnabled, dayOfWeek,
            hourOfDay, timezone, slackConfigurationIds, slackChannels,
            emailAddresses, rottingDays and the read-only schedule and last-send
            fields
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/pr-health/digest", params=params
        ))

    async def update_team_pr_health_digest_settings(
        self, team_id: str, settings: PrHealthDigestSettingsPayload
    ) -> Dict[str, Any]:
        """Update the team's PR-health digest settings.

        PUT /v2/api/teams/{id}/settings/pr-health/digest (operationId
        update_team_pr_health_digest_settings); the only parameter is the path id
        and the required body is application/json PrHealthDigestSettingsResource.
        200 answers application/json PrHealthDigestSettingsResource; 400, 401,
        403, 404 and 500 answer an application/json ApiError, and 409, 422, 429
        and 504 a */* ApiError.

        A partial update: absent or null leaves a field unchanged, a list
        replaces the stored one and an empty list clears it. Callers send only
        the fields they mean to change; read-merging the rest would turn the
        server's per-field update into last-writer-wins. slackConfigurationIds
        must be this team's Slack connections, at most 5; emailAddresses at most
        20 valid addresses; dayOfWeek MONDAY to SUNDAY; hourOfDay 0 to 23;
        timezone an IANA zone. When either switch ends on, at least one Slack
        channel or address and a timezone are required. Anything else is a 400.

        Args:
            team_id: The team ID
            settings: Only the fields to change

        Returns:
            The stored digest settings after the update
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/pr-health/digest",
            data=dict(settings),
            params=params,
        ))

    async def get_team_coding_assistant_filter_settings(self, team_id: str) -> Dict[str, Any]:
        """Get which coding assistants the team pays for at real API rates.

        GET /v2/api/teams/{id}/settings/coding-assistant-filter (operationId
        get_team_coding_assistant_filter_settings); the only parameter is the
        path id. 200 answers application/json CodingAssistantFilterSettingsResource;
        400, 401, 403, 404 and 500 answer an application/json ApiError, and 409,
        422, 429 and 504 a */* ApiError.

        spendSources, confirmedProviders, classificationSource, confidence,
        needsReview and persistence are read-only; the deprecated enabled,
        defaultProviders and allowUserOverride fields are still returned for
        stored-policy compatibility.

        Args:
            team_id: The team ID

        Returns:
            Settings carrying apiRateProviders, confirmedProviders, needsReview,
            classificationSource, confidence, persistence and, from platform
            2.31, spendSources
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/coding-assistant-filter",
            params=params,
        ))

    async def get_team_attribution_identity_policy(self, team_id: str) -> Dict[str, Any]:
        """Get the team's coding-assistant attribution identity policy.

        The response carries the *effective* policy: the platform substitutes the
        strict VERIFIED_DOMAIN_ONLY when the team has never stored a choice, so an
        unconfigured team is indistinguishable from a deliberately strict one on
        the wire. Callers that report the value must say "effective", not
        "configured".

        Requires organization-management permissions upstream; a caller without
        them gets a 403 rather than a redacted read.

        Args:
            team_id: The team ID (a path parameter - no ambient organization
                context is used to resolve it)

        Returns:
            Policy data carrying a single ``policy`` field
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/attribution-identity-policy",
            params=params,
        ))

    async def update_team_attribution_identity_policy(
        self, team_id: str, policy: str
    ) -> Dict[str, Any]:
        """Set the team's coding-assistant attribution identity policy.

        The resource is a single required field, so this PUT is a complete body by
        construction: there is nothing else for a partial write to drop.

        *policy* is sent verbatim. The accepted values today are
        VERIFIED_DOMAIN_ONLY and ALLOW_SELF_ASSERTED_UNVERIFIED, but this client
        deliberately keeps no local copy of that enum - a hard-coded list is what
        blocks a caller from reaching the next value the platform adds, and the
        API already rejects an unknown value with a 400 naming it.

        Requires organization-management permissions upstream.

        Args:
            team_id: The team ID
            policy: The policy value to store

        Returns:
            Updated policy data
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/attribution-identity-policy",
            data={"policy": policy},
            params=params,
        ))

    async def list_team_verified_domains(self, team_id: str) -> List[Dict[str, Any]]:
        """List the email domains the team has verified for identity attribution.

        The endpoint answers with a bare JSON array of VerifiedDomainResource
        rather than a HAL page, so the result carries no ``_embedded`` envelope and
        no pagination metadata. The array survives untouched because ``_request``
        only routes dict responses through ``_extract_embedded_data``.

        The read itself is admin-gated: it requires tenant domain-settings
        permissions, so a 403 here is a permissions answer, not an empty list.

        Args:
            team_id: The team ID

        Returns:
            List of verified domains, each ``{domain, source, joinPolicy}``
        """
        params = self._add_tenant_id_to_params()
        return cast(
            List[Dict[str, Any]],
            await self.get(
                f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/verified-domains",
                params=params,
            ),
        )

    async def add_team_verified_domain(self, team_id: str, domain: str) -> Dict[str, Any]:
        """Add one verified domain to the team.

        Unlike the marketplace-settings PUT this shape resembles, the body is a
        single {"domain": ...} VerifiedDomainRequest and the call ADDS that domain:
        it is not a replacement of the list, and sending an array would be
        rejected. Removal is the separate DELETE below.

        The endpoint is platform-administrator-only by design (hypercurrent #6055):
        an unverified add can claim any unclaimed business domain and route future
        signups to the claiming tenant, so a tenant or organization administrator
        is always answered with a 403 - it is not a permission they can be granted.
        The API also fixes the new mapping's source to ADMIN and its joinPolicy to
        REQUEST, which is why neither is a parameter here.

        Args:
            team_id: The team ID
            domain: The single email domain to add

        Returns:
            The added verified domain resource
        """
        params = self._add_tenant_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/verified-domains",
            data={"domain": domain},
            params=params,
        ))

    async def remove_team_verified_domain(self, team_id: str, domain: str) -> Dict[str, Any]:
        """Remove one verified domain from the team.

        The domain travels as a required query parameter, not in a body, because
        DELETE carries none.

        Requires tenant domain-settings permissions upstream - the same privilege
        the listing needs, and a lesser one than the platform-admin add.

        Args:
            team_id: The team ID
            domain: The email domain to remove

        Returns:
            Delete response data
        """
        params = self._add_tenant_id_to_params({"domain": domain})
        return cast(Dict[str, Any], await self.delete(
            f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/settings/verified-domains",
            params=params,
        ))

    async def list_team_cowork_org_links(self, team_id: str) -> List[Dict[str, Any]]:
        """List every Claude organization the team knows, each with its link state.

        Answers a bare JSON array of ``{claudeOrgUuid, id, source, state, toolName}``,
        where ``id`` is the link id and is null for an organization that is not linked,
        and ``toolName`` is the name shown in Cowork in place of Revenium, or null.
        """
        return cast(
            List[Dict[str, Any]],
            await self.get(
                f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/cowork-org-links",
                params=self._add_tenant_id_to_params(),
            ),
        )

    async def link_team_cowork_org(
        self, team_id: str, request: Dict[str, str]
    ) -> Dict[str, Any]:
        """Link one Claude organization to the team, by ``credentialId`` or ``claudeOrgUuid``.

        Linking an organization the team already linked answers with that link.
        """
        return cast(
            Dict[str, Any],
            await self.post(
                f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/cowork-org-links",
                data=request,
                params=self._add_tenant_id_to_params(),
            ),
        )

    async def unlink_team_cowork_org(self, team_id: str, link_id: str) -> Dict[str, Any]:
        """Remove one Claude organization link; answers 204, so the result is ``{}``."""
        return cast(
            Dict[str, Any],
            await self.delete(
                f"/profitstream/v2/api/teams/{self._quote_path_segment(team_id)}/cowork-org-links/{self._quote_path_segment(link_id)}",
                params=self._add_tenant_id_to_params(),
            ),
        )

    # Organizational Unit (department) API methods
    async def get_departments(self, team_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get the active departments for a team.

        Read-only lookup used to resolve a department name to the id the DEPARTMENT
        dimension expects (insight-run filters, cost-control scopes, group previews).

        The endpoint answers with a bare JSON array rather than a HAL page, so the
        result carries no ``_embedded`` envelope and no pagination metadata. The
        array survives untouched because ``_request`` only routes dict responses
        through ``_extract_embedded_data`` when ``use_bearer`` is True, and this
        call uses the default x-api-key host.

        Args:
            team_id: Restrict the listing to one team. When omitted the ambient
                team from the auth config is sent; the API itself also falls back
                to the caller's own organization when no teamId reaches it.

        Returns:
            List of departments, each ``{id, name, parentId, path, source, externalRef, admins}``
            where ``path`` is the materialized ancestor-id path including the unit
            itself (e.g. ``/12/40/173/``) and ``id``/``parentId`` are JSON numbers.
        """
        return cast(
            List[Dict[str, Any]],
            await self.get(
                "/profitstream/v2/api/departments", params=self._department_team_params(team_id)
            ),
        )

    def _department_team_params(self, team_id: Optional[str]) -> Dict[str, Any]:
        """Scope a department call to ``team_id``, or to the ambient team when omitted."""
        return {"teamId": team_id} if team_id else self._add_team_id_to_params()

    async def search_directory_people(
        self, query: str, team_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Find active people in the team's directory by the start of their email or name.

        The term travels in the body so it never sits in a URL, and the platform
        refuses any address parameter but ``teamId`` with 400. A refused call still
        writes the body, term included, to this server's error log. Answers a
        bare array of at most eight ``{email, displayName, department}``; whether more
        match rides the ``X-Has-More`` response header, which this client does not read.
        """
        return cast(
            List[Dict[str, Any]],
            await self.post(
                "/profitstream/v2/api/directory/persons/search",
                data={"query": query},
                params=self._department_team_params(team_id),
            ),
        )

    async def delete_department_person(
        self, person_id: int, team_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Delete one directory person by id.

        The three department deletes run once (``use_retry=False``): a delete that
        committed before a retryable 5xx would be replayed into a 404, reporting
        failure for a removal that happened.

        Upstream closes the person's open department assignment effective now,
        removes every email mapping pointing at them and deletes the person in one
        transaction; assignment history is kept. Answers 204, so the result is ``{}``.
        """
        return cast(
            Dict[str, Any],
            await self.delete(
                f"/profitstream/v2/api/departments/persons/{self._quote_path_segment(person_id)}",
                params=self._department_team_params(team_id),
                use_retry=False,
            ),
        )

    async def delete_department_person_by_email(
        self, email: str, team_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Delete the directory person an email resolves to (same effect as by id).

        The email never creates a person; an address matching more than one
        directory person is rejected with 400. Answers 204, so the result is ``{}``.
        """
        params = self._department_team_params(team_id)
        params["email"] = email
        return cast(
            Dict[str, Any],
            await self.delete(
                "/profitstream/v2/api/departments/persons", params=params, use_retry=False
            ),
        )

    async def clear_department_assignment_by_email(
        self, email: str, team_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Close the open primary department assignment of the person an email resolves to.

        The person and their email mappings stay. Answers 204 whether or not an
        assignment was open, so the result is ``{}``.
        """
        params = self._department_team_params(team_id)
        params["email"] = email
        return cast(
            Dict[str, Any],
            await self.delete(
                "/profitstream/v2/api/departments/assignments", params=params, use_retry=False
            ),
        )

    async def add_department_admin(
        self, department_id: int, email: str, team_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Name the directory person with ``email`` an admin of one department.

        Runs once (``use_retry=False``) like the department deletes. Naming someone
        who is already an admin changes nothing, except that a CSV-named admin
        becomes named by hand. Answers the department's admins, each
        ``{personId, email, hasLogin, source}``.
        """
        return cast(
            List[Dict[str, Any]],
            await self.put(
                f"/profitstream/v2/api/departments/{self._quote_path_segment(str(department_id))}/admins",
                data={"email": email},
                params=self._department_team_params(team_id),
                use_retry=False,
            ),
        )

    async def remove_department_admin(
        self, department_id: int, person_id: int, team_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """End one directory person's naming as an admin of one department.

        Answers 204 whether or not the person was an admin, so the result is ``{}``
        and only a fresh ``get_departments`` read tells whether they still are.
        """
        return cast(
            Dict[str, Any],
            await self.delete(
                f"/profitstream/v2/api/departments/{self._quote_path_segment(str(department_id))}"
                f"/admins/{self._quote_path_segment(str(person_id))}",
                params=self._department_team_params(team_id),
                use_retry=False,
            ),
        )

    # AI Anomaly and Alert Management API methods

    # AI Anomaly API methods
    async def get_anomalies(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of AI anomalies with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing anomalies data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/sources/ai/anomaly", params=params))
    async def get_anomaly_by_id(self, anomaly_id: str) -> Dict[str, Any]:
        """Get a specific AI anomaly by ID.

        Args:
            anomaly_id: The anomaly ID

        Returns:
            Anomaly data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/sources/ai/anomaly/{self._quote_path_segment(anomaly_id)}", params=params
        ))

    async def get_anomaly_changes(
        self, anomaly_id: str, page: int = 0, size: int = 20
    ) -> Dict[str, Any]:
        """One page of an AI anomaly's change history, newest first.

        Args:
            anomaly_id: The anomaly ID
            page: Page number (0-based)
            size: Entries per page

        Returns:
            HAL page with the entries under ``_embedded.changes`` and a ``page`` block
        """
        params = self._add_team_id_to_params({"page": page, "size": size})
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/sources/ai/anomaly/{self._quote_path_segment(anomaly_id)}/changes",
            params=params,
        ))

    async def get_anomaly_change_summary(self, anomaly_id: str) -> Dict[str, Any]:
        """Who created an AI anomaly and who changed it last, from its history.

        Args:
            anomaly_id: The anomaly ID

        Returns:
            ``{"createdAt", "createdBy", "lastChangedAt", "lastChangedBy", "lastChangeReason",
            "historyStartsAt"}``; ``lastChangeReason`` is null when nothing changed since
            history began or the change was saved without a reason
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/sources/ai/anomaly/{self._quote_path_segment(anomaly_id)}/changes/summary",
            params=params,
        ))

    async def create_anomaly(self, anomaly_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new AI anomaly.

        Args:
            anomaly_data: The anomaly data to create (must include teamId in the body)

        Returns:
            Created anomaly data
        """
        # Ensure teamId is in the request body as required by the API
        if "teamId" not in anomaly_data:
            anomaly_data["teamId"] = self.auth_config.team_id

        # For anomaly creation, teamId goes in the body, not query params
        return cast(Dict[str, Any], await self.post("/profitstream/v2/api/sources/ai/anomaly", data=anomaly_data))
    async def update_anomaly(self, anomaly_id: str, anomaly_data: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing AI anomaly.

        Args:
            anomaly_id: The anomaly ID
            anomaly_data: The updated anomaly data

        Returns:
            Updated anomaly data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/sources/ai/anomaly/{self._quote_path_segment(anomaly_id)}",
            data=anomaly_data,
            params=params,
        ))

    async def delete_anomaly(
        self, anomaly_id: str, change_reason: Optional[str] = None
    ) -> Dict[str, Any]:
        """Delete an AI anomaly.

        Args:
            anomaly_id: The anomaly ID
            change_reason: Why it is deleted, recorded on the change history; sent only when given

        Returns:
            Deletion response
        """
        params = self._with_change_reason(self._add_team_id_to_params(), change_reason)
        return cast(Dict[str, Any], await self.delete(
            f"/profitstream/v2/api/sources/ai/anomaly/{self._quote_path_segment(anomaly_id)}", params=params
        ))

    async def clear_all_anomalies(self) -> Dict[str, Any]:
        """Clear all AI anomalies.

        Returns:
            Deletion response
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.delete("/profitstream/v2/api/sources/ai/anomaly", params=params))

    async def reset_anomaly_budget(self, anomaly_id: str) -> Dict[str, Any]:
        """Reset the in-flight budget accumulation for a CUMULATIVE_USAGE anomaly.

        The natural period boundary is unchanged; only the current period's
        accumulation restarts. The endpoint is authorized per-anomaly (no
        teamId param) and takes no request body. The server returns 404 for
        unknown/inaccessible ids and 422 when the anomaly is not a
        CUMULATIVE_USAGE budget alert.

        Retries are disabled: the reset is a non-idempotent state change, so
        a retry issued after a lost response could also erase usage recorded
        between the attempts. Callers re-run explicitly on failure instead.

        Args:
            anomaly_id: The anomaly ID

        Returns:
            The updated budget progress resource
        """
        return cast(Dict[str, Any], await self.post(
            f"/profitstream/v2/api/ai/alerts/{self._quote_path_segment(anomaly_id)}/budget/reset",
            use_retry=False,
        ))

    async def get_budget_portfolio(
        self, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """Get the budget-progress portfolio of the resolved team (paginated HAL).

        Lists budget progress for every CUMULATIVE_USAGE alert on the team the
        session resolved. ``teamId`` is optional upstream, and without it the
        route answers for every team the caller can read, so the resolved team
        is always sent (``_resolved_team_param``).

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Optional query params — ``now`` (ISO timestamp anchoring
                the progress window), ``includeTrend`` (bool) and ``groupLimit``
                (1 to 100: for a per-group budget, only its highest groups,
                highest first; ``groupCount`` still counts every group) and
                ``periodTotals`` (bool: page 0 also carries totals per budget
                period over every budget the request can read)

        Returns:
            Paginated HAL response of budget-progress entries
        """
        params: Dict[str, Any] = {"page": page, "size": size}
        params.update(filters)
        params.update(self._resolved_team_param())
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/ai/alerts/budgets/portfolio", params=params
        ))

    async def get_budget_progress_bulk(
        self, ids: List[str], **filters: Any
    ) -> Dict[str, Any]:
        """Get budget progress for a specific set of anomaly ids.

        Authorized per-tenant (isAuthenticated); unlike get_budget_portfolio
        the route declares no teamId param. ``ids`` is REQUIRED and passed through as the
        list — httpx repeats the ``ids`` query param for each element.

        Args:
            ids: Anomaly ids to fetch progress for
            **filters: Optional ``now`` / ``includeTrend`` query params

        Returns:
            Response with an ``items`` list of progress resources
        """
        params: Dict[str, Any] = {"ids": ids}
        params.update(filters)
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/ai/alerts/budgets/progress", params=params
        ))

    async def get_anomaly_budget_progress(
        self, anomaly_id: str, **filters: Any
    ) -> Dict[str, Any]:
        """Get the current budget progress for a single anomaly.

        Authorized per-anomaly (canReadAIAnomaly); no teamId param (see
        get_budget_portfolio). The server returns 404 for unknown/inaccessible
        ids; 400 for an id it cannot decode, an anomaly that is not a
        CUMULATIVE_USAGE budget with a tracking period, or a group parameter out
        of range; and 422 for a ``now`` that is not ISO-8601 or a budget it
        cannot calculate.

        Args:
            anomaly_id: The anomaly ID
            **filters: Optional ``now`` / ``includeTrend`` query params, and for a
                per-group budget ``groupPage`` / ``groupSize`` / ``groupSearch``, any
                of which also brings ``summary`` and ``groupPage`` into the answer

        Returns:
            A single budget-progress resource
        """
        params: Dict[str, Any] = dict(filters)
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/ai/alerts/{self._quote_path_segment(anomaly_id)}/budget/progress",
            params=params,
        ))

    async def get_data_connected_sources(self) -> Dict[str, Any]:
        """Get per-pathway data-connection status for the current tenant.

        Breaks the aggregate data-connected check out by ingestion pathway
        (providerBilling, sdkMetering, codingAssistant, traces), each with
        a ``connected`` flag and ``lastReceived`` timestamp.

        Returns:
            Mapping of pathway name to its connection status
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/sources/metrics/ai/data-connected/sources", params=params
        ))

    async def search_provider_api_keys(
        self,
        query: Optional[str] = None,
        provider: Optional[str] = None,
        page: int = 0,
        size: int = 50,
    ) -> Dict[str, Any]:
        """Search one page of the resolved team's provider API keys by name or id.

        ``GET /v2/api/sources/ai/anomaly/provider-dimensions/api-keys``
        (``searchProviderApiKeys``). Query parameters: ``teamId`` (required),
        ``provider`` (optional, one provider), ``query`` (optional,
        case-insensitive match on the key name or id; ``%`` and ``_`` act as
        wildcards), ``apiKeyIds`` (optional lookup by id, not used here),
        ``page`` (zero-based, default 0) and ``size`` (1 to 100, default 50).
        ``teamId`` is the resolved team (``_resolved_team_param``), never a
        caller-typed one.

        200 answers ``application/json`` or ``application/hal+json`` with an
        ``ApiKeyFilterOptionPage``: ``items`` (``id``, ``name``, ``provider``,
        ``partialKeyHint``, ``active``) and ``total``, with no HAL envelope and
        no page metadata. Identifiers and masked hints only, never the secret.
        A page that starts at or after result 1,000 has no items but still
        carries ``total``. 400, 401, 403, 404, 409, 422, 429, 500 and 504 answer
        ``*/*`` with an ``ApiError``.

        Live dev 2026-10-08: without ``teamId`` the route answers 400 "Missing
        request parameter: teamId". ``size`` outside 1 to 100 is not refused:
        ``ProviderDimensionsService.searchApiKeys`` clamps it into range.

        Args:
            query: Text matched against the key name or id
            provider: Provider name to scope the search to (e.g. ``anthropic``)
            page: Zero-based page number
            size: Page size, 1 to 100

        Returns:
            The ``{"items": [...], "total": n}`` page
        """
        params: Dict[str, Any] = {"page": page, "size": size}
        if query:
            params["query"] = query
        if provider:
            params["provider"] = provider
        params.update(self._resolved_team_param())
        return cast(Dict[str, Any], await self.get(
            "/profitstream/v2/api/sources/ai/anomaly/provider-dimensions/api-keys",
            params=params,
        ))

    # AI Alert API methods
    async def get_alerts(
        self,
        page: int = 0,
        size: int = 20,
        start: Optional[str] = None,
        end: Optional[str] = None,
        **filters: Any,
    ) -> Dict[str, Any]:
        """Get list of AI alerts with pagination and date range.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            start: Start date in ISO format (e.g., '2025-05-12T06:00:00.000Z')
            end: End date in ISO format (e.g., '2025-06-11T05:59:59.999Z')
            **filters: Additional filter parameters

        Returns:
            Response containing alerts data and pagination info
        """
        # BACK-2783: no `paged` param. Spring binds a Pageable from
        # page/size/sort; `paged` is a read-only property of the resulting
        # Pageable, not an input, so AIAlertController.find discarded it — and
        # would 400 on it once strict parameter checking is enabled.
        params: Dict[str, Any] = {"page": page, "size": size}

        # Add date range parameters if provided
        if start:
            params["start"] = start
        if end:
            params["end"] = end

        # Add other filters
        params.update(filters)

        # Add team ID
        params = self._add_team_id_to_params(params)

        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/sources/ai/alert", params=params))
    async def get_alert_by_id(self, alert_id: str) -> Dict[str, Any]:
        """Get a specific AI alert by ID.

        Args:
            alert_id: The alert ID

        Returns:
            Alert data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/sources/ai/alert/{self._quote_path_segment(alert_id)}", params=params))
    async def update_alert(self, alert_id: str, update_data: Dict[str, Any]) -> Dict[str, Any]:
        """Update a specific AI alert by ID.

        Args:
            alert_id: The alert ID
            update_data: Data to update

        Returns:
            Updated alert data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.put(
            f"/profitstream/v2/api/sources/ai/alert/{self._quote_path_segment(alert_id)}", data=update_data, params=params
        ))

    async def delete_alert(self, alert_id: str) -> Dict[str, Any]:
        """Delete a specific AI alert by ID.

        Args:
            alert_id: The alert ID

        Returns:
            Deletion response
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.delete(f"/profitstream/v2/api/sources/ai/alert/{self._quote_path_segment(alert_id)}", params=params))
    # AI Models API methods
    async def get_ai_models(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of AI models with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing AI models data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/sources/ai/models", params=params))
    async def search_ai_models(
        self, query: str, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """Search AI models by query using server-side filtering.

        Args:
            query: Search query (provider, name, etc.)
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing matching AI models data and pagination info
        """
        params = {"query": query, "page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/sources/ai/models", params=params))
    async def get_ai_model_providers(self, model_type: Optional[str] = None) -> List[str]:
        """Get the distinct provider names across the AI models available to the team.

        Args:
            model_type: GLOBAL or CUSTOM to restrict to one catalog; omitted
                covers both the global catalog and the team's custom models

        Returns:
            Sorted list of provider names. This endpoint answers with a bare JSON
            array rather than a HAL page, so the result carries no ``_embedded``
            envelope and no pagination metadata.
        """
        params: Dict[str, Any] = {}
        if model_type is not None:
            params["modelType"] = model_type
        params = self._add_team_id_to_params(params)
        return cast(List[str], await self.get("/profitstream/v2/api/sources/ai/models/providers", params=params))
    # Note: Individual AI model endpoint has ID format issues
    # Use search_ai_models() or get_ai_models() to find specific models by ID

    # Metering Element Definition API methods
    async def get_metering_element_definitions(
        self, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]:
        """Get list of metering element definitions with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing metering element definitions data and pagination info
        """
        # BACK-2783: no `paged` param — see the note in get_alerts.
        # MeteringElementDefinitionController.find binds teamId, type, sourceIds
        # and a Pageable; `paged` is not part of that contract.
        params: Dict[str, Any] = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/metering-element-definitions", params=params))
    async def get_metering_element_definition_by_id(self, element_id: str) -> Dict[str, Any]:
        """Get a specific metering element definition by ID.

        Args:
            element_id: The metering element definition ID

        Returns:
            Metering element definition data
        """
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/metering-element-definitions/{self._quote_path_segment(element_id)}"))
    async def create_metering_element_definition(
        self, element_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create a new metering element definition.

        Args:
            element_data: Metering element definition data to create

        Returns:
            Created metering element definition data
        """
        # Ensure teamId is in the request body as required by the API
        if "teamId" not in element_data:
            element_data["teamId"] = self.auth_config.team_id

        logger.info(f"Creating metering element definition: {element_data.get('name', 'Unknown')}")
        logger.debug(f"Element data: {json.dumps(element_data, indent=2, default=str)}")

        try:
            result = cast(Dict[str, Any], await self.post(
                "/profitstream/v2/api/metering-element-definitions", data=element_data
            ))
            logger.info(
                f"Metering element definition creation successful: {result.get('id', 'Unknown ID')}"
            )
            return result
        except Exception as e:
            logger.error("Metering element definition creation failed: {}", str(e))
            raise

    def prepare_metering_element_update_body(
        self, element_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Return the body update_metering_element_definition sends for this element data.

        The configured team fills in when teamId is absent or null (a system element).
        """
        body = dict(element_data)
        if body.get("teamId") is None:
            body["teamId"] = self.auth_config.team_id
        return body

    async def update_metering_element_definition(
        self, element_id: str, element_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Update an existing metering element definition.

        Args:
            element_id: The metering element definition ID
            element_data: Updated metering element definition data

        Returns:
            Updated metering element definition data
        """
        element_data = self.prepare_metering_element_update_body(element_data)

        logger.info(f"Updating metering element definition: {element_id}")
        logger.debug(f"Element data: {json.dumps(element_data, indent=2, default=str)}")

        try:
            result = cast(Dict[str, Any], await self.put(
                f"/profitstream/v2/api/metering-element-definitions/{self._quote_path_segment(element_id)}", data=element_data
            ))
            logger.info(f"Metering element definition update successful: {element_id}")
            return result
        except Exception as e:
            logger.error("Metering element definition update failed: {}", str(e))
            raise

    async def delete_metering_element_definition(self, element_id: str) -> Dict[str, Any]:
        """Delete a metering element definition.

        Args:
            element_id: The metering element definition ID

        Returns:
            Deletion response
        """
        logger.info(f"Deleting metering element definition: {element_id}")

        try:
            result = cast(Dict[str, Any], await self.delete(
                f"/profitstream/v2/api/metering-element-definitions/{self._quote_path_segment(element_id)}"
            ))
            logger.info(f"Metering element definition deletion successful: {element_id}")
            return result
        except Exception as e:
            logger.error("Metering element definition deletion failed: {}", str(e))
            raise

    async def submit_ai_transaction(
        self,
        transaction_data: Dict[str, Any],
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Submit AI transaction data to the metering endpoint.

        Args:
            transaction_data: Transaction data to submit
            idempotency_key: Optional explicit key; auto-generated if omitted.

        Returns:
            Response from the API
        """
        mapped_data = APIFieldMapper().map_transaction_fields(transaction_data)

        return cast(Dict[str, Any], await self.post(
            "/profitstream/v2/api/ai/completions",
            data=mapped_data,
            extra_headers=_idempotency_headers(idempotency_key),
        ))
    # Slack Configuration API methods
    async def get_slack_configurations(self, page: int = 0, size: int = 20) -> Dict[str, Any]:
        """Get list of Slack configurations with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page

        Returns:
            Response containing Slack configurations data and pagination info in standard format
        """
        params = {"page": page, "size": size}
        params = self._add_team_id_to_params(params)
        raw_response = cast(Dict[str, Any], await self.get("/profitstream/v2/api/configurations/slack", params=params))

        # Transform _embedded response format to standard content format
        configurations = self._extract_embedded_data(raw_response)
        pagination_info = self._extract_pagination_info(raw_response)

        # Return in standard format expected by tools
        return {
            "content": configurations,
            "totalElements": pagination_info.get("totalElements", len(configurations)),
            "totalPages": pagination_info.get("totalPages", 1),
            "number": pagination_info.get("number", page),
            "size": pagination_info.get("size", size),
            "first": pagination_info.get("number", 0) == 0,
            "last": pagination_info.get("number", 0) >= pagination_info.get("totalPages", 1) - 1,
            "numberOfElements": len(configurations),
        }

    async def get_slack_configuration_by_id(self, config_id: str) -> Dict[str, Any]:
        """Get a specific Slack configuration by ID.

        Args:
            config_id: The Slack configuration ID

        Returns:
            Slack configuration data
        """
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/configurations/slack/{self._quote_path_segment(config_id)}"))
    # Jobs & Outcomes API methods (/profitstream/v2/api/jobs)

    async def get_jobs(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of jobs with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Optional filter parameters

        Returns:
            Response containing jobs data and pagination info
        """
        params: Dict[str, Any] = {"page": page, "size": size, **filters}
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/jobs", params=params))
    async def get_job_by_id(self, job_id: str) -> Dict[str, Any]:
        """Get a specific job by ID.

        Args:
            job_id: The job identifier

        Returns:
            Job data
        """
        params = self._add_team_id_to_params({})
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/jobs/{self._quote_path_segment(job_id)}", params=params))
    async def get_job_transactions(
        self, job_id: str, cursor: Optional[str] = None, size: Optional[int] = None
    ) -> Dict[str, Any]:
        """Get one page of a job's transactions, ordered by time.

        Args:
            job_id: The job identifier
            cursor: The opaque cursor a previous page returned; omitted for the first page
            size: Rows per page; omitted, the platform sends its own default

        Returns:
            The platform body ``{"transactions": [...], "hasMore": bool,
            "cursor": str | None}``. The job's total is ``transactionCount`` on
            ``get_job_roi``.
        """
        paging: Dict[str, Any] = {
            name: value for name, value in (("cursor", cursor), ("size", size)) if value is not None
        }
        params = self._add_team_id_to_params(paging)
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/jobs/{self._quote_path_segment(job_id)}/transactions", params=params))
    async def get_job_roi(self, job_id: str) -> Dict[str, Any]:
        """Get ROI metrics for a specific job.

        Args:
            job_id: The job identifier

        Returns:
            ROI metrics data
        """
        params = self._add_team_id_to_params({})
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/jobs/{self._quote_path_segment(job_id)}/roi", params=params))
    async def get_job_types(self) -> Dict[str, Any]:
        """Get available job types.

        Returns:
            Response containing available job types
        """
        params = self._add_team_id_to_params({})
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/jobs/types", params=params))
    async def get_job_conversion_funnel(self, **filters: Any) -> Dict[str, Any]:
        """Get conversion funnel analytics (total/successful/converted).

        Args:
            **filters: Optional filter parameters (startDate, endDate, jobType)

        Returns:
            Conversion funnel data
        """
        params: Dict[str, Any] = {**filters}
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/jobs/conversion-funnel", params=params))
    async def get_jobs_roi_summary(self, **filters: Any) -> Any:
        """Get the server-side ROI summary aggregated by job type (BACK-2915).

        Lives on the analytics host, not the profitstream API, and is resolved
        through ``endpoint_registry`` rather than a literal URL: the registry
        pairs the analytics host with the configured platform host, so a dev
        configuration cannot send dev credentials to the production analytics
        host.

        Args:
            **filters: Query parameters to send. The operation declares
                startDate, endDate, metricType and jobType for the caller to
                choose from; ``None`` values are dropped. Anything the operation
                does not declare is discarded upstream without an error, so it
                must be filtered out before it gets here. Its fifth parameter,
                teamId, is always the resolved team.

        Returns:
            Whatever the endpoint answered, uncoerced. The published shape is
            an envelope carrying ``byJobType`` rows and a ``summary`` block, but
            a body of another shape is returned as it arrived so the caller can
            refuse it by name; normalizing it to ``{}`` here would turn a schema
            failure into an empty report. ``unwrap_hal_embedded=False`` because
            this response has no ``_embedded`` member -- the default unwrap
            would collapse it to an empty list and throw away every row.
        """
        params: Dict[str, Any] = {k: v for k, v in filters.items() if v is not None}
        params.update(self._resolved_team_param())
        return await self.get(
            get_endpoint_path("jobs_roi_summary"),
            params=params,
            base_url=get_endpoint_config("jobs_roi_summary").new_base_url,
            use_bearer=True,
            unwrap_hal_embedded=False,
        )
    async def report_job_outcome(self, job_id: str, outcome_data: Dict[str, Any]) -> Dict[str, Any]:
        """Report an outcome for a specific job.

        Args:
            job_id: The job identifier
            outcome_data: Outcome data to report. Forwarded verbatim as the request
                body so callers keep full control of the field set (executionStatus,
                outcomeType, outcomeValue, outcomeCurrency, metadata, outcomeReason,
                reportedBy). Never filter keys here — a field the API adds must reach
                it without a client release.

        Returns:
            Response from the API

        Raises:
            ReveniumAPIError: With status_code 409 if outcome already reported
        """
        params = self._add_team_id_to_params({})
        # The path segment is singular. Both published platform OpenAPI documents
        # (release and snapshot) define only POST /v2/api/jobs/{agenticJobId}/outcome;
        # the plural "/outcomes" spelling this once used came from narrative docs and
        # appears in no machine-readable contract. Re-verify against the generated
        # spec, not prose, before changing it again.
        return cast(Dict[str, Any], await self.post(f"/profitstream/v2/api/jobs/{self._quote_path_segment(job_id)}/outcome", data=outcome_data, params=params))

    async def amend_job_outcome(self, job_id: str, outcome_data: Dict[str, Any]) -> Dict[str, Any]:
        """Amend the outcome already reported for a job (BACK-3091).

        PATCH on the same path the outcome POST uses. The platform's
        UpdateOutcomeRequest accepts the optional outcome fields, a ``reason``
        for the correction, a ``metrics`` array, and ``expectedEntityVersion``
        — the optimistic lock. A stale version is answered with 409 whose
        message carries the current version; the caller (JobManager.amend_outcome)
        turns that into a structured conflict rather than retrying, because the
        amendment is not idempotent and a blind retry appends a duplicate
        revision.

        The PATCH is sent exactly once. Each amendment appends a
        JobOutcomeRevision row, so a transient error arriving after the origin
        already committed would turn one amendment into two while the caller
        saw a single success. ``_retries_for`` already sends every write that
        carries no Idempotency-Key once (BACK-4841); ``use_retry=False`` keeps
        that guarantee on this call even if the transport rule is relaxed, and
        it skips ``_request_with_retry`` altogether. The application-level
        "never retry a 409" rule in JobManager.amend_outcome does nothing about
        the transport one layer down. Retry can come back only when the
        platform declares a dedup key on this operation AND this call sends one
        through ``extra_headers`` (which ``patch`` would first have to accept)
        AND drops ``use_retry=False``. Until then a transient failure surfaces
        to the caller, who can re-read the job and decide.

        Args:
            job_id: The job identifier
            outcome_data: Amendment body, forwarded verbatim for the same
                reason report_job_outcome forwards its body verbatim — a field
                the API adds must reach it without a client release. Never
                filter or rename keys here.

        Returns:
            Response from the API, carrying the job's new ``entityVersion``

        Raises:
            ReveniumAPIError: With status_code 409 if expectedEntityVersion is stale
        """
        params = self._add_team_id_to_params({})
        return cast(Dict[str, Any], await self.patch(f"/profitstream/v2/api/jobs/{self._quote_path_segment(job_id)}/outcome", data=outcome_data, params=params, use_retry=False))

    @staticmethod
    def _quote_path_segment(value: Optional[Union[str, int]]) -> str:
        """Percent-encode a caller-supplied value so it stays ONE path segment.

        Every value interpolated into a request path in this module goes
        through here (BACK-4665): an id of ``../users/U1`` joined in as is
        turned a credential delete into a user delete.
        ``tests/unit/test_client_path_segments.py`` fails on a path that skips it.

        ``quote(value, safe="")`` is not enough on its own. It escapes the
        slash, but ``.`` is an unreserved character and survives, so a value of
        ``.`` or ``..`` reaches the URL as a literal dot-segment -- and
        ``_build_url``'s ``urljoin`` then resolves it away, exactly as a browser
        would: ``/v2/api/jobs/types/../economics`` becomes
        ``/v2/api/jobs/economics``, a DIFFERENT endpoint, and
        ``/v2/api/jobs/types/./economics`` drops the segment entirely. Raised in
        review against the comment below, which promised the encoding kept the
        endpoint fixed.

        Only the two dot-only segments are further encoded, and only as a whole:
        escaping every ``.`` would mangle ordinary names like ``claims.v2`` into
        unreadable URLs for no benefit, because a dot inside a longer segment is
        not a dot-segment (``x..y`` resolves to itself). ``JobManager`` refuses
        these two values before a request is built; this is the transport-level
        guarantee for callers that reach the client directly.

        A missing (``None``) or empty id raises ``ValueError`` rather than
        addressing the collection or a record literally named ``None``. An
        ``int`` id is sent as its decimal text; a ``bool`` is not an id and
        raises ``TypeError``.
        """
        if value is None:
            raise ValueError(_RECORD_ID_REQUIRED)
        if isinstance(value, bool):
            raise TypeError("A record id is text or an integer, not a bool")
        text = str(value) if isinstance(value, int) else value
        quoted = quote(text, safe="")
        if not quoted:
            raise ValueError(_RECORD_ID_REQUIRED)
        if quoted in (".", ".."):
            return quoted.replace(".", "%2E")
        return quoted

    # --- Job type economics (BACK-3090) ---
    #
    # The declaration a job type's ROI is measured against:
    # GET/PUT .../economics, GET/POST .../baselines, POST .../facts, plus the
    # per-job POST .../outcome/metrics. Shaped like the job methods above --
    # literal platform path plus _add_team_id_to_params -- with two rules:
    #
    # 1. The ``{type}`` path segment is caller-supplied free text, not an
    #    opaque platform id, so it is percent-encoded before it reaches the
    #    URL by _quote_path_segment, as every job method's ``{job_id}`` segment
    #    is. A job type containing a slash, a space or a dot-segment would
    #    otherwise change which endpoint is called.
    # 2. Every write here is sent once. The transport never resends a write
    #    that carries no Idempotency-Key (``_retries_for``, BACK-4841), and
    #    none of these operations declares a key for the platform to dedupe
    #    on. The three appends also pass ``use_retry=False``, as
    #    ``amend_job_outcome`` does, because they are not idempotent: a second
    #    delivery of a baseline is a second version, and a second delivery of
    #    a fact is a second fact (or a 409 against the active-fact constraint
    #    for a write that already landed), so that guarantee must survive any
    #    relaxing of the transport rule. The revenium-python-sdk draws the
    #    same line on the same endpoints (``_NON_IDEMPOTENT_RETRY_STATUSES`` in
    #    ``revenium_middleware/_core/outcomes.py`` keeps only 429, which this
    #    transport has no way to express, so it gives that one up too). Only
    #    the GETs keep the read retry (``READ_SERVER_ERROR_RETRIES``); the
    #    economics PUT is safe to repeat but, unkeyed, is sent once too.

    async def get_job_type_economics(self, job_type: str) -> Dict[str, Any]:
        """Read a job type's economics declaration and its current baseline.

        Args:
            job_type: The job type key, e.g. "mcp-test-claims"

        Returns:
            JobTypeEconomicsResource: unitMetricKey, unitLabel, metrics,
            dimensions, monetization, overheadPerUnit/overheadCurrency and the
            embedded currentBaseline

        Raises:
            ReveniumAPIError: With status_code 404 when the type has no
                declaration
        """
        params = self._add_team_id_to_params({})
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/jobs/types/{self._quote_path_segment(job_type)}/economics", params=params))

    async def put_job_type_economics(self, job_type: str, economics: Dict[str, Any]) -> Dict[str, Any]:
        """Create or REPLACE a job type's economics declaration.

        The platform replaces the whole declaration, so a field omitted from
        ``economics`` is cleared rather than left alone. The read-modify-write
        that keeps a partial edit from wiping a declaration lives one layer up,
        in ``JobManager.upsert_job_type_economics`` -- this method sends what it
        is given, verbatim, so a field the contract adds reaches the API
        without a client release.

        Args:
            job_type: The job type key
            economics: The complete JobTypeEconomicsRequest body

        Returns:
            The stored declaration
        """
        params = self._add_team_id_to_params({})
        return cast(Dict[str, Any], await self.put(f"/profitstream/v2/api/jobs/types/{self._quote_path_segment(job_type)}/economics", data=economics, params=params))

    async def list_job_type_baselines(self, job_type: str) -> Any:
        """List a job type's immutable baseline versions, newest first.

        Returns whatever the endpoint answered, uncoerced, for the reason
        ``get_jobs_roi_summary`` returns its body uncoerced: the operation
        declares a bare JSON array, and quietly turning a body of another shape
        into ``[]`` here would render a contract failure as "this job type has
        no baselines" -- a wrong answer that reads exactly like a right one.
        ``JobManager.list_job_type_baselines`` refuses the unexpected envelope
        by name through ``_require_baseline_collection``, the way
        ``_require_roi_summary_envelope`` refuses the ROI summary's.

        Args:
            job_type: The job type key

        Returns:
            The decoded body. The published shape is a list of BaselineResource
            objects, newest first; an empty list means no baseline has been
            declared, which is an answer rather than an error.
        """
        params = self._add_team_id_to_params({})
        return await self.get(f"/profitstream/v2/api/jobs/types/{self._quote_path_segment(job_type)}/baselines", params=params)

    async def create_job_type_baseline(self, job_type: str, baseline: Dict[str, Any]) -> Dict[str, Any]:
        """Append the next immutable baseline version for a job type.

        Append-only: this never replaces the active baseline, it declares a new
        version that supersedes it from ``effectiveFrom``. ``use_retry=False``
        for the reason given in the block comment above -- a replayed POST is a
        second version, and the platform has no dedup key to reject it with.

        Args:
            job_type: The job type key
            baseline: BaselineRequest body; ``effectiveFrom`` is the only field
                the platform requires

        Returns:
            The stored baseline version
        """
        params = self._add_team_id_to_params({})
        return cast(Dict[str, Any], await self.post(f"/profitstream/v2/api/jobs/types/{self._quote_path_segment(job_type)}/baselines", data=baseline, params=params, use_retry=False))

    async def append_job_type_facts(self, job_type: str, facts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Append PERIOD metric facts to a job type.

        ``facts`` is the request body itself -- the operation declares a bare
        JSON array of PeriodFactEntry, not an object wrapping one. Each entry's
        ``key`` must already be declared on the type's economics with
        ``resolution: PERIOD``; an undeclared key, or one declared PER_JOB, is
        a 400 naming the metric. Append-only, so ``use_retry=False``.

        Args:
            job_type: The job type key
            facts: PeriodFactEntry objects, forwarded verbatim

        Returns:
            Whatever the endpoint answered. The platform answers a bodiless
            201, which decodes to ``{}``.
        """
        params = self._add_team_id_to_params({})
        return cast(
            Dict[str, Any],
            await self.post(
                f"/profitstream/v2/api/jobs/types/{self._quote_path_segment(job_type)}/facts",
                data=cast(Any, facts),
                params=params,
                use_retry=False,
            ),
        )

    async def append_job_outcome_metrics(self, job_id: str, metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Append PER_JOB metric facts to a job that already reported an outcome.

        The array is the body, as on the facts append. Each ``key`` must be
        declared PER_JOB on the job type's economics. This does NOT advance the
        job's ``entityVersion``: the facts hang off the outcome rather than
        rewriting it, so a caller holding a version for ``amend_job_outcome``
        still holds a current one afterwards. Append-only, so
        ``use_retry=False``.

        ``job_id`` is percent-encoded for the reason the ``{type}`` segment is:
        ``agenticJobId`` is a user-supplied external identifier, not an opaque
        platform id, so a value carrying a slash would otherwise change which
        endpoint is called. Every job method encodes its id the same way.

        Args:
            job_id: The agentic job identifier
            metrics: OutcomeMetricEntry objects, forwarded verbatim

        Returns:
            Whatever the endpoint answered; the platform answers a bodiless 201
        """
        params = self._add_team_id_to_params({})
        return cast(
            Dict[str, Any],
            await self.post(
                f"/profitstream/v2/api/jobs/{self._quote_path_segment(job_id)}/outcome/metrics",
                data=cast(Any, metrics),
                params=params,
                use_retry=False,
            ),
        )

    async def get_job_outcome_metrics(
        self, job_id: str, page: Optional[int] = None, size: Optional[int] = None
    ) -> Any:
        """Read one page of the outcome metric values recorded on a job.

        Paged by page number and size, not by cursor as ``get_job_transactions``
        is; each is sent only when given, so the platform's own defaults apply
        otherwise. The body is returned uncoerced so the caller can tell an
        empty page from a body of another shape.

        Args:
            job_id: The agentic job identifier
            page: Zero-based page number
            size: Values per page

        Returns:
            The decoded JobOutcomeMetricPagedModel: values under
            ``_embedded.jobOutcomeMetricResourceList`` and ``page`` metadata. A
            job with no values answers a page with no ``_embedded`` member.
        """
        paging: Dict[str, Any] = {
            name: value for name, value in (("page", page), ("size", size)) if value is not None
        }
        params = self._add_team_id_to_params(paging)
        return await self.get(
            f"/profitstream/v2/api/jobs/{self._quote_path_segment(job_id)}/outcome/metrics",
            params=params,
        )

    async def get_session_attributions(self, session_id: str) -> Dict[str, Any]:
        """List the recorded ticket attributions for a coding-assistant session.

        BACK-2769. ``GET /v2/api/sessions/{sessionId}/attribution`` returns one
        interval per attribution write, newest first (``effectiveFrom``
        descending), so element 0 is what the session is attributed to now. An
        empty collection means the session has never been attributed — it is not
        an error.

        Shaped like ``get_job_by_id``: path parameter, encoded by
        ``_quote_path_segment`` into one segment, plus
        ``_add_team_id_to_params``. ``teamId`` is declared optional by the
        operation, but that optionality applies to METERING-scoped API keys
        only, where the platform resolves the team from the key itself. The MCP
        authenticates on the management plane, where omitting ``teamId`` is
        answered with a 400, so it is always sent.

        The write half of this endpoint is deliberately not exposed here — see
        the "Decision (BACK-2769)" note in
        ``tools_decomposed/job_management.py``.

        Args:
            session_id: Opaque coding-assistant session identifier (for Claude
                Code, the session UUID)

        Returns:
            HAL collection of attribution intervals, newest first
        """
        params = self._add_team_id_to_params({})
        return cast(Dict[str, Any], await self.get(
            f"/profitstream/v2/api/sessions/{self._quote_path_segment(session_id)}/attribution",
            params=params,
        ))

    # Tool Registry API methods
    async def list_tools(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """Get list of tools with pagination.

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Additional filter parameters

        Returns:
            Response containing tools data and pagination info
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/tools", params=params))
    async def get_tool(self, tool_id: str) -> Dict[str, Any]:
        """Get a specific tool by ID.

        Args:
            tool_id: The tool ID

        Returns:
            Tool data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/tools/{self._quote_path_segment(tool_id)}", params=params))
    async def get_tool_by_tool_id(self, tool_id: str) -> Dict[str, Any]:
        """Get a specific tool by its toolId (team-scoped).

        Args:
            tool_id: The team-scoped toolId

        Returns:
            Tool data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.get(f"/profitstream/v2/api/tools/by-tool-id/{self._quote_path_segment(tool_id)}", params=params))
    async def create_tool(self, tool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new tool.

        Args:
            tool_data: Tool data to create

        Returns:
            Created tool data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.post("/profitstream/v2/api/tools", data=tool_data, params=params))
    async def update_tool(self, tool_id: str, tool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing tool using PUT.

        Args:
            tool_id: The tool ID
            tool_data: Updated tool fields

        Returns:
            Updated tool data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.put(f"/profitstream/v2/api/tools/{self._quote_path_segment(tool_id)}", data=tool_data, params=params))
    async def delete_tool(self, tool_id: str) -> Dict[str, Any]:
        """Delete a tool.

        Args:
            tool_id: The tool ID

        Returns:
            Deletion response
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.delete(f"/profitstream/v2/api/tools/{self._quote_path_segment(tool_id)}", params=params))
    async def search_tools(self, query: str, page: int = 0, size: int = 20) -> Dict[str, Any]:  # noqa: E501
        """Search tools by text query.

        Args:
            query: Text search query
            page: Page number (0-based)
            size: Number of items per page

        Returns:
            Response containing matching tools
        """
        params = {"name": query, "page": page, "size": size}
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/tools", params=params))
    async def record_tool_event(
        self,
        tool_id: str,
        event_data: Dict[str, Any],
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record an event for a tool by merging tool_id into payload and submitting to metering.

        Args:
            tool_id: The tool ID (merged into event_data as toolId)
            event_data: Event data to record
            idempotency_key: Optional explicit key; auto-generated if omitted.

        Returns:
            Metered event data
        """
        payload = {**event_data, "toolId": tool_id}
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.post(
            "/meter/v2/tool/events", data=payload, params=params,
            extra_headers=_idempotency_headers(idempotency_key),
        ))
    async def meter_tool_event(
        self,
        event_data: Dict[str, Any],
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Submit a tool/function call for metering via global endpoint.

        Args:
            event_data: Event data to meter
            idempotency_key: Optional explicit key; auto-generated if omitted.

        Returns:
            Metered event data
        """
        params = self._add_team_id_to_params()
        return cast(Dict[str, Any], await self.post(
            "/meter/v2/tool/events", data=event_data, params=params,
            extra_headers=_idempotency_headers(idempotency_key),
        ))
    async def get_tool_events(self, tool_id: str, page: int = 0, size: int = 20) -> Dict[str, Any]:
        """Get events for a specific tool via the global tool events log endpoint.

        Scoped read over the same list endpoint `list_tool_events` uses — the
        upstream tool-event surface has no per-tool sub-resource, so the tool is
        applied as a `toolId` filter.

        Args:
            tool_id: The tool ID to filter by
            page: Page number (0-based)
            size: Number of items per page

        Returns:
            Response containing tool events
        """
        params = {"toolId": tool_id, "page": page, "size": size}
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/sources/metrics/tool/events", params=params))
    async def list_tool_events(self, page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        """List tool event logs via global filterable endpoint.

        This list read is the ONLY callable operation on the upstream tool-event
        surface, and it is the whole of this repo's adoption of it. The same
        controller declares a per-event read and inherits create/update/delete
        from the shared CRUD interface, but the per-event read is hidden from the
        API document, gated by ``denyAll()`` and returns 501, and the write verbs
        carry no request mapping at all — so there is nothing else to wrap here.
        Both decisions are recorded in ``.claude/commands/mcp-api-exclusions.yaml``
        so a coverage audit does not re-open them. Recording new usage is a
        different surface entirely (``meter_tool_event`` / ``record_tool_event``).

        Args:
            page: Page number (0-based)
            size: Number of items per page
            **filters: Filter params (tool_id, tool_name, tool_type, operation,
                       transaction_id, product, charge_amount, start_date, end_date)

        Returns:
            Response containing tool event logs
        """
        params = {"page": page, "size": size}
        params.update(filters)
        params = self._add_team_id_to_params(params)
        return cast(Dict[str, Any], await self.get("/profitstream/v2/api/sources/metrics/tool/events", params=params))
    # Tool Analytics endpoints — hosted on app.revenium.ai, Bearer auth
    # Base: https://app.revenium.ai, path prefix: /api/v2/analytics/

    # Known non-production analytics hosts, keyed by the platform API host
    # they pair with. The analytics host is not derivable by naming rule
    # (prod: app.revenium.ai; dev: ai.dev.hcapp.io), so environments outside
    # this map must set REVENIUM_APP_BASE_URL explicitly.
    # Canonical map lives in endpoint_registry so the registry's
    # _resolved_app_base_url and this resolver can never disagree.
    _KNOWN_APP_BASE_URLS = KNOWN_APP_BASE_URLS

    def _get_app_base_url(self) -> str:
        """Return the analytics base URL for insights/tool-analytics calls.

        Resolution order: explicit REVENIUM_APP_BASE_URL > analytics host
        paired with the configured REVENIUM_BASE_URL (known environments) >
        production default. Without the pairing step, a dev configuration
        silently pointed every insights call at the production host, where
        the dev key 401s.
        """
        url = get_config_value("REVENIUM_APP_BASE_URL", None)
        source = "REVENIUM_APP_BASE_URL"
        if not url:
            url = paired_app_base_url(
                get_config_value("REVENIUM_BASE_URL", None), self._KNOWN_APP_BASE_URLS
            )
            source = "the analytics base URL derived from the known-host map"
        if not url.startswith("https://"):
            raise AnalyticsHostMisconfiguredError(
                f"{source} must use HTTPS to prevent Bearer token leakage, got: {url!r}"
            )
        return url

    def _tool_analytics_request(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """The GET arguments of one page of a tool analytics report, answered as the whole envelope.

        ``filters`` carry the platform's parameter names (startDate, endDate,
        toolIds, providers, page, size). The envelope is kept whole rather than
        unwrapped to its items so the reader keeps the ``page`` block that says
        how many pages remain, and the ``period`` the platform read.
        """
        return {
            "params": {**filters, **self._resolved_team_param()},
            "base_url": self._get_app_base_url(),
            "use_bearer": True,
            "unwrap_hal_embedded": False,
        }

    async def get_cost_by_tool(self, **filters: Any) -> Dict[str, Any]:
        """Cost breakdown by tool over time.

        Args:
            **filters: Date range and other filter parameters

        Returns:
            Cost breakdown data by tool
        """
        return cast(Dict[str, Any], await self.get("/api/v2/analytics/cost-by-tool", **self._tool_analytics_request(filters)))

    async def get_cost_by_tool_aggregated(self, **filters: Any) -> Dict[str, Any]:
        """Aggregated cost per tool.

        Args:
            **filters: Date range and other filter parameters

        Returns:
            Aggregated cost data per tool
        """
        return cast(Dict[str, Any], await self.get("/api/v2/analytics/cost-by-tool-aggregated", **self._tool_analytics_request(filters)))

    async def get_cost_by_tool_agent(self, **filters: Any) -> Dict[str, Any]:
        """Tool cost grouped by agent.

        Args:
            **filters: Date range and other filter parameters

        Returns:
            Cost data grouped by agent
        """
        return cast(Dict[str, Any], await self.get("/api/v2/analytics/cost-by-tool-agent", **self._tool_analytics_request(filters)))

    async def get_agent_tool_breakdown(self, **filters: Any) -> Dict[str, Any]:
        """Cost per (agent, tool) pair.

        Args:
            **filters: Date range and other filter parameters

        Returns:
            Cost breakdown by agent-tool pair
        """
        return cast(Dict[str, Any], await self.get("/api/v2/analytics/agent-tool-breakdown", **self._tool_analytics_request(filters)))

    async def get_cost_by_tool_provider(self, **filters: Any) -> Dict[str, Any]:
        """Cost by tool provider over time.

        Args:
            **filters: Date range and other filter parameters

        Returns:
            Cost data by tool provider
        """
        return cast(Dict[str, Any], await self.get("/api/v2/analytics/cost-by-tool-provider", **self._tool_analytics_request(filters)))

    async def get_cost_by_tool_provider_aggregated(self, **filters: Any) -> Dict[str, Any]:
        """Aggregated cost by provider.

        Args:
            **filters: Date range and other filter parameters

        Returns:
            Aggregated cost data by provider
        """
        return cast(Dict[str, Any], await self.get("/api/v2/analytics/cost-by-tool-provider-aggregated", **self._tool_analytics_request(filters)))

    async def get_top_tools_by_call_count(self, **filters: Any) -> Dict[str, Any]:
        """Top 20 tools by call count.

        Args:
            **filters: Date range and other filter parameters

        Returns:
            Top tools ranked by call count
        """
        return cast(Dict[str, Any], await self.get("/api/v2/analytics/top-tools-by-call-count", **self._tool_analytics_request(filters)))

    async def get_tool_cost_and_call_volume(self, **filters: Any) -> Dict[str, Any]:
        """Total cost and call count per tool on one row, ranked by cost then calls, one page at a time.

        Args:
            **filters: startDate, endDate, page and size, under the platform's names

        Returns:
            The whole envelope, with the ``page`` block that says how many pages remain
        """
        return cast(Dict[str, Any], await self.get("/api/v2/analytics/tool-cost-and-call-volume", **self._tool_analytics_request(filters)))

    TEAM_MEDIANS_ASSISTANTS = "claude-code"

    async def get_ai_assistant_team_medians(self, window: Optional[str] = None) -> Dict[str, Any]:
        """Anonymous team medians of coding-assistant habits for the resolved team.

        GET /api/v2/analytics/ai-assistants/team-medians (operation
        ``get_team_medians``) on the analytics host. ``assistants`` is required,
        repeated or comma-separated, and its spec enum holds ``claude-code``
        only; a missing, empty or unknown value answers 400, so it is always
        sent as ``TEAM_MEDIANS_ASSISTANTS``. ``window`` defaults upstream to
        ``14d`` and, verified against dev, also takes ``completed-weeks:<1-4>``
        (anything else is a 400 the spec does not spell out). ``group``
        (team|department) and ``department`` (a department hashid, read only
        with group=department) are declared too and not sent: the answer is for
        the whole team. ``teamId`` is the resolved team.

        200 (application/json) is one of two shapes. With five or more people
        who made a call in the window: window, windowStart, windowEnd, group, n,
        and the nullable medians contextPerCall (nearest 10,000 tokens),
        cacheRebuildRatio (two significant figures) and effortAboveDefaultShare
        (nearest 0.05), plus an optional unavailable[] naming measures without a
        figure. With fewer, or a department that does not resolve: only window,
        group and belowFloor=true. 400, 401, 403, 404, 429 and 500 answer
        application/problem+json (type, title, status, detail, code); the spec
        asks callers to treat a 429 or 5xx as no figures. The body is flat, so
        it is not unwrapped as a HAL collection (which would turn it into []).
        """
        params: Dict[str, Any] = {"assistants": self.TEAM_MEDIANS_ASSISTANTS}
        if window is not None:
            params["window"] = window
        params.update(self._resolved_team_param())
        return cast(Dict[str, Any], await self.get(
            "/api/v2/analytics/ai-assistants/team-medians",
            params=params,
            base_url=self._get_app_base_url(),
            use_bearer=True,
            unwrap_hal_embedded=False,
        ))

    async def get_ai_assistant_savings_findings(self, **params: Any) -> Dict[str, Any]:
        """Ranked savings a team can get back from its coding assistants.

        GET /api/v2/analytics/ai-assistants/savings-findings (operation
        ``get_savings_findings``) on the analytics host. ``params`` are the
        endpoint's own query names (level, page, size, assistant, startDate,
        endDate); ``teamId`` is the resolved team. level=department is paged
        (size at most 100); level=person ignores page and size and returns every
        row. Both levels carry the platform's own ``totals``, which callers copy
        rather than sum. A team without the feature, or an assistant not enabled
        for it, is refused with 403 FORBIDDEN ("not enabled"), as are API keys with
        metering scope; 503 (FLAGS_UNREADABLE or NOT_READY) is a read the platform
        could not finish in time. The body is flat with an ``_embedded`` member beside the
        totals, so it is not unwrapped as a HAL collection.
        """
        return cast(Dict[str, Any], await self.get(
            "/api/v2/analytics/ai-assistants/savings-findings",
            params={**params, **self._resolved_team_param()},
            base_url=self._get_app_base_url(),
            use_bearer=True,
            unwrap_hal_embedded=False,
        ))

    async def get_tool_success_rate(self, **filters: Any) -> Dict[str, Any]:
        """Success rate per tool.

        Args:
            **filters: Date range and other filter parameters

        Returns:
            Success rate data per tool
        """
        return cast(Dict[str, Any], await self.get("/api/v2/analytics/tool-success-rate", **self._tool_analytics_request(filters)))

    async def get_tool_latency(self, **filters: Any) -> Dict[str, Any]:
        """Average execution duration per tool.

        Args:
            **filters: Date range and other filter parameters

        Returns:
            Latency data per tool
        """
        return cast(Dict[str, Any], await self.get("/api/v2/analytics/tool-latency", **self._tool_analytics_request(filters)))

    async def get_tool_filter_options(self) -> Dict[str, Any]:
        """Available tool IDs for filter dropdowns.

        Returns:
            Filter options for tools
        """
        return cast(Dict[str, Any], await self.get(
            "/api/v2/analytics/filter-options/tools",
            params=self._resolved_team_param(),
            base_url=self._get_app_base_url(),
            use_bearer=True,
        ))

    # ── AI Insights API methods (BACK-1455) ────────────────────────────

    async def list_investigators(self) -> List[Dict[str, Any]]:
        """GET /insights/investigators — list registered AI investigators (detectors).

        Returns:
            List of {id, displayName, category, version}.
        """
        result = await self.get(
            "/api/v2/insights/investigators",
            params=self._resolved_team_param(),
            base_url=self._get_app_base_url(),
            use_bearer=True,
            unwrap_hal_embedded=False,
        )
        # Endpoint returns a bare JSON array; the get() return type union allows it.
        return cast(List[Dict[str, Any]], result)

    async def get_recommendation_run(
        self, run_id: str, *, slim: bool = False,
    ) -> Dict[str, Any]:
        """GET /insights/runs/:runId — return one analysis run.

        Args:
            run_id: backend-issued run identifier.
            slim: when True, request the V4-4 MCP-friendly compact response.

        Returns:
            Full RunOutput dict (or slim variant when slim=True).
        """
        params: Dict[str, Any] = {"slim": "true"} if slim else {}
        params.update(self._resolved_team_param())
        result = await self.get(
            f"/api/v2/insights/runs/{self._quote_path_segment(run_id)}", params=params,
            base_url=self._get_app_base_url(),
            use_bearer=True,
            unwrap_hal_embedded=False,
        )
        return cast(Dict[str, Any], result)

    async def list_recommendation_runs(
        self,
        *,
        limit: int = 20,
        cursor: Optional[str] = None,
        status: Optional[str] = None,
        since: Optional[str] = None,
        until: Optional[str] = None,
        triggered_by: Optional[str] = None,
    ) -> Dict[str, Any]:
        """GET /insights/runs — cursor-paginated list of analysis runs.

        Args:
            limit: page size (backend caps at 100).
            cursor: opaque next-page token from prior response.
            status: filter (running|completed|partial|failed|cancelled).
            since: ISO 8601 lower bound on `created`.
            until: ISO 8601 upper bound on `created`.
            triggered_by: filter (user|system|schedule|api).

        Returns:
            {"data": [...], "next_cursor": str | None}
        """
        params: Dict[str, Any] = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        if status:
            params["status"] = status
        if since:
            params["since"] = since
        if until:
            params["until"] = until
        if triggered_by:
            params["triggered_by"] = triggered_by
        params.update(self._resolved_team_param())
        result = await self.get(
            "/api/v2/insights/runs", params=params,
            base_url=self._get_app_base_url(),
            use_bearer=True,
            unwrap_hal_embedded=False,
        )
        return cast(Dict[str, Any], result)

    @staticmethod
    def _as_cursor_envelope(payload: Any, *, context: str) -> Dict[str, Any]:
        """Normalize a cursor-list response to ``{"data": [...], "next_cursor": ...}``.

        A bare JSON array is wrapped as a single page (an array carries no
        cursor, so ``next_cursor`` is None) and a dict is already the documented
        envelope and passes through untouched. Any other shape raises: degrading
        to an empty envelope would let upstream schema breakage render as a
        confident "0 items" success, which is a false negative the caller cannot
        detect.

        Args:
            payload: Parsed response body — array, envelope dict, or anything else.
            context: Caller label named in the raised error for an unrecognized shape.

        Returns:
            The cursor envelope every caller of these list endpoints expects.
        """
        if isinstance(payload, list):
            return {"data": payload, "next_cursor": None}
        if isinstance(payload, dict):
            # An envelope must carry a list-valued data field — passing a
            # malformed dict through would let callers read a missing/null
            # data key as an empty page and report zero items for a real run.
            if isinstance(payload.get("data"), list):
                return payload
            raise ReveniumAPIError(
                f"{context}: envelope is missing a list-valued 'data' field "
                f"(got {type(payload.get('data')).__name__})",
                status_code=None,
            )
        raise ReveniumAPIError(
            f"{context}: unexpected response shape {type(payload).__name__} "
            "(expected a JSON array or a data/next_cursor envelope)",
            status_code=None,
        )

    async def list_recommendation_feedback(
        self,
        run_id: str,
        *,
        limit: int = 20,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """GET /insights/runs/:runId/feedback — cursor-paginated feedback list.

        Args:
            run_id: ID of the recommendation run.
            limit: requested page size (the backend may cap it server-side; the handler surfaces possible truncation when a cursorless page comes back full).
            cursor: opaque next-page token from prior response.

        Returns:
            {"data": [...], "next_cursor": str | None}

        Notes:
            The endpoint currently answers with a BARE JSON ARRAY rather than the
            envelope above, and it answers 200 with ``[]`` for an unknown run_id.
            The array shape is normalized here — the client owns the wire, so
            callers get the documented envelope regardless of which shape the
            backend sends. A dict is passed through untouched so that adopting the
            envelope backend-side is a no-op here; any other shape raises a
            structured ``ReveniumAPIError`` naming this caller.
            A bare array is inherently single-page, hence ``next_cursor=None``.
        """
        params: Dict[str, Any] = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        params.update(self._resolved_team_param())
        result = await self.get(
            f"/api/v2/insights/runs/{self._quote_path_segment(run_id)}/feedback",
            params=params,
            base_url=self._get_app_base_url(),
            use_bearer=True,
            unwrap_hal_embedded=False,
        )
        return self._as_cursor_envelope(
            result, context=f"list_recommendation_feedback(run_id={run_id})",
        )

    async def trigger_recommendation_run(
        self,
        period_start: str,
        period_end: str,
        *,
        filter_agent: Optional[List[str]] = None,
        filter_product_id: Optional[List[str]] = None,
        filter_trace_type: Optional[List[str]] = None,
        filter_consuming_org_id: Optional[List[str]] = None,
        filter_environment: str = "",
        filter_department_id: str = "",
        filter_include_descendants: bool = True,
        exclude_investigator_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """POST /insights/runs — trigger an analysis run (returns 202 + runId).

        Args:
            period_start, period_end: ISO 8601 strings. Backend enforces
                ``period_end > period_start`` and a 90-day max span.
            filter_*: optional whitelist/scoping arrays — empty list = unfiltered.
            filter_department_id: single department id — "" = tenant-wide.
                Single-valued, unlike the neighbouring filter arrays; resolve the
                id with manage_customers' ``list_departments``.
            filter_include_descendants: include the department's sub-departments. Always
                sent, defaulting to the backend's own default of True — sending
                False would narrow the run to the department's own rows.
            exclude_investigator_ids: skip specific detectors; None = run all.

        The body declares two coding-assistant switches,
        ``filterIncludeCodingAssistants`` and
        ``filterIncludeCodingAssistantsForCostDetectors``, and neither is sent:
        the platform describes both as "Accepted for compatibility and
        ignored". From release 2.30.0 Insights leaves coding-assistant spend
        out, except assistant calls billed per call through a cloud provider.

        Returns:
            {"runId": str, "findingsCount": int, "recommendationsCount": int,
             "totalDurationMs": int, "status": str, "failedInvestigators": [...],
             "duplicated": bool, "findingsTruncated": bool,
             "findingsConsideredCount": int}

        Notes:
            A fresh UUID4 ``Idempotency-Key`` header is generated per call. The
            same key is reused across any transient retries inside
            ``_request_with_retry``, so the backend dedupes correctly when the
            network blips mid-request.
        """
        body: Dict[str, Any] = {
            "periodStart": period_start,
            "periodEnd": period_end,
            "filterAgent": filter_agent or [],
            "filterProductId": filter_product_id or [],
            "filterTraceType": filter_trace_type or [],
            "filterConsumingOrgId": filter_consuming_org_id or [],
            "filterEnvironment": filter_environment,
            "filterDepartmentId": filter_department_id,
            "filterIncludeDescendants": filter_include_descendants,
        }
        if exclude_investigator_ids is not None:
            body["excludeInvestigatorIds"] = exclude_investigator_ids

        result = await self.post(
            "/api/v2/insights/runs",
            data=body,
            params=self._resolved_team_param(),
            base_url=self._get_app_base_url(),
            use_bearer=True,
            unwrap_hal_embedded=False,
            extra_headers=_idempotency_headers(),
        )
        return cast(Dict[str, Any], result)

    async def submit_recommendation_feedback(
        self,
        run_id: str,
        recommendation_id: str,
        action: str,
        *,
        dismissal_reason: str = "",
        confidence_rating: int = 0,
        realized_savings: Union[str, float, int] = 0,
        realized_savings_currency: str = "USD",
        realized_savings_measured_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        """POST /insights/feedback — record feedback on a recommendation.

        Args:
            action: one of acknowledged | implemented | dismissed |
                not_applicable | already_aware.
            confidence_rating: -1, 0, or 1.
            realized_savings_currency: ISO 4217 3-letter code; uppercased here
                as a safety net (backend zod also transforms, but we own the wire).

        Notes:
            Fresh UUID4 ``Idempotency-Key`` per call; reused across retries.
        """
        body: Dict[str, Any] = {
            "runId": run_id,
            "recommendationId": recommendation_id,
            "action": action,
            "dismissalReason": dismissal_reason,
            "confidenceRating": confidence_rating,
            "realizedSavings": realized_savings,
            "realizedSavingsCurrency": realized_savings_currency.upper(),
        }
        if realized_savings_measured_at is not None:
            body["realizedSavingsMeasuredAt"] = realized_savings_measured_at
        result = await self.post(
            "/api/v2/insights/feedback",
            data=body,
            params=self._resolved_team_param(),
            base_url=self._get_app_base_url(),
            use_bearer=True,
            unwrap_hal_embedded=False,
            extra_headers=_idempotency_headers(),
        )
        return cast(Dict[str, Any], result)


# Global client instance for connection pooling optimization
_global_client: Optional[ReveniumClient] = None


@lru_cache(maxsize=1)
def get_optimized_client(auth_config: Optional[AuthConfig] = None) -> ReveniumClient:
    """Get a singleton ReveniumClient instance for optimal connection pooling.

    This function ensures we reuse the same HTTP client instance across the application,
    maximizing the benefits of connection pooling and reducing latency.

    Args:
        auth_config: Authentication configuration. If not provided, will load from environment.

    Returns:
        Singleton ReveniumClient instance
    """
    global _global_client

    if _global_client is None:
        _global_client = ReveniumClient(auth_config)
        logger.info("Created optimized ReveniumClient with connection pooling")

    return _global_client


async def close_global_client() -> None:
    """Close the global client instance. Call this during application shutdown."""
    global _global_client

    if _global_client is not None:
        await _global_client.close()
        _global_client = None
        logger.info("Closed global ReveniumClient")
