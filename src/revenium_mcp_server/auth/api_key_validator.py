"""Per-request Revenium API-key validation against the platform /users/me.

Pure module: no FastMCP imports. Wrapped by ApiKeyTokenVerifier for the
FastMCP auth gate. Validates a bearer token by calling the HyperCurrent
Management API and caches the resulting identity for a short TTL.
"""
from __future__ import annotations

import asyncio
import hashlib
from typing import Literal, Optional

import httpx
from cachetools import TTLCache
from loguru import logger
from pydantic import BaseModel, ConfigDict, ValidationError

from ..client import get_shared_http_client
from ..platform_lockout import lockout_message, platform_lockouts, stated_wait_seconds

DEFAULT_CACHE_TTL_SECONDS = 30
# Valid keys get codeless 403s in normal use (a missing or foreign id, a feature
# that is off), so evicting on each one would turn an agent probing ids into one
# /users/me per tool call, and a /users/me 429 locks the key out. Ten seconds
# absorbs such a burst yet stays well under DEFAULT_CACHE_TTL_SECONDS, so a
# revoked key is still dropped long before its cache entry would expire.
AMBIGUOUS_REFUSAL_EVICTION_INTERVAL_SECONDS = 10
_CACHE_MAXSIZE = 10_000
_USERS_ME_PATH = "/profitstream/v2/api/users/me"
# Single message for every "the platform does not accept this key" outcome, so
# the 403 (live semantics) and 401 (defensive) branches are indistinguishable to
# callers and never reflect the upstream body back to them.
_INVALID_KEY_MESSAGE = "API key is invalid, revoked, or unknown"


class ApiKeyValidationError(Exception):
    """Base class for all API-key validation failures."""


class PlatformLockoutValidationError(ApiKeyValidationError):
    """The platform asked this key to wait (HTTP 429) before its next request."""

    def __init__(self, wait_seconds: int) -> None:
        super().__init__(lockout_message(wait_seconds))
        self.wait_seconds = wait_seconds


class InvalidTokenError(ApiKeyValidationError):
    """Key unknown, revoked, or soft-deleted.

    Raised for a generic (non-suspended, non-expired, non-scope) 403 from
    /users/me — the live platform's answer for every key it does not recognize —
    and also for a 401, which is kept as a defensive branch in case the backend
    ever moves to the conventional status.
    """


class KeySuspendedError(ApiKeyValidationError):
    """403 'API key is suspended'."""


class KeyExpiredError(ApiKeyValidationError):
    """403 'API key has expired'."""


class InsufficientScopeError(ApiKeyValidationError):
    """403 'Insufficient API key scope', or the rev_mk_ edge pre-check."""


class ApiKeyIdentity(BaseModel):
    """Identity resolved from a validated API key (one UserResource)."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    tenant_id: str
    team_id: str
    team_ids: tuple[str, ...]
    email: str
    roles: list[str]
    scope_from_prefix: Literal["WRITE", "READ", "METERING", "UNKNOWN"]


_KEY_STATE_REFUSALS: tuple[tuple[str, str, type[ApiKeyValidationError]], ...] = (
    ("suspended", "api key is suspended", KeySuspendedError),
    ("expired", "api key has expired", KeyExpiredError),
    ("scope", "insufficient api key scope", InsufficientScopeError),
)


def _users_me_key_refusal(platform_text: str) -> Optional[type[ApiKeyValidationError]]:
    """The key failure a /users/me 403 names, matched by one bare word.

    Valid only for /users/me, where every 403 is about the key, so the word alone
    tells the key's state.
    """
    text = platform_text.lower()
    return next((error for word, _, error in _KEY_STATE_REFUSALS if word in text), None)


def key_state_refusal(platform_text: str) -> Optional[type[ApiKeyValidationError]]:
    """The key failure a 403 from any other endpoint names, or None.

    Matches only the platform's own key-state texts ('API key is suspended',
    'API key has expired', 'Insufficient API key scope'), case-insensitively, so a
    role refusal that merely contains 'scope', 'expired' or 'suspended' (such as
    "outside the scope of your role") is not read as a key failure.
    """
    text = platform_text.lower()
    return next((error for _, phrase, error in _KEY_STATE_REFUSALS if phrase in text), None)


def _strip_bearer(token: str) -> str:
    stripped = token.strip()
    if stripped[:7].lower() == "bearer ":
        return stripped[7:].strip()
    return stripped


def _fingerprint(token: str) -> str:
    """First 8 hex chars of SHA-256 — safe to log, never the raw token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:8]


def _cache_key(token: str) -> str:
    """Full SHA-256 hex digest — the cache lookup key (collision-resistant)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _scope_from_prefix(token: str) -> Literal["WRITE", "READ", "METERING", "UNKNOWN"]:
    if token.startswith("rev_sk_"):
        return "WRITE"
    if token.startswith("rev_rk_"):
        return "READ"
    if token.startswith("rev_mk_"):
        return "METERING"
    return "UNKNOWN"


class ApiKeyValidator:
    """Validates bearer tokens against /users/me with a short-TTL identity cache."""

    def __init__(
        self,
        *,
        platform_base_url: str,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        self._base_url = platform_base_url.rstrip("/")
        self._cache: TTLCache = TTLCache(maxsize=_CACHE_MAXSIZE, ttl=ttl_seconds)
        self._recent_ambiguous_evictions: TTLCache = TTLCache(
            maxsize=_CACHE_MAXSIZE, ttl=AMBIGUOUS_REFUSAL_EVICTION_INTERVAL_SECONDS
        )
        # Per-key single-flight: concurrent requests for the SAME cache key
        # share one /users/me call; requests for DIFFERENT keys never block
        # each other. _inflight_guard only protects the short dict lookup.
        self._inflight_locks: dict[str, asyncio.Lock] = {}
        self._inflight_guard = asyncio.Lock()

    def invalidate(self, token: str) -> None:
        """Drop a cached identity so the next request re-validates."""
        self._cache.pop(_cache_key(_strip_bearer(token)), None)

    def invalidate_after_ambiguous_refusal(self, token: str) -> None:
        """Drop a cached identity at most once per AMBIGUOUS_REFUSAL_EVICTION_INTERVAL_SECONDS per key."""
        key = _cache_key(_strip_bearer(token))
        if key in self._recent_ambiguous_evictions:
            return
        self._recent_ambiguous_evictions[key] = True
        self._cache.pop(key, None)

    async def validate(self, token: str) -> ApiKeyIdentity:
        token = _strip_bearer(token)
        scope = _scope_from_prefix(token)
        if scope == "METERING":
            raise InsufficientScopeError(
                "Metering-only keys (rev_mk_) cannot access the MCP server's "
                "management surface"
            )

        self._refuse_inside_a_platform_wait(token)
        key = _cache_key(token)
        # Fast path: cache hits return concurrently without the lock.
        cached: ApiKeyIdentity | None = self._cache.get(key)
        if cached is not None:
            return cached
        # Slow path: acquire a per-key lock so concurrent requests for the same
        # key collapse to a single /users/me call (single-flight), while
        # distinct keys validate concurrently.
        async with self._inflight_guard:
            lock = self._inflight_locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._inflight_locks[key] = lock

        async with lock:
            # Re-check under the lock in case a concurrent request for the same
            # key populated the entry while we waited.
            cached_locked: ApiKeyIdentity | None = self._cache.get(key)
            if cached_locked is not None:
                return cached_locked
            try:
                identity = await self._fetch(token, scope)
                self._cache[key] = identity
                return identity
            finally:
                # Drop the per-key lock so the map cannot grow unbounded. On
                # success a late waiter re-checks and hits the now-populated
                # cache; on failure (no cache entry) waiters retry independently
                # — negative caching to dedupe failed lookups is deferred.
                async with self._inflight_guard:
                    self._inflight_locks.pop(key, None)

    def _refuse_inside_a_platform_wait(self, token: str) -> None:
        seconds_left = platform_lockouts.remaining(token, self._base_url)
        if seconds_left is not None:
            raise PlatformLockoutValidationError(seconds_left)

    async def _fetch(
        self,
        token: str,
        scope: Literal["WRITE", "READ", "METERING", "UNKNOWN"],
    ) -> ApiKeyIdentity:
        self._refuse_inside_a_platform_wait(token)
        client = get_shared_http_client()
        try:
            resp = await client.get(
                f"{self._base_url}{_USERS_ME_PATH}",
                headers={"x-api-key": token},
            )
        except httpx.HTTPError as exc:
            logger.info(
                "API-key validation transport error {} for key_fingerprint={}",
                type(exc).__name__,
                _fingerprint(token),
            )
            raise ApiKeyValidationError(
                f"Platform unreachable: {type(exc).__name__}"
            ) from exc
        status = resp.status_code
        fp = _fingerprint(token)

        if status == 200:
            try:
                data = resp.json()
                team_ids = tuple(t["id"] for t in (data.get("teams") or []))
                # defaultTeamId can be null; fall back to the first team so a
                # user without an explicit default still resolves a tenant.
                team_id = data.get("defaultTeamId")
                if not team_id:
                    if not team_ids:
                        # Structurally valid response, but the account has no
                        # team — raise a clear error instead of letting a None
                        # team_id fail Pydantic and surface as "Malformed".
                        raise ApiKeyValidationError(
                            "Account has no team assigned; cannot resolve a tenant"
                        )
                    team_id = team_ids[0]
                if team_id not in team_ids:
                    # Invariant: the resolved default is always a member of
                    # team_ids so it passes downstream membership validation.
                    team_ids = (team_id, *team_ids)
                return ApiKeyIdentity(
                    user_id=data["id"],
                    tenant_id=data["tenantId"],
                    team_id=team_id,
                    team_ids=team_ids,
                    email=data.get("email", ""),
                    roles=data.get("roles", []),
                    scope_from_prefix=scope,
                )
            except (KeyError, ValidationError, ValueError) as exc:
                logger.warning(
                    "Malformed /users/me 200 response for key_fingerprint={}: {}",
                    fp,
                    type(exc).__name__,
                )
                raise ApiKeyValidationError(
                    "Malformed /users/me response from platform"
                ) from exc
        if status == 429:
            wait = stated_wait_seconds(resp.headers, resp.text)
            if wait is not None:
                logger.info("API-key validation 429 for key_fingerprint={}", fp)
                platform_lockouts.record(token, self._base_url, wait)
                raise PlatformLockoutValidationError(wait)
        if status == 401:
            # Defensive branch: the live platform rejects unrecognized keys with
            # 403 (see below), never 401. Classifying 401 identically means the
            # classification does not regress if the backend ever switches to
            # the conventional status.
            logger.info("API-key validation 401 for key_fingerprint={}", fp)
            raise InvalidTokenError(_INVALID_KEY_MESSAGE)
        if status == 403:
            # Cap the reflected body so an oversized or sensitive 403 payload
            # cannot bloat exception messages or crash dumps.
            detail = resp.text[:512]
            logger.info("API-key validation 403 for key_fingerprint={}", fp)
            key_refusal = _users_me_key_refusal(resp.text)
            if key_refusal is not None:
                raise key_refusal(detail)
            # Live-pinned semantics: the platform answers malformed,
            # well-formed-but-unknown, metering-format and empty keys alike with
            # a generic 403 "Forbidden" envelope. A 403 carrying none of the
            # specific reasons above is therefore an unrecognized key, not a
            # distinct authorization failure — classify it as such instead of
            # surfacing the opaque upstream body.
            raise InvalidTokenError(_INVALID_KEY_MESSAGE)
        logger.warning(
            "API-key validation unexpected status={} for key_fingerprint={}",
            status,
            fp,
        )
        raise ApiKeyValidationError(
            f"Unexpected status {status} from platform /users/me"
        )
