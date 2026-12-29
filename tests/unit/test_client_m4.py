"""Unit tests for Revenium API client — M4 coverage pass.

Targets the many missed lines in client.py including:
- ConnectionPoolConfig defaults and HTTP/2 auto-detection
- get_shared_http_client / close_shared_http_client
- ReveniumClient property access and auth lazy loading
- _request success, empty response, JSON errors, and every error branch
- _request_with_retry with retry and no-retry paths
- _format_error_response all branches
- _should_retry all status code ranges
- All high-level API method delegates (get_, create_, update_, delete_)
- Helper methods (resolve_subscriber_email_to_id, resolve_organization_name_to_id)
- validate_api_key success and error branches
- get_slack_configurations pagination transform
- get_optimized_client / close_global_client
"""

import json

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from src.revenium_mcp_server.client import (
    AnalyticsHostMisconfiguredError,
    ConnectionPoolConfig,
    DEFAULT_APP_BASE_URL,
    ReveniumAPIError,
    ReveniumClient,
    close_global_client,
    close_shared_http_client,
    get_optimized_client,
    get_shared_http_client,
)
from src.revenium_mcp_server.auth import AuthConfig
from src.revenium_mcp_server.constants import DEFAULT_BASE_URL
from src.revenium_mcp_server.endpoint_registry import KNOWN_APP_BASE_URLS, pairing_example


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _auth(
    team_id="team_abc",
    base_url="https://api.test.revenium.ai",
    tenant_id=None,
    max_retries=0,
) -> AuthConfig:
    """Build a minimal AuthConfig for testing."""
    return AuthConfig(
        api_key="test-key-xyz",
        team_id=team_id,
        base_url=base_url,
        tenant_id=tenant_id,
        timeout=5.0,
        max_retries=max_retries,
    )


def _client(**auth_kwargs) -> ReveniumClient:
    """Create a ReveniumClient backed by a deterministic AuthConfig."""
    return ReveniumClient(auth_config=_auth(**auth_kwargs))


def _mock_httpx_response(
    status_code: int,
    json_data=None,
    text: str = "",
    content: bytes = b"",
    reason_phrase: str = "OK",
) -> MagicMock:
    """Build a mock httpx.Response."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.reason_phrase = reason_phrase
    resp.headers = {}
    resp.text = text
    resp.content = content
    if json_data is not None:
        resp.json.return_value = json_data
        resp.content = b"non-empty"
    else:
        resp.json.side_effect = Exception("no json")
    return resp


# ===========================================================================
# ConnectionPoolConfig
# ===========================================================================

class TestConnectionPoolConfigEnvVars:
    """ConnectionPoolConfig reads from environment variables."""

    def test_reads_max_keepalive_from_env(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_HTTP_MAX_KEEPALIVE", "77")
        monkeypatch.delenv("REVENIUM_HTTP_MAX_CONNECTIONS", raising=False)
        monkeypatch.delenv("REVENIUM_HTTP_KEEPALIVE_EXPIRY", raising=False)
        monkeypatch.delenv("REVENIUM_HTTP_TIMEOUT", raising=False)
        cfg = ConnectionPoolConfig()
        assert cfg.max_keepalive_connections == 77

    def test_reads_max_connections_from_env(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_HTTP_MAX_CONNECTIONS", "300")
        monkeypatch.delenv("REVENIUM_HTTP_MAX_KEEPALIVE", raising=False)
        monkeypatch.delenv("REVENIUM_HTTP_KEEPALIVE_EXPIRY", raising=False)
        monkeypatch.delenv("REVENIUM_HTTP_TIMEOUT", raising=False)
        cfg = ConnectionPoolConfig()
        assert cfg.max_connections == 300

    def test_reads_keepalive_expiry_from_env(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_HTTP_KEEPALIVE_EXPIRY", "120.0")
        monkeypatch.delenv("REVENIUM_HTTP_MAX_KEEPALIVE", raising=False)
        monkeypatch.delenv("REVENIUM_HTTP_MAX_CONNECTIONS", raising=False)
        monkeypatch.delenv("REVENIUM_HTTP_TIMEOUT", raising=False)
        cfg = ConnectionPoolConfig()
        assert cfg.keepalive_expiry == 120.0

    def test_reads_timeout_from_env(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_HTTP_TIMEOUT", "45.0")
        monkeypatch.delenv("REVENIUM_HTTP_MAX_KEEPALIVE", raising=False)
        monkeypatch.delenv("REVENIUM_HTTP_MAX_CONNECTIONS", raising=False)
        monkeypatch.delenv("REVENIUM_HTTP_KEEPALIVE_EXPIRY", raising=False)
        cfg = ConnectionPoolConfig()
        assert cfg.timeout == 45.0

    def test_explicit_values_win_over_env(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_HTTP_TIMEOUT", "999")
        cfg = ConnectionPoolConfig(max_connections=10, timeout=2.0, enable_http2=False)
        assert cfg.max_connections == 10
        assert cfg.timeout == 2.0
        assert cfg.enable_http2 is False

    def test_http2_explicit_true(self):
        cfg = ConnectionPoolConfig(enable_http2=True)
        assert cfg.enable_http2 is True

    def test_http2_explicit_false(self):
        cfg = ConnectionPoolConfig(enable_http2=False)
        assert cfg.enable_http2 is False

    def test_http2_auto_detect_sets_bool(self):
        """Auto-detection sets True when h2 is importable, False otherwise."""
        try:
            import h2  # noqa: F401
            h2_importable = True
        except ImportError:
            h2_importable = False

        cfg = ConnectionPoolConfig(enable_http2=None)
        assert cfg.enable_http2 is h2_importable

    def test_http2_auto_detect_false_when_h2_missing(self):
        """When h2 cannot be imported, enable_http2 is False."""
        import sys
        # Remove h2 from sys.modules so ImportError is triggered
        original = sys.modules.get("h2", None)
        sys.modules["h2"] = None  # type: ignore[assignment]
        try:
            cfg = ConnectionPoolConfig(enable_http2=None)
            # h2=None in sys.modules causes ImportError on `import h2`
            assert cfg.enable_http2 is False
        finally:
            if original is None:
                sys.modules.pop("h2", None)
            else:
                sys.modules["h2"] = original


# ===========================================================================
# get_shared_http_client / close_shared_http_client
# ===========================================================================

class TestSharedHttpClient:
    """get_shared_http_client returns a singleton; close_shared_http_client resets it."""

    def setup_method(self):
        get_shared_http_client.cache_clear()

    def teardown_method(self):
        get_shared_http_client.cache_clear()

    def test_get_shared_http_client_returns_async_client(self):
        client = get_shared_http_client()
        assert isinstance(client, httpx.AsyncClient)
        assert not client.is_closed

    def test_get_shared_http_client_is_singleton(self):
        c1 = get_shared_http_client()
        c2 = get_shared_http_client()
        assert c1 is c2

    @pytest.mark.asyncio
    async def test_close_shared_http_client_clears_cache(self):
        c1 = get_shared_http_client()
        await close_shared_http_client()
        # Cache should be cleared
        assert get_shared_http_client.cache_info().currsize == 0

    @pytest.mark.asyncio
    async def test_close_shared_http_client_when_empty_is_no_op(self):
        """Calling close when cache is empty does not raise."""
        get_shared_http_client.cache_clear()
        await close_shared_http_client()  # should not raise

    @pytest.mark.asyncio
    async def test_close_shared_http_client_new_client_after_close(self):
        """After closing, get_shared_http_client creates a fresh client instance."""
        c1 = get_shared_http_client()
        await close_shared_http_client()
        c2 = get_shared_http_client()
        # A new client is created after close — different object identity
        assert c2 is not c1


# ===========================================================================
# ReveniumAPIError
# ===========================================================================

class TestReveniumAPIError:
    """ReveniumAPIError stores attributes correctly."""

    def test_message_stored(self):
        err = ReveniumAPIError("oops", status_code=404, response_data={"x": 1})
        assert err.message == "oops"
        assert str(err) == "oops"

    def test_status_code_and_response_data(self):
        err = ReveniumAPIError("bad", status_code=500, response_data={"raw": "data"})
        assert err.status_code == 500
        assert err.response_data == {"raw": "data"}

    def test_defaults_are_none(self):
        err = ReveniumAPIError("fail")
        assert err.status_code is None
        assert err.response_data is None


def _platform_api_error_404(message: str, path: str) -> dict:
    return {
        "timestamp": "2026-12-01T12:00:00Z",
        "status": 404,
        "error": "Not Found",
        "message": message,
        "path": path,
        "details": {"error": message},
    }


class TestAnswersAnUnmappedRoute:
    """Only the platform's ApiError naming what is missing is its own 404 on the invoice and change-history routes.

    The platform's v2 ErrorHandler renders NotFoundException and
    NotFoundAccessDeniedException as an ApiError with a message. On a release
    without the route (v2.28.0 for unpaid totals by organization) no handler
    maps the path: the NoHandlerFoundException reaches no controller advice,
    since every one that handles it is scoped to controller packages, and
    Spring Boot's default error body answers with no message. A problem body
    is what that 404 would become if problem details were switched on.
    """

    SPRING_BOOT_DEFAULT_404 = {
        "timestamp": "2026-12-01T12:00:00.000+00:00",
        "status": 404,
        "error": "Not Found",
        "path": "/profitstream/v2/api/invoices/unpaid-totals/organizations",
    }

    def test_spring_boots_default_404_for_a_path_no_controller_maps_is_an_unmapped_route(self):
        err = ReveniumAPIError(
            "HTTP 404", status_code=404, response_data={"error_data": self.SPRING_BOOT_DEFAULT_404}
        )
        assert err.answers_an_unmapped_route

    @pytest.mark.parametrize(
        "body",
        [
            _platform_api_error_404(
                "No Organization found with id: jR2kmLs",
                "/profitstream/v2/api/invoices/unpaid-totals/organizations",
            ),
            _platform_api_error_404(
                "Cost control not found for id: cc_gone", "/profitstream/v2/api/ai/cost-controls/cc_gone/changes"
            ),
            _platform_api_error_404("Team not found for id: jR2kmLs", "/profitstream/v2/api/ai/control-changes"),
        ],
        ids=["invoice-team", "budget-history", "team-change-log"],
    )
    def test_the_platforms_api_error_naming_what_is_missing_is_its_own_not_found(self, body):
        err = ReveniumAPIError("HTTP 404", status_code=404, response_data={"error_data": body})
        assert not err.answers_an_unmapped_route

    @pytest.mark.parametrize(
        "problem",
        [
            {
                "type": "about:blank",
                "title": "Not Found",
                "status": 404,
                "detail": "No endpoint GET /profitstream/v2/api/invoices/unpaid-totals/organizations.",
                "instance": "/profitstream/v2/api/invoices/unpaid-totals/organizations",
            },
            {"type": "about:blank", "title": "Not Found", "status": 404},
        ],
        ids=["with-detail", "title-only"],
    )
    def test_a_problem_details_404_is_never_the_platforms_own_not_found_on_these_routes(self, problem):
        err = _client()._problem_details_error(404, problem, False)
        assert err.answers_an_unmapped_route

    def test_another_status_is_never_an_unmapped_route(self):
        err = ReveniumAPIError(
            "HTTP 400", status_code=400, response_data={"error_data": self.SPRING_BOOT_DEFAULT_404}
        )
        assert not err.answers_an_unmapped_route


# ===========================================================================
# ReveniumClient property access
# ===========================================================================

class TestReveniumClientProperties:
    """Property access delegates to AuthConfig."""

    def test_api_key_property(self):
        c = _client()
        assert c.api_key == "test-key-xyz"

    def test_base_url_property(self):
        c = _client(base_url="https://custom.api.example.com")
        assert c.base_url == "https://custom.api.example.com"

    def test_team_id_property(self):
        c = _client(team_id="my_team")
        assert c.team_id == "my_team"

    def test_tenant_id_property_when_set(self):
        c = _client(tenant_id="tenant_xyz")
        assert c.tenant_id == "tenant_xyz"

    def test_tenant_id_property_when_none(self):
        c = _client()
        assert c.tenant_id is None

    def test_timeout_property(self):
        c = _client()
        assert c.timeout == 5.0


# ===========================================================================
# ReveniumClient lazy auth loading
# ===========================================================================

class TestLazyAuthLoading:
    """Delayed auth config loading from environment."""

    def test_auth_config_loaded_lazily_on_first_access(self, mock_env_vars):
        """Client created without auth_config resolves api_key correctly on first access."""
        client = ReveniumClient()
        # Observable behavior: property access should return the env value without raising
        key = client.api_key
        assert key == "test_api_key_12345"
        # Second access returns the same value (loaded once and cached)
        assert client.api_key == key

    def test_lazy_load_raises_value_error_when_env_missing(self, monkeypatch):
        """If env vars are missing, accessing auth_config raises an auth-shape error.

        BACK-1270 #9: client.auth_config now wraps the underlying
        AuthenticationError in a 401-equivalent ToolError envelope (an
        UnauthorizedToolError that subclasses both ToolError and
        AuthenticationError). The wrapper preserves the AuthenticationError
        type so existing ``except AuthenticationError`` paths in tool
        handlers continue to escape, while user-facing message no longer
        leaks the env-var name.
        """
        from src.revenium_mcp_server.auth import AuthenticationError, ConfigManager
        from src.revenium_mcp_server.common.error_handling import (
            ErrorCodes,
            ToolError,
        )
        ConfigManager().clear_cache()

        monkeypatch.delenv("REVENIUM_API_KEY", raising=False)
        monkeypatch.delenv("REVENIUM_TEAM_ID", raising=False)

        client = ReveniumClient()
        with pytest.raises(AuthenticationError) as exc_info:
            _ = client.auth_config

        raised = exc_info.value
        # Must also be a ToolError so dispatch surfaces auth-shape envelope.
        assert isinstance(raised, ToolError)
        assert raised.error_code == ErrorCodes.UNAUTHORIZED
        # Must NOT leak the raw env-var name to users.
        assert "REVENIUM_API_KEY environment variable" not in raised.message
        # Must keep the original AuthenticationError as the cause for logs.
        assert isinstance(raised.__cause__, AuthenticationError)


# ===========================================================================
# ReveniumClient context manager
# ===========================================================================

class TestContextManager:

    @pytest.mark.asyncio
    async def test_aenter_returns_self(self):
        c = _client()
        result = await c.__aenter__()
        assert result is c

    @pytest.mark.asyncio
    async def test_aexit_completes_without_raising(self):
        """Using the client as an async context manager completes cleanly."""
        c = _client()
        async with c:
            pass  # No exception should propagate out of the context manager

    @pytest.mark.asyncio
    async def test_close_does_not_raise(self):
        """close() on shared client should not raise."""
        c = _client()
        await c.close()  # should be a no-op


# ===========================================================================
# _format_error_response
# ===========================================================================

class TestFormatErrorResponse:
    """All branches of _format_error_response."""

    def setup_method(self):
        self.client = _client()

    def test_non_dict_returns_str(self):
        result = self.client._format_error_response(["some", "list"])
        assert result == "['some', 'list']"

    def test_message_only(self):
        result = self.client._format_error_response({"message": "Something went wrong"})
        assert result == "Something went wrong"

    def test_message_with_details_list(self):
        result = self.client._format_error_response({
            "message": "Validation failed",
            "details": ["field required", "bad format"],
        })
        assert "Validation failed" in result
        assert "field required" in result

    def test_message_with_details_non_list(self):
        result = self.client._format_error_response({
            "message": "Error",
            "details": "extra info",
        })
        assert "Error" in result
        assert "extra info" in result

    def test_error_key_dict(self):
        result = self.client._format_error_response({
            "error": {"message": "inner message", "code": 123}
        })
        assert result == "inner message"

    def test_error_key_dict_no_message_key(self):
        result = self.client._format_error_response({"error": {"code": 123}})
        # Falls back to str() of the inner dict
        assert "code" in result

    def test_error_key_string(self):
        result = self.client._format_error_response({"error": "plain error"})
        assert result == "plain error"

    def test_errors_list_with_dicts(self):
        result = self.client._format_error_response({
            "errors": [
                {"field": "name", "message": "required"},
                {"field": "email", "message": "invalid"},
            ]
        })
        assert "name: required" in result
        assert "email: invalid" in result

    def test_errors_list_with_strings(self):
        result = self.client._format_error_response({
            "errors": ["missing field", "bad value"]
        })
        assert "missing field" in result
        assert "bad value" in result

    def test_errors_list_dict_missing_field_key(self):
        result = self.client._format_error_response({
            "errors": [{"message": "some error"}]
        })
        assert "unknown: some error" in result

    def test_fallback_to_str(self):
        result = self.client._format_error_response({"totally": "unknown"})
        assert "totally" in result


# ===========================================================================
# _should_retry
# ===========================================================================

class TestShouldRetry:

    def setup_method(self):
        self.client = _client()

    def test_retry_on_500(self):
        assert self.client._should_retry(500) is True

    def test_retry_on_503(self):
        assert self.client._should_retry(503) is True

    def test_no_retry_on_429(self):
        assert self.client._should_retry(429) is False

    def test_retry_on_408(self):
        assert self.client._should_retry(408) is True

    def test_no_retry_on_400(self):
        assert self.client._should_retry(400) is False

    def test_no_retry_on_401(self):
        assert self.client._should_retry(401) is False

    def test_no_retry_on_404(self):
        assert self.client._should_retry(404) is False

    def test_no_retry_on_422(self):
        assert self.client._should_retry(422) is False


# ===========================================================================
# _request — success and error paths via httpx mock
# ===========================================================================

class TestRequest:

    def setup_method(self):
        self.client = _client()

    def _patch_httpx(self, response: MagicMock):
        return patch.object(self.client.client, "request", new_callable=AsyncMock, return_value=response)

    @pytest.mark.asyncio
    async def test_successful_get_returns_json(self):
        resp = _mock_httpx_response(200, json_data={"id": "abc"}, content=b'{"id":"abc"}')
        with self._patch_httpx(resp):
            result = await self.client._request("GET", "/some/endpoint")
        assert result == {"id": "abc"}

    @pytest.mark.asyncio
    async def test_empty_response_returns_empty_dict(self):
        resp = _mock_httpx_response(200, content=b"")
        resp.content = b""
        with self._patch_httpx(resp):
            result = await self.client._request("GET", "/some/endpoint")
        assert result == {}

    @pytest.mark.asyncio
    async def test_400_with_json_error_raises_api_error(self):
        resp = _mock_httpx_response(
            400,
            json_data={"message": "bad request"},
            content=b'{"message":"bad request"}',
            reason_phrase="Bad Request",
        )
        resp.json.return_value = {"message": "bad request"}
        resp.text = '{"message":"bad request"}'
        with self._patch_httpx(resp):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request("POST", "/endpoint")
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_400_with_invalid_json_fallback_to_text(self):
        resp = MagicMock()
        resp.status_code = 400
        resp.reason_phrase = "Bad Request"
        resp.headers = {}
        resp.text = "bad request plain text"
        resp.content = b"bad request plain text"
        resp.json.side_effect = Exception("not json")
        with self._patch_httpx(resp):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request("GET", "/endpoint")
        assert exc_info.value.status_code == 400

    @pytest.mark.parametrize(
        "save",
        [
            pytest.param(lambda client, data: client.create_product(data), id="create"),
            pytest.param(lambda client, data: client.update_product("abc", data), id="update"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_refused_product_save_names_the_field(self, save):
        body = {
            "timestamp": "2026-12-25T00:00:00Z",
            "status": 400,
            "error": "Bad Request",
            "message": "Validation failed for one or more fields",
            "path": "/profitstream/v2/api/products",
            "details": {"name": "must be at most 255 characters"},
        }
        resp = _mock_httpx_response(
            400, json_data=body, text=json.dumps(body), reason_phrase="Bad Request"
        )

        with (
            patch("src.revenium_mcp_server.client.get_config_value", return_value=None),
            self._patch_httpx(resp),
            pytest.raises(ReveniumAPIError) as refused,
        ):
            await save(self.client, {"name": "n" * 256})

        assert refused.value.message == (
            "HTTP 400: Validation failed for one or more fields"
            " - name: must be at most 255 characters"
        )

    @pytest.mark.asyncio
    async def test_json_error_message_raises_enhanced_error(self):
        """Responses containing 'json' in error text trigger the JSON-enhanced error message."""
        resp = MagicMock()
        resp.status_code = 400
        resp.reason_phrase = "Bad Request"
        resp.headers = {}
        resp.text = "invalid json format for this field"
        resp.content = b"invalid json format"
        resp.json.return_value = {"message": "invalid json format for this field"}
        with self._patch_httpx(resp):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request("POST", "/endpoint")
        # The enhanced message specifically contains this diagnostic header
        assert "API Request Failed - Request Data Refused" in exc_info.value.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "endpoint",
        [
            "/profitstream/v2/api/sources/metrics/ai/elements/el_1",
            "/profitstream/v2/api/sources/ai/anomaly",
            "/endpoint",
        ],
        ids=["usage_meter", "alert", "other"],
    )
    async def test_a_refused_request_does_not_send_the_caller_to_logs_it_cannot_read(
        self, endpoint
    ):
        """BACK-7691: a hosted caller was told to "Review the debug logs" it has no access to."""
        resp = MagicMock()
        resp.status_code = 400
        resp.reason_phrase = "Bad Request"
        resp.headers = {}
        resp.text = "JSON parse error: Value 'BOGUS' is not valid. Allowed values: [STRING, NUMBER]"
        resp.content = resp.text.encode()
        resp.json.return_value = {"message": resp.text}
        with self._patch_httpx(resp):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request("PUT", endpoint)

        assert "Request Data Refused" in exc_info.value.message
        assert "logs" not in exc_info.value.message.lower()

    @pytest.mark.asyncio
    async def test_hashed_id_error_raises_enhanced_error(self):
        """Responses containing 'failed to decode hashed id' use the correct resource label."""
        resp = MagicMock()
        resp.status_code = 400
        resp.reason_phrase = "Bad Request"
        resp.headers = {}
        resp.text = "failed to decode hashed id: XYZ"
        resp.content = b"failed to decode hashed id: XYZ"
        resp.json.return_value = {"message": "failed to decode hashed id: XYZ"}

        # Anomaly endpoint should say "Invalid Anomaly ID"
        with self._patch_httpx(resp):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request("PUT", "/profitstream/v2/api/sources/ai/anomaly")
        assert "Invalid Anomaly ID" in exc_info.value.message

        # Product endpoint should say "Invalid Product ID"
        with self._patch_httpx(resp):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request("GET", "/profitstream/v2/api/products/abc")
        assert "Invalid Product ID" in exc_info.value.message

        # Unknown endpoint should say "Invalid Resource ID"
        with self._patch_httpx(resp):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request("PUT", "/unknown")
        assert "Invalid Resource ID" in exc_info.value.message

    @pytest.mark.asyncio
    async def test_dev_alert_decode_body_reads_as_invalid_alert_id(self):
        """The exact body dev answers for a malformed alert history id keeps
        reaching the hashed-id branch, never the JSON-format heuristic above it."""
        body = {
            "timestamp": "2026-10-17T20:43:44.562834994Z",
            "status": 400,
            "error": "Bad Request",
            "message": "Failed to decode hashed Id: [NONEXISTENT_12345]",
            "path": "/profitstream/v2/api/sources/ai/alert/NONEXISTENT_12345",
            "details": {"Decoding error": "Failed to decode hashed Id: [NONEXISTENT_12345]"},
        }
        raw = json.dumps(body, separators=(",", ":"))
        resp = _mock_httpx_response(400, json_data=body, reason_phrase="Bad Request")
        resp.text = raw
        resp.content = raw.encode()

        with self._patch_httpx(resp):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request(
                    "GET", "/profitstream/v2/api/sources/ai/alert/NONEXISTENT_12345"
                )

        assert exc_info.value.status_code == 400
        assert exc_info.value.message.startswith("Invalid Alert ID")
        assert "JSON Format Issue" not in exc_info.value.message

    @pytest.mark.parametrize(
        "endpoint, expected_label",
        [
            ("/profitstream/v2/api/products/abc", "Product"),
            ("/profitstream/v2/api/sources/123", "Source"),
            ("/profitstream/v2/api/subscriptions/abc", "Subscription"),
            ("/profitstream/v2/api/users/abc", "User"),
            ("/profitstream/v2/api/subscribers/abc", "Subscriber"),
            ("/profitstream/v2/api/subscribers/abc/credentials/xyz", "Credential"),
            ("/profitstream/v2/api/organizations/abc", "Organization"),
            ("/profitstream/v2/api/teams/abc", "Team"),
            ("/profitstream/v2/api/tools/abc", "Tool"),
            ("/profitstream/v2/api/sources/ai/anomaly/abc", "Anomaly"),
            ("/profitstream/v2/api/sources/ai/anomalies", "Anomaly"),
            ("/profitstream/v2/api/sources/ai/alert/abc", "Alert"),
            ("/profitstream/v2/api/sources/ai/alerts", "Alert"),
            ("/profitstream/v2/api/metering-element-definitions/abc", "Metering Element"),
            ("/profitstream/v2/api/metering/abc", "Metering"),
            ("/profitstream/v2/api/configurations/abc", "Configuration"),
            ("/profitstream/v2/api/slack/abc", "Slack Configuration"),
            ("/unknown/path", "Resource"),
        ],
    )
    def test_resource_label_from_endpoint(self, endpoint, expected_label):
        """_resource_label_from_endpoint returns the correct singular label for every mapped segment."""
        singular, _plural = ReveniumClient._resource_label_from_endpoint(endpoint)
        assert singular == expected_label

    @pytest.mark.asyncio
    async def test_httpx_request_error_raises_api_error(self):
        with patch.object(
            self.client.client,
            "request",
            new_callable=AsyncMock,
            side_effect=httpx.RequestError("connection refused"),
        ):
            with pytest.raises(ReveniumAPIError, match="Request failed"):
                await self.client._request("GET", "/endpoint")

    @pytest.mark.asyncio
    async def test_unexpected_exception_raises_api_error(self):
        with patch.object(
            self.client.client,
            "request",
            new_callable=AsyncMock,
            side_effect=RuntimeError("boom"),
        ):
            with pytest.raises(ReveniumAPIError, match="Unexpected error"):
                await self.client._request("GET", "/endpoint")

    @pytest.mark.asyncio
    async def test_alert_tools_error_is_reraised(self):
        from src.revenium_mcp_server.exceptions import AlertToolsError

        with patch.object(
            self.client.client,
            "request",
            new_callable=AsyncMock,
            side_effect=AlertToolsError("alert error", error_code="ALERT_001"),
        ):
            with pytest.raises(AlertToolsError):
                await self.client._request("GET", "/endpoint")

    @pytest.mark.asyncio
    async def test_api_error_reraised_as_is(self):
        original = ReveniumAPIError("orig", status_code=422)
        with patch.object(
            self.client.client,
            "request",
            new_callable=AsyncMock,
            side_effect=original,
        ):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request("POST", "/endpoint")
        assert exc_info.value is original

    @pytest.mark.parametrize(
        "error_text, status_code, reason",
        [
            ("Forbidden", 403, "Forbidden"),
            ("invalid json format for this field", 400, "Bad Request"),
            ("failed to decode hashed id: XYZ", 400, "Bad Request"),
        ],
        ids=["else_branch", "json_format_branch", "hashed_id_branch"],
    )
    @pytest.mark.asyncio
    async def test_error_response_does_not_leak_raw_debug_to_caller(
        self, error_text, status_code, reason
    ):
        """Every error-construction branch must strip raw_response_debug from response_data."""
        body = {"timestamp": 123, "status": status_code, "error": reason, "path": "/x"}
        resp = _mock_httpx_response(
            status_code,
            json_data=body,
            content=f'{{"message":"{error_text}"}}'.encode(),
            reason_phrase=reason,
        )
        resp.text = error_text
        resp.json.return_value = {"message": error_text, **body}
        resp.headers = {
            "x-revenium-backend": "api",
            "x-amzn-requestid": "abc-123",
            "x-amz-apigw-id": "xyz==",
        }
        with self._patch_httpx(resp):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request(
                    "GET",
                    "/profitstream/v2/api/sources/ai/models",
                    params={"teamId": "secret-team"},
                )
        err = exc_info.value
        assert err.status_code == status_code
        assert "raw_response_debug" not in (err.response_data or {})
        assert err.response_data["error_data"]["status"] == status_code
        rendered = repr(err.response_data)
        assert "secret-team" not in rendered
        assert "x-revenium-backend" not in rendered
        assert "x-amzn-requestid" not in rendered
        assert "python-httpx" not in rendered

    @pytest.mark.asyncio
    async def test_bearer_default_host_branch_does_not_leak_raw_debug(self, monkeypatch):
        """The bearer-host fallback path also strips raw_response_debug."""
        from src.revenium_mcp_server import client as client_mod

        monkeypatch.delenv("REVENIUM_APP_BASE_URL", raising=False)
        bearer_client = _client(team_id="secret-team", base_url=client_mod.DEFAULT_APP_BASE_URL)
        resp = _mock_httpx_response(
            403,
            json_data={"timestamp": 1, "status": 403, "error": "Forbidden", "path": "/x"},
            content=b'{"status":403}',
            reason_phrase="Forbidden",
        )
        resp.text = "Invalid or inactive API key"
        resp.json.return_value = {"message": "Invalid or inactive API key"}
        resp.headers = {"x-revenium-backend": "api", "x-amzn-requestid": "id-1"}

        with patch.object(
            bearer_client.client, "request", new_callable=AsyncMock, return_value=resp
        ):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await bearer_client._request("GET", "/api/v2/analytics/cost-by-model")

        err = exc_info.value
        assert "raw_response_debug" not in (err.response_data or {})
        rendered = repr(err.response_data)
        assert "secret-team" not in rendered
        assert "x-revenium-backend" not in rendered
        assert "x-amzn-requestid" not in rendered


# ===========================================================================
# Structured logging — BACK-1088
# ===========================================================================

class TestRequestStructuredLogging:
    """Request/response/error log calls in _request must use structured fields,
    not f-string or positional-format interpolation. This is a prerequisite for
    BACK-1086 Phase 6 endpoint-mirror audit which parses outgoing URLs from
    MCP server log output.
    """

    def setup_method(self):
        self.client = _client()

    def _patch_httpx(self, response: MagicMock):
        return patch.object(
            self.client.client, "request", new_callable=AsyncMock, return_value=response
        )

    @pytest.mark.asyncio
    async def test_successful_request_logs_structured_fields(self):
        """The outgoing-request info log must carry method, url, endpoint, and
        operation_id as structured fields — not baked into an f-string message."""
        resp = _mock_httpx_response(200, json_data={"ok": True}, content=b'{"ok":true}')
        with patch("src.revenium_mcp_server.client.logger") as mock_logger:
            with self._patch_httpx(resp):
                await self.client._request("GET", "/some/endpoint")

        # Find the "Making API request" info call
        request_calls = [
            c for c in mock_logger.info.call_args_list
            if c.args and c.args[0] == "Making API request"
        ]
        assert len(request_calls) == 1, (
            f"Expected exactly one 'Making API request' log; got {mock_logger.info.call_args_list}"
        )
        call = request_calls[0]
        # Message must be a plain string (no interpolation)
        assert call.args == ("Making API request",)
        # Structured fields must be kwargs, not embedded in the message
        assert call.kwargs["method"] == "GET"
        assert "/some/endpoint" in call.kwargs["url"]
        assert call.kwargs["endpoint"] == "/some/endpoint"
        assert "operation_id" in call.kwargs

    @pytest.mark.asyncio
    async def test_response_debug_log_carries_status_code_field(self):
        """The response debug log must carry status_code as a structured field."""
        resp = _mock_httpx_response(200, json_data={"ok": True}, content=b'{"ok":true}')
        with patch("src.revenium_mcp_server.client.logger") as mock_logger:
            with self._patch_httpx(resp):
                await self.client._request("GET", "/ep")

        debug_calls = [
            c for c in mock_logger.debug.call_args_list
            if c.args and c.args[0] == "Received API response"
        ]
        assert len(debug_calls) == 1
        call = debug_calls[0]
        assert call.args == ("Received API response",)
        assert call.kwargs["status_code"] == 200
        assert call.kwargs["method"] == "GET"
        assert "url" in call.kwargs
        assert "operation_id" in call.kwargs

    @pytest.mark.asyncio
    async def test_httpx_request_error_logs_structured_fields(self):
        """The httpx.RequestError branch must log structured fields, not use
        positional-format interpolation."""
        with patch("src.revenium_mcp_server.client.logger") as mock_logger:
            with patch.object(
                self.client.client,
                "request",
                new_callable=AsyncMock,
                side_effect=httpx.RequestError("connection refused"),
            ):
                with pytest.raises(ReveniumAPIError):
                    await self.client._request("GET", "/ep")

        error_calls = [
            c for c in mock_logger.error.call_args_list
            if c.args and c.args[0] == "Request error"
        ]
        assert len(error_calls) == 1
        call = error_calls[0]
        # Message must be a plain string — no "{}" placeholders, no positional args
        assert call.args == ("Request error",)
        assert call.kwargs["method"] == "GET"
        assert "url" in call.kwargs
        assert call.kwargs["error"] == "connection refused"
        assert "operation_id" in call.kwargs

    @pytest.mark.asyncio
    async def test_api_error_log_has_no_interpolation_placeholders(self):
        """The API-error branch must log structured fields (method, url,
        status_code, error_text) — the message must not contain "{}" format
        placeholders that were used in the old positional-format style."""
        resp = _mock_httpx_response(
            500,
            json_data={"message": "server exploded"},
            content=b'{"message":"server exploded"}',
            reason_phrase="Server Error",
        )
        resp.text = '{"message":"server exploded"}'
        with patch("src.revenium_mcp_server.client.logger") as mock_logger:
            with self._patch_httpx(resp):
                with pytest.raises(ReveniumAPIError):
                    await self.client._request("POST", "/ep")

        error_calls = [
            c for c in mock_logger.error.call_args_list
            if c.args and c.args[0] == "API error response"
        ]
        assert len(error_calls) == 1
        call = error_calls[0]
        assert call.args == ("API error response",)
        assert "{}" not in call.args[0]
        assert call.kwargs["method"] == "POST"
        assert call.kwargs["status_code"] == 500
        assert "url" in call.kwargs
        assert "error_text" in call.kwargs
        assert "operation_id" in call.kwargs


# ===========================================================================
# _request_with_retry
# ===========================================================================

class TestRequestWithRetry:

    @pytest.mark.asyncio
    async def test_success_on_first_attempt(self):
        client = _client(max_retries=2)
        client._request = AsyncMock(return_value={"ok": True})
        result = await client._request_with_retry("GET", "/ep")
        assert result == {"ok": True}
        client._request.assert_called_once()

    @pytest.mark.asyncio
    async def test_non_retryable_error_raises_immediately(self):
        """A 404 should not be retried — raises on first failure."""
        client = _client(max_retries=3)
        client._request = AsyncMock(
            side_effect=ReveniumAPIError("not found", status_code=404)
        )
        with pytest.raises(ReveniumAPIError, match="not found"):
            await client._request_with_retry("GET", "/ep")
        client._request.assert_called_once()

    @pytest.mark.asyncio
    async def test_retryable_error_retries_and_eventually_succeeds(self):
        """A 500 should be retried; succeeds on second attempt."""
        client = _client(max_retries=2)
        call_count = 0

        async def _request_stub(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise ReveniumAPIError("server error", status_code=500)
            return {"recovered": True}

        client._request = _request_stub
        with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
            result = await client._request_with_retry("GET", "/ep")
        assert result == {"recovered": True}
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_retryable_error_exhausts_retries_raises_last_error(self):
        """If all retries fail, the last ReveniumAPIError is raised."""
        client = _client(max_retries=1)
        client._request = AsyncMock(
            side_effect=ReveniumAPIError("server error", status_code=500)
        )
        with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(ReveniumAPIError, match="server error"):
                await client._request_with_retry("GET", "/ep")
        assert client._request.call_count == 2  # initial + 1 retry

    @pytest.mark.asyncio
    async def test_non_api_exception_wrapped_in_api_error(self):
        """Non-ReveniumAPIError exceptions are wrapped."""
        client = _client(max_retries=1)
        client._request = AsyncMock(side_effect=ValueError("unexpected"))
        with pytest.raises(ReveniumAPIError, match="Unexpected error"):
            await client._request_with_retry("GET", "/ep")

    @pytest.mark.asyncio
    async def test_max_retries_override(self):
        """Explicit max_retries overrides auth_config.max_retries."""
        client = _client(max_retries=5)
        client._request = AsyncMock(return_value={"done": True})
        result = await client._request_with_retry("GET", "/ep", max_retries=0)
        assert result == {"done": True}
        client._request.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_read_answered_with_a_server_error_is_sent_twice(self):
        """BACK-4717: a GET meeting a 5xx is retried once, after one second."""
        client = _client(max_retries=3)
        client._request = AsyncMock(
            side_effect=ReveniumAPIError("unavailable", status_code=503)
        )
        sleep = AsyncMock()
        with patch("src.revenium_mcp_server.client.asyncio.sleep", sleep):
            with pytest.raises(ReveniumAPIError, match="unavailable"):
                await client._request_with_retry("GET", "/ep")
        assert client._request.call_count == 2
        sleep.assert_awaited_once_with(1)

    @pytest.mark.asyncio
    async def test_a_read_with_retries_off_is_sent_once(self):
        client = _client(max_retries=0)
        client._request = AsyncMock(
            side_effect=ReveniumAPIError("unavailable", status_code=503)
        )
        with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(ReveniumAPIError):
                await client._request_with_retry("GET", "/ep")
        assert client._request.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("configured", [0, 1, 3])
    async def test_a_keyed_write_keeps_the_configured_retries(self, configured):
        """A write the platform can dedupe on its Idempotency-Key may be resent."""
        client = _client(max_retries=configured)
        client._request = AsyncMock(
            side_effect=ReveniumAPIError("unavailable", status_code=503)
        )
        with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(ReveniumAPIError):
                await client._request_with_retry(
                    "POST", "/ep", extra_headers={"Idempotency-Key": "k-1"}
                )
        assert client._request.call_count == configured + 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
    @pytest.mark.parametrize("status_code", [408, 500, 503])
    async def test_a_write_without_a_key_is_sent_once(self, method, status_code):
        """BACK-4841: a write the platform may have committed is never resent."""
        client = _client(max_retries=3)
        client._request = AsyncMock(
            side_effect=ReveniumAPIError("unavailable", status_code=status_code)
        )
        sleep = AsyncMock()
        with patch("src.revenium_mcp_server.client.asyncio.sleep", sleep):
            with pytest.raises(ReveniumAPIError, match="unavailable"):
                await client._request_with_retry(method, "/ep")
        client._request.assert_called_once()
        sleep.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_post_through_the_public_method_is_sent_once(self):
        """BACK-4841: the transport sees one request for a failed unkeyed POST."""
        client = _client(max_retries=3)
        failed = _http_response(503, text="Service Unavailable")
        with patch.object(
            client.client, "request", new_callable=AsyncMock, side_effect=[failed] * 4
        ) as request:
            with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(ReveniumAPIError):
                    await client.post("/x", data={"name": "n"})
        assert request.await_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "call",
        [
            lambda c: c.put_job_type_economics("claims", {"metrics": []}),
            lambda c: c.report_job_outcome("job-1", {"status": "SUCCESS"}),
        ],
        ids=["economics_put", "report_job_outcome"],
    )
    async def test_the_unkeyed_job_writes_that_kept_the_retry_are_sent_once(self, call):
        """BACK-4841: the economics PUT and the outcome POST carry no key, so
        they lost the transport retry the BACK-3090/3091 comments described."""
        client = _client(max_retries=3)
        failed = _http_response(503, text="Service Unavailable")
        with patch.object(
            client.client, "request", new_callable=AsyncMock, side_effect=[failed] * 4
        ) as request:
            with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(ReveniumAPIError):
                    await call(client)
        assert request.await_count == 1

    @pytest.mark.asyncio
    async def test_a_rate_limit_429_is_not_resent(self):
        """BACK-4717: a 429 is reported at once, never resent."""
        client = _client(max_retries=3)
        client._request = AsyncMock(
            side_effect=ReveniumAPIError("rate limited", status_code=429)
        )
        with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(ReveniumAPIError, match="rate limited"):
                await client._request_with_retry("POST", "/ep")
        client._request.assert_called_once()


# ===========================================================================
# Platform lockout (HTTP 429 with a stated wait)
# ===========================================================================

LOCKOUT_TEXT = (
    "Too many failed requests. Please review your integration and retry after 42 seconds."
)


def _http_response(status_code, *, text="", headers=None, json_body=None):
    request = httpx.Request("GET", "https://api.test.revenium.ai/x")
    if json_body is not None:
        return httpx.Response(status_code, json=json_body, headers=headers, request=request)
    return httpx.Response(status_code, text=text, headers=headers, request=request)


class TestPlatformLockout:
    """BACK-4717: a 429 is never resent and a stated wait holds the key."""

    def _send(self, client, *responses):
        return patch.object(
            client.client, "request", new_callable=AsyncMock, side_effect=list(responses)
        )

    @pytest.mark.asyncio
    async def test_a_lockout_answer_is_sent_once_and_names_the_wait(self, lockout_clock):
        client = _client(max_retries=3)
        sleep = AsyncMock()
        with self._send(client, *[_http_response(429, text=LOCKOUT_TEXT)] * 4) as request:
            with patch("src.revenium_mcp_server.client.asyncio.sleep", sleep):
                with pytest.raises(ReveniumAPIError) as exc:
                    await client.get("/x")
        assert request.await_count == 1
        sleep.assert_not_awaited()
        assert exc.value.status_code == 429
        assert "42 seconds" in exc.value.message

    @pytest.mark.asyncio
    async def test_a_retry_after_header_sets_the_wait(self, lockout_clock):
        client = _client(max_retries=3)
        locked = _http_response(429, text="Slow down", headers={"Retry-After": "30"})
        with self._send(client, *[locked] * 4):
            with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(ReveniumAPIError) as exc:
                    await client.get("/x")
        assert "wait 30 seconds" in exc.value.message
        assert "Slow down" in exc.value.message

    @pytest.mark.asyncio
    async def test_a_plain_rate_limit_is_not_called_failed_requests(self, lockout_clock):
        client = _client(max_retries=3)
        limited = _http_response(429, text="rate limit", headers={"Retry-After": "5"})
        with self._send(client, *[limited] * 4):
            with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(ReveniumAPIError) as exc:
                    await client.get("/x")
        assert "5 seconds" in exc.value.message
        assert "failed requests" not in exc.value.message

    @pytest.mark.asyncio
    async def test_a_call_inside_the_wait_sends_nothing_and_one_after_it_does(
        self, lockout_clock
    ):
        client = _client(max_retries=3)
        locked = _http_response(429, text=LOCKOUT_TEXT)
        ok = _http_response(200, json_body={"id": "abc"})
        with self._send(client, locked, ok) as request:
            with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(ReveniumAPIError):
                    await client.get("/x")
                assert request.await_count == 1

                lockout_clock.advance(10.4)
                with pytest.raises(ReveniumAPIError) as held:
                    await client.get("/y")
                assert request.await_count == 1
                assert held.value.status_code == 429
                assert "32 seconds" in held.value.message

                lockout_clock.advance(32)
                assert await client.get("/z") == {"id": "abc"}
        assert request.await_count == 2

    @pytest.mark.asyncio
    async def test_a_lockout_on_one_key_does_not_hold_back_another_key(self, lockout_clock):
        locked_client = _client(max_retries=3)
        other_client = ReveniumClient(
            auth_config=AuthConfig(
                api_key="another-key",
                team_id="team_abc",
                base_url="https://api.test.revenium.ai",
                timeout=5.0,
                max_retries=3,
            )
        )
        locked = _http_response(429, text=LOCKOUT_TEXT)
        ok = _http_response(200, json_body={"id": "abc"})
        with self._send(locked_client, locked, ok) as request:
            with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(ReveniumAPIError):
                    await locked_client.get("/x")
                assert request.await_count == 1
                assert await other_client.get("/x") == {"id": "abc"}
        assert request.await_count == 2

    @pytest.mark.asyncio
    async def test_a_429_without_a_stated_wait_is_reported_at_once(self, lockout_clock):
        client = _client(max_retries=3)
        sleep = AsyncMock()
        with self._send(client, *[_http_response(429, text="Too many requests")] * 4) as request:
            with patch("src.revenium_mcp_server.client.asyncio.sleep", sleep):
                with pytest.raises(ReveniumAPIError) as exc:
                    await client.get("/x")
        assert request.await_count == 1
        sleep.assert_not_awaited()
        assert exc.value.status_code == 429

    @pytest.mark.asyncio
    async def test_a_lockout_on_a_write_is_not_resent(self, lockout_clock):
        client = _client(max_retries=3)
        with self._send(client, *[_http_response(429, text=LOCKOUT_TEXT)] * 4) as request:
            with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(ReveniumAPIError) as exc:
                    await client.post("/x", data={"name": "n"})
        assert request.await_count == 1
        assert "42 seconds" in exc.value.message

    @pytest.mark.asyncio
    async def test_a_problem_json_429_keeps_its_code(self, lockout_clock):
        client = _client(max_retries=3)
        problem = _http_response(
            429,
            json_body={
                "type": "about:blank",
                "title": "Too Many Requests",
                "status": 429,
                "detail": "Rate limit reached, retry after 12 seconds",
                "code": "RATE_LIMITED",
            },
            headers={"Content-Type": "application/problem+json"},
        )
        with self._send(client, *[problem] * 4) as request:
            with patch("src.revenium_mcp_server.client.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(ReveniumAPIError) as exc:
                    await client.get(
                        "/api/v2/analytics/x", base_url=DEFAULT_APP_BASE_URL, use_bearer=True
                    )
        assert request.await_count == 1
        assert exc.value.code == "RATE_LIMITED"
        assert exc.value.response_data["code"] == "RATE_LIMITED"
        assert "12 seconds" in exc.value.message


# ===========================================================================
# Parameter helper methods
# ===========================================================================

class TestParamHelpers:

    def setup_method(self):
        self.client = _client(tenant_id="tenant_t1")

    def test_add_team_id_to_params_with_none(self):
        result = self.client._add_team_id_to_params()
        assert "teamId" in result

    def test_add_team_id_to_params_merges_existing(self):
        result = self.client._add_team_id_to_params({"page": 1})
        assert result["page"] == 1
        assert "teamId" in result

    def test_add_tenant_id_to_params_with_none(self):
        result = self.client._add_tenant_id_to_params()
        assert "tenantId" in result

    def test_add_tenant_id_to_params_merges_existing(self):
        result = self.client._add_tenant_id_to_params({"size": 20})
        assert result["size"] == 20
        assert "tenantId" in result

    def test_add_team_and_tenant_to_params(self):
        result = self.client._add_team_and_tenant_to_params()
        # get_team_and_tenant_query_params always returns both keys
        assert "teamId" in result
        assert "tenantId" in result

    def test_add_team_and_tenant_to_params_merges_existing(self):
        result = self.client._add_team_and_tenant_to_params({"extra": "val"})
        assert result["extra"] == "val"


# ===========================================================================
# _extract_embedded_data / _extract_pagination_info
# ===========================================================================

class TestExtractHelpers:

    def setup_method(self):
        self.client = _client()

    def test_extract_embedded_data_returns_list(self):
        response = {
            "_embedded": {
                "products": [{"id": "1"}, {"id": "2"}]
            }
        }
        result = self.client._extract_embedded_data(response)
        assert result == [{"id": "1"}, {"id": "2"}]

    def test_extract_embedded_data_no_embedded_key(self):
        result = self.client._extract_embedded_data({"data": []})
        assert result == []

    def test_extract_embedded_data_embedded_not_list(self):
        response = {"_embedded": {"item": {"id": "1"}}}
        result = self.client._extract_embedded_data(response)
        assert result == []

    def test_extract_pagination_info_returns_page_dict(self):
        response = {"page": {"totalElements": 50, "totalPages": 3}}
        result = self.client._extract_pagination_info(response)
        assert result["totalElements"] == 50

    def test_extract_pagination_info_missing_page_key(self):
        result = self.client._extract_pagination_info({"data": []})
        assert result == {}


# ===========================================================================
# High-level GET / POST / PUT / DELETE delegates
# ===========================================================================

class TestHttpMethodDelegates:
    """get/post/put/delete delegate to _request_with_retry (use_retry=True) or _request."""

    def setup_method(self):
        self.client = _client()

    @pytest.mark.asyncio
    async def test_get_with_retry(self):
        self.client._request_with_retry = AsyncMock(return_value={"a": 1})
        result = await self.client.get("/ep", params={"p": 1})
        self.client._request_with_retry.assert_called_once_with(
            "GET", "/ep", params={"p": 1}, base_url=None, use_bearer=False, unwrap_hal_embedded=True,
        )
        assert result == {"a": 1}

    @pytest.mark.asyncio
    async def test_get_without_retry(self):
        self.client._request = AsyncMock(return_value={"b": 2})
        result = await self.client.get("/ep", use_retry=False)
        self.client._request.assert_called_once_with(
            "GET", "/ep", params=None, base_url=None, use_bearer=False, unwrap_hal_embedded=True,
        )
        assert result == {"b": 2}

    @pytest.mark.asyncio
    async def test_post_with_retry(self):
        self.client._request_with_retry = AsyncMock(return_value={"created": True})
        result = await self.client.post("/ep", data={"x": 1})
        self.client._request_with_retry.assert_called_once_with(
            "POST", "/ep", params=None, json_data={"x": 1}, base_url=None, use_bearer=False,
            extra_headers=None, unwrap_hal_embedded=True,
        )
        assert result == {"created": True}

    @pytest.mark.asyncio
    async def test_post_without_retry(self):
        self.client._request = AsyncMock(return_value={"c": 3})
        result = await self.client.post("/ep", data={"y": 2}, use_retry=False)
        self.client._request.assert_called_once_with(
            "POST", "/ep", params=None, json_data={"y": 2}, base_url=None, use_bearer=False,
            extra_headers=None, unwrap_hal_embedded=True,
        )
        assert result == {"c": 3}

    @pytest.mark.asyncio
    async def test_put_with_retry(self):
        self.client._request_with_retry = AsyncMock(return_value={"updated": True})
        result = await self.client.put("/ep", data={"z": 3})
        self.client._request_with_retry.assert_called_once_with(
            "PUT", "/ep", params=None, json_data={"z": 3}, base_url=None, use_bearer=False
        )
        assert result == {"updated": True}

    @pytest.mark.asyncio
    async def test_put_without_retry(self):
        self.client._request = AsyncMock(return_value={"d": 4})
        result = await self.client.put("/ep", use_retry=False)
        assert result == {"d": 4}

    @pytest.mark.asyncio
    async def test_delete_with_retry(self):
        self.client._request_with_retry = AsyncMock(return_value={})
        result = await self.client.delete("/ep")
        self.client._request_with_retry.assert_called_once_with(
            "DELETE", "/ep", params=None, base_url=None, use_bearer=False
        )
        assert result == {}

    @pytest.mark.asyncio
    async def test_delete_without_retry(self):
        self.client._request = AsyncMock(return_value={})
        result = await self.client.delete("/ep", use_retry=False)
        assert result == {}


# ===========================================================================
# validate_api_key
# ===========================================================================

class TestValidateApiKey:

    def setup_method(self):
        self.client = _client()

    @pytest.mark.asyncio
    async def test_valid_key_returns_valid_true(self):
        self.client.get = AsyncMock(return_value={"models": []})
        result = await self.client.validate_api_key()
        assert result["valid"] is True
        assert result["error"] is None
        assert result["status_code"] == 200
        assert result["base_url"] == self.client.base_url

    @pytest.mark.asyncio
    async def test_401_returns_invalid_expired(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 401
        self.client.get = AsyncMock(
            side_effect=httpx.HTTPStatusError("401", request=MagicMock(), response=mock_resp)
        )
        result = await self.client.validate_api_key()
        assert result["valid"] is False
        assert "invalid or expired" in result["error"]
        assert result["status_code"] == 401

    @pytest.mark.asyncio
    async def test_403_returns_permission_error(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 403
        self.client.get = AsyncMock(
            side_effect=httpx.HTTPStatusError("403", request=MagicMock(), response=mock_resp)
        )
        result = await self.client.validate_api_key()
        assert result["valid"] is False
        assert "permission" in result["error"]

    @pytest.mark.asyncio
    async def test_500_returns_generic_status_error(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        self.client.get = AsyncMock(
            side_effect=httpx.HTTPStatusError("500", request=MagicMock(), response=mock_resp)
        )
        result = await self.client.validate_api_key()
        assert result["valid"] is False
        assert "500" in result["error"]

    @pytest.mark.asyncio
    async def test_connect_error_returns_connection_message(self):
        self.client.get = AsyncMock(
            side_effect=httpx.ConnectError("connection refused")
        )
        result = await self.client.validate_api_key()
        assert result["valid"] is False
        # Production code: f"Cannot connect to {self.base_url} - check REVENIUM_BASE_URL"
        assert "Cannot connect to" in result["error"]
        assert "REVENIUM_BASE_URL" in result["error"]
        assert result["status_code"] is None

    @pytest.mark.asyncio
    async def test_generic_exception_returns_failure(self):
        self.client.get = AsyncMock(side_effect=RuntimeError("unexpected"))
        result = await self.client.validate_api_key()
        assert result["valid"] is False
        assert "unexpected" in result["error"].lower()


# ===========================================================================
# Products API
# ===========================================================================

class TestProductsAPI:

    def setup_method(self):
        self.client = _client()
        self.client.get = AsyncMock(return_value={"content": []})
        self.client.post = AsyncMock(return_value={"id": "p1"})
        self.client.put = AsyncMock(return_value={"id": "p1"})
        self.client.delete = AsyncMock(return_value={})

    @pytest.mark.asyncio
    async def test_get_products_calls_get(self):
        await self.client.get_products(page=1, size=10)
        self.client.get.assert_called_once()
        call_args = self.client.get.call_args
        assert "/profitstream/v2/api/products" in call_args[0][0]
        assert call_args[1]["params"]["page"] == 1
        assert call_args[1]["params"]["size"] == 10

    @pytest.mark.asyncio
    async def test_get_products_includes_filters(self):
        await self.client.get_products(page=0, size=5, status="active")
        params = self.client.get.call_args[1]["params"]
        assert params["status"] == "active"

    @pytest.mark.asyncio
    async def test_get_product_by_id(self):
        self.client.get.return_value = {"id": "p1", "name": "Widget"}
        result = await self.client.get_product_by_id("p1")
        assert result["id"] == "p1"
        call_url = self.client.get.call_args[0][0]
        assert "p1" in call_url

    @pytest.mark.asyncio
    async def test_create_product_adds_team_id(self):
        with patch("src.revenium_mcp_server.client.get_config_value", return_value=None):
            result = await self.client.create_product({"name": "New Widget"})
        assert result == {"id": "p1"}
        call_data = self.client.post.call_args[1]["data"]
        assert call_data["teamId"] == "team_abc"

    @pytest.mark.asyncio
    async def test_create_product_adds_owner_id_when_config_available(self):
        with patch("src.revenium_mcp_server.client.get_config_value", return_value="owner_123"):
            result = await self.client.create_product({"name": "Widget"})
        assert result == {"id": "p1"}
        call_data = self.client.post.call_args[1]["data"]
        assert call_data.get("ownerId") == "owner_123"

    @pytest.mark.asyncio
    async def test_create_product_preserves_existing_owner_id(self):
        with patch("src.revenium_mcp_server.client.get_config_value", return_value="default_owner"):
            await self.client.create_product({"name": "Widget", "ownerId": "custom_owner"})
        call_data = self.client.post.call_args[1]["data"]
        assert call_data["ownerId"] == "custom_owner"

    @pytest.mark.asyncio
    async def test_update_product_calls_put(self):
        result = await self.client.update_product("p1", {"name": "Updated Widget"})
        assert result == {"id": "p1"}
        call_url = self.client.put.call_args[0][0]
        assert "p1" in call_url

    @pytest.mark.asyncio
    async def test_delete_product_calls_delete(self):
        await self.client.delete_product("p1")
        call_url = self.client.delete.call_args[0][0]
        assert "p1" in call_url

    @pytest.mark.asyncio
    async def test_create_product_reraises_exception(self):
        self.client.post = AsyncMock(side_effect=ReveniumAPIError("fail", status_code=500))
        with pytest.raises(ReveniumAPIError):
            with patch("src.revenium_mcp_server.client.get_config_value", return_value=None):
                await self.client.create_product({"name": "Widget"})

    @pytest.mark.asyncio
    async def test_update_product_reraises_exception(self):
        self.client.put = AsyncMock(side_effect=ReveniumAPIError("fail", status_code=500))
        with pytest.raises(ReveniumAPIError):
            await self.client.update_product("p1", {"name": "Widget"})


# ===========================================================================
# Subscriptions API
# ===========================================================================

class TestSubscriptionsAPI:

    def setup_method(self):
        self.client = _client()
        self.client.get = AsyncMock(return_value={"content": []})
        self.client.post = AsyncMock(return_value={"id": "s1"})
        self.client.put = AsyncMock(return_value={"id": "s1"})
        self.client.delete = AsyncMock(return_value={})

    @pytest.mark.asyncio
    async def test_get_subscriptions(self):
        await self.client.get_subscriptions(page=0, size=20)
        call_url = self.client.get.call_args[0][0]
        assert "subscriptions" in call_url

    @pytest.mark.asyncio
    async def test_get_subscription_by_id(self):
        await self.client.get_subscription_by_id("sub123")
        call_url = self.client.get.call_args[0][0]
        assert "sub123" in call_url

    @pytest.mark.asyncio
    async def test_create_subscription(self):
        result = await self.client.create_subscription({"productId": "p1"})
        assert result == {"id": "s1"}

    @pytest.mark.asyncio
    async def test_update_subscription(self):
        await self.client.update_subscription("sub123", {"status": "active"})
        call_url = self.client.put.call_args[0][0]
        assert "sub123" in call_url

    @pytest.mark.asyncio
    async def test_delete_subscription(self):
        await self.client.delete_subscription("sub123")
        call_url = self.client.delete.call_args[0][0]
        assert "sub123" in call_url


# ===========================================================================
# Sources API
# ===========================================================================

class TestSourcesAPI:

    def setup_method(self):
        self.client = _client()
        self.client.get = AsyncMock(return_value={"content": []})
        self.client.post = AsyncMock(return_value={"id": "src1"})
        self.client.put = AsyncMock(return_value={"id": "src1"})
        self.client.delete = AsyncMock(return_value={})

    @pytest.mark.asyncio
    async def test_get_sources(self):
        await self.client.get_sources()
        call_url = self.client.get.call_args[0][0]
        assert "sources" in call_url

    @pytest.mark.asyncio
    async def test_get_source_by_id(self):
        await self.client.get_source_by_id("src1")
        call_url = self.client.get.call_args[0][0]
        assert "src1" in call_url

    @pytest.mark.asyncio
    async def test_create_source(self):
        result = await self.client.create_source({"name": "My Source"})
        assert result == {"id": "src1"}

    @pytest.mark.asyncio
    async def test_update_source(self):
        await self.client.update_source("src1", {"name": "Updated"})
        call_url = self.client.put.call_args[0][0]
        assert "src1" in call_url

    @pytest.mark.asyncio
    async def test_delete_source(self):
        await self.client.delete_source("src1")
        call_url = self.client.delete.call_args[0][0]
        assert "src1" in call_url


# ===========================================================================
# Users API
# ===========================================================================

class TestUsersAPI:

    def setup_method(self):
        self.client = _client()
        self.client.get = AsyncMock(return_value={"content": []})
        self.client.post = AsyncMock(return_value={"id": "u1"})
        self.client.put = AsyncMock(return_value={"id": "u1"})
        self.client.delete = AsyncMock(return_value={})

    @pytest.mark.asyncio
    async def test_get_users(self):
        await self.client.get_users(page=0, size=10)
        call_url = self.client.get.call_args[0][0]
        assert "/users" in call_url

    @pytest.mark.asyncio
    async def test_get_user_by_id(self):
        await self.client.get_user_by_id("u1")
        call_url = self.client.get.call_args[0][0]
        assert "u1" in call_url

    @pytest.mark.asyncio
    async def test_get_user_by_email(self):
        await self.client.get_user_by_email("user@example.com")
        call_url = self.client.get.call_args[0][0]
        assert call_url == "/profitstream/v2/api/users/lookup-by-email"
        assert self.client.get.call_args.kwargs["params"]["email"] == "user@example.com"

    @pytest.mark.asyncio
    async def test_create_user(self):
        result = await self.client.create_user({"email": "user@example.com"})
        assert result == {"id": "u1"}

    @pytest.mark.asyncio
    async def test_update_user(self):
        await self.client.update_user("u1", {"email": "new@example.com"})
        call_url = self.client.put.call_args[0][0]
        assert "u1" in call_url

    @pytest.mark.asyncio
    async def test_delete_user(self):
        await self.client.delete_user("u1")
        call_url = self.client.delete.call_args[0][0]
        assert "u1" in call_url

    @pytest.mark.asyncio
    async def test_get_current_user(self):
        self.client.get.return_value = {"id": "current_user"}
        result = await self.client.get_current_user()
        assert result == {"id": "current_user"}
        call_url = self.client.get.call_args[0][0]
        assert "current" in call_url


# ===========================================================================
# Subscribers API
# ===========================================================================

class TestSubscribersAPI:

    def setup_method(self):
        self.client = _client()
        self.client.get = AsyncMock(return_value={"content": []})
        self.client.post = AsyncMock(return_value={"id": "sub1"})
        self.client.put = AsyncMock(return_value={"id": "sub1"})
        self.client.delete = AsyncMock(return_value={})

    @pytest.mark.asyncio
    async def test_get_subscribers(self):
        await self.client.get_subscribers()
        call_url = self.client.get.call_args[0][0]
        assert "subscribers" in call_url

    @pytest.mark.asyncio
    async def test_get_subscriber_by_id(self):
        await self.client.get_subscriber_by_id("sub1")
        call_url = self.client.get.call_args[0][0]
        assert "sub1" in call_url

    @pytest.mark.asyncio
    async def test_get_subscriber_by_email(self):
        await self.client.get_subscriber_by_email("sub@example.com")
        call_url = self.client.get.call_args[0][0]
        assert call_url == "/profitstream/v2/api/subscribers/lookup-by-email"
        assert self.client.get.call_args.kwargs["params"]["email"] == "sub@example.com"

    @pytest.mark.asyncio
    async def test_create_subscriber(self):
        result = await self.client.create_subscriber({"email": "sub@example.com"})
        assert result == {"id": "sub1"}

    @pytest.mark.asyncio
    async def test_update_subscriber(self):
        await self.client.update_subscriber("sub1", {"email": "new@example.com"})
        call_url = self.client.put.call_args[0][0]
        assert "sub1" in call_url

    @pytest.mark.asyncio
    async def test_delete_subscriber(self):
        await self.client.delete_subscriber("sub1")
        call_url = self.client.delete.call_args[0][0]
        assert "sub1" in call_url


# ===========================================================================
# Credentials API
# ===========================================================================

class TestCredentialsAPI:

    def setup_method(self):
        self.client = _client()
        self.client.get = AsyncMock(return_value={"content": []})
        self.client.post = AsyncMock(return_value={"id": "cred1"})
        self.client.put = AsyncMock(return_value={"id": "cred1"})
        self.client.delete = AsyncMock(return_value={})

    @pytest.mark.asyncio
    async def test_get_credentials(self):
        await self.client.get_credentials()
        call_url = self.client.get.call_args[0][0]
        assert "credentials" in call_url

    @pytest.mark.asyncio
    async def test_get_credential_by_id(self):
        await self.client.get_credential_by_id("cred1")
        call_url = self.client.get.call_args[0][0]
        assert "cred1" in call_url

    @pytest.mark.asyncio
    async def test_create_credential_adds_team_id(self):
        result = await self.client.create_credential({"externalId": "ext1"})
        assert result == {"id": "cred1"}
        call_data = self.client.post.call_args[1]["data"]
        assert call_data["teamId"] == "team_abc"

    @pytest.mark.asyncio
    async def test_create_credential_preserves_existing_team_id(self):
        await self.client.create_credential({"teamId": "custom_team", "externalId": "ext1"})
        call_data = self.client.post.call_args[1]["data"]
        assert call_data["teamId"] == "custom_team"

    @pytest.mark.asyncio
    async def test_update_credential_adds_team_id(self):
        await self.client.update_credential("cred1", {"externalId": "ext2"})
        call_data = self.client.put.call_args[1]["data"]
        assert call_data["teamId"] == "team_abc"

    @pytest.mark.asyncio
    async def test_update_credential_preserves_existing_team_id(self):
        await self.client.update_credential("cred1", {"teamId": "other_team"})
        call_data = self.client.put.call_args[1]["data"]
        assert call_data["teamId"] == "other_team"

    @pytest.mark.asyncio
    async def test_delete_credential(self):
        await self.client.delete_credential("cred1")
        call_url = self.client.delete.call_args[0][0]
        assert "cred1" in call_url


# ===========================================================================
# Resolver helpers
# ===========================================================================

class TestResolverHelpers:

    SUBSCRIBER_LOOKUP_PATH = "/profitstream/v2/api/subscribers/lookup-by-email"

    def setup_method(self):
        self.client = _client()

    @staticmethod
    def _organizations_page(rows, number, total_pages):
        return {
            "_embedded": {"organizations": rows},
            "page": {"number": number, "totalPages": total_pages},
        }

    @pytest.mark.asyncio
    async def test_resolve_subscriber_email_found(self):
        self.client.get = AsyncMock(return_value={"id": "s1", "email": "alice@example.com"})
        result = await self.client.resolve_subscriber_email_to_id("alice@example.com")
        assert result == "s1"

    @pytest.mark.asyncio
    async def test_resolve_subscriber_email_not_found(self):
        self.client.get = AsyncMock(
            side_effect=ReveniumAPIError("Subscriber not found", status_code=404)
        )
        result = await self.client.resolve_subscriber_email_to_id("nobody@example.com")
        assert result is None

    @pytest.mark.asyncio
    async def test_resolve_subscriber_email_asks_the_platform_lookup_by_email(self):
        self.client.get = AsyncMock(return_value={
            "id": "V8A1eQN", "subscriberId": "OTHER", "email": "Jane+Ops@Acme.com",
        })

        result = await self.client.resolve_subscriber_email_to_id("Jane+Ops@Acme.com")

        assert result == "V8A1eQN"
        assert self.client.get.call_args[0][0] == self.SUBSCRIBER_LOOKUP_PATH
        assert self.client.get.call_args.kwargs["params"]["email"] == "Jane+Ops@Acme.com"

    @pytest.mark.asyncio
    async def test_resolve_subscriber_email_404_is_not_found(self):
        self.client.get = AsyncMock(side_effect=ReveniumAPIError("missing", status_code=404))
        assert await self.client.resolve_subscriber_email_to_id("late@example.com") is None

    @pytest.mark.asyncio
    async def test_resolve_subscriber_email_server_error_is_raised_not_hidden(self):
        self.client.get = AsyncMock(side_effect=ReveniumAPIError("fail", status_code=500))
        with pytest.raises(ReveniumAPIError) as exc:
            await self.client.resolve_subscriber_email_to_id("error@example.com")
        assert exc.value.status_code == 500

    @pytest.mark.asyncio
    async def test_resolve_organization_name_found(self):
        self.client.get_organizations = AsyncMock(return_value={
            "_embedded": {
                "organizations": [
                    {"id": "o1", "name": "Acme Corp"},
                    {"id": "o2", "name": "Widgets Inc"},
                ]
            }
        })
        result = await self.client.resolve_organization_name_to_id("Acme Corp")
        assert result == "o1"

    @pytest.mark.asyncio
    async def test_resolve_organization_name_not_found(self):
        self.client.get_organizations = AsyncMock(return_value={
            "_embedded": {"organizations": [{"id": "o1", "name": "Acme Corp"}]}
        })
        result = await self.client.resolve_organization_name_to_id("Unknown Co")
        assert result is None

    @pytest.mark.asyncio
    async def test_resolve_organization_name_server_error_is_raised_not_hidden(self):
        self.client.get_organizations = AsyncMock(side_effect=ReveniumAPIError("fail", status_code=500))
        with pytest.raises(ReveniumAPIError) as exc:
            await self.client.resolve_organization_name_to_id("Boom Corp")
        assert exc.value.status_code == 500

    @pytest.mark.asyncio
    async def test_resolve_organization_name_reads_every_page(self):
        first_page = [{"id": f"n{i}", "name": f"Other Org {i}"} for i in range(98)]
        first_page += [{"id": "lower", "name": "late org"}, {"id": "ltd", "name": "Late Org Ltd"}]
        self.client.get_organizations = AsyncMock(side_effect=[
            self._organizations_page(first_page, 0, 2),
            self._organizations_page([{"id": "late1", "name": "Late Org"}], 1, 2),
        ])

        result = await self.client.resolve_organization_name_to_id("Late Org")

        assert result == "late1"
        calls = self.client.get_organizations.await_args_list
        assert [call.kwargs["page"] for call in calls] == [0, 1]
        assert all(call.kwargs["query"] == "Late Org" for call in calls)

    @pytest.mark.asyncio
    async def test_resolve_organization_name_stops_at_the_page_cap_and_says_so(self, monkeypatch):
        from src.revenium_mcp_server.client import OrganizationNameUnresolvedError

        import src.revenium_mcp_server.client as client_module

        cap = 3
        monkeypatch.setattr(client_module, "_ORGANIZATION_NAME_SCAN_MAX_PAGES", cap, raising=False)
        self.client.get_organizations = AsyncMock(side_effect=lambda **kw: self._organizations_page(
            [{"id": f"p{kw['page']}", "name": "Near Miss Org"}], kw["page"], 50,
        ))

        with pytest.raises(OrganizationNameUnresolvedError) as exc:
            await self.client.resolve_organization_name_to_id("Missing Org")

        assert f"{cap} pages" in exc.value.message
        pages_read = [call.kwargs["page"] for call in self.client.get_organizations.await_args_list]
        assert pages_read == list(range(cap))

    @pytest.mark.asyncio
    async def test_resolve_organization_name_refuses_one_match_when_pages_were_left_unread(
        self, monkeypatch
    ):
        from src.revenium_mcp_server.client import OrganizationNameUnresolvedError

        import src.revenium_mcp_server.client as client_module

        cap = 3
        monkeypatch.setattr(client_module, "_ORGANIZATION_NAME_SCAN_MAX_PAGES", cap, raising=False)
        self.client.get_organizations = AsyncMock(side_effect=lambda **kw: self._organizations_page(
            [{"id": "only", "name": "Lone Org"}] if kw["page"] == 0 else [], kw["page"], 50,
        ))

        with pytest.raises(OrganizationNameUnresolvedError) as exc:
            await self.client.resolve_organization_name_to_id("Lone Org")

        assert f"{cap} pages" in exc.value.message
        assert "organizationId" in exc.value.message
        assert self.client.get_organizations.await_count == cap

    @pytest.mark.asyncio
    async def test_resolve_organization_name_with_two_exact_matches_is_refused(self):
        from src.revenium_mcp_server.client import OrganizationNameUnresolvedError

        self.client.get_organizations = AsyncMock(side_effect=[
            self._organizations_page([{"id": "twinA", "name": "Twin Org"}], 0, 2),
            self._organizations_page([{"id": "twinB", "name": "Twin Org"}], 1, 2),
        ])

        with pytest.raises(OrganizationNameUnresolvedError) as exc:
            await self.client.resolve_organization_name_to_id("Twin Org")

        assert "twinA" in exc.value.message
        assert "twinB" in exc.value.message
        assert "organizationId" in exc.value.message
        assert exc.value.matched_ids == ["twinA", "twinB"]


# ===========================================================================
# Organizations API
# ===========================================================================

class TestOrganizationsAPI:

    def setup_method(self):
        self.client = _client(tenant_id="tenant_t1")
        self.client.get = AsyncMock(return_value={"content": []})
        self.client.post = AsyncMock(return_value={"id": "org1"})
        self.client.put = AsyncMock(return_value={"id": "org1"})
        self.client.delete = AsyncMock(return_value={})

    @pytest.mark.asyncio
    async def test_get_organizations_uses_tenant_id_param(self):
        await self.client.get_organizations()
        params = self.client.get.call_args[1]["params"]
        assert "tenantId" in params

    @pytest.mark.asyncio
    async def test_get_organization_by_id(self):
        await self.client.get_organization_by_id("org1")
        call_url = self.client.get.call_args[0][0]
        assert "org1" in call_url

    @pytest.mark.asyncio
    async def test_create_organization(self):
        result = await self.client.create_organization({"name": "New Org"})
        assert result == {"id": "org1"}

    @pytest.mark.asyncio
    async def test_update_organization(self):
        await self.client.update_organization("org1", {"name": "Updated Org"})
        call_url = self.client.put.call_args[0][0]
        assert "org1" in call_url

    @pytest.mark.asyncio
    async def test_delete_organization(self):
        await self.client.delete_organization("org1")
        call_url = self.client.delete.call_args[0][0]
        assert "org1" in call_url

    @pytest.mark.asyncio
    async def test_get_organization_tags(self):
        await self.client.get_organization_tags("org1")
        call_url = self.client.get.call_args[0][0]
        assert "org1" in call_url
        assert "tags" in call_url


# ===========================================================================
# Teams API
# ===========================================================================

class TestTeamsAPI:

    def setup_method(self):
        self.client = _client(tenant_id="tenant_t1")
        self.client.get = AsyncMock(return_value={"content": []})
        self.client.post = AsyncMock(return_value={"id": "team1"})
        self.client.put = AsyncMock(return_value={"id": "team1"})
        self.client.delete = AsyncMock(return_value={})

    @pytest.mark.asyncio
    async def test_get_teams_uses_tenant_id(self):
        await self.client.get_teams()
        params = self.client.get.call_args[1]["params"]
        assert "tenantId" in params

    @pytest.mark.asyncio
    async def test_get_team_by_id(self):
        await self.client.get_team_by_id("team1")
        call_url = self.client.get.call_args[0][0]
        assert "team1" in call_url

    @pytest.mark.asyncio
    async def test_create_team(self):
        result = await self.client.create_team({"name": "Dev Team"})
        assert result == {"id": "team1"}

    @pytest.mark.asyncio
    async def test_update_team(self):
        await self.client.update_team("team1", {"name": "Prod Team"})
        call_url = self.client.put.call_args[0][0]
        assert "team1" in call_url

    @pytest.mark.asyncio
    async def test_delete_team(self):
        await self.client.delete_team("team1")
        call_url = self.client.delete.call_args[0][0]
        assert "team1" in call_url

    @pytest.mark.asyncio
    async def test_get_team_tags(self):
        await self.client.get_team_tags("team1")
        call_url = self.client.get.call_args[0][0]
        assert "team1" in call_url
        assert "tags" in call_url


# ===========================================================================
# Anomalies API
# ===========================================================================

class TestAnomaliesAPI:

    def setup_method(self):
        self.client = _client()
        self.client.get = AsyncMock(return_value={"content": []})
        self.client.post = AsyncMock(return_value={"id": "anom1"})
        self.client.put = AsyncMock(return_value={"id": "anom1"})
        self.client.delete = AsyncMock(return_value={})

    @pytest.mark.asyncio
    async def test_get_anomalies(self):
        await self.client.get_anomalies()
        call_url = self.client.get.call_args[0][0]
        assert "anomaly" in call_url

    @pytest.mark.asyncio
    async def test_get_anomaly_by_id(self):
        await self.client.get_anomaly_by_id("anom1")
        call_url = self.client.get.call_args[0][0]
        assert "anom1" in call_url

    @pytest.mark.asyncio
    async def test_create_anomaly_adds_team_id(self):
        result = await self.client.create_anomaly({"name": "Anomaly 1"})
        assert result == {"id": "anom1"}
        call_data = self.client.post.call_args[1]["data"]
        assert call_data["teamId"] == "team_abc"

    @pytest.mark.asyncio
    async def test_create_anomaly_preserves_team_id(self):
        await self.client.create_anomaly({"teamId": "other_team", "name": "A2"})
        call_data = self.client.post.call_args[1]["data"]
        assert call_data["teamId"] == "other_team"

    @pytest.mark.asyncio
    async def test_update_anomaly(self):
        await self.client.update_anomaly("anom1", {"name": "Updated"})
        call_url = self.client.put.call_args[0][0]
        assert "anom1" in call_url

    @pytest.mark.asyncio
    async def test_delete_anomaly(self):
        await self.client.delete_anomaly("anom1")
        call_url = self.client.delete.call_args[0][0]
        assert "anom1" in call_url

    @pytest.mark.asyncio
    async def test_clear_all_anomalies(self):
        await self.client.clear_all_anomalies()
        call_url = self.client.delete.call_args[0][0]
        assert "anomaly" in call_url


# ===========================================================================
# Alerts API
# ===========================================================================

class TestAlertsAPI:

    def setup_method(self):
        self.client = _client()
        self.client.get = AsyncMock(return_value={"content": []})
        self.client.put = AsyncMock(return_value={"id": "alert1"})
        self.client.delete = AsyncMock(return_value={})

    @pytest.mark.asyncio
    async def test_get_alerts_no_date_range(self):
        await self.client.get_alerts(page=0, size=10)
        params = self.client.get.call_args[1]["params"]
        assert params["page"] == 0
        assert params["size"] == 10
        assert "start" not in params
        assert "end" not in params

    @pytest.mark.asyncio
    async def test_get_alerts_with_date_range(self):
        await self.client.get_alerts(start="2025-01-01T00:00:00Z", end="2025-01-31T23:59:59Z")
        params = self.client.get.call_args[1]["params"]
        assert params["start"] == "2025-01-01T00:00:00Z"
        assert params["end"] == "2025-01-31T23:59:59Z"

    @pytest.mark.asyncio
    async def test_get_alert_by_id(self):
        await self.client.get_alert_by_id("alert1")
        call_url = self.client.get.call_args[0][0]
        assert "alert1" in call_url

    @pytest.mark.asyncio
    async def test_update_alert(self):
        await self.client.update_alert("alert1", {"status": "resolved"})
        call_url = self.client.put.call_args[0][0]
        assert "alert1" in call_url

    @pytest.mark.asyncio
    async def test_delete_alert(self):
        await self.client.delete_alert("alert1")
        call_url = self.client.delete.call_args[0][0]
        assert "alert1" in call_url


# ===========================================================================
# AI Models API
# ===========================================================================

class TestAIModelsAPI:

    def setup_method(self):
        self.client = _client()
        self.client.get = AsyncMock(return_value={"content": []})

    @pytest.mark.asyncio
    async def test_get_ai_models(self):
        await self.client.get_ai_models(page=0, size=20)
        call_url = self.client.get.call_args[0][0]
        assert "models" in call_url

    @pytest.mark.asyncio
    async def test_search_ai_models(self):
        await self.client.search_ai_models("gpt", page=0, size=10)
        call_url = self.client.get.call_args[0][0]
        assert call_url == "/profitstream/v2/api/sources/ai/models"
        params = self.client.get.call_args[1]["params"]
        assert params["query"] == "gpt"


# ===========================================================================
# Metering Element Definitions API
# ===========================================================================

class TestMeteringElementDefinitionsAPI:

    def setup_method(self):
        self.client = _client()
        self.client.get = AsyncMock(return_value={"content": []})
        self.client.post = AsyncMock(return_value={"id": "med1"})
        self.client.put = AsyncMock(return_value={"id": "med1"})
        self.client.delete = AsyncMock(return_value={})

    @pytest.mark.asyncio
    async def test_get_metering_element_definitions(self):
        await self.client.get_metering_element_definitions()
        call_url = self.client.get.call_args[0][0]
        assert "metering-element-definitions" in call_url

    @pytest.mark.asyncio
    async def test_get_metering_element_definition_by_id(self):
        await self.client.get_metering_element_definition_by_id("med1")
        call_url = self.client.get.call_args[0][0]
        assert "med1" in call_url

    @pytest.mark.asyncio
    async def test_create_metering_element_definition_adds_team_id(self):
        result = await self.client.create_metering_element_definition({"name": "Token Count"})
        assert result == {"id": "med1"}
        call_data = self.client.post.call_args[1]["data"]
        assert call_data["teamId"] == "team_abc"

    @pytest.mark.asyncio
    async def test_create_metering_element_definition_preserves_team_id(self):
        await self.client.create_metering_element_definition({"teamId": "other", "name": "Metric"})
        call_data = self.client.post.call_args[1]["data"]
        assert call_data["teamId"] == "other"

    @pytest.mark.asyncio
    async def test_create_metering_element_definition_reraises_exception(self):
        self.client.post = AsyncMock(side_effect=ReveniumAPIError("fail", status_code=500))
        with pytest.raises(ReveniumAPIError):
            await self.client.create_metering_element_definition({"name": "Token Count"})

    @pytest.mark.asyncio
    async def test_update_metering_element_definition(self):
        result = await self.client.update_metering_element_definition("med1", {"name": "Updated"})
        assert result == {"id": "med1"}
        call_url = self.client.put.call_args[0][0]
        assert "med1" in call_url

    @pytest.mark.asyncio
    async def test_update_metering_element_definition_adds_team_id(self):
        await self.client.update_metering_element_definition("med1", {"name": "Updated"})
        call_data = self.client.put.call_args[1]["data"]
        assert call_data["teamId"] == "team_abc"

    def test_prepare_metering_element_update_body_adds_the_configured_team_when_absent(self):
        element = {"name": "Updated"}
        body = self.client.prepare_metering_element_update_body(element)
        assert body == {"name": "Updated", "teamId": "team_abc"}
        assert element == {"name": "Updated"}

    def test_prepare_metering_element_update_body_fills_the_configured_team_when_it_is_null(self):
        body = self.client.prepare_metering_element_update_body({"name": "x", "teamId": None})
        assert body == {"name": "x", "teamId": "team_abc"}

    def test_prepare_metering_element_update_body_keeps_the_team_it_is_given(self):
        element = {"name": "Updated", "teamId": "team_el"}
        body = self.client.prepare_metering_element_update_body(element)
        assert body == element
        assert body is not element

    @pytest.mark.asyncio
    async def test_update_metering_element_definition_leaves_the_callers_data_untouched(self):
        element = {"name": "Updated"}
        await self.client.update_metering_element_definition("med1", element)
        assert self.client.put.call_args[1]["data"]["teamId"] == "team_abc"
        assert element == {"name": "Updated"}

    @pytest.mark.asyncio
    async def test_update_metering_element_definition_reraises_exception(self):
        self.client.put = AsyncMock(side_effect=ReveniumAPIError("fail", status_code=500))
        with pytest.raises(ReveniumAPIError):
            await self.client.update_metering_element_definition("med1", {"name": "Updated"})

    @pytest.mark.asyncio
    async def test_delete_metering_element_definition(self):
        result = await self.client.delete_metering_element_definition("med1")
        assert result == {}
        call_url = self.client.delete.call_args[0][0]
        assert "med1" in call_url

    @pytest.mark.asyncio
    async def test_delete_metering_element_definition_reraises_exception(self):
        self.client.delete = AsyncMock(side_effect=ReveniumAPIError("fail", status_code=500))
        with pytest.raises(ReveniumAPIError):
            await self.client.delete_metering_element_definition("med1")


# ===========================================================================
# submit_ai_transaction
# ===========================================================================

class TestSubmitAITransaction:

    @pytest.mark.asyncio
    async def test_submit_ai_transaction_calls_post(self):
        client = _client()
        client.post = AsyncMock(return_value={"accepted": True})
        result = await client.submit_ai_transaction({
            "model": "gpt-4",
            "inputTokens": 100,
            "outputTokens": 50,
        })
        assert result == {"accepted": True}
        call_url = client.post.call_args[0][0]
        assert "completions" in call_url

    @pytest.mark.asyncio
    async def test_submit_ai_transaction_passes_mapped_data_to_post(self):
        """The mapped transaction data is passed as the POST body."""
        client = _client()
        client.post = AsyncMock(return_value={})
        input_data = {"inputTokens": 10, "model": "gpt-4"}
        await client.submit_ai_transaction(input_data)
        # map_transaction_fields returns a copy; verify the copy's contents are posted
        posted_data = client.post.call_args[1]["data"]
        assert posted_data["inputTokens"] == 10
        assert posted_data["model"] == "gpt-4"


# ===========================================================================
# Slack Configuration API
# ===========================================================================

class TestSlackConfigAPI:

    def setup_method(self):
        self.client = _client()

    @pytest.mark.asyncio
    async def test_get_slack_configurations_transforms_embedded_response(self):
        raw = {
            "_embedded": {
                "slackConfigurations": [{"id": "sc1"}, {"id": "sc2"}]
            },
            "page": {
                "totalElements": 2,
                "totalPages": 1,
                "number": 0,
                "size": 20,
            }
        }
        self.client.get = AsyncMock(return_value=raw)
        result = await self.client.get_slack_configurations()

        assert result["content"] == [{"id": "sc1"}, {"id": "sc2"}]
        assert result["totalElements"] == 2
        assert result["totalPages"] == 1
        assert result["numberOfElements"] == 2
        assert result["first"] is True

    @pytest.mark.asyncio
    async def test_get_slack_configurations_empty_response(self):
        self.client.get = AsyncMock(return_value={})
        result = await self.client.get_slack_configurations()
        assert result["content"] == []
        assert result["numberOfElements"] == 0

    @pytest.mark.asyncio
    async def test_get_slack_configuration_by_id(self):
        self.client.get = AsyncMock(return_value={"id": "sc1", "webhookUrl": "https://hooks.slack.com/..."})
        result = await self.client.get_slack_configuration_by_id("sc1")
        assert result["id"] == "sc1"
        call_url = self.client.get.call_args[0][0]
        assert "sc1" in call_url

    @pytest.mark.asyncio
    async def test_get_slack_configurations_last_page_detection(self):
        raw = {
            "_embedded": {"slackConfigurations": [{"id": "sc1"}]},
            "page": {"totalElements": 1, "totalPages": 1, "number": 0, "size": 20},
        }
        self.client.get = AsyncMock(return_value=raw)
        result = await self.client.get_slack_configurations()
        assert result["last"] is True


# ===========================================================================
# get_optimized_client / close_global_client
# ===========================================================================

class TestOptimizedClient:
    """Module-level singleton helpers."""

    def setup_method(self):
        import src.revenium_mcp_server.client as client_module
        client_module._global_client = None
        get_optimized_client.cache_clear()

    def teardown_method(self):
        import src.revenium_mcp_server.client as client_module
        client_module._global_client = None
        get_optimized_client.cache_clear()

    def test_get_optimized_client_returns_revenium_client(self, mock_env_vars):
        # get_optimized_client uses lru_cache which requires hashable args.
        # Call without auth_config so it loads from env (None is hashable).
        client = get_optimized_client()
        assert isinstance(client, ReveniumClient)
        assert callable(client.get)

    def test_get_optimized_client_is_singleton(self, mock_env_vars):
        c1 = get_optimized_client()
        c2 = get_optimized_client()
        assert c1 is c2

    @pytest.mark.asyncio
    async def test_close_global_client_allows_new_client_creation(self, mock_env_vars):
        """After close_global_client(), a subsequent get_optimized_client() creates a new instance."""
        c1 = get_optimized_client()
        await close_global_client()
        # Must clear lru_cache too so get_optimized_client creates a new instance
        get_optimized_client.cache_clear()
        c2 = get_optimized_client()
        # The new client is a fresh instance, not the closed one
        assert c2 is not c1

    @pytest.mark.asyncio
    async def test_close_global_client_when_none_is_no_op(self):
        import src.revenium_mcp_server.client as client_module
        client_module._global_client = None
        await close_global_client()  # Should not raise


# ===========================================================================
# _get_app_base_url — BACK-1094: REVENIUM_APP_BASE_URL resolution
# ===========================================================================

class TestGetAppBaseUrl:
    """_get_app_base_url reads REVENIUM_APP_BASE_URL with a prod default and rejects
    non-HTTPS values to prevent Bearer token leakage.
    """

    def setup_method(self):
        self.client = _client()

    def test_defaults_to_prod_when_env_unset(self, monkeypatch):
        monkeypatch.delenv("REVENIUM_APP_BASE_URL", raising=False)
        assert self.client._get_app_base_url() == DEFAULT_APP_BASE_URL

    def test_reads_env_var_override(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_APP_BASE_URL", "https://app.dev.revenium.ai")
        assert self.client._get_app_base_url() == "https://app.dev.revenium.ai"

    def test_rejects_non_https(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_APP_BASE_URL", "http://app.dev.revenium.ai")
        with pytest.raises(ValueError, match="must use HTTPS"):
            self.client._get_app_base_url()

    def test_a_non_https_host_is_its_own_configuration_error(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_APP_BASE_URL", "http://app.dev.revenium.ai")
        with pytest.raises(AnalyticsHostMisconfiguredError, match="must use HTTPS"):
            self.client._get_app_base_url()

    def test_derives_dev_analytics_host_from_base_url(self, monkeypatch):
        """A dev platform URL must pair with the dev analytics host — the
        prod default with a dev key 401s on every insights/tool-analytics
        call. The analytics host is not derivable by naming rule (prod:
        app.revenium.ai; dev: ai.dev.hcapp.io), hence the known-host map."""
        monkeypatch.delenv("REVENIUM_APP_BASE_URL", raising=False)
        monkeypatch.setenv("REVENIUM_BASE_URL", "https://api.dev.hcapp.io")
        assert self.client._get_app_base_url() == "https://ai.dev.hcapp.io"

    def test_explicit_app_base_url_beats_derivation(self, monkeypatch):
        monkeypatch.setenv("REVENIUM_APP_BASE_URL", "https://custom.example.com")
        monkeypatch.setenv("REVENIUM_BASE_URL", "https://api.dev.hcapp.io")
        assert self.client._get_app_base_url() == "https://custom.example.com"

    def test_unknown_base_url_falls_back_to_prod_default(self, monkeypatch):
        monkeypatch.delenv("REVENIUM_APP_BASE_URL", raising=False)
        monkeypatch.setenv("REVENIUM_BASE_URL", "https://api.qa.someenv.io")
        assert self.client._get_app_base_url() == DEFAULT_APP_BASE_URL

    def test_https_error_names_the_derivation_when_url_was_derived(self, monkeypatch):
        """The HTTPS rejection must name the actual source of the URL — the
        env-var wording misleads when the value came from the known-host map."""
        monkeypatch.delenv("REVENIUM_APP_BASE_URL", raising=False)
        monkeypatch.setenv("REVENIUM_BASE_URL", "https://api.dev.hcapp.io")
        with patch.object(
            type(self.client), "_KNOWN_APP_BASE_URLS", {"api.dev.hcapp.io": "http://ai.dev.hcapp.io"}
        ):
            with pytest.raises(ValueError) as exc_info:
                self.client._get_app_base_url()
        msg = str(exc_info.value)
        assert "REVENIUM_APP_BASE_URL" not in msg
        assert "known-host map" in msg or "derived" in msg


# ===========================================================================
# _request — BACK-1094: enhance Bearer 401/403/404 when app host defaulted to prod
# ===========================================================================

def _mock_get_config_value(values):
    """Return a fake get_config_value that reads per-test values from `values`.

    Mirrors the real signature `get_config_value(key, default=None)` and falls
    back to `default` for any key not in the dict. Used to make tests that
    assert on env-driven config behavior deterministic regardless of the
    developer's on-disk `.revenium_cache` state — production code reads config
    via `get_config_value`, so patching it bypasses the cache lookup.
    """
    def _fn(key, default=None):
        return values.get(key, default)
    return _fn


UNPAIRED_PLATFORM_HINT = "REVENIUM_BASE_URL points at a non-production Revenium platform"


class TestAnalyticsHostHint:
    """BACK-4717: the "set REVENIUM_APP_BASE_URL" hint on an analytics 401/403/404
    is for a non-production platform address only, and names a real pairing."""

    REFUSAL = {"code": "UNAUTHORIZED", "message": "Invalid or inactive API key"}

    PROBLEM = {
        "type": "about:blank",
        "title": "Unauthorized",
        "detail": "Invalid or inactive API key",
        "code": "UNAUTHORIZED",
    }

    async def _refusal(self, monkeypatch, platform_base_url, response):
        monkeypatch.delenv("REVENIUM_APP_BASE_URL", raising=False)
        if platform_base_url is None:
            monkeypatch.delenv("REVENIUM_BASE_URL", raising=False)
        else:
            monkeypatch.setenv("REVENIUM_BASE_URL", platform_base_url)
        client = _client()
        with patch.object(client.client, "request", new_callable=AsyncMock, return_value=response):
            with pytest.raises(ReveniumAPIError) as exc:
                await client.get(
                    "/api/v2/analytics/x", base_url=DEFAULT_APP_BASE_URL, use_bearer=True
                )
        return exc.value

    async def _refusal_message(self, monkeypatch, platform_base_url, status=401):
        refusal = await self._refusal(
            monkeypatch, platform_base_url, _http_response(status, json_body=self.REFUSAL)
        )
        return refusal.message

    UNPAIRED_PLATFORM = "https://api.staging.example.invalid"

    @staticmethod
    def _problem_response(status, body):
        return _http_response(
            status,
            json_body={**body, "status": status},
            headers={"Content-Type": "application/problem+json"},
        )

    def _problem(self, status):
        return self._problem_response(status, self.PROBLEM)

    def _codeless_problem(self, status):
        body = {key: value for key, value in self.PROBLEM.items() if key != "code"}
        return self._problem_response(status, body)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [401, 403, 404])
    async def test_a_codeless_problem_json_refusal_from_an_unpaired_host_is_marked_and_keeps_the_fix(
        self, monkeypatch, status
    ):
        refusal = await self._refusal(
            monkeypatch, self.UNPAIRED_PLATFORM, self._codeless_problem(status)
        )
        assert refusal.blames_unpaired_analytics_host
        assert refusal.status_code == status
        assert UNPAIRED_PLATFORM_HINT in refusal.message
        assert refusal.message.startswith(f"HTTP {status}: Invalid or inactive API key")
        assert refusal.response_data["detail"] == "Invalid or inactive API key"
        assert refusal.platform_message == "Invalid or inactive API key"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status, code, detail",
        [
            (401, "UNAUTHORIZED", "Invalid or inactive API key"),
            (403, "FORBIDDEN", "The credential may not make this request."),
            (401, "FORBIDDEN", "The credential may not make this request."),
            (403, "UNAUTHORIZED", "Invalid or inactive API key"),
        ],
    )
    async def test_a_generic_credential_refusal_from_an_unpaired_host_is_marked_and_keeps_the_fix(
        self, monkeypatch, status, code, detail
    ):
        body = {"type": "about:blank", "title": "Refused", "detail": detail, "code": code}
        refusal = await self._refusal(
            monkeypatch, self.UNPAIRED_PLATFORM, self._problem_response(status, body)
        )
        assert refusal.blames_unpaired_analytics_host
        assert not refusal.refuses_permission
        assert refusal.status_code == status
        assert UNPAIRED_PLATFORM_HINT in refusal.message
        assert refusal.message.startswith(f"HTTP {status}: {detail}")
        assert refusal.platform_message == detail
        assert refusal.response_data == {**body, "status": status}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status, code, detail",
        [
            (403, "AI_RECOMMENDATIONS_DISABLED", "AI recommendations is disabled."),
            (403, "TEAM_NOT_IN_MEMBERSHIP", "The requested team is not one this credential can read"),
            (404, "NOT_FOUND", "Run abc not found"),
            (404, "UNAUTHORIZED", "Invalid or inactive API key"),
        ],
    )
    async def test_a_problem_naming_its_own_code_from_an_unpaired_host_is_raised_as_the_platform_sent_it(
        self, monkeypatch, status, code, detail
    ):
        body = {"type": "about:blank", "title": "Refused", "detail": detail, "code": code}
        refusal = await self._refusal(
            monkeypatch, self.UNPAIRED_PLATFORM, self._problem_response(status, body)
        )
        assert refusal.code == code
        assert not refusal.blames_unpaired_analytics_host
        assert refusal.status_code == status
        assert refusal.message == detail
        assert refusal.platform_message == detail
        assert refusal.response_data == {**body, "status": status}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content_type", ["application/json", "application/problem+json"])
    @pytest.mark.parametrize(
        "status, code, blames_the_host",
        [
            (401, None, True),
            (403, None, True),
            (404, None, True),
            (401, "UNAUTHORIZED", True),
            (403, "FORBIDDEN", True),
            (401, "FORBIDDEN", True),
            (403, "UNAUTHORIZED", True),
            (403, "AI_RECOMMENDATIONS_DISABLED", False),
            (404, "NOT_FOUND", False),
            (404, "UNAUTHORIZED", False),
        ],
    )
    async def test_both_body_formats_follow_one_rule_for_an_unpaired_host(
        self, monkeypatch, content_type, status, code, blames_the_host
    ):
        body = {"message": "Refused", "detail": "Refused"}
        if code is not None:
            body["code"] = code
        response = _http_response(status, json_body=body, headers={"Content-Type": content_type})

        refusal = await self._refusal(monkeypatch, self.UNPAIRED_PLATFORM, response)

        assert refusal.blames_unpaired_analytics_host is blames_the_host
        assert (UNPAIRED_PLATFORM_HINT in refusal.message) is blames_the_host
        assert refusal.status_code == status

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content_type", ["application/json", "application/problem+json"])
    async def test_a_handler_code_from_an_unpaired_host_survives_in_either_body_format(
        self, monkeypatch, content_type
    ):
        detail = "AI recommendations is disabled."
        body = {"message": detail, "detail": detail, "code": "AI_RECOMMENDATIONS_DISABLED"}
        response = _http_response(403, json_body=body, headers={"Content-Type": content_type})

        refusal = await self._refusal(monkeypatch, self.UNPAIRED_PLATFORM, response)

        assert refusal.code != "UNPAIRED_ANALYTICS_HOST"
        assert not refusal.blames_unpaired_analytics_host
        assert UNPAIRED_PLATFORM_HINT not in refusal.message
        body_seen = refusal.response_data.get("error_data", refusal.response_data)
        assert body_seen["code"] == "AI_RECOMMENDATIONS_DISABLED"
        assert not refusal.refuses_permission

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content_type", ["application/json", "application/problem+json"])
    @pytest.mark.parametrize(
        "status, code, rejects_the_credential, refuses_permission",
        [
            (401, "UNAUTHORIZED", True, False),
            (403, "FORBIDDEN", False, True),
            (403, "UNAUTHORIZED", False, False),
            (403, "AI_RECOMMENDATIONS_DISABLED", False, False),
            (403, None, False, False),
        ],
    )
    async def test_only_a_401_rejects_the_credential_and_a_403_forbidden_refuses_one_request(
        self, monkeypatch, content_type, status, code, rejects_the_credential, refuses_permission
    ):
        body = {"message": "Refused", "detail": "Refused"}
        if code is not None:
            body["code"] = code
        response = _http_response(status, json_body=body, headers={"Content-Type": content_type})

        refusal = await self._refusal(monkeypatch, DEFAULT_BASE_URL, response)

        assert refusal.rejects_the_credential is rejects_the_credential
        assert refusal.refuses_permission is refuses_permission

    @pytest.mark.asyncio
    async def test_a_json_refusal_from_an_unpaired_host_keeps_the_platform_text_apart_from_the_fix(
        self, monkeypatch
    ):
        refusal = await self._refusal(
            monkeypatch, self.UNPAIRED_PLATFORM, _http_response(401, json_body=self.REFUSAL)
        )
        assert refusal.blames_unpaired_analytics_host
        assert refusal.platform_message == "Invalid or inactive API key"

    @pytest.mark.asyncio
    async def test_a_plain_text_refusal_from_an_unpaired_host_keeps_the_platform_text_apart_from_the_fix(
        self, monkeypatch
    ):
        refusal = await self._refusal(
            monkeypatch, self.UNPAIRED_PLATFORM, _http_response(404, text="no such route")
        )
        assert refusal.blames_unpaired_analytics_host
        assert UNPAIRED_PLATFORM_HINT in refusal.message
        assert refusal.platform_message == "no such route"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [401, 403])
    async def test_a_problem_json_refusal_from_a_production_platform_keeps_its_own_code(
        self, monkeypatch, status
    ):
        refusal = await self._refusal(monkeypatch, DEFAULT_BASE_URL, self._problem(status))
        assert not refusal.blames_unpaired_analytics_host
        assert refusal.code == "UNAUTHORIZED"
        assert refusal.message == "Invalid or inactive API key"
        assert refusal.platform_message == "Invalid or inactive API key"
        assert refusal.response_data["code"] == "UNAUTHORIZED"

    @pytest.mark.asyncio
    async def test_a_refusal_naming_json_from_an_unpaired_host_is_marked(self, monkeypatch):
        refusal = await self._refusal(
            monkeypatch,
            "https://api.staging.example.invalid",
            _http_response(401, json_body={"message": "Invalid JSON Web Token"}),
        )
        assert refusal.blames_unpaired_analytics_host
        assert UNPAIRED_PLATFORM_HINT in refusal.message
        assert "Request Data Refused" not in refusal.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "platform_base_url",
        [None, "", DEFAULT_BASE_URL, "https://API.revenium.ai/"],
    )
    @pytest.mark.parametrize("status", [401, 403, 404])
    async def test_a_production_platform_gets_no_dev_key_hint(
        self, monkeypatch, platform_base_url, status
    ):
        message = await self._refusal_message(monkeypatch, platform_base_url, status)
        assert "Invalid or inactive API key" in message
        assert UNPAIRED_PLATFORM_HINT not in message
        assert "REVENIUM_APP_BASE_URL" not in message

    @pytest.mark.asyncio
    async def test_an_unpaired_non_production_platform_keeps_the_hint(self, monkeypatch):
        message = await self._refusal_message(
            monkeypatch, "https://api.staging.example.invalid"
        )
        assert "REVENIUM_APP_BASE_URL" in message
        assert message.index("Invalid or inactive API key") < message.index(
            "REVENIUM_APP_BASE_URL"
        )

    @pytest.mark.asyncio
    async def test_the_hint_example_is_a_real_pairing(self, monkeypatch):
        message = await self._refusal_message(
            monkeypatch, "https://api.staging.example.invalid"
        )
        assert pairing_example(KNOWN_APP_BASE_URLS) in message
        assert "<" not in message


class TestAppBaseUrlDriftError:
    """When a Bearer analytics call hits the default prod app host and returns
    401/403/404 while REVENIUM_APP_BASE_URL was never configured, the error
    message must surface the host misconfiguration instead of echoing the raw
    "Invalid or inactive API key" body from the server.
    """

    def setup_method(self):
        self.client = _client()

    def _patch_httpx(self, response: MagicMock):
        return patch.object(
            self.client.client, "request", new_callable=AsyncMock, return_value=response
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [401, 403, 404])
    async def test_enhances_bearer_error_on_default_app_host_for_a_non_production_platform(
        self, status_code, monkeypatch
    ):
        monkeypatch.delenv("REVENIUM_APP_BASE_URL", raising=False)
        resp = _mock_httpx_response(
            status_code,
            json_data={"message": "Invalid or inactive API key"},
            content=b'{"message":"Invalid or inactive API key"}',
            reason_phrase="Unauthorized",
        )
        resp.json.return_value = {"message": "Invalid or inactive API key"}
        resp.text = '{"message":"Invalid or inactive API key"}'
        with patch(
            "src.revenium_mcp_server.client.get_config_value",
            side_effect=_mock_get_config_value(
                {
                    "REVENIUM_APP_BASE_URL": None,
                    "REVENIUM_BASE_URL": "https://api.staging.example.invalid",
                }
            ),
        ):
            with self._patch_httpx(resp):
                with pytest.raises(ReveniumAPIError) as exc_info:
                    await self.client._request(
                        "GET",
                        "/api/v2/analytics/cost-by-tool",
                        base_url="https://app.revenium.ai",
                        use_bearer=True,
                    )
        message = exc_info.value.message
        assert UNPAIRED_PLATFORM_HINT in message
        assert message.startswith(f"HTTP {status_code}: Invalid or inactive API key")
        assert exc_info.value.blames_unpaired_analytics_host
        assert exc_info.value.status_code == status_code

    @pytest.mark.asyncio
    async def test_no_enhancement_when_app_base_url_explicitly_set(self, monkeypatch):
        """Operator explicitly opted into a host — respect their choice, don't hint at config."""
        monkeypatch.setenv("REVENIUM_APP_BASE_URL", "https://app.revenium.ai")
        resp = _mock_httpx_response(
            401,
            json_data={"message": "Invalid or inactive API key"},
            content=b'{"message":"Invalid or inactive API key"}',
            reason_phrase="Unauthorized",
        )
        resp.json.return_value = {"message": "Invalid or inactive API key"}
        resp.text = '{"message":"Invalid or inactive API key"}'
        with patch(
            "src.revenium_mcp_server.client.get_config_value",
            side_effect=_mock_get_config_value(
                {"REVENIUM_APP_BASE_URL": "https://app.revenium.ai"}
            ),
        ):
            with self._patch_httpx(resp):
                with pytest.raises(ReveniumAPIError) as exc_info:
                    await self.client._request(
                        "GET",
                        "/api/v2/analytics/cost-by-tool",
                        base_url="https://app.revenium.ai",
                        use_bearer=True,
                    )
        assert UNPAIRED_PLATFORM_HINT not in exc_info.value.message
        assert not exc_info.value.blames_unpaired_analytics_host

    @pytest.mark.asyncio
    async def test_no_enhancement_when_use_bearer_false(self, monkeypatch):
        """Non-Bearer calls (x-api-key path) are unrelated to the app host — don't mis-hint."""
        monkeypatch.delenv("REVENIUM_APP_BASE_URL", raising=False)
        resp = _mock_httpx_response(
            401,
            json_data={"message": "Invalid or inactive API key"},
            content=b'{"message":"Invalid or inactive API key"}',
            reason_phrase="Unauthorized",
        )
        resp.json.return_value = {"message": "Invalid or inactive API key"}
        resp.text = '{"message":"Invalid or inactive API key"}'
        with patch(
            "src.revenium_mcp_server.client.get_config_value",
            side_effect=_mock_get_config_value(
                {
                    "REVENIUM_APP_BASE_URL": None,
                    "REVENIUM_BASE_URL": "https://api.staging.example.invalid",
                }
            ),
        ):
            with self._patch_httpx(resp):
                with pytest.raises(ReveniumAPIError) as exc_info:
                    await self.client._request(
                        "GET",
                        "/api/v2/analytics/cost-by-tool",
                        base_url="https://app.revenium.ai",
                        use_bearer=False,
                    )
        assert UNPAIRED_PLATFORM_HINT not in exc_info.value.message
        assert not exc_info.value.blames_unpaired_analytics_host

    @pytest.mark.asyncio
    async def test_no_enhancement_on_500(self, monkeypatch):
        """Only 401/403/404 point at host drift — server errors stay generic."""
        monkeypatch.delenv("REVENIUM_APP_BASE_URL", raising=False)
        resp = _mock_httpx_response(
            500,
            json_data={"message": "internal error"},
            content=b'{"message":"internal error"}',
            reason_phrase="Internal Server Error",
        )
        resp.json.return_value = {"message": "internal error"}
        resp.text = '{"message":"internal error"}'
        with patch(
            "src.revenium_mcp_server.client.get_config_value",
            side_effect=_mock_get_config_value(
                {
                    "REVENIUM_APP_BASE_URL": None,
                    "REVENIUM_BASE_URL": "https://api.staging.example.invalid",
                }
            ),
        ):
            with self._patch_httpx(resp):
                with pytest.raises(ReveniumAPIError) as exc_info:
                    await self.client._request(
                        "GET",
                        "/api/v2/analytics/cost-by-tool",
                        base_url="https://app.revenium.ai",
                        use_bearer=True,
                    )
        assert UNPAIRED_PLATFORM_HINT not in exc_info.value.message
        assert not exc_info.value.blames_unpaired_analytics_host

class TestRequestSanitizesDictReprLeak:
    """BACK-1313: HTTP error sanitizers strip dict-repr suffix and Error ID
    from error_text before raising ReveniumAPIError."""

    def setup_method(self):
        self.client = _client()

    def _patch_httpx(self, response: MagicMock):
        return patch.object(self.client.client, "request", new_callable=AsyncMock, return_value=response)

    @pytest.mark.asyncio
    async def test_strips_dict_repr_from_response_text_fallback(self):
        """Backend returns plain-text body with Python dict-repr suffix.

        Reproduces the manage_products get-after-delete shape from the audit:
        the body is not valid JSON (single-quoted dict), so json() fails and
        the fallback uses response.text, which carries the leak.
        """
        leak = ("Could not find Product with id: 3ByY1L2 "
                "- {'error': 'Could not find Product with id: 3ByY1L2'}")
        resp = MagicMock()
        resp.status_code = 404
        resp.reason_phrase = "Not Found"
        resp.headers = {}
        resp.text = leak
        resp.content = leak.encode()
        resp.json.side_effect = Exception("not json (single quotes)")
        with self._patch_httpx(resp):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request("GET", "/some/endpoint")
        msg = exc_info.value.message
        assert "Could not find Product" in msg
        assert " - {'error':" not in msg
        assert ' - {"error":' not in msg

    @pytest.mark.asyncio
    async def test_strips_internal_error_id_alerts_shape(self):
        """manage_alerts get-after-delete leaks an internal Error ID token."""
        leak = "Error ID: get_anomaly_0974\nHTTP 403: Access Denied - {'error': 'Access Denied'}"
        resp = MagicMock()
        resp.status_code = 403
        resp.reason_phrase = "Forbidden"
        resp.headers = {}
        resp.text = leak
        resp.content = leak.encode()
        resp.json.side_effect = Exception("not json")
        with self._patch_httpx(resp):
            with pytest.raises(ReveniumAPIError) as exc_info:
                await self.client._request("GET", "/some/endpoint")
        msg = exc_info.value.message
        assert "Error ID:" not in msg
        assert " - {'error':" not in msg
        # Real content (HTTP 403 prefix added by client + Access Denied) is preserved.
        assert "Access Denied" in msg



class TestErrorRenderingSweep:
    """Error surfaces must be resource-scoped, dict-repr-free, and must not
    swallow the backend's useful detail."""

    def setup_method(self):
        self.client = _client()

    def test_dict_details_rendered_as_text_not_repr(self):
        msg = self.client._format_error_response(
            {
                "message": "Invalid request",
                "details": {"error": "periodDuration FIVE_MINUTES is no longer supported; use FIFTEEN_MINUTES or longer"},
            }
        )
        assert "no longer supported" in msg
        assert "{'error'" not in msg

    def test_detail_equal_to_message_not_duplicated(self):
        msg = self.client._format_error_response(
            {
                "message": "Couldn't find Asset with ID: qx1yQqQ",
                "details": {"error": "Couldn't find Asset with ID: qx1yQqQ"},
            }
        )
        assert msg.count("Couldn't find Asset") == 1

    @pytest.mark.parametrize(
        "message, details, shown",
        [
            pytest.param(
                "Validation failed for one or more fields",
                {"name": "must be at most 255 characters"},
                "Validation failed for one or more fields - name: must be at most 255 characters",
                id="one_field",
            ),
            pytest.param(
                "Validation failed for one or more fields",
                {
                    "name": "must be at most 255 characters",
                    "plan.name": "must be at most 100 characters",
                    "published": "Invalid value for parameter 'published'",
                },
                "Validation failed for one or more fields - name: must be at most 255 characters; "
                "plan.name: must be at most 100 characters; "
                "published: Invalid value for parameter 'published'",
                id="several_fields",
            ),
            pytest.param(
                "Invalid JSON format",
                {
                    "Missing required parameter": "name",
                    "Type mismatch for field 'plan'": "Expected an object for field 'plan'.",
                    "Couldn't parse JSON": "Invalid JSON syntax near the reported location.",
                },
                "Invalid JSON format - Missing required parameter: name; "
                "Type mismatch for field 'plan': Expected an object for field 'plan'.; "
                "Couldn't parse JSON: Invalid JSON syntax near the reported location.",
                id="unreadable_body",
            ),
            pytest.param(
                "Validation failed for one or more fields",
                {"version": "Version must be semantic"},
                "Validation failed for one or more fields - Version must be semantic",
                id="already_names_its_field",
            ),
            pytest.param(
                "Validation failed for one or more fields",
                {"name": "name: must be at most 255 characters"},
                "Validation failed for one or more fields - name: must be at most 255 characters",
                id="already_labelled_with_colon",
            ),
            pytest.param(
                "Validation failed for one or more fields",
                {"name": "names must be unique"},
                "Validation failed for one or more fields - name: names must be unique",
                id="field_name_only_a_prefix",
            ),
            pytest.param(
                "Validation failed for one or more fields",
                {"tiers[0].upTo": "tiers[0].upTo must be greater than the previous tier"},
                "Validation failed for one or more fields - tiers[0].upTo must be greater than the previous tier",
                id="already_labelled_field_path",
            ),
            pytest.param(
                "Validation failed for one or more fields",
                {"a(b": "is not allowed"},
                "Validation failed for one or more fields - a(b: is not allowed",
                id="regex_characters_in_field_name",
            ),
            pytest.param(
                "Invalid request",
                {"error": "Unknown sort or query property"},
                "Invalid request - Unknown sort or query property",
                id="general_error_key",
            ),
            pytest.param(
                "Couldn't decode: zz",
                {"Hashing error": "Couldn't decode: zz"},
                "Couldn't decode: zz",
                id="repeats_the_message",
            ),
            pytest.param(
                "Validation failed for one or more fields",
                {},
                "Validation failed for one or more fields",
                id="empty",
            ),
        ],
    )
    def test_a_details_map_names_each_field(self, message, details, shown):
        assert self.client._format_error_response({"message": message, "details": details}) == shown

    def test_json_issue_suggestions_are_resource_scoped(self):
        text = self.client._json_format_suggestions("/profitstream/v2/api/tool-registry/tools")
        assert "create_threshold_alert" not in text
        assert "alertType" not in text

    def test_json_issue_suggestions_keep_alert_guidance_on_anomaly_endpoint(self):
        text = self.client._json_format_suggestions("/profitstream/v2/api/sources/ai/anomaly")
        assert "create_threshold_alert" in text

    def test_not_found_leak_rewritten_with_resource_label(self):
        msg = self.client._enhance_not_found_error(
            "Couldn't find Asset with ID: qx1yQqQ",
            "/profitstream/v2/api/sources/qx1yQqQ",
        )
        assert msg is not None
        assert "Asset" not in msg
        assert "Source" in msg
        assert "qx1yQqQ" in msg


# ===========================================================================
# BACK-3091 — the outcome PATCH must not be retried by the transport
# ===========================================================================

class TestAmendJobOutcomeIsNotRetried:
    """Each amendment appends a JobOutcomeRevision row, and the operation
    declares no idempotency key, so a transport retry after the origin has
    already committed turns one amendment into two while the caller sees a
    single success. `amend_job_outcome` therefore opts out of the retry loop —
    `report_job_outcome` (POST) does not, and is left alone: the platform
    answers a replayed report with "outcome already reported" rather than
    recording a second one."""

    def setup_method(self):
        self.client = _client()

    @pytest.mark.asyncio
    async def test_amend_bypasses_the_retry_helper(self):
        self.client._request = AsyncMock(return_value={"id": "j1", "entityVersion": 4})
        self.client._request_with_retry = AsyncMock(return_value={"unused": True})

        result = await self.client.amend_job_outcome("j1", {"outcomeValue": 1.0})

        self.client._request_with_retry.assert_not_called()
        self.client._request.assert_called_once()
        assert self.client._request.call_args[0][0] == "PATCH"
        assert self.client._request.call_args[0][1] == "/profitstream/v2/api/jobs/j1/outcome"
        assert self.client._request.call_args.kwargs["json_data"] == {"outcomeValue": 1.0}
        assert result["entityVersion"] == 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [503, 502, 500, 429, 408])
    async def test_transient_failures_surface_instead_of_being_resent(self, status):
        """Every status `_should_retry` would resend on must reach the caller
        after exactly one attempt."""
        self.client._request = AsyncMock(
            side_effect=ReveniumAPIError("Transient", status_code=status)
        )
        self.client._request_with_retry = AsyncMock()

        with pytest.raises(ReveniumAPIError) as exc_info:
            await self.client.amend_job_outcome("j1", {"outcomeValue": 1.0})

        assert exc_info.value.status_code == status
        assert self.client._request.call_count == 1
        self.client._request_with_retry.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_409_still_reaches_the_caller(self):
        """The optimistic-lock conflict is not a transport concern — it must
        pass through for JobManager.amend_outcome to structure."""
        self.client._request = AsyncMock(
            side_effect=ReveniumAPIError(
                "Outcome has changed since entity version 1; current version is 4",
                status_code=409,
            )
        )

        with pytest.raises(ReveniumAPIError) as exc_info:
            await self.client.amend_job_outcome("j1", {"outcomeValue": 1.0})

        assert exc_info.value.status_code == 409
        assert self.client._request.call_count == 1

    @pytest.mark.asyncio
    async def test_report_job_outcome_keeps_the_shared_retry_path(self):
        """Recorded, not changed: the POST is guarded by the platform's own
        duplicate-outcome 409, so a replay is rejected rather than recorded."""
        self.client._request_with_retry = AsyncMock(return_value={"status": "reported"})

        await self.client.report_job_outcome("j1", {"executionStatus": "SUCCESS"})

        self.client._request_with_retry.assert_called_once()
        assert self.client._request_with_retry.call_args[0][0] == "POST"


# ===========================================================================
# BACK-3090 — job type economics: literal paths, the {type} segment, and the
# appends that must not be retried
# ===========================================================================

class TestJobTypeEconomicsPaths:
    """The four operations sit on literal platform paths next to the job
    methods, each carrying teamId. The `{type}` segment is caller-supplied free
    text rather than an opaque platform id, so it is percent-encoded before it
    reaches the URL — a type containing a slash would otherwise change which
    endpoint is called."""

    def setup_method(self):
        self.client = _client()

    @pytest.mark.asyncio
    async def test_get_economics_path_and_team_id(self):
        self.client.get = AsyncMock(return_value={"jobType": "claims"})

        await self.client.get_job_type_economics("claims")

        assert (
            self.client.get.call_args[0][0]
            == "/profitstream/v2/api/jobs/types/claims/economics"
        )
        assert "teamId" in self.client.get.call_args.kwargs["params"]

    @pytest.mark.asyncio
    async def test_put_economics_forwards_the_body_verbatim(self):
        self.client.put = AsyncMock(return_value={})
        body = {"unitMetricKey": "completed_claims", "unitLabel": "claim"}

        await self.client.put_job_type_economics("claims", body)

        assert (
            self.client.put.call_args[0][0]
            == "/profitstream/v2/api/jobs/types/claims/economics"
        )
        assert self.client.put.call_args.kwargs["data"] == body

    @pytest.mark.asyncio
    async def test_list_baselines_path(self):
        self.client.get = AsyncMock(return_value=[{"version": 1}])

        result = await self.client.list_job_type_baselines("claims")

        assert (
            self.client.get.call_args[0][0]
            == "/profitstream/v2/api/jobs/types/claims/baselines"
        )
        assert result == [{"version": 1}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [{}, {"error": "nope"}, "text", None])
    async def test_list_baselines_hands_a_non_list_body_on_uncoerced(self, body):
        """The client must NOT flatten an unexpected body to []. Doing so would
        render a contract failure as "this job type has no baselines", and the
        caller cannot tell those apart. JobManager.list_job_type_baselines
        refuses it by name instead."""
        self.client.get = AsyncMock(return_value=body)

        assert await self.client.list_job_type_baselines("claims") == body

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "method_name,expected",
        [
            ("get_job_type_economics", "/profitstream/v2/api/jobs/types/a%2Fb/economics"),
            ("list_job_type_baselines", "/profitstream/v2/api/jobs/types/a%2Fb/baselines"),
        ],
    )
    async def test_the_type_segment_is_percent_encoded(self, method_name, expected):
        self.client.get = AsyncMock(return_value={})

        await getattr(self.client, method_name)("a/b")

        assert self.client.get.call_args[0][0] == expected

    @pytest.mark.asyncio
    async def test_the_type_segment_is_encoded_on_the_writes(self):
        self.client.put = AsyncMock(return_value={})
        self.client.post = AsyncMock(return_value={})

        await self.client.put_job_type_economics("a b", {})
        await self.client.create_job_type_baseline("a b", {})
        await self.client.append_job_type_facts("a b", [])

        assert (
            self.client.put.call_args[0][0]
            == "/profitstream/v2/api/jobs/types/a%20b/economics"
        )
        assert (
            self.client.post.call_args_list[0][0][0]
            == "/profitstream/v2/api/jobs/types/a%20b/baselines"
        )
        assert (
            self.client.post.call_args_list[1][0][0]
            == "/profitstream/v2/api/jobs/types/a%20b/facts"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("job_type", ["..", "."])
    async def test_a_dot_segment_job_type_cannot_collapse_the_path(self, job_type):
        """`quote(..., safe="")` escapes the slash but NOT the dot, which is
        unreserved -- so '..' reached the URL as a real dot-segment and
        `_build_url`'s urljoin resolved it away: .../jobs/types/../economics
        becomes .../jobs/economics, a different endpoint called silently."""
        from urllib.parse import urljoin

        self.client.get = AsyncMock(return_value={})

        await self.client.get_job_type_economics(job_type)

        path = self.client.get.call_args[0][0]
        assert "/types/../" not in path
        assert "/types/./" not in path
        assert "%2E" in path
        # The guarantee that matters: resolving the built URL must not move the
        # request off the job-types endpoint.
        resolved = urljoin("https://api.dev.hcapp.io/", path.lstrip("/"))
        assert resolved.endswith("/jobs/types/%2E%2E/economics") or resolved.endswith(
            "/jobs/types/%2E/economics"
        )
        assert "/jobs/economics" not in resolved
        assert "/jobs/types/economics" not in resolved

    def test_a_dot_inside_a_longer_name_is_left_readable(self):
        """'x..y' is not a dot-segment and resolves to itself, so escaping every
        dot would mangle ordinary names for no benefit."""
        assert self.client._quote_path_segment("claims.v2") == "claims.v2"
        assert self.client._quote_path_segment("x..y") == "x..y"
        assert self.client._quote_path_segment("..") == "%2E%2E"
        assert self.client._quote_path_segment(".") == "%2E"

    @pytest.mark.asyncio
    async def test_a_dot_segment_job_id_cannot_collapse_the_path_either(self):
        self.client.post = AsyncMock(return_value={})

        await self.client.append_job_outcome_metrics("..", [{"key": "k", "value": 1}])

        assert (
            self.client.post.call_args[0][0]
            == "/profitstream/v2/api/jobs/%2E%2E/outcome/metrics"
        )

    @pytest.mark.asyncio
    async def test_the_agentic_job_id_is_percent_encoded(self):
        """agenticJobId is a user-supplied external identifier, not an opaque
        platform id, so a slash in it must not change which endpoint is called."""
        self.client.post = AsyncMock(return_value={})

        await self.client.append_job_outcome_metrics("a/b c", [{"key": "k", "value": 1}])

        assert (
            self.client.post.call_args[0][0]
            == "/profitstream/v2/api/jobs/a%2Fb%20c/outcome/metrics"
        )

    @pytest.mark.asyncio
    async def test_facts_and_outcome_metrics_send_the_array_as_the_body(self):
        self.client.post = AsyncMock(return_value={})
        entries = [{"key": "quality_rate", "value": 0.93}]

        await self.client.append_job_type_facts("claims", entries)
        await self.client.append_job_outcome_metrics("job_123", entries)

        assert self.client.post.call_args_list[0].kwargs["data"] == entries
        assert (
            self.client.post.call_args_list[1][0][0]
            == "/profitstream/v2/api/jobs/job_123/outcome/metrics"
        )
        assert self.client.post.call_args_list[1].kwargs["data"] == entries


class TestJobIdPathsOnTheWire:
    """Every job-id method sends the id as ONE encoded path segment.

    agenticJobId is the caller's own free text. Interpolated raw, a slash split
    it into two segments, a '#' or '?' cut the rest of the path off as a
    fragment or query, and a dot-segment was resolved away, so the request
    reached another job or another endpoint.
    """

    _METHODS = [
        ("get_job_by_id", "GET", "", ()),
        ("get_job_transactions", "GET", "/transactions", ()),
        ("get_job_roi", "GET", "/roi", ()),
        ("report_job_outcome", "POST", "/outcome", ({"executionStatus": "SUCCESS"},)),
        ("amend_job_outcome", "PATCH", "/outcome", ({"outcomeValue": 1},)),
        (
            "append_job_outcome_metrics",
            "POST",
            "/outcome/metrics",
            ([{"key": "quality_rate", "value": 0.9}],),
        ),
        ("get_job_outcome_metrics", "GET", "/outcome/metrics", ()),
    ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "method_name,method,suffix,args", _METHODS, ids=[m[0] for m in _METHODS]
    )
    @pytest.mark.parametrize(
        "job_id,segment",
        [
            ("claims/2026-10-15#7", "claims%2F2026-10-15%237"),
            ("..", "%2E%2E"),
            (".", "%2E"),
            ("a?b", "a%3Fb"),
            ("x..y", "x..y"),
        ],
        ids=["slash_and_hash", "dot_dot", "dot", "question_mark", "dots_inside"],
    )
    async def test_the_job_id_is_one_segment_on_the_wire(
        self, method_name, method, suffix, args, job_id, segment
    ):
        client = _client()
        sent = []

        def answer(request):
            sent.append((request.method, request.url.raw_path.decode()))
            return httpx.Response(200, json={})

        client.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))

        await getattr(client, method_name)(job_id, *args)

        assert sent == [
            (method, f"/profitstream/v2/api/jobs/{segment}{suffix}?teamId=team_abc")
        ]


class TestJobTransactionsPagingOnTheWire:
    """get_job_transactions sends the cursor and size it is given, and nothing else."""

    @staticmethod
    def _recording_client():
        client = _client()
        sent = []

        def answer(request):
            sent.append(dict(request.url.params))
            return httpx.Response(200, json={"transactions": [], "hasMore": False, "cursor": None})

        client.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        return client, sent

    @pytest.mark.asyncio
    async def test_the_first_page_sends_only_the_team(self):
        client, sent = self._recording_client()

        await client.get_job_transactions("job_123")

        assert sent == [{"teamId": "team_abc"}]

    @pytest.mark.asyncio
    async def test_cursor_and_size_are_sent_as_given(self):
        client, sent = self._recording_client()

        await client.get_job_transactions("job_123", cursor="MTc2NzIyNTYwMDAwMHw0Mg==", size=250)

        assert sent == [{"teamId": "team_abc", "cursor": "MTc2NzIyNTYwMDAwMHw0Mg==", "size": "250"}]


class TestJobOutcomeMetricsPagingOnTheWire:
    """get_job_outcome_metrics reads the job's outcome/metrics path and sends page
    and size only when it is given them."""

    @staticmethod
    def _recording_client(content=b'{"page": {"number": 0, "size": 100}}'):
        client = _client()
        sent = []

        def answer(request):
            sent.append((request.method, request.url.path, dict(request.url.params)))
            return httpx.Response(
                200, content=content, headers={"Content-Type": "application/json"}
            )

        client.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        return client, sent

    @pytest.mark.asyncio
    async def test_the_first_page_sends_only_the_team(self):
        client, sent = self._recording_client()

        await client.get_job_outcome_metrics("job_123")

        assert sent == [
            ("GET", "/profitstream/v2/api/jobs/job_123/outcome/metrics", {"teamId": "team_abc"})
        ]

    @pytest.mark.asyncio
    async def test_page_and_size_are_sent_as_given(self):
        client, sent = self._recording_client()

        await client.get_job_outcome_metrics("job_123", page=2, size=50)

        assert sent == [
            (
                "GET",
                "/profitstream/v2/api/jobs/job_123/outcome/metrics",
                {"teamId": "team_abc", "page": "2", "size": "50"},
            )
        ]

    @pytest.mark.asyncio
    async def test_page_zero_is_sent_rather_than_dropped(self):
        client, sent = self._recording_client()

        await client.get_job_outcome_metrics("job_123", page=0)

        assert sent[0][2] == {"teamId": "team_abc", "page": "0"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("content", "decoded"), [(b"[]", []), (b"null", None)], ids=["array", "null"]
    )
    async def test_a_body_that_is_not_an_object_is_returned_uncoerced(self, content, decoded):
        client, _ = self._recording_client(content)

        body = await client.get_job_outcome_metrics("job_123")

        assert body == decoded
        assert type(body) is type(decoded)


class TestSessionAttributionPathOnTheWire:
    """The session id is sent as ONE encoded path segment, as the job id is,
    so no session id can move the read to another resource or endpoint."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "session_id,segment",
        [
            ("../jobs/x", "..%2Fjobs%2Fx"),
            ("..", "%2E%2E"),
            (".", "%2E"),
            ("a?b", "a%3Fb"),
            ("x..y", "x..y"),
            ("sess-abc123", "sess-abc123"),
        ],
        ids=["parent_then_jobs", "dot_dot", "dot", "question_mark", "dots_inside", "platform_example"],
    )
    async def test_the_session_id_is_one_segment_on_the_wire(self, session_id, segment):
        client = _client()
        sent = []

        def answer(request):
            sent.append((request.method, request.url.raw_path.decode()))
            return httpx.Response(200, json={})

        client.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))

        await client.get_session_attributions(session_id)

        assert sent == [
            ("GET", f"/profitstream/v2/api/sessions/{segment}/attribution?teamId=team_abc")
        ]


class TestJobTypeEconomicsAppendsAreNotRetried:
    """A repeated append records a second baseline version or a second fact,
    and none of these operations declares an idempotency key for the platform
    to dedupe on. `_should_retry` resends on 408 and every 5xx, so the
    three appends opt out of the retry loop for the reason `amend_job_outcome`
    does. The GETs and the economics PUT are safe to repeat and keep the
    default."""

    def setup_method(self):
        self.client = _client()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "call",
        [
            lambda c: c.create_job_type_baseline(
                "claims", {"effectiveFrom": "2026-08-01T00:00:00Z"}
            ),
            lambda c: c.append_job_type_facts("claims", [{"key": "k", "value": 1}]),
            lambda c: c.append_job_outcome_metrics("job_1", [{"key": "k", "value": 1}]),
        ],
    )
    async def test_the_appends_bypass_the_retry_helper(self, call):
        self.client._request = AsyncMock(return_value={})
        self.client._request_with_retry = AsyncMock(return_value={"unused": True})

        await call(self.client)

        self.client._request_with_retry.assert_not_called()
        self.client._request.assert_called_once()
        assert self.client._request.call_args[0][0] == "POST"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [503, 502, 500, 429, 408])
    async def test_a_transient_failure_surfaces_instead_of_duplicating_a_fact(self, status):
        self.client._request = AsyncMock(
            side_effect=ReveniumAPIError("Transient", status_code=status)
        )
        self.client._request_with_retry = AsyncMock()

        with pytest.raises(ReveniumAPIError) as exc_info:
            await self.client.append_job_type_facts("claims", [{"key": "k", "value": 1}])

        assert exc_info.value.status_code == status
        assert self.client._request.call_count == 1
        self.client._request_with_retry.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_reads_and_the_economics_put_keep_the_retry(self):
        self.client._request = AsyncMock(return_value={})
        self.client._request_with_retry = AsyncMock(return_value={})

        await self.client.get_job_type_economics("claims")
        await self.client.list_job_type_baselines("claims")
        await self.client.put_job_type_economics("claims", {"unitLabel": "claim"})

        assert self.client._request_with_retry.call_count == 3
        self.client._request.assert_not_called()


class TestAProblemCodeThatIsNotText:
    @pytest.mark.parametrize("code", [["UNAUTHORIZED"], {"value": "X"}, 42, True], ids=["list", "object", "number", "bool"])
    def test_it_names_no_handler_and_does_not_raise(self, code):
        from src.revenium_mcp_server.client import ReveniumClient

        assert ReveniumClient._names_no_handler_cause(401, code) is True
