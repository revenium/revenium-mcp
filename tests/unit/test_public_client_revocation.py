"""Public OAuth clients can revoke their tokens at /revoke (BACK-5051)."""

from __future__ import annotations

import asyncio
import base64
import time
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastmcp.server.auth.oauth_proxy.models import (
    JTIMapping,
    RefreshTokenMetadata,
    UpstreamTokenSet,
    _hash_token,
)
from fastmcp.server.auth.auth import AccessToken
from fastmcp.server.auth.oidc_proxy import OIDCConfiguration
from key_value.aio.stores.memory import MemoryStore
from mcp.server.auth.handlers.revoke import RevocationHandler
from mcp.server.auth.middleware.client_auth import (
    AuthenticationError,
    ClientAuthenticator,
)
from mcp.shared.auth import OAuthClientInformationFull
from pydantic import AnyUrl
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.routing import Route

from src.revenium_mcp_server.auth.oidc_logging import AuthLoggingOIDCProxy
from src.revenium_mcp_server.auth.public_client_revocation import (
    PublicClientRevocationHandler,
    PublicClientRevocationRequest,
    with_public_client_revocation,
)

ISSUER = "https://clerk.example.invalid"
SERVER = "https://mcp.example.invalid"
PUBLIC_CLIENT = "claude-public-client"
OTHER_CLIENT = "another-public-client"
BASIC_CLIENT = "client-that-asked-for-basic"
UPSTREAM_TOKEN_ID = "upstream-token-set-1"
UPSTREAM_ID_TOKEN = "upstream-id-token"

DISCOVERY = OIDCConfiguration.model_validate(
    {
        "issuer": ISSUER,
        "authorization_endpoint": f"{ISSUER}/oauth/authorize",
        "token_endpoint": f"{ISSUER}/oauth/token",
        "revocation_endpoint": f"{ISSUER}/oauth/token/revoke",
        "jwks_uri": f"{ISSUER}/.well-known/jwks.json",
        "response_types_supported": ["code"],
        "subject_types_supported": ["public"],
        "id_token_signing_alg_values_supported": ["RS256"],
    }
)


def _authenticator_reads_a_basic_only_client_id() -> bool:
    """mcp 2.4.0 reads a client id sent only in a Basic header; 2.3.0 wants it in the form."""
    provider = AsyncMock()
    provider.get_client.return_value = OAuthClientInformationFull(
        client_id="probe",
        redirect_uris=[AnyUrl("https://example.invalid/callback")],
        token_endpoint_auth_method="none",
    )
    basic = b"Basic " + base64.b64encode(b"probe:")
    request = Request(
        {"type": "http", "method": "POST", "headers": [(b"authorization", basic)]}
    )
    try:
        asyncio.run(ClientAuthenticator(provider).authenticate_request(request))
    except AuthenticationError:
        return False
    return True


READS_BASIC_ONLY_CLIENT_ID = _authenticator_reads_a_basic_only_client_id()


def test_a_revocation_without_a_client_secret_is_a_valid_request():
    revocation = PublicClientRevocationRequest.model_validate(
        {"token": "a-token", "client_id": PUBLIC_CLIENT}
    )

    assert revocation.client_secret is None


async def test_the_authenticated_client_revokes_when_the_form_has_no_client_id():
    basic_client = OAuthClientInformationFull(
        client_id="confidential-client",
        client_secret="confidential-secret",
        redirect_uris=[AnyUrl("https://example.invalid/callback")],
        token_endpoint_auth_method="client_secret_basic",
    )
    authenticator = AsyncMock()
    authenticator.authenticate_request.return_value = basic_client
    revoker = AsyncMock()
    handler = PublicClientRevocationHandler(revoker, authenticator)
    app = Starlette(routes=[Route("/revoke", handler.handle, methods=["POST"])])

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=SERVER
    ) as client:
        response = await client.post(
            "/revoke",
            data={"token": "a-token"},
            auth=("confidential-client", "confidential-secret"),
        )

    assert response.status_code == 200
    revoker.revoke_client_token.assert_awaited_once_with(basic_client, "a-token")


@pytest.fixture
async def proxy() -> AuthLoggingOIDCProxy:
    with patch.object(
        AuthLoggingOIDCProxy, "get_oidc_configuration", return_value=DISCOVERY
    ):
        proxy = AuthLoggingOIDCProxy(
            config_url=f"{ISSUER}/.well-known/openid-configuration",
            client_id="clerk-oauth-client",
            client_secret="clerk-oauth-client-secret",
            base_url=SERVER,
            required_scopes=["openid"],
            verify_id_token=True,
            algorithm="RS256",
            client_storage=MemoryStore(),
        )
    proxy.set_mcp_path("/mcp")
    for client_id in (PUBLIC_CLIENT, OTHER_CLIENT):
        await proxy.register_client(
            OAuthClientInformationFull(
                client_id=client_id,
                redirect_uris=[AnyUrl("https://claude.ai/api/mcp/auth_callback")],
                token_endpoint_auth_method="none",
            )
        )
    return proxy


def _client_for(proxy: AuthLoggingOIDCProxy) -> httpx.AsyncClient:
    app = Starlette(routes=proxy.get_routes("/mcp"))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=SERVER)


def _stock_client_for(proxy: AuthLoggingOIDCProxy) -> httpx.AsyncClient:
    handler = RevocationHandler(proxy, ClientAuthenticator(proxy))
    app = Starlette(routes=[Route("/revoke", handler.handle, methods=["POST"])])
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=SERVER)


async def _register_a_client_asking_for_basic(proxy: AuthLoggingOIDCProxy) -> None:
    """FastMCP stores it as it stores every DCR client: public, with no secret."""
    await proxy.register_client(
        OAuthClientInformationFull(
            client_id=BASIC_CLIENT,
            client_secret="secret-the-client-asked-for",
            redirect_uris=[AnyUrl("https://claude.ai/api/mcp/auth_callback")],
            token_endpoint_auth_method="client_secret_basic",
        )
    )


async def _issue_access_token(
    proxy: AuthLoggingOIDCProxy, client_id: str, jti: str
) -> str:
    """A proxy token that ``load_access_token`` accepts until it is revoked."""
    now = time.time()
    await proxy._upstream_token_store.put(
        key=UPSTREAM_TOKEN_ID,
        value=UpstreamTokenSet(
            upstream_token_id=UPSTREAM_TOKEN_ID,
            access_token=UPSTREAM_ID_TOKEN,
            refresh_token=None,
            refresh_token_expires_at=None,
            expires_at=now + 3600,
            token_type="Bearer",
            scope="openid",
            client_id=client_id,
            created_at=now,
            raw_token_data={"id_token": UPSTREAM_ID_TOKEN},
        ),
    )
    proxy._token_validator.verify_token = AsyncMock(
        return_value=AccessToken(
            token=UPSTREAM_ID_TOKEN, client_id="clerk-oauth-client", scopes=["openid"]
        )
    )
    await proxy._jti_mapping_store.put(
        key=jti,
        value=JTIMapping(jti=jti, upstream_token_id=UPSTREAM_TOKEN_ID, created_at=now),
    )
    return proxy.jwt_issuer.issue_access_token(
        client_id=client_id, scopes=["openid"], jti=jti, expires_in=600
    )


async def test_a_public_client_revokes_its_access_token_with_only_token_and_client_id(
    proxy,
):
    token = await _issue_access_token(proxy, PUBLIC_CLIENT, "access-jti-1")
    assert await proxy.load_access_token(token) is not None

    async with _client_for(proxy) as client:
        response = await client.post(
            "/revoke", data={"token": token, "client_id": PUBLIC_CLIENT}
        )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert await proxy._jti_mapping_store.get(key="access-jti-1") is None
    assert await proxy.load_access_token(token) is None


@pytest.mark.skipif(
    not READS_BASIC_ONLY_CLIENT_ID,
    reason="the installed mcp asks for client_id in the form (below 2.4.0)",
)
async def test_a_client_revokes_its_access_token_with_its_id_only_in_a_basic_header(
    proxy,
):
    await _register_a_client_asking_for_basic(proxy)
    token = await _issue_access_token(proxy, BASIC_CLIENT, "access-jti-basic")
    assert await proxy.load_access_token(token) is not None

    async with _client_for(proxy) as client:
        response = await client.post(
            "/revoke",
            data={"token": token},
            auth=(BASIC_CLIENT, "secret-the-client-asked-for"),
        )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert await proxy.load_access_token(token) is None


@pytest.mark.skipif(
    READS_BASIC_ONLY_CLIENT_ID,
    reason="the installed mcp reads a Basic-only client id (2.4.0 or later)",
)
async def test_a_basic_only_revocation_is_refused_when_mcp_wants_the_id_in_the_form(
    proxy,
):
    await _register_a_client_asking_for_basic(proxy)
    token = await _issue_access_token(proxy, BASIC_CLIENT, "access-jti-basic")

    async with _client_for(proxy) as client:
        response = await client.post(
            "/revoke",
            data={"token": token},
            auth=(BASIC_CLIENT, "secret-the-client-asked-for"),
        )

    assert response.status_code == 401
    assert response.json() == {
        "error": "unauthorized_client",
        "error_description": "Missing client_id",
    }
    assert await proxy.load_access_token(token) is not None


@pytest.mark.parametrize(
    "refused",
    [
        pytest.param(
            {"data": {"token": "anything"}, "auth": ("nobody", "any-secret")},
            id="basic-attempt",
        ),
        pytest.param(
            {"data": {"token": "anything", "client_id": "nobody"}},
            id="form-only",
        ),
    ],
)
async def test_a_refused_client_gets_the_stock_handlers_answer_and_challenge(
    proxy, refused
):
    async with _client_for(proxy) as client:
        response = await client.post("/revoke", **refused)
    async with _stock_client_for(proxy) as client:
        stock = await client.post("/revoke", **refused)

    assert response.status_code == stock.status_code == 401
    assert response.json() == stock.json()
    assert response.headers.get("www-authenticate") == stock.headers.get(
        "www-authenticate"
    )


async def test_a_public_client_revokes_its_refresh_token(proxy):
    refresh = proxy.jwt_issuer.issue_refresh_token(
        client_id=PUBLIC_CLIENT, scopes=["openid"], jti="refresh-jti-1", expires_in=600
    )
    await proxy._refresh_token_store.put(
        key=_hash_token(refresh),
        value=RefreshTokenMetadata(
            client_id=PUBLIC_CLIENT, scopes=["openid"], created_at=time.time()
        ),
    )
    registered = await proxy.get_client(PUBLIC_CLIENT)

    async with _client_for(proxy) as client:
        response = await client.post(
            "/revoke", data={"token": refresh, "client_id": PUBLIC_CLIENT}
        )

    assert response.status_code == 200
    assert await proxy.load_refresh_token(registered, refresh) is None


async def test_a_client_cannot_revoke_another_clients_access_token(proxy):
    token = await _issue_access_token(proxy, OTHER_CLIENT, "access-jti-2")

    async with _client_for(proxy) as client:
        response = await client.post(
            "/revoke", data={"token": token, "client_id": PUBLIC_CLIENT}
        )

    assert response.status_code == 200
    assert await proxy.load_access_token(token) is not None


async def test_an_unknown_token_is_acknowledged_per_rfc_7009(proxy):
    async with _client_for(proxy) as client:
        response = await client.post(
            "/revoke", data={"token": "not-a-token", "client_id": PUBLIC_CLIENT}
        )

    assert response.status_code == 200


async def test_an_unregistered_client_is_refused(proxy):
    async with _client_for(proxy) as client:
        response = await client.post(
            "/revoke", data={"token": "anything", "client_id": "nobody"}
        )

    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized_client"


async def test_a_request_without_a_token_is_invalid(proxy):
    async with _client_for(proxy) as client:
        response = await client.post("/revoke", data={"client_id": PUBLIC_CLIENT})

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


async def test_the_metadata_advertises_public_client_revocation(proxy):
    async with _client_for(proxy) as client:
        response = await client.get("/.well-known/oauth-authorization-server")

    assert response.status_code == 200
    metadata = response.json()
    assert metadata["revocation_endpoint"] == f"{SERVER}/revoke"
    assert "none" in metadata["revocation_endpoint_auth_methods_supported"]
    assert "none" in metadata["token_endpoint_auth_methods_supported"]


async def test_the_metadata_preflight_is_left_alone(proxy):
    async with _client_for(proxy) as client:
        response = await client.options(
            "/.well-known/oauth-authorization-server",
            headers={
                "Origin": "https://claude.ai",
                "Access-Control-Request-Method": "GET",
            },
        )

    assert response.status_code == 200


def test_routes_without_revocation_are_returned_unchanged():
    routes = [
        Route("/.well-known/oauth-authorization-server", endpoint=lambda request: None)
    ]

    assert (
        with_public_client_revocation(routes, revoker=None, client_authenticator=None)
        is routes
    )  # type: ignore[arg-type]
