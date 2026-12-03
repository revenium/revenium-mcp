"""Factory for building AuthConfig from various sources."""

from . import AuthConfig, ConfigManager
from .tenant_context import TenantContext


class AuthConfigFactory:
    """Constructs AuthConfig from a TenantContext or environment variables.

    Two paths:
      - from_tenant_context(ctx): multi-tenant per-request path
      - from_env(): backward-compatible env path (uses ConfigManager cache)

    What AuthConfig carries: what the upstream Revenium API needs to make a
    request (api_key or clerk_jwt, team/tenant ids, base_url, transport
    tunables), plus ``caller_scope``, the part of the team the caller may see
    as the platform's /users/me states it. The client uses ``caller_scope`` to
    refuse, before sending, a request the platform closes to a Member or
    Department Admin login. It is the platform's team-access scope, not the
    OAuth ``scopes`` of the token.

    Fields dropped during TenantContext -> AuthConfig: ``user_id`` and the
    OAuth ``scopes`` are intentionally not forwarded, because AuthConfig does
    not model them. Callers that need the authenticated user or the granted
    OAuth scopes must read them directly from the TenantContext.
    """

    @staticmethod
    def from_tenant_context(ctx: TenantContext) -> AuthConfig:
        """Build AuthConfig from a TenantContext.

        Maps ctx fields to AuthConfig, the caller's scope included so the client
        can refuse a request the platform closes to a scoped login. Fields not
        present in TenantContext (timeout, environment, max_retries) take
        AuthConfig defaults.
        """
        return AuthConfig(
            api_key=ctx.api_key,
            clerk_jwt=ctx.clerk_jwt,
            team_id=ctx.team_id,
            tenant_id=ctx.tenant_id,
            base_url=ctx.base_url,
            caller_scope=ctx.caller_scope,
        )

    @staticmethod
    def from_env() -> AuthConfig:
        """Load AuthConfig from environment (backward-compatible path).

        Delegates to the ConfigManager singleton (uses cache), preserving
        the current behavior of ReveniumClient() with no arguments.
        """
        return ConfigManager().get_config()
