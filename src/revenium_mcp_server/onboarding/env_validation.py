"""Environment Variable Validation Utility for Revenium MCP Server.

This module DIRECTLY EXTRACTS and reuses the exact validation logic from the
debug_auto_discovery tool (enhanced_server.py lines 442-454) to ensure 100% consistency.
"""

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

from loguru import logger

if TYPE_CHECKING:
    from ..client import ReveniumClient

# Import existing configuration infrastructure - REUSE EXISTING
from ..auth.auth_mode import read_auth_mode
from ..auth.claims_middleware import current_tenant_context
from ..common.default_slack_configuration import DEFAULT_SLACK_CONFIG_ENV, get_default_slack_config_id
from ..config_store import get_config_value, get_environment_value
from ..endpoint_registry import _resolved_app_base_url, _use_new_api, get_endpoint_path
from ..platform_api_key import sendable_api_key

# Connectivity-probe status values (the "status" key of the api_connectivity dict):
#   success           - the probe completed a real read (HTTP 200)
#   permission_denied - the key authenticated but the read was forbidden (HTTP 403)
#   failed            - the key was rejected (401, see API_AUTH_REJECTED_MESSAGE) or the
#                       endpoint returned another error status
#   error             - the request never completed (network/transport failure), or the
#                       configured key was refused before it was sent
#   not_attempted     - no API key was configured, so nothing was probed
API_READ_FORBIDDEN_MESSAGE = (
    "The API refused to let this key read data (HTTP 403). The platform returns the "
    "same 403 for a key without read scope and for a key it does not recognize, so "
    "this does not prove the key is valid. Verify the key value, and note that "
    "metering-scope keys (rev_mk_) can record usage but cannot read analytics or "
    "data endpoints - reading requires a read-scope (rev_rk_) or write-scope "
    "(rev_sk_) key."
)
API_AUTH_REJECTED_MESSAGE = (
    "The platform did not recognize this API key (HTTP 401). A key created in the "
    "last few minutes may not be active yet, so wait a moment and retry before "
    "replacing it; if it keeps failing, verify the exact key value. Note that the "
    "platform normally reports keys it does not recognize as 403, so a 401 here is "
    "worth mentioning if you contact support."
)
_METERING_KEY_MESSAGE = (
    "The configured REVENIUM_API_KEY has the metering-scope prefix (rev_mk_): if the "
    "key is valid, it can record usage but cannot read analytics or data endpoints - "
    "management and reporting require a read-scope (rev_rk_) or write-scope (rev_sk_) "
    "key. A 403 does not prove the key is recognized, so verify the exact key value "
    "before swapping scopes."
)


def request_settings() -> Optional[Dict[str, Tuple[bool, str]]]:
    """The key and team a hosted caller brought on its request.

    Each maps to whether it is present and how to show it. ``None`` for a local
    server, where the server's own settings are the caller's.
    """
    request_context = current_tenant_context()
    if request_context is None:
        return None
    credential = "your sign-in" if request_context.clerk_jwt else "your API key"
    team_id = request_context.team_id
    return {
        "REVENIUM_API_KEY": (True, f"Provided by {credential} on this request"),
        "REVENIUM_TEAM_ID": (bool(team_id), team_id or "NOT SET"),
    }


def read_forbidden_detail(api_key: Optional[str]) -> str:
    """Explain a forbidden read, naming the key's effective scope when the prefix says it.

    A metering prefix is the one case where the cause is knowable from our side; a
    generic 403 stays ambiguous between wrong scope and unrecognized key, and the
    message says so. The prefix taxonomy is owned by ``_scope_from_prefix`` in
    ``auth/api_key_validator.py`` (rev_sk_ -> WRITE, rev_rk_ -> READ, rev_mk_ -> METERING).
    """
    if api_key and api_key.startswith("rev_mk_"):
        return _METERING_KEY_MESSAGE
    return API_READ_FORBIDDEN_MESSAGE


@dataclass
class EnvironmentVariableStatus:
    """Status information for an environment variable."""

    name: str
    value: Optional[str] = field(repr=False)
    is_set: bool
    is_sensitive: bool
    display_value: str
    category: str
    description: str
    required: bool
    auto_discoverable: bool


@dataclass
class ValidationResult:
    """Result of environment variable validation."""

    variables: Dict[str, EnvironmentVariableStatus]
    api_connectivity: Dict[str, Any]
    auth_config: Dict[str, Any]
    discovered_config: Dict[str, Any]
    summary: Dict[str, Any]
    timestamp: datetime


class EnvironmentVariableValidator:
    """Validates environment variables using EXACT SAME logic as debug_auto_discovery.

    This class directly extracts and reuses the validation logic from enhanced_server.py
    lines 442-454 to ensure 100% consistency with the existing diagnostic tool.
    """

    # EXACT REUSE: Use the same variable list as debug_auto_discovery (lines 442-445)
    # This is the core list from the existing tool - we extend it but keep the base
    DEBUG_AUTO_DISCOVERY_VARS = [
        "REVENIUM_API_KEY",
        "REVENIUM_TEAM_ID",
        "REVENIUM_TENANT_ID",
        "REVENIUM_OWNER_ID",
        "REVENIUM_DEFAULT_EMAIL",
        "REVENIUM_BASE_URL",
    ]

    # Extended list for comprehensive onboarding (includes all variables we found)
    EXTENDED_VARS = [
        "REVENIUM_APP_BASE_URL",
        "REVENIUM_DEFAULT_SLACK_CONFIG_ID",
        "REVENIUM_DEFAULT_CURRENCY",
        "REVENIUM_DEFAULT_TIMEZONE",
        "REVENIUM_DEFAULT_PAGE_SIZE",
        "REVENIUM_HTTP_MAX_KEEPALIVE",
        "REVENIUM_HTTP_MAX_CONNECTIONS",
        "REVENIUM_HTTP_KEEPALIVE_EXPIRY",
        "REVENIUM_HTTP_TIMEOUT",
        "REVENIUM_TIMEOUT",
        "REVENIUM_ENV",
        "REVENIUM_MAX_RETRIES",
        "REVENIUM_CONFIG_FILE",
        "REVENIUM_TENANT_NAME",
        "LOG_LEVEL",
        "REQUEST_TIMEOUT",
        "UCM_WARNINGS_ENABLED",
        # Trace fields environment variables
        "REVENIUM_ENVIRONMENT",
        "REVENIUM_REGION",
        "REVENIUM_CREDENTIAL_ALIAS",
        "REVENIUM_TRACE_TYPE",
        "REVENIUM_TRACE_NAME",
        "REVENIUM_PARENT_TRANSACTION_ID",
        "REVENIUM_TRANSACTION_NAME",
        "REVENIUM_RETRY_NUMBER",
    ]

    # Complete list = debug_auto_discovery base + extensions
    ALL_VARIABLES = DEBUG_AUTO_DISCOVERY_VARS + EXTENDED_VARS

    def __init__(self):
        """Initialize the environment variable validator."""
        pass

    def get_debug_auto_discovery_env_vars(self) -> Dict[str, str]:
        """EXACT REUSE: Get environment variables using identical logic from debug_auto_discovery.

        This directly reuses lines 447-454 from enhanced_server.py debug_auto_discovery tool.

        Returns:
            Dictionary with same format as debug_auto_discovery tool
        """
        # EXACT COPY from enhanced_server.py lines 447-454
        env_vars = {}
        revenium_vars = [
            "REVENIUM_API_KEY",
            "REVENIUM_TEAM_ID",
            "REVENIUM_TENANT_ID",
            "REVENIUM_OWNER_ID",
            "REVENIUM_DEFAULT_EMAIL",
            "REVENIUM_BASE_URL",
        ]

        for var in revenium_vars:
            value = get_environment_value(var)
            if "API_KEY" in var and value:
                env_vars[var] = "SET (hidden)"
            elif value:
                env_vars[var] = value
            else:
                env_vars[var] = "NOT SET"

        return env_vars

    def get_extended_env_vars(self) -> Dict[str, str]:
        """Get extended environment variables using same logic pattern.

        Returns:
            Dictionary with extended variables using same format
        """
        env_vars = {}

        # Apply same logic pattern to extended variables
        for var in self.EXTENDED_VARS:
            value = get_default_slack_config_id() if var == DEFAULT_SLACK_CONFIG_ENV else get_environment_value(var)
            if "API_KEY" in var and value:
                env_vars[var] = "SET (hidden)"
            elif value:
                env_vars[var] = value
            else:
                env_vars[var] = "NOT SET"

        return env_vars

    def get_all_environment_variables_dict(self) -> Dict[str, str]:
        """Get all environment variables using debug_auto_discovery format.

        Returns:
            Dictionary mapping variable names to display values (same format as debug_auto_discovery)
        """
        # Start with exact debug_auto_discovery variables
        env_vars = self.get_debug_auto_discovery_env_vars()

        # Add extended variables using same logic
        extended_vars = self.get_extended_env_vars()
        env_vars.update(extended_vars)

        return env_vars

    def get_all_environment_variables(self) -> Dict[str, EnvironmentVariableStatus]:
        """Get status for all environment variables.

        Returns:
            Dictionary mapping variable names to their status
        """
        variables = {}

        for var_name in self._var_definitions.keys():
            variables[var_name] = self.get_environment_variable_status(var_name)

        return variables

    async def test_api_connectivity_debug_auto_discovery(self) -> Dict[str, Any]:
        """Test API connectivity using a reliable health check endpoint.

        Tests basic API connectivity using a simple health check endpoint that should
        work with just an API key, without requiring team-specific data.

        Returns:
            Dictionary with API test results (same format as debug_auto_discovery)
        """
        try:
            import httpx

            api_key = (os.getenv("REVENIUM_API_KEY") or "").strip()
            from ..constants import DEFAULT_BASE_URL
            base_url = (
                _resolved_app_base_url()
                if _use_new_api()
                else os.getenv("REVENIUM_BASE_URL", DEFAULT_BASE_URL)
            )

            api_result = {"status": "not_attempted", "error": None, "response": None}

            if api_key:
                api_key = sendable_api_key(api_key)
                # Use a simple business endpoint that should work with basic API key authentication
                # This is more reliable than health endpoints which may not exist
                endpoint = get_endpoint_path("data_connected")

                if _use_new_api():
                    headers = {
                        "Authorization": f"Bearer {api_key}",
                        "accept": "application/json",
                        "Content-Type": "application/json",
                    }
                else:
                    headers = {
                        "x-api-key": api_key,
                        "accept": "application/json",
                        "Content-Type": "application/json",
                    }

                try:
                    url = f"{base_url}{endpoint}"

                    # Try without team ID first (basic connectivity test)
                    async with httpx.AsyncClient(timeout=10.0) as client:
                        response = await client.get(url, headers=headers)

                    if response.status_code == 200:
                        api_result = {
                            "status": "success",
                            "status_code": response.status_code,
                            "endpoint": endpoint,
                            "url": url,
                            "note": "Data read confirmed - the API key can read platform data",
                        }
                    elif response.status_code == 401:
                        # Unauthorized - the platform did not accept the key. It
                        # normally answers 403 for keys it does not recognize
                        # (test_rejected_keys_are_403_forbidden in
                        # tests/integration/test_hypercurrent_auth_contract.py), so a
                        # 401 is its own case: it may be a key that is not active yet.
                        # API_AUTH_REJECTED_MESSAGE is the single source of that wording.
                        api_result = {
                            "status": "failed",
                            "status_code": response.status_code,
                            "endpoint": endpoint,
                            "url": url,
                            "error": API_AUTH_REJECTED_MESSAGE,
                        }
                    elif response.status_code == 403:
                        # Forbidden - the key authenticated but is not allowed to read.
                        # This is NOT connectivity success: the probe returned no data,
                        # so nothing downstream may treat the key as production-ready.
                        api_result = {
                            "status": "permission_denied",
                            "status_code": response.status_code,
                            "endpoint": endpoint,
                            "url": url,
                            "error": read_forbidden_detail(api_key),
                        }
                    else:
                        # No 400 special case. This branch used to map 400 to "success"
                        # on the theory that the endpoint needs a team ID; it does not.
                        # The data-connected / status-connection endpoint resolves the
                        # team from the API key and answers 200 with a body when called
                        # with no query parameters (verified against the live endpoint),
                        # so a 400 here proves no read happened and cannot count as a
                        # passing connectivity check.
                        api_result = {
                            "status": "failed",
                            "status_code": response.status_code,
                            "endpoint": endpoint,
                            "url": url,
                            "error": f"HTTP {response.status_code}",
                        }

                except Exception as e:
                    # Network error
                    api_result = {
                        "status": "error",
                        "endpoint": endpoint,
                        "url": url if "url" in locals() else f"{base_url}{endpoint}",
                        "error": str(e),
                    }
            else:
                api_result["error"] = "No API key available"

            return api_result

        except Exception as e:
            logger.error(f"Error testing API connectivity: {e}")
            return {"status": "error", "error": f"Failed to test API connectivity: {str(e)}"}

    async def test_discovered_configuration_debug_auto_discovery(self) -> Dict[str, Any]:
        """EXACT REUSE: Test discovered configuration using identical logic from debug_auto_discovery.

        This directly reuses lines 485-505 from enhanced_server.py debug_auto_discovery tool.

        Returns:
            Dictionary with discovered configuration test results (same format as debug_auto_discovery)
        """
        # EXACT COPY from enhanced_server.py lines 486-505
        discovered_result = {"status": "not_attempted", "error": None, "values": None}
        try:
            discovered_values = {
                "team_id": get_config_value("REVENIUM_TEAM_ID"),
                "tenant_id": get_config_value("REVENIUM_TENANT_ID"),
                "owner_id": get_config_value("REVENIUM_OWNER_ID"),
                "default_email": get_config_value("REVENIUM_DEFAULT_EMAIL"),
                "base_url": get_config_value("REVENIUM_BASE_URL"),
            }
            discovered_result = {
                "status": "success",
                "values": discovered_values,
                "discovered_count": len([v for v in discovered_values.values() if v]),
            }
        except Exception as e:
            discovered_result = {"status": "error", "error": str(e)}

        return discovered_result

    async def test_discovered_configuration_extended(self) -> Dict[str, Any]:
        """Extended discovered configuration test including additional variables.

        Returns:
            Dictionary with extended discovered configuration test results
        """
        try:
            # Start with debug_auto_discovery base
            base_result = await self.test_discovered_configuration_debug_auto_discovery()

            # Add extended variables
            extended_values = {
                "app_base_url": get_config_value("REVENIUM_APP_BASE_URL"),
                "slack_config_id": get_default_slack_config_id(),
            }

            # Merge with base values
            if base_result.get("status") == "success":
                all_values = base_result.get("values", {})
                all_values.update(extended_values)

                return {
                    "status": "success",
                    "values": all_values,
                    "discovered_count": len([v for v in all_values.values() if v]),
                }
            else:
                return base_result

        except Exception as e:
            logger.error(f"Error testing extended discovered configuration: {e}")
            return {"status": "error", "error": str(e)}

    async def test_auth_config(self) -> Dict[str, Any]:
        """Test auth configuration with API key as the only required component.

        TEAM_ID is optional for basic functionality - the system can work with just
        an API key for core operations. TEAM_ID is only required for team-specific
        features and analytics.

        Returns:
            Dictionary with auth configuration test results
        """
        try:
            api_key = get_config_value("REVENIUM_API_KEY")
            team_id = get_config_value("REVENIUM_TEAM_ID")
            tenant_id = get_config_value("REVENIUM_TENANT_ID")
            from ..constants import DEFAULT_BASE_URL
            base_url = get_config_value("REVENIUM_BASE_URL") or DEFAULT_BASE_URL

            # API key is the only required component for basic functionality
            if api_key:
                auth_result = {
                    "status": "success",
                    "config": {
                        "team_id": team_id,
                        "tenant_id": tenant_id,
                        "base_url": base_url,
                        "has_api_key": bool(api_key),
                        "api_key_preview": (
                            f"SET ({api_key[:4]}...{api_key[-4:]})" if len(api_key) > 8 else "SET"
                        ),
                    },
                    "warnings": [],
                }

                # Add warnings for missing optional components
                if not team_id:
                    auth_result["warnings"].append(
                        "TEAM_ID not set - team-specific features will be limited"
                    )
                if not tenant_id:
                    auth_result["warnings"].append(
                        "TENANT_ID not set - some advanced features may be limited"
                    )

            else:
                auth_result = {
                    "status": "error",
                    "error": "Missing required configuration: API_KEY",
                    "details": "API key is required for basic system functionality",
                }

            return auth_result

        except Exception as e:
            logger.error(f"Error testing auth configuration: {e}")
            return {"status": "error", "error": str(e)}

    async def test_auth_config_debug_auto_discovery(self) -> Dict[str, Any]:
        """EXACT REUSE: Test auth configuration using identical logic from debug_auto_discovery.

        This directly reuses lines 507-530 from enhanced_server.py debug_auto_discovery tool.

        Returns:
            Dictionary with auth configuration test results (same format as debug_auto_discovery)
        """
        # EXACT COPY from enhanced_server.py lines 508-530
        auth_result = {"status": "not_attempted", "error": None, "config": None}
        try:
            from ..auth import ConfigManager

            manager = ConfigManager()
            auth_config = manager.load_from_env()
            auth_result = {
                "status": "success",
                "config": {
                    "team_id": auth_config.team_id,
                    "tenant_id": auth_config.tenant_id,
                    "base_url": auth_config.base_url,
                    "has_api_key": bool(auth_config.api_key),
                    "api_key_preview": (
                        f"SET ({auth_config.api_key[:4]}...{auth_config.api_key[-4:]})"
                        if auth_config.api_key and len(auth_config.api_key) > 8
                        else ("SET" if auth_config.api_key else "NOT_SET")
                    ),
                },
            }
        except Exception as e:
            auth_result = {"status": "error", "error": str(e)}

        return auth_result

    async def validate_all_debug_auto_discovery_format(
        self,
        client: Optional["ReveniumClient"] = None,
        api_connectivity: Optional[Dict[str, Any]] = None,
    ) -> ValidationResult:
        """Validate the configuration and judge readiness from a platform read.

        Args:
            client: The caller's request-scoped client. When given, connectivity
                is read with the caller's own credentials.
            api_connectivity: A read this tool call already made (see
                ``onboarding/platform_read.py``), so the platform is read once.

        Without either, the process-environment probe runs (startup log only).

        Returns:
            ValidationResult with all validation information (same format as debug_auto_discovery)
        """
        logger.debug(
            "🔍 Performing complete environment variable validation using debug_auto_discovery logic..."
        )

        # EXACT REUSE: Get environment variables using debug_auto_discovery format
        env_vars_dict = self.get_debug_auto_discovery_env_vars()

        if api_connectivity is None:
            if client is not None:
                from .platform_read import probe_platform_read

                api_connectivity = await probe_platform_read(client)
            else:
                api_connectivity = await self.test_api_connectivity_debug_auto_discovery()

        # EXACT REUSE: Test discovered configuration using debug_auto_discovery logic
        discovered_config = await self.test_discovered_configuration_debug_auto_discovery()

        # EXACT REUSE: Test auth configuration using debug_auto_discovery logic
        auth_config = await self.test_auth_config_debug_auto_discovery()

        # Generate summary using updated logic that reflects actual requirements
        # Auto-discovery works if we can discover any useful configuration values
        discovered_count = discovered_config.get("discovered_count", 0)
        discovered_count = discovered_count if isinstance(discovered_count, int) else 0
        auto_discovery_works = (
            discovered_config.get("status") == "success" and discovered_count >= 1
        )
        auth_config_works = auth_config.get("status") == "success"
        # Only a completed read counts as working connectivity. A key that
        # authenticates but is forbidden from reading is a degraded state of its
        # own, never a passing check.
        api_status = api_connectivity.get("status")
        api_works = api_status == "success"
        api_read_forbidden = api_status == "permission_denied"
        # A rejected key (401) is its own reportable case, distinct from a forbidden
        # read (403) and from a transport failure: see API_AUTH_REJECTED_MESSAGE.
        api_auth_rejected = api_status == "failed" and api_connectivity.get("status_code") == 401

        # A hosted caller brings its own credential and team on the request; the
        # server's settings describe the server, not the caller.
        caller_settings = request_settings()
        hosted_caller = caller_settings is not None
        if caller_settings is not None:
            env_vars_dict = {name: shown for name, (_present, shown) in caller_settings.items()}
            organization_slack_default = get_default_slack_config_id()
            if organization_slack_default:
                env_vars_dict[DEFAULT_SLACK_CONFIG_ENV] = organization_slack_default

        # Convert env_vars_dict to variables format with proper EnvironmentVariableStatus objects
        variables = {}
        for var_name, display_value in env_vars_dict.items():
            # Determine category based on variable name
            if var_name.startswith("REVENIUM_"):
                if "API_KEY" in var_name or "TEAM_ID" in var_name:
                    category = "Core Required"
                elif "EMAIL" in var_name or "SLACK" in var_name:
                    category = "Notifications"
                elif "URL" in var_name:
                    category = "URLs and Endpoints"
                else:
                    category = "Optional Configuration"
            elif var_name in ["LOG_LEVEL", "REQUEST_TIMEOUT", "UCM_WARNINGS_ENABLED"]:
                category = "System Configuration"
            else:
                category = "Configuration"

            # Determine if variable is required (only API key is truly required for basic functionality)
            required = var_name in ["REVENIUM_API_KEY"]

            # Determine if auto-discoverable
            auto_discoverable = not hosted_caller and var_name in [
                "REVENIUM_TEAM_ID",
                "REVENIUM_TENANT_ID",
                "REVENIUM_OWNER_ID",
                "REVENIUM_DEFAULT_EMAIL",
            ]

            # Get description
            descriptions = {
                "REVENIUM_API_KEY": "API authentication key for Revenium platform access",
                "REVENIUM_TEAM_ID": "Team identifier for API access and team operations",
                "REVENIUM_TENANT_ID": "Tenant identifier for multi-tenant operations",
                "REVENIUM_OWNER_ID": "Owner identifier for ownership and permissions",
                "REVENIUM_DEFAULT_EMAIL": "Default email address for notifications and alerts",
                "REVENIUM_BASE_URL": "Base URL for Revenium API endpoints",
                "REVENIUM_APP_BASE_URL": "Base URL for Revenium application interface",
                "REVENIUM_DEFAULT_SLACK_CONFIG_ID": "Default Slack configuration ID for notifications",
                "LOG_LEVEL": "Logging level for application output",
                "REQUEST_TIMEOUT": "Timeout for API requests in seconds",
                "UCM_WARNINGS_ENABLED": "Enable/disable UCM integration warnings",
            }
            description = descriptions.get(var_name, f"Configuration variable: {var_name}")

            is_set = display_value != "NOT SET"
            is_sensitive = "API_KEY" in var_name

            variables[var_name] = EnvironmentVariableStatus(
                name=var_name,
                value=get_environment_value(var_name) if is_set and not hosted_caller else None,
                is_set=is_set,
                is_sensitive=is_sensitive,
                display_value=display_value,
                category=category,
                description=description,
                required=required,
                auto_discoverable=auto_discoverable,
            )

        credential_source = "request" if hosted_caller else "environment"
        if caller_settings is not None:
            api_key_available = caller_settings["REVENIUM_API_KEY"][0]
            team_id_available = caller_settings["REVENIUM_TEAM_ID"][0]
        else:
            api_key_available = env_vars_dict.get("REVENIUM_API_KEY", "NOT SET") != "NOT SET"
            team_id_available = env_vars_dict.get("REVENIUM_TEAM_ID", "NOT SET") != "NOT SET"
        auth_mode = read_auth_mode()
        required_clerk_envs = (
            "CLERK_DOMAIN",
            "CLERK_OAUTH_CLIENT_ID",
            "CLERK_OAUTH_CLIENT_SECRET",
            "MCP_SERVER_BASE_URL",
        )
        clerk_configured = all((os.getenv(name) or "").strip() for name in required_clerk_envs)
        if auth_mode == "clerk":
            # The auth probe requires REVENIUM_API_KEY, absent by design in clerk mode —
            # base the flag on the OAuth config instead of a probe that always fails.
            auth_config_works = clerk_configured
        # In every mode the system is ready only when a read actually succeeded.
        core_functional = api_works

        summary = {
            "api_key_available": api_key_available,
            "team_id_available": team_id_available,
            "credential_source": credential_source,
            "auto_discovery_works": auto_discovery_works,
            "discovered_count": discovered_count,
            "required_fields_discovered": discovered_count >= 1,  # Lowered threshold
            "team_discovered": bool(discovered_config.get("values", {}).get("team_id")),
            "tenant_discovered": bool(discovered_config.get("values", {}).get("tenant_id")),
            "owner_discovered": bool(discovered_config.get("values", {}).get("owner_id")),
            "email_discovered": bool(discovered_config.get("values", {}).get("default_email")),
            "direct_api_works": api_works,
            "api_read_forbidden": api_read_forbidden,
            "api_read_forbidden_detail": (
                api_connectivity.get("error") if api_read_forbidden else None
            ),
            "api_auth_rejected": api_auth_rejected,
            "api_unreachable": api_status == "error",
            "api_auth_rejected_detail": (
                api_connectivity.get("error") if api_auth_rejected else None
            ),
            "auth_config_works": auth_config_works,
            "auth_mode": auth_mode,
            "clerk_configured": clerk_configured,
            "overall_status": core_functional,
            "configuration_method": (
                "Auto-Discovery (Simplified)"
                if auto_discovery_works
                else "Environment Variables (Explicit)"
            ),
        }

        result = ValidationResult(
            variables=variables,
            api_connectivity=api_connectivity,
            auth_config=auth_config,
            discovered_config=discovered_config,
            summary=summary,
            timestamp=datetime.now(timezone.utc),
        )

        logger.debug(
            f"✅ Validation complete using debug_auto_discovery logic: overall_status={summary['overall_status']}"
        )

        return result


# Global instance for easy access
_validator = EnvironmentVariableValidator()


async def validate_environment_variables(
    client: Optional["ReveniumClient"] = None,
    api_connectivity: Optional[Dict[str, Any]] = None,
) -> ValidationResult:
    """Validate the configuration; see ``validate_all_debug_auto_discovery_format``.

    Returns:
        ValidationResult with complete validation information (same format as debug_auto_discovery)
    """
    return await _validator.validate_all_debug_auto_discovery_format(
        client=client, api_connectivity=api_connectivity
    )


def get_debug_auto_discovery_env_vars() -> Dict[str, str]:
    """Convenience function to get environment variables in debug_auto_discovery format.

    Returns:
        Dictionary with same format as debug_auto_discovery tool
    """
    return _validator.get_debug_auto_discovery_env_vars()


def get_all_env_vars_dict() -> Dict[str, str]:
    """Convenience function to get all environment variables in debug_auto_discovery format.

    Returns:
        Dictionary mapping variable names to display values
    """
    return _validator.get_all_environment_variables_dict()


def get_validator() -> EnvironmentVariableValidator:
    """Get the global validator instance.

    Returns:
        EnvironmentVariableValidator instance
    """
    return _validator
