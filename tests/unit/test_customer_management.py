"""Unit tests for Customer Management tools.

Tests the CustomerManagement, UserManager, SubscriberManager, OrganizationManager,
TeamManager, CustomerValidator, CustomerAnalytics, and BaseManager classes.
Focuses on CRUD operations, validation logic, error handling, and action routing.
"""

import json

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.revenium_mcp_server.tools_decomposed.customer_management import (
    ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE,
    ATTRIBUTION_POLICY_EFFECTIVE_NOTE,
    ATTRIBUTION_POLICY_PRIVILEGE_NOTE,
    ATTRIBUTION_POLICY_VERBATIM_NOTE,
    MARKETPLACE_CONCURRENCY_NOTE,
    MARKETPLACE_DIVERGENCE_NOTE,
    MARKETPLACE_RECLASSIFICATION_NOTE,
    MARKETPLACE_SETTINGS_EXAMPLE,
    PR_HEALTH_CONCURRENCY_NOTE,
    PR_HEALTH_DIVERGENCE_NOTE,
    PR_HEALTH_REPORT_NOTE,
    PR_HEALTH_SEMANTICS_NOTE,
    DEPARTMENT_ASSIGNMENT_CLEAR_NOTE,
    DEPARTMENT_CSV_IMPORT_EXCLUSION_NOTE,
    DEPARTMENT_DEPARTURES_EXCLUSION_NOTE,
    DEPARTMENT_ID_STRING_NOTE,
    DEPARTMENT_PERSON_DELETE_NOTE,
    DEPARTMENT_UNEXPECTED_SHAPE_NOTE,
    VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE,
    VERIFIED_DOMAIN_ADD_SEMANTICS_NOTE,
    VERIFIED_DOMAIN_FIXED_FIELDS_NOTE,
    VERIFIED_DOMAIN_TENANT_PRIVILEGE_NOTE,
    VERIFIED_DOMAIN_UNEXPECTED_SHAPE_NOTE,
    BaseManager,
    CustomerAnalytics,
    CustomerManagement,
    CustomerValidator,
    DepartmentManager,
    OrganizationManager,
    SubscriberManager,
    TeamManager,
    UserManager,
    _format_create_warnings,
    _format_department_removal_text,
    _format_departments_text,
    auto_generated_customer_data,
    department_id_to_filter_value,
)
from src.revenium_mcp_server.tools_decomposed.coding_assistant_billing_fields import (
    CODING_ASSISTANT_BILLING_DISPLAY_FIELDS,
    CODING_ASSISTANT_BILLING_READ_ONLY_NOTE,
    CODING_ASSISTANT_BILLING_SEMANTICS_NOTE,
    CODING_ASSISTANT_CONFIRMATION_NOTE,
)
from src.revenium_mcp_server.tools_decomposed.pr_health_digest_fields import (
    PR_HEALTH_DIGEST_DISPLAY_FIELDS,
    PR_HEALTH_DIGEST_FIELDS,
    PR_HEALTH_DIGEST_FIELDS_NOTE,
    PR_HEALTH_DIGEST_NOT_ADOPTED_NOTE,
    PR_HEALTH_DIGEST_PARTIAL_UPDATE_NOTE,
)
from src.revenium_mcp_server.tools_decomposed.pr_health_settings_fields import (
    PR_HEALTH_DISPLAY_FIELDS,
    PR_HEALTH_FIELDS_NOTE,
    PR_HEALTH_OMITTED_FIELDS_NOTE,
)
from src.revenium_mcp_server.client import ReveniumAPIError
from src.revenium_mcp_server.common.customer_fields import USER_LAST_NAME_FROM_EMAIL
from src.revenium_mcp_server.common.error_handling import ErrorCodes, ToolError
from src.revenium_mcp_server.common.metadata_format import malformed_metadata_message
from src.revenium_mcp_server.common.tool_execution import standardized_tool_execution
from src.revenium_mcp_server.common.update_configs import UpdateConfigs
from mcp.types import TextContent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_client():
    """Create a mock ReveniumClient for managers."""
    client = MagicMock()
    client.team_id = "test_team_id_456"
    client.auth_config = MagicMock()
    client.auth_config.tenant_id = "test_tenant_id"
    client.auth_config.team_id = "test_team_id_456"

    # User methods
    client.get_users = AsyncMock(return_value={})
    client.get_user_by_id = AsyncMock()
    client.get_user_by_email = AsyncMock()
    client.lookup_user_by_email = AsyncMock()
    client.create_user = AsyncMock()
    client.update_user = AsyncMock()
    client.delete_user = AsyncMock()

    # Subscriber methods
    client.get_subscribers = AsyncMock(return_value={})
    client.get_subscriber_by_id = AsyncMock()
    client.get_subscriber_by_email = AsyncMock()
    client.lookup_subscriber_by_email = AsyncMock()
    client.create_subscriber = AsyncMock()
    client.update_subscriber = AsyncMock()
    client.delete_subscriber = AsyncMock()

    # Organization methods
    client.get_organizations = AsyncMock(return_value={})
    client.get_organization_by_id = AsyncMock()
    client.create_organization = AsyncMock()
    client.update_organization = AsyncMock()
    client.delete_organization = AsyncMock()

    # Team methods
    client.get_teams = AsyncMock(return_value={})
    client.get_team_by_id = AsyncMock()
    client.create_team = AsyncMock()
    client.update_team = AsyncMock()
    client.delete_team = AsyncMock()
    client.get_team_marketplace_settings = AsyncMock(
        return_value={"internalMarketplaceNames": []}
    )
    client.update_team_marketplace_settings = AsyncMock(
        return_value={"internalMarketplaceNames": []}
    )
    client.get_team_pr_health_settings = AsyncMock(
        return_value={"agingDays": 14, "rottingDays": 30}
    )
    client.update_team_pr_health_settings = AsyncMock(
        return_value={"agingDays": 14, "rottingDays": 30}
    )
    client.get_team_pr_health_digest_settings = AsyncMock(return_value={})
    client.update_team_pr_health_digest_settings = AsyncMock(return_value={})
    client.get_team_coding_assistant_filter_settings = AsyncMock(return_value={})
    client.get_team_attribution_identity_policy = AsyncMock(
        return_value={"policy": "VERIFIED_DOMAIN_ONLY"}
    )
    client.update_team_attribution_identity_policy = AsyncMock(
        return_value={"policy": "VERIFIED_DOMAIN_ONLY"}
    )
    client.list_team_verified_domains = AsyncMock(return_value=[])
    client.add_team_verified_domain = AsyncMock(
        return_value={"domain": "acme.com", "source": "ADMIN", "joinPolicy": "REQUEST"}
    )
    client.remove_team_verified_domain = AsyncMock(return_value={})

    # Department methods
    client.get_departments = AsyncMock(return_value=[])
    client.delete_department_person = AsyncMock(return_value={})
    client.delete_department_person_by_email = AsyncMock(return_value={})
    client.clear_department_assignment_by_email = AsyncMock(return_value={})

    # Helpers
    client._extract_embedded_data = MagicMock(return_value=[])
    client._extract_pagination_info = MagicMock(
        return_value={"totalPages": 1, "totalElements": 0}
    )

    return client


@pytest.fixture
def user_manager(mock_client):
    return UserManager(mock_client)


@pytest.fixture
def subscriber_manager(mock_client):
    return SubscriberManager(mock_client)


@pytest.fixture
def org_manager(mock_client):
    return OrganizationManager(mock_client)


@pytest.fixture
def team_manager(mock_client):
    return TeamManager(mock_client)


@pytest.fixture
def department_manager(mock_client):
    return DepartmentManager(mock_client)


@pytest.fixture
def customer_mgmt():
    return CustomerManagement()


# ===========================================================================
# BaseManager Tests
# ===========================================================================


class TestBaseManager:
    """Test BaseManager shared functionality."""

    def test_populate_call_count_fixes_undefined_resource_type(self, mock_client):
        """Fixes 'undefined' resourceType in callCountElementDefinition."""
        mgr = BaseManager(mock_client)
        resource = {
            "name": "Test User",
            "callCountElementDefinition": {
                "id": "elem_1",
                "resourceType": "undefined",
                "label": "Valid Label",
            },
        }
        mgr._populate_call_count_element_definition(resource)
        assert resource["callCountElementDefinition"]["resourceType"] == "meteringElementDefinition"

    def test_populate_call_count_fixes_missing_resource_type(self, mock_client):
        """Fixes missing resourceType in callCountElementDefinition."""
        mgr = BaseManager(mock_client)
        resource = {
            "name": "Test User",
            "callCountElementDefinition": {
                "id": "elem_1",
                "label": "Valid Label",
            },
        }
        mgr._populate_call_count_element_definition(resource)
        assert resource["callCountElementDefinition"]["resourceType"] == "meteringElementDefinition"

    def test_populate_call_count_fixes_undefined_label(self, mock_client):
        """Fixes 'undefined' label using resource name and element id."""
        mgr = BaseManager(mock_client)
        resource = {
            "name": "Alice",
            "callCountElementDefinition": {
                "id": "elem_42",
                "resourceType": "meteringElementDefinition",
                "label": "undefined",
            },
        }
        mgr._populate_call_count_element_definition(resource)
        label = resource["callCountElementDefinition"]["label"]
        assert "Alice" in label
        assert "elem_42" in label

    def test_populate_call_count_definitions_in_list(self, mock_client):
        """Processes a list of resources, fixing callCountElementDefinition in each."""
        mgr = BaseManager(mock_client)
        resources = [
            {
                "name": "User1",
                "callCountElementDefinition": {
                    "id": "e1",
                    "resourceType": "undefined",
                    "label": "ok",
                },
            },
            {
                "name": "User2",
                "callCountElementDefinition": {
                    "id": "e2",
                    "resourceType": "valid",
                    "label": "undefined",
                },
            },
        ]
        mgr._populate_call_count_definitions_in_list(resources)
        assert resources[0]["callCountElementDefinition"]["resourceType"] == "meteringElementDefinition"
        assert "User2" in resources[1]["callCountElementDefinition"]["label"]

    def test_populate_skips_when_no_call_count_definition(self, mock_client):
        """No-op when resource lacks callCountElementDefinition."""
        mgr = BaseManager(mock_client)
        resource = {"name": "No CallCount"}
        mgr._populate_call_count_element_definition(resource)
        assert "callCountElementDefinition" not in resource


# ===========================================================================
# UserManager Tests
# ===========================================================================


class TestUserManagerList:
    """Test UserManager.list_users behavior."""

    @pytest.mark.asyncio
    async def test_list_users_returns_paginated_result(self, user_manager, mock_client):
        mock_client._extract_embedded_data.return_value = [
            {"id": "u1", "name": "User A"},
            {"id": "u2", "name": "User B"},
        ]
        mock_client._extract_pagination_info.return_value = {
            "totalPages": 2, "totalElements": 15
        }

        result = await user_manager.list_users({"page": 0, "size": 10})

        assert result["action"] == "list"
        assert result["resource_type"] == "users"
        assert len(result["users"]) == 2
        assert result["total_found"] == 2
        mock_client.get_users.assert_called_once_with(page=0, size=10)

    @pytest.mark.asyncio
    async def test_list_users_defaults(self, user_manager, mock_client):
        """Uses default page=0, size=20 when not specified."""
        mock_client._extract_embedded_data.return_value = []
        result = await user_manager.list_users({})
        mock_client.get_users.assert_called_once_with(page=0, size=20)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_args, bad_field",
        [
            ({"page": -1}, "page"),
            ({"size": 0}, "size"),
            ({"size": 101}, "size"),
        ],
    )
    async def test_list_users_rejects_out_of_range_pagination(
        self, user_manager, mock_client, bad_args, bad_field
    ):
        """Out-of-range page/size are rejected with a structured ToolError before
        the client is called (BACK-1146; sister to BACK-1111/1112/1145)."""
        with pytest.raises(ToolError) as exc:
            await user_manager.list_users(bad_args)
        assert exc.value.field == bad_field
        mock_client.get_users.assert_not_called()


class TestUserManagerGet:
    """Test UserManager.get_user behavior."""

    @pytest.mark.asyncio
    async def test_get_user_by_id(self, user_manager, mock_client):
        mock_client.get_user_by_id.return_value = {"id": "u1", "email": "a@b.com"}
        result = await user_manager.get_user({"user_id": "u1"})
        assert result["id"] == "u1"
        mock_client.get_user_by_id.assert_called_once_with("u1")

    @pytest.mark.asyncio
    async def test_get_user_by_email(self, user_manager, mock_client):
        mock_client.get_user_by_email.return_value = {"id": "u2", "email": "test@co.com"}
        result = await user_manager.get_user({"email": "test@co.com"})
        assert result["email"] == "test@co.com"
        mock_client.get_user_by_email.assert_called_once_with("test@co.com")

    @pytest.mark.asyncio
    async def test_get_user_missing_id_and_email_raises(self, user_manager):
        with pytest.raises(ToolError) as exc_info:
            await user_manager.get_user({})
        assert "user_id or email" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_get_user_404_raises_not_found(self, user_manager, mock_client):
        mock_client.get_user_by_id.side_effect = ReveniumAPIError("Not found", status_code=404)
        with pytest.raises(ToolError) as exc_info:
            await user_manager.get_user({"user_id": "bad_id"})
        assert "not found" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_get_user_400_raises_validation_error(self, user_manager, mock_client):
        mock_client.get_user_by_id.side_effect = ReveniumAPIError("Bad request", status_code=400)
        with pytest.raises(ToolError) as exc_info:
            await user_manager.get_user({"user_id": "!!!invalid!!!"})
        assert "invalid" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_get_user_500_reraises(self, user_manager, mock_client):
        """Non-400/404 API errors are re-raised as-is."""
        mock_client.get_user_by_id.side_effect = ReveniumAPIError("Server error", status_code=500)
        with pytest.raises(ReveniumAPIError):
            await user_manager.get_user({"user_id": "u1"})


class TestUserManagerLookup:
    """Test UserManager.lookup_user behavior (lookup-by-email)."""

    @pytest.mark.asyncio
    async def test_lookup_user_success(self, user_manager, mock_client):
        mock_client.lookup_user_by_email.return_value = {"id": "u9", "email": "joao@acme.com"}
        result = await user_manager.lookup_user({"email": "joao@acme.com"})
        assert result["id"] == "u9"
        mock_client.lookup_user_by_email.assert_called_once_with("joao@acme.com")

    @pytest.mark.asyncio
    async def test_lookup_user_missing_email_raises(self, user_manager, mock_client):
        with pytest.raises(ToolError) as exc_info:
            await user_manager.lookup_user({})
        assert "email" in str(exc_info.value).lower()
        mock_client.lookup_user_by_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_lookup_user_malformed_email_no_api_call(self, user_manager, mock_client):
        with pytest.raises(ToolError) as exc_info:
            await user_manager.lookup_user({"email": "not-an-email"})
        assert "email" in str(exc_info.value).lower()
        mock_client.lookup_user_by_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_lookup_user_blank_email_no_api_call(self, user_manager, mock_client):
        with pytest.raises(ToolError):
            await user_manager.lookup_user({"email": "   "})
        mock_client.lookup_user_by_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_lookup_user_empty_local_part_no_api_call(self, user_manager, mock_client):
        with pytest.raises(ToolError):
            await user_manager.lookup_user({"email": "@acme.com"})
        mock_client.lookup_user_by_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_lookup_user_empty_domain_part_no_api_call(self, user_manager, mock_client):
        with pytest.raises(ToolError):
            await user_manager.lookup_user({"email": "joao@"})
        mock_client.lookup_user_by_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_lookup_user_404_raises_not_found_naming_email(self, user_manager, mock_client):
        mock_client.lookup_user_by_email.side_effect = ReveniumAPIError("User not found", status_code=404)
        with pytest.raises(ToolError) as exc_info:
            await user_manager.lookup_user({"email": "ghost@acme.com"})
        message = str(exc_info.value).lower()
        assert "not found" in message
        assert "ghost@acme.com" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_lookup_user_500_reraises(self, user_manager, mock_client):
        mock_client.lookup_user_by_email.side_effect = ReveniumAPIError("Server error", status_code=500)
        with pytest.raises(ReveniumAPIError):
            await user_manager.lookup_user({"email": "joao@acme.com"})


class TestUserManagerCreate:
    """Test UserManager.create_user behavior."""

    @pytest.mark.asyncio
    async def test_create_user_with_user_data(self, user_manager, mock_client):
        mock_client.create_user.return_value = {"id": "u_new", "email": "new@co.com"}
        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value="owner_123",
        ):
            result = await user_manager.create_user({
                "user_data": {"email": "new@co.com", "firstName": "New", "lastName": "User", "roles": ["ROLE_API_CONSUMER"]}
            })
        assert result["id"] == "u_new"
        create_call_data = mock_client.create_user.call_args[0][0]
        assert create_call_data["teamIds"] == ["test_team_id_456"]
        assert create_call_data["ownerId"] == "owner_123"

    @pytest.mark.asyncio
    async def test_create_user_with_only_a_top_level_name_is_refused(
        self, user_manager, mock_client
    ):
        """A bare name never produces a user: no email is invented from it."""
        mock_client.create_user.return_value = {"id": "u_auto"}
        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            with pytest.raises(ToolError):
                await user_manager.create_user({"name": "John Doe"})
        mock_client.create_user.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_user_missing_data_raises(self, user_manager):
        with pytest.raises(ToolError) as exc_info:
            await user_manager.create_user({})
        assert "user_data" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_create_user_skips_owner_id_when_not_available(self, user_manager, mock_client):
        """When REVENIUM_OWNER_ID is not set, ownerId is not added."""
        mock_client.create_user.return_value = {"id": "u_no_owner"}
        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            await user_manager.create_user({
                "user_data": {"email": "a@b.com", "firstName": "A", "lastName": "B", "roles": ["ROLE_API_CONSUMER"]}
            })
        create_call_data = mock_client.create_user.call_args[0][0]
        assert "ownerId" not in create_call_data


class TestUserManagerUpdate:

    @pytest.mark.asyncio
    async def test_update_user_missing_id_raises(self, user_manager):
        with pytest.raises(ToolError):
            await user_manager.update_user({"user_data": {"firstName": "X"}})

    @pytest.mark.asyncio
    async def test_update_user_missing_data_raises(self, user_manager):
        with pytest.raises(ToolError):
            await user_manager.update_user({"user_id": "u1"})

    @pytest.mark.asyncio
    async def test_update_user_delegates_to_handler(self, user_manager, mock_client):
        user_manager.update_handler.update_with_merge = AsyncMock(
            return_value={"id": "u1", "firstName": "Updated"}
        )
        user_manager.update_config_factory.get_config = MagicMock(return_value={"resource_type": "customers"})

        result = await user_manager.update_user(
            {"user_id": "u1", "user_data": {"firstName": "Updated"}}
        )
        assert result["firstName"] == "Updated"
        user_manager.update_handler.update_with_merge.assert_called_once()


class TestUserReportAuthoring:
    """BACK-6900: an administrator can find canAuthorReports, and it reaches the platform."""

    @pytest.mark.asyncio
    async def test_the_update_hint_names_report_authoring_and_what_it_does(self, user_manager):
        with pytest.raises(ToolError) as exc_info:
            await user_manager.update_user({"user_id": "u1"})
        examples = exc_info.value.examples
        assert "canAuthorReports" in examples["updatable_fields"]
        assert "Read Only" in examples["canAuthorReports"]
        assert "Account Administrators" in examples["canAuthorReports"]

    @pytest.mark.asyncio
    async def test_the_resource_data_description_names_report_authoring(self, customer_mgmt):
        description = (await customer_mgmt._get_input_schema())["properties"]["resource_data"]["description"]
        assert "canAuthorReports" in description
        assert "Read Only" in description

    @pytest.mark.asyncio
    async def test_a_create_sends_report_authoring_as_given(self, user_manager, mock_client):
        mock_client.create_user.return_value = {"id": "u_new"}
        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            await user_manager.create_user({
                "user_data": {
                    "email": "viewer@co.com",
                    "firstName": "View",
                    "lastName": "Er",
                    "roles": ["ROLE_READ_ONLY"],
                    "canAuthorReports": True,
                }
            })
        assert mock_client.create_user.call_args[0][0]["canAuthorReports"] is True

    @pytest.mark.asyncio
    async def test_an_update_sends_report_authoring_over_the_stored_value(self, user_manager, mock_client):
        stored = {
            "id": "u1",
            "email": "viewer@co.com",
            "firstName": "View",
            "lastName": "Er",
            "roles": ["ROLE_READ_ONLY"],
            "canAuthorReports": False,
        }
        mock_client.get_user_by_id.return_value = stored
        mock_client.update_user.return_value = {**stored, "canAuthorReports": True}

        await user_manager.update_user({"user_id": "u1", "user_data": {"canAuthorReports": True}})

        assert mock_client.update_user.call_args[0][1]["canAuthorReports"] is True

    @staticmethod
    def _capability_manager_reading_users(**users_read):
        from src.revenium_mcp_server.capability_manager.core import UnifiedCapabilityManager
        from src.revenium_mcp_server.capability_manager.factory import UCMIntegrationHelper

        client = MagicMock()
        client.get = AsyncMock(**users_read)
        return UCMIntegrationHelper(UnifiedCapabilityManager(client))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "path",
        ["users-read-refused", "no-read-only-user-yet", "hosted-without-capability-manager"],
    )
    async def test_get_capabilities_lists_the_read_only_role_and_report_authoring(self, path):
        if path == "users-read-refused":
            helper = self._capability_manager_reading_users(
                side_effect=ReveniumAPIError(
                    "HTTP 404",
                    status_code=404,
                    response_data={"error_data": {"status": 404, "error": "Not Found"}},
                )
            )
        elif path == "no-read-only-user-yet":
            helper = self._capability_manager_reading_users(
                return_value={"data": [{"role": "ROLE_TENANT_ADMIN"}, {"role": "ROLE_API_CONSUMER"}]}
            )
        else:
            helper = None

        text = (await CustomerManagement(ucm_helper=helper).handle_action("get_capabilities", {}))[0].text
        user_roles = text.split("## **Roles by Resource Type**")[1].split("### Subscribers")[0]
        user_fields = text.split("### Users\n**Required Fields**")[1].split("\n\n")[0]

        for role in ("ROLE_TENANT_ADMIN", "ROLE_API_CONSUMER", "ROLE_READ_ONLY"):
            assert f"- `{role}`" in user_roles
        assert "- `canAuthorReports`" in user_fields


class TestUserManagerDelete:

    @pytest.mark.asyncio
    async def test_delete_user_missing_id_raises(self, user_manager):
        with pytest.raises(ToolError):
            await user_manager.delete_user({})

    @pytest.mark.asyncio
    async def test_delete_user_succeeds(self, user_manager, mock_client):
        mock_client.delete_user.return_value = {"deleted": True}
        result = await user_manager.delete_user({"user_id": "u_del"})
        mock_client.delete_user.assert_called_once_with("u_del")


# ===========================================================================
# SubscriberManager Tests
# ===========================================================================


class TestSubscriberManagerListPagination:
    """Pagination boundary validation for SubscriberManager.list_subscribers (BACK-1146)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_args, bad_field",
        [
            ({"page": -1}, "page"),
            ({"size": 0}, "size"),
            ({"size": 101}, "size"),
        ],
    )
    async def test_list_subscribers_rejects_out_of_range_pagination(
        self, subscriber_manager, mock_client, bad_args, bad_field
    ):
        with pytest.raises(ToolError) as exc:
            await subscriber_manager.list_subscribers(bad_args)
        assert exc.value.field == bad_field
        mock_client.get_subscribers.assert_not_called()


class TestSubscriberManagerList:

    @pytest.mark.asyncio
    async def test_list_subscribers_returns_result(self, subscriber_manager, mock_client):
        mock_client._extract_embedded_data.return_value = [
            {"id": "s1", "subscriberId": "sub1", "email": "s@co.com"},
        ]
        mock_client._extract_pagination_info.return_value = {"totalPages": 1, "totalElements": 1}

        result = await subscriber_manager.list_subscribers({"page": 0, "size": 10})

        assert result["action"] == "list"
        assert result["resource_type"] == "subscribers"
        assert result["total_found"] == 1


class TestSubscriberManagerGet:

    @pytest.mark.asyncio
    async def test_get_subscriber_by_id(self, subscriber_manager, mock_client):
        mock_client.get_subscriber_by_id.return_value = {"id": "s1", "subscriberId": "sub1"}
        result = await subscriber_manager.get_subscriber({"subscriber_id": "s1"})
        assert result["id"] == "s1"

    @pytest.mark.asyncio
    async def test_get_subscriber_by_email(self, subscriber_manager, mock_client):
        mock_client.get_subscriber_by_email.return_value = {"id": "s2", "subscriberId": "sub2", "email": "s@b.com"}
        result = await subscriber_manager.get_subscriber({"email": "s@b.com"})
        assert result["email"] == "s@b.com"

    @pytest.mark.asyncio
    async def test_get_subscriber_missing_params_raises(self, subscriber_manager):
        with pytest.raises(ToolError):
            await subscriber_manager.get_subscriber({})

    @pytest.mark.asyncio
    async def test_get_subscriber_404_raises(self, subscriber_manager, mock_client):
        mock_client.get_subscriber_by_id.side_effect = ReveniumAPIError("Not found", status_code=404)
        with pytest.raises(ToolError) as exc_info:
            await subscriber_manager.get_subscriber({"subscriber_id": "bad"})
        assert "not found" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_get_subscriber_400_raises(self, subscriber_manager, mock_client):
        mock_client.get_subscriber_by_email.side_effect = ReveniumAPIError("Bad request", status_code=400)
        with pytest.raises(ToolError) as exc_info:
            await subscriber_manager.get_subscriber({"email": "bad"})
        assert "invalid" in str(exc_info.value).lower()


class TestSubscriberManagerLookup:
    """Test SubscriberManager.lookup_subscriber behavior (lookup-by-email)."""

    @pytest.mark.asyncio
    async def test_lookup_subscriber_success(self, subscriber_manager, mock_client):
        mock_client.lookup_subscriber_by_email.return_value = {
            "id": "s9", "subscriberId": "sub9", "email": "joao@acme.com"
        }
        result = await subscriber_manager.lookup_subscriber({"email": "joao@acme.com"})
        assert result["id"] == "s9"
        mock_client.lookup_subscriber_by_email.assert_called_once_with("joao@acme.com")

    @pytest.mark.asyncio
    async def test_lookup_subscriber_enhances_roles(self, subscriber_manager, mock_client):
        """Success result is passed through the subscriber enhancer (roles surfaced)."""
        mock_client.lookup_subscriber_by_email.return_value = {
            "id": "s9", "subscriberId": "sub9", "email": "joao@acme.com"
        }
        result = await subscriber_manager.lookup_subscriber({"email": "joao@acme.com"})
        assert result["roles"] == ["ROLE_API_CONSUMER"]

    @pytest.mark.asyncio
    async def test_lookup_subscriber_missing_email_raises(self, subscriber_manager, mock_client):
        with pytest.raises(ToolError) as exc_info:
            await subscriber_manager.lookup_subscriber({})
        assert "email" in str(exc_info.value).lower()
        mock_client.lookup_subscriber_by_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_lookup_subscriber_malformed_email_no_api_call(self, subscriber_manager, mock_client):
        with pytest.raises(ToolError) as exc_info:
            await subscriber_manager.lookup_subscriber({"email": "not-an-email"})
        assert "email" in str(exc_info.value).lower()
        mock_client.lookup_subscriber_by_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_lookup_subscriber_empty_domain_no_api_call(self, subscriber_manager, mock_client):
        with pytest.raises(ToolError):
            await subscriber_manager.lookup_subscriber({"email": "bob@"})
        mock_client.lookup_subscriber_by_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_lookup_subscriber_404_raises_not_found_naming_email(self, subscriber_manager, mock_client):
        mock_client.lookup_subscriber_by_email.side_effect = ReveniumAPIError(
            "Subscriber not found", status_code=404
        )
        with pytest.raises(ToolError) as exc_info:
            await subscriber_manager.lookup_subscriber({"email": "ghost@acme.com"})
        assert "not found" in str(exc_info.value).lower()
        assert "ghost@acme.com" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_lookup_subscriber_500_reraises(self, subscriber_manager, mock_client):
        mock_client.lookup_subscriber_by_email.side_effect = ReveniumAPIError(
            "Server error", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await subscriber_manager.lookup_subscriber({"email": "joao@acme.com"})


_MISSING = object()


class TestSubscriberManagerCreate:

    @pytest.mark.asyncio
    async def test_create_subscriber_missing_data_raises(self, subscriber_manager):
        with pytest.raises(ToolError):
            await subscriber_manager.create_subscriber({})

    @pytest.mark.asyncio
    async def test_create_subscriber_with_data(self, subscriber_manager, mock_client):
        mock_client.create_subscriber.return_value = {"id": "s_new", "subscriberId": "sub_new"}
        mock_client._extract_embedded_data.return_value = [{"id": "org_1"}]
        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value="owner_1",
        ):
            result = await subscriber_manager.create_subscriber({
                "subscriber_data": {
                    "email": "sub@co.com",
                    "firstName": "Sub",
                    "lastName": "User",
                    "organizationIds": ["org_1"],
                    "roles": ["ROLE_API_CONSUMER"],
                }
            })
        assert result["id"] == "s_new"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "organization_ids", [_MISSING, [], "org_acme", [""], [" "]]
    )
    @pytest.mark.parametrize(
        "listed_organizations",
        [
            [{"id": "OQNb1o0", "name": "UNCLASSIFIED"}],
            [
                {"id": "OQNb1o0", "name": "UNCLASSIFIED"},
                {"id": "org_acme", "name": "Acme"},
            ],
        ],
    )
    async def test_create_subscriber_without_organization_is_refused_not_guessed(
        self, customer_mgmt, mock_client, listed_organizations, organization_ids
    ):
        mock_client.get_organizations.return_value = {}
        mock_client._extract_embedded_data.return_value = listed_organizations
        mock_client.create_subscriber.return_value = {"id": "s1"}
        subscriber_data = {"email": "a.b@example.com", "firstName": "A", "lastName": "B"}
        if organization_ids is not _MISSING:
            subscriber_data["organizationIds"] = organization_ids
        with patch.object(customer_mgmt, "get_client", AsyncMock(return_value=mock_client)), patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            with pytest.raises(ToolError) as exc_info:
                await customer_mgmt.handle_action(
                    "create",
                    {"resource_type": "subscribers", "subscriber_data": subscriber_data},
                )
        message = exc_info.value.message
        assert exc_info.value.error_code == ErrorCodes.VALIDATION_ERROR
        assert "organizationIds" in message
        assert "resource_type='organizations'" in message
        assert "OQNb1o0" not in message
        assert "UNCLASSIFIED" not in message
        mock_client.create_subscriber.assert_not_awaited()
        mock_client.get_organizations.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_subscriber_with_explicit_organizations_sends_exactly_those(
        self, subscriber_manager, mock_client
    ):
        mock_client._extract_embedded_data.return_value = [
            {"id": "OQNb1o0", "name": "UNCLASSIFIED"}
        ]
        mock_client.create_subscriber.return_value = {"id": "s1"}
        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            await subscriber_manager.create_subscriber({
                "subscriber_data": {
                    "email": "a.b@example.com",
                    "firstName": "A",
                    "lastName": "B",
                    "organizationIds": ["org_acme"],
                }
            })
        sent = mock_client.create_subscriber.await_args.args[0]
        assert sent["organizationIds"] == ["org_acme"]

    @pytest.mark.asyncio
    async def test_create_subscriber_without_organizations_is_refused_before_any_request(
        self, customer_mgmt, mock_client
    ):
        with patch.object(customer_mgmt, "get_client", AsyncMock(return_value=mock_client)), patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            with pytest.raises(ToolError) as exc_info:
                await customer_mgmt.handle_action("create", {
                    "resource_type": "subscribers",
                    "subscriber_data": {"email": "sub@co.com", "firstName": "S", "lastName": "U"},
                })
            assert "organizationids" in str(exc_info.value).lower()
        mock_client.create_subscriber.assert_not_awaited()
        mock_client.get_organizations.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_subscriber_400_invalid_org_id(self, subscriber_manager, mock_client):
        """400 error with 'Failed to decode hashed Id' gives specific org ID error."""
        mock_client.create_subscriber.side_effect = ReveniumAPIError(
            "Failed to decode hashed Id: [bad_org_id]", status_code=400
        )
        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            with pytest.raises(ToolError) as exc_info:
                await subscriber_manager.create_subscriber({
                    "subscriber_data": {
                        "email": "sub@co.com", "firstName": "S", "lastName": "U",
                        "organizationIds": ["bad_org_id"], "roles": ["ROLE_API_CONSUMER"],
                    }
                })
            assert "invalid organization id" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_create_subscriber_400_generic(self, subscriber_manager, mock_client):
        """Generic 400 error gives general validation error."""
        mock_client.create_subscriber.side_effect = ReveniumAPIError(
            "Bad request", status_code=400
        )
        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            with pytest.raises(ToolError) as exc_info:
                await subscriber_manager.create_subscriber({
                    "subscriber_data": {
                        "email": "sub@co.com", "firstName": "S", "lastName": "U",
                        "organizationIds": ["org_1"], "roles": ["ROLE_API_CONSUMER"],
                    }
                })
            assert "invalid subscriber data" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_create_subscriber_404_raises(self, subscriber_manager, mock_client):
        mock_client.create_subscriber.side_effect = ReveniumAPIError("Not found", status_code=404)
        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            with pytest.raises(ToolError) as exc_info:
                await subscriber_manager.create_subscriber({
                    "subscriber_data": {
                        "email": "s@c.com", "firstName": "S", "lastName": "U",
                        "organizationIds": ["org_1"], "roles": ["ROLE_API_CONSUMER"],
                    }
                })
            assert "not found" in str(exc_info.value).lower()


class TestSubscriberManagerUpdate:

    @pytest.mark.asyncio
    async def test_update_subscriber_missing_id_raises(self, subscriber_manager):
        with pytest.raises(ToolError):
            await subscriber_manager.update_subscriber({"subscriber_data": {"firstName": "X"}})

    @pytest.mark.asyncio
    async def test_update_subscriber_missing_data_raises(self, subscriber_manager):
        with pytest.raises(ToolError):
            await subscriber_manager.update_subscriber({"subscriber_id": "s1"})

    @pytest.mark.asyncio
    async def test_update_subscriber_delegates_to_handler(self, subscriber_manager, mock_client):
        subscriber_manager.update_handler.update_with_merge = AsyncMock(
            return_value={"id": "s1", "subscriberId": "sub1", "firstName": "Updated"}
        )
        subscriber_manager.update_config_factory.get_config = MagicMock(return_value={})

        result = await subscriber_manager.update_subscriber(
            {"subscriber_id": "s1", "subscriber_data": {"firstName": "Updated"}}
        )
        assert result["firstName"] == "Updated"


class TestSubscriberManagerDelete:

    @pytest.mark.asyncio
    async def test_delete_subscriber_missing_id_raises(self, subscriber_manager):
        with pytest.raises(ToolError):
            await subscriber_manager.delete_subscriber({})

    @pytest.mark.asyncio
    async def test_delete_subscriber_succeeds(self, subscriber_manager, mock_client):
        mock_client.delete_subscriber.return_value = {"deleted": True}
        result = await subscriber_manager.delete_subscriber({"subscriber_id": "s_del"})
        mock_client.delete_subscriber.assert_called_once_with("s_del")


class TestSubscriberEnhanceResponse:

    def test_enhance_adds_roles_for_subscriber(self, subscriber_manager):
        """Adds ROLE_API_CONSUMER when subscriberId present and roles missing."""
        data = {"subscriberId": "sub_1", "email": "s@co.com"}
        result = subscriber_manager._enhance_subscriber_response(data)
        assert result["roles"] == ["ROLE_API_CONSUMER"]

    def test_enhance_preserves_existing_roles(self, subscriber_manager):
        """Does not overwrite existing roles."""
        data = {"subscriberId": "sub_1", "roles": ["ROLE_CUSTOM"]}
        result = subscriber_manager._enhance_subscriber_response(data)
        assert result["roles"] == ["ROLE_CUSTOM"]

    def test_enhance_skips_when_no_subscriber_id(self, subscriber_manager):
        """Does not add roles when subscriberId is not present."""
        data = {"email": "s@co.com"}
        result = subscriber_manager._enhance_subscriber_response(data)
        assert "roles" not in result

    def test_enhance_skips_non_dict(self, subscriber_manager):
        """Returns non-dict data unchanged."""
        result = subscriber_manager._enhance_subscriber_response("not a dict")
        assert result == "not a dict"


# ===========================================================================
# OrganizationManager Tests
# ===========================================================================


class TestOrganizationManagerListPagination:
    """Pagination boundary validation for OrganizationManager.list_organizations (BACK-1146)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_args, bad_field",
        [
            ({"page": -1}, "page"),
            ({"size": 0}, "size"),
            ({"size": 101}, "size"),
        ],
    )
    async def test_list_organizations_rejects_out_of_range_pagination(
        self, org_manager, mock_client, bad_args, bad_field
    ):
        with pytest.raises(ToolError) as exc:
            await org_manager.list_organizations(bad_args)
        assert exc.value.field == bad_field
        mock_client.get_organizations.assert_not_called()


class TestOrganizationManagerList:

    @pytest.mark.asyncio
    async def test_list_organizations(self, org_manager, mock_client):
        mock_client._extract_embedded_data.return_value = [{"id": "o1", "name": "Org A"}]
        mock_client._extract_pagination_info.return_value = {"totalPages": 1, "totalElements": 1}

        result = await org_manager.list_organizations({})

        assert result["action"] == "list"
        assert result["resource_type"] == "organizations"
        assert result["total_found"] == 1


class TestOrganizationManagerGet:

    @pytest.mark.asyncio
    async def test_get_org_missing_id_raises(self, org_manager):
        with pytest.raises(ToolError):
            await org_manager.get_organization({})

    @pytest.mark.asyncio
    async def test_get_org_returns_data(self, org_manager, mock_client):
        mock_client.get_organization_by_id.return_value = {"id": "o1", "name": "Org A"}
        result = await org_manager.get_organization({"organization_id": "o1"})
        assert result["id"] == "o1"

    @pytest.mark.asyncio
    async def test_get_org_404_raises(self, org_manager, mock_client):
        mock_client.get_organization_by_id.side_effect = ReveniumAPIError("Not found", status_code=404)
        with pytest.raises(ToolError) as exc_info:
            await org_manager.get_organization({"organization_id": "bad"})
        assert "not found" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_get_org_400_raises(self, org_manager, mock_client):
        mock_client.get_organization_by_id.side_effect = ReveniumAPIError("Bad", status_code=400)
        with pytest.raises(ToolError) as exc_info:
            await org_manager.get_organization({"organization_id": "!!!"})
        assert "invalid" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_get_org_500_reraises(self, org_manager, mock_client):
        mock_client.get_organization_by_id.side_effect = ReveniumAPIError("Error", status_code=500)
        with pytest.raises(ReveniumAPIError):
            await org_manager.get_organization({"organization_id": "o1"})


class TestOrganizationManagerCreate:

    @pytest.mark.asyncio
    async def test_create_org_missing_data_raises(self, org_manager):
        with pytest.raises(ToolError):
            await org_manager.create_organization({})

    @pytest.mark.asyncio
    async def test_create_org_auto_populates_fields(self, org_manager, mock_client):
        """Auto-populates tenantId and metadata; parentId is not auto-populated."""
        mock_client.create_organization.return_value = {"id": "o_new", "name": "New Org"}
        result = await org_manager.create_organization({
            "organization_data": {"name": "New Org"}
        })
        create_data = mock_client.create_organization.call_args[0][0]
        assert create_data["tenantId"] == "test_tenant_id"
        assert "parentId" not in create_data
        assert create_data["metadata"] == ""

    @pytest.mark.asyncio
    async def test_create_org_without_a_known_account_is_refused_before_sending(
        self, org_manager, mock_client
    ):
        mock_client.auth_config.tenant_id = None

        with pytest.raises(ToolError) as refusal:
            await org_manager.create_organization({"organization_data": {"name": "New Org"}})

        assert refusal.value.error_code == ErrorCodes.MISSING_PARAMETER
        assert "resource_data.tenantId" in refusal.value.message
        assert "REVENIUM_TENANT_ID" in refusal.value.message
        assert "test_team_id_456" not in refusal.value.message
        mock_client.create_organization.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_org_without_a_known_account_sends_the_one_the_data_names(
        self, org_manager, mock_client
    ):
        mock_client.auth_config.tenant_id = None
        mock_client.create_organization.return_value = {"id": "o_new"}

        await org_manager.create_organization(
            {"organization_data": {"name": "New Org", "tenantId": "named_tenant"}}
        )

        assert mock_client.create_organization.call_args[0][0]["tenantId"] == "named_tenant"


class TestOrganizationManagerUpdate:

    @pytest.mark.asyncio
    async def test_update_org_missing_id_raises(self, org_manager):
        with pytest.raises(ToolError):
            await org_manager.update_organization({"organization_data": {"name": "X"}})

    @pytest.mark.asyncio
    async def test_update_org_missing_data_raises(self, org_manager):
        with pytest.raises(ToolError):
            await org_manager.update_organization({"organization_id": "o1"})

    @pytest.mark.asyncio
    async def test_update_org_delegates_to_handler(self, org_manager, mock_client):
        org_manager.update_handler.update_with_merge = AsyncMock(
            return_value={"id": "o1", "name": "Updated"}
        )
        org_manager.update_config_factory.get_config = MagicMock(return_value={})
        result = await org_manager.update_organization(
            {"organization_id": "o1", "organization_data": {"name": "Updated"}}
        )
        assert result["name"] == "Updated"


class TestOrganizationManagerDelete:

    @pytest.mark.asyncio
    async def test_delete_org_missing_id_raises(self, org_manager):
        with pytest.raises(ToolError):
            await org_manager.delete_organization({})

    @pytest.mark.asyncio
    async def test_delete_org_succeeds(self, org_manager, mock_client):
        mock_client.delete_organization.return_value = {"deleted": True}
        await org_manager.delete_organization({"organization_id": "o_del"})
        mock_client.delete_organization.assert_called_once_with("o_del")


# ===========================================================================
# TeamManager Tests
# ===========================================================================


class TestTeamManagerListPagination:
    """Pagination boundary validation for TeamManager.list_teams (BACK-1146)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_args, bad_field",
        [
            ({"page": -1}, "page"),
            ({"size": 0}, "size"),
            ({"size": 101}, "size"),
        ],
    )
    async def test_list_teams_rejects_out_of_range_pagination(
        self, team_manager, mock_client, bad_args, bad_field
    ):
        with pytest.raises(ToolError) as exc:
            await team_manager.list_teams(bad_args)
        assert exc.value.field == bad_field
        mock_client.get_teams.assert_not_called()


class TestTeamManagerList:

    @pytest.mark.asyncio
    async def test_list_teams(self, team_manager, mock_client):
        mock_client._extract_embedded_data.return_value = [{"id": "t1", "name": "Team A"}]
        mock_client._extract_pagination_info.return_value = {"totalPages": 1, "totalElements": 1}
        result = await team_manager.list_teams({})
        assert result["action"] == "list"
        assert result["resource_type"] == "teams"


class TestTeamManagerGet:

    @pytest.mark.asyncio
    async def test_get_team_missing_id_raises(self, team_manager):
        with pytest.raises(ToolError):
            await team_manager.get_team({})

    @pytest.mark.asyncio
    async def test_get_team_returns_data(self, team_manager, mock_client):
        mock_client.get_team_by_id.return_value = {"id": "t1", "name": "Team A"}
        result = await team_manager.get_team({"team_id": "t1"})
        assert result["id"] == "t1"

    @pytest.mark.asyncio
    async def test_get_team_404_raises(self, team_manager, mock_client):
        mock_client.get_team_by_id.side_effect = ReveniumAPIError("Not found", status_code=404)
        with pytest.raises(ToolError):
            await team_manager.get_team({"team_id": "bad"})

    @pytest.mark.asyncio
    async def test_get_team_400_raises(self, team_manager, mock_client):
        mock_client.get_team_by_id.side_effect = ReveniumAPIError("Bad", status_code=400)
        with pytest.raises(ToolError):
            await team_manager.get_team({"team_id": "!!!"})

    @pytest.mark.asyncio
    async def test_get_team_500_reraises(self, team_manager, mock_client):
        mock_client.get_team_by_id.side_effect = ReveniumAPIError("Error", status_code=500)
        with pytest.raises(ReveniumAPIError):
            await team_manager.get_team({"team_id": "t1"})


class TestTeamManagerCreate:

    @pytest.mark.asyncio
    async def test_create_team_missing_data_raises(self, team_manager):
        with pytest.raises(ToolError):
            await team_manager.create_team({})

    @pytest.mark.asyncio
    async def test_create_team_with_data(self, team_manager, mock_client):
        mock_client.create_team.return_value = {"id": "t_new", "name": "Dev Team"}
        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value="owner_1",
        ):
            result = await team_manager.create_team({
                "team_data": {"name": "Dev Team"}
            })
        create_data = mock_client.create_team.call_args[0][0]
        assert create_data["teamId"] == "test_team_id_456"
        assert create_data["ownerId"] == "owner_1"

    @pytest.mark.asyncio
    async def test_create_team_names_the_servers_account(self, team_manager, mock_client):
        mock_client.create_team.return_value = {"id": "t_new"}

        await team_manager.create_team({"team_data": {"name": "Dev Team"}})

        assert mock_client.create_team.call_args[0][0]["tenantId"] == "test_tenant_id"

    @pytest.mark.asyncio
    async def test_create_team_keeps_an_account_the_data_names(self, team_manager, mock_client):
        mock_client.create_team.return_value = {"id": "t_new"}

        await team_manager.create_team(
            {"team_data": {"name": "Dev Team", "tenantId": "other_tenant"}}
        )

        assert mock_client.create_team.call_args[0][0]["tenantId"] == "other_tenant"

    @pytest.mark.asyncio
    async def test_create_team_without_a_known_account_is_refused_before_sending(
        self, team_manager, mock_client
    ):
        mock_client.auth_config.tenant_id = None

        with pytest.raises(ToolError) as refusal:
            await team_manager.create_team({"team_data": {"name": "Dev Team"}})

        message = refusal.value.message
        assert refusal.value.error_code == ErrorCodes.MISSING_PARAMETER
        assert "resource_data.tenantId" in message
        assert "REVENIUM_TENANT_ID" in message
        assert "Nothing was sent." in message
        assert "test_team_id_456" not in message
        mock_client.create_team.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_team_without_a_known_account_sends_the_one_the_data_names(
        self, team_manager, mock_client
    ):
        mock_client.auth_config.tenant_id = None
        mock_client.create_team.return_value = {"id": "t_new"}

        await team_manager.create_team(
            {"team_data": {"name": "Dev Team", "tenantId": "named_tenant"}}
        )

        assert mock_client.create_team.call_args[0][0]["tenantId"] == "named_tenant"

    @pytest.mark.asyncio
    async def test_a_refused_team_create_keeps_the_platform_answer_and_says_who_may_create_one(
        self, team_manager, mock_client
    ):
        mock_client.create_team.side_effect = ReveniumAPIError(
            "HTTP 403: Access Denied", status_code=403
        )

        with pytest.raises(ToolError) as refusal:
            await team_manager.create_team({"team_data": {"name": "Dev Team"}})

        message = refusal.value.message
        assert message.startswith("The platform refused to create the team (HTTP 403: Access Denied)")
        assert "Insufficient permissions" not in message
        assert "ROLE_TENANT_ADMIN" in message
        assert "ROLE_ORG_ADMIN" in message
        assert "read-only login cannot create one" in message
        assert "account 'test_tenant_id'" in message
        assert "Nothing was created." in message
        assert "refusing the API key itself" in message
        assert refusal.value.error_code == ErrorCodes.API_AUTHORIZATION
        assert any("ROLE_TENANT_ADMIN" in step for step in refusal.value.suggestions)
        assert not any("tenantId" in step for step in refusal.value.suggestions)

    @pytest.mark.asyncio
    async def test_a_coded_team_create_refusal_names_its_code_and_not_the_key(
        self, team_manager, mock_client
    ):
        mock_client.create_team.side_effect = ReveniumAPIError(
            "HTTP 403: Access Denied",
            status_code=403,
            response_data={"error_data": {"code": "FORBIDDEN", "message": "Access Denied"}},
        )

        with pytest.raises(ToolError) as refusal:
            await team_manager.create_team({"team_data": {"name": "Dev Team"}})

        message = refusal.value.message
        assert message.startswith(
            "The platform refused to create the team (HTTP 403, code FORBIDDEN: Access Denied)"
        )
        assert "ROLE_TENANT_ADMIN" in message
        assert "API key itself" not in message

    @pytest.mark.asyncio
    async def test_a_refusal_of_a_named_account_suggests_leaving_it_out(
        self, team_manager, mock_client
    ):
        mock_client.create_team.side_effect = ReveniumAPIError(
            "HTTP 403: Access Denied", status_code=403
        )

        with pytest.raises(ToolError) as refusal:
            await team_manager.create_team(
                {"team_data": {"name": "Dev Team", "tenantId": "other_tenant"}}
            )

        assert "account 'other_tenant'" in refusal.value.message
        assert any(
            "'other_tenant'" in step and "leave tenantId out" in step
            for step in refusal.value.suggestions
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("team_data", [{"name": "Dev"}, {"name": "Dev", "tenantId": "other"}])
    @pytest.mark.parametrize(
        "platform_text", ["API key is suspended", "API key has expired", "Insufficient API key scope"]
    )
    async def test_a_key_refusal_is_told_as_a_key_refusal(
        self, team_manager, mock_client, platform_text, team_data
    ):
        mock_client.create_team.side_effect = ReveniumAPIError(
            f"HTTP 403: {platform_text}",
            status_code=403,
            response_data={"error_data": {"message": platform_text}},
        )

        with pytest.raises(ToolError) as refusal:
            await team_manager.create_team({"team_data": dict(team_data)})

        message = refusal.value.message
        assert message.startswith(
            f"The platform refused to create the team because of the API key (HTTP 403: {platform_text})"
        )
        assert "Nothing was created." in message
        assert "ROLE_TENANT_ADMIN" not in message
        assert not any("tenantId" in step for step in refusal.value.suggestions)
        assert refusal.value.error_code == ErrorCodes.API_AUTHENTICATION

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "platform_text",
        [
            "Creating a team is outside the scope of your role",
            "Your role assignment has expired",
            "Your access to this account is suspended",
        ],
    )
    async def test_a_role_refusal_that_shares_a_word_with_a_key_refusal_stays_a_role_refusal(
        self, team_manager, mock_client, platform_text
    ):
        mock_client.create_team.side_effect = ReveniumAPIError(
            f"HTTP 403: {platform_text}",
            status_code=403,
            response_data={"error_data": {"message": platform_text}},
        )

        with pytest.raises(ToolError) as refusal:
            await team_manager.create_team({"team_data": {"name": "Dev Team"}})

        message = refusal.value.message
        assert message.startswith(f"The platform refused to create the team (HTTP 403: {platform_text})")
        assert "ROLE_TENANT_ADMIN" in message
        assert "because of the API key" not in message
        assert refusal.value.error_code == ErrorCodes.API_AUTHORIZATION

    @pytest.mark.asyncio
    async def test_a_team_create_server_error_is_not_read_as_a_refusal(
        self, team_manager, mock_client
    ):
        mock_client.create_team.side_effect = ReveniumAPIError("Boom", status_code=500)

        with pytest.raises(ReveniumAPIError):
            await team_manager.create_team({"team_data": {"name": "Dev Team"}})


class TestTeamCreatePreview:

    @pytest.mark.asyncio
    async def test_the_preview_says_the_platform_decides_and_on_what(
        self, customer_mgmt, mock_client
    ):
        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
        ):
            result = await customer_mgmt.handle_action(
                "create",
                {"resource_type": "teams", "resource_data": {"name": "Dev"}, "dry_run": True},
            )

        text = result[0].text
        assert "Would create team" not in text
        assert "Would send a create for this team in account 'test_tenant_id'" in text
        assert "The platform decides whether the team is created." in text
        assert "ROLE_TENANT_ADMIN" in text
        assert "Any other login gets 403" in text
        assert '"name": "Dev"' in text
        mock_client.create_team.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_organization_preview_is_unchanged(self, customer_mgmt, mock_client):
        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
        ):
            result = await customer_mgmt.handle_action(
                "create",
                {"resource_type": "organizations", "resource_data": {"name": "Acme"}, "dry_run": True},
            )

        assert "Would create organization:" in result[0].text
        assert "The platform decides" not in result[0].text

    @pytest.mark.asyncio
    async def test_a_team_preview_shares_the_frame_of_every_other_preview(
        self, customer_mgmt, mock_client
    ):
        async def preview(resource_type):
            with patch.object(
                customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
            ):
                result = await customer_mgmt.handle_action(
                    "create",
                    {"resource_type": resource_type, "resource_data": {"name": "Acme"}, "dry_run": True},
                )
            return result[0].text.split("\n")

        def frame(lines):
            shared = ("**Auto-Generate Mode:**", "**Dry Run:**", "**Tip:**")
            return [lines[0]] + [line for line in lines if line.startswith(shared)]

        team, organization = await preview("teams"), await preview("organizations")

        assert frame(team) == frame(organization)
        assert len(frame(team)) == 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type", ["teams", "organizations"])
    async def test_a_preview_without_a_known_account_is_refused(
        self, customer_mgmt, mock_client, resource_type
    ):
        mock_client.auth_config.tenant_id = None
        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
        ):
            with pytest.raises(ToolError) as refusal:
                await customer_mgmt.handle_action(
                    "create",
                    {"resource_type": resource_type, "resource_data": {"name": "Dev"}, "dry_run": True},
                )

        assert refusal.value.error_code == ErrorCodes.MISSING_PARAMETER
        assert "resource_data.tenantId" in refusal.value.message


class TestTeamCreateRefusalThroughTheTool:

    async def _refusal_text(self, mock_client, resource_data):
        mock_client.create_team.side_effect = ReveniumAPIError(
            "HTTP 403: Access Denied", status_code=403
        )
        with patch.object(
            CustomerManagement, "get_client", new_callable=AsyncMock, return_value=mock_client
        ):
            with pytest.raises(ToolError) as refusal:
                await standardized_tool_execution(
                    "manage_customers",
                    "create",
                    {"resource_type": "teams", "resource_data": resource_data},
                    CustomerManagement,
                )
        return refusal.value.message

    @pytest.mark.asyncio
    async def test_the_caller_reads_the_platform_answer_and_the_recovery_step(self, mock_client):
        text = await self._refusal_text(mock_client, {"name": "Dev"})

        assert text.startswith("The platform refused to create the team (HTTP 403: Access Denied)")
        assert "**Suggestions**:\n1. Ask someone with ROLE_TENANT_ADMIN" in text
        assert "leave tenantId out" not in text

    @pytest.mark.asyncio
    async def test_the_caller_who_named_an_account_reads_how_to_correct_it(self, mock_client):
        text = await self._refusal_text(mock_client, {"name": "Dev", "tenantId": "other_tenant"})

        assert "2. resource_data set tenantId to 'other_tenant'" in text
        assert "leave tenantId out" in text


class TestTeamManagerUpdate:

    @pytest.mark.asyncio
    async def test_update_team_missing_id_raises(self, team_manager):
        with pytest.raises(ToolError):
            await team_manager.update_team({"team_data": {"name": "X"}})

    @pytest.mark.asyncio
    async def test_update_team_missing_data_raises(self, team_manager):
        with pytest.raises(ToolError):
            await team_manager.update_team({"team_id": "t1"})


class TestTeamManagerDelete:

    @pytest.mark.asyncio
    async def test_delete_team_missing_id_raises(self, team_manager):
        with pytest.raises(ToolError):
            await team_manager.delete_team({})

    @pytest.mark.asyncio
    async def test_delete_team_succeeds(self, team_manager, mock_client):
        mock_client.delete_team.return_value = {"deleted": True}
        await team_manager.delete_team({"team_id": "t_del"})
        mock_client.delete_team.assert_called_once_with("t_del")


class TestTeamMarketplaceSettingsRead:
    """TeamManager.get_marketplace_settings."""

    @pytest.mark.asyncio
    async def test_missing_team_id_raises_without_api_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.get_marketplace_settings({})
        assert exc.value.field == "team_id"
        mock_client.get_team_marketplace_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_current_names(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["acme-internal", "revenium-tools"]
        }
        result = await team_manager.get_marketplace_settings({"team_id": "jR2kmLs"})
        assert result["team_id"] == "jR2kmLs"
        assert result["internalMarketplaceNames"] == ["acme-internal", "revenium-tools"]
        assert result["total_found"] == 2
        mock_client.get_team_marketplace_settings.assert_called_once_with("jR2kmLs")

    @pytest.mark.asyncio
    async def test_missing_field_normalizes_to_empty_list(self, team_manager, mock_client):
        """The read schema marks the array required, but an unconfigured team can omit it."""
        mock_client.get_team_marketplace_settings.return_value = {}
        result = await team_manager.get_marketplace_settings({"team_id": "jR2kmLs"})
        assert result["internalMarketplaceNames"] == []
        assert result["total_found"] == 0

    @pytest.mark.asyncio
    async def test_403_maps_to_authorization_error(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.get_marketplace_settings({"team_id": "jR2kmLs"})
        assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION

    @pytest.mark.asyncio
    async def test_404_maps_to_not_found(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.side_effect = ReveniumAPIError(
            "Not found", status_code=404
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.get_marketplace_settings({"team_id": "bad"})
        assert exc.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND

    @pytest.mark.asyncio
    async def test_409_maps_to_conflict_error(self, team_manager, mock_client):
        """The only concurrency signal the endpoint documents must stay actionable."""
        mock_client.get_team_marketplace_settings.side_effect = ReveniumAPIError(
            "Conflict", status_code=409
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.get_marketplace_settings({"team_id": "jR2kmLs"})
        assert exc.value.error_code == ErrorCodes.RESOURCE_CONFLICT
        assert "changed concurrently" in exc.value.message
        assert "get_marketplace_settings(team_id='jR2kmLs')" in exc.value.suggestions[0]

    @pytest.mark.asyncio
    async def test_500_reraises(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.side_effect = ReveniumAPIError(
            "Boom", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await team_manager.get_marketplace_settings({"team_id": "jR2kmLs"})

    @pytest.mark.asyncio
    async def test_empty_echo_and_omitted_field_read_the_same(self, team_manager, mock_client):
        """On a read there is no difference: neither shape names an internal marketplace."""
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": []
        }
        from_empty = await team_manager.get_marketplace_settings({"team_id": "jR2kmLs"})

        mock_client.get_team_marketplace_settings.return_value = {}
        from_omitted = await team_manager.get_marketplace_settings({"team_id": "jR2kmLs"})

        assert from_empty["internalMarketplaceNames"] == []
        assert from_omitted["internalMarketplaceNames"] == []


class TestTeamMarketplaceSettingsUpdate:
    """TeamManager.update_marketplace_settings — the read-then-merge write path."""

    @pytest.mark.asyncio
    async def test_missing_team_id_raises_without_api_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_marketplace_settings(
                {"marketplace_names": ["acme-internal"]}
            )
        assert exc.value.field == "team_id"
        mock_client.get_team_marketplace_settings.assert_not_called()
        mock_client.update_team_marketplace_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_names_raises_without_api_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_marketplace_settings({"team_id": "jR2kmLs"})
        assert exc.value.field == "marketplace_names"
        mock_client.get_team_marketplace_settings.assert_not_called()
        mock_client.update_team_marketplace_settings.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_names", ["acme-internal", {"name": "acme"}, 7])
    async def test_non_list_names_rejected(self, team_manager, mock_client, bad_names):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_marketplace_settings(
                {"team_id": "jR2kmLs", "marketplace_names": bad_names}
            )
        assert exc.value.field == "marketplace_names"
        mock_client.update_team_marketplace_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_blank_entry_rejected(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_marketplace_settings(
                {"team_id": "jR2kmLs", "marketplace_names": ["acme-internal", "  "]}
            )
        assert exc.value.field == "marketplace_names"
        mock_client.update_team_marketplace_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_list_rejected_for_add(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_marketplace_settings(
                {"team_id": "jR2kmLs", "marketplace_names": []}
            )
        assert exc.value.field == "marketplace_names"
        mock_client.update_team_marketplace_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_unknown_operation_rejected(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_marketplace_settings({
                "team_id": "jR2kmLs",
                "marketplace_names": ["acme-internal"],
                "operation": "merge",
            })
        assert exc.value.field == "operation"
        mock_client.update_team_marketplace_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_add_merges_with_current_list(self, team_manager, mock_client):
        """A bare PUT would drop the existing names, so add must send the union."""
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["revenium-tools"]
        }
        mock_client.update_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["revenium-tools", "acme-internal"]
        }

        result = await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": ["acme-internal"],
        })

        mock_client.get_team_marketplace_settings.assert_called_once_with("jR2kmLs")
        sent_team_id, sent_payload = mock_client.update_team_marketplace_settings.call_args[0]
        assert sent_team_id == "jR2kmLs"
        assert sent_payload == {
            "internalMarketplaceNames": ["revenium-tools", "acme-internal"]
        }
        assert result["operation"] == "add"
        assert result["previous_internalMarketplaceNames"] == ["revenium-tools"]
        assert result["added"] == ["acme-internal"]
        assert result["removed"] == []

    @pytest.mark.asyncio
    async def test_add_is_idempotent(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["acme-internal"]
        }
        mock_client.update_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["acme-internal"]
        }

        result = await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": ["acme-internal"],
        })

        sent_payload = mock_client.update_team_marketplace_settings.call_args[0][1]
        assert sent_payload == {"internalMarketplaceNames": ["acme-internal"]}
        assert result["added"] == []
        assert result["removed"] == []

    @pytest.mark.asyncio
    async def test_remove_subtracts_from_current_list(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["acme-internal", "revenium-tools"]
        }
        mock_client.update_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["revenium-tools"]
        }

        result = await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": ["acme-internal"],
            "operation": "remove",
        })

        sent_payload = mock_client.update_team_marketplace_settings.call_args[0][1]
        assert sent_payload == {"internalMarketplaceNames": ["revenium-tools"]}
        assert result["removed"] == ["acme-internal"]
        assert result["added"] == []

    @pytest.mark.asyncio
    async def test_replace_overwrites_and_reports_losses(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["acme-internal", "revenium-tools"]
        }
        mock_client.update_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["only-this"]
        }

        result = await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": ["only-this"],
            "operation": "replace",
        })

        sent_payload = mock_client.update_team_marketplace_settings.call_args[0][1]
        assert sent_payload == {"internalMarketplaceNames": ["only-this"]}
        assert result["added"] == ["only-this"]
        assert set(result["removed"]) == {"acme-internal", "revenium-tools"}

    @pytest.mark.asyncio
    async def test_replace_allows_clearing_the_list(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["acme-internal"]
        }
        mock_client.update_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": []
        }

        result = await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": [],
            "operation": "replace",
        })

        sent_payload = mock_client.update_team_marketplace_settings.call_args[0][1]
        assert sent_payload == {"internalMarketplaceNames": []}
        assert result["internalMarketplaceNames"] == []
        assert result["removed"] == ["acme-internal"]

    @pytest.mark.asyncio
    async def test_duplicate_names_deduped_before_put(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": []
        }
        mock_client.update_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["acme-internal"]
        }

        await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": ["acme-internal", "acme-internal"],
            "operation": "replace",
        })

        sent_payload = mock_client.update_team_marketplace_settings.call_args[0][1]
        assert sent_payload == {"internalMarketplaceNames": ["acme-internal"]}

    @pytest.mark.asyncio
    async def test_response_surfaces_reclassification_warning(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": []
        }
        mock_client.update_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["acme-internal"]
        }

        result = await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": ["acme-internal"],
        })

        assert result["reclassification_warning"] == MARKETPLACE_RECLASSIFICATION_NOTE
        assert "THIRD_PARTY" in result["reclassification_warning"]

    @pytest.mark.asyncio
    async def test_put_403_maps_to_authorization_error(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": []
        }
        mock_client.update_team_marketplace_settings.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )

        with pytest.raises(ToolError) as exc:
            await team_manager.update_marketplace_settings({
                "team_id": "jR2kmLs",
                "marketplace_names": ["acme-internal"],
            })

        assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION
        assert exc.value.field == "team_id"

    @pytest.mark.asyncio
    async def test_put_500_reraises(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": []
        }
        mock_client.update_team_marketplace_settings.side_effect = ReveniumAPIError(
            "Boom", status_code=500
        )

        with pytest.raises(ReveniumAPIError):
            await team_manager.update_marketplace_settings({
                "team_id": "jR2kmLs",
                "marketplace_names": ["acme-internal"],
            })

    @pytest.mark.asyncio
    async def test_put_409_maps_to_conflict_error(self, team_manager, mock_client):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": []
        }
        mock_client.update_team_marketplace_settings.side_effect = ReveniumAPIError(
            "Conflict", status_code=409
        )

        with pytest.raises(ToolError) as exc:
            await team_manager.update_marketplace_settings({
                "team_id": "jR2kmLs",
                "marketplace_names": ["acme-internal"],
            })

        assert exc.value.error_code == ErrorCodes.RESOURCE_CONFLICT
        assert "re-read" in exc.value.message

    @pytest.mark.asyncio
    async def test_falls_back_to_sent_list_when_response_omits_it(
        self, team_manager, mock_client
    ):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": []
        }
        mock_client.update_team_marketplace_settings.return_value = {}

        result = await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": ["acme-internal"],
        })

        assert result["internalMarketplaceNames"] == ["acme-internal"]
        # An absent field says nothing about the stored state, so it is not a divergence.
        assert "divergence_warning" not in result

    @pytest.mark.asyncio
    async def test_empty_echo_is_reported_instead_of_the_sent_list(
        self, team_manager, mock_client
    ):
        """An echoed empty list is a real end state, not a missing field to paper over."""
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["revenium-tools"]
        }
        mock_client.update_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": []
        }

        result = await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": ["acme-internal"],
        })

        assert result["requested_internalMarketplaceNames"] == [
            "revenium-tools",
            "acme-internal",
        ]
        assert result["internalMarketplaceNames"] == []
        assert result["divergence_warning"] == MARKETPLACE_DIVERGENCE_NOTE
        assert result["unexpectedly_absent"] == ["revenium-tools", "acme-internal"]
        assert result["unexpectedly_present"] == []

    @pytest.mark.asyncio
    async def test_divergent_echo_surfaces_the_interleaved_names(
        self, team_manager, mock_client
    ):
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": []
        }
        mock_client.update_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["acme-internal", "added-elsewhere"]
        }

        result = await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": ["acme-internal"],
        })

        assert result["internalMarketplaceNames"] == ["acme-internal", "added-elsewhere"]
        assert result["divergence_warning"] == MARKETPLACE_DIVERGENCE_NOTE
        assert result["unexpectedly_present"] == ["added-elsewhere"]
        assert result["unexpectedly_absent"] == []

    @pytest.mark.asyncio
    async def test_reordered_echo_is_not_a_divergence(self, team_manager, mock_client):
        """The upstream array is a set, so ordering alone is not evidence of a lost update."""
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["acme-internal", "revenium-tools"]
        }
        mock_client.update_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["revenium-tools", "acme-internal"]
        }

        result = await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": ["acme-internal", "revenium-tools"],
            "operation": "replace",
        })

        assert "divergence_warning" not in result

    @pytest.mark.asyncio
    async def test_matching_echo_still_carries_the_concurrency_note(
        self, team_manager, mock_client
    ):
        """The endpoint has no version or ETag, so the caveat rides on every response."""
        mock_client.get_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": []
        }
        mock_client.update_team_marketplace_settings.return_value = {
            "internalMarketplaceNames": ["acme-internal"]
        }

        result = await team_manager.update_marketplace_settings({
            "team_id": "jR2kmLs",
            "marketplace_names": ["acme-internal"],
        })

        assert result["concurrency_note"] == MARKETPLACE_CONCURRENCY_NOTE
        assert "divergence_warning" not in result


# ===========================================================================
# Team PR-Health Settings Tests
# ===========================================================================


class TestTeamPrHealthSettingsRead:
    """TeamManager.get_pr_health_settings."""

    @pytest.mark.asyncio
    async def test_renders_where_counts_start_without_a_team_cutoff(self, team_manager, mock_client):
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
            "cutoffDate": None,
            "cutoffDateIsDefault": True,
            "defaultCutoffDate": "2025-01-20",
            "defaultCountsSince": "2026-04-16",
        }

        result = await team_manager.get_pr_health_settings({"team_id": "jR2kmLs"})

        assert result.get("defaultCountsSince") == "2026-04-16"
        assert "null for no cutoff" not in result["field_semantics"]
        assert "defaultCountsSince" in result["field_semantics"]

    @pytest.mark.asyncio
    async def test_missing_team_id_raises_before_any_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.get_pr_health_settings({})
        assert exc.value.field == "team_id"
        mock_client.get_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_the_effective_thresholds(self, team_manager, mock_client):
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }

        result = await team_manager.get_pr_health_settings({"team_id": "jR2kmLs"})

        assert result["team_id"] == "jR2kmLs"
        assert result["agingDays"] == 14
        assert result["rottingDays"] == 30
        mock_client.get_team_pr_health_settings.assert_called_once_with("jR2kmLs")

    @pytest.mark.asyncio
    async def test_states_the_thresholds_measure_inactivity(self, team_manager, mock_client):
        """Relabelling inactivity as age inverts the signal, so the read says which it is."""
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        result = await team_manager.get_pr_health_settings({"team_id": "jR2kmLs"})
        assert result["semantics"] == PR_HEALTH_SEMANTICS_NOTE
        assert "INACTIVITY" in PR_HEALTH_SEMANTICS_NOTE

    @pytest.mark.asyncio
    async def test_absent_threshold_reads_as_none_not_a_fabricated_default(
        self, team_manager, mock_client
    ):
        """The 14/30 defaults are the server's; inventing them client-side would
        report a threshold the platform never confirmed."""
        mock_client.get_team_pr_health_settings.return_value = {"agingDays": 14}

        result = await team_manager.get_pr_health_settings({"team_id": "jR2kmLs"})

        assert result["agingDays"] == 14
        assert result["rottingDays"] is None

    @pytest.mark.asyncio
    async def test_403_maps_to_authorization_error(self, team_manager, mock_client):
        mock_client.get_team_pr_health_settings.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.get_pr_health_settings({"team_id": "jR2kmLs"})
        assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION

    @pytest.mark.asyncio
    async def test_404_maps_to_not_found(self, team_manager, mock_client):
        mock_client.get_team_pr_health_settings.side_effect = ReveniumAPIError(
            "Not found", status_code=404
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.get_pr_health_settings({"team_id": "bad"})
        assert exc.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND

    @pytest.mark.asyncio
    async def test_500_reraises(self, team_manager, mock_client):
        mock_client.get_team_pr_health_settings.side_effect = ReveniumAPIError(
            "Boom", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await team_manager.get_pr_health_settings({"team_id": "jR2kmLs"})

    @pytest.mark.asyncio
    async def test_renders_every_stored_and_derived_field(self, team_manager, mock_client):
        mock_client.get_team_pr_health_settings.return_value = FULL_PR_HEALTH_SETTINGS

        result = await team_manager.get_pr_health_settings({"team_id": "jR2kmLs"})

        for camel in PR_HEALTH_DISPLAY_FIELDS:
            assert result[camel] == FULL_PR_HEALTH_SETTINGS[camel]
        assert result["field_semantics"] == PR_HEALTH_FIELDS_NOTE

    def test_note_says_dollar_estimates_price_the_priced_counts(self):
        """pricedSince is the team cutoff, else defaultCutoffDate, and the estimates price those counts."""
        assert "Without a team cutoff, defaultCutoffDate" in PR_HEALTH_FIELDS_NOTE
        assert "pricedSince is cutoffDate, else defaultCutoffDate" in PR_HEALTH_FIELDS_NOTE
        assert "dollar estimates multiply those priced counts" in PR_HEALTH_FIELDS_NOTE
        assert "multiply the full counts" not in PR_HEALTH_FIELDS_NOTE

    @pytest.mark.asyncio
    async def test_absent_new_fields_are_not_rendered(self, team_manager, mock_client):
        """A platform that predates the fields must not read as an empty exclusion list."""
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }

        result = await team_manager.get_pr_health_settings({"team_id": "jR2kmLs"})

        for camel in PR_HEALTH_DISPLAY_FIELDS:
            assert camel not in result

    @pytest.mark.asyncio
    async def test_null_cutoff_is_rendered_as_no_cutoff(self, team_manager, mock_client):
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
            "cutoffDate": None,
            "cutoffDateIsDefault": None,
        }

        result = await team_manager.get_pr_health_settings({"team_id": "jR2kmLs"})

        assert result["cutoffDate"] is None
        assert result["cutoffDateIsDefault"] is None

    @pytest.mark.asyncio
    async def test_rendered_text_carries_the_exclusions(self, mock_client):
        tool = CustomerManagement(ucm_helper=None)
        mock_client.get_team_pr_health_settings.return_value = FULL_PR_HEALTH_SETTINGS
        with patch.object(tool, "get_client", AsyncMock(return_value=mock_client)):
            result = await tool.handle_action("get_pr_health_settings", {"team_id": "jR2kmLs"})
        assert "excludedRepos" in result[0].text
        assert "acme/legacy-app" in result[0].text


FULL_PR_HEALTH_SETTINGS = {
    "agingDays": 14,
    "rottingDays": 30,
    "cutoffDate": "2026-04-07",
    "cutoffDateIsDefault": True,
    "defaultCutoffDate": "2026-04-07",
    "defaultCountsSince": "2026-04-16",
    "excludedRepos": ["acme/legacy-app"],
    "automationPatterns": ["^release-bot$"],
    "builtInAutomationPatterns": ["^\\[Snyk\\]"],
    "assistedOnly": False,
}


class TestTeamPrHealthSettingsOptionalFields:
    """update_pr_health_settings sends the non-threshold fields only when supplied,
    because the platform leaves an omitted field unchanged."""

    @pytest.fixture(autouse=True)
    def _stored(self, mock_client):
        mock_client.get_team_pr_health_settings.return_value = dict(FULL_PR_HEALTH_SETTINGS)
        mock_client.update_team_pr_health_settings.side_effect = (
            lambda team_id, body: {**FULL_PR_HEALTH_SETTINGS, **body}
        )

    def _sent_body(self, mock_client):
        mock_client.update_team_pr_health_settings.assert_called_once()
        return mock_client.update_team_pr_health_settings.call_args[0][1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "snake,camel,value",
        [
            ("assisted_only", "assistedOnly", True),
            ("automation_patterns", "automationPatterns", ["^deploy-bot$", "chore: sync"]),
            ("cutoff_date", "cutoffDate", "2025-03-01"),
            ("excluded_repos", "excludedRepos", ["acme/legacy-app", "Acme.Org/my_repo-2"]),
        ],
    )
    async def test_each_field_sent_under_its_wire_name_only(
        self, team_manager, mock_client, snake, camel, value
    ):
        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", snake: value}
        )

        body = self._sent_body(mock_client)
        assert body == {"agingDays": 14, "rottingDays": 30, camel: value}
        assert result["updated_fields"] == [camel]
        assert result["read_merged"] == ["agingDays", "rottingDays"]
        assert result["previous_settings"] == {camel: FULL_PR_HEALTH_SETTINGS[camel]}
        assert result[camel] == value

    @pytest.mark.asyncio
    async def test_threshold_only_update_sends_no_other_field(self, team_manager, mock_client):
        await team_manager.update_pr_health_settings({"team_id": "jR2kmLs", "aging_days": 7})

        assert self._sent_body(mock_client) == {"agingDays": 7, "rottingDays": 30}

    @pytest.mark.asyncio
    async def test_read_only_echoes_are_never_sent(self, team_manager, mock_client):
        await team_manager.update_pr_health_settings({
            "team_id": "jR2kmLs",
            "excluded_repos": [],
            "builtInAutomationPatterns": ["x"],
            "cutoffDateIsDefault": True,
            "defaultCutoffDate": "2024-01-01",
            "defaultCountsSince": "2026-04-16",
        })

        assert self._sent_body(mock_client) == {
            "agingDays": 14,
            "rottingDays": 30,
            "excludedRepos": [],
        }

    @pytest.mark.asyncio
    async def test_empty_list_is_sent_to_clear(self, team_manager, mock_client):
        await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "automation_patterns": []}
        )
        assert self._sent_body(mock_client)["automationPatterns"] == []

    @pytest.mark.asyncio
    async def test_resorted_and_recased_repo_echo_is_not_divergence(
        self, team_manager, mock_client
    ):
        """The platform returns excludedRepos sorted and matches them case-insensitively."""
        mock_client.update_team_pr_health_settings.side_effect = (
            lambda team_id, body: {**FULL_PR_HEALTH_SETTINGS, "excludedRepos": ["acme/app", "zeta/Web"]}
        )

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "excluded_repos": ["Zeta/web", "acme/app"]}
        )

        assert "divergence_warning" not in result
        assert "divergence_detail" not in result

    @pytest.mark.asyncio
    async def test_repo_echo_missing_an_entry_warns_with_both_values(
        self, team_manager, mock_client
    ):
        mock_client.update_team_pr_health_settings.side_effect = (
            lambda team_id, body: {**FULL_PR_HEALTH_SETTINGS, "excludedRepos": ["acme/app"]}
        )

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "excluded_repos": ["acme/app", "zeta/web"]}
        )

        assert result["divergence_warning"] == PR_HEALTH_DIVERGENCE_NOTE
        assert result["diverged_fields"] == ["excludedRepos"]
        assert result["divergence_detail"] == {
            "excludedRepos": {"sent": ["acme/app", "zeta/web"], "stored": ["acme/app"]}
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "snake,camel,sent,stored",
        [
            ("assisted_only", "assistedOnly", True, False),
            ("cutoff_date", "cutoffDate", "2025-03-01", "2025-04-01"),
            ("automation_patterns", "automationPatterns", ["^a$", "^b$"], ["^b$", "^a$"]),
        ],
    )
    async def test_other_optional_field_divergence_warns(
        self, team_manager, mock_client, snake, camel, sent, stored
    ):
        mock_client.update_team_pr_health_settings.side_effect = (
            lambda team_id, body: {**FULL_PR_HEALTH_SETTINGS, camel: stored}
        )

        result = await team_manager.update_pr_health_settings({"team_id": "jR2kmLs", snake: sent})

        assert result["diverged_fields"] == [camel]
        assert result["divergence_detail"][camel] == {"sent": sent, "stored": stored}

    @pytest.mark.asyncio
    async def test_threshold_and_optional_divergence_are_reported_together(
        self, team_manager, mock_client
    ):
        mock_client.update_team_pr_health_settings.side_effect = (
            lambda team_id, body: {**FULL_PR_HEALTH_SETTINGS, "rottingDays": 45, "assistedOnly": True}
        )

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "assisted_only": False}
        )

        assert result["diverged_fields"] == ["rottingDays", "assistedOnly"]

    @pytest.mark.asyncio
    async def test_echo_omitting_an_optional_field_is_not_divergence(
        self, team_manager, mock_client
    ):
        mock_client.update_team_pr_health_settings.side_effect = (
            lambda team_id, body: {"agingDays": 14, "rottingDays": 30}
        )

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "cutoff_date": "2025-03-01"}
        )

        assert "divergence_warning" not in result

    @pytest.mark.asyncio
    async def test_all_fields_together(self, team_manager, mock_client):
        await team_manager.update_pr_health_settings({
            "team_id": "jR2kmLs",
            "aging_days": 7,
            "rotting_days": 21,
            "assisted_only": False,
            "automation_patterns": ["^bot$"],
            "cutoff_date": "2024-02-29",
            "excluded_repos": ["acme/app"],
        })
        assert self._sent_body(mock_client) == {
            "agingDays": 7,
            "rottingDays": 21,
            "assistedOnly": False,
            "automationPatterns": ["^bot$"],
            "cutoffDate": "2024-02-29",
            "excludedRepos": ["acme/app"],
        }

    @pytest.mark.asyncio
    async def test_response_states_the_omitted_fields_contract(self, team_manager, mock_client):
        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "cutoff_date": "2025-03-01"}
        )
        assert result["omitted_fields_note"] == PR_HEALTH_OMITTED_FIELDS_NOTE

    @pytest.mark.asyncio
    async def test_ordering_check_still_applies_to_the_merged_pair(
        self, team_manager, mock_client
    ):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings(
                {"team_id": "jR2kmLs", "aging_days": 30, "excluded_repos": ["acme/app"]}
            )
        assert exc.value.field == "aging_days"
        mock_client.update_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_threshold_bounds_still_apply(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings(
                {"team_id": "jR2kmLs", "rotting_days": 366, "assisted_only": True}
            )
        assert exc.value.field == "rotting_days"
        mock_client.update_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "snake,value",
        [
            ("assisted_only", "yes please"),
            ("assisted_only", 1),
            ("automation_patterns", "^bot$"),
            ("automation_patterns", ["ok", "  "]),
            ("automation_patterns", ["x" * 201]),
            ("automation_patterns", [f"p{i}" for i in range(21)]),
            ("automation_patterns", [3]),
            ("automation_patterns", [".*"]),
            ("automation_patterns", ["^$"]),
            ("automation_patterns", ["^bot$", "(release)?"]),
            ("cutoff_date", "2025-03-01\n"),
            ("cutoff_date", "2099-01-01"),
            ("cutoff_date", "2007-12-31"),
            ("cutoff_date", "03/01/2025"),
            ("cutoff_date", "20250301"),
            ("cutoff_date", "2025-02-30"),
            ("cutoff_date", 20250301),
            ("excluded_repos", "acme/app"),
            ("excluded_repos", ["not-a-repo"]),
            ("excluded_repos", ["acme/app/extra"]),
            ("excluded_repos", ["acme/my repo"]),
            ("excluded_repos", ["acme/app\n"]),
            ("excluded_repos", [f"acme/r{i}" for i in range(201)]),
        ],
    )
    async def test_invalid_value_rejected_locally_naming_the_field(
        self, team_manager, mock_client, snake, value
    ):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings({"team_id": "jR2kmLs", snake: value})

        assert exc.value.field == snake
        assert snake in exc.value.message
        mock_client.get_team_pr_health_settings.assert_not_called()
        mock_client.update_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_string_match_names_the_reason(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings(
                {"team_id": "jR2kmLs", "automation_patterns": [".*"]}
            )
        assert exc.value.field == "automation_patterns"
        assert "empty string" in exc.value.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "pattern",
        [
            "^dependabot\\[bot\\]$",
            # \p{Lu} is valid in Java but a bad escape for Python's re: the server decides.
            "^\\p{Lu}+-bot$",
        ],
    )
    async def test_non_empty_matching_or_python_uncompilable_pattern_passes(
        self, team_manager, mock_client, pattern
    ):
        await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "automation_patterns": [pattern]}
        )
        assert self._sent_body(mock_client)["automationPatterns"] == [pattern]

    @pytest.mark.asyncio
    async def test_today_is_an_accepted_cutoff(self, team_manager, mock_client):
        from datetime import datetime, timezone

        today = datetime.now(timezone.utc).date().isoformat()
        await team_manager.update_pr_health_settings({"team_id": "jR2kmLs", "cutoff_date": today})
        assert self._sent_body(mock_client)["cutoffDate"] == today

    @pytest.mark.asyncio
    async def test_limits_at_the_boundary_are_accepted(self, team_manager, mock_client):
        await team_manager.update_pr_health_settings({
            "team_id": "jR2kmLs",
            "cutoff_date": "2008-01-01",
            "excluded_repos": [f"acme/r{i}" for i in range(200)],
            "automation_patterns": ["x" * 200] + [f"p{i}" for i in range(19)],
        })
        body = self._sent_body(mock_client)
        assert len(body["excludedRepos"]) == 200
        assert len(body["automationPatterns"]) == 20


class TestTeamPrHealthSettingsUpdate:
    """TeamManager.update_pr_health_settings — the read-merge-then-PUT write path."""

    @pytest.mark.asyncio
    async def test_missing_team_id_raises_before_any_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings({"aging_days": 7})
        assert exc.value.field == "team_id"
        mock_client.get_team_pr_health_settings.assert_not_called()
        mock_client.update_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_threshold_supplied_raises(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings({"team_id": "jR2kmLs"})
        assert exc.value.field in ("aging_days", "rotting_days")
        mock_client.update_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [0, 366, -1, 1000])
    async def test_out_of_bounds_threshold_rejected_locally(
        self, team_manager, mock_client, bad
    ):
        """@Min(1)/@Max(365) are mirrored so the caller sees the real constraint
        instead of an opaque upstream 400."""
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings(
                {"team_id": "jR2kmLs", "aging_days": bad, "rotting_days": 30}
            )
        assert exc.value.field == "aging_days"
        assert "365" in str(exc.value.message) or "365" in str(exc.value.suggestions)
        mock_client.get_team_pr_health_settings.assert_not_called()
        mock_client.update_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", ["14", 7.5, True])
    async def test_non_integer_threshold_rejected(self, team_manager, mock_client, bad):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings(
                {"team_id": "jR2kmLs", "rotting_days": bad, "aging_days": 7}
            )
        assert exc.value.field == "rotting_days"
        mock_client.update_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_explicit_none_means_leave_this_threshold_alone(
        self, team_manager, mock_client
    ):
        """Agents routinely fill unspecified optional arguments with null; that must
        read as "not supplied", not as an attempt to clear a non-nullable field."""
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": 7,
            "rottingDays": 30,
        }

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "aging_days": 7, "rotting_days": None}
        )

        mock_client.update_team_pr_health_settings.assert_called_once_with(
            "jR2kmLs", {"agingDays": 7, "rottingDays": 30}
        )
        assert result["read_merged"] == ["rottingDays"]

    @pytest.mark.asyncio
    async def test_aging_equal_to_rotting_rejected_before_the_put(
        self, team_manager, mock_client
    ):
        """The server enforces agingDays < rottingDays; mirrored as a pre-check."""
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings(
                {"team_id": "jR2kmLs", "aging_days": 30, "rotting_days": 30}
            )
        assert exc.value.error_code == ErrorCodes.VALIDATION_ERROR
        assert "aging" in exc.value.message.lower()
        mock_client.update_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_aging_greater_than_rotting_rejected_before_the_put(
        self, team_manager, mock_client
    ):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings(
                {"team_id": "jR2kmLs", "aging_days": 40, "rotting_days": 30}
            )
        assert exc.value.error_code == ErrorCodes.VALIDATION_ERROR
        mock_client.update_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_merged_pair_rejected_when_the_read_value_conflicts(
        self, team_manager, mock_client
    ):
        """The ordering rule applies to the merged pair, not just to what was typed."""
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings(
                {"team_id": "jR2kmLs", "aging_days": 45}
            )
        assert exc.value.error_code == ErrorCodes.VALIDATION_ERROR
        mock_client.update_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_one_field_update_read_merges_the_other(self, team_manager, mock_client):
        """A one-field PUT fails deserialization upstream, so the missing half is
        read from the current settings and sent alongside."""
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": 7,
            "rottingDays": 30,
        }

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "aging_days": 7}
        )

        mock_client.get_team_pr_health_settings.assert_called_once_with("jR2kmLs")
        mock_client.update_team_pr_health_settings.assert_called_once_with(
            "jR2kmLs", {"agingDays": 7, "rottingDays": 30}
        )
        assert result["agingDays"] == 7
        assert result["rottingDays"] == 30
        assert result["previous_agingDays"] == 14
        assert result["previous_rottingDays"] == 30

    @pytest.mark.asyncio
    async def test_both_fields_supplied_still_sends_the_complete_pair(
        self, team_manager, mock_client
    ):
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": 3,
            "rottingDays": 10,
        }

        await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "aging_days": 3, "rotting_days": 10}
        )

        mock_client.update_team_pr_health_settings.assert_called_once_with(
            "jR2kmLs", {"agingDays": 3, "rottingDays": 10}
        )

    @pytest.mark.asyncio
    async def test_unreadable_missing_half_raises_instead_of_guessing(
        self, team_manager, mock_client
    ):
        """When the read cannot supply the other threshold, ask for it — a guessed
        default would silently rewrite a threshold the caller never named."""
        mock_client.get_team_pr_health_settings.return_value = {"agingDays": 14}

        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings(
                {"team_id": "jR2kmLs", "aging_days": 7}
            )

        assert exc.value.field == "rotting_days"
        mock_client.update_team_pr_health_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_response_reports_the_report_impact(self, team_manager, mock_client):
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": 7,
            "rottingDays": 30,
        }

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "aging_days": 7}
        )

        assert result["report_impact"] == PR_HEALTH_REPORT_NOTE
        assert result["semantics"] == PR_HEALTH_SEMANTICS_NOTE

    @pytest.mark.asyncio
    async def test_echoed_pair_wins_over_the_pair_sent(self, team_manager, mock_client):
        """The API echoes the stored resource; that is what actually landed."""
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": 7,
            "rottingDays": 21,
        }

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "aging_days": 7}
        )

        assert result["requested_rottingDays"] == 30
        assert result["rottingDays"] == 21

    @pytest.mark.asyncio
    async def test_403_on_the_write_maps_to_authorization_error(
        self, team_manager, mock_client
    ):
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_settings(
                {"team_id": "jR2kmLs", "aging_days": 7}
            )
        assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION


class TestTeamPrHealthSettingsConcurrency:
    """BACK-2768 review: update_pr_health_settings performs the same unversioned
    read-merge-PUT the marketplace settings do, so it carries the same two
    safeguards — a standing note that the sequence is not atomic, and a
    divergence warning when the echoed pair disagrees with the pair sent."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "arguments",
        [
            {"team_id": "jR2kmLs", "aging_days": 7},
            {"team_id": "jR2kmLs", "rotting_days": 21},
            {"team_id": "jR2kmLs", "aging_days": 7, "rotting_days": 21},
        ],
    )
    async def test_concurrency_note_on_every_update_response(
        self, team_manager, mock_client, arguments
    ):
        """The read-then-PUT is never atomic, whichever fields the caller named."""
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": arguments.get("aging_days", 14),
            "rottingDays": arguments.get("rotting_days", 30),
        }

        result = await team_manager.update_pr_health_settings(dict(arguments))

        assert result["concurrency_note"] == PR_HEALTH_CONCURRENCY_NOTE

    @pytest.mark.asyncio
    async def test_divergence_warning_when_echo_differs_from_merged(
        self, team_manager, mock_client
    ):
        """An echoed threshold that is not the one sent is the only in-band
        evidence that another write landed between the read and the PUT."""
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": 7,
            "rottingDays": 45,
        }

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "aging_days": 7}
        )

        assert result["divergence_warning"] == PR_HEALTH_DIVERGENCE_NOTE
        assert result["diverged_fields"] == ["rottingDays"]
        assert result["divergence_detail"] == {
            "rottingDays": {"sent": 30, "stored": 45}
        }

    @pytest.mark.asyncio
    async def test_divergence_warning_names_both_fields_when_both_differ(
        self, team_manager, mock_client
    ):
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": 2,
            "rottingDays": 9,
        }

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "aging_days": 7, "rotting_days": 21}
        )

        assert result["diverged_fields"] == ["agingDays", "rottingDays"]
        assert result["divergence_detail"]["agingDays"] == {"sent": 7, "stored": 2}
        assert result["divergence_detail"]["rottingDays"] == {"sent": 21, "stored": 9}

    @pytest.mark.asyncio
    async def test_no_divergence_warning_when_the_echo_matches(
        self, team_manager, mock_client
    ):
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": 7,
            "rottingDays": 30,
        }

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "aging_days": 7}
        )

        assert "divergence_warning" not in result
        assert "diverged_fields" not in result

    @pytest.mark.asyncio
    async def test_absent_echo_is_not_treated_as_divergence(
        self, team_manager, mock_client
    ):
        """A field the echo omits is unknown, not changed — only a value that came
        back different evidences an interleaved write."""
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {"agingDays": 7}

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "aging_days": 7}
        )

        assert "divergence_warning" not in result
        assert result["rottingDays"] == 30

    @pytest.mark.asyncio
    async def test_one_field_update_still_merges_and_keeps_the_note(
        self, team_manager, mock_client
    ):
        """The safeguards do not change the advertised contract: naming one
        threshold still read-merges the other rather than demanding both."""
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 21,
        }

        result = await team_manager.update_pr_health_settings(
            {"team_id": "jR2kmLs", "rotting_days": 21}
        )

        mock_client.update_team_pr_health_settings.assert_called_once_with(
            "jR2kmLs", {"agingDays": 14, "rottingDays": 21}
        )
        assert result["read_merged"] == ["agingDays"]
        assert result["concurrency_note"] == PR_HEALTH_CONCURRENCY_NOTE

    @pytest.mark.asyncio
    async def test_divergence_leads_the_rendered_text(self, mock_client):
        """A lost update is the headline, not a JSON field the caller may skim past."""
        tool = CustomerManagement(ucm_helper=None)
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": 7,
            "rottingDays": 45,
        }
        with patch.object(tool, "get_client", AsyncMock(return_value=mock_client)):
            result = await tool.handle_action(
                "update_pr_health_settings", {"team_id": "jR2kmLs", "aging_days": 7}
            )

        assert "WARNING" in result[0].text
        assert PR_HEALTH_DIVERGENCE_NOTE in result[0].text


class TestPrHealthSettingsActionRouting:
    """manage_customers exposes both actions and routes them to TeamManager."""

    @pytest.mark.asyncio
    async def test_actions_are_supported(self):
        tool = CustomerManagement(ucm_helper=None)
        actions = await tool._get_supported_actions()
        assert "get_pr_health_settings" in actions
        assert "update_pr_health_settings" in actions

    @pytest.mark.asyncio
    async def test_get_action_is_routed(self, mock_client):
        tool = CustomerManagement(ucm_helper=None)
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        with patch.object(tool, "get_client", AsyncMock(return_value=mock_client)):
            result = await tool.handle_action(
                "get_pr_health_settings", {"team_id": "jR2kmLs"}
            )
        assert isinstance(result[0], TextContent)
        assert "jR2kmLs" in result[0].text
        assert "agingDays" in result[0].text

    @pytest.mark.asyncio
    async def test_update_action_is_routed(self, mock_client):
        tool = CustomerManagement(ucm_helper=None)
        mock_client.get_team_pr_health_settings.return_value = {
            "agingDays": 14,
            "rottingDays": 30,
        }
        mock_client.update_team_pr_health_settings.return_value = {
            "agingDays": 7,
            "rottingDays": 30,
        }
        with patch.object(tool, "get_client", AsyncMock(return_value=mock_client)):
            result = await tool.handle_action(
                "update_pr_health_settings", {"team_id": "jR2kmLs", "aging_days": 7}
            )
        assert isinstance(result[0], TextContent)
        assert "jR2kmLs" in result[0].text


# ===========================================================================
# CustomerValidator Tests
# ===========================================================================


DEPARTMENTS_PAYLOAD = [
    {
        "id": 12,
        "name": "Acme Corp",
        "parentId": None,
        "path": "/12/",
        "source": "MANUAL",
        "externalRef": None,
    },
    {
        "id": 173,
        "name": "Engineering",
        "parentId": 40,
        "path": "/12/40/173/",
        "source": "SCIM",
        "externalRef": "ou-eng",
    },
]


# Recorded from GET /v2/api/teams/{id}/settings/pr-health/digest on dev
# (2026-10-08): a team that has never saved its digest.
DEV_PR_HEALTH_DIGEST_SETTINGS = {
    "enabled": False,
    "rottingAlertEnabled": False,
    "slackConfigurationIds": [],
    "emailAddresses": [],
    "dayOfWeek": "MONDAY",
    "hourOfDay": 9,
    "timezone": None,
    "slackChannels": [],
    "rottingDays": 30,
    "nextSendAt": None,
    "nextAlertAt": None,
    "lastSentAt": None,
    "lastAlertAt": None,
    "lastAlertAttemptAt": None,
    "lastAlertOutcome": None,
    "lastAlertError": None,
    "lastAttemptAt": None,
    "lastOutcome": None,
    "lastError": None,
}


class TestTeamPrHealthDigestSettingsRead:
    """TeamManager.get_pr_health_digest_settings (BACK-3951)."""

    @pytest.mark.asyncio
    async def test_missing_team_id_raises_before_any_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.get_pr_health_digest_settings({})
        assert exc.value.field == "team_id"
        mock_client.get_team_pr_health_digest_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_renders_every_field_the_platform_returns(self, team_manager, mock_client):
        mock_client.get_team_pr_health_digest_settings.return_value = DEV_PR_HEALTH_DIGEST_SETTINGS

        result = await team_manager.get_pr_health_digest_settings({"team_id": "jR2kmLs"})

        mock_client.get_team_pr_health_digest_settings.assert_called_once_with("jR2kmLs")
        assert result["team_id"] == "jR2kmLs"
        for camel in PR_HEALTH_DIGEST_DISPLAY_FIELDS:
            assert result[camel] == DEV_PR_HEALTH_DIGEST_SETTINGS[camel]
        assert result["field_semantics"] == PR_HEALTH_DIGEST_FIELDS_NOTE
        assert result["not_available"] == PR_HEALTH_DIGEST_NOT_ADOPTED_NOTE

    @pytest.mark.asyncio
    async def test_a_null_timezone_stays_null_and_absent_fields_are_omitted(
        self, team_manager, mock_client
    ):
        """An unsaved zone is null, not a default this tool invents; a field the
        platform does not return is left out rather than shown as null."""
        mock_client.get_team_pr_health_digest_settings.return_value = {
            "enabled": False,
            "timezone": None,
        }

        result = await team_manager.get_pr_health_digest_settings({"team_id": "jR2kmLs"})

        assert result["timezone"] is None
        assert "nextSendAt" not in result
        assert "slackChannels" not in result

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status, error_code",
        [(403, ErrorCodes.API_AUTHORIZATION), (404, ErrorCodes.RESOURCE_NOT_FOUND)],
    )
    async def test_permission_and_missing_team_are_translated(
        self, team_manager, mock_client, status, error_code
    ):
        mock_client.get_team_pr_health_digest_settings.side_effect = ReveniumAPIError(
            "nope", status_code=status
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.get_pr_health_digest_settings({"team_id": "jR2kmLs"})
        assert exc.value.error_code == error_code

    @pytest.mark.asyncio
    async def test_500_reraises(self, team_manager, mock_client):
        mock_client.get_team_pr_health_digest_settings.side_effect = ReveniumAPIError(
            "Boom", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await team_manager.get_pr_health_digest_settings({"team_id": "jR2kmLs"})

    @pytest.mark.asyncio
    async def test_rendered_text_carries_the_settings(self, mock_client):
        tool = CustomerManagement(ucm_helper=None)
        mock_client.get_team_pr_health_digest_settings.return_value = DEV_PR_HEALTH_DIGEST_SETTINGS
        with patch.object(tool, "get_client", AsyncMock(return_value=mock_client)):
            result = await tool.handle_action("get_pr_health_digest_settings", {"team_id": "jR2kmLs"})
        text = result[0].text
        assert text.startswith("PR health digest settings for team jR2kmLs")
        assert '"dayOfWeek": "MONDAY"' in text
        assert '"timezone": null' in text


class TestTeamPrHealthDigestSettingsUpdate:
    """TeamManager.update_pr_health_digest_settings sends exactly the caller's fields:
    the PUT is a partial update, so a read-merge would make it last-writer-wins."""

    @pytest.fixture(autouse=True)
    def _echo(self, mock_client):
        mock_client.update_team_pr_health_digest_settings.side_effect = (
            lambda team_id, body: {**DEV_PR_HEALTH_DIGEST_SETTINGS, **body}
        )

    def _sent_body(self, mock_client):
        mock_client.update_team_pr_health_digest_settings.assert_called_once()
        return mock_client.update_team_pr_health_digest_settings.call_args[0][1]

    @pytest.mark.asyncio
    async def test_one_field_sends_a_one_field_body_and_reads_nothing(
        self, team_manager, mock_client
    ):
        await team_manager.update_pr_health_digest_settings(
            {"team_id": "jR2kmLs", "hour_of_day": 16}
        )

        assert self._sent_body(mock_client) == {"hourOfDay": 16}
        mock_client.update_team_pr_health_digest_settings.assert_called_once_with(
            "jR2kmLs", {"hourOfDay": 16}
        )
        mock_client.get_team_pr_health_digest_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_every_field_is_sent_under_its_wire_name(self, team_manager, mock_client):
        await team_manager.update_pr_health_digest_settings({
            "team_id": "jR2kmLs",
            "digest_enabled": True,
            "rotting_alert_enabled": False,
            "day_of_week": "friday",
            "hour_of_day": 0,
            "timezone": " America/New_York ",
            "slack_configuration_ids": ["Zq8kP2a"],
            "email_addresses": ["eng-leads@acme.com"],
        })

        assert self._sent_body(mock_client) == {
            "enabled": True,
            "rottingAlertEnabled": False,
            "dayOfWeek": "FRIDAY",
            "hourOfDay": 0,
            "timezone": "America/New_York",
            "slackConfigurationIds": ["Zq8kP2a"],
            "emailAddresses": ["eng-leads@acme.com"],
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "snake, camel",
        [("email_addresses", "emailAddresses"), ("slack_configuration_ids", "slackConfigurationIds")],
    )
    async def test_an_empty_list_is_sent_to_clear_the_stored_one(
        self, team_manager, mock_client, snake, camel
    ):
        await team_manager.update_pr_health_digest_settings({"team_id": "jR2kmLs", snake: []})

        assert self._sent_body(mock_client) == {camel: []}

    @pytest.mark.asyncio
    async def test_omitted_and_null_fields_are_not_sent(self, team_manager, mock_client):
        await team_manager.update_pr_health_digest_settings({
            "team_id": "jR2kmLs",
            "digest_enabled": False,
            "timezone": None,
            "email_addresses": None,
        })

        assert self._sent_body(mock_client) == {"enabled": False}

    @pytest.mark.asyncio
    async def test_no_digest_field_is_refused_before_any_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_digest_settings({"team_id": "jR2kmLs"})

        assert exc.value.field == "digest_enabled"
        mock_client.update_team_pr_health_digest_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_team_id_is_refused_before_any_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_digest_settings({"digest_enabled": True})

        assert exc.value.field == "team_id"
        mock_client.update_team_pr_health_digest_settings.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "snake, value",
        [
            ("digest_enabled", "yes"),
            ("rotting_alert_enabled", 1),
            ("day_of_week", "Funday"),
            ("day_of_week", 1),
            ("hour_of_day", 24),
            ("hour_of_day", -1),
            ("hour_of_day", True),
            ("hour_of_day", "9"),
            ("timezone", "  "),
            ("slack_configuration_ids", "Zq8kP2a"),
            ("slack_configuration_ids", [f"id{n}" for n in range(6)]),
            ("email_addresses", [f"dev{n}@acme.com" for n in range(21)]),
            ("email_addresses", ["eng-leads@acme.com", " "]),
        ],
    )
    async def test_out_of_contract_values_are_refused_before_any_call(
        self, team_manager, mock_client, snake, value
    ):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_digest_settings({"team_id": "jR2kmLs", snake: value})

        assert exc.value.field == snake
        mock_client.update_team_pr_health_digest_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_documented_limits_are_accepted(self, team_manager, mock_client):
        await team_manager.update_pr_health_digest_settings({
            "team_id": "jR2kmLs",
            "hour_of_day": 23,
            "slack_configuration_ids": [f"id{n}" for n in range(5)],
            "email_addresses": [f"dev{n}@acme.com" for n in range(20)],
        })

        body = self._sent_body(mock_client)
        assert body["hourOfDay"] == 23
        assert len(body["slackConfigurationIds"]) == 5
        assert len(body["emailAddresses"]) == 20

    @pytest.mark.asyncio
    async def test_response_reports_what_was_sent_beside_what_was_stored(
        self, team_manager, mock_client
    ):
        mock_client.update_team_pr_health_digest_settings.side_effect = None
        mock_client.update_team_pr_health_digest_settings.return_value = {
            **DEV_PR_HEALTH_DIGEST_SETTINGS,
            "emailAddresses": ["eng-leads@acme.com"],
        }

        result = await team_manager.update_pr_health_digest_settings(
            {"team_id": "jR2kmLs", "email_addresses": ["Eng-Leads@acme.com "]}
        )

        assert result["sent"] == {"emailAddresses": ["Eng-Leads@acme.com "]}
        assert result["emailAddresses"] == ["eng-leads@acme.com"]
        assert result["partial_update"] == PR_HEALTH_DIGEST_PARTIAL_UPDATE_NOTE

    @pytest.mark.asyncio
    async def test_a_platform_400_reaches_the_caller(self, team_manager, mock_client):
        """The cross-field rule (a switch on needs a destination and a timezone)
        depends on stored values this action deliberately does not read."""
        mock_client.update_team_pr_health_digest_settings.side_effect = ReveniumAPIError(
            "A timezone is required when the digest is on", status_code=400
        )
        with pytest.raises(ReveniumAPIError) as exc:
            await team_manager.update_pr_health_digest_settings(
                {"team_id": "jR2kmLs", "digest_enabled": True}
            )
        assert exc.value.status_code == 400

    @pytest.mark.asyncio
    async def test_403_is_translated(self, team_manager, mock_client):
        mock_client.update_team_pr_health_digest_settings.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.update_pr_health_digest_settings(
                {"team_id": "jR2kmLs", "digest_enabled": True}
            )
        assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION
        assert "PR health digest settings" in exc.value.message

    @pytest.mark.asyncio
    async def test_routed_and_rendered_with_the_sent_fields_first(self, mock_client):
        tool = CustomerManagement(ucm_helper=None)
        actions = await tool._get_supported_actions()
        assert "get_pr_health_digest_settings" in actions
        assert "update_pr_health_digest_settings" in actions

        with patch.object(tool, "get_client", AsyncMock(return_value=mock_client)):
            result = await tool.handle_action(
                "update_pr_health_digest_settings",
                {"team_id": "jR2kmLs", "day_of_week": "FRIDAY", "email_addresses": []},
            )

        text = result[0].text
        assert text.startswith(
            "PR health digest settings updated for team jR2kmLs (sent: dayOfWeek, emailAddresses)"
        )
        assert text.endswith(PR_HEALTH_DIGEST_PARTIAL_UPDATE_NOTE)

    def test_capabilities_document_every_field_and_the_exclusions(self, customer_mgmt):
        text = customer_mgmt._format_capabilities_response({})[0].text

        assert "get_pr_health_digest_settings(team_id='jR2kmLs')" in text
        for field in PR_HEALTH_DIGEST_FIELDS:
            assert f"`{field.snake}`" in text or f"{field.snake}=" in text, field.snake
        assert PR_HEALTH_DIGEST_PARTIAL_UPDATE_NOTE in text
        assert PR_HEALTH_DIGEST_NOT_ADOPTED_NOTE in text


# The dev response to GET /v2/api/teams/{id}/settings/coding-assistant-filter
# (2026-10-08), whose lists were both empty, with ClaudeCode added to each so the
# rendering of a non-empty list is pinned too.
DEV_CODING_ASSISTANT_FILTER_SETTINGS = {
    "enabled": True,
    "apiRateProviders": ["ClaudeCode"],
    "defaultProviders": [],
    "allowUserOverride": False,
    "persistence": "appconfig",
    "classificationSource": "tenant_default",
    "confidence": "medium",
    "needsReview": True,
    "confirmedProviders": ["ClaudeCode"],
}

SPEND_SOURCES = {
    "ClaudeCode": "TEAM_CHOICE",
    "ClaudeCowork": "TEAM_CHOICE",
    "CursorIde": "TEAM_CHOICE",
    "GeminiCli": "TEAM_CHOICE",
    "CodexCli": "TEAM_CHOICE",
    "GithubCopilot": "VENDOR_BILL",
}

# The same settings in the shape of platform 2.31, which adds spendSources and always lists
# GitHub Copilot as confirmed.
FILTER_SETTINGS_WITH_SPEND_SOURCES = {
    **DEV_CODING_ASSISTANT_FILTER_SETTINGS,
    "confirmedProviders": ["ClaudeCode", "GithubCopilot"],
    "spendSources": SPEND_SOURCES,
}


class TestTeamCodingAssistantBillingSettingsRead:
    """TeamManager.get_coding_assistant_billing_settings (BACK-3945)."""

    @pytest.mark.asyncio
    async def test_missing_team_id_raises_before_any_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.get_coding_assistant_billing_settings({})
        assert exc.value.field == "team_id"
        mock_client.get_team_coding_assistant_filter_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_reads_the_addressed_team(self, team_manager, mock_client):
        await team_manager.get_coding_assistant_billing_settings({"team_id": " jR2kmLs "})
        mock_client.get_team_coding_assistant_filter_settings.assert_called_once_with("jR2kmLs")

    @pytest.mark.asyncio
    async def test_renders_the_pricing_mode_fields_including_confirmed_providers(
        self, team_manager, mock_client
    ):
        mock_client.get_team_coding_assistant_filter_settings.return_value = (
            FILTER_SETTINGS_WITH_SPEND_SOURCES
        )

        result = await team_manager.get_coding_assistant_billing_settings({"team_id": "jR2kmLs"})

        assert result["team_id"] == "jR2kmLs"
        for camel in CODING_ASSISTANT_BILLING_DISPLAY_FIELDS:
            assert result[camel] == FILTER_SETTINGS_WITH_SPEND_SOURCES[camel]
        assert result["confirmedProviders"] == ["ClaudeCode", "GithubCopilot"]
        assert result["spendSources"] == SPEND_SOURCES
        assert result["billing_semantics"] == CODING_ASSISTANT_BILLING_SEMANTICS_NOTE
        assert result["confirmation_semantics"] == CODING_ASSISTANT_CONFIRMATION_NOTE
        assert result["read_only"] == CODING_ASSISTANT_BILLING_READ_ONLY_NOTE

    @pytest.mark.asyncio
    async def test_a_platform_without_spend_sources_gets_the_fields_it_sent_and_no_more(
        self, team_manager, mock_client
    ):
        """BACK-8431: platform 2.30 sends no spendSources, so none may be invented."""
        mock_client.get_team_coding_assistant_filter_settings.return_value = (
            DEV_CODING_ASSISTANT_FILTER_SETTINGS
        )

        result = await team_manager.get_coding_assistant_billing_settings({"team_id": "jR2kmLs"})

        assert "spendSources" not in result
        assert result["apiRateProviders"] == ["ClaudeCode"]
        assert result["confirmedProviders"] == ["ClaudeCode"]

    def test_billing_note_does_not_call_a_vendor_billed_assistant_an_estimate(self):
        """BACK-8431: GitHub Copilot is counted from GitHub's bill on platform 2.31. The
        note also accompanies 2.30 answers, so it speaks of Copilot only under the
        condition that the settings carry spendSources."""
        sentences = CODING_ASSISTANT_BILLING_SEMANTICS_NOTE.split(". ")
        assert not any(s.startswith("Every other assistant") for s in sentences)

        copilot = [s for s in sentences if "GitHub Copilot" in s]
        assert len(copilot) == 1
        assert copilot[0].startswith("When the settings carry spendSources, ")
        assert "TEAM_CHOICE means apiRateProviders decides" in copilot[0]
        assert (
            "VENDOR_BILL (GitHub Copilot's value) means the vendor's bill is the source "
            "and apiRateProviders never lists the assistant"
        ) in copilot[0]
        assert (
            "spend counted from a vendor's bill is outside the totals of the analytics cost "
            "reads by provider"
        ) in copilot[0]

        estimate = [s for s in sentences if "API-equivalent estimate" in s]
        assert len(estimate) == 1
        assert estimate[0].startswith(
            "Every assistant outside apiRateProviders that is not marked VENDOR_BILL"
        )

    def test_confirmation_note_ties_the_always_listed_assistant_to_spend_sources(self):
        assert (
            "An assistant spendSources marks VENDOR_BILL is always listed, whether "
            "or not anyone confirmed it"
        ) in CODING_ASSISTANT_CONFIRMATION_NOTE
        assert "Copilot" not in CODING_ASSISTANT_CONFIRMATION_NOTE

    def test_confirmation_note_follows_the_filter_settings_contract(self):
        """BACK-4913: team_explicit also covers a new team's answered defaults, and a
        save confirms only the providers it lists or removes."""
        note = CODING_ASSISTANT_CONFIRMATION_NOTE
        assert "all at once" not in note
        assert "stored its own settings" not in note
        assert "confirms only the providers the save lists as billed at API rates" in note
        assert "and the ones it removes from that list" in note
        assert "a new team starts with every assistant confirmed" in note
        assert "or the answered defaults a new team starts with" in note
        assert "including a team still on the account's default settings" in note
        assert "defaults nobody has answered for yet" in note

    @pytest.mark.asyncio
    async def test_deprecated_legacy_fields_are_not_rendered(self, team_manager, mock_client):
        """enabled/defaultProviders/allowUserOverride are retired switches, not live settings."""
        mock_client.get_team_coding_assistant_filter_settings.return_value = (
            DEV_CODING_ASSISTANT_FILTER_SETTINGS
        )

        result = await team_manager.get_coding_assistant_billing_settings({"team_id": "jR2kmLs"})

        for legacy in ("enabled", "defaultProviders", "allowUserOverride"):
            assert legacy not in result

    @pytest.mark.asyncio
    async def test_an_empty_provider_list_stays_empty_and_an_absent_field_is_omitted(
        self, team_manager, mock_client
    ):
        """[] means no assistant is billed at API rates; an absent confirmedProviders
        (a platform predating it) must not read as 'nobody confirmed anything'."""
        mock_client.get_team_coding_assistant_filter_settings.return_value = {
            "apiRateProviders": [],
            "needsReview": True,
        }

        result = await team_manager.get_coding_assistant_billing_settings({"team_id": "jR2kmLs"})

        assert result["apiRateProviders"] == []
        assert "confirmedProviders" not in result

    @pytest.mark.asyncio
    async def test_403_maps_to_authorization_error(self, team_manager, mock_client):
        mock_client.get_team_coding_assistant_filter_settings.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.get_coding_assistant_billing_settings({"team_id": "jR2kmLs"})
        assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION
        assert "coding-assistant billing settings" in exc.value.message

    @pytest.mark.asyncio
    async def test_404_maps_to_not_found(self, team_manager, mock_client):
        mock_client.get_team_coding_assistant_filter_settings.side_effect = ReveniumAPIError(
            "Not found", status_code=404
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.get_coding_assistant_billing_settings({"team_id": "bad"})
        assert exc.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND

    @pytest.mark.asyncio
    async def test_500_reraises(self, team_manager, mock_client):
        mock_client.get_team_coding_assistant_filter_settings.side_effect = ReveniumAPIError(
            "Boom", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await team_manager.get_coding_assistant_billing_settings({"team_id": "jR2kmLs"})

    @pytest.mark.asyncio
    async def test_action_is_supported_routed_and_rendered(self, mock_client):
        tool = CustomerManagement(ucm_helper=None)
        assert "get_coding_assistant_billing_settings" in await tool._get_supported_actions()
        mock_client.get_team_coding_assistant_filter_settings.return_value = (
            DEV_CODING_ASSISTANT_FILTER_SETTINGS
        )

        with patch.object(tool, "get_client", AsyncMock(return_value=mock_client)):
            result = await tool.handle_action(
                "get_coding_assistant_billing_settings", {"team_id": "jR2kmLs"}
            )

        text = result[0].text
        assert text.startswith("Coding-assistant billing settings for team jR2kmLs")
        assert '"confirmedProviders": [\n    "ClaudeCode"\n  ]' in text
        assert text.endswith(CODING_ASSISTANT_BILLING_READ_ONLY_NOTE)

    def test_capabilities_text_documents_the_read_and_that_writes_stay_in_the_app(
        self, customer_mgmt
    ):
        text = customer_mgmt._format_capabilities_response({})[0].text

        assert "get_coding_assistant_billing_settings(team_id='jR2kmLs')" in text
        assert "`confirmedProviders`" in text
        assert "`spendSources` (when the platform returns it)" in text
        assert CODING_ASSISTANT_BILLING_READ_ONLY_NOTE in text


class TestDepartmentIdConversion:
    """department_id_to_filter_value - BACK-2767's single number-to-string rule."""

    def test_number_becomes_string(self):
        assert department_id_to_filter_value(173) == "173"

    def test_float_id_drops_the_decimal(self):
        """A JSON number decoded as a float is still the integer id, not '173.0'."""
        assert department_id_to_filter_value(173.0) == "173"

    def test_string_passes_through(self):
        assert department_id_to_filter_value(" 173 ") == "173"

    def test_none_stays_none(self):
        """A root unit's parentId is legitimately absent."""
        assert department_id_to_filter_value(None) is None

    def test_empty_string_is_not_an_id(self):
        assert department_id_to_filter_value("") is None

    def test_bool_is_not_an_id(self):
        """bool is an int subclass; True must not become the id '1'."""
        assert department_id_to_filter_value(True) is None


class TestTeamAttributionIdentityPolicyRead:
    """TeamManager.get_attribution_identity_policy."""

    @pytest.mark.asyncio
    async def test_missing_team_id_raises_before_any_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.get_attribution_identity_policy({})
        assert exc.value.field == "team_id"
        mock_client.get_team_attribution_identity_policy.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_the_policy_the_platform_reported(self, team_manager, mock_client):
        mock_client.get_team_attribution_identity_policy.return_value = {
            "policy": "ALLOW_SELF_ASSERTED_UNVERIFIED"
        }

        result = await team_manager.get_attribution_identity_policy({"team_id": "jR2kmLs"})

        assert result["team_id"] == "jR2kmLs"
        assert result["effective_policy"] == "ALLOW_SELF_ASSERTED_UNVERIFIED"
        mock_client.get_team_attribution_identity_policy.assert_called_once_with("jR2kmLs")

    @pytest.mark.asyncio
    async def test_strict_default_is_reported_as_effective_not_configured(
        self, team_manager, mock_client
    ):
        """The platform substitutes VERIFIED_DOMAIN_ONLY when nothing is stored, so the
        read must not present it as somebody's decision."""
        mock_client.get_team_attribution_identity_policy.return_value = {
            "policy": "VERIFIED_DOMAIN_ONLY"
        }

        result = await team_manager.get_attribution_identity_policy({"team_id": "jR2kmLs"})

        assert result["effective_policy"] == "VERIFIED_DOMAIN_ONLY"
        assert "effective_policy" in result
        assert "effective" in json.dumps(result).lower()
        assert result["effective_policy_note"] == ATTRIBUTION_POLICY_EFFECTIVE_NOTE
        assert "EFFECTIVE" in ATTRIBUTION_POLICY_EFFECTIVE_NOTE
        # and it names the way to make the choice explicit
        assert "update_attribution_identity_policy" in result["set_explicitly"]
        assert "update_attribution_identity_policy" in ATTRIBUTION_POLICY_EFFECTIVE_NOTE

    @pytest.mark.asyncio
    async def test_absent_policy_reads_as_none_not_a_fabricated_default(
        self, team_manager, mock_client
    ):
        """The strict default is the server's to apply; inventing it here would report a
        rule the platform never confirmed."""
        mock_client.get_team_attribution_identity_policy.return_value = {}

        result = await team_manager.get_attribution_identity_policy({"team_id": "jR2kmLs"})

        assert result["effective_policy"] is None
        assert "unknown" in result["policy_meaning"].lower()

    @pytest.mark.asyncio
    async def test_unknown_policy_value_is_reported_not_rejected(
        self, team_manager, mock_client
    ):
        """A value newer than this tool must still reach the caller."""
        mock_client.get_team_attribution_identity_policy.return_value = {
            "policy": "SOME_FUTURE_POLICY"
        }

        result = await team_manager.get_attribution_identity_policy({"team_id": "jR2kmLs"})

        assert result["effective_policy"] == "SOME_FUTURE_POLICY"
        assert "SOME_FUTURE_POLICY" in result["policy_meaning"]

    @pytest.mark.asyncio
    async def test_403_names_the_organization_administrator(self, team_manager, mock_client):
        mock_client.get_team_attribution_identity_policy.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.get_attribution_identity_policy({"team_id": "jR2kmLs"})
        assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION
        assert "organization administrator" in str(exc.value).lower()
        assert ATTRIBUTION_POLICY_PRIVILEGE_NOTE in exc.value.suggestions

    @pytest.mark.asyncio
    async def test_404_maps_to_not_found(self, team_manager, mock_client):
        mock_client.get_team_attribution_identity_policy.side_effect = ReveniumAPIError(
            "Not found", status_code=404
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.get_attribution_identity_policy({"team_id": "bad"})
        assert exc.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND

    @pytest.mark.asyncio
    async def test_500_reraises(self, team_manager, mock_client):
        mock_client.get_team_attribution_identity_policy.side_effect = ReveniumAPIError(
            "Boom", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await team_manager.get_attribution_identity_policy({"team_id": "jR2kmLs"})


class TestTeamAttributionIdentityPolicyUpdate:
    """TeamManager.update_attribution_identity_policy."""

    @pytest.mark.asyncio
    async def test_missing_team_id_raises_before_any_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_attribution_identity_policy(
                {"policy": "VERIFIED_DOMAIN_ONLY"}
            )
        assert exc.value.field == "team_id"
        mock_client.update_team_attribution_identity_policy.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_policy_raises_before_the_write(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_attribution_identity_policy({"team_id": "jR2kmLs"})
        assert exc.value.field == "policy"
        mock_client.update_team_attribution_identity_policy.assert_not_called()

    @pytest.mark.asyncio
    async def test_blank_policy_is_rejected(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.update_attribution_identity_policy(
                {"team_id": "jR2kmLs", "policy": "   "}
            )
        assert exc.value.field == "policy"
        mock_client.update_team_attribution_identity_policy.assert_not_called()

    @pytest.mark.asyncio
    async def test_policy_is_sent_verbatim(self, team_manager, mock_client):
        mock_client.update_team_attribution_identity_policy.return_value = {
            "policy": "ALLOW_SELF_ASSERTED_UNVERIFIED"
        }

        result = await team_manager.update_attribution_identity_policy(
            {"team_id": "jR2kmLs", "policy": "ALLOW_SELF_ASSERTED_UNVERIFIED"}
        )

        mock_client.update_team_attribution_identity_policy.assert_called_once_with(
            "jR2kmLs", "ALLOW_SELF_ASSERTED_UNVERIFIED"
        )
        assert result["policy"] == "ALLOW_SELF_ASSERTED_UNVERIFIED"
        assert result["requested_policy"] == "ALLOW_SELF_ASSERTED_UNVERIFIED"

    @pytest.mark.asyncio
    async def test_unknown_policy_value_is_not_gated_client_side(
        self, team_manager, mock_client
    ):
        """A local enum copy is what makes the next platform value unreachable, so the
        value goes to the API and the API decides."""
        mock_client.update_team_attribution_identity_policy.return_value = {
            "policy": "SOME_FUTURE_POLICY"
        }

        result = await team_manager.update_attribution_identity_policy(
            {"team_id": "jR2kmLs", "policy": "SOME_FUTURE_POLICY"}
        )

        mock_client.update_team_attribution_identity_policy.assert_called_once_with(
            "jR2kmLs", "SOME_FUTURE_POLICY"
        )
        assert result["policy"] == "SOME_FUTURE_POLICY"
        assert result["verbatim_note"] == ATTRIBUTION_POLICY_VERBATIM_NOTE

    @pytest.mark.asyncio
    async def test_echoed_policy_wins_over_the_one_sent(self, team_manager, mock_client):
        mock_client.update_team_attribution_identity_policy.return_value = {
            "policy": "VERIFIED_DOMAIN_ONLY"
        }

        result = await team_manager.update_attribution_identity_policy(
            {"team_id": "jR2kmLs", "policy": "ALLOW_SELF_ASSERTED_UNVERIFIED"}
        )

        assert result["policy"] == "VERIFIED_DOMAIN_ONLY"
        assert result["requested_policy"] == "ALLOW_SELF_ASSERTED_UNVERIFIED"
        assert "divergence_warning" in result

    @pytest.mark.asyncio
    async def test_absent_echo_falls_back_to_the_value_sent(self, team_manager, mock_client):
        mock_client.update_team_attribution_identity_policy.return_value = {}

        result = await team_manager.update_attribution_identity_policy(
            {"team_id": "jR2kmLs", "policy": "VERIFIED_DOMAIN_ONLY"}
        )

        assert result["policy"] == "VERIFIED_DOMAIN_ONLY"
        assert "divergence_warning" not in result

    @pytest.mark.asyncio
    async def test_403_names_the_organization_administrator(self, team_manager, mock_client):
        mock_client.update_team_attribution_identity_policy.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.update_attribution_identity_policy(
                {"team_id": "jR2kmLs", "policy": "VERIFIED_DOMAIN_ONLY"}
            )
        assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION
        assert "organization administrator" in str(exc.value).lower()


class TestTeamVerifiedDomainsList:
    """TeamManager.list_verified_domains."""

    @pytest.mark.asyncio
    async def test_missing_team_id_raises_before_any_call(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.list_verified_domains({})
        assert exc.value.field == "team_id"
        mock_client.list_team_verified_domains.assert_not_called()

    @pytest.mark.asyncio
    async def test_reads_a_bare_array_not_a_hal_envelope(self, team_manager, mock_client):
        mock_client.list_team_verified_domains.return_value = [
            {"domain": "acme.com", "source": "ADMIN", "joinPolicy": "REQUEST"},
            {"domain": "engineering.acme.com", "source": "ADMIN", "joinPolicy": "REQUEST"},
        ]

        result = await team_manager.list_verified_domains({"team_id": "jR2kmLs"})

        assert result["total_found"] == 2
        assert result["verified_domains"][0] == {
            "domain": "acme.com",
            "source": "ADMIN",
            "joinPolicy": "REQUEST",
        }
        mock_client.list_team_verified_domains.assert_called_once_with("jR2kmLs")

    @pytest.mark.asyncio
    async def test_empty_list_is_a_real_state(self, team_manager, mock_client):
        mock_client.list_team_verified_domains.return_value = []

        result = await team_manager.list_verified_domains({"team_id": "jR2kmLs"})

        assert result["verified_domains"] == []
        assert result["total_found"] == 0
        assert "warning" not in result
        # An empty list under the strict policy rejects every assertion, so the read
        # states the coupling rather than leaving it to be inferred.
        assert result["policy_link"] == ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE
        assert result["fixed_fields"] == VERIFIED_DOMAIN_FIXED_FIELDS_NOTE

    @pytest.mark.asyncio
    async def test_non_list_payload_warns_instead_of_reading_as_empty(
        self, team_manager, mock_client
    ):
        """An empty list and an unreadable one have opposite consequences under the
        strict policy, so they must not render the same."""
        mock_client.list_team_verified_domains.return_value = {"_embedded": {}}

        result = await team_manager.list_verified_domains({"team_id": "jR2kmLs"})

        assert result["verified_domains"] == []
        assert result["warning"] == VERIFIED_DOMAIN_UNEXPECTED_SHAPE_NOTE

    @pytest.mark.asyncio
    async def test_malformed_entries_are_skipped_and_counted(self, team_manager, mock_client):
        mock_client.list_team_verified_domains.return_value = [
            {"domain": "acme.com", "source": "ADMIN", "joinPolicy": "REQUEST"},
            "not-an-object",
            {"source": "ADMIN"},
        ]

        result = await team_manager.list_verified_domains({"team_id": "jR2kmLs"})

        assert result["total_found"] == 1
        assert result["skipped_malformed_entries"] == 2
        assert "malformed" in result["warning"]

    @pytest.mark.asyncio
    async def test_absent_source_reads_as_unknown_not_admin(self, team_manager, mock_client):
        """ADMIN is only the default for administrator-created mappings; guessing it
        would report a provenance the platform never stated."""
        mock_client.list_team_verified_domains.return_value = [{"domain": "acme.com"}]

        result = await team_manager.list_verified_domains({"team_id": "jR2kmLs"})

        assert result["verified_domains"][0]["source"] == "unknown"
        assert result["verified_domains"][0]["joinPolicy"] == "unknown"

    @pytest.mark.asyncio
    async def test_403_names_the_tenant_administrator(self, team_manager, mock_client):
        mock_client.list_team_verified_domains.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.list_verified_domains({"team_id": "jR2kmLs"})
        assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION
        assert "tenant administrator" in str(exc.value).lower()
        assert VERIFIED_DOMAIN_TENANT_PRIVILEGE_NOTE in exc.value.suggestions
        # the read is gated too, so the 403 is never an empty list
        assert "never" in VERIFIED_DOMAIN_TENANT_PRIVILEGE_NOTE

    @pytest.mark.asyncio
    async def test_404_maps_to_not_found(self, team_manager, mock_client):
        mock_client.list_team_verified_domains.side_effect = ReveniumAPIError(
            "Not found", status_code=404
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.list_verified_domains({"team_id": "bad"})
        assert exc.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND

    @pytest.mark.asyncio
    async def test_500_reraises(self, team_manager, mock_client):
        mock_client.list_team_verified_domains.side_effect = ReveniumAPIError(
            "Boom", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await team_manager.list_verified_domains({"team_id": "jR2kmLs"})


class TestTeamVerifiedDomainAdd:
    """TeamManager.add_verified_domain — the platform-admin-only write."""

    @pytest.mark.asyncio
    async def test_missing_domain_raises_before_the_write(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.add_verified_domain({"team_id": "jR2kmLs"})
        assert exc.value.field == "domain"
        mock_client.add_team_verified_domain.assert_not_called()

    @pytest.mark.asyncio
    async def test_an_address_is_rejected_as_a_domain(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.add_verified_domain(
                {"team_id": "jR2kmLs", "domain": "joao@acme.com"}
            )
        assert exc.value.field == "domain"
        mock_client.add_team_verified_domain.assert_not_called()

    @pytest.mark.asyncio
    async def test_adds_one_domain_rather_than_replacing_a_list(
        self, team_manager, mock_client
    ):
        mock_client.add_team_verified_domain.return_value = {
            "domain": "acme.com",
            "source": "ADMIN",
            "joinPolicy": "REQUEST",
        }

        result = await team_manager.add_verified_domain(
            {"team_id": "jR2kmLs", "domain": " acme.com "}
        )

        mock_client.add_team_verified_domain.assert_called_once_with("jR2kmLs", "acme.com")
        assert result["domain"] == "acme.com"
        assert result["verified_domain"]["source"] == "ADMIN"
        assert result["add_semantics"] == VERIFIED_DOMAIN_ADD_SEMANTICS_NOTE

    @pytest.mark.asyncio
    async def test_source_and_join_policy_are_never_forwarded(self, team_manager, mock_client):
        """The API fixes both fields, so accepting them would imply control the endpoint
        does not give."""
        mock_client.add_team_verified_domain.return_value = {"domain": "acme.com"}

        await team_manager.add_verified_domain(
            {
                "team_id": "jR2kmLs",
                "domain": "acme.com",
                "source": "SELF_SERVICE",
                "joinPolicy": "AUTO",
            }
        )

        assert mock_client.add_team_verified_domain.call_args[0] == ("jR2kmLs", "acme.com")
        assert mock_client.add_team_verified_domain.call_args[1] == {}

    @pytest.mark.asyncio
    async def test_403_says_a_platform_administrator_is_required(
        self, team_manager, mock_client
    ):
        """A tenant or org admin is denied by design here, so a generic 'ask for
        permission' message would send them after something ungrantable."""
        mock_client.add_team_verified_domain.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )

        with pytest.raises(ToolError) as exc:
            await team_manager.add_verified_domain(
                {"team_id": "jR2kmLs", "domain": "acme.com"}
            )

        assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION
        message = str(exc.value).lower()
        assert "platform administrator" in message
        assert VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE in exc.value.suggestions
        assert "by design" in VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE
        assert "always denied" in VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE

    @pytest.mark.asyncio
    async def test_add_403_differs_from_the_list_403(self, team_manager, mock_client):
        """The two privileges are not the same, and one blanket message would hide
        which is missing."""
        mock_client.add_team_verified_domain.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )
        mock_client.list_team_verified_domains.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )

        with pytest.raises(ToolError) as add_exc:
            await team_manager.add_verified_domain(
                {"team_id": "jR2kmLs", "domain": "acme.com"}
            )
        with pytest.raises(ToolError) as list_exc:
            await team_manager.list_verified_domains({"team_id": "jR2kmLs"})

        assert str(add_exc.value) != str(list_exc.value)
        assert "platform administrator" in str(add_exc.value).lower()
        assert "tenant administrator" in str(list_exc.value).lower()

    @pytest.mark.asyncio
    async def test_500_reraises(self, team_manager, mock_client):
        mock_client.add_team_verified_domain.side_effect = ReveniumAPIError(
            "Boom", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await team_manager.add_verified_domain(
                {"team_id": "jR2kmLs", "domain": "acme.com"}
            )


class TestTeamVerifiedDomainRemove:
    """TeamManager.remove_verified_domain."""

    @pytest.mark.asyncio
    async def test_missing_domain_raises_before_the_delete(self, team_manager, mock_client):
        with pytest.raises(ToolError) as exc:
            await team_manager.remove_verified_domain({"team_id": "jR2kmLs"})
        assert exc.value.field == "domain"
        mock_client.remove_team_verified_domain.assert_not_called()

    @pytest.mark.asyncio
    async def test_removes_the_named_domain(self, team_manager, mock_client):
        mock_client.remove_team_verified_domain.return_value = {}

        result = await team_manager.remove_verified_domain(
            {"team_id": "jR2kmLs", "domain": "acme.com"}
        )

        mock_client.remove_team_verified_domain.assert_called_once_with("jR2kmLs", "acme.com")
        assert result["removed"] is True
        assert result["domain"] == "acme.com"

    @pytest.mark.asyncio
    async def test_response_warns_that_re_adding_needs_revenium(
        self, team_manager, mock_client
    ):
        """Removal is tenant-reversible only in appearance: putting the domain back is
        platform-admin-only."""
        mock_client.remove_team_verified_domain.return_value = {}

        result = await team_manager.remove_verified_domain(
            {"team_id": "jR2kmLs", "domain": "acme.com"}
        )

        assert result["re_add_warning"] == VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE

    @pytest.mark.asyncio
    async def test_403_names_the_tenant_administrator(self, team_manager, mock_client):
        mock_client.remove_team_verified_domain.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.remove_verified_domain(
                {"team_id": "jR2kmLs", "domain": "acme.com"}
            )
        assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION
        assert "tenant administrator" in str(exc.value).lower()

    @pytest.mark.asyncio
    async def test_404_for_a_missing_domain_names_the_domain_not_the_team(
        self, team_manager, mock_client
    ):
        """The DELETE answers 404 both for a missing team and for a domain that
        is not on the list; the upstream body distinguishes them. Reporting a
        missing domain as 'team not found' sends the caller to verify a team id
        that is fine (live-caught on dev)."""
        mock_client.remove_team_verified_domain.side_effect = ReveniumAPIError(
            "Verified domain not found", status_code=404
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.remove_verified_domain(
                {"team_id": "jR2kmLs", "domain": "ghost.example"}
            )
        assert "not on team" in str(exc.value.message)
        assert "Team not found" not in str(exc.value.message)
        # The rejected domain rides on the error so an agent processing many
        # domains can tell which one was missing.
        assert "ghost.example" in str(exc.value.message)
        assert exc.value.value == "ghost.example"

    @pytest.mark.asyncio
    async def test_404_without_the_domain_wording_still_means_team_not_found(
        self, team_manager, mock_client
    ):
        """Only the upstream's own 'verified domain' wording reroutes the 404; a
        plain 404 keeps the shared team-not-found mapping."""
        mock_client.remove_team_verified_domain.side_effect = ReveniumAPIError(
            "Not Found", status_code=404
        )
        with pytest.raises(ToolError) as exc:
            await team_manager.remove_verified_domain(
                {"team_id": "jR2kmLs", "domain": "acme.com"}
            )
        assert "Team not found" in str(exc.value.message)

    @pytest.mark.asyncio
    async def test_500_reraises(self, team_manager, mock_client):
        mock_client.remove_team_verified_domain.side_effect = ReveniumAPIError(
            "Boom", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await team_manager.remove_verified_domain(
                {"team_id": "jR2kmLs", "domain": "acme.com"}
            )


class TestCustomerManagementIdentityPolicyActions:
    """The five new actions on the manage_customers surface."""

    @pytest.mark.asyncio
    async def test_all_five_actions_are_advertised(self, customer_mgmt):
        actions = await customer_mgmt._get_supported_actions()
        for action in (
            "get_attribution_identity_policy",
            "update_attribution_identity_policy",
            "list_verified_domains",
            "add_verified_domain",
            "remove_verified_domain",
        ):
            assert action in actions

    @pytest.mark.asyncio
    async def test_policy_read_action_renders_the_effective_wording(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.get_team_attribution_identity_policy = AsyncMock(
                return_value={"policy": "VERIFIED_DOMAIN_ONLY"}
            )

            result = await customer_mgmt.handle_action(
                "get_attribution_identity_policy", {"team_id": "jR2kmLs"}
            )

        assert isinstance(result[0], TextContent)
        assert "Effective attribution identity policy" in result[0].text
        assert "effective" in result[0].text.lower()
        assert ATTRIBUTION_POLICY_EFFECTIVE_NOTE in result[0].text

    @pytest.mark.asyncio
    async def test_policy_update_action_forwards_the_value(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.update_team_attribution_identity_policy = AsyncMock(
                return_value={"policy": "ALLOW_SELF_ASSERTED_UNVERIFIED"}
            )

            result = await customer_mgmt.handle_action(
                "update_attribution_identity_policy",
                {"team_id": "jR2kmLs", "policy": "ALLOW_SELF_ASSERTED_UNVERIFIED"},
            )

        mock_client.update_team_attribution_identity_policy.assert_awaited_once_with(
            "jR2kmLs", "ALLOW_SELF_ASSERTED_UNVERIFIED"
        )
        assert "ALLOW_SELF_ASSERTED_UNVERIFIED" in result[0].text

    @pytest.mark.asyncio
    async def test_list_action_renders_the_domains(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.list_team_verified_domains = AsyncMock(
                return_value=[
                    {"domain": "acme.com", "source": "ADMIN", "joinPolicy": "REQUEST"}
                ]
            )

            result = await customer_mgmt.handle_action(
                "list_verified_domains", {"team_id": "jR2kmLs"}
            )

        assert "acme.com" in result[0].text

    @pytest.mark.asyncio
    async def test_add_action_routes_and_renders(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.add_team_verified_domain = AsyncMock(
                return_value={"domain": "acme.com", "source": "ADMIN", "joinPolicy": "REQUEST"}
            )

            result = await customer_mgmt.handle_action(
                "add_verified_domain", {"team_id": "jR2kmLs", "domain": "acme.com"}
            )

        mock_client.add_team_verified_domain.assert_awaited_once_with("jR2kmLs", "acme.com")
        assert VERIFIED_DOMAIN_ADD_SEMANTICS_NOTE in result[0].text

    @pytest.mark.asyncio
    async def test_remove_action_routes_and_renders(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.remove_team_verified_domain = AsyncMock(return_value={})

            result = await customer_mgmt.handle_action(
                "remove_verified_domain", {"team_id": "jR2kmLs", "domain": "acme.com"}
            )

        mock_client.remove_team_verified_domain.assert_awaited_once_with(
            "jR2kmLs", "acme.com"
        )
        assert "removed from team jR2kmLs" in result[0].text

    @pytest.mark.asyncio
    async def test_capabilities_document_the_asymmetric_privileges(self, customer_mgmt):
        capabilities = await customer_mgmt._get_tool_capabilities()
        domains = next((c for c in capabilities if c.name == "Team Verified Domains"), None)
        policy = next(
            (c for c in capabilities if c.name == "Team Attribution Identity Policy"), None
        )
        assert domains is not None and policy is not None
        assert VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE in domains.limitations
        assert VERIFIED_DOMAIN_TENANT_PRIVILEGE_NOTE in domains.limitations
        assert ATTRIBUTION_POLICY_PRIVILEGE_NOTE in policy.limitations
        assert ATTRIBUTION_POLICY_EFFECTIVE_NOTE in policy.limitations

    @pytest.mark.asyncio
    async def test_schema_declares_policy_and_domain(self, customer_mgmt):
        """The tool schema must offer the parameters, or the actions are undrivable."""
        schema = await customer_mgmt._get_input_schema()
        assert "policy" in schema["properties"]
        assert "domain" in schema["properties"]
        assert schema["properties"]["action"]["enum"] == await customer_mgmt._get_supported_actions()


class TestDepartmentManagerList:
    """DepartmentManager.list_departments."""

    @pytest.mark.asyncio
    async def test_returns_units_with_string_ids(self, department_manager, mock_client):
        mock_client.get_departments.return_value = DEPARTMENTS_PAYLOAD

        result = await department_manager.list_departments({})

        assert result["action"] == "list_departments"
        assert result["resource_type"] == "departments"
        assert result["total_found"] == 2
        engineering = result["departments"][1]
        assert engineering["name"] == "Engineering"
        assert engineering["id"] == "173"
        assert engineering["parentId"] == "40"
        assert engineering["path"] == "/12/40/173/"
        assert engineering["source"] == "SCIM"
        assert result["id_type_note"] == DEPARTMENT_ID_STRING_NOTE

    @pytest.mark.asyncio
    async def test_root_unit_keeps_null_parent(self, department_manager, mock_client):
        mock_client.get_departments.return_value = DEPARTMENTS_PAYLOAD

        result = await department_manager.list_departments({})

        assert result["departments"][0]["parentId"] is None
        assert result["departments"][0]["id"] == "12"

    @pytest.mark.asyncio
    async def test_omitted_team_id_is_not_forwarded(self, department_manager, mock_client):
        await department_manager.list_departments({})
        mock_client.get_departments.assert_called_once_with(None)

    @pytest.mark.asyncio
    async def test_team_id_is_forwarded(self, department_manager, mock_client):
        result = await department_manager.list_departments({"team_id": " jR2kmLs "})
        mock_client.get_departments.assert_called_once_with("jR2kmLs")
        assert result["team_id"] == "jR2kmLs"

    @pytest.mark.asyncio
    async def test_empty_list_reports_zero_without_warning(self, department_manager, mock_client):
        mock_client.get_departments.return_value = []

        result = await department_manager.list_departments({})

        assert result["departments"] == []
        assert result["total_found"] == 0
        assert "warning" not in result

    @pytest.mark.asyncio
    async def test_non_list_response_degrades_with_warning(self, department_manager, mock_client):
        """A HAL page or error envelope must not crash, and must not read as 'no departments'."""
        mock_client.get_departments.return_value = {"_embedded": {"departments": []}}

        result = await department_manager.list_departments({})

        assert result["departments"] == []
        assert result["total_found"] == 0
        assert result["warning"] == DEPARTMENT_UNEXPECTED_SHAPE_NOTE

    @pytest.mark.asyncio
    async def test_malformed_entries_are_skipped_and_counted(self, department_manager, mock_client):
        mock_client.get_departments.return_value = [DEPARTMENTS_PAYLOAD[1], "not-a-unit", None]

        result = await department_manager.list_departments({})

        assert result["total_found"] == 1
        assert result["skipped_malformed_entries"] == 2

    @pytest.mark.asyncio
    async def test_api_error_propagates(self, department_manager, mock_client):
        mock_client.get_departments.side_effect = ReveniumAPIError("Boom", status_code=500)

        with pytest.raises(ReveniumAPIError):
            await department_manager.list_departments({})


class TestDepartmentFormatting:
    """_format_departments_text - the resolution-oriented rendering."""

    @pytest.mark.asyncio
    async def test_each_unit_is_greppable_by_name(self, department_manager, mock_client):
        mock_client.get_departments.return_value = DEPARTMENTS_PAYLOAD
        result = await department_manager.list_departments({})

        text = _format_departments_text(result)

        assert "Found 2 department(s)" in text
        assert "- Engineering | id=173 | parentId=40 | path=/12/40/173/ | source=SCIM" in text
        assert "- Acme Corp | id=12 | parentId=None | path=/12/ | source=MANUAL" in text
        assert DEPARTMENT_ID_STRING_NOTE in text

    def test_empty_listing_says_no_departments(self):
        text = _format_departments_text(
            {"action": "list_departments", "departments": [], "total_found": 0}
        )

        assert "No departments found" in text
        assert "read-only" in text

    def test_unexpected_shape_warning_leads_the_text(self):
        text = _format_departments_text(
            {
                "action": "list_departments",
                "departments": [],
                "total_found": 0,
                "warning": DEPARTMENT_UNEXPECTED_SHAPE_NOTE,
            }
        )

        assert "WARNING:" in text
        assert DEPARTMENT_UNEXPECTED_SHAPE_NOTE in text

    def test_team_scope_is_named(self):
        text = _format_departments_text(
            {"action": "list_departments", "team_id": "jR2kmLs", "departments": [], "total_found": 0}
        )

        assert "for team jR2kmLs" in text


class TestCustomerValidator:

    @pytest.mark.asyncio
    async def test_get_capabilities_with_ucm(self):
        mock_ucm = MagicMock()
        mock_ucm.ucm = MagicMock()
        mock_ucm.ucm.get_capabilities = AsyncMock(return_value={
            "resource_types": ["organizations", "users"],
            "schemas": {"subscribers": {"required": ["email"]}},
        })
        validator = CustomerValidator(ucm_integration_helper=mock_ucm)
        result = await validator.get_capabilities()
        assert result == {
            "resource_types": ["organizations", "users"],
            "schemas": {"subscribers": {"required": ["email"]}},
        }

    @pytest.mark.asyncio
    async def test_get_capabilities_ucm_failure_falls_back(self):
        """When UCM fails, falls back to schema_discovery or hardcoded."""
        mock_ucm = MagicMock()
        mock_ucm.ucm = MagicMock()
        mock_ucm.ucm.get_capabilities = AsyncMock(side_effect=RuntimeError("UCM down"))
        validator = CustomerValidator(ucm_integration_helper=mock_ucm)
        # Force no schema_discovery
        validator.schema_discovery = None
        result = await validator.get_capabilities()
        # Should return hardcoded fallback
        assert "resource_types" in result
        assert "organizations" in result["resource_types"]

    @pytest.mark.asyncio
    async def test_get_capabilities_no_ucm_no_schema_returns_fallback(self):
        validator = CustomerValidator(ucm_integration_helper=None)
        validator.schema_discovery = None
        result = await validator.get_capabilities()
        assert "resource_types" in result
        assert "user_roles" in result

    @pytest.mark.asyncio
    async def test_get_capabilities_schema_discovery_fallback(self):
        """Falls back to schema_discovery when no UCM."""
        mock_schema = MagicMock()
        mock_schema.get_customer_capabilities.return_value = {
            "resource_types": ["organizations"],
            "schemas": {"subscribers": {"required": ["email"]}},
        }
        validator = CustomerValidator(ucm_integration_helper=None)
        validator.schema_discovery = mock_schema
        result = await validator.get_capabilities()
        assert result == {
            "resource_types": ["organizations"],
            "schemas": {"subscribers": {"required": ["email"]}},
        }

    def test_get_examples_returns_all_examples(self):
        validator = CustomerValidator()
        validator.schema_discovery = None
        result = validator.get_examples()
        assert "examples" in result
        # users, subscribers, organizations, teams + team marketplace settings
        assert len(result["examples"]) == 5

    def test_get_examples_for_teams_includes_marketplace_settings(self):
        validator = CustomerValidator()
        validator.schema_discovery = None
        result = validator.get_examples(resource_type="teams")
        names = [example["name"] for example in result["examples"]]
        assert "Update Team Internal-Marketplace Settings" in names

    def test_get_examples_for_specific_resource_type(self):
        validator = CustomerValidator()
        validator.schema_discovery = None
        result = validator.get_examples(resource_type="users")
        assert "examples" in result
        assert len(result["examples"]) == 1
        assert MARKETPLACE_SETTINGS_EXAMPLE not in result["examples"]

    def test_get_examples_for_unknown_resource_type_excludes_marketplace_settings(self):
        """The catch-all must honour the same guard as the teams branch."""
        validator = CustomerValidator()
        validator.schema_discovery = None
        result = validator.get_examples(resource_type="products")
        names = [example["name"] for example in result["examples"]]
        assert "Update Team Internal-Marketplace Settings" not in names

    def test_get_examples_schema_discovery_teams_includes_marketplace_settings(self):
        mock_schema = MagicMock()
        mock_schema.get_customer_examples.return_value = {
            "examples": [{"name": "Create Team", "template": {"name": "Dev"}}]
        }
        validator = CustomerValidator()
        validator.schema_discovery = mock_schema
        result = validator.get_examples(resource_type="teams")
        names = [example["name"] for example in result["examples"]]
        assert "Update Team Internal-Marketplace Settings" in names

    def test_get_examples_schema_discovery_other_type_excludes_marketplace_settings(self):
        mock_schema = MagicMock()
        mock_schema.get_customer_examples.return_value = {
            "examples": [{"name": "Create Product", "template": {"name": "Plan"}}]
        }
        validator = CustomerValidator()
        validator.schema_discovery = mock_schema
        result = validator.get_examples(resource_type="products")
        names = [example["name"] for example in result["examples"]]
        assert "Update Team Internal-Marketplace Settings" not in names

    def test_get_examples_injects_the_marketplace_example_once(self):
        """Repeated calls share the module-level example, so the guard must not stack it."""
        validator = CustomerValidator()
        validator.schema_discovery = None
        first = validator.get_examples(resource_type="teams")
        second = validator.get_examples(resource_type="teams")
        for result in (first, second):
            names = [example["name"] for example in result["examples"]]
            assert names.count("Update Team Internal-Marketplace Settings") == 1

    def test_get_roles_returns_structure(self):
        validator = CustomerValidator()
        roles = validator.get_roles()
        assert "roles_by_resource_type" in roles
        assert "users" in roles["roles_by_resource_type"]
        assert "subscribers" in roles["roles_by_resource_type"]

    def test_role_guide_never_offers_the_administrator_role(self):
        roles = CustomerValidator().get_roles()
        for example in roles["examples"].values():
            assert "ROLE_TENANT_ADMIN" not in example["roles"]
        user_roles = roles["roles_by_resource_type"]["users"]["available_roles"]
        assert user_roles[0]["name"] == "ROLE_API_CONSUMER"
        assert any(role["name"] == "ROLE_TENANT_ADMIN" for role in user_roles)

    @pytest.mark.asyncio
    async def test_validate_configuration_no_schema_raises(self):
        validator = CustomerValidator()
        validator.schema_discovery = None
        with pytest.raises(ToolError) as exc_info:
            await validator.validate_configuration("organizations", {"name": "Test"})
        assert "unavailable" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_validate_configuration_takes_the_warnings_from_the_schema(self):
        mock_schema = MagicMock()
        mock_schema.customer_create_advice.return_value = {"warnings": ["w"], "next_steps": ["s"]}
        validator = CustomerValidator()
        validator.schema_discovery = mock_schema
        result = await validator.validate_configuration("organizations", {"name": "Test"}, dry_run=True)
        assert result["valid"] is True
        assert result["warnings"] == ["w"]
        assert result["suggestions"][0]["next_steps"] == ["s"]
        mock_schema.customer_create_advice.assert_called_once_with({"name": "Test"}, "organizations")


class TestListHeadingNamesThePlatformTotal:
    """The list heading counts the page against the platform total, never the page as the total."""

    @staticmethod
    def _stub_list(mock_client, client_method, rows, page_info):
        setattr(mock_client, client_method, AsyncMock(return_value={}))
        mock_client._extract_embedded_data.return_value = rows
        mock_client._extract_pagination_info.return_value = page_info

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "resource_type, client_method",
        [
            ("users", "get_users"),
            ("subscribers", "get_subscribers"),
            ("organizations", "get_organizations"),
            ("teams", "get_teams"),
        ],
    )
    async def test_heading_counts_the_page_against_the_platform_total(
        self, customer_mgmt, resource_type, client_method
    ):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            self._stub_list(
                mock_client,
                client_method,
                [{"id": f"r{i}"} for i in range(20)],
                {"size": 20, "number": 0, "totalPages": 25, "totalElements": 500},
            )

            result = await customer_mgmt.handle_action("list", {"resource_type": resource_type})

        heading, body = result[0].text.split("\n\n", 1)
        assert heading == f"Found 20 of 500 {resource_type} (page 1 of 25):"
        assert json.loads(body)["total_records"] == 500

    @pytest.mark.asyncio
    async def test_heading_without_a_platform_total_never_calls_the_page_the_total(
        self, customer_mgmt
    ):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            self._stub_list(mock_client, "get_users", [{"id": f"r{i}"} for i in range(20)], {})

            result = await customer_mgmt.handle_action("list", {"resource_type": "users"})

        heading = result[0].text.split("\n", 1)[0]
        assert heading == (
            "Found 20 users on page 1; the platform reported no total, so more may exist:"
        )
        assert "of 20" not in heading

    @pytest.mark.asyncio
    async def test_page_given_as_text_is_read_as_a_number(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            self._stub_list(
                mock_client,
                "get_users",
                [{"id": f"r{i}"} for i in range(20)],
                {"size": 20, "number": 1, "totalPages": 25, "totalElements": 500},
            )

            result = await customer_mgmt.handle_action(
                "list", {"resource_type": "users", "page": "1"}
            )

        assert "(page 2 of 25)" in result[0].text.split("\n", 1)[0]
        mock_client.get_users.assert_awaited_once()
        assert mock_client.get_users.await_args.kwargs["page"] == 1

    @pytest.mark.asyncio
    async def test_page_past_the_end_says_so(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            self._stub_list(
                mock_client,
                "get_users",
                [],
                {"size": 20, "number": 30, "totalPages": 25, "totalElements": 500},
            )

            result = await customer_mgmt.handle_action(
                "list", {"resource_type": "users", "page": 30}
            )

        assert result[0].text.split("\n", 1)[0] == (
            "Page 31 is past the last page (25 pages); the platform reports 500 users "
            "in total. Pass page=0 for the first page."
        )


# ===========================================================================
# CustomerAnalytics Tests
# ===========================================================================


class TestCustomerAnalytics:

    @pytest.mark.asyncio
    async def test_analyze_unknown_type_raises(self, mock_client):
        analytics = CustomerAnalytics(mock_client)
        with pytest.raises(ToolError):
            await analytics.analyze_customers({"resource_type": "widgets"})



# ===========================================================================
# CustomerManagement handle_action routing tests
# ===========================================================================


class TestCustomerManagementHandleAction:

    @pytest.mark.asyncio
    async def test_create_organization_without_parent_sends_no_parent_id(
        self, customer_mgmt, mock_client
    ):
        mock_client.create_organization.return_value = {"id": "o1", "name": "Acme"}
        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
        ):
            result = await customer_mgmt.handle_action(
                "create",
                {"resource_type": "organizations", "resource_data": {"name": "Acme"}},
            )
        sent = mock_client.create_organization.await_args.args[0]
        assert "parentId" not in sent
        assert sent["tenantId"] == "test_tenant_id"
        assert "created successfully" in result[0].text.lower()

    @pytest.mark.asyncio
    async def test_create_organization_with_explicit_parent_nests_it(
        self, customer_mgmt, mock_client
    ):
        mock_client.create_organization.return_value = {"id": "o2", "name": "Acme"}
        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
        ):
            result = await customer_mgmt.handle_action(
                "create",
                {
                    "resource_type": "organizations",
                    "resource_data": {"name": "Acme", "parentId": "parent_org_9"},
                },
            )
        sent = mock_client.create_organization.await_args.args[0]
        assert sent["parentId"] == "parent_org_9"
        assert sent["tenantId"] == "test_tenant_id"
        assert "created successfully" in result[0].text.lower()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("dry_run", [False, True])
    @pytest.mark.parametrize(
        "resource_data",
        [{"firstName": "John", "lastName": "Doe"}, {"email": None}, {"email": "   "}],
    )
    @pytest.mark.parametrize("resource_type", ["users", "subscribers"])
    async def test_name_only_person_create_is_refused_asking_for_an_email(
        self, customer_mgmt, mock_client, resource_type, resource_data, dry_run
    ):
        mock_client.create_user.return_value = {"id": "u1"}
        mock_client.create_subscriber.return_value = {"id": "s1"}
        arguments = {"resource_type": resource_type, "resource_data": resource_data}
        if dry_run:
            arguments["dry_run"] = True
        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
        ), patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            with pytest.raises(ToolError) as exc:
                await customer_mgmt.handle_action("create", arguments)
        assert exc.value.error_code == ErrorCodes.VALIDATION_ERROR
        assert "email is required" in exc.value.message.lower()
        assert "json" not in exc.value.message.lower()
        if resource_type == "subscribers":
            assert "organizationIds" in exc.value.message
        mock_client.create_user.assert_not_awaited()
        mock_client.create_subscriber.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_refusal_text_reaches_the_caller_through_standardized_execution(
        self, mock_client
    ):
        mock_client.create_user.return_value = {"id": "u1"}
        with patch.object(
            CustomerManagement,
            "get_client",
            new_callable=AsyncMock,
            return_value=mock_client,
        ), patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            with pytest.raises(ToolError) as exc:
                await standardized_tool_execution(
                    "manage_customers",
                    "create",
                    {
                        "resource_type": "users",
                        "resource_data": {"firstName": "John", "lastName": "Doe"},
                    },
                    CustomerManagement,
                )
        assert "email is required" in exc.value.message.lower()
        assert "Tool execution failed" not in exc.value.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("dry_run", [False, True])
    async def test_user_create_without_a_derivable_last_name_is_refused(
        self, customer_mgmt, mock_client, dry_run
    ):
        mock_client.create_user.return_value = {"id": "u1"}
        arguments = {
            "resource_type": "users",
            "resource_data": {"email": "solo@example.com"},
        }
        if dry_run:
            arguments["dry_run"] = True
        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
        ), patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            with pytest.raises(ToolError) as exc:
                await customer_mgmt.handle_action("create", arguments)
        assert "lastName is required" in exc.value.message
        mock_client.create_user.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_subscriber_create_dry_run_without_organization_is_refused_like_the_real_create(
        self, customer_mgmt, mock_client
    ):
        mock_client.create_subscriber.return_value = {"id": "s1"}
        messages = []
        for dry_run in (False, True):
            arguments = {
                "resource_type": "subscribers",
                "resource_data": {"email": "solo@example.com"},
            }
            if dry_run:
                arguments["dry_run"] = True
            with patch.object(
                customer_mgmt,
                "get_client",
                new_callable=AsyncMock,
                return_value=mock_client,
            ), patch(
                "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
                return_value=None,
            ):
                with pytest.raises(ToolError) as exc:
                    await customer_mgmt.handle_action("create", arguments)
            messages.append(exc.value.message)
        assert messages[0] == messages[1]
        assert "organizationIds" in messages[0]

    @pytest.mark.asyncio
    async def test_subscriber_create_dry_run_shows_the_organization_it_will_send(
        self, customer_mgmt, mock_client
    ):
        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
        ):
            result = await customer_mgmt.handle_action(
                "create",
                {
                    "resource_type": "subscribers",
                    "dry_run": True,
                    "resource_data": {
                        "email": "solo@example.com",
                        "organizationIds": ["org_acme"],
                    },
                },
            )
        text = result[0].text
        preview = text.split("**Resource Data:** ", 1)[1].split("\n\n", 1)[0]
        data = json.loads(preview)
        assert "lastName" not in data
        assert data["organizationIds"] == ["org_acme"]
        mock_client.create_subscriber.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unknown_action_raises_tool_error(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = MagicMock()
            with pytest.raises(ToolError) as exc_info:
                await customer_mgmt.handle_action("nonexistent_action", {})
            assert "unknown action" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_list_action_routes_to_users(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.get_users = AsyncMock(return_value={})
            mock_client._extract_embedded_data.return_value = [{"id": "u1"}]
            mock_client._extract_pagination_info.return_value = {"totalPages": 1, "totalElements": 1}

            result = await customer_mgmt.handle_action("list", {"resource_type": "users"})

            assert len(result) >= 1
            assert isinstance(result[0], TextContent)

    @pytest.mark.asyncio
    async def test_list_invalid_resource_type_raises(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = MagicMock()
            with pytest.raises(ToolError):
                await customer_mgmt.handle_action("list", {"resource_type": "widgets"})

    @pytest.mark.asyncio
    async def test_get_action_routes_to_organizations(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.get_organization_by_id = AsyncMock(return_value={"id": "o1", "name": "Org"})

            result = await customer_mgmt.handle_action("get", {
                "resource_type": "organizations", "organization_id": "o1"
            })
            assert isinstance(result[0], TextContent)
            assert "Org" in result[0].text or "o1" in result[0].text

    @pytest.mark.asyncio
    async def test_create_dry_run(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = MagicMock()

            result = await customer_mgmt.handle_action("create", {
                "resource_type": "organizations",
                "resource_data": {"name": "Test Org"},
                "dry_run": True,
            })

            assert "DRY RUN" in result[0].text
            assert "Test Org" in result[0].text

    @pytest.mark.asyncio
    async def test_update_dry_run(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = MagicMock()

            result = await customer_mgmt.handle_action("update", {
                "resource_type": "organizations",
                "organization_id": "o1",
                "organization_data": {"name": "New Name"},
                "dry_run": True,
            })

            assert "DRY RUN" in result[0].text

    @pytest.mark.asyncio
    async def test_delete_dry_run(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = MagicMock()

            result = await customer_mgmt.handle_action("delete", {
                "resource_type": "users",
                "user_id": "u1",
                "dry_run": True,
            })

            assert "DRY RUN" in result[0].text
            assert "cannot be undone" in result[0].text.lower()

    @pytest.mark.asyncio
    async def test_get_capabilities_action(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = MagicMock()
            customer_mgmt.validator.schema_discovery = None
            customer_mgmt.validator.ucm_helper = None

            result = await customer_mgmt.handle_action("get_capabilities", {})

            assert len(result) >= 1
            assert isinstance(result[0], TextContent)
            assert "capabilities" in result[0].text.lower()

    @pytest.mark.asyncio
    async def test_get_examples_action(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = MagicMock()
            customer_mgmt.validator.schema_discovery = None

            result = await customer_mgmt.handle_action("get_examples", {})

            assert isinstance(result[0], TextContent)
            assert "examples" in result[0].text.lower()

    @pytest.mark.asyncio
    async def test_get_roles_action(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = MagicMock()

            result = await customer_mgmt.handle_action("get_roles", {})

            assert isinstance(result[0], TextContent)
            assert "role" in result[0].text.lower()

    @pytest.mark.asyncio
    async def test_get_roles_creation_example_uses_the_api_consumer_role(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = MagicMock()

            result = await customer_mgmt.handle_action("get_roles", {})

        text = result[0].text
        creation_example = text.split("### User Creation (with roles)", 1)[1]
        assert '"roles": ["ROLE_API_CONSUMER"]' in creation_example
        assert '"roles": ["ROLE_TENANT_ADMIN"]' not in text
        assert "Admin User" not in text
        assert "Power User" not in text

    @pytest.mark.asyncio
    async def test_get_relationships_is_not_offered(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = MagicMock()

            with pytest.raises(ToolError) as exc_info:
                await customer_mgmt.handle_action(
                    "get_relationships", {"resource_type": "organizations", "resource_id": "abc1234"}
                )
            assert exc_info.value.error_code == ErrorCodes.ACTION_NOT_SUPPORTED

            assert "get_relationships" not in await customer_mgmt._get_supported_actions()
            schema = await customer_mgmt._get_input_schema()
            assert "get_relationships" not in schema["properties"]["action"]["enum"]

            metadata = await customer_mgmt.handle_action("get_tool_metadata", {})
            assert "get_relationships" not in metadata[0].text
            summary = await customer_mgmt.handle_action("get_agent_summary", {})
            assert "get_relationships" not in summary[0].text

    @pytest.mark.asyncio
    async def test_analyze_action(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.get_organizations = AsyncMock(return_value={})
            mock_client._extract_embedded_data.return_value = [{"status": "active"}]
            mock_client._extract_pagination_info.return_value = {"totalElements": 1}

            result = await customer_mgmt.handle_action("analyze", {
                "resource_type": "organizations"
            })

            assert isinstance(result[0], TextContent)
            assert "analytics" in result[0].text.lower()

    @pytest.mark.asyncio
    async def test_create_with_legacy_data_key(self, customer_mgmt):
        """Create action falls back to legacy user_data key when resource_data not provided."""
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.get_users = AsyncMock()
            mock_client.create_user = AsyncMock(return_value={"id": "u_new"})
            with patch(
                "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
                return_value=None,
            ):
                result = await customer_mgmt.handle_action("create", {
                    "resource_type": "users",
                    "user_data": {"email": "u@c.com", "firstName": "U", "lastName": "C", "roles": ["ROLE_API_CONSUMER"]},
                    "auto_generate": False,
                })
            assert isinstance(result[0], TextContent)
            assert "created successfully" in result[0].text.lower()

    @pytest.mark.asyncio
    async def test_delete_routes_to_correct_manager(self, customer_mgmt):
        """Delete action routes to the correct manager based on resource_type."""
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.delete_organization = AsyncMock(return_value={"deleted": True})

            result = await customer_mgmt.handle_action("delete", {
                "resource_type": "organizations",
                "organization_id": "o_del",
            })

            assert "deleted successfully" in result[0].text.lower()
            mock_client.delete_organization.assert_called_once_with("o_del")

    @pytest.mark.asyncio
    async def test_lookup_user_action_routes_to_user_manager(self, customer_mgmt):
        """lookup_user action routes to UserManager.lookup_user and renders a result."""
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.lookup_user_by_email = AsyncMock(
                return_value={"id": "u1", "email": "joao@acme.com"}
            )

            result = await customer_mgmt.handle_action("lookup_user", {"email": "joao@acme.com"})

            assert isinstance(result[0], TextContent)
            assert "joao@acme.com" in result[0].text
            mock_client.lookup_user_by_email.assert_called_once_with("joao@acme.com")

    @pytest.mark.asyncio
    async def test_lookup_subscriber_action_routes_to_subscriber_manager(self, customer_mgmt):
        """lookup_subscriber action routes to SubscriberManager.lookup_subscriber."""
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.lookup_subscriber_by_email = AsyncMock(
                return_value={"id": "s1", "subscriberId": "sub1", "email": "joao@acme.com"}
            )

            result = await customer_mgmt.handle_action(
                "lookup_subscriber", {"email": "joao@acme.com"}
            )

            assert isinstance(result[0], TextContent)
            assert "joao@acme.com" in result[0].text
            mock_client.lookup_subscriber_by_email.assert_called_once_with("joao@acme.com")

    @pytest.mark.asyncio
    async def test_lookup_user_action_malformed_email_makes_no_api_call(self, customer_mgmt):
        """Boundary validation trips before any client call for a malformed email."""
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.lookup_user_by_email = AsyncMock()

            with pytest.raises(ToolError):
                await customer_mgmt.handle_action("lookup_user", {"email": "garbage"})

            mock_client.lookup_user_by_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_lookup_actions_in_supported_actions(self, customer_mgmt):
        """lookup_user and lookup_subscriber are advertised as supported actions."""
        actions = await customer_mgmt._get_supported_actions()
        assert "lookup_user" in actions
        assert "lookup_subscriber" in actions

    @pytest.mark.asyncio
    async def test_get_marketplace_settings_action_routes_to_team_manager(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.get_team_marketplace_settings = AsyncMock(
                return_value={"internalMarketplaceNames": ["acme-internal"]}
            )

            result = await customer_mgmt.handle_action(
                "get_marketplace_settings", {"team_id": "jR2kmLs"}
            )

            assert isinstance(result[0], TextContent)
            assert "acme-internal" in result[0].text
            mock_client.get_team_marketplace_settings.assert_called_once_with("jR2kmLs")

    @pytest.mark.asyncio
    async def test_update_marketplace_settings_action_reads_then_writes(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.get_team_marketplace_settings = AsyncMock(
                return_value={"internalMarketplaceNames": ["revenium-tools"]}
            )
            mock_client.update_team_marketplace_settings = AsyncMock(
                return_value={
                    "internalMarketplaceNames": ["revenium-tools", "acme-internal"]
                }
            )

            result = await customer_mgmt.handle_action(
                "update_marketplace_settings",
                {"team_id": "jR2kmLs", "marketplace_names": ["acme-internal"]},
            )

            mock_client.get_team_marketplace_settings.assert_called_once_with("jR2kmLs")
            sent_payload = mock_client.update_team_marketplace_settings.call_args[0][1]
            assert sent_payload == {
                "internalMarketplaceNames": ["revenium-tools", "acme-internal"]
            }
            assert isinstance(result[0], TextContent)
            assert "THIRD_PARTY" in result[0].text
            assert "WARNING" not in result[0].text

    @pytest.mark.asyncio
    async def test_update_marketplace_settings_renders_divergence_warning(self, customer_mgmt):
        """A stored list that disagrees with the sent list must lead the rendered text."""
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.get_team_marketplace_settings = AsyncMock(
                return_value={"internalMarketplaceNames": []}
            )
            mock_client.update_team_marketplace_settings = AsyncMock(
                return_value={"internalMarketplaceNames": ["added-elsewhere"]}
            )

            result = await customer_mgmt.handle_action(
                "update_marketplace_settings",
                {"team_id": "jR2kmLs", "marketplace_names": ["acme-internal"]},
            )

            assert "WARNING" in result[0].text
            assert MARKETPLACE_DIVERGENCE_NOTE in result[0].text
            assert "added-elsewhere" in result[0].text

    @pytest.mark.asyncio
    async def test_update_marketplace_settings_missing_names_makes_no_api_call(
        self, customer_mgmt
    ):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.get_team_marketplace_settings = AsyncMock()
            mock_client.update_team_marketplace_settings = AsyncMock()

            with pytest.raises(ToolError):
                await customer_mgmt.handle_action(
                    "update_marketplace_settings", {"team_id": "jR2kmLs"}
                )

            mock_client.get_team_marketplace_settings.assert_not_called()
            mock_client.update_team_marketplace_settings.assert_not_called()

    @pytest.mark.asyncio
    async def test_marketplace_actions_in_supported_actions(self, customer_mgmt):
        actions = await customer_mgmt._get_supported_actions()
        assert "get_marketplace_settings" in actions
        assert "update_marketplace_settings" in actions

    @pytest.mark.asyncio
    async def test_capabilities_text_documents_marketplace_settings(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = MagicMock()
            result = await customer_mgmt.handle_action("get_capabilities", {})

        text = result[0].text
        assert "get_marketplace_settings" in text
        assert "update_marketplace_settings" in text
        assert "THIRD_PARTY" in text
        assert MARKETPLACE_CONCURRENCY_NOTE in text

    @pytest.mark.asyncio
    async def test_marketplace_capability_advertised_in_metadata(self, customer_mgmt):
        capabilities = await customer_mgmt._get_tool_capabilities()
        names = [c.name for c in capabilities]
        assert "Team Internal-Marketplace Settings" in names

    @pytest.mark.asyncio
    async def test_marketplace_capability_states_the_concurrency_limitation(
        self, customer_mgmt
    ):
        """The read-merge-PUT cannot be made atomic, so the limitation is advertised."""
        capabilities = await customer_mgmt._get_tool_capabilities()
        marketplace = next(
            c for c in capabilities if c.name == "Team Internal-Marketplace Settings"
        )
        assert MARKETPLACE_CONCURRENCY_NOTE in marketplace.limitations


class TestDepartmentMalformedEntries:
    """Review round on PR #325: malformed entries must warn, never masquerade."""

    @pytest.mark.asyncio
    async def test_all_malformed_list_warns_instead_of_reading_as_empty_org(self, department_manager):
        department_manager.client.get_departments.return_value = ["junk", 42, {"name": "NoId"}]
        result = await department_manager.list_departments({})
        assert result["skipped_malformed_entries"] == 3
        assert result["departments"] == []
        assert "upstream data or contract problem" in result["warning"]
        text = _format_departments_text(result)
        assert "WARNING:" in text
        assert "An organization with no departments defined" not in text

    @pytest.mark.asyncio
    async def test_partially_malformed_list_warns_and_lists_the_rest(self, department_manager):
        department_manager.client.get_departments.return_value = [
            {"id": 173, "name": "Payments", "parentId": None, "path": "/173/", "source": "MANUAL"},
            {"name": "NoId"},
        ]
        result = await department_manager.list_departments({})
        assert result["total_found"] == 1
        assert result["skipped_malformed_entries"] == 1
        assert "well-formed entries" in result["warning"]
        text = _format_departments_text(result)
        assert "WARNING:" in text and "Payments | id=173" in text

    @pytest.mark.asyncio
    async def test_entry_with_non_numeric_id_is_classified_malformed(self, department_manager):
        department_manager.client.get_departments.return_value = [
            {"id": "not-a-number", "name": "Weird"},
            {"id": None, "name": "Missing"},
        ]
        result = await department_manager.list_departments({})
        assert result["departments"] == []
        assert result["skipped_malformed_entries"] == 2


class TestIntrospectionSchemaRequired:
    """PR #325 review (Greptile P1): only action is universally required."""

    @pytest.mark.asyncio
    async def test_name_is_not_required_so_advertised_reads_validate(self, customer_mgmt):
        schema = await customer_mgmt._get_input_schema()
        assert schema["required"] == ["action"]
        assert "team_id" in schema["properties"]

    @pytest.mark.asyncio
    async def test_create_conditionally_requires_the_container_the_closure_accepts(
        self, customer_mgmt
    ):
        # The create requirement must name resource_data — the parameter the
        # registered closure actually takes — not a top-level name the tool
        # would reject as an unexpected argument.
        schema = await customer_mgmt._get_input_schema()
        create_rule = next(
            c for c in schema["allOf"]
            if c["if"]["properties"]["action"] == {"const": "create"}
        )
        assert create_rule["then"]["required"] == ["resource_data"]
        # The container alone is not enough (minProperties), and the key-field
        # requirement is per resource type, matching the runtime: name for
        # organizations/teams, email for users/subscribers (plus
        # organizationIds for subscribers).
        assert create_rule["then"]["properties"]["resource_data"]["minProperties"] == 1
        untyped_rule = next(
            c for c in schema["allOf"]
            if "not" in c["if"] and c["if"]["not"] == {"required": ["resource_type"]}
        )
        # handle_action defaults an omitted resource_type to organizations, so
        # the untyped create inherits the organization requirement.
        assert untyped_rule["then"]["properties"]["resource_data"]["required"] == ["name"]
        org_rule = next(
            c for c in schema["allOf"]
            if c["if"]["properties"].get("resource_type", {}).get("enum") == ["organizations", "teams"]
        )
        assert org_rule["then"]["properties"]["resource_data"]["required"] == ["name"]
        person_rule = next(
            c for c in schema["allOf"]
            if c["if"]["properties"].get("resource_type", {}).get("enum") == ["users", "subscribers"]
        )
        person_data = person_rule["then"]["properties"]["resource_data"]
        assert person_data["required"] == ["email"]
        assert "anyOf" not in person_data
        subscriber_rule = next(
            c for c in schema["allOf"]
            if c["if"]["properties"].get("resource_type") == {"const": "subscribers"}
        )
        subscriber_data = subscriber_rule["then"]["properties"]["resource_data"]
        assert subscriber_data["required"] == ["organizationIds"]
        assert "name" not in schema["properties"]
        assert "resource_data" in schema["properties"]
        assert "resource_type" in schema["properties"]


    @pytest.mark.asyncio
    async def test_resource_data_description_matches_the_server(self, customer_mgmt):
        schema = await customer_mgmt._get_input_schema()
        description = schema["properties"]["resource_data"]["description"]
        assert USER_LAST_NAME_FROM_EMAIL in description
        assert "organizationIds" in description
        assert "auto-generated from it" not in description
        assert "auto-generated from name" not in description

    @pytest.mark.asyncio
    async def test_subscriber_organization_ids_schema_rejects_blank_ids_like_the_runtime(
        self, customer_mgmt
    ):
        # The runtime refuses a whitespace-only organization id, so the schema
        # must not advertise one as valid.
        import re

        schema = await customer_mgmt._get_input_schema()
        subscriber_rule = next(
            c for c in schema["allOf"]
            if c["if"]["properties"].get("resource_type") == {"const": "subscribers"}
        )
        items = subscriber_rule["then"]["properties"]["resource_data"]["properties"][
            "organizationIds"
        ]["items"]
        pattern = items.get("pattern")
        assert pattern is not None
        assert re.search(pattern, " ") is None
        assert re.search(pattern, "org_acme") is not None


class TestDepartmentFeatureFlagGate:
    """PR #325 cross-repo review: the endpoint is behind a default-OFF tenant flag."""

    @pytest.mark.asyncio
    async def test_403_maps_to_the_feature_flag_explanation(self, department_manager):
        from src.revenium_mcp_server.client import ReveniumAPIError
        from src.revenium_mcp_server.common.error_handling import ToolError

        department_manager.client.get_departments.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )
        with pytest.raises(ToolError) as excinfo:
            await department_manager.list_departments({})
        assert "not enabled for this tenant" in str(excinfo.value.message)
        assert any("org-unit-attribution-enabled" in s for s in excinfo.value.suggestions)

    @pytest.mark.asyncio
    async def test_non_403_api_errors_still_propagate(self, department_manager):
        from src.revenium_mcp_server.client import ReveniumAPIError

        department_manager.client.get_departments.side_effect = ReveniumAPIError(
            "boom", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await department_manager.list_departments({})


class TestCustomerManagementDepartmentAction:
    """The list_departments action on manage_customers."""

    @pytest.mark.asyncio
    async def test_action_renders_units(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.get_departments = AsyncMock(return_value=DEPARTMENTS_PAYLOAD)

            result = await customer_mgmt.handle_action("list_departments", {})

            assert isinstance(result[0], TextContent)
            assert "Engineering" in result[0].text
            assert "id=173" in result[0].text
            mock_client.get_departments.assert_awaited_once_with(None)

    @pytest.mark.asyncio
    async def test_action_forwards_team_id(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_gc.return_value = mock_client
            mock_client.get_departments = AsyncMock(return_value=[])

            result = await customer_mgmt.handle_action("list_departments", {"team_id": "jR2kmLs"})

            mock_client.get_departments.assert_awaited_once_with("jR2kmLs")
            assert "No departments found for team jR2kmLs" in result[0].text

    @pytest.mark.asyncio
    async def test_action_is_advertised(self, customer_mgmt):
        actions = await customer_mgmt._get_supported_actions()
        assert "list_departments" in actions

    @pytest.mark.asyncio
    async def test_capability_documents_the_string_id_rule(self, customer_mgmt):
        capabilities = await customer_mgmt._get_tool_capabilities()
        department_capability = next(
            (c for c in capabilities if "Department" in c.name), None
        )
        assert department_capability is not None
        assert DEPARTMENT_ID_STRING_NOTE in department_capability.limitations


class TestDepartmentRemovalDryRun:
    """BACK-3353, BACK-5047: dry_run previews a removal and sends nothing."""

    @pytest.mark.asyncio
    async def test_dry_run_delete_previews_without_calling_the_client(
        self, department_manager, mock_client
    ):
        result = await department_manager.delete_department_person(
            {"person_id": 97, "dry_run": True}
        )

        assert result["dry_run"] is True
        assert result["effect"] == DEPARTMENT_PERSON_DELETE_NOTE
        assert "deleted" not in result
        mock_client.delete_department_person.assert_not_awaited()
        mock_client.delete_department_person_by_email.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dry_run_clear_previews_without_calling_the_client(
        self, department_manager, mock_client
    ):
        result = await department_manager.clear_department_assignment(
            {"email": "ash@acme.com", "dry_run": True}
        )

        assert result["dry_run"] is True
        assert result["effect"] == DEPARTMENT_ASSIGNMENT_CLEAR_NOTE
        mock_client.clear_department_assignment_by_email.assert_not_awaited()

    def test_preview_text_names_the_target_and_the_call_that_applies_it(self):
        text = _format_department_removal_text(
            {
                "action": "delete_department_person",
                "resource_type": "department_persons",
                "team_id": "jR2kmLs",
                "person_id": 97,
                "effect": DEPARTMENT_PERSON_DELETE_NOTE,
                "dry_run": True,
            }
        )

        assert "Dry run - Delete directory person 97 in team jR2kmLs" in text
        assert "No request was sent" in text
        assert "`delete_department_person(person_id=97, team_id='jR2kmLs')`" in text


class TestDepartmentRemovalConfirmed:
    """Removals reach the right client method, scoped by team."""

    @pytest.mark.asyncio
    async def test_delete_by_person_id(self, department_manager, mock_client):
        result = await department_manager.delete_department_person(
            {"person_id": "97", "team_id": " jR2kmLs "}
        )

        mock_client.delete_department_person.assert_awaited_once_with(97, "jR2kmLs")
        mock_client.delete_department_person_by_email.assert_not_awaited()
        assert result["deleted"] is True
        assert result["person_id"] == 97
        assert result["team_id"] == "jR2kmLs"
        assert result["resource_type"] == "department_persons"

    @pytest.mark.asyncio
    async def test_delete_by_email_uses_the_ambient_team_when_omitted(
        self, department_manager, mock_client
    ):
        result = await department_manager.delete_department_person(
            {"email": " ash@acme.com "}
        )

        mock_client.delete_department_person_by_email.assert_awaited_once_with("ash@acme.com", None)
        mock_client.delete_department_person.assert_not_awaited()
        assert result["email"] == "ash@acme.com"
        assert result["team_id"] is None

    @pytest.mark.asyncio
    async def test_clear_assignment_by_email(self, department_manager, mock_client):
        result = await department_manager.clear_department_assignment(
            {"email": "ash@acme.com", "team_id": "jR2kmLs"}
        )

        mock_client.clear_department_assignment_by_email.assert_awaited_once_with(
            "ash@acme.com", "jR2kmLs"
        )
        assert result["cleared"] is True
        assert result["resource_type"] == "department_assignments"

    def test_confirmation_text_reports_the_removal_without_inventing_a_payload(self):
        text = _format_department_removal_text(
            {
                "action": "clear_department_assignment",
                "resource_type": "department_assignments",
                "team_id": None,
                "email": "ash@acme.com",
                "effect": DEPARTMENT_ASSIGNMENT_CLEAR_NOTE,
                "cleared": True,
            }
        )

        assert text.startswith(
            "Cleared the department assignment of the directory person for ash@acme.com "
            "in the ambient team."
        )
        assert "Confirmation Required" not in text


class TestDepartmentRemovalIdentifierValidation:
    """Bad identifiers are refused before any request, with the field named."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("person_id", ["abc", "-3", 0, True, 9.5, "", "\u00b2"])
    async def test_invalid_person_id_names_person_id(self, department_manager, mock_client, person_id):
        with pytest.raises(ToolError) as excinfo:
            await department_manager.delete_department_person(
                {"person_id": person_id}
            )

        assert excinfo.value.field == "person_id"
        mock_client.delete_department_person.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_missing_identifier_names_person_id(self, department_manager, mock_client):
        with pytest.raises(ToolError) as excinfo:
            await department_manager.delete_department_person({})

        assert excinfo.value.field == "person_id"
        mock_client.delete_department_person.assert_not_awaited()
        mock_client.delete_department_person_by_email.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_both_identifiers_are_refused(self, department_manager, mock_client):
        with pytest.raises(ToolError) as excinfo:
            await department_manager.delete_department_person(
                {"person_id": 97, "email": "ash@acme.com"}
            )

        assert excinfo.value.field == "person_id"
        assert "not both" in excinfo.value.message
        mock_client.delete_department_person.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("email", [None, "", "not-an-email", "a@b@c"])
    async def test_clear_rejects_a_missing_or_malformed_email(
        self, department_manager, mock_client, email
    ):
        arguments = {}
        if email is not None:
            arguments["email"] = email

        with pytest.raises(ToolError) as excinfo:
            await department_manager.clear_department_assignment(arguments)

        assert excinfo.value.field == "email"
        mock_client.clear_department_assignment_by_email.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["delete_department_person", "clear_department_assignment"])
    @pytest.mark.parametrize("team_id", ["", "  ", 123])
    async def test_supplied_but_unusable_team_id_is_refused(
        self, department_manager, mock_client, action, team_id
    ):
        arguments = {"email": "ash@acme.com", "team_id": team_id}

        with pytest.raises(ToolError) as excinfo:
            await getattr(department_manager, action)(arguments)

        assert excinfo.value.field == "team_id"
        mock_client.delete_department_person_by_email.assert_not_awaited()
        mock_client.clear_department_assignment_by_email.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_none_team_id_falls_back_to_the_ambient_team(self, department_manager, mock_client):
        await department_manager.clear_department_assignment(
            {"email": "ash@acme.com", "team_id": None}
        )

        mock_client.clear_department_assignment_by_email.assert_awaited_once_with(
            "ash@acme.com", None
        )

    @pytest.mark.asyncio
    async def test_list_departments_keeps_its_lenient_team_id(self, department_manager, mock_client):
        await department_manager.list_departments({"team_id": "  "})

        mock_client.get_departments.assert_awaited_once_with(None)

    @pytest.mark.asyncio
    async def test_invalid_identifier_is_refused_before_any_call(
        self, department_manager
    ):
        with pytest.raises(ToolError) as excinfo:
            await department_manager.delete_department_person({"person_id": "abc"})

        assert excinfo.value.field == "person_id"


class TestDepartmentRemovalErrors:
    """Upstream 4xx answers become caller guidance; everything else propagates."""

    @staticmethod
    def _assert_names_both_causes(error, mock_client, action):
        caller_text = str(error)
        assert caller_text.startswith("The platform refused this department change (403).")
        assert "department attribution is not enabled for this organization" in caller_text
        assert "this key is not allowed to change departments" in caller_text
        assert "list_departments" in caller_text
        assert f"may not run {action}" in caller_text
        assert "not a permissions problem" not in caller_text
        assert "Departments are not enabled" not in caller_text
        assert error.error_code == ErrorCodes.API_AUTHORIZATION
        mock_client.get_departments.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_403_on_delete_names_both_causes(self, department_manager, mock_client):
        mock_client.delete_department_person.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )

        with pytest.raises(ToolError) as excinfo:
            await department_manager.delete_department_person({"person_id": 97})

        self._assert_names_both_causes(excinfo.value, mock_client, "delete_department_person")
        assert excinfo.value.field == "team_id"
        assert excinfo.value.value == "(ambient team)"

    @pytest.mark.asyncio
    async def test_403_on_clear_names_both_causes(self, department_manager, mock_client):
        mock_client.clear_department_assignment_by_email.side_effect = ReveniumAPIError(
            "Forbidden", status_code=403
        )

        with pytest.raises(ToolError) as excinfo:
            await department_manager.clear_department_assignment(
                {"email": "ash@acme.com"}
            )

        self._assert_names_both_causes(excinfo.value, mock_client, "clear_department_assignment")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "upstream",
        [
            "HTTP 404: Directory person 97 not found in current organization",
            "HTTP 404: Person not found in current organization",
        ],
    )
    async def test_unknown_person_404_names_the_identifier(
        self, department_manager, mock_client, upstream
    ):
        mock_client.delete_department_person.side_effect = ReveniumAPIError(
            upstream, status_code=404
        )

        with pytest.raises(ToolError) as excinfo:
            await department_manager.delete_department_person({"person_id": 97})

        assert excinfo.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND
        assert excinfo.value.field == "person_id"
        assert excinfo.value.value == 97
        assert any("earlier attempt" in s for s in excinfo.value.suggestions)

    @pytest.mark.asyncio
    async def test_unclassifiable_404_names_both_fields_without_guessing(
        self, department_manager, mock_client
    ):
        mock_client.delete_department_person.side_effect = ReveniumAPIError(
            "HTTP 404: Not Found", status_code=404
        )

        with pytest.raises(ToolError) as excinfo:
            await department_manager.delete_department_person(
                {"person_id": 97, "team_id": "jR2kmLs"}
            )

        assert excinfo.value.field is None
        assert any(
            "person_id=97" in s and "team_id='jR2kmLs'" in s for s in excinfo.value.suggestions
        )

    @pytest.mark.asyncio
    async def test_unknown_team_404_names_team_id(self, department_manager, mock_client):
        mock_client.clear_department_assignment_by_email.side_effect = ReveniumAPIError(
            "HTTP 404: Organization not found for ID: zzzzzz", status_code=404
        )

        with pytest.raises(ToolError) as excinfo:
            await department_manager.clear_department_assignment(
                {"email": "ash@acme.com", "team_id": "zzzzzz"}
            )

        assert excinfo.value.field == "team_id"
        assert excinfo.value.value == "zzzzzz"

    @pytest.mark.asyncio
    async def test_ambiguous_email_400_points_at_person_id(self, department_manager, mock_client):
        mock_client.delete_department_person_by_email.side_effect = ReveniumAPIError(
            "HTTP 400: email matches more than one directory person", status_code=400
        )

        with pytest.raises(ToolError) as excinfo:
            await department_manager.delete_department_person(
                {"email": "ash@acme.com"}
            )

        assert excinfo.value.field == "email"
        assert any("person_id" in s for s in excinfo.value.suggestions)
        assert not any("Revenium UI" in s for s in excinfo.value.suggestions)

    @pytest.mark.asyncio
    async def test_ambiguous_email_400_on_clear_explains_there_is_no_id_route(
        self, department_manager, mock_client
    ):
        mock_client.clear_department_assignment_by_email.side_effect = ReveniumAPIError(
            "HTTP 400: email matches more than one directory person", status_code=400
        )

        with pytest.raises(ToolError) as excinfo:
            await department_manager.clear_department_assignment(
                {"email": "ash@acme.com"}
            )

        hint = excinfo.value.suggestions[-1]
        assert "no id-addressed clear route" in hint
        assert "Revenium UI" not in hint

    @pytest.mark.asyncio
    async def test_other_statuses_propagate(self, department_manager, mock_client):
        mock_client.delete_department_person.side_effect = ReveniumAPIError("boom", status_code=500)

        with pytest.raises(ReveniumAPIError):
            await department_manager.delete_department_person({"person_id": 97})


class TestCustomerManagementDepartmentRemovalActions:
    """The removal actions on manage_customers."""

    @pytest.mark.asyncio
    async def test_dry_run_action_renders_a_preview_and_sends_nothing(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_client.delete_department_person = AsyncMock(return_value={})
            mock_gc.return_value = mock_client

            result = await customer_mgmt.handle_action(
                "delete_department_person", {"person_id": 97, "dry_run": True}
            )

        assert "Dry run" in result[0].text
        mock_client.delete_department_person.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_action_is_dispatched(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_client.clear_department_assignment_by_email = AsyncMock(return_value={})
            mock_gc.return_value = mock_client

            result = await customer_mgmt.handle_action(
                "clear_department_assignment",
                {"email": "ash@acme.com", "team_id": "jR2kmLs"},
            )

        mock_client.clear_department_assignment_by_email.assert_awaited_once_with(
            "ash@acme.com", "jR2kmLs"
        )
        assert result[0].text.startswith("Cleared the department assignment")

    @pytest.mark.asyncio
    async def test_actions_are_advertised_and_in_the_schema(self, customer_mgmt):
        actions = await customer_mgmt._get_supported_actions()
        schema = await customer_mgmt._get_input_schema()

        assert {"delete_department_person", "clear_department_assignment"} <= set(actions)
        assert {"person_id", "email"} <= set(schema["properties"])
        assert "confirm" not in schema["properties"]

    @pytest.mark.asyncio
    async def test_unknown_action_lists_the_removals_as_department_actions(self, customer_mgmt):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock):
            with pytest.raises(ToolError) as excinfo:
                await customer_mgmt.handle_action("no_such_action", {})

        assert excinfo.value.examples["department_actions"] == [
            "list_departments",
            "search_directory_people",
            "delete_department_person",
            "clear_department_assignment",
            "name_department_admin",
            "remove_department_admin",
        ]

    @pytest.mark.asyncio
    async def test_capability_states_that_csv_import_stays_outside_the_mcp(self, customer_mgmt):
        capabilities = await customer_mgmt._get_tool_capabilities()
        department_capability = next(c for c in capabilities if "Department" in c.name)

        assert DEPARTMENT_CSV_IMPORT_EXCLUSION_NOTE in department_capability.limitations
        assert "removeMissing" in DEPARTMENT_CSV_IMPORT_EXCLUSION_NOTE
        assert "membershipsRemoved" in DEPARTMENT_CSV_IMPORT_EXCLUSION_NOTE

    @pytest.mark.asyncio
    async def test_capability_states_that_departures_and_the_tree_import_stay_outside_the_mcp(
        self, customer_mgmt
    ):
        capabilities = await customer_mgmt._get_tool_capabilities()
        department_capability = next(c for c in capabilities if "Department" in c.name)
        text = customer_mgmt._format_capabilities_response({})[0].text

        assert DEPARTMENT_DEPARTURES_EXCLUSION_NOTE in department_capability.limitations
        assert DEPARTMENT_DEPARTURES_EXCLUSION_NOTE in text
        for ui_only in ("left the company", "undoing", "department tree"):
            assert ui_only in DEPARTMENT_DEPARTURES_EXCLUSION_NOTE, ui_only

    def test_csv_import_note_names_the_history_corrections_history_and_undo(self):
        for ui_only in ("rewriteHistory", "rewriteFrom", "import history", "undo"):
            assert ui_only in DEPARTMENT_CSV_IMPORT_EXCLUSION_NOTE, ui_only

    def test_capabilities_text_documents_the_preview_and_csv_exclusion(self, customer_mgmt):
        text = customer_mgmt._format_capabilities_response({})[0].text

        assert "delete_department_person(person_id=97)" in text
        assert "clear_department_assignment(email='ash@acme.com')" in text
        assert "dry_run=true" in text
        assert "confirm=true" not in text
        assert DEPARTMENT_CSV_IMPORT_EXCLUSION_NOTE in text


class TestCustomerManagementAutoGeneration:

    def test_apply_auto_generation_organizations(self):
        """Auto-generation adds currency and types for organizations."""
        result = auto_generated_customer_data(
            {"name": "Acme Corp"}, "organizations"
        )
        assert result["currency"] == "USD"
        assert result["types"] == ["CONSUMER"]
        assert result["elementDefinitionAutoDiscoveryEnabled"] is True

    def test_an_explicit_false_auto_discovery_survives_auto_generation(self):
        result = auto_generated_customer_data(
            {"name": "Acme Corp", "elementDefinitionAutoDiscoveryEnabled": False}, "organizations"
        )
        assert result["elementDefinitionAutoDiscoveryEnabled"] is False

    def test_apply_auto_generation_users_from_email(self):
        """Auto-generation infers firstName/lastName from email."""
        result = auto_generated_customer_data(
            {"email": "john.doe@company.com"}, "users"
        )
        assert result["firstName"] == "John"
        assert result["lastName"] == "Doe"
        assert result["roles"] == ["ROLE_API_CONSUMER"]

    def test_apply_auto_generation_subscribers_from_email(self):
        """Auto-generation infers name fields for subscribers too."""
        result = auto_generated_customer_data(
            {"email": "jane.smith@co.com"}, "subscribers"
        )
        assert result["firstName"] == "Jane"
        assert result["lastName"] == "Smith"


    @pytest.mark.parametrize("resource_type", ["users", "subscribers"])
    def test_one_word_email_invents_no_last_name(self, resource_type):
        result = auto_generated_customer_data(
            {"email": "solo@example.com"}, resource_type
        )
        assert "lastName" not in result
        assert result["firstName"] == "Solo"


class TestCreateCustomersConfigDefaultFields:

    def test_organization_injects_tenant_id(self, mock_client):
        mock_client.auth_config.tenant_id = "t_123"
        mock_client.auth_config.team_id = "team_456"
        config = UpdateConfigs.create_customers_config(mock_client, "organization")
        assert config.default_fields == {"tenantId": "t_123"}

    def test_organization_falls_back_to_team_id(self, mock_client):
        mock_client.auth_config.tenant_id = None
        mock_client.auth_config.team_id = "team_456"
        config = UpdateConfigs.create_customers_config(mock_client, "organization")
        assert config.default_fields == {"tenantId": "team_456"}

    def test_team_injects_tenant_id(self, mock_client):
        mock_client.auth_config.tenant_id = "t_789"
        mock_client.auth_config.team_id = "team_000"
        config = UpdateConfigs.create_customers_config(mock_client, "team")
        assert config.default_fields == {"tenantId": "t_789"}

    def test_user_injects_team_id(self, mock_client):
        mock_client.team_id = "team_456"
        config = UpdateConfigs.create_customers_config(mock_client, "user")
        assert config.default_fields == {"teamId": "team_456"}

    def test_subscriber_injects_team_id(self, mock_client):
        mock_client.team_id = "team_456"
        config = UpdateConfigs.create_customers_config(mock_client, "subscriber")
        assert config.default_fields == {"teamId": "team_456"}


from tests.unit._helpers_no_framework_leak import assert_no_framework_leak


class TestCustomerListPaginationValidation:
    """BACK-1270 / item #5 — Pydantic leak guard on manage_customers list."""

    @pytest.mark.asyncio
    async def test_list_orgs_rejects_float_size_with_structured_error(self, org_manager):
        with pytest.raises(ToolError) as exc:
            await org_manager.list_organizations({"page": 0, "size": 3.7})
        assert exc.value.field == "size"
        assert_no_framework_leak(exc.value.message)


class TestUpdateOrganizationPreservesParent:
    """BACK-1270 / item #1 — name-only update must NOT drop parent (BACK-911 regression).

    The Revenium organizations API persists the parent relationship via the scalar
    ``parentId`` field. GETs return the populated nested ``parent`` object, but PUT
    only writes the relationship if ``parentId`` is present in the payload. The
    PartialUpdateHandler must therefore project the current ``parent.id`` into
    ``parentId`` on update, otherwise a name-only patch silently nulls the parent
    server-side (the BACK-911 regression).
    """

    @pytest.mark.asyncio
    async def test_name_only_update_preserves_parent(self, org_manager, mock_client):
        existing = {
            "id": "org_123",
            "name": "old-name",
            "parent": {"id": "team_xyz", "label": "Engineering"},
            "tenantId": "tenant_a",
        }
        # The handler reads current state, merges patch, writes the merged view.
        mock_client.get_organization_by_id = AsyncMock(return_value=existing)
        mock_client.update_organization = AsyncMock(
            side_effect=lambda _id, payload: {**existing, **payload}
        )

        await org_manager.update_organization({
            "organization_id": "org_123",
            "organization_data": {"name": "new-name"},
        })

        # The payload sent upstream must carry the parent relationship in a form
        # the API persists. Either parentId (scalar id, what the server writes on
        # PUT) or a parent dict containing an id is acceptable; both must NOT be
        # absent / None.
        call_args = mock_client.update_organization.await_args
        sent_payload = (
            call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs["payload"]
        )
        parent_obj = sent_payload.get("parent")
        parent_id_scalar = sent_payload.get("parentId")
        assert parent_obj is not None or parent_id_scalar is not None, (
            f"BACK-911 regression: parent dropped on partial update. payload={sent_payload!r}"
        )
        # The ID the API uses to persist the relationship must be present on PUT.
        assert sent_payload.get("parentId") == "team_xyz", (
            "BACK-911 regression: API persists parent via parentId on PUT, but the "
            f"merged payload is missing parentId. payload={sent_payload!r}"
        )

class TestLookupEmailMultiAtRejection:
    """Review: partition() splits on the first @ only — a@b@c must be rejected."""

    def test_multiple_at_signs_rejected(self):
        from src.revenium_mcp_server.tools_decomposed.customer_management import (
            _validate_lookup_email,
        )
        from src.revenium_mcp_server.common.error_handling import ToolError
        import pytest as _pytest

        with _pytest.raises(ToolError):
            _validate_lookup_email("a@b@c.com", action="lookup_user")

    def test_single_at_still_passes(self):
        from src.revenium_mcp_server.tools_decomposed.customer_management import (
            _validate_lookup_email,
        )

        assert _validate_lookup_email("  a@b.com  ", action="lookup_user") == "a@b.com"



# ===========================================================================
# BACK-3095: create-time platform warnings are called out above the JSON dump
# ===========================================================================


COLLISION_MESSAGE = (
    "Existing organization matches new team name 'engineering'; "
    "XPod23W 'Engineering' (created 2025-12-24)."
)


class TestFormatCreateWarnings:
    """The formatter that lifts ResourceWarning entries out of the raw payload."""

    def test_single_warning_renders_code_and_message(self):
        text = _format_create_warnings(
            {
                "id": "t1",
                "warnings": [{"code": "TEAM_NAME_COLLISION", "message": COLLISION_MESSAGE}],
            }
        )
        assert text == f"Warning: TEAM_NAME_COLLISION - {COLLISION_MESSAGE}\n\n"

    def test_two_warnings_render_one_line_each(self):
        text = _format_create_warnings(
            {
                "warnings": [
                    {"code": "TEAM_NAME_COLLISION", "message": COLLISION_MESSAGE},
                    {"code": "SOMETHING_ELSE", "message": "Second thing to look at."},
                ]
            }
        )
        assert text.splitlines()[:2] == [
            f"Warning: TEAM_NAME_COLLISION - {COLLISION_MESSAGE}",
            "Warning: SOMETHING_ELSE - Second thing to look at.",
        ]
        assert text.endswith("\n\n")

    def test_no_warnings_renders_nothing(self):
        assert _format_create_warnings({"id": "t1", "name": "Dev Team"}) == ""
        assert _format_create_warnings({"id": "t1", "warnings": []}) == ""
        assert _format_create_warnings({"id": "t1", "warnings": None}) == ""

    @pytest.mark.parametrize(
        "malformed",
        [
            "TEAM_NAME_COLLISION",
            {"warnings": "TEAM_NAME_COLLISION"},
            {"warnings": {"code": "TEAM_NAME_COLLISION"}},
            {"warnings": [None, {}, {"code": "", "message": ""}]},
            {"warnings": [123]},
            {"warnings": [{"code": "TEAM_NAME_COLLISION"}]},
            {"warnings": [{"message": COLLISION_MESSAGE}]},
        ],
    )
    def test_malformed_warnings_never_raise(self, malformed):
        text = _format_create_warnings(malformed)
        assert isinstance(text, str)
        assert text == "" or text.startswith("Warning: ")

    def test_entry_with_only_one_field_still_renders(self):
        assert _format_create_warnings({"warnings": [{"code": "TEAM_NAME_COLLISION"}]}) == (
            "Warning: TEAM_NAME_COLLISION\n\n"
        )
        assert _format_create_warnings({"warnings": [{"message": "Just a message."}]}) == (
            "Warning: Just a message.\n\n"
        )


class TestCreateTeamWarningCallout:
    """The rendered create result, end to end through handle_action."""

    @staticmethod
    async def _create_team(customer_mgmt, created):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_client.team_id = "test_team_id_456"
            mock_client.create_team = AsyncMock(return_value=created)
            mock_gc.return_value = mock_client
            result = await customer_mgmt.handle_action(
                "create",
                {
                    "resource_type": "teams",
                    "resource_data": {"name": "Engineering"},
                },
            )
        assert isinstance(result[0], TextContent)
        return result[0].text

    @pytest.mark.asyncio
    async def test_one_warning_is_called_out_above_the_json_dump(self, customer_mgmt):
        text = await self._create_team(
            customer_mgmt,
            {
                "id": "t_new",
                "name": "Engineering",
                "warnings": [{"code": "TEAM_NAME_COLLISION", "message": COLLISION_MESSAGE}],
            },
        )
        callout = f"Warning: TEAM_NAME_COLLISION - {COLLISION_MESSAGE}"
        assert callout in text
        assert text.index(callout) < text.index("created successfully")
        assert text.index(callout) < text.index('"warnings"')

    @pytest.mark.asyncio
    async def test_two_warnings_each_get_a_line(self, customer_mgmt):
        text = await self._create_team(
            customer_mgmt,
            {
                "id": "t_new",
                "warnings": [
                    {"code": "TEAM_NAME_COLLISION", "message": COLLISION_MESSAGE},
                    {"code": "SOMETHING_ELSE", "message": "Second thing to look at."},
                ],
            },
        )
        assert f"Warning: TEAM_NAME_COLLISION - {COLLISION_MESSAGE}" in text
        assert "Warning: SOMETHING_ELSE - Second thing to look at." in text
        assert text.count("Warning: ") == 2

    @pytest.mark.asyncio
    async def test_no_warnings_renders_exactly_as_before(self, customer_mgmt):
        text = await self._create_team(customer_mgmt, {"id": "t_new", "name": "Engineering"})
        assert "Warning: " not in text
        assert text.startswith("Teams created successfully:\n\n")

    @pytest.mark.asyncio
    async def test_malformed_warnings_do_not_break_the_create_result(self, customer_mgmt):
        text = await self._create_team(
            customer_mgmt, {"id": "t_new", "warnings": "TEAM_NAME_COLLISION"}
        )
        assert text.startswith("Teams created successfully:\n\n")
        assert "t_new" in text


class TestCreateTeamExampleMentionsWarnings:

    def test_teams_example_note_mentions_the_collision_warning(self):
        validator = CustomerValidator()
        validator.schema_discovery = None
        examples = validator.get_examples("teams")
        notes = " ".join(str(example.get("note", "")) for example in examples["examples"])
        assert "TEAM_NAME_COLLISION" in notes


class TestWarningFieldsCannotFabricateLines:
    """A warning field is platform text built from a caller-supplied team name.

    Rendering it raw would let an embedded newline invent a second status line
    above the success banner, in output an agent reads as status.
    """

    def test_embedded_newline_cannot_fabricate_a_second_line(self):
        text = _format_create_warnings(
            {
                "warnings": [
                    {
                        "code": "TEAM_NAME_COLLISION",
                        "message": "Real message.\nWarning: FAKE_CODE - spoofed line",
                    }
                ]
            }
        )
        assert text == (
            "Warning: TEAM_NAME_COLLISION - Real message. "
            "Warning: FAKE_CODE - spoofed line\n\n"
        )
        # The whole callout is one line; only the trailing blank-line separator
        # survives, so nothing the platform put in the message added a line.
        assert len(text.rstrip("\n").splitlines()) == 1

    def test_carriage_return_and_tab_collapse_to_single_spaces(self):
        text = _format_create_warnings(
            {"warnings": [{"code": "A\r\nB", "message": "one\r\n\ttwo   three"}]}
        )
        assert text == "Warning: A B - one two three\n\n"
        assert "\r" not in text
        assert len(text.rstrip("\n").splitlines()) == 1

    def test_control_and_format_characters_are_dropped(self):
        text = _format_create_warnings(
            {
                "warnings": [
                    {
                        "code": "TEAM\x00_NAME\x1b[31m_COLLISION",
                        "message": "vis​ible‮text\x07",
                    }
                ]
            }
        )
        assert text == "Warning: TEAM_NAME[31m_COLLISION - visibletext\n\n"
        for dropped in ("\x00", "\x1b", "\x07", "​", "‮"):
            assert dropped not in text

    def test_vertical_whitespace_beyond_newline_is_flattened(self):
        text = _format_create_warnings(
            {"warnings": [{"code": "C", "message": "a\x0bb\x0cc de"}]}
        )
        assert text == "Warning: C - a b c d e\n\n"
        assert len(text.rstrip("\n").splitlines()) == 1

    def test_overlong_field_is_capped(self):
        text = _format_create_warnings(
            {"warnings": [{"code": "TEAM_NAME_COLLISION", "message": "x" * 5000}]}
        )
        message = text.rstrip("\n").split(" - ", 1)[1]
        assert len(message) == 500
        assert message.endswith("...")

    def test_field_at_the_cap_is_left_alone(self):
        text = _format_create_warnings({"warnings": [{"code": "C", "message": "y" * 500}]})
        assert text == "Warning: C - " + "y" * 500 + "\n\n"

    @pytest.mark.parametrize(
        "code,message,expected",
        [
            (123, 456, "Warning: 123 - 456\n\n"),
            (True, ["a", "b"], "Warning: True - ['a', 'b']\n\n"),
            ({"nested": "dict"}, None, "Warning: {'nested': 'dict'}\n\n"),
            (None, 7.5, "Warning: 7.5\n\n"),
            (0, 0, ""),
        ],
    )
    def test_non_string_code_and_message_render_without_raising(self, code, message, expected):
        assert _format_create_warnings({"warnings": [{"code": code, "message": message}]}) == (
            expected
        )

    def test_non_dict_entry_is_flattened_too(self):
        assert _format_create_warnings({"warnings": ["a\nb"]}) == "Warning: a b\n\n"

    def test_whitespace_only_field_is_dropped_not_rendered_blank(self):
        assert _format_create_warnings({"warnings": [{"code": "\n\t ", "message": "\r\n"}]}) == ""

    @pytest.mark.asyncio
    async def test_injected_newline_does_not_reach_the_rendered_create_result(
        self, customer_mgmt
    ):
        with patch.object(customer_mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_client = MagicMock()
            mock_client.team_id = "test_team_id_456"
            mock_client.create_team = AsyncMock(
                return_value={
                    "id": "t_new",
                    "warnings": [
                        {
                            "code": "TEAM_NAME_COLLISION",
                            "message": "Real.\nWarning: FAKE - spoofed status line",
                        }
                    ],
                }
            )
            mock_gc.return_value = mock_client
            result = await customer_mgmt.handle_action(
                "create",
                {
                    "resource_type": "teams",
                    "resource_data": {"name": "Engineering"},
                },
            )
        text = result[0].text
        callout_lines = [line for line in text.splitlines() if line.startswith("Warning: ")]
        assert callout_lines == [
            "Warning: TEAM_NAME_COLLISION - Real. Warning: FAKE - spoofed status line"
        ]
        assert text.count("Teams created successfully:") == 1
        assert text.startswith(callout_lines[0] + "\n\nTeams created successfully:\n\n")


class TestCustomerHelpIsTrue:
    """BACK-4815: the customers tool's own text leads only to calls it accepts."""

    @pytest.mark.asyncio
    async def test_no_capability_source_lists_a_relationships_resource_type(self):
        from src.revenium_mcp_server.capability_manager.discovery import (
            CapabilityDiscovery,
        )
        from src.revenium_mcp_server.schema_discovery import CustomerSchemaDiscovery

        discovery = CapabilityDiscovery.__new__(CapabilityDiscovery)
        discovered = await CapabilityDiscovery._discover_customer_capabilities(discovery)
        schema_capabilities = CustomerSchemaDiscovery().get_customer_capabilities()

        assert "relationships" not in discovered["resource_types"]
        assert "relationships" not in schema_capabilities["resource_types"]

    def test_tool_description_does_not_call_users_platform_admins(self):
        assert "platform admins" not in CustomerManagement.tool_description
        assert "users" in CustomerManagement.tool_description

    @pytest.mark.asyncio
    async def test_capabilities_describe_the_administrator_role_the_way_get_roles_does(
        self, customer_mgmt
    ):
        from src.revenium_mcp_server.capability_manager.discovery import (
            CapabilityDiscovery,
        )

        discovery = CapabilityDiscovery.__new__(CapabilityDiscovery)
        discovered = await CapabilityDiscovery._discover_customer_capabilities(discovery)
        ucm_helper = MagicMock()
        ucm_helper.ucm.get_capabilities = AsyncMock(return_value=discovered)
        customer_mgmt.validator.ucm_helper = ucm_helper

        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=MagicMock()
        ):
            result = await customer_mgmt.handle_action("get_capabilities", {})

        text = result[0].text
        admin_line = next(
            line for line in text.splitlines() if line.startswith("- `ROLE_TENANT_ADMIN`")
        )
        assert "not valid or available" not in text
        assert "administrator" in admin_line
        assert "explicitly asks for an administrator" in admin_line
        assert "`relationships`" not in text

    @pytest.mark.asyncio
    async def test_subscriber_update_examples_send_a_field_a_subscriber_has(
        self, subscriber_manager
    ):
        usages = []
        for arguments in ({"subscriber_data": {"firstName": "X"}}, {"subscriber_id": "s1"}):
            with pytest.raises(ToolError) as exc_info:
                await subscriber_manager.update_subscriber(arguments)
            usages.append(exc_info.value.examples["usage"])

        for usage in usages:
            assert "'name'" not in usage
            assert "'firstName'" in usage

    @pytest.mark.asyncio
    async def test_user_role_hints_do_not_say_users_may_hold_only_the_consumer_role(
        self, user_manager, customer_mgmt
    ):
        with pytest.raises(ToolError) as exc_info:
            await user_manager.create_user({})
        role_requirement = exc_info.value.examples["role_requirement"]
        customer_mgmt.validator.schema_discovery = None
        user_example_note = customer_mgmt.validator.get_examples("users")

        assert "subscribers/users" not in role_requirement
        assert "users/subscribers" not in json.dumps(user_example_note)


class TestOrganizationCreateChecks:
    """BACK-5087: create, its preview and validate refuse the same organizations."""

    FREE_TEXT_METADATA_REFUSAL = (
        "Metadata must be a string of name=value pairs separated by commas; the "
        "platform drops any other value without an error. The piece 'mcp audit' is "
        "not one name=value pair: the platform would answer success but drop it, "
        "because a comma always ends a value and a value cannot hold a second '='"
    )

    @staticmethod
    async def _refusal(customer_mgmt, mock_client, action, arguments):
        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
        ):
            with pytest.raises(ToolError) as exc:
                await customer_mgmt.handle_action(action, arguments)
        return exc.value

    async def _create_refusals(self, customer_mgmt, mock_client, resource_data):
        refusals = []
        for dry_run in (False, True):
            arguments = {
                "resource_type": "organizations",
                "resource_data": dict(resource_data),
                "dry_run": dry_run,
            }
            refusals.append(
                await self._refusal(customer_mgmt, mock_client, "create", arguments)
            )
        return refusals

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "resource_data", [{"city": "Austin"}, {"name": "   "}, {"name": None, "city": "Austin"}]
    )
    async def test_create_and_preview_refuse_an_organization_without_a_name(
        self, customer_mgmt, mock_client, resource_data
    ):
        live, preview = await self._create_refusals(customer_mgmt, mock_client, resource_data)

        assert live.message == preview.message
        assert live.error_code == preview.error_code == ErrorCodes.VALIDATION_ERROR
        assert "name is required to create an organization" in live.message
        assert live.field == "name"
        mock_client.create_organization.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_and_preview_refuse_free_text_metadata_with_the_update_wording(
        self, customer_mgmt, mock_client
    ):
        live, preview = await self._create_refusals(
            customer_mgmt, mock_client, {"name": "Acme", "metadata": "mcp audit"}
        )

        assert live.message == preview.message == self.FREE_TEXT_METADATA_REFUSAL
        assert live.field == "metadata"
        mock_client.create_organization.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_refuses_metadata_that_is_not_a_string(
        self, customer_mgmt, mock_client
    ):
        live, preview = await self._create_refusals(
            customer_mgmt, mock_client, {"name": "Acme", "metadata": {"region": "eu"}}
        )

        assert live.message == preview.message
        assert live.message.startswith("Metadata must be a string of name=value pairs")
        mock_client.create_organization.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_sends_name_value_metadata_unchanged(self, customer_mgmt, mock_client):
        mock_client.create_organization.return_value = {
            "id": "o1",
            "name": "Acme",
            "metadata": "region=eu,tier=gold",
        }
        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
        ):
            result = await customer_mgmt.handle_action(
                "create",
                {
                    "resource_type": "organizations",
                    "resource_data": {"name": "Acme", "metadata": "region=eu, tier=gold"},
                },
            )

        sent = mock_client.create_organization.await_args.args[0]
        assert sent["metadata"] == "region=eu, tier=gold"
        assert "region=eu,tier=gold" in result[0].text

    @pytest.mark.asyncio
    async def test_create_sends_null_metadata_as_the_empty_default(
        self, customer_mgmt, mock_client
    ):
        mock_client.create_organization.return_value = {"id": "o1", "name": "Acme"}
        with patch.object(
            customer_mgmt, "get_client", new_callable=AsyncMock, return_value=mock_client
        ):
            await customer_mgmt.handle_action(
                "create",
                {
                    "resource_type": "organizations",
                    "resource_data": {"name": "Acme", "metadata": None},
                },
            )

        assert mock_client.create_organization.await_args.args[0]["metadata"] == ""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "resource_data",
        [{"city": "Austin"}, {"name": "Acme", "metadata": "mcp audit"}],
    )
    async def test_validate_refuses_what_create_refuses_with_the_same_text(
        self, customer_mgmt, mock_client, resource_data
    ):
        create_refusal, _ = await self._create_refusals(customer_mgmt, mock_client, resource_data)
        validate_refusal = await self._refusal(
            customer_mgmt,
            mock_client,
            "validate",
            {"resource_type": "organizations", "resource_data": dict(resource_data)},
        )

        assert validate_refusal.message == create_refusal.message
        assert validate_refusal.field == create_refusal.field

    @pytest.mark.parametrize("resource_type", [None, "organizations"])
    def test_no_organization_example_uses_metadata_that_create_refuses(self, resource_type):
        examples = CustomerValidator().get_examples(resource_type)["examples"]
        organization_templates = [
            example["template"]
            for example in examples
            if example.get("resource_type") == "organizations"
            or example.get("name") == "Create Organization"
        ]

        assert organization_templates
        for template in organization_templates:
            assert malformed_metadata_message(template.get("metadata")) is None, template
