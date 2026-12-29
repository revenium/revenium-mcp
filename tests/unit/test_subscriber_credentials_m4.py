"""Extended unit tests for tools_decomposed/subscriber_credentials_management.py — M4 coverage pass.

Targets missed lines: CredentialsHierarchyManager success paths, handle_action routing
for all action types, _list_credentials, _get_credential, _create_credential (NLP path,
dry-run, field-from-params, subscriber/org resolution), _update_credential, _delete_credential,
_get_supported_actions, _get_tool_capabilities, and _get_input_schema.
"""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from mcp.types import TextContent
from src.revenium_mcp_server.common.error_handling import ToolError, ErrorCodes
from src.revenium_mcp_server.common.update_readback import unapplied_fields
from tests.unit.platform_record_keys import credential_as_answered


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_client():
    """A MagicMock ReveniumClient for use in tests."""
    client = MagicMock()
    client.team_id = "team_abc"
    return client


@pytest.fixture
def cred_tool(mock_client):
    """SubscriberCredentialsManagement with fully mocked internals."""
    with patch(
        "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.ReveniumClient"
    ):
        from src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management import (
            SubscriberCredentialsManagement,
        )
        tool = SubscriberCredentialsManagement(client=mock_client)
    return tool


@pytest.fixture
def hierarchy_manager(mock_client):
    """CredentialsHierarchyManager with a mock client."""
    from src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management import (
        CredentialsHierarchyManager,
    )
    mgr = CredentialsHierarchyManager(client=mock_client)
    return mgr


# ---------------------------------------------------------------------------
# CredentialsHierarchyManager — success paths (lines 80-95, 115-153)
# ---------------------------------------------------------------------------

class TestCredentialsHierarchyManagerSuccessPaths:
    """Test the happy-path returns of CredentialsHierarchyManager."""

    @pytest.mark.asyncio
    async def test_get_subscription_details_success(self, hierarchy_manager):
        """get_subscription_details returns dict with credential_id and data (lines 80-95)."""
        nav_result = MagicMock()
        nav_result.success = True
        nav_result.related_entities = [{"id": "sub_1", "name": "Sub One"}]
        nav_result.navigation_path = ["cred_123", "sub_1"]
        hierarchy_manager.navigation_service = MagicMock()
        hierarchy_manager.navigation_service.get_subscription_for_credential = AsyncMock(
            return_value=nav_result
        )

        result = await hierarchy_manager.get_subscription_details({"credential_id": "cred_123"})

        assert result["action"] == "get_subscription_details"
        assert result["credential_id"] == "cred_123"
        assert result["data"]["id"] == "sub_1"
        assert "metadata" in result
        assert result["metadata"]["subscription_found"] is True

    @pytest.mark.asyncio
    async def test_get_subscription_details_no_related_entities(self, hierarchy_manager):
        """get_subscription_details with empty related_entities returns empty data dict (line 86)."""
        nav_result = MagicMock()
        nav_result.success = True
        nav_result.related_entities = []
        nav_result.navigation_path = []
        hierarchy_manager.navigation_service = MagicMock()
        hierarchy_manager.navigation_service.get_subscription_for_credential = AsyncMock(
            return_value=nav_result
        )

        result = await hierarchy_manager.get_subscription_details({"credential_id": "cred_456"})
        assert result["data"] == {}
        assert result["metadata"]["subscription_found"] is False

    @pytest.mark.asyncio
    async def test_get_product_details_success(self, hierarchy_manager):
        """get_product_details extracts product from hierarchy data (lines 115-153)."""
        nav_result = MagicMock()
        nav_result.success = True
        nav_result.related_entities = [
            {
                "products": [{"id": "prod_1", "name": "Test Product"}],
                "subscriptions": [{"id": "sub_1"}],
            }
        ]
        nav_result.navigation_path = ["cred_123", "sub_1", "prod_1"]
        hierarchy_manager.navigation_service = MagicMock()
        hierarchy_manager.navigation_service.get_full_hierarchy = AsyncMock(
            return_value=nav_result
        )

        result = await hierarchy_manager.get_product_details({"credential_id": "cred_123"})

        assert result["action"] == "get_product_details"
        assert result["data"]["id"] == "prod_1"
        assert result["metadata"]["product_found"] is True

    @pytest.mark.asyncio
    async def test_get_product_details_no_products(self, hierarchy_manager):
        """get_product_details with no products in hierarchy returns empty product (line 137)."""
        nav_result = MagicMock()
        nav_result.success = True
        nav_result.related_entities = [{"products": [], "subscriptions": []}]
        nav_result.navigation_path = []
        hierarchy_manager.navigation_service = MagicMock()
        hierarchy_manager.navigation_service.get_full_hierarchy = AsyncMock(
            return_value=nav_result
        )

        result = await hierarchy_manager.get_product_details({"credential_id": "cred_789"})
        assert result["data"] == {}
        assert result["metadata"]["product_found"] is False

    @pytest.mark.asyncio
    async def test_get_product_details_navigation_failure(self, hierarchy_manager):
        """get_product_details raises ToolError when hierarchy navigation fails (lines 119-131)."""
        nav_result = MagicMock()
        nav_result.success = False
        nav_result.error_message = "hierarchy error"
        hierarchy_manager.navigation_service = MagicMock()
        hierarchy_manager.navigation_service.get_full_hierarchy = AsyncMock(
            return_value=nav_result
        )

        with pytest.raises(ToolError, match="Failed to get hierarchy"):
            await hierarchy_manager.get_product_details({"credential_id": "cred_bad"})


# ---------------------------------------------------------------------------
# handle_action routing — all actions (lines 256, 280, 282, 284, 286, 288, 290, 293-310)
# ---------------------------------------------------------------------------

class TestHandleActionFullRouting:
    """Cover every action branch in handle_action."""

    @pytest.mark.asyncio
    async def test_get_action_returns_text_content_with_credential_id(self, cred_tool):
        """'get' action calls _get_credential and formats output as TextContent containing the credential id."""
        cred_tool._get_credential = AsyncMock(
            return_value={"id": "cred_1", "label": "Key One"}
        )
        result = await cred_tool.handle_action("get", {"credential_id": "cred_1"})
        assert isinstance(result[0], TextContent)
        assert "cred_1" in result[0].text

    @pytest.mark.asyncio
    async def test_create_action_returns_text_content_with_success_message(self, cred_tool):
        """'create' action formats output as TextContent containing 'create' in the text."""
        cred_tool._create_credential = AsyncMock(
            return_value={"id": "cred_new", "label": "New Key"}
        )
        result = await cred_tool.handle_action(
            "create",
            {"credential_data": {"label": "New Key", "subscriberId": "s1",
                                  "organizationId": "o1", "externalId": "k",
                                  "externalSecret": "s"}},
        )
        assert isinstance(result[0], TextContent)
        assert "create" in result[0].text.lower()

    @pytest.mark.asyncio
    async def test_update_action_returns_text_content_with_success_message(self, cred_tool):
        """'update' action formats output as TextContent containing 'update' in the text."""
        cred_tool._update_credential = AsyncMock(
            return_value={"action": "update", "credential_id": "cred_1"}
        )
        result = await cred_tool.handle_action(
            "update",
            {"credential_id": "cred_1", "credential_data": {"label": "Updated"}},
        )
        assert isinstance(result[0], TextContent)
        assert "update" in result[0].text.lower()

    @pytest.mark.asyncio
    async def test_delete_action_returns_text_content_with_success_message(self, cred_tool):
        """'delete' action formats output as TextContent containing 'delete' in the text."""
        cred_tool._delete_credential = AsyncMock(
            return_value={"action": "delete", "status": "deleted", "credential_id": "c1"}
        )
        result = await cred_tool.handle_action("delete", {"credential_id": "c1"})
        assert isinstance(result[0], TextContent)
        assert "delete" in result[0].text.lower()

    @pytest.mark.asyncio
    async def test_get_agent_summary_returns_text_content(self, cred_tool):
        """get_agent_summary calls documentation_handler.get_agent_summary (line 280)."""
        cred_tool.documentation_handler.get_agent_summary = AsyncMock(
            return_value={"summary": "Manage credentials"}
        )
        result = await cred_tool.handle_action("get_agent_summary", {})
        assert len(result) >= 1
        assert isinstance(result[0], TextContent)

    @pytest.mark.asyncio
    async def test_parse_natural_language_returns_json_text_content(self, cred_tool):
        """parse_natural_language returns TextContent with JSON containing the handler result."""
        cred_tool.documentation_handler.parse_natural_language = AsyncMock(
            return_value={"intent": "create", "extracted_data": {}}
        )
        result = await cred_tool.handle_action("parse_natural_language", {"text": "Create key"})
        assert isinstance(result[0], TextContent)
        data = json.loads(result[0].text)
        assert data["intent"] == "create"

    @pytest.mark.asyncio
    async def test_get_business_guidance_returns_json_text_content(self, cred_tool):
        """get_business_guidance returns TextContent with JSON containing guidance."""
        cred_tool.business_handler.get_business_guidance = AsyncMock(
            return_value={"guidance": "Follow these steps"}
        )
        result = await cred_tool.handle_action("get_business_guidance", {})
        assert isinstance(result[0], TextContent)
        data = json.loads(result[0].text)
        assert data["guidance"] == "Follow these steps"

    @pytest.mark.asyncio
    async def test_get_onboarding_checklist_returns_json_text_content(self, cred_tool):
        """get_onboarding_checklist returns TextContent with JSON containing the checklist."""
        cred_tool.business_handler.get_onboarding_checklist = AsyncMock(
            return_value={"checklist": ["step 1", "step 2"]}
        )
        result = await cred_tool.handle_action("get_onboarding_checklist", {})
        assert isinstance(result[0], TextContent)
        data = json.loads(result[0].text)
        assert data["checklist"] == ["step 1", "step 2"]

    @pytest.mark.asyncio
    async def test_get_troubleshooting_guide_returns_json_text_content(self, cred_tool):
        """get_troubleshooting_guide returns TextContent with JSON containing guide text."""
        cred_tool.business_handler.get_troubleshooting_guide = AsyncMock(
            return_value={"guide": "Check these items"}
        )
        result = await cred_tool.handle_action("get_troubleshooting_guide", {})
        assert isinstance(result[0], TextContent)
        data = json.loads(result[0].text)
        assert data["guide"] == "Check these items"

    @pytest.mark.asyncio
    async def test_analyze_billing_impact_returns_json_text_content(self, cred_tool):
        """analyze_billing_impact returns TextContent with JSON containing the impact."""
        cred_tool.business_handler.analyze_billing_impact = AsyncMock(
            return_value={"impact": "low"}
        )
        result = await cred_tool.handle_action("analyze_billing_impact", {})
        assert isinstance(result[0], TextContent)
        data = json.loads(result[0].text)
        assert data["impact"] == "low"

    @pytest.mark.asyncio
    async def test_get_subscription_details_action_returns_text_content(self, cred_tool):
        """get_subscription_details action returns TextContent with JSON (lines 293-303)."""
        cred_tool._list_credentials = AsyncMock()  # should not be called

        # Patch the CredentialsHierarchyManager instance created inside handle_action
        from src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management import (
            CredentialsHierarchyManager,
        )
        mock_mgr_instance = MagicMock()
        mock_mgr_instance.get_subscription_details = AsyncMock(
            return_value={
                "action": "get_subscription_details",
                "credential_id": "cred_1",
                "data": {"id": "sub_1"},
                "navigation_path": [],
                "metadata": {},
            }
        )
        with patch.object(CredentialsHierarchyManager, "get_subscription_details",
                          mock_mgr_instance.get_subscription_details):
            # Manually call with a real hierarchy manager
            cred_tool2 = cred_tool
            # Call the actual handle_action but intercept the hierarchy manager creation
            with patch(
                "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.CredentialsHierarchyManager"
            ) as MockHM:
                mock_hm = MagicMock()
                mock_hm.get_subscription_details = AsyncMock(
                    return_value={
                        "action": "get_subscription_details",
                        "credential_id": "cred_1",
                        "data": {"id": "sub_1"},
                        "navigation_path": [],
                        "metadata": {},
                    }
                )
                MockHM.return_value = mock_hm
                result = await cred_tool.handle_action(
                    "get_subscription_details", {"credential_id": "cred_1"}
                )
        assert isinstance(result[0], TextContent)
        assert "cred_1" in result[0].text

    @pytest.mark.asyncio
    async def test_get_product_details_action_returns_text_content(self, cred_tool):
        """get_product_details action returns TextContent with JSON (lines 305-315)."""
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.CredentialsHierarchyManager"
        ) as MockHM:
            mock_hm = MagicMock()
            mock_hm.get_product_details = AsyncMock(
                return_value={
                    "action": "get_product_details",
                    "credential_id": "cred_1",
                    "data": {"id": "prod_1"},
                    "navigation_path": [],
                    "metadata": {},
                }
            )
            MockHM.return_value = mock_hm
            result = await cred_tool.handle_action(
                "get_product_details", {"credential_id": "cred_1"}
            )
        assert isinstance(result[0], TextContent)
        assert "cred_1" in result[0].text

    @pytest.mark.asyncio
    async def test_resolve_subscriber_email_to_id_found(self, cred_tool):
        """resolve_subscriber_email_to_id returns subscriber ID when email is found."""
        cred_tool.client.resolve_subscriber_email_to_id = AsyncMock(return_value="sub_123")
        result = await cred_tool.handle_action(
            "resolve_subscriber_email_to_id", {"email": "user@company.com"}
        )
        assert isinstance(result[0], TextContent)
        assert "sub_123" in result[0].text
        assert "user@company.com" in result[0].text

    @pytest.mark.asyncio
    async def test_resolve_subscriber_email_to_id_miss_is_an_error(self, cred_tool):
        """An email that matches nobody is an error, not a success-shaped answer."""
        cred_tool.client.resolve_subscriber_email_to_id = AsyncMock(return_value=None)
        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action(
                "resolve_subscriber_email_to_id", {"email": "nobody@example.com"}
            )
        assert "No subscriber found with email: nobody@example.com" in exc.value.message
        assert exc.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND
        assert exc.value.field == "email"

    @pytest.mark.asyncio
    async def test_resolve_subscriber_email_to_id_missing_email(self, cred_tool):
        """resolve_subscriber_email_to_id raises ToolError when email param is missing."""
        with pytest.raises(ToolError, match="email"):
            await cred_tool.handle_action("resolve_subscriber_email_to_id", {})

    @pytest.mark.asyncio
    async def test_resolve_subscriber_email_to_id_api_error(self, cred_tool):
        """resolve_subscriber_email_to_id raises ToolError on API failure."""
        cred_tool.client.resolve_subscriber_email_to_id = AsyncMock(
            side_effect=Exception("Connection refused")
        )
        with pytest.raises(ToolError, match="Failed to resolve subscriber email"):
            await cred_tool.handle_action(
                "resolve_subscriber_email_to_id", {"email": "user@company.com"}
            )

    @pytest.mark.asyncio
    async def test_resolve_organization_name_unconfirmed_is_refused_without_retry_advice(
        self, cred_tool
    ):
        from src.revenium_mcp_server.client import OrganizationNameUnresolvedError

        cred_tool.client.resolve_organization_name_to_id = AsyncMock(
            side_effect=OrganizationNameUnresolvedError(
                "2 organizations are named 'Twin' (ids: twinA, twinB); "
                "pass organizationId to choose one",
                matched_ids=["twinA", "twinB"],
            )
        )
        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action("resolve_organization_name_to_id", {"name": "Twin"})
        assert exc.value.error_code == ErrorCodes.INVALID_PARAMETER
        assert exc.value.field == "name"
        assert "twinA" in exc.value.message
        assert "organizationId" in exc.value.message
        rendered = " ".join([exc.value.message, *exc.value.suggestions])
        assert "Retry" not in rendered
        assert "API connection" not in rendered

    @pytest.mark.asyncio
    async def test_resolve_subscriber_email_keeps_the_auth_envelope(self, cred_tool):
        from src.revenium_mcp_server.common.auth_response_envelope import (
            auth_error_to_tool_error,
        )

        cred_tool.client.resolve_subscriber_email_to_id = AsyncMock(
            side_effect=auth_error_to_tool_error("missing credential")
        )
        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action(
                "resolve_subscriber_email_to_id", {"email": "user@company.com"}
            )
        assert exc.value.error_code == ErrorCodes.UNAUTHORIZED
        assert "Failed to resolve" not in exc.value.message

    @pytest.mark.asyncio
    async def test_resolve_organization_name_to_id_found(self, cred_tool):
        """resolve_organization_name_to_id returns org ID when name is found."""
        cred_tool.client.resolve_organization_name_to_id = AsyncMock(return_value="org_456")
        result = await cred_tool.handle_action(
            "resolve_organization_name_to_id", {"name": "Acme Corp"}
        )
        assert isinstance(result[0], TextContent)
        assert "org_456" in result[0].text
        assert "Acme Corp" in result[0].text

    @pytest.mark.asyncio
    async def test_resolve_organization_name_to_id_miss_is_an_error(self, cred_tool):
        """A name that matches no organization is an error, not a success-shaped answer."""
        cred_tool.client.resolve_organization_name_to_id = AsyncMock(return_value=None)
        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action(
                "resolve_organization_name_to_id", {"name": "NoSuchOrg"}
            )
        assert "No organization found with name: NoSuchOrg" in exc.value.message
        assert exc.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND
        assert exc.value.field == "name"

    @pytest.mark.asyncio
    async def test_resolve_organization_name_to_id_missing_name(self, cred_tool):
        """resolve_organization_name_to_id raises ToolError when name param is missing."""
        with pytest.raises(ToolError, match="name"):
            await cred_tool.handle_action("resolve_organization_name_to_id", {})

    @pytest.mark.asyncio
    async def test_resolve_organization_name_to_id_api_error(self, cred_tool):
        """resolve_organization_name_to_id raises ToolError on API failure."""
        cred_tool.client.resolve_organization_name_to_id = AsyncMock(
            side_effect=Exception("Timeout")
        )
        with pytest.raises(ToolError, match="Failed to resolve organization name"):
            await cred_tool.handle_action(
                "resolve_organization_name_to_id", {"name": "Acme Corp"}
            )

    @pytest.mark.asyncio
    async def test_dict_result_wrapped_in_text_content(self, cred_tool):
        """Dict results for non-standard actions are wrapped in TextContent (lines 383-389)."""
        cred_tool.documentation_handler.validate_credential_data = AsyncMock(
            return_value={"valid": True, "issues": []}
        )
        result = await cred_tool.handle_action("validate", {"label": "test"})
        assert isinstance(result[0], TextContent)
        data = json.loads(result[0].text)
        assert data["valid"] is True

    @pytest.mark.asyncio
    async def test_400_invalid_anomaly_id_maps_to_invalid_parameter(self, cred_tool):
        """400 with 'Invalid Anomaly ID' in message also maps to INVALID_PARAMETER (line 403)."""
        from src.revenium_mcp_server.client import ReveniumAPIError
        cred_tool._get_credential = AsyncMock(
            side_effect=ReveniumAPIError("Invalid Anomaly ID xyz", status_code=400)
        )
        with pytest.raises(ToolError) as exc_info:
            await cred_tool.handle_action("get", {"credential_id": "BADID"})
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER

    @pytest.mark.asyncio
    async def test_400_other_reason_maps_to_invalid_parameter(self, cred_tool):
        """400 without specific message maps to INVALID_PARAMETER with generic message (lines 418-429)."""
        from src.revenium_mcp_server.client import ReveniumAPIError
        cred_tool._get_credential = AsyncMock(
            side_effect=ReveniumAPIError("Bad Request: field missing", status_code=400)
        )
        with pytest.raises(ToolError) as exc_info:
            await cred_tool.handle_action("get", {"credential_id": "cred_1"})
        assert exc_info.value.error_code == ErrorCodes.INVALID_PARAMETER
        assert "Invalid request" in exc_info.value.message


# ---------------------------------------------------------------------------
# _list_credentials (lines 469-481)
# ---------------------------------------------------------------------------

class TestListCredentials:
    """Test _list_credentials method."""

    @pytest.mark.asyncio
    async def test_list_credentials_returns_paginated_obfuscated_results(self, cred_tool, mock_client):
        """_list_credentials calls client and returns obfuscated credentials with pagination."""
        raw_creds = [
            {"id": "c1", "label": "Key One", "externalSecret": "super_secret"},
        ]
        mock_client.get_credentials = AsyncMock(return_value={"_embedded": {}})
        mock_client._extract_embedded_data = MagicMock(return_value=raw_creds)
        mock_client._extract_pagination_info = MagicMock(
            return_value={"page": 0, "size": 20, "totalPages": 1}
        )

        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credentials_list",
            return_value=[{"id": "c1", "label": "Key One", "externalSecret": "***"}],
        ):
            result = await cred_tool._list_credentials({"page": 0, "size": 20}, client=mock_client)

        assert result["action"] == "list"
        assert result["resource_type"] == "subscriber_credentials"
        assert len(result["credentials"]) == 1
        assert result["credentials"][0]["externalSecret"] == "***"
        assert result["total_found"] == 1

    @pytest.mark.asyncio
    async def test_list_credentials_passes_filters(self, cred_tool, mock_client):
        """_list_credentials passes extra filter kwargs to get_credentials."""
        mock_client.get_credentials = AsyncMock(return_value={})
        mock_client._extract_embedded_data = MagicMock(return_value=[])
        mock_client._extract_pagination_info = MagicMock(return_value={})
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credentials_list",
            return_value=[],
        ):
            await cred_tool._list_credentials(
                {"page": 1, "size": 10, "filters": {"query": "prod-key"}},
                client=mock_client,
            )
        mock_client.get_credentials.assert_called_once_with(page=1, size=10, query="prod-key")


# ---------------------------------------------------------------------------
# _get_credential (lines 491-509)
# ---------------------------------------------------------------------------

class TestGetCredential:
    """Test _get_credential method."""

    @pytest.mark.asyncio
    async def test_get_credential_missing_id_raises_toolerror(self, cred_tool):
        """_get_credential without credential_id raises ToolError (lines 492-501)."""
        with pytest.raises(ToolError):
            await cred_tool._get_credential({}, client=MagicMock())

    @pytest.mark.asyncio
    async def test_get_credential_returns_obfuscated_data(self, cred_tool, mock_client):
        """_get_credential returns obfuscated credential (lines 503-509)."""
        raw_cred = {"id": "c1", "label": "Key", "externalSecret": "real_secret"}
        mock_client.get_credential_by_id = AsyncMock(return_value=raw_cred)
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value={"id": "c1", "label": "Key", "externalSecret": "***"},
        ):
            result = await cred_tool._get_credential({"credential_id": "c1"}, client=mock_client)
        assert result["externalSecret"] == "***"
        mock_client.get_credential_by_id.assert_called_once_with("c1")


# ---------------------------------------------------------------------------
# _create_credential (lines 514-727)
# ---------------------------------------------------------------------------

class TestCreateCredential:
    """Test _create_credential method — all branches."""

    @pytest.mark.asyncio
    async def test_create_from_credential_data_dict(self, cred_tool, mock_client):
        """Create from credential_data dict succeeds with required fields (lines 535-536, 672-727)."""
        created = {"id": "c_new", "label": "New Key", "externalSecret": "secret123"}
        mock_client.create_credential = AsyncMock(return_value=created)
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value=created,
        ):
            result = await cred_tool._create_credential(
                {
                    "credential_data": {
                        "label": "New Key",
                        "subscriberId": "sub_1",
                        "organizationId": "org_1",
                        "externalId": "ext_key",
                        "externalSecret": "secret123",
                    }
                },
                client=mock_client,
                dry_run_validator=MagicMock(),
            )
        assert result["id"] == "c_new"
        mock_client.create_credential.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_from_individual_params(self, cred_tool, mock_client):
        """Create using individual field params instead of credential_data dict (lines 541-561)."""
        created = {"id": "c_new2", "label": "Param Key", "externalSecret": "secret456"}
        mock_client.create_credential = AsyncMock(return_value=created)
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value=created,
        ):
            result = await cred_tool._create_credential(
                {
                    "label": "Param Key",
                    "subscriberId": "sub_2",
                    "organizationId": "org_2",
                    "externalId": "ext_k2",
                    "externalSecret": "secret456",
                },
                client=mock_client,
                dry_run_validator=MagicMock(),
            )
        assert result["id"] == "c_new2"

    @pytest.mark.asyncio
    async def test_create_missing_all_data_raises_toolerror(self, cred_tool, mock_client):
        """No credential_data and no individual params raises ToolError (lines 563-601)."""
        with pytest.raises(ToolError):
            await cred_tool._create_credential({}, client=mock_client, dry_run_validator=MagicMock())

    @pytest.mark.asyncio
    async def test_create_missing_required_field_raises_validation_error(self, cred_tool, mock_client):
        """Missing required field in credential_data raises validation ToolError (lines 686-705)."""
        with pytest.raises(ToolError) as exc_info:
            await cred_tool._create_credential(
                {
                    "credential_data": {
                        "label": "Incomplete Key",
                        # missing subscriberId, organizationId, externalId, externalSecret
                    }
                },
                client=mock_client,
                dry_run_validator=MagicMock(),
            )
        assert "Missing required fields" in str(exc_info.value.message)

    @pytest.mark.asyncio
    async def test_create_sets_name_from_label(self, cred_tool, mock_client):
        """Create auto-sets name field from label when name not provided (lines 708-709)."""
        created = {"id": "c3", "label": "Auto Name", "name": "Auto Name", "externalSecret": "s"}
        mock_client.create_credential = AsyncMock(return_value=created)
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value=created,
        ):
            await cred_tool._create_credential(
                {
                    "credential_data": {
                        "label": "Auto Name",
                        "subscriberId": "s1",
                        "organizationId": "o1",
                        "externalId": "k",
                        "externalSecret": "s",
                    }
                },
                client=mock_client,
                dry_run_validator=MagicMock(),
            )
        payload = mock_client.create_credential.call_args[0][0]
        assert payload["name"] == "Auto Name"

    @pytest.mark.asyncio
    async def test_create_sets_team_id(self, cred_tool, mock_client):
        """Create auto-sets teamId from client.team_id (lines 712-713)."""
        created = {"id": "c4", "externalSecret": "s"}
        mock_client.create_credential = AsyncMock(return_value=created)
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value=created,
        ):
            await cred_tool._create_credential(
                {
                    "credential_data": {
                        "label": "Key",
                        "subscriberId": "s1",
                        "organizationId": "o1",
                        "externalId": "k",
                        "externalSecret": "s",
                    }
                },
                client=mock_client,
                dry_run_validator=MagicMock(),
            )
        payload = mock_client.create_credential.call_args[0][0]
        assert payload["teamId"] == "team_abc"

    @pytest.mark.asyncio
    async def test_create_dry_run_returns_validation_result(self, cred_tool, mock_client):
        """dry_run=True returns validation result without calling create (lines 625-670)."""
        from src.revenium_mcp_server.dry_run.credential_dry_run import BillingImpact, CredentialDryRunValidator

        dry_run_result = MagicMock()
        dry_run_result.operation = "create"
        dry_run_result.valid = True
        dry_run_result.validation_issues = []
        dry_run_result.billing_impact = BillingImpact(
            affected_subscriptions=[],
            metering_impact="none",
            cost_implications="none",
            automation_risk="low",
            recommendations=[],
        )
        dry_run_result.confidence_score = 0.95
        dry_run_result.next_steps = ["proceed"]
        dry_run_result.preview_data = {"label": "Dry Key"}

        mock_dry_run_validator = MagicMock(spec=CredentialDryRunValidator)
        mock_dry_run_validator.validate_create_operation = AsyncMock(return_value=dry_run_result)
        cred_tool.business_context.get_billing_impact_explanation = MagicMock(
            return_value={"impact": "low"}
        )

        result = await cred_tool._create_credential(
            {
                "dry_run": True,
                "credential_data": {
                    "label": "Dry Key",
                    "subscriberId": "s1",
                    "organizationId": "o1",
                    "externalId": "k",
                    "externalSecret": "s",
                },
            },
            client=mock_client,
            dry_run_validator=mock_dry_run_validator,
        )

        assert result["dry_run"] is True
        assert result["ready_to_proceed"] is True
        assert result["validation_result"]["valid"] is True
        mock_dry_run_validator.validate_create_operation.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_resolves_subscriber_email(self, cred_tool, mock_client):
        """subscriber_email in credential_data triggers resolution (lines 604-613)."""
        mock_client.resolve_subscriber_email_to_id = AsyncMock(return_value="sub_resolved")
        created = {"id": "c5", "externalSecret": "s"}
        mock_client.create_credential = AsyncMock(return_value=created)
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value=created,
        ):
            await cred_tool._create_credential(
                {
                    "credential_data": {
                        "label": "Email Key",
                        "subscriber_email": "user@test.com",
                        "organizationId": "o1",
                        "externalId": "k",
                        "externalSecret": "s",
                    }
                },
                client=mock_client,
                dry_run_validator=MagicMock(),
            )
        payload = mock_client.create_credential.call_args[0][0]
        assert payload["subscriberId"] == "sub_resolved"
        assert "subscriber_email" not in payload

    @staticmethod
    def _credential_data(**overrides):
        data = {
            "label": "Key",
            "organizationId": "o1",
            "externalId": "k",
            "externalSecret": "s",
        }
        data.update(overrides)
        return data

    @pytest.mark.asyncio
    async def test_create_refuses_a_subscriber_email_that_matches_nobody(self, cred_tool, mock_client):
        mock_client.resolve_subscriber_email_to_id = AsyncMock(return_value=None)
        mock_client.create_credential = AsyncMock(return_value={"id": "never"})

        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action("create", {
                "credential_data": self._credential_data(subscriber_email="nobody@test.com"),
            })

        assert "nobody@test.com" in exc.value.message
        assert "not created" in exc.value.message
        assert exc.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND
        assert exc.value.field == "subscriber_email"
        mock_client.create_credential.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_refused_twice_with_the_same_arguments_still_refuses(
        self, cred_tool, mock_client
    ):
        """The execution path can run a failed call a second time with the same
        arguments, so a refusal must leave the caller's credential_data intact."""
        mock_client.resolve_subscriber_email_to_id = AsyncMock(return_value=None)
        mock_client.create_credential = AsyncMock(return_value={"id": "never"})
        arguments = {
            "credential_data": self._credential_data(subscriber_email="nobody@test.com"),
        }

        for _ in range(2):
            with pytest.raises(ToolError) as exc:
                await cred_tool.handle_action("create", arguments)
            assert exc.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND
            assert "nobody@test.com" in exc.value.message

        assert arguments["credential_data"]["subscriber_email"] == "nobody@test.com"
        assert "subscriberId" not in arguments["credential_data"]
        mock_client.create_credential.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_dry_run_refuses_a_subscriber_email_that_matches_nobody(
        self, cred_tool, mock_client
    ):
        mock_client.resolve_subscriber_email_to_id = AsyncMock(return_value=None)
        validator = MagicMock()
        validator.validate_create_operation = AsyncMock()

        with pytest.raises(ToolError) as exc:
            await cred_tool._create_credential(
                {
                    "dry_run": True,
                    "credential_data": self._credential_data(subscriber_email="nobody@test.com"),
                },
                client=mock_client,
                dry_run_validator=validator,
            )

        assert "nobody@test.com" in exc.value.message
        validator.validate_create_operation.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_stops_when_the_subscriber_lookup_fails(self, cred_tool, mock_client):
        """A failed lookup stops the create even when a subscriberId was also given."""
        from src.revenium_mcp_server.client import ReveniumAPIError

        mock_client.resolve_subscriber_email_to_id = AsyncMock(
            side_effect=ReveniumAPIError("Upstream unavailable", status_code=500)
        )
        mock_client.create_credential = AsyncMock(return_value={"id": "never"})

        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action("create", {
                "credential_data": self._credential_data(
                    subscriber_email="bad@test.com", subscriberId="s1",
                ),
            })

        assert "Upstream unavailable" in exc.value.message
        assert "no credential was created" in exc.value.message.lower()
        assert "credential not found" not in exc.value.message.lower()
        assert exc.value.error_code == ErrorCodes.API_ERROR
        assert exc.value.field == "subscriber_email"
        mock_client.create_credential.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_refuses_an_organization_name_the_search_cannot_confirm(
        self, cred_tool, mock_client
    ):
        from src.revenium_mcp_server.client import OrganizationNameUnresolvedError

        mock_client.resolve_organization_name_to_id = AsyncMock(
            side_effect=OrganizationNameUnresolvedError(
                "2 organizations are named 'Twin' (ids: twinA, twinB); "
                "pass organizationId to choose one",
                matched_ids=["twinA", "twinB"],
            )
        )
        mock_client.create_credential = AsyncMock(return_value={"id": "never"})

        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action("create", {
                "credential_data": self._credential_data(
                    subscriberId="s1", organization_name="Twin",
                ),
            })

        assert exc.value.error_code == ErrorCodes.INVALID_PARAMETER
        assert exc.value.field == "organization_name"
        assert "twinA" in exc.value.message
        assert "organizationId" in exc.value.message
        assert "no credential was created" in exc.value.message.lower()
        rendered = " ".join([exc.value.message, *exc.value.suggestions])
        assert "Retry" not in rendered
        assert "API connection" not in rendered
        mock_client.create_credential.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_keeps_the_auth_envelope_from_a_failed_lookup(
        self, cred_tool, mock_client
    ):
        from src.revenium_mcp_server.common.auth_response_envelope import (
            auth_error_to_tool_error,
        )

        mock_client.resolve_subscriber_email_to_id = AsyncMock(
            side_effect=auth_error_to_tool_error("missing credential")
        )
        mock_client.create_credential = AsyncMock(return_value={"id": "never"})

        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action("create", {
                "credential_data": self._credential_data(subscriber_email="a@test.com"),
            })

        assert exc.value.error_code == ErrorCodes.UNAUTHORIZED
        assert "lookup" not in exc.value.message.lower()
        mock_client.create_credential.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_with_an_empty_organization_name_makes_no_lookup(self, cred_tool, mock_client):
        mock_client.resolve_organization_name_to_id = AsyncMock(return_value="o_any")
        mock_client.get_organizations = AsyncMock(return_value={})
        mock_client.create_credential = AsyncMock(return_value={"id": "never"})

        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action("create", {
                "credential_data": self._credential_data(
                    subscriberId="s1", organization_name="  ",
                ),
            })

        assert exc.value.error_code == ErrorCodes.MISSING_PARAMETER
        assert exc.value.field == "organization_name"
        mock_client.resolve_organization_name_to_id.assert_not_awaited()
        mock_client.get_organizations.assert_not_awaited()
        mock_client.create_credential.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_organization_lookup_404_does_not_say_credential_not_found(
        self, cred_tool, mock_client
    ):
        from src.revenium_mcp_server.client import ReveniumAPIError

        mock_client.resolve_organization_name_to_id = AsyncMock(
            side_effect=ReveniumAPIError("Account not found", status_code=404)
        )
        mock_client.create_credential = AsyncMock(return_value={"id": "never"})

        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action("create", {
                "credential_data": self._credential_data(
                    subscriberId="s1", organization_name="Acme Corp",
                ),
            })

        assert "organization" in exc.value.message.lower()
        assert "Account not found" in exc.value.message
        assert "credential not found" not in exc.value.message.lower()
        assert exc.value.field == "organization_name"
        mock_client.create_credential.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_resolves_organization_name(self, cred_tool, mock_client):
        """organization_name in credential_data triggers resolution (lines 614-623)."""
        mock_client.resolve_organization_name_to_id = AsyncMock(return_value="org_resolved")
        created = {"id": "c7", "externalSecret": "s"}
        mock_client.create_credential = AsyncMock(return_value=created)
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value=created,
        ):
            await cred_tool._create_credential(
                {
                    "credential_data": {
                        "label": "Org Key",
                        "subscriberId": "s1",
                        "organization_name": "TechCorp",
                        "externalId": "k",
                        "externalSecret": "s",
                    }
                },
                client=mock_client,
                dry_run_validator=MagicMock(),
            )
        payload = mock_client.create_credential.call_args[0][0]
        assert payload["organizationId"] == "org_resolved"
        assert "organization_name" not in payload


# ---------------------------------------------------------------------------
# _update_credential (lines 735-956)
# ---------------------------------------------------------------------------

class TestUpdateCredential:
    """Test _update_credential method."""

    @pytest.mark.asyncio
    async def test_update_missing_credential_id_raises_toolerror(self, cred_tool, mock_client):
        """_update_credential without credential_id raises ToolError (lines 739-748)."""
        with pytest.raises(ToolError):
            await cred_tool._update_credential({"credential_data": {"label": "New"}}, client=mock_client)

    @pytest.mark.asyncio
    async def test_update_missing_credential_data_raises_toolerror(self, cred_tool, mock_client):
        """_update_credential without credential_data raises ToolError (lines 750-768)."""
        with pytest.raises(ToolError):
            await cred_tool._update_credential({"credential_id": "c1"}, client=mock_client)

    @pytest.mark.asyncio
    async def test_update_success_returns_result_dict(self, cred_tool, mock_client):
        """Successful update returns dict with credential_id and updated_fields (lines 889-917)."""
        current = {
            "id": "c1",
            "label": "Old Label",
            "name": "old",
            "subscriberId": "s1",
            "organizationId": "o1",
            "externalId": "k",
            "externalSecret": "s",
            "teamId": "team_abc",
        }
        updated = {"id": "c1", "label": "New Label", "externalSecret": "***"}
        mock_client.get_credential_by_id = AsyncMock(return_value=current)
        mock_client.update_credential = AsyncMock(return_value=updated)
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value=updated,
        ):
            cred_tool.business_context.get_billing_impact_explanation = MagicMock(
                return_value={"impact": "low"}
            )
            result = await cred_tool._update_credential(
                {"credential_id": "c1", "credential_data": {"label": "New Label"}},
                client=mock_client,
            )
        assert result["action"] == "update"
        assert result["credential_id"] == "c1"
        assert "label" in result["updated_fields"]

    @pytest.mark.asyncio
    async def test_update_label_also_updates_name(self, cred_tool, mock_client):
        """Updating label auto-updates name field in converted_updates (lines 796-799)."""
        current = {
            "id": "c1",
            "label": "Old",
            "name": "old",
            "subscriberId": "s1",
            "organizationId": "o1",
            "externalId": "k",
            "externalSecret": "s",
        }
        mock_client.get_credential_by_id = AsyncMock(return_value=current)
        mock_client.update_credential = AsyncMock(return_value={"id": "c1", "label": "New"})
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value={"id": "c1", "label": "New"},
        ):
            cred_tool.business_context.get_billing_impact_explanation = MagicMock(
                return_value={}
            )
            await cred_tool._update_credential(
                {"credential_id": "c1", "credential_data": {"label": "New"}},
                client=mock_client,
            )
        payload = mock_client.update_credential.call_args[0][1]
        assert payload["label"] == "New"
        assert payload["name"] == "New"

    @pytest.mark.asyncio
    async def test_update_not_found_raises_toolerror(self, cred_tool, mock_client):
        """get_credential_by_id returning None raises resource not found ToolError (lines 778-787)."""
        mock_client.get_credential_by_id = AsyncMock(return_value=None)
        with pytest.raises(ToolError):
            await cred_tool._update_credential(
                {"credential_id": "missing_c", "credential_data": {"label": "X"}},
                client=mock_client,
            )

    @pytest.mark.asyncio
    async def test_update_extracts_subscriber_id_from_nested(self, cred_tool, mock_client):
        """subscriberId extracted from nested subscriber object when not top-level (lines 813-817)."""
        current = {
            "id": "c1",
            "label": "Key",
            "name": "key",
            "subscriber": {"id": "sub_nested"},
            "organizationId": "o1",
            "externalId": "k",
            "externalSecret": "s",
        }
        mock_client.get_credential_by_id = AsyncMock(return_value=current)
        mock_client.update_credential = AsyncMock(return_value={"id": "c1"})
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value={"id": "c1"},
        ):
            cred_tool.business_context.get_billing_impact_explanation = MagicMock(return_value={})
            await cred_tool._update_credential(
                {"credential_id": "c1", "credential_data": {"label": "Updated"}},
                client=mock_client,
            )
        payload = mock_client.update_credential.call_args[0][1]
        assert payload["subscriberId"] == "sub_nested"

    @pytest.mark.asyncio
    async def test_update_extracts_organization_id_from_nested(self, cred_tool, mock_client):
        """organizationId extracted from nested organization object when not top-level (lines 819-823)."""
        current = {
            "id": "c1",
            "label": "Key",
            "name": "key",
            "subscriberId": "s1",
            "organization": {"id": "org_nested"},
            "externalId": "k",
            "externalSecret": "s",
        }
        mock_client.get_credential_by_id = AsyncMock(return_value=current)
        mock_client.update_credential = AsyncMock(return_value={"id": "c1"})
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value={"id": "c1"},
        ):
            cred_tool.business_context.get_billing_impact_explanation = MagicMock(return_value={})
            await cred_tool._update_credential(
                {"credential_id": "c1", "credential_data": {"label": "Updated"}},
                client=mock_client,
            )
        payload = mock_client.update_credential.call_args[0][1]
        assert payload["organizationId"] == "org_nested"

    @pytest.mark.asyncio
    async def test_update_preserves_subscription_associations(self, cred_tool, mock_client):
        """Existing subscriptions are preserved in the payload when not explicitly updated (lines 836-848)."""
        current = {
            "id": "c1",
            "label": "Key",
            "name": "key",
            "subscriberId": "s1",
            "organizationId": "o1",
            "externalId": "k",
            "externalSecret": "s",
            "subscriptions": [{"id": "sub_1"}],
        }
        mock_client.get_credential_by_id = AsyncMock(return_value=current)
        mock_client.update_credential = AsyncMock(return_value={"id": "c1"})
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value={"id": "c1"},
        ):
            cred_tool.business_context.get_billing_impact_explanation = MagicMock(return_value={})
            await cred_tool._update_credential(
                {"credential_id": "c1", "credential_data": {"label": "Updated"}},
                client=mock_client,
            )
        payload = mock_client.update_credential.call_args[0][1]
        assert payload["subscriptions"] == [{"id": "sub_1"}]

    @pytest.mark.asyncio
    async def test_update_removes_readonly_fields(self, cred_tool, mock_client):
        """Read-only fields like 'id', 'createdAt', '_links' are stripped from payload (lines 856-887)."""
        current = {
            "id": "c1",
            "label": "Key",
            "name": "key",
            "subscriberId": "s1",
            "organizationId": "o1",
            "externalId": "k",
            "externalSecret": "s",
            "createdAt": "2024-01-01",
            "_links": {"self": {"href": "/credentials/c1"}},
        }
        mock_client.get_credential_by_id = AsyncMock(return_value=current)
        mock_client.update_credential = AsyncMock(return_value={"id": "c1"})
        with patch(
            "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.obfuscate_credential_data",
            return_value={"id": "c1"},
        ):
            cred_tool.business_context.get_billing_impact_explanation = MagicMock(return_value={})
            await cred_tool._update_credential(
                {"credential_id": "c1", "credential_data": {"label": "Updated"}},
                client=mock_client,
            )
        payload = mock_client.update_credential.call_args[0][1]
        assert "id" not in payload
        assert "createdAt" not in payload
        assert "_links" not in payload

    @pytest.mark.asyncio
    async def test_update_api_error_with_status_code_raises_toolerror(self, cred_tool, mock_client):
        """API error with status_code attribute is mapped to ToolError (lines 929-941)."""
        error = Exception("API error")
        error.status_code = 403
        mock_client.get_credential_by_id = AsyncMock(side_effect=error)
        with pytest.raises(ToolError) as exc_info:
            await cred_tool._update_credential(
                {"credential_id": "c1", "credential_data": {"label": "X"}},
                client=mock_client,
            )
        assert "API error" in exc_info.value.message

    @pytest.mark.asyncio
    async def test_update_generic_error_raises_toolerror(self, cred_tool, mock_client):
        """Generic error without status_code raises ToolError with PROCESSING_ERROR (lines 943-956)."""
        mock_client.get_credential_by_id = AsyncMock(
            side_effect=RuntimeError("connection reset")
        )
        with pytest.raises(ToolError) as exc_info:
            await cred_tool._update_credential(
                {"credential_id": "c1", "credential_data": {"label": "X"}},
                client=mock_client,
            )
        assert exc_info.value.error_code == ErrorCodes.PROCESSING_ERROR


_STORED_CREDENTIAL = {
    "id": "c1",
    "label": "Key",
    "name": "Key",
    "externalId": "**.7f2c",
    "externalSecret": "********3a1zz",
    "subscriber": {"id": "s1"},
    "organization": {"id": "o1"},
    "tags": ["mcp-test"],
}


class TestCredentialUpdateNamesWhatThePlatformKept:
    """BACK-7682: an update the platform answers with its old values is an error, not a success."""

    @staticmethod
    async def _update(cred_tool, mock_client, credential_data, answer=None, stored=None):
        stored = dict(_STORED_CREDENTIAL if stored is None else stored)
        mock_client.get_credential_by_id = AsyncMock(return_value=stored)
        mock_client.update_credential = AsyncMock(
            side_effect=lambda credential_id, body: (
                answer if answer is not None else credential_as_answered(stored, body)
            )
        )
        return await cred_tool.handle_action(
            "update", {"credential_id": "c1", "credential_data": credential_data}
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tags", [[], None], ids=["empty", "null"])
    async def test_clearing_stored_tags_is_refused_before_anything_is_sent(
        self, cred_tool, mock_client, tags
    ):
        with pytest.raises(ToolError) as refusal:
            await self._update(cred_tool, mock_client, {"tags": tags, "label": "Renamed"})

        assert "The tags of credential c1 cannot be cleared this way" in refusal.value.message
        assert (
            "On update, a non-empty list replaces the tags and an empty or missing list "
            "keeps them." in refusal.value.message
        )
        assert "['mcp-test']" in refusal.value.message
        assert refusal.value.field == "credential_data.tags"
        mock_client.update_credential.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_empty_tags_on_a_credential_without_tags_are_sent(self, cred_tool, mock_client):
        result = await self._update(
            cred_tool, mock_client, {"tags": []}, stored={**_STORED_CREDENTIAL, "tags": []}
        )

        assert "Credential update completed successfully" in result[0].text
        assert mock_client.update_credential.await_args.args[1]["tags"] == []

    @pytest.mark.asyncio
    async def test_tags_the_platform_keeps_are_named_in_an_error(self, cred_tool, mock_client):
        with pytest.raises(ToolError) as refusal:
            await self._update(
                cred_tool, mock_client, {"tags": ["prod"]}, answer=dict(_STORED_CREDENTIAL)
            )

        assert "The credential c1 was not fully updated" in refusal.value.message
        assert "tags (sent ['prod'], stored ['mcp-test'])" in refusal.value.message

    @pytest.mark.asyncio
    async def test_a_label_the_platform_keeps_is_named_in_an_error(self, cred_tool, mock_client):
        with pytest.raises(ToolError) as refusal:
            await self._update(
                cred_tool, mock_client, {"label": "Renamed"}, answer=dict(_STORED_CREDENTIAL)
            )

        assert "label (sent 'Renamed', stored 'Key')" in refusal.value.message
        assert "name (sent 'Renamed', stored 'Key')" in refusal.value.message

    @pytest.mark.asyncio
    async def test_tags_answered_in_another_order_are_a_success(self, cred_tool, mock_client):
        answer = {**_STORED_CREDENTIAL, "tags": ["eu", "prod"]}

        result = await self._update(cred_tool, mock_client, {"tags": ["prod", "eu"]}, answer=answer)

        assert "Credential update completed successfully" in result[0].text

    @pytest.mark.asyncio
    async def test_a_masked_secret_in_the_answer_is_a_success(self, cred_tool, mock_client):
        result = await self._update(
            cred_tool,
            mock_client,
            {"externalId": "new-key", "externalSecret": "new-secret"},
            answer=dict(_STORED_CREDENTIAL),
        )

        assert "Credential update completed successfully" in result[0].text

    @pytest.mark.asyncio
    async def test_a_label_sent_beside_another_name_is_reported_replaced_by_the_name(
        self, cred_tool, mock_client
    ):
        answer = {**_STORED_CREDENTIAL, "label": "Internal", "name": "Internal"}

        result = await self._update(
            cred_tool, mock_client, {"label": "Shown", "name": "Internal"}, answer=answer
        )

        text = result[0].text
        assert "completed successfully" not in text
        assert (
            "Credential update completed. The label 'Shown' was not stored: the platform sets "
            "a credential's label to its name (\"A display label. Set automatically to the "
            "credential's name.\"), so the label is 'Internal'."
        ) in text

    @pytest.mark.asyncio
    async def test_a_label_answered_as_neither_the_label_nor_the_name_sent_is_named_in_an_error(
        self, cred_tool, mock_client
    ):
        answer = {**_STORED_CREDENTIAL, "label": "Key", "name": "Internal"}

        with pytest.raises(ToolError) as refusal:
            await self._update(
                cred_tool, mock_client, {"label": "Shown", "name": "Internal"}, answer=answer
            )

        assert "The credential c1 was not fully updated" in refusal.value.message
        assert "label (sent 'Shown', stored 'Key')" in refusal.value.message
        assert "name (" not in refusal.value.message

    @pytest.mark.asyncio
    async def test_a_record_read_back_whole_with_only_a_new_label_says_the_label_follows_the_name(
        self, cred_tool, mock_client
    ):
        result = await self._update(
            cred_tool, mock_client, {**_STORED_CREDENTIAL, "label": "Renamed"}
        )

        text = result[0].text
        assert "The label 'Renamed' was not stored" in text
        assert "so the label is 'Key'." in text
        assert mock_client.update_credential.await_args.args[1]["name"] == "Key"

    @pytest.mark.asyncio
    async def test_a_subscription_change_the_platform_ignored_is_named_in_an_error(
        self, cred_tool, mock_client
    ):
        stored = {**_STORED_CREDENTIAL, "subscriptions": [{"id": "sub_a", "label": "Gold"}]}

        with pytest.raises(ToolError) as refusal:
            await self._update(
                cred_tool, mock_client, {"subscriptionIds": ["sub_b"]}, answer=dict(stored), stored=stored
            )

        assert "The credential c1 was not fully updated" in refusal.value.message
        assert "subscriptionIds (sent ['sub_b'], stored ['sub_a'])" in refusal.value.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sent, linked",
        [(["sub_b", "sub_a"], [{"id": "sub_a"}, {"id": "sub_b"}]), ([], []), ([], None)],
        ids=["linked_in_another_order", "unlinked_empty", "unlinked_null"],
    )
    async def test_a_subscription_change_the_answer_shows_is_a_success(
        self, cred_tool, mock_client, sent, linked
    ):
        stored = {**_STORED_CREDENTIAL, "subscriptions": [{"id": "sub_a"}]}
        answer = {**stored, "subscriptions": linked}

        result = await self._update(
            cred_tool, mock_client, {"subscriptionIds": sent}, answer=answer, stored=stored
        )

        assert "Credential update completed successfully" in result[0].text

    @pytest.mark.asyncio
    async def test_a_subscription_change_the_answer_does_not_show_is_reported_unconfirmed(
        self, cred_tool, mock_client
    ):
        answer = dict(_STORED_CREDENTIAL)

        result = await self._update(cred_tool, mock_client, {"subscriptionIds": ["sub_b"]}, answer=answer)

        text = result[0].text
        assert "completed successfully" not in text
        assert (
            "Credential update sent, but not confirmed for subscriptionIds: the platform's "
            "answer does not show subscriptions. Use 'get' with credential_id='c1' to see what "
            "the credential stores."
        ) in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "field, record, stored_id",
        [("subscriberId", "subscriber", "s1"), ("organizationId", "organization", "o1")],
    )
    async def test_a_reference_the_platform_kept_is_named_in_an_error(
        self, cred_tool, mock_client, field, record, stored_id
    ):
        with pytest.raises(ToolError) as refusal:
            await self._update(
                cred_tool, mock_client, {field: "changed"}, answer=dict(_STORED_CREDENTIAL)
            )

        assert f"{field} (sent 'changed', stored '{stored_id}')" in refusal.value.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field", ["subscriberId", "organizationId"])
    async def test_a_reference_the_answer_shows_changed_is_a_success(self, cred_tool, mock_client, field):
        result = await self._update(cred_tool, mock_client, {field: "changed"})

        assert "Credential update completed successfully" in result[0].text

    @pytest.mark.asyncio
    async def test_a_record_read_back_whole_with_a_new_name_is_a_success(self, cred_tool, mock_client):
        stored = {
            **_STORED_CREDENTIAL,
            "created": "2026-12-01T10:00:00Z",
            "updated": "2026-12-01T10:00:00Z",
            "resourceType": "credential",
            "identityProvider": None,
            "team": {"id": "t1"},
            "subscriptions": [{"id": "sub_a"}],
            "_links": {"self": {"href": "https://api.example/credentials/c1"}},
        }
        answer = {**stored, "label": "Renamed", "name": "Renamed", "updated": "2026-12-18T09:30:00Z"}

        result = await self._update(
            cred_tool,
            mock_client,
            {**stored, "label": "Renamed", "name": "Renamed"},
            answer=answer,
            stored=stored,
        )

        assert "Credential update completed successfully" in result[0].text
        sent = mock_client.update_credential.await_args.args[1]
        assert sent["name"] == "Renamed"
        assert "updated" not in sent

    @pytest.mark.asyncio
    async def test_a_read_back_record_whose_rename_the_platform_kept_is_an_error(
        self, cred_tool, mock_client
    ):
        stored = {**_STORED_CREDENTIAL, "updated": "2026-12-01T10:00:00Z"}
        answer = {**stored, "updated": "2026-12-18T09:30:00Z"}

        with pytest.raises(ToolError) as refusal:
            await self._update(
                cred_tool, mock_client, {**stored, "name": "Renamed"}, answer=answer, stored=stored
            )

        assert "name (sent 'Renamed', stored 'Key')" in refusal.value.message
        assert "updated (sent" not in refusal.value.message

    @pytest.mark.asyncio
    async def test_an_update_without_tags_leaves_them_out_of_the_check(self, cred_tool, mock_client):
        result = await self._update(cred_tool, mock_client, {"label": "Renamed"})

        assert "Credential update completed successfully" in result[0].text
        assert mock_client.update_credential.await_args.args[1]["tags"] == ["mcp-test"]


def _answered_without(*keys):
    def answer(credential_id, body):
        answered = credential_as_answered(dict(_STORED_CREDENTIAL), body)
        return {key: value for key, value in answered.items() if key not in keys}

    return answer


class TestTheUpdateResultListsOnlyWhatTheAnswerConfirms:
    """BACK-7682: the result's field lists agree with the message about each field."""

    @staticmethod
    async def _update(cred_tool, mock_client, credential_data, answer):
        mock_client.get_credential_by_id = AsyncMock(return_value=dict(_STORED_CREDENTIAL))
        mock_client.update_credential = AsyncMock(side_effect=answer)
        return await cred_tool._update_credential(
            {"credential_id": "c1", "credential_data": credential_data}, client=mock_client
        )

    @pytest.mark.asyncio
    async def test_a_label_the_answer_does_not_show_is_unconfirmed_not_replaced(
        self, cred_tool, mock_client
    ):
        result = await self._update(
            cred_tool, mock_client, {"label": "Shown", "name": "Internal"}, _answered_without("label")
        )

        assert "was not stored" not in result["update_message"]
        assert result["update_message"] == (
            "Credential update sent, but not confirmed for label: the platform's answer does not "
            "show label. Use 'get' with credential_id='c1' to see what the credential stores."
        )
        assert result["updated_fields"] == ["name"]
        assert result["unconfirmed_fields"] == ["label"]
        assert result["replaced_fields"] == []

    @pytest.mark.asyncio
    async def test_a_label_the_answer_shows_replaced_by_the_name_is_listed_as_replaced(
        self, cred_tool, mock_client
    ):
        result = await self._update(
            cred_tool, mock_client, {"label": "Shown", "name": "Internal"}, _answered_without()
        )

        assert "so the label is 'Internal'." in result["update_message"]
        assert result["updated_fields"] == ["name"]
        assert result["unconfirmed_fields"] == []
        assert result["replaced_fields"] == ["label"]

    @pytest.mark.asyncio
    async def test_a_subscription_change_the_answer_does_not_show_is_not_listed_as_updated(
        self, cred_tool, mock_client
    ):
        result = await self._update(
            cred_tool,
            mock_client,
            {"subscriptionIds": ["sub_b"], "tags": ["prod"]},
            _answered_without("subscriptions"),
        )

        assert "not confirmed for subscriptionIds" in result["update_message"]
        assert result["updated_fields"] == ["tags"]
        assert result["unconfirmed_fields"] == ["subscriptionIds"]

    @pytest.mark.asyncio
    async def test_a_record_read_back_whole_lists_only_the_fields_the_answer_confirms(
        self, cred_tool, mock_client
    ):
        stored_fields = {**_STORED_CREDENTIAL, "updated": "2026-12-01T10:00:00Z"}

        result = await self._update(
            cred_tool,
            mock_client,
            {**stored_fields, "label": "Renamed", "name": "Renamed"},
            _answered_without(),
        )

        assert result["update_message"] == "Credential update completed successfully"
        assert result["updated_fields"] == ["label", "name"]
        assert result["unconfirmed_fields"] == []

    @pytest.mark.asyncio
    async def test_a_record_read_back_whole_with_only_a_new_name_is_a_plain_success(
        self, cred_tool, mock_client
    ):
        result = await self._update(
            cred_tool, mock_client, {**_STORED_CREDENTIAL, "name": "Renamed"}, _answered_without()
        )

        assert result["update_message"] == "Credential update completed successfully"
        assert result["updated_fields"] == ["name"]
        assert result["unconfirmed_fields"] == []
        assert result["replaced_fields"] == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "credential_data",
        [{**_STORED_CREDENTIAL, "label": "Shown", "name": "Internal"}, {"label": "Shown", "name": "Internal"}],
        ids=["whole_record", "partial"],
    )
    async def test_a_new_label_beside_another_name_is_still_listed_as_replaced(
        self, cred_tool, mock_client, credential_data
    ):
        result = await self._update(cred_tool, mock_client, credential_data, _answered_without())

        assert result["update_message"].startswith("Credential update completed. The label 'Shown' was not stored")
        assert result["updated_fields"] == ["name"]
        assert result["unconfirmed_fields"] == []
        assert result["replaced_fields"] == ["label"]

    @pytest.mark.asyncio
    async def test_a_masked_secret_the_message_reports_done_is_listed_as_updated(
        self, cred_tool, mock_client
    ):
        result = await self._update(
            cred_tool, mock_client, {"externalSecret": "new-secret"}, _answered_without()
        )

        assert result["update_message"] == "Credential update completed successfully"
        assert result["updated_fields"] == ["externalSecret"]


class TestAnUpdateListIsComparedAsItsItemsAre:
    """A list sent and the list stored agree when their items do, in any order, as scalars agree."""

    @pytest.mark.parametrize(
        "sent, stored",
        [([1], [1.0]), ([True], [1]), ([2, 1], [1.0, 2]), ([], None)],
        ids=["int_and_float", "bool_and_int", "reordered", "empty_and_null"],
    )
    def test_equal_items_are_applied(self, sent, stored):
        assert unapplied_fields({"values": sent}, {"values": stored}) == {}

    @pytest.mark.parametrize(
        "sent, stored",
        [([1], ["1"]), ([1, 1], [1]), (["a"], None), (["a"], [{"id": "a"}])],
        ids=["int_and_text", "a_duplicate", "list_and_null", "list_and_records"],
    )
    def test_different_items_are_named(self, sent, stored):
        assert set(unapplied_fields({"values": sent}, {"values": stored})) == {"values"}


# ---------------------------------------------------------------------------
# _delete_credential (lines 960-981)
# ---------------------------------------------------------------------------

class TestDeleteCredential:
    """Test _delete_credential method."""

    @pytest.mark.asyncio
    async def test_delete_missing_credential_id_raises_toolerror(self, cred_tool, mock_client):
        """_delete_credential without credential_id raises ToolError (lines 961-972)."""
        with pytest.raises(ToolError):
            await cred_tool._delete_credential({}, client=mock_client)

    @pytest.mark.asyncio
    async def test_delete_calls_client_and_returns_dict(self, cred_tool, mock_client):
        """Successful delete calls client.delete_credential and returns status dict (lines 974-981)."""
        mock_client.delete_credential = AsyncMock(return_value=None)
        result = await cred_tool._delete_credential({"credential_id": "c1"}, client=mock_client)
        mock_client.delete_credential.assert_called_once_with("c1")
        assert result["action"] == "delete"
        assert result["credential_id"] == "c1"
        assert result["status"] == "deleted"


# ---------------------------------------------------------------------------
# _get_supported_actions and _get_tool_capabilities (lines 986, 1007-1009)
# ---------------------------------------------------------------------------

class TestIntrospectionMethods:
    """Test _get_supported_actions and _get_tool_capabilities."""

    @pytest.mark.asyncio
    async def test_get_supported_actions_returns_expected_list(self, cred_tool):
        """_get_supported_actions returns a list with all expected action names (line 986)."""
        actions = await cred_tool._get_supported_actions()
        assert isinstance(actions, list)
        for action in ["list", "get", "create", "update", "delete", "get_capabilities",
                        "validate", "get_subscription_details", "get_product_details",
                        "resolve_subscriber_email_to_id", "resolve_organization_name_to_id"]:
            assert action in actions

    @pytest.mark.asyncio
    async def test_get_tool_capabilities_returns_capability_list(self, cred_tool):
        """_get_tool_capabilities returns a list of ToolCapability objects (lines 1007-1009)."""
        caps = await cred_tool._get_tool_capabilities()
        assert isinstance(caps, list)
        assert len(caps) > 0
        # Verify each item has a name attribute (ToolCapability)
        for cap in caps:
            assert hasattr(cap, "name")
            assert isinstance(cap.name, str)

    @pytest.mark.asyncio
    async def test_get_input_schema_has_action_as_only_required_field(self, cred_tool):
        """_get_input_schema marks 'action' as the only required parameter — all other
        fields are contextual to the chosen action."""
        schema = await cred_tool._get_input_schema()
        assert schema["type"] == "object"
        assert "action" in schema["properties"]
        assert schema["required"] == ["action"]
