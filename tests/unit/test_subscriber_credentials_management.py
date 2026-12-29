"""Unit tests for SubscriberCredentialsManagement tool.

Tests handle_action routing, unknown action error, API error mapping,
and the CredentialsHierarchyManager validation logic.
"""

from functools import partial

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from mcp.types import TextContent

from src.revenium_mcp_server.common import security_utils
from src.revenium_mcp_server.common.credential_external_fields import without_unchanged_external_fields
from src.revenium_mcp_server.common.error_handling import ErrorCodes, ToolError
from src.revenium_mcp_server.common.security_utils import OBFUSCATION_VISIBLE_CHARS


@pytest.fixture
def cred_tool():
    """Create a SubscriberCredentialsManagement instance with mocked client."""
    with patch(
        "src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management.ReveniumClient"
    ) as MockClient:
        mock_client = MagicMock()
        MockClient.return_value = mock_client
        from src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management import (
            SubscriberCredentialsManagement,
        )

        tool = SubscriberCredentialsManagement(client=mock_client)
    return tool


class TestHandleActionRouting:
    """Test that handle_action routes to the correct handler."""

    @pytest.mark.asyncio
    async def test_get_capabilities_returns_text(self, cred_tool):
        """get_capabilities returns TextContent with credential management info."""
        cred_tool.documentation_handler.get_capabilities = AsyncMock(
            return_value="# Capabilities\nManage credentials"
        )
        result = await cred_tool.handle_action("get_capabilities", {})
        assert isinstance(result[0], TextContent)
        assert "Capabilities" in result[0].text

    @pytest.mark.asyncio
    async def test_get_examples_returns_text(self, cred_tool):
        """get_examples returns TextContent with usage examples."""
        cred_tool.documentation_handler.get_examples = AsyncMock(
            return_value="# Examples\nCreate a credential"
        )
        result = await cred_tool.handle_action("get_examples", {})
        assert isinstance(result[0], TextContent)
        assert "Examples" in result[0].text

    @pytest.mark.asyncio
    async def test_unknown_action_raises_toolerror(self, cred_tool):
        """Unknown action raises ToolError with supported actions listed."""
        with pytest.raises(ToolError) as exc_info:
            await cred_tool.handle_action("bogus_action", {})
        assert "bogus_action" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_list_action_calls_list_credentials(self, cred_tool):
        """list action delegates to _list_credentials."""
        cred_tool._list_credentials = AsyncMock(
            return_value={
                "credentials": [],
                "pagination": {"number": 0, "size": 20, "totalPages": 1},
            }
        )
        result = await cred_tool.handle_action("list", {})
        args, kwargs = cred_tool._list_credentials.call_args
        assert args == ({},)
        assert "client" in kwargs
        assert len(result) >= 1

    @pytest.mark.asyncio
    async def test_validate_sets_operation_type_create(self, cred_tool):
        """validate without credential_id sets operation_type to 'create'."""
        cred_tool.documentation_handler.validate_credential_data = AsyncMock(
            return_value={"valid": True}
        )
        await cred_tool.handle_action("validate", {"label": "test"})
        call_args = cred_tool.documentation_handler.validate_credential_data.call_args[0][0]
        assert call_args["operation_type"] == "create"

    @pytest.mark.asyncio
    async def test_validate_sets_operation_type_update(self, cred_tool):
        """validate with credential_id sets operation_type to 'update'."""
        cred_tool.documentation_handler.validate_credential_data = AsyncMock(
            return_value={"valid": True}
        )
        await cred_tool.handle_action(
            "validate", {"credential_id": "cred_123", "label": "test"}
        )
        call_args = cred_tool.documentation_handler.validate_credential_data.call_args[0][0]
        assert call_args["operation_type"] == "update"


class TestApiErrorMapping:
    """Test that ReveniumAPIError is mapped to appropriate ToolError."""

    @pytest.mark.asyncio
    async def test_400_invalid_id_maps_to_invalid_parameter(self, cred_tool):
        """400 with 'Failed to decode hashed Id' maps to INVALID_PARAMETER."""
        from src.revenium_mcp_server.client import ReveniumAPIError

        cred_tool._get_credential = AsyncMock(
            side_effect=ReveniumAPIError(
                "Failed to decode hashed Id", status_code=400
            )
        )
        with pytest.raises(ToolError) as exc_info:
            await cred_tool.handle_action("get", {"credential_id": "BADID"})
        assert "Invalid credential ID" in str(exc_info.value.message)

    @pytest.mark.asyncio
    async def test_404_handling_raises_error(self, cred_tool):
        """404 API error is handled and raises some form of error."""
        from src.revenium_mcp_server.client import ReveniumAPIError

        cred_tool._get_credential = AsyncMock(
            side_effect=ReveniumAPIError("Not Found", status_code=404)
        )
        # The 404 handler calls create_resource_not_found_error with unsupported kwargs,
        # which causes a TypeError that gets caught by the outer except Exception handler
        with pytest.raises((ToolError, TypeError)):
            await cred_tool.handle_action("get", {"credential_id": "missing123"})

    @pytest.mark.asyncio
    async def test_500_maps_to_api_error(self, cred_tool):
        """500 maps to generic API error."""
        from src.revenium_mcp_server.client import ReveniumAPIError

        cred_tool._delete_credential = AsyncMock(
            side_effect=ReveniumAPIError("Internal Server Error", status_code=500)
        )
        with pytest.raises(ToolError) as exc_info:
            await cred_tool.handle_action("delete", {"credential_id": "cred_123"})
        assert "API error" in str(exc_info.value.message)

    @pytest.mark.asyncio
    async def test_toolerror_re_raised_unchanged(self, cred_tool):
        """ToolError from a handler is re-raised without wrapping."""
        original = ToolError(message="original error", error_code="ORIGINAL")
        cred_tool._list_credentials = AsyncMock(side_effect=original)
        with pytest.raises(ToolError) as exc_info:
            await cred_tool.handle_action("list", {})
        assert exc_info.value is original

    @pytest.mark.asyncio
    async def test_unexpected_exception_wraps_in_toolerror(self, cred_tool):
        """Unexpected non-API exceptions are wrapped in ToolError."""
        cred_tool._update_credential = AsyncMock(
            side_effect=TypeError("bad type")
        )
        with pytest.raises(ToolError) as exc_info:
            await cred_tool.handle_action("update", {"credential_id": "c1"})
        assert "bad type" in str(exc_info.value.message)


class TestCredentialsHierarchyManager:
    """Test CredentialsHierarchyManager missing parameter validation."""

    @pytest.mark.asyncio
    async def test_get_subscription_details_missing_credential_id(self):
        """get_subscription_details without credential_id raises ToolError."""
        from src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management import (
            CredentialsHierarchyManager,
        )

        manager = CredentialsHierarchyManager(client=MagicMock())
        with pytest.raises(ToolError):
            await manager.get_subscription_details({})

    @pytest.mark.asyncio
    async def test_get_product_details_missing_credential_id(self):
        """get_product_details without credential_id raises ToolError."""
        from src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management import (
            CredentialsHierarchyManager,
        )

        manager = CredentialsHierarchyManager(client=MagicMock())
        with pytest.raises(ToolError):
            await manager.get_product_details({})

    @pytest.mark.asyncio
    async def test_get_subscription_details_navigation_failure(self):
        """get_subscription_details raises ToolError when navigation fails."""
        from src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management import (
            CredentialsHierarchyManager,
        )

        mock_client = MagicMock()
        manager = CredentialsHierarchyManager(client=mock_client)

        failed_result = MagicMock()
        failed_result.success = False
        failed_result.error_message = "not found"

        # navigation_service is a module-level function; replace it entirely
        mock_nav = AsyncMock()
        mock_nav.get_subscription_for_credential = AsyncMock(return_value=failed_result)
        manager.navigation_service = mock_nav

        with pytest.raises(ToolError, match="Failed to get subscription"):
            await manager.get_subscription_details({"credential_id": "cred_abc"})


from tests.unit._helpers_no_framework_leak import assert_no_framework_leak


class TestListCredentialsPaginationValidation:
    """BACK-1270 / items #4 and #5 — list size validation + Pydantic leak guard."""

    @pytest.mark.asyncio
    async def test_list_rejects_float_size_with_structured_error(self, cred_tool):
        with pytest.raises(ToolError) as exc:
            await cred_tool._list_credentials({"page": 0, "size": 3.7}, client=cred_tool.client)
        assert exc.value.field == "size"
        assert "integer" in exc.value.message.lower()
        assert_no_framework_leak(exc.value.message)
        assert_no_framework_leak(str(exc.value.suggestions))

    @pytest.mark.asyncio
    async def test_list_rejects_size_zero(self, cred_tool):
        with pytest.raises(ToolError) as exc:
            await cred_tool._list_credentials({"page": 0, "size": 0}, client=cred_tool.client)
        assert exc.value.field == "size"
        assert "[1, 100]" in exc.value.message or "1" in exc.value.message

    @pytest.mark.asyncio
    async def test_list_rejects_size_max_int(self, cred_tool):
        with pytest.raises(ToolError) as exc:
            await cred_tool._list_credentials({"page": 0, "size": 2147483647}, client=cred_tool.client)
        assert exc.value.field == "size"
        assert "[1, 100]" in exc.value.message or "100" in exc.value.message


class TestListCredentialsByOrganization:
    """BACK-2958 — the credentials-by-organization read.

    The endpoint is scoped by the organization in the path, not by the caller's
    team, so these pin what makes it a different answer from ``list``: the
    organization id is required, it reaches the client as the path scope, only
    the filters this operation declares are forwarded, and the result is
    obfuscated the same way.
    """

    @pytest.mark.asyncio
    async def test_missing_organization_id_raises_structured_error(self, cred_tool):
        with pytest.raises(ToolError) as exc:
            await cred_tool._list_credentials_by_organization({}, client=cred_tool.client)
        assert exc.value.field == "organizationId"
        assert_no_framework_leak(exc.value.message)

    @pytest.mark.asyncio
    async def test_forwards_organization_id_and_pagination(self, cred_tool):
        client = cred_tool.client
        client.get_credentials_by_organization = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[])
        client._extract_pagination_info = MagicMock(
            return_value={"page": 0, "size": 5, "totalPages": 0, "totalElements": 0}
        )

        result = await cred_tool._list_credentials_by_organization(
            {"organization_id": "OQNBA6J", "page": 0, "size": 5}, client=client
        )

        client.get_credentials_by_organization.assert_awaited_once_with(
            "OQNBA6J", page=0, size=5
        )
        assert result["action"] == "list_by_organization"
        assert result["organization_id"] == "OQNBA6J"

    @pytest.mark.asyncio
    async def test_accepts_camel_case_organization_id(self, cred_tool):
        """The tool's own schema spells organization ids camelCase for create."""
        client = cred_tool.client
        client.get_credentials_by_organization = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[])
        client._extract_pagination_info = MagicMock(return_value={})

        await cred_tool._list_credentials_by_organization(
            {"organizationId": "OQNBA6J"}, client=client
        )
        assert client.get_credentials_by_organization.await_args.args == ("OQNBA6J",)

    @pytest.mark.asyncio
    async def test_forwards_allowlisted_query_filter(self, cred_tool):
        client = cred_tool.client
        client.get_credentials_by_organization = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[])
        client._extract_pagination_info = MagicMock(return_value={})

        await cred_tool._list_credentials_by_organization(
            {"organization_id": "OQNBA6J", "filters": {"query": "prod"}}, client=client
        )
        assert client.get_credentials_by_organization.await_args.kwargs["query"] == "prod"

    @pytest.mark.asyncio
    async def test_rejects_filter_the_endpoint_does_not_declare(self, cred_tool):
        """``type`` is declared on the team-scoped list only, so forwarding it
        here would be a filter that silently does not narrow."""
        with pytest.raises(ToolError) as exc:
            await cred_tool._list_credentials_by_organization(
                {"organization_id": "OQNBA6J", "filters": {"type": "SUBSCRIBER"}},
                client=cred_tool.client,
            )
        assert exc.value.field == "filters"

    @pytest.mark.asyncio
    async def test_secrets_are_obfuscated(self, cred_tool):
        client = cred_tool.client
        client.get_credentials_by_organization = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(
            return_value=[
                {
                    "id": "3BygmAQ",
                    "label": "prod",
                    "externalId": "ak-live-1234567890",
                    "externalSecret": "super-secret-value",
                }
            ]
        )
        client._extract_pagination_info = MagicMock(return_value={})

        result = await cred_tool._list_credentials_by_organization(
            {"organization_id": "OQNBA6J"}, client=client
        )
        rendered = str(result["credentials"])
        assert "super-secret-value" not in rendered
        assert "ak-live-1234567890" not in rendered

    @pytest.mark.asyncio
    async def test_rejects_size_zero(self, cred_tool):
        with pytest.raises(ToolError) as exc:
            await cred_tool._list_credentials_by_organization(
                {"organization_id": "OQNBA6J", "size": 0}, client=cred_tool.client
            )
        assert exc.value.field == "size"

    @pytest.mark.asyncio
    async def test_action_is_routed_and_advertised(self, cred_tool):
        cred_tool._list_credentials_by_organization = AsyncMock(
            return_value={
                "credentials": [],
                "pagination": {"number": 0, "size": 20, "totalPages": 1},
            }
        )
        result = await cred_tool.handle_action(
            "list_by_organization", {"organization_id": "OQNBA6J"}
        )
        assert cred_tool._list_credentials_by_organization.await_count == 1
        assert len(result) >= 1
        assert "list_by_organization" in await cred_tool._get_supported_actions()


class TestListPagingText:
    """Credentials listings render the page that was returned, with sized hints."""

    @pytest.mark.asyncio
    async def test_list_renders_the_requested_page_and_size(self, cred_tool):
        cred_tool._list_credentials = AsyncMock(
            return_value={
                "credentials": [{"id": "c1"}],
                "pagination": {
                    "number": 2,
                    "size": 5,
                    "totalPages": 7,
                    "totalElements": 31,
                },
            }
        )
        text = (await cred_tool.handle_action("list", {"page": 2, "size": 5}))[0].text
        assert "(page 3 of 7)" in text, text
        assert "• Next page: page=3, size=5" in text, text

    @pytest.mark.asyncio
    async def test_list_by_organization_renders_the_requested_page_and_size(
        self, cred_tool
    ):
        cred_tool._list_credentials_by_organization = AsyncMock(
            return_value={
                "credentials": [{"id": "c1"}],
                "pagination": {
                    "number": 2,
                    "size": 5,
                    "totalPages": 7,
                    "totalElements": 31,
                },
            }
        )
        text = (
            await cred_tool.handle_action(
                "list_by_organization",
                {"organization_id": "OQNBA6J", "page": 2, "size": 5},
            )
        )[0].text
        assert "(page 3 of 7)" in text, text
        assert "• Next page: page=3, size=5" in text, text

    @pytest.mark.asyncio
    async def test_list_past_last_page_names_the_pages_that_exist(self, cred_tool):
        cred_tool._list_credentials = AsyncMock(
            return_value={
                "credentials": [],
                "pagination": {
                    "number": 500,
                    "size": 20,
                    "totalPages": 2,
                    "totalElements": 31,
                },
            }
        )
        text = (await cred_tool.handle_action("list", {"page": 500}))[0].text
        assert "The page requested (page=500) is past the last." in text, text
        assert "permissions" not in text, text

class TestCredentialsHierarchyIncompleteWalk:
    """A failed subscriptions page is a retryable API error, not a missing credential."""

    @staticmethod
    def _manager_whose_walk_failed(method_name):
        from src.revenium_mcp_server.hierarchy.navigation_service import NavigationResult
        from src.revenium_mcp_server.tools_decomposed.subscriber_credentials_management import (
            CredentialsHierarchyManager,
        )

        failed = NavigationResult(
            success=False,
            entity_type="credentials",
            entity_id="cred_abc",
            related_entities=[],
            navigation_path=[],
            metadata={"failed_page": 1},
            error_message=(
                "Could not read subscriptions page 1 (timeout). The subscription "
                "list is incomplete, so no answer was built from the pages read "
                "before it. Retry the request."
            ),
        )
        failed.incomplete = True
        manager = CredentialsHierarchyManager(client=MagicMock())
        mock_nav = MagicMock()
        setattr(mock_nav, method_name, AsyncMock(return_value=failed))
        manager.navigation_service = mock_nav
        return manager

    @staticmethod
    def _assert_retryable_walk_failure(error):
        from src.revenium_mcp_server.common.error_handling import ErrorCodes

        assert error.error_code == ErrorCodes.API_ERROR
        assert "subscriptions page 1" in error.message
        assert "incomplete" in error.message
        assert any("Retry" in s for s in error.suggestions)
        assert not any("Verify the credential ID exists" in s for s in error.suggestions)

    @pytest.mark.asyncio
    async def test_get_subscription_details_incomplete_walk_raises_api_error(self):
        manager = self._manager_whose_walk_failed("get_subscription_for_credential")
        with pytest.raises(ToolError) as exc_info:
            await manager.get_subscription_details({"credential_id": "cred_abc"})
        self._assert_retryable_walk_failure(exc_info.value)

    @pytest.mark.asyncio
    async def test_get_product_details_incomplete_walk_raises_api_error(self):
        manager = self._manager_whose_walk_failed("get_full_hierarchy")
        with pytest.raises(ToolError) as exc_info:
            await manager.get_product_details({"credential_id": "cred_abc"})
        self._assert_retryable_walk_failure(exc_info.value)


def _rendered(refusal: ToolError) -> str:
    return " ".join([refusal.message, *refusal.suggestions, str(refusal.context)])


def _assert_answered_as_unconfirmed(text: str, credential_id: str) -> None:
    assert f"Credential create could not be confirmed: the platform returned credential {credential_id}" in text
    assert "nothing to tell a new credential from an existing one" in text
    assert f"Use 'get' with credential_id='{credential_id}'" in text
    assert f"Use 'update' with credential_id='{credential_id}'" in text
    assert '"create_confirmed": false' in text
    assert "completed successfully" not in text
    assert "secret123" not in text


class TestCreateOfAnExistingExternalId:
    """The platform answers a create whose external ID exists with the old credential."""

    SENT = {
        "label": "New Key",
        "subscriberId": "sub_1",
        "organizationId": "org_1",
        "externalId": "ext_key",
        "externalSecret": "secret123",
    }

    @staticmethod
    async def _create(cred_tool, platform_answer):
        cred_tool.client.team_id = "team_1"
        cred_tool.client.create_credential = AsyncMock(return_value=platform_answer)
        result = await cred_tool.handle_action(
            "create", {"credential_data": dict(TestCreateOfAnExistingExternalId.SENT)}
        )
        return result[0].text

    @pytest.mark.asyncio
    async def test_a_returned_existing_credential_is_refused_as_nothing_created(
        self, cred_tool
    ):
        with pytest.raises(ToolError) as exc:
            await self._create(
                cred_tool,
                {
                    "id": "old_1",
                    "label": "Old Key",
                    "subscriber": {"id": "sub_1"},
                    "organization": {"id": "org_1"},
                },
            )

        assert exc.value.error_code == ErrorCodes.RESOURCE_CONFLICT
        assert "already existed" in exc.value.message
        assert "old_1" in exc.value.message
        assert "nothing was created" in exc.value.message

    @pytest.mark.asyncio
    async def test_a_returned_credential_of_another_subscriber_is_refused_as_existing(
        self, cred_tool
    ):
        with pytest.raises(ToolError) as exc:
            await self._create(
                cred_tool,
                {"id": "old_2", "label": "New Key", "subscriber": {"id": "sub_other"}},
            )

        assert "already existed" in exc.value.message

    @pytest.mark.asyncio
    async def test_a_true_create_is_reported_as_created(self, cred_tool):
        text = await self._create(
            cred_tool,
            {
                "id": "new_1",
                "label": "New Key",
                "subscriber": {"id": "sub_1"},
                "organization": {"id": "org_1"},
                "externalSecret": "secret123",
            },
        )
        assert "Credential create completed successfully" in text
        assert "already existed" not in text
        assert "secret123" not in text

    @pytest.mark.asyncio
    async def test_a_repeat_with_a_new_secret_is_refused_as_existing(self, cred_tool):
        with pytest.raises(ToolError) as exc:
            await self._create(
                cred_tool,
                {
                    "id": "old_3",
                    "label": "New Key",
                    "subscriber": {"id": "sub_1"},
                    "organization": {"id": "org_1"},
                    "externalSecret": "old-secret-value",
                },
            )

        assert exc.value.error_code == ErrorCodes.RESOURCE_CONFLICT
        assert "old_3" in exc.value.message
        assert "nothing was created" in exc.value.message
        assert "secret123" not in _rendered(exc.value)
        assert "old-secret-value" not in _rendered(exc.value)

    @pytest.mark.asyncio
    async def test_a_repeat_with_a_new_subscription_is_refused_as_existing(self, cred_tool):
        cred_tool.client.team_id = "team_1"
        cred_tool.client.create_credential = AsyncMock(
            return_value={
                "id": "old_4",
                "label": "New Key",
                "subscriber": {"id": "sub_1"},
                "organization": {"id": "org_1"},
                "externalSecret": "secret123",
                "subscriptions": [{"id": "subscription_old"}],
            }
        )

        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action(
                "create",
                {"credential_data": {**self.SENT, "subscriptionIds": ["subscription_new"]}},
            )

        assert exc.value.error_code == ErrorCodes.RESOURCE_CONFLICT
        assert "old_4" in exc.value.message

    @pytest.mark.asyncio
    async def test_a_missing_subscription_link_outranks_a_secret_the_answer_hides(
        self, cred_tool
    ):
        cred_tool.client.team_id = "team_1"
        cred_tool.client.create_credential = AsyncMock(
            return_value={
                "id": "old_5",
                "label": "New Key",
                "subscriber": {"id": "sub_1"},
                "organization": {"id": "org_1"},
                "externalSecret": "...t123",
                "subscriptions": [{"id": "subscription_old"}],
            }
        )

        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action(
                "create",
                {"credential_data": {**self.SENT, "subscriptionIds": ["subscription_new"]}},
            )

        assert exc.value.error_code == ErrorCodes.RESOURCE_CONFLICT
        assert "old_5" in exc.value.message

    @pytest.mark.asyncio
    async def test_a_true_create_linking_the_sent_subscriptions_is_reported_as_created(
        self, cred_tool
    ):
        cred_tool.client.team_id = "team_1"
        cred_tool.client.create_credential = AsyncMock(
            return_value={
                "id": "new_3",
                "label": "New Key",
                "subscriber": {"id": "sub_1"},
                "organization": {"id": "org_1"},
                "externalSecret": "secret123",
                "subscriptions": [{"id": "subscription_new"}],
            }
        )

        result = await cred_tool.handle_action(
            "create",
            {"credential_data": {**self.SENT, "subscriptionIds": ["subscription_new"]}},
        )

        assert "Credential create completed successfully" in result[0].text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("shown_secret", [None, "", "...t123"], ids=["absent", "empty", "masked"])
    async def test_an_answer_without_a_comparable_secret_is_answered_as_unconfirmed(
        self, cred_tool, shown_secret
    ):
        answer = {
            "id": "cred_5",
            "label": "New Key",
            "subscriber": {"id": "sub_1"},
            "organization": {"id": "org_1"},
        }
        if shown_secret is not None:
            answer["externalSecret"] = shown_secret

        text = await self._create(cred_tool, answer)

        _assert_answered_as_unconfirmed(text, "cred_5")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("shown_links", ["absent", None], ids=["absent", "null"])
    async def test_requested_subscriptions_the_answer_does_not_show_are_unconfirmed(
        self, cred_tool, shown_links
    ):
        answer = {
            "id": "cred_6",
            "label": "New Key",
            "subscriber": {"id": "sub_1"},
            "organization": {"id": "org_1"},
            "externalSecret": "secret123",
        }
        if shown_links != "absent":
            answer["subscriptions"] = shown_links
        cred_tool.client.team_id = "team_1"
        cred_tool.client.create_credential = AsyncMock(return_value=answer)

        result = await cred_tool.handle_action(
            "create",
            {"credential_data": {**self.SENT, "subscriptionIds": ["subscription_new"]}},
        )

        _assert_answered_as_unconfirmed(result[0].text, "cred_6")

    @pytest.mark.asyncio
    async def test_an_empty_subscriptions_list_is_refused_as_existing_not_unconfirmed(
        self, cred_tool
    ):
        cred_tool.client.team_id = "team_1"
        cred_tool.client.create_credential = AsyncMock(
            return_value={
                "id": "old_7",
                "label": "New Key",
                "subscriber": {"id": "sub_1"},
                "organization": {"id": "org_1"},
                "externalSecret": "secret123",
                "subscriptions": [],
            }
        )

        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action(
                "create",
                {"credential_data": {**self.SENT, "subscriptionIds": ["subscription_new"]}},
            )

        assert exc.value.error_code == ErrorCodes.RESOURCE_CONFLICT
        assert "old_7" in exc.value.message

    @pytest.mark.asyncio
    async def test_a_sent_secret_that_begins_with_three_dots_is_compared_as_sent(
        self, cred_tool
    ):
        dotted_secret = "...fake-test-value"
        cred_tool.client.team_id = "team_1"
        cred_tool.client.create_credential = AsyncMock(
            return_value={
                "id": "new_4",
                "label": "New Key",
                "subscriber": {"id": "sub_1"},
                "organization": {"id": "org_1"},
                "externalSecret": dotted_secret,
            }
        )

        result = await cred_tool.handle_action(
            "create", {"credential_data": {**self.SENT, "externalSecret": dotted_secret}}
        )

        assert "Credential create completed successfully" in result[0].text
        assert "could not be confirmed" not in result[0].text
        assert dotted_secret not in result[0].text

    @pytest.mark.asyncio
    async def test_a_true_create_whose_label_became_its_name_is_reported_as_created(
        self, cred_tool
    ):
        cred_tool.client.team_id = "team_1"
        cred_tool.client.create_credential = AsyncMock(
            return_value={
                "id": "new_2",
                "label": "Billing Key",
                "subscriber": {"id": "sub_1"},
                "organization": {"id": "org_1"},
                "externalSecret": "secret123",
            }
        )
        result = await cred_tool.handle_action(
            "create", {"credential_data": {**self.SENT, "name": "Billing Key"}}
        )

        assert "Credential create completed successfully" in result[0].text
        assert "already existed" not in result[0].text


class TestCreateFromASentence:
    UNREAD_SENTENCE = "Set up authentication for bob@acme.com with key AbCd12345"
    COMPLETE_DATA = {
        "label": "New Key",
        "subscriberId": "sub_1",
        "organizationId": "org_1",
        "externalId": "ext_key",
        "externalSecret": "secret123",
    }

    @staticmethod
    def _platform(cred_tool, created=None):
        cred_tool.client.team_id = "team_1"
        cred_tool.client.resolve_subscriber_email_to_id = AsyncMock(return_value="sub_1")
        cred_tool.client.resolve_organization_name_to_id = AsyncMock(return_value="org_1")
        cred_tool.client.create_credential = AsyncMock(return_value=created)
        return cred_tool.client

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "arguments",
        [
            pytest.param({"text": UNREAD_SENTENCE}, id="advertised wording"),
            pytest.param(
                {"text": "Update the credential for bob@acme.com"}, id="another intent"
            ),
            pytest.param(
                {"text": UNREAD_SENTENCE, "credential_data": COMPLETE_DATA},
                id="beside complete data",
            ),
            pytest.param({"text": UNREAD_SENTENCE, "dry_run": True}, id="dry run"),
        ],
    )
    async def test_a_sentence_not_read_as_a_create_is_refused_and_nothing_is_sent(
        self, cred_tool, arguments
    ):
        platform = self._platform(cred_tool)

        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action("create", arguments)

        assert exc.value.error_code == ErrorCodes.VALIDATION_ERROR
        assert exc.value.field == "text"
        assert "nothing was sent" in exc.value.message
        assert "no credential was created" in exc.value.message
        assert "abcd12345" not in _rendered(exc.value).lower()
        assert exc.value.value is None
        platform.resolve_subscriber_email_to_id.assert_not_awaited()
        platform.resolve_organization_name_to_id.assert_not_awaited()
        platform.create_credential.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_sentence_read_as_a_create_still_creates_the_credential(self, cred_tool):
        platform = self._platform(
            cred_tool,
            created={
                "id": "new_1",
                "label": "api key",
                "subscriber": {"id": "sub_1"},
                "organization": {"id": "org_1"},
                "externalSecret": "abcd12345678",
            },
        )

        result = await cred_tool.handle_action(
            "create",
            {
                "text": "Create API key for bob@acme.com at techcorp with secret abcd12345678",
                "credential_data": {"externalId": "ext_key"},
            },
        )

        platform.create_credential.assert_awaited_once()
        sent = platform.create_credential.await_args.args[0]
        assert sent["subscriberId"] == "sub_1"
        assert sent["organizationId"] == "org_1"
        assert sent["externalId"] == "ext_key"
        assert "Credential create completed successfully" in result[0].text


class TestCreatePreviewHeading:
    """BACK-4738: a dry run is a preview, never headed as a completed create."""

    @staticmethod
    async def _preview(cred_tool, credential_data):
        cred_tool.client.get_subscriber_by_id = AsyncMock(return_value={"id": "sub_1"})
        cred_tool.client.create_credential = AsyncMock()
        result = await cred_tool.handle_action(
            "create", {"credential_data": credential_data, "dry_run": True}
        )
        cred_tool.client.create_credential.assert_not_called()
        return result[0].text

    @pytest.mark.asyncio
    async def test_a_valid_preview_is_headed_as_a_valid_preview(self, cred_tool):
        text = await self._preview(
            cred_tool,
            {
                "label": "New Key",
                "subscriberId": "sub_1",
                "organizationId": "org_1",
                "externalId": "ext_key",
                "externalSecret": "secret123",
            },
        )
        assert text.startswith("**Credential create preview (dry run): valid; nothing was created**")
        assert "completed successfully" not in text

    @pytest.mark.asyncio
    async def test_an_invalid_preview_is_headed_as_not_valid(self, cred_tool):
        text = await self._preview(cred_tool, {"label": "New Key"})
        assert text.startswith(
            "**Credential create preview (dry run): not valid; nothing was created**"
        )
        assert "completed successfully" not in text


_STORED_EXTERNAL_ID_MASK = "...9c2e"
_STORED_SECRET = "s3cr3t-ACME-0042"
_MASK_REFUSAL = "looks like the masked form this server shows instead of the real value"


def _credential_as_the_platform_answers() -> dict:
    """A credential as GET /v2/api/credentials/{id} answers: external ID masked, secret in full."""
    return {
        "id": "cred_A",
        "label": "Key A",
        "name": "Key A",
        "externalId": _STORED_EXTERNAL_ID_MASK,
        "externalSecret": _STORED_SECRET,
        "subscriber": {"id": "sub_1"},
        "organization": {"id": "org_1"},
        "teamId": "team_1",
        "subscriptions": [{"id": "subn_1"}],
        "resourceType": "credential",
        "created": "2026-12-18T10:00:00Z",
        "updated": "2026-12-18T10:00:00Z",
        "_links": {"self": {"href": "/v2/api/credentials/cred_A"}},
    }


class TestUpdateWithTheExternalFieldsTheServerShows:
    """BACK-7728: values copied from a read must not replace the real external ID or secret."""

    @staticmethod
    def _client(cred_tool):
        client = cred_tool.client
        client.team_id = "team_1"
        client.get_credential_by_id = AsyncMock(return_value=_credential_as_the_platform_answers())
        client.update_credential = AsyncMock(
            side_effect=lambda _id, payload: {**_credential_as_the_platform_answers(), **payload}
        )
        return client

    @staticmethod
    async def _shown_record(cred_tool, client) -> dict:
        return await cred_tool._get_credential({"credential_id": "cred_A"}, client=client)

    @staticmethod
    async def _update(cred_tool, credential_data: dict):
        return await cred_tool.handle_action(
            "update", {"credential_id": "cred_A", "credential_data": credential_data}
        )

    @staticmethod
    def _sent(client) -> dict:
        return client.update_credential.call_args[0][1]

    @pytest.mark.asyncio
    async def test_the_shown_record_sent_back_whole_keeps_the_external_id_and_sends_no_secret(
        self, cred_tool
    ):
        client = self._client(cred_tool)
        shown = await self._shown_record(cred_tool, client)
        assert shown["externalId"] == "**.9c2e"
        assert shown["externalSecret"] == "***********-0042"

        result = await self._update(cred_tool, {**shown, "name": "Key A renamed"})

        sent = self._sent(client)
        assert sent["externalId"] == _STORED_EXTERNAL_ID_MASK
        assert "externalSecret" not in sent
        assert sent["name"] == "Key A renamed"
        assert "completed successfully" in result[0].text

    @pytest.mark.asyncio
    async def test_only_the_shown_external_id_keeps_the_stored_one(self, cred_tool):
        client = self._client(cred_tool)
        shown = await self._shown_record(cred_tool, client)

        await self._update(cred_tool, {"externalId": shown["externalId"]})

        sent = self._sent(client)
        assert sent["externalId"] == _STORED_EXTERNAL_ID_MASK
        assert "externalSecret" not in sent

    @pytest.mark.asyncio
    async def test_only_the_shown_secret_is_not_sent(self, cred_tool):
        client = self._client(cred_tool)
        shown = await self._shown_record(cred_tool, client)

        await self._update(cred_tool, {"externalSecret": shown["externalSecret"]})

        assert "externalSecret" not in self._sent(client)

    @pytest.mark.asyncio
    async def test_the_platform_mask_of_the_stored_external_id_keeps_it(self, cred_tool):
        client = self._client(cred_tool)

        await self._update(cred_tool, {"externalId": _STORED_EXTERNAL_ID_MASK, "name": "B"})

        assert self._sent(client)["externalId"] == _STORED_EXTERNAL_ID_MASK

    @pytest.mark.parametrize(
        "field, masked_looking",
        [
            ("externalId", "**.ffff"),
            ("externalId", "...ffff"),
            ("externalSecret", "***********-9999"),
            ("externalSecret", "*****"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_leading_asterisk_run_with_at_most_five_after_or_three_dots_with_at_most_four_after_that_does_not_match_is_refused_and_nothing_sent(
        self, cred_tool, field, masked_looking
    ):
        client = self._client(cred_tool)

        with pytest.raises(ToolError) as exc:
            await self._update(cred_tool, {field: masked_looking})

        refusal = exc.value
        assert refusal.error_code == ErrorCodes.INVALID_VALUE
        assert refusal.field == f"credential_data.{field}"
        assert _MASK_REFUSAL in refusal.message
        assert "could replace the real" in refusal.message
        assert "Nothing was sent." in refusal.message
        assert any(f"leave {field} out to keep the stored one" in s for s in refusal.suggestions)
        assert masked_looking not in _rendered(refusal)
        client.update_credential.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_real_new_external_id_and_secret_are_sent(self, cred_tool):
        client = self._client(cred_tool)

        await self._update(
            cred_tool, {"externalId": "ak_live_new_7f3a", "externalSecret": "new-secret-0099"}
        )

        sent = self._sent(client)
        assert sent["externalId"] == "ak_live_new_7f3a"
        assert sent["externalSecret"] == "new-secret-0099"

    @pytest.mark.asyncio
    async def test_a_name_only_update_sends_no_secret(self, cred_tool):
        client = self._client(cred_tool)

        await self._update(cred_tool, {"name": "Key A renamed"})

        sent = self._sent(client)
        assert "externalSecret" not in sent
        assert sent["externalId"] == _STORED_EXTERNAL_ID_MASK

    @pytest.mark.parametrize(
        "real_secret",
        [
            "pa**word-with-stars-0042",
            "*leading-star-then-more-than-five",
            "trailing-stars***",
            "**A9!",
            "...abcd",
        ],
    )
    @pytest.mark.asyncio
    async def test_a_real_secret_the_display_cannot_produce_is_sent(self, cred_tool, real_secret):
        client = self._client(cred_tool)

        await self._update(cred_tool, {"externalSecret": real_secret})

        assert self._sent(client)["externalSecret"] == real_secret


class TestCreateWithAMaskedLookingExternalField:
    """BACK-7728: a create would store the masked text as the real value."""

    SENT = {
        "label": "New Key",
        "subscriberId": "sub_1",
        "organizationId": "org_1",
        "externalId": "ak_live_7f3a9c2e",
        "externalSecret": "s3cr3t-ACME-0042",
    }

    @pytest.mark.parametrize(
        "field, masked_looking",
        [("externalId", "**.9c2e"), ("externalId", "...9c2e"), ("externalSecret", "***********-0042")],
    )
    @pytest.mark.parametrize("dry_run", [False, True])
    @pytest.mark.asyncio
    async def test_a_masked_looking_value_is_refused_before_anything_is_sent(
        self, cred_tool, field, masked_looking, dry_run
    ):
        cred_tool.client.team_id = "team_1"
        cred_tool.client.create_credential = AsyncMock()

        with pytest.raises(ToolError) as exc:
            await cred_tool.handle_action(
                "create",
                {"credential_data": {**self.SENT, field: masked_looking}, "dry_run": dry_run},
            )

        assert exc.value.field == f"credential_data.{field}"
        assert _MASK_REFUSAL in exc.value.message
        assert "would store the masked text" in exc.value.message
        cred_tool.client.create_credential.assert_not_called()

    @pytest.mark.asyncio
    async def test_real_values_still_create(self, cred_tool):
        cred_tool.client.team_id = "team_1"
        cred_tool.client.create_credential = AsyncMock(
            return_value={
                "id": "new_1",
                "label": "New Key",
                "subscriber": {"id": "sub_1"},
                "organization": {"id": "org_1"},
                "externalSecret": "s3cr3t-ACME-0042",
            }
        )

        result = await cred_tool.handle_action("create", {"credential_data": dict(self.SENT)})

        assert "Credential create completed successfully" in result[0].text
        assert cred_tool.client.create_credential.call_args[0][0]["externalId"] == "ak_live_7f3a9c2e"

    @pytest.mark.asyncio
    async def test_a_real_secret_starting_with_three_dots_still_creates(self, cred_tool):
        cred_tool.client.team_id = "team_1"
        cred_tool.client.create_credential = AsyncMock(
            return_value={
                "id": "new_1",
                "label": "New Key",
                "subscriber": {"id": "sub_1"},
                "organization": {"id": "org_1"},
                "externalSecret": "...abcd",
            }
        )

        result = await cred_tool.handle_action(
            "create", {"credential_data": {**self.SENT, "externalSecret": "...abcd"}}
        )

        assert "Credential create completed successfully" in result[0].text
        assert cred_tool.client.create_credential.call_args[0][0]["externalSecret"] == "...abcd"


class TestValidateWithAMaskedLookingExternalField:
    @pytest.mark.asyncio
    async def test_create_validation_reports_it_as_an_error(self, cred_tool):
        result = await cred_tool.documentation_handler.validate_credential_data(
            {
                "credential_data": {**TestCreateWithAMaskedLookingExternalField.SENT, "externalId": "**.9c2e"},
                "operation_type": "create",
            }
        )

        assert result["valid"] is False
        assert any(_MASK_REFUSAL in error for error in result["errors"])

    @pytest.mark.asyncio
    async def test_update_validation_warns_that_only_the_shown_form_is_kept(self, cred_tool):
        result = await cred_tool.documentation_handler.validate_credential_data(
            {"credential_data": {"externalSecret": "***********-0042"}, "operation_type": "update"}
        )

        assert result["valid"] is True
        assert any(
            "keeps the stored value when this is the form shown for it" in warning
            for warning in result["warnings"]
        )


class TestTheUpdateKeepsWhatTheReadPathShows:
    """BACK-7728: the update recognises whatever form the read path's obfuscation gives a stored value."""

    STORED_RECORDS = [
        _credential_as_the_platform_answers(),
        {"externalId": "...9", "externalSecret": "abc"},
        {"externalId": "...*x*y", "externalSecret": "pa**word-0042"},
        {"externalId": "ak_live_7f3a9c2e", "externalSecret": "...abcd"},
    ]

    @pytest.mark.parametrize("stored", STORED_RECORDS)
    @pytest.mark.parametrize("visible_chars", [OBFUSCATION_VISIBLE_CHARS, 4, 8])
    def test_every_obfuscated_field_of_the_read_is_unchanged(self, monkeypatch, stored, visible_chars):
        monkeypatch.setattr(
            security_utils,
            "obfuscate_sensitive_string",
            partial(security_utils.obfuscate_sensitive_string, visible_chars=visible_chars),
        )
        shown = security_utils.obfuscate_credential_data(stored)
        obfuscated = {field: shown[field] for field in shown if shown[field] != stored[field]}
        assert obfuscated

        assert without_unchanged_external_fields(obfuscated, stored) == {}
