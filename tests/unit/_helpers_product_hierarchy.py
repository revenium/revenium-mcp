"""A mock product client, a `ProductHierarchyManager` over it, and valid create payloads."""

from unittest.mock import AsyncMock, MagicMock, patch

from src.revenium_mcp_server.tools_decomposed.product_management import ProductHierarchyManager

GET_CONFIG = "src.revenium_mcp_server.tools_decomposed.product_management.get_config_value"


def product_client():
    client = MagicMock()
    client.team_id = "team_test"
    client.get_sources = AsyncMock(return_value={})
    client.get_metering_element_definitions = AsyncMock(return_value={})
    client.get_organizations = AsyncMock(return_value={})
    client.get_organization_by_id = AsyncMock(return_value={"id": "org_1"})
    client._extract_embedded_data = MagicMock(return_value=[])
    client.create_product = AsyncMock(return_value={"id": "p_new", "name": "New"})
    client.create_subscription = AsyncMock(
        return_value={"id": "sub_new", "name": "Sub", "organizationId": "org_1"}
    )
    return client


def make_hierarchy_manager(client):
    with patch(
        "src.revenium_mcp_server.tools_decomposed.product_management.get_hierarchy_navigation_service"
    ), patch(
        "src.revenium_mcp_server.tools_decomposed.product_management.get_entity_lookup_service"
    ), patch(
        "src.revenium_mcp_server.tools_decomposed.product_management.get_cross_tier_validator"
    ):
        mgr = ProductHierarchyManager(client)
    mgr.validator.validate_hierarchy_operation = AsyncMock(
        return_value=MagicMock(valid=True, issues=[])
    )
    return mgr


def valid_product_data():
    return {
        "name": "AI Analytics Platform",
        "version": "1.0.0",
        "plan": {"type": "SUBSCRIPTION", "name": "Basic Plan", "currency": "USD"},
    }


def valid_subscription_data():
    return {
        "name": "Customer Subscription",
        "clientEmailAddress": "customer@company.com",
        "organizationId": "org_1",
    }
