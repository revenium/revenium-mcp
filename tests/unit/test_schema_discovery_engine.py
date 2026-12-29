"""Tests for schema_discovery.py: subscription and customer lookups."""

from src.revenium_mcp_server.schema_discovery import CustomerSchemaDiscovery


class TestGetExamples:
    def test_subscription_examples_filter_on_their_template_name(self):
        from src.revenium_mcp_server.schema_discovery import SubscriptionSchemaDiscovery

        result = SubscriptionSchemaDiscovery().get_subscription_examples("annual_billing")

        assert [ex["name"] for ex in result["examples"]] == ["Annual Subscription"]

    def test_subscription_template_names_match_the_advertised_names(self):
        from src.revenium_mcp_server.schema_discovery import (
            SUBSCRIPTION_EXAMPLE_TYPES,
            SubscriptionSchemaDiscovery,
        )

        templates = SubscriptionSchemaDiscovery().get_subscription_examples()["examples"]

        assert tuple(ex["example_type"] for ex in templates) == SUBSCRIPTION_EXAMPLE_TYPES


class TestCustomerLookups:
    def test_examples_narrow_to_the_template_type_asked_for(self):
        examples = CustomerSchemaDiscovery().get_customer_examples("user_admin")["examples"]

        assert [example["type"] for example in examples] == ["user_admin"]

    def test_an_unknown_resource_type_is_answered_with_the_types_there_are(self):
        discovery = CustomerSchemaDiscovery()

        for lookup in (discovery.get_capabilities, discovery.get_examples):
            answer = lookup("unknown_type")

            assert "unknown_type" in answer["error"]
            assert answer["available_types"] == ["customers"]
