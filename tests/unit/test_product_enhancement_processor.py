"""Unit tests for ProductEnhancementProcessor and ProductValidator.get_examples.

Covers:
- ProductEnhancementProcessor._handle_ambiguous_pricing (clarification response)
- ProductEnhancementProcessor._handle_single_value_pricing (setup mention vs plain)
- ProductEnhancementProcessor._handle_no_values_detected (no amounts)
- ProductValidator.get_examples (template examples, create_with_subscription cases)
"""

import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.revenium_mcp_server.tools_decomposed.product_management import (
    ProductEnhancementProcessor,
    ProductValidator,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_client(**overrides):
    client = MagicMock()
    client.team_id = "team_test"
    client.get_sources = AsyncMock(return_value={})
    client._extract_embedded_data = MagicMock(return_value=[])
    client.create_product = AsyncMock(return_value={"id": "p_new", "name": "Created"})
    for k, v in overrides.items():
        setattr(client, k, v)
    return client


def _make_processor(client=None, has_nlp=True):
    """Build a ProductEnhancementProcessor with mocked internals."""
    if client is None:
        client = _make_client()
    proc = object.__new__(ProductEnhancementProcessor)
    proc.client = client
    proc.ucm_helper = None
    if has_nlp:
        proc.template_library = MagicMock()
        proc.error_handler = MagicMock()
        proc.clarification_engine = MagicMock()
    else:
        proc.template_library = None
        proc.error_handler = None
        proc.clarification_engine = None
    return proc


def _detected_value(amount):
    """Create a simple namespace that mimics a detected pricing value."""
    return SimpleNamespace(amount=amount)


# ===========================================================================
# ProductValidator.get_examples
# ===========================================================================


class TestProductValidatorGetExamples:
    """Tests for ProductValidator.get_examples."""

    def _make_validator(self):
        v = object.__new__(ProductValidator)
        return v

    @patch(
        "src.revenium_mcp_server.product_validation_engine.ProductValidationEngine"
    )
    def test_get_examples_default_returns_three_templates(self, mock_engine_cls):
        mock_engine_cls.get_working_example.return_value = {"name": "example"}
        v = self._make_validator()
        result = v.get_examples()
        assert "basic_tier_example" in result
        assert "flat_fee_example" in result
        assert "hybrid_pricing_example" in result

    @patch(
        "src.revenium_mcp_server.product_validation_engine.ProductValidationEngine"
    )
    def test_get_examples_basic_tier_uses_working_example(self, mock_engine_cls):
        working = {"name": "Working Example", "plan": {"type": "SUBSCRIPTION"}}
        mock_engine_cls.get_working_example.return_value = working
        v = self._make_validator()
        result = v.get_examples()
        assert result["basic_tier_example"]["template"]["product_data"] == working

    @patch(
        "src.revenium_mcp_server.product_validation_engine.ProductValidationEngine"
    )
    def test_get_examples_flat_fee_has_correct_structure(self, mock_engine_cls):
        mock_engine_cls.get_working_example.return_value = {}
        v = self._make_validator()
        result = v.get_examples()
        flat = result["flat_fee_example"]
        assert flat["type"] == "flat_pricing"
        assert flat["copy_paste_ready"] is True
        plan = flat["template"]["product_data"]["plan"]
        assert plan["charge"] == 79.99
        assert plan["tiers"] == []

    @patch(
        "src.revenium_mcp_server.product_validation_engine.ProductValidationEngine"
    )
    def test_get_examples_hybrid_has_a_setup_fee_and_a_per_unit_tier(self, mock_engine_cls):
        mock_engine_cls.get_working_example.return_value = {}
        v = self._make_validator()
        result = v.get_examples()
        plan = result["hybrid_pricing_example"]["template"]["product_data"]["plan"]
        (tier,) = plan["tiers"]
        assert tier["unit_amount"] == "0.01"
        assert "flat_amount" not in tier
        assert plan["setupFees"] == [{"name": "Setup Fee", "type": "SUBSCRIPTION", "flatAmount": 199}]

    @patch(
        "src.revenium_mcp_server.product_validation_engine.ProductValidationEngine"
    )
    def test_get_examples_create_with_subscription_type(self, mock_engine_cls):
        mock_engine_cls.get_working_example.return_value = {}
        v = self._make_validator()
        result = v.get_examples(example_type="create_with_subscription")
        assert "coordinated_workflow_example" in result
        assert "troubleshooting_example" in result

    @patch(
        "src.revenium_mcp_server.product_validation_engine.ProductValidationEngine"
    )
    def test_get_examples_subscription_has_prerequisites(self, mock_engine_cls):
        mock_engine_cls.get_working_example.return_value = {}
        v = self._make_validator()
        result = v.get_examples(example_type="create_with_subscription")
        workflow = result["coordinated_workflow_example"]
        assert "prerequisites" in workflow
        assert "step_1" in workflow["prerequisites"]
        assert workflow["prerequisites"]["step_1"]["required"] is True

    @patch(
        "src.revenium_mcp_server.product_validation_engine.ProductValidationEngine"
    )
    def test_get_examples_subscription_template_has_plan(self, mock_engine_cls):
        mock_engine_cls.get_working_example.return_value = {}
        v = self._make_validator()
        result = v.get_examples(example_type="create_with_subscription")
        template = result["coordinated_workflow_example"]["template"]
        assert template["action"] == "create_with_subscription"
        assert "plan" in template["product_data"]

    @patch(
        "src.revenium_mcp_server.product_validation_engine.ProductValidationEngine"
    )
    def test_get_examples_subscription_has_troubleshooting_errors(self, mock_engine_cls):
        mock_engine_cls.get_working_example.return_value = {}
        v = self._make_validator()
        result = v.get_examples(example_type="create_with_subscription")
        errors = result["troubleshooting_example"]["common_errors"]
        assert "no_sources_available" in errors
        assert "list_is_empty" in errors
        assert "validation_failed" in errors

    @patch(
        "src.revenium_mcp_server.product_validation_engine.ProductValidationEngine"
    )
    def test_get_examples_subscription_automatic_enhancements(self, mock_engine_cls):
        mock_engine_cls.get_working_example.return_value = {}
        v = self._make_validator()
        result = v.get_examples(example_type="create_with_subscription")
        enhancements = result["coordinated_workflow_example"]["automatic_enhancements"]
        assert "sources" in enhancements
        assert "metering" in enhancements

    @patch(
        "src.revenium_mcp_server.product_validation_engine.ProductValidationEngine"
    )
    def test_get_examples_unknown_type_returns_default(self, mock_engine_cls):
        mock_engine_cls.get_working_example.return_value = {"name": "ex"}
        v = self._make_validator()
        result = v.get_examples(example_type="unknown_type")
        # Unknown types fall through to default branch
        assert "basic_tier_example" in result


# ===========================================================================
# _handle_ambiguous_pricing
# ===========================================================================


class TestHandleAmbiguousPricing:
    """Tests for ProductEnhancementProcessor._handle_ambiguous_pricing."""

    @pytest.mark.asyncio
    async def test_returns_clarification_with_amounts(self):
        proc = _make_processor()
        values = [_detected_value(500), _detected_value(99)]
        result = await proc._handle_ambiguous_pricing("service with $500 and $99", values, {})
        assert "clarification" in result
        assert "$500" in result["analysis"]["detected_amounts"]
        assert "$99" in result["analysis"]["detected_amounts"]

    @pytest.mark.asyncio
    async def test_total_values_count(self):
        proc = _make_processor()
        values = [_detected_value(100), _detected_value(200), _detected_value(300)]
        result = await proc._handle_ambiguous_pricing("text", values, {})
        assert result["analysis"]["total_values"] == 3

    @pytest.mark.asyncio
    async def test_original_input_preserved(self):
        proc = _make_processor()
        text = "my special pricing text"
        result = await proc._handle_ambiguous_pricing(text, [_detected_value(10)], {})
        assert result["analysis"]["original_input"] == text

    @pytest.mark.asyncio
    async def test_guidance_has_required_clarification(self):
        proc = _make_processor()
        result = await proc._handle_ambiguous_pricing("text", [_detected_value(50)], {})
        assert len(result["guidance"]["required_clarification"]) == 3

    @pytest.mark.asyncio
    async def test_setup_fee_options_present(self):
        proc = _make_processor()
        result = await proc._handle_ambiguous_pricing("text", [_detected_value(50)], {})
        assert "per_subscription" in result["setup_fee_options"]
        assert "per_customer" in result["setup_fee_options"]

    @pytest.mark.asyncio
    async def test_per_subscription_has_api_format(self):
        proc = _make_processor()
        result = await proc._handle_ambiguous_pricing("text", [_detected_value(50)], {})
        api_format = result["setup_fee_options"]["per_subscription"]["api_format"]
        assert api_format["type"] == "SUBSCRIPTION"

    @pytest.mark.asyncio
    async def test_per_customer_has_api_format(self):
        proc = _make_processor()
        result = await proc._handle_ambiguous_pricing("text", [_detected_value(50)], {})
        api_format = result["setup_fee_options"]["per_customer"]["api_format"]
        assert api_format["type"] == "ORGANIZATION"

    @pytest.mark.asyncio
    async def test_ucm_capabilities_ignored(self):
        proc = _make_processor()
        proc.ucm_helper = MagicMock()
        # ucm_capabilities param is suppressed; should still work
        result = await proc._handle_ambiguous_pricing("t", [_detected_value(1)], {"foo": "bar"})
        assert result["ucm_status"] == "UCM Integration: Active"

    @pytest.mark.asyncio
    async def test_next_steps_populated(self):
        proc = _make_processor()
        result = await proc._handle_ambiguous_pricing("text", [_detected_value(50)], {})
        assert len(result["next_steps"]) >= 3

    @pytest.mark.asyncio
    async def test_guidance_examples_present(self):
        proc = _make_processor()
        result = await proc._handle_ambiguous_pricing("text", [_detected_value(50)], {})
        assert len(result["guidance"]["examples"]) == 4


# ===========================================================================
# _handle_single_value_pricing
# ===========================================================================


class TestHandleSingleValuePricing:
    """Tests for ProductEnhancementProcessor._handle_single_value_pricing."""

    @pytest.mark.asyncio
    async def test_setup_mentioned_returns_clarification(self):
        proc = _make_processor()
        val = _detected_value(100)
        result = await proc._handle_single_value_pricing("setup fee of $100", val, {})
        assert "Setup fee mentioned" in result["clarification"]
        assert result["analysis"]["setup_fee_mentioned"] is True

    @pytest.mark.asyncio
    async def test_initial_keyword_triggers_setup_path(self):
        proc = _make_processor()
        val = _detected_value(200)
        result = await proc._handle_single_value_pricing("initial payment of $200", val, {})
        assert result["analysis"]["setup_fee_mentioned"] is True

    @pytest.mark.asyncio
    async def test_onboarding_keyword_triggers_setup_path(self):
        proc = _make_processor()
        val = _detected_value(50)
        result = await proc._handle_single_value_pricing("onboarding cost $50", val, {})
        assert result["analysis"]["setup_fee_mentioned"] is True

    @pytest.mark.asyncio
    async def test_activation_keyword_triggers_setup_path(self):
        proc = _make_processor()
        val = _detected_value(75)
        result = await proc._handle_single_value_pricing("activation fee $75", val, {})
        assert result["analysis"]["setup_fee_mentioned"] is True

    @pytest.mark.asyncio
    async def test_implementation_keyword_triggers_setup_path(self):
        proc = _make_processor()
        val = _detected_value(300)
        result = await proc._handle_single_value_pricing("implementation cost $300", val, {})
        assert result["analysis"]["setup_fee_mentioned"] is True

    @pytest.mark.asyncio
    async def test_one_time_keyword_triggers_setup_path(self):
        proc = _make_processor()
        val = _detected_value(150)
        result = await proc._handle_single_value_pricing("one-time charge $150", val, {})
        assert result["analysis"]["setup_fee_mentioned"] is True

    @pytest.mark.asyncio
    async def test_no_setup_returns_subscription_interpretation(self):
        proc = _make_processor()
        val = _detected_value(29)
        result = await proc._handle_single_value_pricing("monthly plan for $29", val, {})
        assert result["clarification"] == "Single subscription fee detected"
        assert result["analysis"]["interpretation"] == "Recurring subscription fee"

    @pytest.mark.asyncio
    async def test_no_setup_detected_amount_formatted(self):
        proc = _make_processor()
        val = _detected_value(99)
        result = await proc._handle_single_value_pricing("service for $99", val, {})
        assert result["analysis"]["detected_amount"] == "$99"

    @pytest.mark.asyncio
    async def test_setup_path_has_setup_fee_options(self):
        proc = _make_processor()
        val = _detected_value(100)
        result = await proc._handle_single_value_pricing("setup fee $100", val, {})
        assert "per_subscription" in result["setup_fee_options"]
        assert "per_customer" in result["setup_fee_options"]

    @pytest.mark.asyncio
    async def test_setup_path_has_setup_fee_format(self):
        proc = _make_processor()
        val = _detected_value(100)
        result = await proc._handle_single_value_pricing("setup cost $100", val, {})
        assert "new_structure" in result["setup_fee_format"]
        assert "migration_note" in result["setup_fee_format"]

    @pytest.mark.asyncio
    async def test_no_setup_confirmation_needed(self):
        proc = _make_processor()
        val = _detected_value(50)
        result = await proc._handle_single_value_pricing("just $50", val, {})
        assert "confirmation_needed" in result

    @pytest.mark.asyncio
    async def test_ucm_capabilities_suppressed(self):
        proc = _make_processor()
        val = _detected_value(10)
        # Should not raise even with non-empty ucm_capabilities
        result = await proc._handle_single_value_pricing("$10 plan", val, {"key": "val"})
        assert isinstance(result, dict)
        assert "confirmation_needed" in result or "price" in result or "value" in result


# ===========================================================================
# _handle_no_values_detected
# ===========================================================================


class TestHandleNoValuesDetected:
    """Tests for ProductEnhancementProcessor._handle_no_values_detected."""

    @pytest.mark.asyncio
    async def test_returns_no_values_clarification(self):
        proc = _make_processor()
        result = await proc._handle_no_values_detected("some text", {})
        assert result["clarification"] == "No pricing values detected"

    @pytest.mark.asyncio
    async def test_original_input_in_analysis(self):
        proc = _make_processor()
        result = await proc._handle_no_values_detected("input text here", {})
        assert result["analysis"]["original_input"] == "input text here"

    @pytest.mark.asyncio
    async def test_detected_amounts_empty(self):
        proc = _make_processor()
        result = await proc._handle_no_values_detected("text", {})
        assert result["analysis"]["detected_amounts"] == []

    @pytest.mark.asyncio
    async def test_guidance_has_examples(self):
        proc = _make_processor()
        result = await proc._handle_no_values_detected("text", {})
        assert len(result["guidance"]["examples"]) == 3

    @pytest.mark.asyncio
    async def test_supported_currencies_from_capabilities(self):
        proc = _make_processor()
        caps = {"currencies": ["USD", "EUR"], "billing_periods": ["MONTH"]}
        result = await proc._handle_no_values_detected("text", caps)
        assert result["supported_currencies"] == ["USD", "EUR"]
        assert result["supported_billing_periods"] == ["MONTH"]

    @pytest.mark.asyncio
    async def test_empty_capabilities_gives_empty_lists(self):
        proc = _make_processor()
        result = await proc._handle_no_values_detected("text", {})
        assert result["supported_currencies"] == []
        assert result["supported_billing_periods"] == []

    @pytest.mark.asyncio
    async def test_next_steps_populated(self):
        proc = _make_processor()
        result = await proc._handle_no_values_detected("text", {})
        assert len(result["next_steps"]) == 4

    @pytest.mark.asyncio
    async def test_required_information_in_guidance(self):
        proc = _make_processor()
        result = await proc._handle_no_values_detected("text", {})
        assert len(result["guidance"]["required_information"]) == 2
