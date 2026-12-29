"""A recurring price is the plan's charge, never a tier's flat amount.

BACK-7821: the platform bills a recurring fee only from plan.charge, so
create_simple(monthly_price=...) and the flat-fee examples, which put the price
in a tier's flat amount, created products that showed a monthly price and
invoiced nothing.
"""

import copy
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.revenium_mcp_server.api_field_mapper import APIFieldMapper
from src.revenium_mcp_server.config_store import ConfigurationStore
from src.revenium_mcp_server.product_templates import ProductTemplateLibrary
from src.revenium_mcp_server.product_validation_engine import (
    ProductValidationEngine,
    charges_a_recurring_fee,
)
from src.revenium_mcp_server.tools_decomposed import product_management
from src.revenium_mcp_server.tools_decomposed.product_management import (
    ProductManagement,
    ProductValidator,
    _tier_fee_notes,
)
from tests.unit._helpers_registered_closures import call_through_the_boundary
from tests.unit.test_partial_update_caller_wins import RecordingClient
from tests.unit.test_product_description_sets_no_price import (
    _call,
    _call_text_at,
    _create,
    _is_template,
    _keyword_arguments,
    _sent_product,
)
from tests.unit.test_workflow_templates import _filled_arguments

_TIER_NOTE = (
    "The plan has no positive charge, so the platform bills no recurring fee for it: a flat "
    "amount in plan.tiers is not billed as one. A recurring price goes in plan.charge."
)

_PRODUCT_AROUND_A_PLAN = {
    "name": "Example product",
    "description": "Example product",
    "version": "1.0.0",
    "paymentSource": "INVOICE_ONLY_NO_PAYMENT",
}


@pytest.fixture(autouse=True)
def _no_configuration_discovery(monkeypatch):
    monkeypatch.setattr(ConfigurationStore, "_discovered_value", lambda self, *args: None)


def _hybrid_saas_with_the_callers_ids():
    template = copy.deepcopy(_template("hybrid_saas"))
    template["sourceIds"] = ["src_1"]
    template["plan"]["rating_aggregations"][0]["elementDefinitionId"] = "elem_1"
    return template


def _help_create_with_subscription_product():
    source = Path(product_management.__file__).read_text()
    calls = [
        _call_text_at(source, start)
        for start in range(len(source))
        if source.startswith("create_with_subscription(\n", start)
    ]
    (call,) = [call for call in calls if not _is_template(call)]
    return _keyword_arguments(call)["product_data"]


def _template(name):
    return ProductTemplateLibrary().get_template(name)["template"]


def _deprecated_type_example(plan_type):
    return ProductValidationEngine.DEPRECATED_VALUES["plan.type"][plan_type]["working_example"]


def _workflow_product():
    return _filled_arguments(
        "product_setup",
        2,
        {"product_name": "AI API Service", "pricing_model": "subscription", "monthly_price": 49},
    )["product_data"]


_RECURRING_PRICE_EXAMPLES = {
    "get_examples flat_fee_example": (
        lambda: ProductValidator().get_examples()["flat_fee_example"]["template"]["product_data"],
        {},
        79.99,
    ),
    "get_examples create_with_subscription": (
        lambda: ProductValidator().get_examples("create_with_subscription")[
            "coordinated_workflow_example"
        ]["template"]["product_data"],
        {},
        29.99,
    ),
    "products help create_with_subscription": (_help_create_with_subscription_product, {}, 29.99),
    "get_templates monthly_saas": (lambda: _template("monthly_saas"), {}, 29.99),
    "get_templates hybrid_saas": (_hybrid_saas_with_the_callers_ids, {}, 49.99),
    "template library monthly_subscription_example": (
        lambda: ProductTemplateLibrary().get_example("monthly_subscription_example").data,
        {},
        79.99,
    ),
    "deprecated CHARGE working example": (
        lambda: _deprecated_type_example("CHARGE"),
        _PRODUCT_AROUND_A_PLAN,
        29.99,
    ),
    "product_setup workflow create": (_workflow_product, {}, 49),
}


def _products_carrying_a_plan(offered):
    if isinstance(offered, dict):
        if isinstance(offered.get("plan"), dict):
            yield offered
        for value in offered.values():
            yield from _products_carrying_a_plan(value)
    elif isinstance(offered, list):
        for item in offered:
            yield from _products_carrying_a_plan(item)


def _everything_the_server_offers():
    library = ProductTemplateLibrary()
    validator = ProductValidator()
    return [
        library.get_all_templates(),
        [example.data for example in library.examples],
        validator.get_examples(),
        validator.get_examples("create_with_subscription"),
    ]


def _flat_amounts(plan):
    return [
        APIFieldMapper.map_tier_fields(tier).get("flatAmount")
        for tier in plan.get("tiers") or []
    ]


class TestEveryRecurringPriceExample:
    @pytest.mark.parametrize(
        ("build", "caller_adds", "price"),
        _RECURRING_PRICE_EXAMPLES.values(),
        ids=_RECURRING_PRICE_EXAMPLES.keys(),
    )
    @pytest.mark.asyncio
    async def test_creates_a_product_whose_charge_is_the_price(self, build, caller_adds, price):
        product_data = {**caller_adds, **copy.deepcopy(build())}

        sent = await _sent_product({"product_data": product_data})
        is_error, text, _ = await _create({"product_data": product_data})

        plan = APIFieldMapper.map_product_fields(sent)["plan"]
        assert plan["charge"] == price
        assert charges_a_recurring_fee(plan), plan
        assert not any(_flat_amounts(plan)), plan
        assert not is_error, text
        assert f"Billed price: ${price} per month, the plan's recurring charge." in text, text

    def test_no_offered_example_prices_a_plan_with_a_tier_flat_amount_and_no_charge(self):
        products = list(_products_carrying_a_plan(_everything_the_server_offers()))
        library = ProductTemplateLibrary()

        assert len(products) >= len(library.get_all_templates()) + len(library.examples)
        assert [product for product in products if _tier_fee_notes(product)] == []

    def test_the_hybrid_example_bills_its_setup_fee_as_a_setup_fee(self):
        plan = ProductValidator().get_examples()["hybrid_pricing_example"]["template"]["product_data"]["plan"]

        assert plan["setupFees"] == [{"name": "Setup Fee", "type": "SUBSCRIPTION", "flatAmount": 199}]
        assert not any(_flat_amounts(plan)), plan

    @pytest.mark.asyncio
    async def test_no_product_help_tells_the_caller_to_put_a_price_in_a_tier_flat_amount(self):
        is_error, capabilities, _ = await _call({"action": "get_capabilities"})
        is_error_examples, examples, _ = await _call({"action": "get_examples"})
        templates = repr(ProductTemplateLibrary().get_all_templates())

        assert not is_error and not is_error_examples
        for text in (capabilities, examples, templates):
            assert '"flat_amount": "' not in text and "'flat_amount': '" not in text, text
            assert "price in 'flat_amount'" not in text, text


class TestCreateSimple:
    @pytest.mark.asyncio
    async def test_sends_the_monthly_price_as_the_charge_and_answers_the_billed_price(self):
        is_error, text, client = await _call({"action": "create_simple", "name": "X", "monthly_price": 49})

        assert not is_error, text
        plan = client.create_product.await_args[0][0]["plan"]
        assert plan["charge"] == 49
        assert plan["period"] == "MONTH" and plan["periodCount"] == 1
        assert plan["tiers"] == []
        assert "Billed price: $49 per month, the plan's recurring charge." in text, text
        assert "at least one source" in text, text

    @pytest.mark.parametrize("monthly_price", [29.999, 1e13])
    @pytest.mark.asyncio
    async def test_refuses_a_monthly_price_the_charge_refuses_before_anything_is_sent(self, monthly_price):
        is_error, text, client = await _call(
            {"action": "create_simple", "name": "X", "monthly_price": monthly_price}
        )

        assert is_error, text
        assert "plan.charge must be a JSON number from 0 to 1,000,000,000,000" in text, text
        assert "create_simple sends monthly_price as plan.charge" in text, text
        client.create_product.assert_not_awaited()

    @pytest.mark.parametrize("price", [{"monthly_price": 0}, {}], ids=["zero", "omitted"])
    @pytest.mark.asyncio
    async def test_a_free_product_sends_no_charge_and_the_free_tier_a_name_only_create_sends(self, price):
        is_error, text, client = await _call({"action": "create_simple", "name": "X", **price})
        name_only = await _sent_product({"name": "X"})

        assert not is_error, text
        plan = client.create_product.await_args[0][0]["plan"]
        assert "charge" not in plan
        assert plan["tiers"] == name_only["plan"]["tiers"]
        assert "Billed price" not in text and _TIER_NOTE not in text, text


def _flat_tier_plan(**changes):
    return {
        "type": "SUBSCRIPTION",
        "name": "Pro Plan",
        "currency": "USD",
        "period": "MONTH",
        "tiers": [{"name": "Pro", "up_to": None, "unit_amount": "0", "flat_amount": "79.99"}],
        **changes,
    }


def _product(**plan_changes):
    return {
        "name": "Tier probe",
        "description": "d",
        "version": "1.0.0",
        "paymentSource": "INVOICE_ONLY_NO_PAYMENT",
        "plan": _flat_tier_plan(**plan_changes),
    }


_PRICED_OR_UNPRICED = {
    "charge": {"charge": 79.99},
    "per_unit_tier": {"tiers": [{"name": "Per call", "up_to": None, "unit_amount": "0.01"}]},
    "zero_flat_amount": {"tiers": [{"name": "Free", "up_to": None, "unit_amount": "0", "flat_amount": "0.00"}]},
    "aggregation_tier_flat_amount": {
        "tiers": [],
        "ratingAggregations": [
            {
                "name": "Usage",
                "elementDefinitionId": "elem_1",
                "aggregationType": "SUM",
                "tiers": [{"name": "Block", "up_to": None, "unit_amount": "0", "flat_amount": "50"}],
            }
        ],
    },
}


class _StoringClient(RecordingClient):
    async def _put(self, resource_id, body):
        self._stored = {**self._stored, **body}
        return await super()._put(resource_id, body)

    @staticmethod
    def prepare_product_update_body(body):
        return APIFieldMapper.map_product_fields(body)


async def _update(stored, product_data, dry_run):
    client = _StoringClient(stored)
    with patch.object(ProductManagement, "get_client", AsyncMock(return_value=client)):
        is_error, text, _ = await call_through_the_boundary(
            "_register_manage_products",
            "manage_products",
            {"action": "update", "product_id": stored["id"], "product_data": product_data, "dry_run": dry_run},
            execute=True,
        )
    return is_error, text


def _stored_product(**plan_changes):
    return {"id": "prod_1", **APIFieldMapper.map_product_fields(_product(**plan_changes))}


class TestTheTierNote:
    @pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "create"])
    @pytest.mark.asyncio
    async def test_a_create_whose_tier_carries_a_flat_amount_and_no_charge_says_it_bills_no_fee(self, dry_run):
        is_error, text, _ = await _create({"product_data": _product(), "dry_run": dry_run})

        assert not is_error, text
        assert _TIER_NOTE in text, text
        assert text.count(_TIER_NOTE) == 1, text

    @pytest.mark.asyncio
    async def test_validate_says_it(self):
        is_error, text, _ = await _call({"action": "validate", "product_data": _product()})

        assert not is_error, text
        assert _TIER_NOTE in text, text

    @pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "update"])
    @pytest.mark.asyncio
    async def test_an_update_says_it(self, dry_run):
        is_error, text = await _update(_stored_product(), {"plan": {"name": "Pro Plan 2"}}, dry_run)

        assert not is_error, text
        assert _TIER_NOTE in text, text

    @pytest.mark.parametrize("plan", _PRICED_OR_UNPRICED.values(), ids=_PRICED_OR_UNPRICED.keys())
    @pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "create"])
    @pytest.mark.asyncio
    async def test_is_not_said_for_a_charge_a_per_unit_tier_a_zero_flat_amount_or_an_aggregation_tier(
        self, plan, dry_run
    ):
        product_data = {**_product(**plan), "sourceIds": ["src_1"]}

        create_error, create, _ = await _create({"product_data": product_data, "dry_run": dry_run})
        validate_error, validate, _ = await _call({"action": "validate", "product_data": product_data})
        update_error, update = await _update(_stored_product(**plan), {"plan": {"name": "Pro Plan 2"}}, dry_run)

        assert not (create_error or validate_error or update_error), (create, validate, update)
        for text in (create, validate, update):
            assert _TIER_NOTE not in text, text
