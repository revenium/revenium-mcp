"""A product's description is its text: it never sets the price or the name.

BACK-7684: the documented sentence "Premium API access plan with 10000 requests
per month for $99" built one unlimited tier at 99.0 per unit, so every request
billed $99, and the name was cut to "Premium". The price now comes only from
product_data.plan, where plan.charge is the recurring fee the platform bills.
"""

import ast
import json
import re
from enum import Enum
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.revenium_mcp_server.api_field_mapper import APIFieldMapper
from src.revenium_mcp_server.capability_manager.integration_service import UCMIntegrationService
from src.revenium_mcp_server.models import BillingPeriod
from src.revenium_mcp_server.plan_contract import platform_plan_currencies
from src.revenium_mcp_server.tools_decomposed import product_management
from src.revenium_mcp_server.tools_decomposed.product_management import ProductManagement
from tests.unit._helpers_registered_closures import call_through_the_boundary

_TICKET_SENTENCE = "Premium API access plan with 10000 requests per month for $99"

_PLAN_FIELDS_THE_REFUSAL_SHOWS = (
    '"type"',
    '"name"',
    '"currency"',
    '"period"',
    '"charge"',
    '"tiers": []',
)


def _stored(body):
    """What the platform answers a create with: the mapped body, its charge stored as a number, its sources listed.

    Like the platform's v2 RatingAggregation, which has no default for either field, it
    refuses a rating aggregation without a name or an elementDefinitionId.
    """
    product = {"id": "p_new", **APIFieldMapper.map_product_fields(body)}
    for aggregation in product.get("plan", {}).get("ratingAggregations") or []:
        missing = [field for field in ("name", "elementDefinitionId") if not aggregation.get(field)]
        if missing:
            raise ValueError(f"Invalid JSON format - Missing required parameter: {missing[0]}")
    product["sources"] = [{"id": source_id} for source_id in product.get("sourceIds") or []]
    if "charge" in product.get("plan", {}):
        product["plan"]["charge"] = float(product["plan"]["charge"])
    return product


def _products_client():
    client = MagicMock()
    client.team_id = "team_test"
    client.get_sources = AsyncMock(return_value={})
    client.create_product = AsyncMock(side_effect=_stored)
    client._extract_embedded_data = MagicMock(return_value=[])
    return client


async def _call(arguments):
    """Run manage_products the way an MCP client does: (is_error, text, client)."""
    client = _products_client()
    with patch.object(ProductManagement, "get_client", AsyncMock(return_value=client)):
        is_error, text, _ = await call_through_the_boundary(
            "_register_manage_products", "manage_products", arguments, execute=True
        )
    return is_error, text, client


async def _create(arguments):
    return await _call({"action": "create", **arguments})


async def _sent_product(arguments):
    """The body a real create sends; fails the test when the create is refused."""
    is_error, text, client = await _create(arguments)
    assert not is_error, text
    client.create_product.assert_awaited_once()
    return client.create_product.await_args[0][0]


def _plan(**changes):
    return {
        "type": "SUBSCRIPTION",
        "name": "Pro Plan",
        "currency": "USD",
        "period": "MONTH",
        "charge": 49,
        "tiers": [],
        **changes,
    }


_PRODUCT_FIELDS = {"version": "1.0.0", "paymentSource": "INVOICE_ONLY_NO_PAYMENT"}


def _structured(**plan_changes):
    return {
        "name": "Charge probe",
        "description": "d",
        "version": "1.0.0",
        "paymentSource": "INVOICE_ONLY_NO_PAYMENT",
        "plan": _plan(**plan_changes),
    }


class TestADescriptionWithoutAPlan:
    @pytest.mark.parametrize(
        "description",
        [_TICKET_SENTENCE, "Premium API access plan for $99 per month", "A premium API access plan"],
    )
    @pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "create"])
    @pytest.mark.asyncio
    async def test_is_refused_before_anything_is_sent_and_shows_the_fields_to_send(
        self, description, dry_run
    ):
        is_error, text, client = await _create(
            {"description": description, "name": "Premium API", "dry_run": dry_run}
        )

        assert is_error, text
        client.create_product.assert_not_awaited()
        assert "A description does not set a price" in text, text
        assert "nothing was sent" in text, text
        for field in _PLAN_FIELDS_THE_REFUSAL_SHOWS:
            assert field in text, (field, text)

    @pytest.mark.asyncio
    async def test_a_name_in_product_data_does_not_let_it_through(self):
        is_error, text, client = await _create(
            {"description": _TICKET_SENTENCE, "product_data": {"name": "Premium API"}}
        )

        assert is_error, text
        assert "A description does not set a price" in text, text
        client.create_product.assert_not_awaited()


class TestADescriptionWithAPlan:
    @pytest.mark.asyncio
    async def test_is_stored_as_the_description_text_and_the_plan_sets_the_price(self):
        product = await _sent_product(
            {
                "description": _TICKET_SENTENCE,
                "product_data": {"name": "Pro", **_PRODUCT_FIELDS, "plan": _plan()},
            }
        )

        assert product["description"] == _TICKET_SENTENCE
        assert product["name"] == "Pro"
        assert product["plan"]["charge"] == 49
        assert product["plan"]["tiers"] == []
        assert product["plan"]["name"] == "Pro Plan"
        assert not product["plan"].get("setupFees")
        assert not product["plan"].get("ratingAggregations")

    @pytest.mark.asyncio
    async def test_the_top_level_name_names_the_product(self):
        product = await _sent_product(
            {
                "name": "Insight Pro",
                "description": "Analytics for $99 per month",
                "product_data": {**_PRODUCT_FIELDS, "plan": _plan()},
            }
        )

        assert product["name"] == "Insight Pro"
        assert product["plan"]["charge"] == 49

    @pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "create"])
    @pytest.mark.asyncio
    async def test_a_missing_name_is_refused_and_never_taken_from_the_description(self, dry_run):
        is_error, text, client = await _create(
            {
                "description": "Premium API access plan for $99 per month",
                "product_data": {**_PRODUCT_FIELDS, "plan": _plan()},
                "dry_run": dry_run,
            }
        )

        assert is_error, text
        client.create_product.assert_not_awaited()
        assert "does not name the product" in text, text
        assert "product_data.name" in text, text


class TestTheShapeTheRefusalShows:
    """The product_data a refusal shows passes create, its preview and validate."""

    @staticmethod
    async def _shown_product_data():
        _, text, _ = await _create({"description": _TICKET_SENTENCE})
        start = text.index("product_data=") + len("product_data=")
        product_data, _ = json.JSONDecoder().raw_decode(text, start)
        return product_data

    @pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "create"])
    @pytest.mark.asyncio
    async def test_create_accepts_it(self, dry_run):
        product_data = await self._shown_product_data()

        is_error, text, client = await _create({"product_data": product_data, "dry_run": dry_run})

        assert not is_error, text
        assert "Billed price: $99 per month, the plan's recurring charge." in text, text
        if not dry_run:
            assert client.create_product.await_args[0][0]["plan"]["charge"] == 99

    @pytest.mark.asyncio
    async def test_validate_passes_it_with_no_warning(self):
        from src.revenium_mcp_server.product_validation_engine import ProductValidationEngine

        product_data = await self._shown_product_data()

        is_error, text, _ = await _call({"action": "validate", "product_data": product_data})

        assert not is_error, text
        assert "Validation Passed" in text, text
        assert "Warnings" not in text, text
        assert ProductValidationEngine.validate_product_data(product_data).warnings == []


class TestTheBilledPrice:
    _NO_SOURCE = "The platform bills a subscription period only for a product with at least one source"

    @pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "create"])
    @pytest.mark.asyncio
    async def test_says_the_billed_price_and_that_a_product_without_a_source_is_not_billed(
        self, dry_run
    ):
        is_error, text, _ = await _create({"product_data": _structured(charge=99), "dry_run": dry_run})

        assert not is_error, text
        assert "Billed price: $99 per month, the plan's recurring charge." in text, text
        assert self._NO_SOURCE in text, text
        assert "sourceIds" in text and 'get_sources(action="list")' in text, text

    @pytest.mark.asyncio
    async def test_says_nothing_about_sources_when_the_create_answer_does_not_list_them(self):
        client = _products_client()
        client.create_product = AsyncMock(
            side_effect=lambda body: {
                key: value for key, value in _stored(body).items() if key not in ("sources", "sourceIds")
            }
        )
        with patch.object(ProductManagement, "get_client", AsyncMock(return_value=client)):
            is_error, text, _ = await call_through_the_boundary(
                "_register_manage_products",
                "manage_products",
                {"action": "create", "product_data": _structured(charge=99)},
                execute=True,
            )

        assert not is_error, text
        assert "Billed price: $99 per month," in text, text
        assert self._NO_SOURCE not in text, text

    @pytest.mark.asyncio
    async def test_says_nothing_about_sources_when_the_product_has_one(self):
        is_error, text, _ = await _create(
            {"product_data": {**_structured(charge=99), "sourceIds": ["src_1"]}, "dry_run": True}
        )

        assert not is_error, text
        assert "Billed price: $99 per month," in text, text
        assert self._NO_SOURCE not in text, text

    @pytest.mark.parametrize(
        ("charge", "period", "shown"),
        [
            (0.25, "DAY", "$0.25 per day"),
            (49.5, "MONTH", "$49.50 per month"),
            (1200, "YEAR", "$1200 per year"),
        ],
    )
    @pytest.mark.asyncio
    async def test_shows_the_price_it_sends_without_rounding_it_away(self, charge, period, shown):
        is_error, text, _ = await _create(
            {"product_data": _structured(charge=charge, period=period), "dry_run": True}
        )

        assert not is_error, text
        assert f"Billed price: {shown}," in text, text

    @pytest.mark.asyncio
    async def test_a_charge_on_a_plan_with_no_period_is_not_called_recurring(self):
        is_error, text, _ = await _create({"product_data": _structured(period="NONE"), "dry_run": True})

        assert not is_error, text
        assert "recurring charge" not in text, text
        assert "not invoiced on a schedule" in text, text
        assert "at least one source" not in text, text

    @pytest.mark.parametrize("period", ["TEST_MINUTE", "TEST_MINUTE_WITH_SYNTHETIC_METERING"])
    @pytest.mark.parametrize("period_count", [None, 2])
    @pytest.mark.asyncio
    async def test_a_test_period_is_named_and_given_no_cadence(self, period, period_count):
        is_error, text, _ = await _create(
            {"product_data": _structured(period=period, periodCount=period_count), "dry_run": True}
        )

        assert not is_error, text
        assert f"Charge: $49 on the test period {period}." in text, text
        assert "Billed price" not in text and "minute" not in text, text
        assert "not invoiced on a schedule" not in text, text

    @pytest.mark.parametrize("period_count", [0, -3, 1.5, "2", True])
    @pytest.mark.asyncio
    async def test_a_period_count_that_is_not_a_positive_whole_number_gets_no_price_note(self, period_count):
        is_error, text, _ = await _create(
            {"product_data": _structured(periodCount=period_count), "dry_run": True}
        )

        assert "Billed price" not in text, text

    @pytest.mark.asyncio
    async def test_a_null_period_count_is_one_period(self):
        is_error, text, _ = await _create({"product_data": _structured(periodCount=None), "dry_run": True})

        assert not is_error, text
        assert "Billed price: $49 per month," in text, text

    @pytest.mark.asyncio
    async def test_a_period_the_platform_adds_bills_the_charge_on_it(self):
        from src.revenium_mcp_server import product_validation_engine

        periods = [member.value for member in product_validation_engine.BillingPeriod] + ["WEEK"]
        with_a_week = Enum("BillingPeriod", {period: period for period in periods}, type=str)

        with patch.object(product_validation_engine, "BillingPeriod", with_a_week):
            is_error, text, _ = await _create({"product_data": _structured(period="WEEK"), "dry_run": True})

        assert not is_error, text
        assert "Billed price: $49 per week, the plan's recurring charge." in text, text

    @pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "create"])
    @pytest.mark.parametrize("spelling", ["periodCount", "period_count"])
    @pytest.mark.asyncio
    async def test_reads_the_period_count_in_either_spelling(self, spelling, dry_run):
        is_error, text, _ = await _create(
            {"product_data": _structured(**{spelling: 3}), "dry_run": dry_run}
        )

        assert not is_error, text
        assert "Billed price: $49 every 3 months," in text, text

    @pytest.mark.asyncio
    async def test_a_charge_with_a_null_period_is_not_called_recurring(self):
        is_error, text, _ = await _create({"product_data": _structured(period=None), "dry_run": True})

        assert not is_error, text
        assert "Billed price" not in text, text
        assert "not invoiced on a schedule" in text, text

    @pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "create"])
    @pytest.mark.asyncio
    async def test_a_zero_charge_beside_priced_tiers_is_not_called_the_price(self, dry_run):
        tiers = [{"name": "usage", "up_to": None, "unit_amount": "0.01"}]
        is_error, text, _ = await _create(
            {"product_data": _structured(charge=0, tiers=tiers), "dry_run": dry_run}
        )

        assert not is_error, text
        assert "Billed price" not in text, text
        assert "not invoiced" not in text, text

    @pytest.mark.asyncio
    async def test_the_create_answer_states_the_price_the_platform_stored(self):
        client = _products_client()
        client.create_product = AsyncMock(
            side_effect=lambda body: {**_stored(body), "plan": {**_stored(body)["plan"], "charge": 100.0}}
        )
        with patch.object(ProductManagement, "get_client", AsyncMock(return_value=client)):
            is_error, text, _ = await call_through_the_boundary(
                "_register_manage_products",
                "manage_products",
                {"action": "create", "product_data": _structured(charge=99)},
                execute=True,
            )

        assert not is_error, text
        assert "Billed price: $100 per month," in text, text
        assert "$99" not in text, text

    @pytest.mark.asyncio
    async def test_the_create_answer_claims_no_price_the_platform_did_not_return(self):
        client = _products_client()
        client.create_product = AsyncMock(return_value={"id": "p_new", "name": "Charge probe"})
        with patch.object(ProductManagement, "get_client", AsyncMock(return_value=client)):
            is_error, text, _ = await call_through_the_boundary(
                "_register_manage_products",
                "manage_products",
                {"action": "create", "product_data": _structured(charge=99)},
                execute=True,
            )

        assert not is_error, text
        assert "Billed price" not in text, text


class TestThePlanCharge:
    _NOT_A_PRICE = [
        "1e3000000", "nan", "Infinity", -5, 1e16, True, "ninety", "99", "1_000", "1e-300000", 1e-300,
        0.001, 99.999, 49.995,
    ]

    @pytest.mark.parametrize("charge", _NOT_A_PRICE)
    @pytest.mark.asyncio
    async def test_a_charge_that_is_not_a_number_price_is_refused_before_any_note_is_written(
        self, charge
    ):
        is_error, text, client = await _create({"product_data": _structured(charge=charge), "dry_run": True})

        assert is_error, text
        assert "plan.charge" in text, text
        assert len(text) < 20000
        client.create_product.assert_not_awaited()

    @pytest.mark.parametrize("charge", ["99", 1e-300, -5])
    @pytest.mark.asyncio
    async def test_create_with_subscription_refuses_it_before_any_lookup_or_write(self, charge):
        client = _products_client()
        client.get_metering_element_definitions = AsyncMock(return_value={})
        with patch.object(ProductManagement, "get_client", AsyncMock(return_value=client)):
            is_error, text, _ = await call_through_the_boundary(
                "_register_manage_products",
                "manage_products",
                {
                    "action": "create_with_subscription",
                    "product_data": _structured(charge=charge),
                    "subscription_data": {
                        "name": "s",
                        "clientEmailAddress": "a@example.com",
                        "organizationId": "org_1",
                    },
                },
                execute=True,
            )

        assert is_error, text
        assert "plan.charge" in text, text
        client.get_sources.assert_not_awaited()
        client.get_metering_element_definitions.assert_not_awaited()
        client.create_product.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_validate_warns_about_a_tierless_plan_whose_period_is_none(self):
        is_error, text, _ = await _call(
            {"action": "validate", "product_data": _structured(period="NONE")}
        )

        assert not is_error, text
        assert "No pricing tiers defined" in text, text
        assert "or a positive 'charge'" in text, text


_NO_TIERS = "No pricing tiers defined"
_NO_PRICING_STRUCTURE = "Product has no pricing tiers or metering aggregations"


def _usage_priced(**tier_amounts):
    """A product priced by one rating aggregation; its tier costs 0.01 a unit unless told otherwise."""
    tier = {"name": "Per unit", "up_to": None, **(tier_amounts or {"unit_amount": "0.01"})}
    return {
        **_structured(),
        "sourceIds": ["src_1"],
        "plan": _plan(
            charge=None,
            ratingAggregations=[{"name": "Usage", "elementDefinitionId": "elem_1", "aggregationType": "SUM", "tiers": [tier]}],
        ),
    }


def _plan_warnings(product_data):
    from src.revenium_mcp_server.product_validation_engine import ProductValidationEngine

    return [
        warning.error
        for warning in ProductValidationEngine.validate_product_data(product_data).warnings
        if warning.error in (_NO_TIERS, _NO_PRICING_STRUCTURE)
    ]


class TestTheNoPriceWarnings:
    """The warnings main gives, except that a plan priced by a positive charge on a billing period gets none."""

    @pytest.mark.parametrize(
        ("product_data", "warned"),
        [
            (_structured(charge=99), []),
            (_structured(period="NONE"), [_NO_TIERS, _NO_PRICING_STRUCTURE]),
            ({**_structured(), "plan": _plan(charge=0)}, [_NO_TIERS, _NO_PRICING_STRUCTURE]),
            (_usage_priced(), [_NO_TIERS]),
            ({**_structured(), "plan": _plan(charge=None, tiers=[{"name": "t", "up_to": None, "unit_amount": "0.01"}])}, []),
        ],
        ids=["charge_on_a_billing_period", "charge_on_no_period", "zero_charge", "rating_aggregations", "plan_tier"],
    )
    def test_warn_as_main_does_unless_a_charge_prices_the_plan(self, product_data, warned):
        assert _plan_warnings(product_data) == warned


class TestTheProductsCapabilities:
    @staticmethod
    def _exemption():
        from src.revenium_mcp_server.product_validation_engine import plan_charge_exemption

        return plan_charge_exemption()

    @pytest.mark.asyncio
    async def test_the_help_keeps_the_tier_rule_and_exempts_a_charge(self):
        is_error, text, _ = await _call({"action": "get_capabilities"})

        assert not is_error, text
        assert (
            f"- At least one tier required (in `plan.tiers` or `plan.ratingAggregations`), {self._exemption()}\n"
        ) in text, text
        assert "### How Tier Billing Works\n" in text, text
        assert "never billed" not in text, text

    def test_the_tool_description_says_what_the_tool_does(self):
        description = ProductManagement.tool_description

        assert "progressive complexity" not in description, description
        assert (
            "create (from structured product_data; a description is stored as text and never sets a price)"
        ) in description, description

    def test_every_message_naming_the_billing_periods_names_them_all(self):
        from src.revenium_mcp_server.common import update_configs
        from src.revenium_mcp_server.product_validation_engine import (
            _OR_A_CHARGE,
            invoiced_periods,
            invoiced_periods_in_words,
        )

        periods = invoiced_periods_in_words()
        messages = [
            _OR_A_CHARGE,
            update_configs._SEND_A_CHARGE_HINT,
            update_configs._PRICE_THE_TIERLESS_PLAN,
            self._exemption(),
        ]

        assert all(period in periods for period in invoiced_periods()), periods
        for message in messages:
            assert periods in message, message

    @staticmethod
    async def _plan_schemas():
        from src.revenium_mcp_server.capability_manager.discovery import CapabilityDiscovery

        capabilities = await CapabilityDiscovery()._discover_product_capabilities()
        return {"capability table": capabilities["schema"]["product_data"]["plan_schema"]}

    @pytest.mark.asyncio
    async def test_the_capability_answers_name_the_fields_create_reads(self):
        for answer, plan_schema in (await self._plan_schemas()).items():
            plan_fields = plan_schema["required"] + plan_schema["optional"]

            assert {"charge", "period", "periodCount", "tiers"} <= set(plan_fields), answer
            assert not {"price", "billing_period"} & set(plan_fields), answer

    @pytest.mark.asyncio
    async def test_the_capability_answers_require_what_the_validator_requires(self):
        from src.revenium_mcp_server.product_validation_engine import ProductValidationEngine

        required = ProductValidationEngine.REQUIRED_FIELDS["plan_subscription"]

        for answer, plan_schema in (await self._plan_schemas()).items():
            assert plan_schema["required"] == required, answer


_TEMPLATE_MARK = "..."

# Ids the help tells the caller to look up in their own account, and the stand-in a test sends for each.
_ID_STAND_INS = {
    "<element id from Step 1>": "elem_stand_in",
    "<source id from get_sources(action='list')>": "src_stand_in",
}

_JSON_LITERALS = {"null": None, "true": True, "false": False}


def _is_template(call):
    """A call that elides fields for the caller to fill, which cannot run as printed."""
    return _TEMPLATE_MARK in call


def _with_stand_in_ids(call):
    for placeholder, stand_in in _ID_STAND_INS.items():
        call = call.replace(placeholder, stand_in)
    return call


def _call_text_at(source, start):
    """The call that opens at start, up to its matching parenthesis (quotes respected)."""
    depth, quote = 0, None
    for position in range(start, len(source)):
        character = source[position]
        if quote:
            if character == quote and source[position - 1] != "\\":
                quote = None
        elif character in "'\"":
            quote = character
        elif character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return source[start : position + 1]
    return source[start:]


class _JsonLiterals(ast.NodeTransformer):
    """Read the JSON null, true and false the help writes as the Python values they stand for."""

    def visit_Name(self, node):
        if node.id in _JSON_LITERALS:
            return ast.copy_location(ast.Constant(_JSON_LITERALS[node.id]), node)
        return node


def _keyword_arguments(call):
    expression = _JsonLiterals().visit(ast.parse(call, mode="eval")).body
    return {keyword.arg: ast.literal_eval(keyword.value) for keyword in expression.keywords}


def _documented_create_calls():
    """Every create call the products tool prints, as create(...) or manage_products(action="create", ...)."""
    source = Path(product_management.__file__).read_text()
    calls = set()
    for match in re.finditer(r"(?<![\w.])(?:create|manage_products)\(", source):
        call = _call_text_at(source, match.start())
        if call.startswith("manage_products(") and 'action="create"' not in call:
            continue
        if call == "create()":
            continue
        calls.add(call)
    return sorted(calls)


def _runnable_documented_calls():
    return [call for call in _documented_create_calls() if not _is_template(call)]


class TestEveryDocumentedCreateCall:
    def test_the_scan_reads_both_spellings_and_runs_more_than_templates(self):
        calls = _documented_create_calls()

        assert any(call.startswith("manage_products(") for call in calls), calls
        assert any(call.startswith("manage_products(") for call in _runnable_documented_calls()), calls
        assert len(_runnable_documented_calls()) >= 3, calls
        assert any("ratingAggregations" in call for call in _runnable_documented_calls()), calls

    def test_every_id_placeholder_a_runnable_call_prints_has_a_stand_in(self):
        for call in _runnable_documented_calls():
            assert not re.search(r"\"<[^\"]*>\"", _with_stand_in_ids(call)), call

    def test_no_documented_create_call_prices_a_product_from_its_description(self):
        for call in _documented_create_calls():
            if "description=" in call:
                assert '"charge"' in call or "'charge'" in call, call

    @pytest.mark.parametrize("call", _runnable_documented_calls())
    @pytest.mark.asyncio
    async def test_runs_through_the_real_create(self, call):
        arguments = _keyword_arguments(_with_stand_in_ids(call))
        arguments.pop("action", None)
        arguments.pop("dry_run", None)

        product = await _sent_product(arguments)

        assert product["name"]
        assert product["plan"]


async def _clarify(text):
    from src.revenium_mcp_server.tools_decomposed.product_management import (
        ProductEnhancementProcessor,
    )

    ucm_helper = MagicMock()
    ucm_helper.ucm.get_capabilities = AsyncMock(return_value={})
    return await ProductEnhancementProcessor(_products_client(), ucm_helper).clarify_pricing({"text": text})


class TestClarifyPricing:
    """Its next steps lead to the structured fields, never back to a description."""

    @pytest.mark.parametrize(
        "text",
        ["Service with $500 and $99 pricing", "$75 setup", "$29 per month", "Some analytics product"],
        ids=["two_amounts", "setup_amount", "one_amount", "no_amount"],
    )
    @pytest.mark.asyncio
    async def test_points_at_the_plan_fields_and_not_at_a_description(self, text):
        answer = json.dumps(await _clarify(text))

        assert "Proceed with product creation" not in answer, answer
        assert "Resubmit" not in answer, answer
        assert "plan.charge" in answer, answer
        assert "never sets a price" in answer, answer


class TestClarifyPricingShowsThePriceItRead:
    """The helper asks the caller to confirm the price, so it shows every digit it read."""

    @pytest.mark.parametrize(
        "text, shown",
        [
            ("$29.99/month subscription", "$29.99"),
            ("API service with $0.005 per request pricing", "$0.005"),
            ("$0.000001 per call", "$0.000001"),
            ("$1234567.89 per year", "$1234567.89"),
            ("$29.5 per month", "$29.50"),
            ("$29/month subscription", "$29"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_single_price_keeps_its_digits(self, text, shown):
        answer = await _clarify(text)

        assert answer["analysis"]["detected_amount"] == shown
        assert answer["guidance"]["message"] == (
            f"I interpreted {shown} as the recurring subscription fee."
        )
        assert answer["guidance"]["assumptions"][0] == f"Recurring fee: {shown} per month"

    @pytest.mark.asyncio
    async def test_a_price_beside_a_setup_fee_keeps_its_digits(self):
        answer = await _clarify("$29.99 with setup")

        guidance = answer["guidance"]
        assert answer["analysis"]["detected_amount"] == "$29.99"
        assert guidance["message"].startswith("I detected $29.99 and")
        assert guidance["required_clarification"][0].startswith("Is $29.99 the setup fee")
        assert all("'$29.99" in example for example in guidance["examples"])

    @pytest.mark.asyncio
    async def test_several_prices_keep_their_digits(self):
        answer = await _clarify("Plan with $29.99 monthly and $0.005 per request")

        assert answer["analysis"]["detected_amounts"] == ["$29.99", "$0.005"]
        assert "2 pricing values: $29.99, $0.005." in answer["guidance"]["message"]


async def _clarify_through_the_tool(text, ucm_helper):
    tool = ProductManagement(ucm_helper=ucm_helper)
    with patch.object(ProductManagement, "get_client", AsyncMock(return_value=_products_client())):
        [content] = await tool.handle_action("clarify_pricing", {"text": text})
    return json.loads(content.text)


@pytest.mark.parametrize("auth_mode", ["clerk", "api_key"])
class TestClarifyPricingWithoutAServerKey:
    """Where each caller signs in, the capability service never starts and the tool gets no helper."""

    @pytest.fixture(autouse=True)
    def _hosted_server(self, monkeypatch, auth_mode):
        monkeypatch.setenv("AUTH_MODE", auth_mode)
        monkeypatch.delenv("REVENIUM_API_KEY", raising=False)

    async def _answer(self, text):
        return await _clarify_through_the_tool(text, UCMIntegrationService().get_integration_helper())

    @pytest.mark.asyncio
    async def test_one_price_is_read_back(self):
        answer = await self._answer("$29.99/month subscription")

        assert not {"error", "fallback_reason", "ucm_status"} & answer.keys(), answer
        assert answer["analysis"]["detected_amount"] == "$29.99"

    @pytest.mark.asyncio
    async def test_a_price_with_a_setup_fee_is_read_back(self):
        answer = await self._answer("$75 setup")

        assert "error" not in answer, answer
        assert answer["analysis"]["detected_amount"] == "$75"
        assert answer["analysis"]["setup_fee_mentioned"] is True

    @pytest.mark.asyncio
    async def test_several_prices_claim_no_live_integration(self):
        answer = await self._answer("Service with $500 and $99 pricing")

        assert "error" not in answer, answer
        assert answer["analysis"]["detected_amounts"] == ["$500", "$99"]
        assert "UCM Integration" not in json.dumps(answer)

    @pytest.mark.asyncio
    async def test_no_price_lists_what_the_platform_accepts(self):
        answer = await self._answer("Some analytics product")

        assert "error" not in answer, answer
        assert answer["supported_currencies"] == list(platform_plan_currencies())
        assert answer["supported_billing_periods"] == [period.value for period in BillingPeriod]


class TestClarifyPricingWhenTheServersOwnServiceFails:
    @pytest.mark.asyncio
    async def test_the_failure_is_reported_and_not_hidden_by_the_built_in_table(self):
        ucm_helper = MagicMock()
        ucm_helper.ucm.get_capabilities = AsyncMock(side_effect=RuntimeError("service down"))

        answer = await _clarify_through_the_tool("$29.99/month subscription", ucm_helper)

        assert "UCM service error" in answer["error"]
        assert "analysis" not in answer


class TestValidateRefusesWhatCreateRefuses:
    @pytest.mark.parametrize("charge", ["99", 1e-300, -5])
    @pytest.mark.asyncio
    async def test_a_charge_that_is_not_a_number_price(self, charge):
        is_error, text, _ = await _call({"action": "validate", "product_data": _structured(charge=charge)})

        assert "plan.charge" in text, text
        assert "Validation Passed" not in text, text


class TestValidateReadsWhatCreateReads:
    @pytest.mark.asyncio
    async def test_the_top_level_name_and_description(self):
        product_data = _structured(charge=99)
        del product_data["name"], product_data["description"]
        arguments = {"name": "Insight Pro", "description": "Insight access", "product_data": product_data}

        is_error, text, _ = await _call({"action": "validate", **arguments})

        assert not is_error, text
        assert "Validation Passed" in text, text
        assert (await _sent_product(arguments))["name"] == "Insight Pro"

    @pytest.mark.parametrize(
        "arguments",
        [
            {"product_data": {**{k: v for k, v in _usage_priced().items() if k != "sourceIds"}, "source_ids": ["src_1"]}},
            {"name": "Insight Pro"},
        ],
        ids=["source_ids_spelling", "name_only"],
    )
    @pytest.mark.asyncio
    async def test_passes_what_the_create_preview_accepts(self, arguments):
        preview_error, preview, _ = await _create({**arguments, "dry_run": True})
        is_error, text, _ = await _call({"action": "validate", **arguments})

        assert not preview_error, preview
        assert not is_error, text
        assert "Validation Passed" in text, text

    @pytest.mark.asyncio
    async def test_a_description_without_a_plan_is_refused_as_create_refuses_it(self):
        is_error, text, _ = await _call(
            {"action": "validate", "name": "Insight Pro", "description": _TICKET_SENTENCE, "product_data": _PRODUCT_FIELDS}
        )

        assert is_error, text
        assert "A description does not set a price" in text, text


class TestTheTopLevelDescription:
    @pytest.mark.parametrize("blank", ["", None])
    @pytest.mark.asyncio
    async def test_fills_a_blank_description_in_product_data(self, blank):
        product = await _sent_product(
            {"description": "Insight access", "product_data": {**_structured(), "description": blank}}
        )

        assert product["description"] == "Insight access"

    @pytest.mark.asyncio
    async def test_does_not_replace_the_description_in_product_data(self):
        product = await _sent_product({"description": "Other", "product_data": _structured()})

        assert product["description"] == "d"


class TestTheTopLevelName:
    @pytest.mark.asyncio
    async def test_names_a_structured_create_without_a_description(self):
        product_data = _structured()
        del product_data["name"]

        product = await _sent_product({"name": "Insight Pro", "product_data": product_data})

        assert product["name"] == "Insight Pro"

    @pytest.mark.asyncio
    async def test_does_not_replace_the_name_in_product_data(self):
        product = await _sent_product({"name": "Other", "product_data": _structured()})

        assert product["name"] == "Charge probe"


class TestAPlanThatIsNull:
    @pytest.mark.asyncio
    async def test_does_not_let_a_description_through(self):
        product_data = {**_structured(), "plan": None}

        is_error, text, client = await _create({"description": "Premium API access", "product_data": product_data})

        assert is_error, text
        assert "A description does not set a price" in text, text
        client.create_product.assert_not_awaited()


class TestTheMissingDataRefusal:
    @pytest.mark.asyncio
    async def test_lists_every_field_create_requires(self):
        is_error, text, _ = await _create({})

        assert is_error, text
        assert "**required_fields**: `name`, `description`, `version`, `paymentSource`, `plan`" in text, text
