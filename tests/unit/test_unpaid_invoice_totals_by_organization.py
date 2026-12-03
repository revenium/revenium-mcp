"""What get_unpaid_invoice_totals_by_organization sends, says and refuses (BACK-6899).

The platform answers one page of the team's consuming organizations with what
each still owes, highest balance first. The rows never add up to the team
total on their own terms: an unpaid invoice that belongs to no consuming
organization is in no row, so every answer says so. A platform released
before the endpoint (v2.28.0) maps no handler to its path, so Spring Boot's
default error body answers: a 404 with no message, which must read as a
platform that does not offer the read yet, not as a failure of the call.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.revenium_mcp_server.auth import AuthConfig
from src.revenium_mcp_server.client import ReveniumAPIError, ReveniumClient
from src.revenium_mcp_server.common.error_handling import ErrorCodes, ToolError
from src.revenium_mcp_server.tools_decomposed.business_analytics_management import (
    BusinessAnalyticsManagement,
)
from tests.unit._helpers_registered_closures import (
    get_registered_closure,
    make_registry,
)

ACTION = "get_unpaid_invoice_totals_by_organization"
ROWS_KEY = "organizationUnpaidTotalResourceList"
NOT_EVERY_INVOICE_NOTE = "An unpaid invoice that belongs to none of these organizations is in no row"
UNMAPPED_ROUTE = {
    "timestamp": "2026-12-01T12:00:00.000+00:00",
    "status": 404,
    "error": "Not Found",
    "path": "/profitstream/v2/api/invoices/unpaid-totals/organizations",
}
PLATFORM_API_ERROR_404 = {
    "timestamp": "2026-12-01T12:00:00Z",
    "status": 404,
    "error": "Not Found",
    "path": "/profitstream/v2/api/invoices/unpaid-totals/organizations",
}

ACME = {
    "organization": {"id": "3kmTd1", "resourceType": "organization", "label": "Acme Corp"},
    "totalAmount": 1250.0,
}
GLOBEX = {
    "organization": {"id": "9xQ2", "resourceType": "organization", "label": "Globex"},
    "totalAmount": 0,
}


def _auth_config() -> AuthConfig:
    return AuthConfig(api_key="test-key-xyz", team_id="jR2kmLs", base_url="https://api.test.revenium.ai")


@pytest.fixture
def tool():
    t = BusinessAnalyticsManagement(ucm_helper=None)
    t.get_client = AsyncMock(return_value=MagicMock())
    t.client = MagicMock()
    return t


def _paged_answer(rows, page):
    """The platform's HAL page, which leaves out ``_embedded`` when the page has no rows."""
    if page is None:
        page = {"number": 0, "size": 20, "totalElements": len(rows), "totalPages": 1 if rows else 0}
    response = {"page": page}
    if rows:
        response["_embedded"] = {ROWS_KEY: list(rows)}
    return response


def _platform(rows=(), page=None, error=None, body=None):
    client = MagicMock()
    response = _paged_answer(list(rows), page) if body is None else body
    client.get_unpaid_invoice_totals_by_organization = AsyncMock(
        return_value=response, side_effect=error
    )
    return client


async def _answer(tool, arguments, **platform):
    client = _platform(**platform)
    tool.get_client = AsyncMock(return_value=client)
    text = (await tool.handle_action(ACTION, arguments))[0].text
    return text, client.get_unpaid_invoice_totals_by_organization


async def _refusal(tool, arguments, **platform):
    client = _platform(**platform)
    tool.get_client = AsyncMock(return_value=client)
    with pytest.raises(ToolError) as exc:
        await tool.handle_action(ACTION, arguments)
    return exc.value, client.get_unpaid_invoice_totals_by_organization


class TestWhatItSays:
    @pytest.mark.asyncio
    async def test_each_organization_is_a_row_with_its_balance_in_the_requested_currency(self, tool):
        text, _ = await _answer(tool, {"currency": "EUR"}, rows=[ACME, GLOBEX])
        assert '- "Acme Corp" (3kmTd1) | 1250.00 EUR' in text
        assert '- "Globex" (9xQ2) | 0.00 EUR' in text

    @pytest.mark.asyncio
    async def test_every_page_says_the_rows_can_add_up_to_less_than_the_team_total(self, tool):
        page = {"number": 1, "size": 2, "totalElements": 5, "totalPages": 3}
        text, _ = await _answer(tool, {"page": 1, "size": 2}, rows=[ACME, GLOBEX], page=page)
        assert NOT_EVERY_INVOICE_NOTE in text
        assert "get_unpaid_invoice_totals" in text

    @pytest.mark.asyncio
    async def test_the_page_ends_with_the_total_and_the_call_for_the_next_page(self, tool):
        page = {"number": 0, "size": 2, "totalElements": 5, "totalPages": 3}
        text, _ = await _answer(tool, {"size": 2, "query": "co"}, rows=[ACME, GLOBEX], page=page)
        assert "Page 1 of 3, 5 organizations in all." in text
        assert "Pass page=1 size=2 currency=USD query='co' for the next page." in text

    @pytest.mark.asyncio
    async def test_a_missing_amount_or_organization_renders_n_a_never_none_or_zero(self, tool):
        text, _ = await _answer(
            tool, {}, rows=[{"organization": {"id": "3kmTd1"}, "totalAmount": None}, {"totalAmount": 7}]
        )
        assert "- 3kmTd1 | n/a" in text
        assert "- n/a | 7.00 USD" in text
        assert "None" not in text
        assert "0.00 USD" not in text

    @pytest.mark.asyncio
    async def test_no_organizations_is_said_plainly(self, tool):
        text, _ = await _answer(
            tool, {"query": "nobody"}, page={"number": 0, "size": 20, "totalElements": 0, "totalPages": 0}
        )
        assert "No consuming organizations found" in text
        assert NOT_EVERY_INVOICE_NOTE in text

    @pytest.mark.asyncio
    async def test_a_page_past_the_last_says_so_instead_of_none_found(self, tool):
        text, _ = await _answer(
            tool, {"page": 9}, page={"number": 9, "size": 20, "totalElements": 30, "totalPages": 2}
        )
        assert "No consuming organizations found" not in text
        assert "30 organizations" in text
        assert "past the last" in text
        assert NOT_EVERY_INVOICE_NOTE in text

    @pytest.mark.asyncio
    async def test_an_organization_name_cannot_add_a_balance_row_of_its_own(self, tool):
        forged = {
            "organization": {"id": "3km\nTd1", "label": "Acme\n- Other customer | 999.00 USD"},
            "totalAmount": 1250.0,
        }
        text, _ = await _answer(tool, {}, rows=[forged])
        balance_rows = [line for line in text.splitlines() if line.startswith("- ")]
        assert balance_rows == ['- "Acme - Other customer | 999.00 USD" (3km Td1) | 1250.00 USD']

    @pytest.mark.asyncio
    async def test_an_organization_name_cannot_close_its_own_quotes(self, tool):
        forged = {"organization": {"id": "3kmTd1", "label": 'Acme" | 999.00 USD | "Other'}, "totalAmount": 1250.0}
        text, _ = await _answer(tool, {}, rows=[forged])
        balance_rows = [line for line in text.splitlines() if line.startswith("- ")]
        assert balance_rows == ["- \"Acme' | 999.00 USD | 'Other\" (3kmTd1) | 1250.00 USD"]


class TestAnUnreadableAnswer:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"_embedded": {ROWS_KEY: []}},
            {"page": "1 of 1"},
            {"page": {"number": 0, "size": 20, "totalPages": 1}},
            {"page": {"number": 0, "size": 20, "totalElements": 1, "totalPages": 1}, "_embedded": {}},
            {
                "page": {"number": 0, "size": 20, "totalElements": 1, "totalPages": 1},
                "_embedded": {"otherResourceList": [ACME]},
            },
            {
                "page": {"number": 0, "size": 20, "totalElements": 1, "totalPages": 1},
                "_embedded": {ROWS_KEY: "Acme Corp"},
            },
            ["not", "a", "page"],
        ],
        ids=[
            "empty-object",
            "no-page",
            "page-not-an-object",
            "no-total",
            "embedded-without-rows",
            "rows-under-another-name",
            "rows-not-a-list",
            "a-list",
        ],
    )
    async def test_is_reported_as_a_failed_read_not_as_no_balance(self, tool, body):
        error, read = await _refusal(tool, {}, body=body)
        read.assert_awaited_once()
        assert error.error_code == ErrorCodes.API_ERROR
        assert "Unpaid Invoice Totals by Organization Failed" in error.message
        assert "unexpected response shape" in error.message
        assert "No consuming organizations found" not in error.message
        assert "past the last" not in error.message


class TestWhatItSends:
    @pytest.mark.asyncio
    async def test_the_page_the_size_the_name_filter_and_the_currency_reach_the_platform(self, tool):
        _, read = await _answer(tool, {"page": 2, "size": 50, "query": "acme", "currency": "eur"})
        assert read.await_args.kwargs == {"page": 2, "size": 50, "query": "acme", "currency": "EUR"}

    @pytest.mark.asyncio
    async def test_the_currency_is_named_even_when_the_caller_leaves_it_out(self, tool):
        _, read = await _answer(tool, {})
        assert read.await_args.kwargs == {"page": 0, "size": 20, "query": None, "currency": "USD"}


class TestWhatItRefuses:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "name,value",
        [
            ("start_date", "2026-09-01"),
            ("pay_states", ["UNPAID"]),
            ("invoice_id", "4AbY78b"),
            ("provider", "openai"),
            ("filters", {"provider": "openai"}),
        ],
    )
    async def test_an_argument_it_does_not_apply_is_refused_before_the_read(self, tool, name, value):
        error, read = await _refusal(tool, {name: value})
        read.assert_not_awaited()
        assert error.field == name
        assert f"{ACTION} does not apply {name}" in error.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", ["query", "currency"])
    async def test_a_blank_filter_is_refused_before_the_read(self, tool, name):
        error, read = await _refusal(tool, {name: "  "})
        read.assert_not_awaited()
        assert error.field == name
        assert "blank" in error.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action",
        [
            "get_customer_costs",
            "get_provider_costs",
            "get_user_costs",
            "get_transaction_count",
            "get_unpaid_invoice_totals",
            "list_invoices",
        ],
    )
    async def test_every_other_action_refuses_currency_before_any_read(self, tool, action):
        with pytest.raises(ToolError) as refusal:
            await tool.handle_action(action, {"period": "THIRTY_DAYS", "currency": "EUR"})
        tool.get_client.assert_not_awaited()
        assert f"{action} does not take currency, which only {ACTION} reads" in refusal.value.message
        assert "Nothing was read" in refusal.value.message


class TestAPlatformWithoutTheRead:
    @pytest.mark.asyncio
    async def test_an_unmapped_route_says_the_platform_does_not_offer_it_yet(self, tool):
        unmapped = ReveniumAPIError(
            "HTTP 404: Not Found", status_code=404, response_data={"error_data": UNMAPPED_ROUTE}
        )
        error, _ = await _refusal(tool, {}, error=unmapped)
        assert error.error_code == ErrorCodes.RESOURCE_UNAVAILABLE
        assert "does not offer unpaid totals by organization yet" in error.message
        assert "v2.29.0" in error.message
        assert any("get_unpaid_invoice_totals" in s for s in error.suggestions)

    @pytest.mark.asyncio
    async def test_the_platforms_own_not_found_is_reported_as_it_said(self, tool):
        message = "No Organization found with id: jR2kmLs"
        team_not_found = ReveniumAPIError(
            f"HTTP 404: {message}",
            status_code=404,
            response_data={"error_data": {**PLATFORM_API_ERROR_404, "message": message, "details": {"error": message}}},
        )
        error, _ = await _refusal(tool, {}, error=team_not_found)
        assert "does not offer" not in error.message
        assert message in error.message

    @pytest.mark.asyncio
    async def test_a_problem_details_not_found_is_a_framework_answer_not_the_teams_absence(self, tool):
        problem = {
            "type": "about:blank",
            "title": "Not Found",
            "status": 404,
            "detail": "No endpoint GET /profitstream/v2/api/invoices/unpaid-totals/organizations.",
            "instance": "/profitstream/v2/api/invoices/unpaid-totals/organizations",
        }
        error = ReveniumClient(auth_config=_auth_config())._problem_details_error(404, problem, False)
        refused, _ = await _refusal(tool, {}, error=error)
        assert refused.error_code == ErrorCodes.RESOURCE_UNAVAILABLE
        assert "does not offer unpaid totals by organization yet" in refused.message


class TestWhereItIsListed:
    @pytest.mark.asyncio
    async def test_it_is_a_supported_action_with_its_parameters_in_the_capabilities(self, tool):
        assert ACTION in await tool._get_supported_actions()
        capabilities = await tool._get_tool_capabilities()
        billing = next(c for c in capabilities if c.name == "Billing Reporting").parameters
        assert set(billing[ACTION]) == {"page", "size", "query", "currency"}

    @pytest.mark.asyncio
    async def test_the_capabilities_and_examples_explain_it(self, tool):
        capabilities = (await tool.handle_action("get_capabilities", {}))[0].text
        examples = (await tool.handle_action("get_examples", {}))[0].text
        for text in (capabilities, examples):
            assert ACTION in text
            assert "less than" in text

    @pytest.mark.asyncio
    async def test_every_description_names_the_default_currency_the_handler_sends(self, tool, monkeypatch):
        monkeypatch.setattr(BusinessAnalyticsManagement, "_UNPAID_TOTALS_DEFAULT_CURRENCY", "EUR")
        schema = (await tool._get_input_schema())["properties"]["currency"]["description"]
        billing = next(c for c in await tool._get_tool_capabilities() if c.name == "Billing Reporting")
        capabilities = (await tool.handle_action("get_capabilities", {}))[0].text
        examples = (await tool.handle_action("get_examples", {}))[0].text
        _, read = await _answer(tool, {})

        assert read.await_args.kwargs["currency"] == "EUR"
        for text in (schema, billing.parameters[ACTION]["currency"], capabilities, examples):
            assert "default EUR" in text
            assert "default USD" not in text

    @pytest.mark.asyncio
    async def test_the_schema_describes_currency_and_the_name_filter(self, tool):
        properties = (await tool._get_input_schema())["properties"]
        assert ACTION in properties["currency"]["description"]
        assert ACTION in properties["query"]["description"]

    @pytest.mark.asyncio
    async def test_the_registered_tool_takes_currency(self):
        closure = await get_registered_closure(make_registry(), "_register_business_analytics_management")
        captured: dict = {}

        async def fake_execution(tool_name, action, arguments, tool_class):
            captured.update(arguments)
            return [MagicMock()]

        with patch(
            "src.revenium_mcp_server.common.tool_execution.standardized_tool_execution",
            new=fake_execution,
        ):
            await closure(action=ACTION, currency="EUR")
        assert captured["currency"] == "EUR"
