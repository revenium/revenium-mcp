"""BACK-6889: alert history shows how far a change firing moved, and searches firings by person or group name.

The platform release that records changeValue, previousPeriodValue and the period bounds on
a firing also adds the `query` name search to GET /v2/api/sources/ai/alert. An older
release sends none of those fields and ignores the parameter, so both cases are covered.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.revenium_mcp_server.alerts.alert_manager import NON_FINITE_ALERT_VALUE, AlertManager
from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement
from tests.unit.anomaly_platform_fake import answer

CHANGE_LABELS = ("Previous Period Value", "Measured Period", "Change:")


def _rule(**fields):
    return {
        "name": "Spend jump",
        "alertType": "RELATIVE_CHANGE",
        "metricType": "TOTAL_COST",
        "operatorType": "PERCENT_INCREASE",
        "threshold": 50,
        "periodDuration": "DAILY",
        **fields,
    }


def _firing(anomaly=None, **fields):
    return {
        "id": "fire-1",
        "resolved": False,
        "triggeredTimestamp": "2026-10-07T00:05:00Z",
        "triggeredValue": 16.4337,
        "anomaly": anomaly or _rule(),
        **fields,
    }


PERCENT_CHANGE_FIRING = _firing(
    previousPeriodValue=0.11244573,
    changeValue=14515.8804340547,
    changeUnit="PERCENT",
    previousPeriodStart="2026-10-05T00:00:00Z",
    measuredPeriodStart="2026-10-06T00:00:00Z",
    measuredPeriodEnd="2026-10-07T00:00:00Z",
)

ABSOLUTE_DROP_FIRING = _firing(
    anomaly=_rule(operatorType="DECREASES_BY", threshold=2),
    triggeredValue=1.5,
    previousPeriodValue=4.7,
    changeValue=-3.2,
    changeUnit="ABSOLUTE",
    previousPeriodStart="2026-10-05T00:00:00Z",
    measuredPeriodStart="2026-10-06T00:00:00Z",
    measuredPeriodEnd="2026-10-07T00:00:00Z",
)

BUDGET_FIRING = _firing(
    anomaly=_rule(alertType="CUMULATIVE_USAGE", operatorType="GREATER_THAN", periodDuration="MONTHLY"),
    triggeredValue=1023.48,
)


def _history_client(*alerts):
    client = MagicMock()
    client.get_alerts = AsyncMock(return_value={})
    client._extract_embedded_data = MagicMock(return_value=list(alerts))
    client._extract_pagination_info = MagicMock(
        return_value={"totalPages": 1, "totalElements": len(alerts)}
    )
    return client


async def _listed(*alerts):
    result = await AlertManager().list_alerts(_history_client(*alerts))
    return result[0].text


async def _detail(alert):
    client = MagicMock()
    client.get_alert_by_id = AsyncMock(return_value=alert)
    result = await AlertManager().get_alert(client, "fire-1")
    return result[0].text


class TestChangeFiringDetails:
    @pytest.mark.asyncio
    async def test_the_list_shows_the_previous_value_both_windows_and_the_signed_percent_change(self):
        text = await _listed(PERCENT_CHANGE_FIRING)

        assert (
            "  • Previous Period Value: $0.112446 "
            "(2026-10-05 00:00:00 UTC to 2026-10-06 00:00:00 UTC)" in text
        )
        assert "  • Measured Period: 2026-10-06 00:00:00 UTC to 2026-10-07 00:00:00 UTC" in text
        assert "  • Change: +14,515.880434%" in text

    @pytest.mark.asyncio
    async def test_the_detail_shows_the_same_change_details(self):
        text = await _detail(PERCENT_CHANGE_FIRING)

        assert (
            "**Previous Period Value:** $0.112446 "
            "(2026-10-05 00:00:00 UTC to 2026-10-06 00:00:00 UTC)" in text
        )
        assert "**Measured Period:** 2026-10-06 00:00:00 UTC to 2026-10-07 00:00:00 UTC" in text
        assert "**Change:** +14,515.880434%" in text

    @pytest.mark.asyncio
    async def test_an_absolute_drop_reads_as_a_negative_amount_in_the_metric_unit(self):
        listed = await _listed(ABSOLUTE_DROP_FIRING)
        detailed = await _detail(ABSOLUTE_DROP_FIRING)

        assert "  • Change: -$3.20" in listed
        assert "  • Previous Period Value: $4.70" in listed
        assert "**Change:** -$3.20" in detailed

    @pytest.mark.asyncio
    async def test_a_percent_rule_reads_both_period_values_in_the_metric_unit(self):
        listed = await _listed(PERCENT_CHANGE_FIRING)
        detailed = await _detail(PERCENT_CHANGE_FIRING)

        assert "  • Triggered Value: $16.43\n" in listed
        assert "  • Previous Period Value: $0.112446 (" in listed
        assert "**Triggered Value:** $16.43\n" in detailed
        assert "**Previous Period Value:** $0.112446 (" in detailed

    @pytest.mark.asyncio
    async def test_an_absolute_rise_carries_a_plus_sign(self):
        rise = {**ABSOLUTE_DROP_FIRING, "changeValue": 3.2}

        assert "  • Change: +$3.20" in await _listed(rise)

    @pytest.mark.asyncio
    async def test_the_change_details_sit_right_after_the_triggered_value(self):
        text = await _listed(PERCENT_CHANGE_FIRING)

        assert text.index("Triggered Value") < text.index("Previous Period Value")
        assert text.index("Change: +") < text.index("Period: Daily")

    @pytest.mark.asyncio
    async def test_a_budget_firing_shows_no_change_details(self):
        listed = await _listed(BUDGET_FIRING)
        detailed = await _detail(BUDGET_FIRING)

        for label in CHANGE_LABELS:
            assert label not in listed
            assert label not in detailed
        assert "None" not in listed and "None" not in detailed

    @pytest.mark.asyncio
    async def test_fields_sent_as_null_render_nothing(self):
        nulls = _firing(
            previousPeriodValue=None,
            changeValue=None,
            changeUnit=None,
            previousPeriodStart=None,
            measuredPeriodStart=None,
            measuredPeriodEnd=None,
        )

        listed = await _listed(nulls)
        detailed = await _detail(nulls)

        for label in CHANGE_LABELS:
            assert label not in listed
            assert label not in detailed
        assert "None" not in listed and "None" not in detailed

    @pytest.mark.asyncio
    async def test_a_model_maker_threshold_firing_shows_only_its_measured_window(self):
        maker = _firing(
            anomaly=_rule(alertType="THRESHOLD", operatorType="GREATER_THAN", groupBy="MODEL_MAKER"),
            measuredPeriodStart="2026-10-06T09:00:00Z",
            measuredPeriodEnd="2026-10-06T10:00:00Z",
        )

        text = await _listed(maker)

        assert "  • Measured Period: 2026-10-06 09:00:00 UTC to 2026-10-06 10:00:00 UTC" in text
        assert "Previous Period Value" not in text
        assert "Change:" not in text

    @pytest.mark.asyncio
    async def test_a_percent_firing_from_a_zero_previous_total_shows_the_zero_and_no_change(self):
        from_zero = _firing(
            previousPeriodValue=0,
            changeUnit="PERCENT",
            previousPeriodStart="2026-10-05T00:00:00Z",
            measuredPeriodStart="2026-10-06T00:00:00Z",
            measuredPeriodEnd="2026-10-07T00:00:00Z",
        )

        text = await _listed(from_zero)

        assert "  • Previous Period Value: $0.00 (2026-10-05 00:00:00 UTC" in text
        assert "Change:" not in text


# Jackson writes a non-finite double as a quoted string by default (WRITE_NAN_AS_STRINGS).
NON_FINITE = [float("inf"), float("-inf"), float("nan"), "Infinity", "-Infinity", "NaN"]
NON_FINITE_IDS = [
    "infinity",
    "minus-infinity",
    "nan",
    "quoted-infinity",
    "quoted-minus-infinity",
    "quoted-nan",
]


class TestNonFiniteValues:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", NON_FINITE, ids=NON_FINITE_IDS)
    @pytest.mark.parametrize("firing", [PERCENT_CHANGE_FIRING, ABSOLUTE_DROP_FIRING], ids=["percent", "amount"])
    async def test_a_change_that_is_not_a_finite_number_is_never_signed_or_given_a_unit(self, firing, value):
        not_finite = {**firing, "changeValue": value}

        listed = await _listed(not_finite)
        detailed = await _detail(not_finite)

        assert f"  • Change: {NON_FINITE_ALERT_VALUE}\n" in listed
        assert f"**Change:** {NON_FINITE_ALERT_VALUE}\n" in detailed
        for text in (listed, detailed):
            assert "+n/a" not in text and "n/a%" not in text and "$n/a" not in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", NON_FINITE, ids=NON_FINITE_IDS)
    async def test_a_previous_period_value_that_is_not_a_finite_number_says_so(self, value):
        text = await _listed({**PERCENT_CHANGE_FIRING, "previousPeriodValue": value})

        assert f"  • Previous Period Value: {NON_FINITE_ALERT_VALUE} (2026-10-05" in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", NON_FINITE, ids=NON_FINITE_IDS)
    async def test_a_triggered_value_that_is_not_a_finite_number_says_so(self, value):
        listed = await _listed({**ABSOLUTE_DROP_FIRING, "triggeredValue": value})
        detailed = await _detail({**ABSOLUTE_DROP_FIRING, "triggeredValue": value})

        assert f"  • Triggered Value: {NON_FINITE_ALERT_VALUE}\n" in listed
        assert f"**Triggered Value:** {NON_FINITE_ALERT_VALUE}\n" in detailed


def _alert_tools():
    return AlertManagement()


def _named(group_display_name):
    return _firing(groupDisplayName=group_display_name)


class TestAlertHistoryNameSearch:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["list", "query"])
    async def test_name_search_is_sent_as_the_platforms_query_parameter(self, action):
        client = _history_client(_named("alice@acme.com"))
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=client)

        await tools.handle_action(
            action, {"resource_type": "alerts", "filters": {"name_search": "ali"}}
        )

        assert client.get_alerts.call_args.kwargs["query"] == "ali"

    @pytest.mark.asyncio
    async def test_name_search_is_sent_trimmed(self):
        client = _history_client(_named("alice@acme.com"))

        await _alert_tools()._handle_list(
            client, {"resource_type": "alerts", "filters": {"name_search": "  ali "}}
        )

        assert client.get_alerts.call_args.kwargs["query"] == "ali"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["list", "query"])
    @pytest.mark.parametrize(
        "filters",
        [
            {"name_search": None},
            {"name_search": ""},
            {"name_search": "   "},
            {"name_search": 7},
            {"query": None},
            {"query": " "},
        ],
        ids=["null", "empty", "blank", "number", "null-platform-spelling", "blank-platform-spelling"],
    )
    async def test_a_name_search_that_is_not_one_non_blank_text_is_refused_before_the_read(
        self, action, filters
    ):
        client = _history_client(_named("alice@acme.com"))
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=client)

        flagged, text = await answer(
            tools.handle_action(action, {"resource_type": "alerts", "filters": filters})
        )

        assert flagged
        assert "filters.name_search takes" in text
        client.get_alerts.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "filters",
        [{"query": " ali "}, {"name_search": "ali", "query": "ali"}],
        ids=["platform-spelling", "same-value-under-both-spellings"],
    )
    async def test_the_platforms_spelling_is_the_same_name_search(self, filters):
        client = _history_client(_named("alice@acme.com"))

        await _alert_tools()._handle_list(client, {"resource_type": "alerts", "filters": filters})

        assert client.get_alerts.call_args.kwargs["query"] == "ali"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["list", "query"])
    @pytest.mark.parametrize(
        "filters",
        [
            {"name_search": "alice", "query": "bob"},
            {"query": "bob", "name_search": "alice"},
            {"name_search": "alice", "query": None},
        ],
        ids=["two-texts", "two-texts-platform-spelling-first", "text-and-null"],
    )
    async def test_two_different_name_searches_under_the_two_spellings_are_refused(
        self, action, filters
    ):
        client = _history_client(_named("alice@acme.com"))
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=client)

        flagged, text = await answer(
            tools.handle_action(action, {"resource_type": "alerts", "filters": filters})
        )

        assert flagged
        assert "filters.name_search was sent twice" in text
        assert "'name_search'" in text and "'query'" in text
        client.get_alerts.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_tool_query_stays_a_date_window_and_is_never_sent_as_the_name_search(self):
        client = _history_client()

        await _alert_tools()._handle_alert_operations(
            client, "query", {"resource_type": "alerts", "query": "alerts from last week"}
        )

        sent = client.get_alerts.call_args.kwargs
        assert "query" not in sent
        assert sent["start"] and sent["end"]

    @pytest.mark.asyncio
    async def test_a_list_the_platform_narrowed_carries_no_warning(self):
        client = _history_client(_named("Alice Smith"), _named("Malia Jones"))

        result = await _alert_tools()._handle_list(
            client, {"resource_type": "alerts", "filters": {"name_search": "ALI"}}
        )

        assert "did not apply" not in result[0].text

    @pytest.mark.asyncio
    async def test_a_list_the_platform_did_not_narrow_says_so(self):
        client = _history_client(_named("alice@acme.com"), _named("bob@acme.com"))

        result = await _alert_tools()._handle_list(
            client, {"resource_type": "alerts", "filters": {"name_search": "ali"}}
        )

        text = result[0].text
        assert "did not apply filters.name_search='ali'" in text
        assert "not narrowed" in text

    @pytest.mark.asyncio
    async def test_the_warning_opens_the_answer_ahead_of_the_query_echo(self):
        client = _history_client(_named("alice@acme.com"), _named("bob@acme.com"))

        result = await _alert_tools()._handle_alert_operations(
            client,
            "query",
            {
                "resource_type": "alerts",
                "query": "alerts from last week",
                "filters": {"name_search": "ali"},
            },
        )

        text = result[0].text
        assert text.index("did not apply filters.name_search='ali'") < text.index("**Query:**")

    @pytest.mark.asyncio
    async def test_a_firing_without_a_display_name_is_not_taken_as_proof_the_search_was_ignored(self):
        client = _history_client(_named(None), _firing())

        result = await _alert_tools()._handle_list(
            client, {"resource_type": "alerts", "filters": {"name_search": "ali"}}
        )

        assert "did not apply" not in result[0].text

    @pytest.mark.asyncio
    async def test_capabilities_teach_the_name_search_and_what_it_does_not_search(self):
        text = "\n".join(
            block.text for block in await _alert_tools().handle_action("get_capabilities", {})
        )

        assert "name_search" in text
        assert "person or group name" in text
        assert "The alert rule name is not searched" in text
