"""BACK-6318: alert rules and budgets on TOOL_COST and TOOL_CALL_COUNT.

The rules mirror hypercurrent release/v2.29.0: ToolAlertValidator (a tool metric takes
THRESHOLD or CUMULATIVE_USAGE and filters only by TOOL, AGENT or PRODUCT; a TOOL scope
needs a tool metric) and AlertCapabilityRegistry.validateSdk (a tool metric groups only by
TOOL, AGENT or PRODUCT). The per-organization switch is the platform's to judge, so its
refusal passes through. TOOL_COST is dollars and TOOL_CALL_COUNT a plain count wherever a
figure is shown.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.revenium_mcp_server.alert_metrics import (
    METRIC_BUCKETS,
    format_alert_value,
    is_money_metric,
)
from src.revenium_mcp_server.alerts.alert_manager import AlertManager
from src.revenium_mcp_server.alerts.semantic_processor import (
    TOOL_METRIC_PHRASES,
    AlertSemanticProcessor,
)
from src.revenium_mcp_server.alerts.update_fidelity import (
    TOOL_METRICS_FLAG_REFUSAL,
    TOOL_METRIC_SCOPES,
    TOOL_DIMENSION_METRICS,
    platform_metric_types,
)
from src.revenium_mcp_server.client import ReveniumAPIError
from src.revenium_mcp_server.common.error_handling import api_error_refusal
from src.revenium_mcp_server.json_schema_validator import JSONSchemaValidator
from src.revenium_mcp_server.models import GroupByDimension, MetricType
from src.revenium_mcp_server.schema.alert_schema import AlertSchemaDiscovery
from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement
from src.revenium_mcp_server.validators import detection_rule_metrics
from tests.unit.anomaly_platform_fake import FakeAnomalyPlatform, answer, threshold_alert

ONE_TOOL = [{"dimension": "TOOL", "operator": "IS", "value": "web_search"}]

#: Spelled out, not read from the bucket, so a bucket that loses a metric fails these tests.
PUBLISHED_TOOL_METRICS = ("TOOL_COST", "TOOL_CALL_COUNT")


def _tool_rule(metric="TOOL_COST", **fields):
    return {
        "name": "Search tool spend",
        "alertType": "THRESHOLD",
        "metricType": metric,
        "operatorType": "GREATER_THAN",
        "threshold": 50,
        "periodDuration": "DAILY",
        **fields,
    }


def _tools(platform):
    tools = AlertManagement()
    tools.get_client = AsyncMock(return_value=platform)
    return tools


async def _create(platform, rule):
    return await answer(_tools(platform).handle_action("create", {"anomaly_data": rule}))


async def _update(platform, change, **arguments):
    return await answer(
        _tools(platform).handle_action(
            "update", {"anomaly_id": "a1", "anomaly_data": change, **arguments}
        )
    )


@pytest.mark.usefixtures("alert_owner_email")
class TestToolRulesAreCreated:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("alert_type", ["THRESHOLD", "CUMULATIVE_USAGE"])
    async def test_a_tool_cost_rule_on_one_tool_is_sent_with_its_filter(self, alert_type):
        platform = FakeAnomalyPlatform()
        period = "MONTHLY" if alert_type == "CUMULATIVE_USAGE" else "DAILY"

        flagged, text = await _create(
            platform, _tool_rule(alertType=alert_type, periodDuration=period, filters=ONE_TOOL)
        )

        assert not flagged, text
        (body,) = platform.created_bodies
        assert body["metricType"] == "TOOL_COST"
        assert body["alertType"] == alert_type
        assert body["filters"] == ONE_TOOL

    @pytest.mark.asyncio
    @pytest.mark.parametrize("group_by", TOOL_METRIC_SCOPES)
    async def test_a_tool_call_count_rule_is_sent_grouped_by_each_tool_scope(self, group_by):
        platform = FakeAnomalyPlatform()

        flagged, text = await _create(platform, _tool_rule("TOOL_CALL_COUNT", groupBy=group_by))

        assert not flagged, text
        (body,) = platform.created_bodies
        assert (body["metricType"], body["groupBy"]) == ("TOOL_CALL_COUNT", group_by)

    @pytest.mark.asyncio
    async def test_a_tool_rule_read_back_keeps_its_tool_filter(self):
        platform = FakeAnomalyPlatform()
        await _create(platform, _tool_rule(filters=ONE_TOOL))

        flagged, text = await answer(
            _tools(platform).handle_action(
                "get", {"resource_type": "anomalies", "anomaly_id": "new-1"}
            )
        )

        assert not flagged, text
        assert "TOOL IS 'web_search'" in text


@pytest.mark.usefixtures("alert_owner_email")
class TestToolQuickActions:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, arguments, sent",
        [
            (
                "create_cumulative_usage_alert",
                {"name": "Tool budget", "threshold": 50, "period": "monthly", "metric": "TOOL_COST"},
                ("TOOL_COST", "CUMULATIVE_USAGE"),
            ),
            (
                "create_threshold_alert",
                {"name": "Tool calls", "threshold": 1000, "period_minutes": 60, "metric": "TOOL_CALL_COUNT"},
                ("TOOL_CALL_COUNT", "THRESHOLD"),
            ),
        ],
        ids=["budget", "threshold"],
    )
    async def test_a_quick_action_on_a_tool_metric_is_sent(self, action, arguments, sent):
        platform = FakeAnomalyPlatform()

        flagged, text = await answer(
            _tools(platform).handle_action(action, {**arguments, "email": "owner@example.com"})
        )

        assert not flagged, text
        (body,) = platform.created_bodies
        assert (body["metricType"], body["alertType"]) == sent


@pytest.mark.usefixtures("alert_owner_email")
class TestToolRulesTheMcpRefusesBeforeTheRequest:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("metric", TOOL_DIMENSION_METRICS)
    async def test_a_relative_change_tool_rule_is_refused(self, metric):
        platform = FakeAnomalyPlatform()

        flagged, text = await _create(
            platform,
            _tool_rule(metric, alertType="RELATIVE_CHANGE", operatorType="INCREASES_BY"),
        )

        assert flagged
        assert f"{metric} supports only THRESHOLD and CUMULATIVE_USAGE alerts" in text
        assert platform.created_bodies == []

    @pytest.mark.asyncio
    async def test_a_tool_rule_filtered_by_a_dimension_outside_its_scopes_is_refused(self):
        platform = FakeAnomalyPlatform()
        model_row = [{"dimension": "MODEL", "operator": "IS", "value": "gpt-4"}]

        flagged, text = await _create(platform, _tool_rule(filters=model_row))

        assert flagged
        assert "TOOL_COST alerts can filter only by TOOL, AGENT, PRODUCT; got MODEL" in text
        assert platform.created_bodies == []

    @pytest.mark.asyncio
    async def test_a_tool_rule_grouped_outside_its_scopes_is_refused(self):
        platform = FakeAnomalyPlatform()

        flagged, text = await _create(platform, _tool_rule("TOOL_CALL_COUNT", groupBy="MODEL"))

        assert flagged
        assert "Alerts on tool usage support grouping only by TOOL, AGENT, PRODUCT; got MODEL" in text
        assert platform.created_bodies == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "shape, refusal",
        [
            (
                {"groupBy": "TOOL"},
                "TOOL is supported as an alert groupBy only on a TOOL_COST or TOOL_CALL_COUNT alert",
            ),
            (
                {"filters": ONE_TOOL},
                "A TOOL filter is supported only on a TOOL_COST or TOOL_CALL_COUNT alert",
            ),
        ],
        ids=["grouped", "filtered"],
    )
    async def test_a_tool_scope_on_another_metric_is_refused(self, shape, refusal):
        platform = FakeAnomalyPlatform()

        flagged, text = await _create(platform, _tool_rule("TOTAL_COST", **shape))

        assert flagged
        assert refusal in text
        assert platform.created_bodies == []

    @pytest.mark.asyncio
    async def test_a_tool_metric_on_provider_data_is_refused_as_a_provider_metric(self):
        platform = FakeAnomalyPlatform()

        flagged, text = await _create(platform, _tool_rule(dataSource="PROVIDER"))

        assert flagged
        assert "metricType TOOL_COST is not supported for provider alerts" in text
        assert platform.created_bodies == []


class TestToolRuleUpdates:
    @pytest.mark.asyncio
    async def test_switching_a_rule_to_a_tool_metric_with_a_tool_scope_is_sent(self):
        platform = FakeAnomalyPlatform([threshold_alert("a1", periodDuration="DAILY")])

        flagged, text = await _update(
            platform, {"metricType": "TOOL_COST", "groupBy": "TOOL"}
        )

        assert not flagged and not text.startswith("**Error**"), text
        ((_, body),) = platform.updated_bodies
        assert (body["metricType"], body["groupBy"]) == ("TOOL_COST", "TOOL")

    @pytest.mark.asyncio
    async def test_switching_a_rule_grouped_by_model_to_a_tool_metric_names_the_grouping(self):
        platform = FakeAnomalyPlatform(
            [threshold_alert("a1", periodDuration="DAILY", groupBy="MODEL")]
        )

        flagged, text = await _update(platform, {"metricType": "TOOL_CALL_COUNT"})

        assert flagged
        assert "support grouping only by TOOL, AGENT, PRODUCT; got MODEL" in text
        assert platform.updated_bodies == []

    @pytest.mark.asyncio
    async def test_switching_a_tool_rule_back_while_it_keeps_its_tool_filter_names_the_stored_filter(self):
        stored = threshold_alert("a1", periodDuration="DAILY", metricType="TOOL_COST", filters=ONE_TOOL)
        platform = FakeAnomalyPlatform([stored])

        flagged, text = await _update(platform, {"metricType": "TOTAL_COST"})

        assert flagged
        assert "A TOOL filter is supported only on a TOOL_COST or TOOL_CALL_COUNT alert" in text
        assert platform.updated_bodies == []

    @pytest.mark.asyncio
    async def test_renaming_a_tool_rule_resends_its_tool_scope(self):
        stored = threshold_alert(
            "a1", periodDuration="DAILY", metricType="TOOL_CALL_COUNT", groupBy="AGENT", filters=ONE_TOOL
        )
        platform = FakeAnomalyPlatform([stored])

        flagged, text = await _update(platform, {"name": "Renamed"})

        assert not flagged and not text.startswith("**Error**"), text
        ((_, body),) = platform.updated_bodies
        assert (body["metricType"], body["groupBy"], body["filters"]) == (
            "TOOL_CALL_COUNT",
            "AGENT",
            ONE_TOOL,
        )

    @pytest.mark.asyncio
    async def test_a_preview_refuses_what_the_update_would_refuse(self):
        platform = FakeAnomalyPlatform([threshold_alert("a1", periodDuration="DAILY")])

        flagged, text = await _update(
            platform, {"metricType": "TOOL_COST", "alertType": "RELATIVE_CHANGE",
                       "operatorType": "INCREASES_BY"}, dry_run=True,
        )

        assert flagged
        assert "TOOL_COST supports only THRESHOLD and CUMULATIVE_USAGE alerts" in text


@pytest.mark.usefixtures("alert_owner_email")
class TestTheOrganizationSwitch:
    @pytest.mark.asyncio
    async def test_the_platforms_refusal_for_an_organization_without_tool_alerts_reaches_the_caller(self):
        platform = FakeAnomalyPlatform()
        platform.create_anomaly = AsyncMock(
            side_effect=ReveniumAPIError(TOOL_METRICS_FLAG_REFUSAL, 422)
        )

        with pytest.raises(ReveniumAPIError) as raised:
            await _tools(platform).handle_action("create", {"anomaly_data": _tool_rule()})

        platform.create_anomaly.assert_awaited_once()
        assert raised.value.status_code == 422
        assert TOOL_METRICS_FLAG_REFUSAL in api_error_refusal(raised.value, "creating an alert").message


STALE_SLACK = "zzzzzz"


def _platform_refusal(status, message):
    """What the client raises for the platform's ApiError body (v2 ErrorHandler)."""
    body = {"status": status, "message": message, "details": {"error": message}}
    return ReveniumAPIError(f"HTTP {status}: {message}", status, {"error_data": body})


class WriteRefusingPlatform(FakeAnomalyPlatform):
    """Refuses every alert write with ``refusal`` and holds no Slack configuration."""

    def __init__(self, refusal):
        super().__init__([threshold_alert("a1", periodDuration="DAILY")])
        self.refusal = refusal
        self.slack_lookups = []

    async def create_anomaly(self, body):
        raise self.refusal

    async def update_anomaly(self, anomaly_id, body):
        raise self.refusal

    async def get_slack_configuration_by_id(self, config_id):
        self.slack_lookups.append(config_id)
        raise ReveniumAPIError("HTTP 404: not found", 404, {"error_data": "not found"})


async def _refused_write(platform, action):
    arguments = (
        {"anomaly_data": _tool_rule(slackConfigurations=[STALE_SLACK])}
        if action == "create"
        else {"anomaly_id": "a1", "anomaly_data": {"metricType": "TOOL_COST"}, "slack_config_id": STALE_SLACK}
    )
    try:
        flagged, text = await answer(_tools(platform).handle_action(action, arguments))
        return flagged, None, text
    except ReveniumAPIError as raised:
        refusal = api_error_refusal(raised, "creating an alert" if action == "create" else "updating an alert")
        return True, raised.status_code, refusal.message


@pytest.mark.usefixtures("alert_owner_email")
class TestTheSwitchRefusalOutranksAStaleSlackConfiguration:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["create", "update"])
    async def test_the_platforms_reason_reaches_the_caller_unchanged(self, action):
        platform = WriteRefusingPlatform(_platform_refusal(422, TOOL_METRICS_FLAG_REFUSAL))

        flagged, status, text = await _refused_write(platform, action)

        assert flagged
        assert status == 422
        assert TOOL_METRICS_FLAG_REFUSAL in text
        assert "Slack configuration" not in text
        assert platform.slack_lookups == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["create", "update"])
    @pytest.mark.parametrize("status", [400, 422])
    async def test_another_refusal_still_names_the_missing_slack_configuration(self, action, status):
        platform = WriteRefusingPlatform(_platform_refusal(status, "TOOL accepts only IS, IS_NOT and IN"))

        flagged, _, text = await _refused_write(platform, action)

        assert flagged
        assert f"Slack configuration {STALE_SLACK} was not found in this organization" in text
        assert platform.slack_lookups == [STALE_SLACK]


class TestToolMetricsArePublished:
    def test_both_tool_metrics_are_advertised_in_their_own_bucket(self):
        advertised = {member.value for member in MetricType}

        assert set(PUBLISHED_TOOL_METRICS) <= advertised
        assert METRIC_BUCKETS["tool_metrics"] == PUBLISHED_TOOL_METRICS
        assert TOOL_DIMENSION_METRICS == PUBLISHED_TOOL_METRICS

    def test_the_schema_lists_the_tool_metrics_beside_the_others(self):
        capabilities = AlertSchemaDiscovery().get_capabilities()

        assert capabilities["metrics"]["tool_metrics"] == list(PUBLISHED_TOOL_METRICS)
        assert set(PUBLISHED_TOOL_METRICS) <= set(capabilities["metrics"]["all"])

    def test_the_agent_summary_names_the_tool_metrics(self):
        summary = AlertSchemaDiscovery().get_agent_friendly_summary()

        assert summary["quick_reference"]["available_metrics"]["tool"] == list(PUBLISHED_TOOL_METRICS)

    def test_the_published_alert_parameters_name_the_tool_metrics_and_dimension(self):
        properties = JSONSchemaValidator()._build_alerts_schema()["properties"]
        alert = properties["anomaly_data"]["properties"]
        rule = alert["detection_rules"]["items"]["properties"]

        assert set(PUBLISHED_TOOL_METRICS) <= set(properties["metric"]["enum"])
        assert {"tool_cost", "tool_call_count"} <= set(rule["metric"]["enum"])
        assert "TOOL" in properties["filters"]["items"]["properties"]["dimension"]["enum"]
        assert "TOOL" in alert["filters"]["items"]["properties"]["dimension"]["enum"]

    def test_a_detection_rule_publishes_every_metric_its_converter_accepts_and_no_other(self):
        properties = JSONSchemaValidator()._build_alerts_schema()["properties"]
        rule = properties["anomaly_data"]["properties"]["detection_rules"]["items"]["properties"]

        assert sorted(rule["metric"]["enum"]) == sorted(detection_rule_metrics())

    def test_tool_is_a_grouping_dimension(self):
        assert GroupByDimension("TOOL") is GroupByDimension.TOOL

    @pytest.mark.asyncio
    async def test_capabilities_state_the_rule_and_the_organization_switch(self):
        text = "\n".join(
            block.text
            for block in await _tools(FakeAnomalyPlatform()).handle_action("get_capabilities", {})
        )

        assert "TOOL_COST" in text and "TOOL_CALL_COUNT" in text
        assert "only THRESHOLD or CUMULATIVE_USAGE" in text
        assert "only by TOOL, AGENT or PRODUCT" in text
        assert "switched on per organization" in text
        assert TOOL_METRICS_FLAG_REFUSAL in text
        assert "not in the metric list" not in text


class TestToolFiguresInTheirUnit:
    def test_tool_cost_reads_in_dollars_and_tool_calls_as_a_whole_count(self):
        assert format_alert_value(1234.5, "TOOL_COST") == "$1,234.50"
        assert format_alert_value(1234.0, "TOOL_CALL_COUNT") == "1,234"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "metric, threshold, shown",
        [("TOOL_COST", 50, "$50.00"), ("TOOL_CALL_COUNT", 5000, "5,000")],
    )
    async def test_a_tool_rules_threshold_reads_in_its_unit(self, metric, threshold, shown):
        platform = FakeAnomalyPlatform(
            [threshold_alert("a1", metricType=metric, threshold=threshold, groupBy="TOOL")]
        )

        flagged, text = await answer(
            _tools(platform).handle_action("get", {"resource_type": "anomalies", "anomaly_id": "a1"})
        )

        assert not flagged, text
        assert f" > {shown}\n" in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "metric, value, shown",
        [("TOOL_COST", 12.345, "$12.35"), ("TOOL_CALL_COUNT", 1234, "1,234")],
    )
    async def test_a_tool_firing_reads_its_triggered_value_in_its_unit(self, metric, value, shown):
        firing = {
            "id": "fire-1",
            "resolved": False,
            "triggeredTimestamp": "2026-12-01T00:05:00Z",
            "triggeredValue": value,
            "anomaly": _tool_rule(metric),
        }
        client = MagicMock()
        client.get_alert_by_id = AsyncMock(return_value=firing)

        text = (await AlertManager().get_alert(client, "fire-1"))[0].text

        assert f"**Triggered Value:** {shown}\n" in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "metric, figures",
        [
            ("TOOL_COST", "$12.50/$50.00"),
            ("TOOL_CALL_COUNT", "1,234/5,000"),
            ("TOTAL_COST", "$12.50/$50.00"),
        ],
    )
    async def test_a_budgets_spend_and_limit_read_in_its_metrics_unit(self, metric, figures):
        current, threshold = (1234, 5000) if metric == "TOOL_CALL_COUNT" else (12.5, 50)
        entry = {
            "alertId": "b1",
            "name": "Tool budget",
            "metricType": metric,
            "threshold": threshold,
            "currentValue": current,
            "percentUsed": current / threshold,
        }
        client = MagicMock()
        client.get_budget_portfolio = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[entry])
        client._extract_pagination_info = MagicMock(return_value={})

        text = (await AlertManagement()._handle_get_budget_portfolio(client, {}))[0].text

        assert f"metric {metric} · {figures} · " in text

    @pytest.mark.asyncio
    async def test_a_budget_without_a_metric_keeps_unitless_figures(self):
        entry = {"alertId": "b1", "threshold": 50, "currentValue": 12.5, "percentUsed": 0.25}
        client = MagicMock()
        client.get_budget_portfolio = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[entry])
        client._extract_pagination_info = MagicMock(return_value={})

        text = (await AlertManagement()._handle_get_budget_portfolio(client, {}))[0].text

        assert "12.5/50 · 25% used" in text


class TestToolMetricsReadFromText:
    @pytest.mark.parametrize(
        "text, metric",
        [
            ("alert me when tool spend exceeds $50 a month", "TOOL_COST"),
            ("notify when tool cost is over 20 dollars", "TOOL_COST"),
            ("alert when tool calls go above 1000 per day", "TOOL_CALL_COUNT"),
            ("alert when api calls go above 1000 per day", "REQUESTS_PER_MINUTE"),
            ("alert when spend exceeds $50", "TOTAL_COST"),
        ],
    )
    def test_a_tool_phrase_names_the_tool_metric_and_other_phrases_keep_theirs(self, text, metric):
        assert AlertSemanticProcessor()._extract_metric(text) == metric

    @pytest.mark.parametrize("phrase", sorted(TOOL_METRIC_PHRASES))
    def test_every_tool_phrase_beats_the_generic_metric_it_contains_in_both_parsers(self, phrase):
        text = f"monthly budget when {phrase} go above 50"
        simple = AlertManagement()._simple_parse_alert_text(
            text, {"notificationAddresses": [], "slackConfigurations": []}
        )

        assert AlertSemanticProcessor()._extract_metric(text) == TOOL_METRIC_PHRASES[phrase]
        assert simple["metricType"] == TOOL_METRIC_PHRASES[phrase]


#: The platform metrics AlertMetricValueFormat.value prints as money (hypercurrent v2.29.0).
PLATFORM_MONEY_METRICS = {"TOTAL_COST", "COST_PER_TRANSACTION", "COST_PER_IMAGE", "COST_PER_SECOND", "TOOL_COST"}


class TestTheDollarMetricsAreTheOnesThePlatformPrintsAsMoney:
    def test_the_platform_metrics_read_in_dollars_are_the_ones_judged_here(self):
        read_in_dollars = {metric for metric in platform_metric_types() if is_money_metric(metric)}

        assert read_in_dollars == PLATFORM_MONEY_METRICS

    @pytest.mark.parametrize("metric", ["TOOL_COST", "total_cost", MetricType.COST_PER_TRANSACTION])
    def test_a_cost_metric_reads_in_dollars_however_it_is_spelled(self, metric):
        assert is_money_metric(metric)

    @pytest.mark.parametrize("metric", ["CREDITS_CONSUMED", "TOOL_CALL_COUNT", None, ""])
    def test_a_metric_that_is_not_a_cost_does_not_read_in_dollars(self, metric):
        assert not is_money_metric(metric)
