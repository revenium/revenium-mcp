"""BACK-6961: a TOOL filter or grouping on a metric that does not take it is refused before any write.

The platform takes a TOOL scope only on the metrics TOOL_DIMENSION_METRICS names
(ToolAlertValidator), and answers any other with HTTP 400. Create, update and both
dry runs used to approve or send such a rule, so the preview said "valid" for a create
the platform then refused.
"""

from typing import Any, Dict
from unittest.mock import AsyncMock

import pytest

from src.revenium_mcp_server.alert_metrics import BUCKETED_METRICS
from src.revenium_mcp_server.alerts import update_fidelity
from src.revenium_mcp_server.alerts.update_fidelity import TOOL_DIMENSION_METRICS
from src.revenium_mcp_server.capability_manager.discovery import CapabilityDiscovery
from src.revenium_mcp_server.json_schema_validator import JSONSchemaValidator
from src.revenium_mcp_server.models import MetricType
from src.revenium_mcp_server.schema.alert_schema import AlertSchemaDiscovery, get_alert_metrics_capabilities
from src.revenium_mcp_server.schema_discovery import SchemaDiscoveryEngine
from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement
from tests.unit.anomaly_platform_fake import FakeAnomalyPlatform, answer, threshold_alert

NEW_RULE: Dict[str, Any] = {
    "name": "Search spend",
    "alertType": "THRESHOLD",
    "metricType": "TOTAL_COST",
    "operatorType": "GREATER_THAN",
    "threshold": 100,
    "periodDuration": "DAILY",
}
TOOL_ROW = [{"dimension": "TOOL", "operator": "IS", "value": "web_search"}]
TOOL_SCOPES = {
    "filter": ({"filters": TOOL_ROW}, "A TOOL filter is supported only on a TOOL_COST or TOOL_CALL_COUNT alert"),
    "grouping": (
        {"groupBy": "TOOL"},
        "TOOL is supported as an alert groupBy only on a TOOL_COST or TOOL_CALL_COUNT alert",
    ),
}


def _tools(platform):
    tools = AlertManagement()
    tools.get_client = AsyncMock(return_value=platform)
    return tools


def _refused(result):
    flagged, text = result
    return flagged or text.startswith("**Error**")


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", sorted(TOOL_SCOPES))
@pytest.mark.usefixtures("alert_owner_email")
async def test_create_and_its_dry_run_refuse_a_tool_scope_on_another_metric(scope):
    shape, says = TOOL_SCOPES[scope]
    platform = FakeAnomalyPlatform()
    tools = _tools(platform)
    arguments = {"anomaly_data": {**NEW_RULE, **shape}}

    dry = await answer(tools.handle_action("create", {**arguments, "dry_run": True}))
    live = await answer(tools.handle_action("create", arguments))

    assert dry == live
    assert dry[0] is True
    assert says in live[1]
    assert '"valid": true' not in dry[1]
    assert platform.created_bodies == []


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", sorted(TOOL_SCOPES))
async def test_update_and_its_dry_run_refuse_a_tool_scope_on_the_stored_metric(scope):
    shape, says = TOOL_SCOPES[scope]
    platform = FakeAnomalyPlatform([threshold_alert("a1", periodDuration="DAILY")])
    tools = _tools(platform)
    arguments = {"anomaly_id": "a1", "anomaly_data": dict(shape)}

    dry = await answer(tools.handle_action("update", {**arguments, "dry_run": True}))
    live = await answer(tools.handle_action("update", arguments))

    assert dry == live
    assert _refused(live)
    assert says in live[1]
    assert "Dry Run Successful" not in dry[1]
    assert platform.updated_bodies == []


@pytest.fixture
def no_tool_metric_accepted(monkeypatch):
    accepted = tuple(
        metric for metric in update_fidelity.platform_metric_types() if metric not in TOOL_DIMENSION_METRICS
    )
    monkeypatch.setattr(update_fidelity, "platform_metric_types", lambda: accepted)


@pytest.fixture
def only_tool_cost_accepted(monkeypatch):
    accepted = tuple(
        metric for metric in update_fidelity.platform_metric_types() if metric != "TOOL_CALL_COUNT"
    )
    monkeypatch.setattr(update_fidelity, "platform_metric_types", lambda: accepted)


@pytest.fixture
def tool_metrics_accepted(monkeypatch):
    accepted = (*update_fidelity.platform_metric_types(), *TOOL_DIMENSION_METRICS)
    monkeypatch.setattr(update_fidelity, "platform_metric_types", lambda: accepted)


@pytest.mark.asyncio
@pytest.mark.usefixtures("alert_owner_email", "no_tool_metric_accepted")
async def test_the_refusal_says_no_tool_metric_is_accepted_yet_while_none_is():
    platform = FakeAnomalyPlatform()

    _, text = await answer(
        _tools(platform).handle_action("create", {"anomaly_data": {**NEW_RULE, "groupBy": "TOOL"}})
    )

    assert "TOOL_COST and TOOL_CALL_COUNT are not in the metric list this server accepts yet" in text
    assert "leave groupBy out" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("metric", TOOL_DIMENSION_METRICS)
@pytest.mark.parametrize("scope", sorted(TOOL_SCOPES))
@pytest.mark.usefixtures("alert_owner_email", "tool_metrics_accepted")
async def test_a_tool_scope_on_a_tool_metric_is_sent_once_the_metric_is_accepted(scope, metric):
    shape, _ = TOOL_SCOPES[scope]
    platform = FakeAnomalyPlatform()
    tools = _tools(platform)
    arguments = {"anomaly_data": {**NEW_RULE, "metricType": metric, **shape}}

    dry = await answer(tools.handle_action("create", {**arguments, "dry_run": True}))
    live = await answer(tools.handle_action("create", arguments))

    assert dry[0] is False and '"valid": true' in dry[1]
    assert live[0] is False
    (body,) = platform.created_bodies
    for field, value in shape.items():
        assert body[field] == value


@pytest.mark.asyncio
@pytest.mark.usefixtures("alert_owner_email", "tool_metrics_accepted")
async def test_once_a_tool_metric_is_accepted_the_refusal_points_at_it():
    platform = FakeAnomalyPlatform()

    _, text = await answer(
        _tools(platform).handle_action("create", {"anomaly_data": {**NEW_RULE, "filters": TOOL_ROW}})
    )

    assert "Filter by TOOL on a TOOL_COST or TOOL_CALL_COUNT rule, or send filters without it" in text
    assert "not in the metric list" not in text


async def _tool_guidance():
    capabilities = await _tools(FakeAnomalyPlatform()).handle_action("get_capabilities", {})
    schema_note = AlertSchemaDiscovery().get_capabilities()["filter_dimensions"]["TOOL"]["description"]
    return "\n".join(block.text for block in capabilities), schema_note


def _common_patterns():
    return (
        AlertSchemaDiscovery().get_agent_friendly_summary()["common_patterns"],
        SchemaDiscoveryEngine().get_agent_friendly_summary("anomalies")["common_patterns"],
    )


TOOL_RULE_GUIDANCE = (
    "count tool events, not AI calls",
    '"metricType": "TOOL_COST"',
    '"metricType": "TOOL_CALL_COUNT"',
    "The rules of a tool rule are under TOOL_COST and TOOL_CALL_COUNT above",
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_tool_metric_accepted")
async def test_the_guidance_says_no_tool_rule_can_be_made_while_no_tool_metric_is_accepted():
    for text in await _tool_guidance():
        assert "so a TOOL rule can be neither created nor updated through the MCP" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("fixture", ["no_tool_metric_accepted", "only_tool_cost_accepted"])
async def test_no_tool_rule_guidance_is_published_while_a_tool_metric_is_not_accepted(request, fixture):
    request.getfixturevalue(fixture)

    for text in await _tool_guidance():
        for guidance in TOOL_RULE_GUIDANCE:
            assert guidance not in text
    for patterns in _common_patterns():
        assert "tool_usage_monitoring" not in patterns


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_metrics_accepted")
async def test_the_tool_rule_guidance_is_published_once_the_tool_metrics_are_accepted():
    capabilities, schema_note = await _tool_guidance()

    for guidance in TOOL_RULE_GUIDANCE:
        assert guidance in capabilities
    assert "count tool events, not AI calls" in schema_note
    for patterns in _common_patterns():
        assert "count tool events, not AI calls" in patterns["tool_usage_monitoring"]["description"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_metrics_accepted")
async def test_the_guidance_stops_saying_no_tool_rule_can_be_made_once_a_tool_metric_is_accepted():
    for text in await _tool_guidance():
        assert "only on a TOOL_COST or TOOL_CALL_COUNT rule" in text
        assert "not in the metric list" not in text
        assert "neither created nor updated" not in text


ADVERTISED_TOOL_METRICS = {
    "no_tool_metric_accepted": (),
    "only_tool_cost_accepted": ("TOOL_COST",),
    "tool_metrics_accepted": TOOL_DIMENSION_METRICS,
}
NON_TOOL_METRICS = {metric.value for metric in MetricType} - set(TOOL_DIMENSION_METRICS)
NON_TOOL_BUCKETED_METRICS = set(BUCKETED_METRICS) - set(TOOL_DIMENSION_METRICS)


async def _published_metrics():
    """Every metric list a capability, schema or summary answer publishes, and its tool bucket."""
    discovered = await CapabilityDiscovery._discover_alert_capabilities(CapabilityDiscovery.__new__(CapabilityDiscovery))
    capabilities = {
        "AlertSchemaDiscovery": AlertSchemaDiscovery().get_capabilities()["metrics"],
        "SchemaDiscoveryEngine": SchemaDiscoveryEngine().get_capabilities("anomalies")["metrics"],
        "CapabilityDiscovery": discovered["metrics"],
        "get_alert_metrics_capabilities": await get_alert_metrics_capabilities(),
    }
    lists = {name: (metrics["all"], NON_TOOL_METRICS) for name, metrics in capabilities.items()}
    lists["get_examples metric"] = (
        JSONSchemaValidator()._build_alerts_schema()["properties"]["metric"]["enum"],
        NON_TOOL_BUCKETED_METRICS,
    )
    buckets = {name: metrics["tool_metrics"] for name, metrics in capabilities.items()}
    buckets["AlertSchemaDiscovery summary"] = (
        AlertSchemaDiscovery().get_agent_friendly_summary()["quick_reference"]["available_metrics"]["tool"]
    )
    buckets["SchemaDiscoveryEngine summary"] = (
        SchemaDiscoveryEngine().get_agent_friendly_summary("anomalies")["quick_reference"]["available_metrics"]["tool"]
    )
    return lists, buckets


@pytest.mark.asyncio
@pytest.mark.parametrize("fixture", sorted(ADVERTISED_TOOL_METRICS))
async def test_the_metric_lists_name_only_the_tool_metrics_the_server_accepts(request, fixture):
    request.getfixturevalue(fixture)
    advertised = list(ADVERTISED_TOOL_METRICS[fixture])

    lists, buckets = await _published_metrics()

    for name, (metrics, others) in lists.items():
        assert [metric for metric in metrics if metric in TOOL_DIMENSION_METRICS] == advertised, name
        assert {metric for metric in metrics if metric not in TOOL_DIMENSION_METRICS} == others, name
    for name, bucket in buckets.items():
        assert bucket == advertised, name


async def _parameter_reference():
    schema = await _tools(FakeAnomalyPlatform())._get_input_schema()
    return schema["properties"]["metricType"]["description"]


async def _valid_metrics_limitation():
    capabilities = await _tools(FakeAnomalyPlatform())._get_tool_capabilities()
    (line,) = [
        limitation
        for capability in capabilities
        for limitation in capability.limitations
        if limitation.startswith("Valid metrics: ")
    ]
    return line.removeprefix("Valid metrics: ").split(", ")


@pytest.mark.asyncio
@pytest.mark.parametrize("fixture", sorted(ADVERTISED_TOOL_METRICS))
async def test_the_metric_references_name_only_the_tool_metrics_the_server_accepts(request, fixture):
    request.getfixturevalue(fixture)
    advertised = ADVERTISED_TOOL_METRICS[fixture]

    reference = await _parameter_reference()
    valid_metrics = await _valid_metrics_limitation()
    capabilities, _ = await _tool_guidance()

    assert "TOTAL_COST, COST_PER_TRANSACTION, TOKEN_COUNT, ERROR_RATE, QUALITY_RATE" in reference
    assert set(valid_metrics) - set(TOOL_DIMENSION_METRICS) == NON_TOOL_METRICS
    for metric in TOOL_DIMENSION_METRICS:
        assert (metric in reference) == (metric in advertised), metric
        assert (metric in valid_metrics) == (metric in advertised), metric
        assert (f"- **{metric}**" in capabilities) == (metric in advertised), metric
    has_section = advertised == TOOL_DIMENSION_METRICS
    assert ("see TOOL_COST and TOOL_CALL_COUNT in get_capabilities" in reference) == has_section


@pytest.mark.asyncio
@pytest.mark.usefixtures("only_tool_cost_accepted")
async def test_no_answer_names_the_tool_metric_the_server_does_not_accept():
    for text in await _tool_guidance():
        assert "TOOL_CALL_COUNT" not in text
        assert "only on a TOOL_COST rule" in text
