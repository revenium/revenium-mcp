"""BACK-6961: a TOOL filter or grouping on a metric that does not take it is refused before any write.

The platform takes a TOOL scope only on the metrics TOOL_DIMENSION_METRICS names
(ToolAlertValidator), and answers any other with HTTP 400. Create, update and both
dry runs used to approve or send such a rule, so the preview said "valid" for a create
the platform then refused.
"""

from typing import Any, Dict
from unittest.mock import AsyncMock

import pytest

from src.revenium_mcp_server.alerts import update_fidelity
from src.revenium_mcp_server.alerts.update_fidelity import TOOL_DIMENSION_METRICS
from src.revenium_mcp_server.schema.alert_schema import AlertSchemaDiscovery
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


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_tool_metric_accepted")
async def test_the_guidance_says_no_tool_rule_can_be_made_while_no_tool_metric_is_accepted():
    for text in await _tool_guidance():
        assert "so a TOOL rule can be neither created nor updated through the MCP" in text


@pytest.mark.asyncio
@pytest.mark.usefixtures("tool_metrics_accepted")
async def test_the_guidance_stops_saying_no_tool_rule_can_be_made_once_a_tool_metric_is_accepted():
    for text in await _tool_guidance():
        assert "only on a TOOL_COST or TOOL_CALL_COUNT rule" in text
        assert "not in the metric list" not in text
        assert "neither created nor updated" not in text
