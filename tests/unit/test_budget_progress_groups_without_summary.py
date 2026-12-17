"""BACK-6962: a per-group budget read without group arguments shows its groups' figures.

Without group_page, group_size or group_search the platform answers a per-group budget
with every group and no summary, so the line printed "state unavailable" over ten groups
of figures. The body below is the one dev answered for a TOTAL_COST budget grouped by
MODEL (audit of 2026-12-02); the same read with group_size added came back with a
summary, rendered as PLATFORM_SUMMARY_LINE.
"""

from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.revenium_mcp_server.tools_decomposed.alert_management import (
    AlertManagement,
    _grouped_budget_summary_parts,
)

PLATFORM_SUMMARY_LINE = (
    "- `238852` · metric TOTAL_COST · $0.14/$999,999.00 summed across groups"
    " · highest group 0% used (the figure the per-group alert uses)"
    " · 0 of 10 checked groups at or over the threshold"
)
NO_FIGURES = "state unavailable. The platform's answer carries no spend and threshold figures for this budget."


def _group(value: str, current: Any, remaining: float, share: float, deleted: bool = False) -> Dict[str, Any]:
    return {
        "groupValue": value,
        "groupDisplayName": value,
        "currentValue": current,
        "remaining": remaining,
        "percentUsed": share,
        "departmentDeleted": deleted,
    }


def _per_model_budget(**over: Any) -> Dict[str, Any]:
    body = {
        "anomalyId": 238852,
        "metricType": "TOTAL_COST",
        "threshold": 999999.0,
        "window": {
            "start": "2026-12-01T00:00:00Z",
            "now": "2026-12-02T19:47:21.017879615Z",
            "endExpected": "2026-12-31T23:59:59.999999999Z",
        },
        "groups": [
            _group("claude-haiku-4-5", 0.0, 999999.0, 0.0),
            _group("claude-haiku-4-5-20251001", 0.000389, 999998.999611, 4e-10),
            _group("gemini-2.5-flash-lite", 0.0, 999999.0, 0.0),
            _group("gemini-3.1-flash-lite-image", 0.136766, 999998.863234, 1.368e-07),
            _group("gemini-3.5-flash-lite", 4.82e-05, 999998.9999518, 0.0),
            _group("gpt-4o", 1.25e-05, 999998.9999875, 0.0),
            _group("gpt-4o-mini", 0.0, 999999.0, 0.0),
            _group("gpt-4o-mini-2024-07-18", 0.0001134, 999998.9998866, 1e-10),
            _group("mcp-test-model-c6ded477-4d41-414d-8a8d-73238cfa840f", 0.0, 999999.0, 0.0),
            _group("us.anthropic.claude-haiku-4-5-20251001-v1:0", 0.00044, 999998.99956, 4e-10),
        ],
        "spendNotInAnyDepartment": None,
    }
    body.update(over)
    return body


@pytest.fixture
def client():
    mock = AsyncMock()
    mock._extract_embedded_data = MagicMock()
    mock._extract_pagination_info = MagicMock(return_value={})
    return mock


@pytest.fixture
def tools(client):
    alert_tools = AlertManagement()
    alert_tools.get_client = AsyncMock(return_value=client)
    return alert_tools


def _line(text: str, alert_id: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(f"- `{alert_id}`") or f"(`{alert_id}`)" in line)


async def _single(tools, client, body) -> str:
    client.get_anomaly_budget_progress = AsyncMock(return_value=body)
    result = await tools._handle_get_budget_progress(client, {"anomaly_id": "l3mMA6"})
    return _line(result[0].text, str(body.get("anomalyId")))


@pytest.mark.asyncio
async def test_the_captured_answer_reads_as_the_same_read_with_a_summary_does(tools, client):
    line = await _single(tools, client, _per_model_budget())

    assert "state unavailable" not in line
    assert line == PLATFORM_SUMMARY_LINE


@pytest.mark.asyncio
async def test_a_group_at_or_over_the_threshold_is_counted_and_sets_the_highest_share(tools, client):
    groups = [_group("gpt-4o", 120.0, -20.0, 1.2), _group("o3", 100.0, 0.0, 1.0), _group("o4", 10.0, 90.0, 0.1)]

    line = await _single(tools, client, _per_model_budget(threshold=100.0, groups=groups))

    assert line == (
        "- `238852` · metric TOTAL_COST · $230.00/$100.00 summed across groups"
        " · highest group 120% used (the figure the per-group alert uses)"
        " · 2 of 3 checked groups at or over the threshold"
    )


@pytest.mark.asyncio
async def test_a_deleted_departments_group_is_summed_but_never_checked(tools, client):
    groups = [_group("Sales", 500.0, -400.0, 5.0, deleted=True), _group("Eng", 40.0, 60.0, 0.4)]

    line = await _single(tools, client, _per_model_budget(threshold=100.0, groups=groups))

    assert line == (
        "- `238852` · metric TOTAL_COST · $540.00/$100.00 summed across groups"
        " · highest group 40% used (the figure the per-group alert uses)"
        " · 0 of 1 checked groups at or over the threshold"
        " · 2 groups, 1 of them deleted departments' groups that are never checked"
    )


@pytest.mark.asyncio
async def test_only_deleted_departments_groups_give_a_highest_share_of_zero_as_the_platform_does(tools, client):
    groups = [_group("Sales", 500.0, -400.0, 5.0, deleted=True), _group("Ops", 30.0, 70.0, 0.3, deleted=True)]

    line = await _single(tools, client, _per_model_budget(threshold=100.0, groups=groups))

    assert line == (
        "- `238852` · metric TOTAL_COST · $530.00/$100.00 summed across groups"
        " · highest group 0% used (the figure the per-group alert uses)"
        " · 0 of 0 checked groups at or over the threshold"
        " · 2 groups, 2 of them deleted departments' groups that are never checked"
    )


@pytest.mark.asyncio
async def test_the_highest_share_is_floored_at_zero_when_every_checked_spend_is_negative(tools, client):
    groups = [_group("gpt-4o", -5.0, 105.0, -0.05), _group("o3", -1.0, 101.0, -0.01)]

    line = await _single(tools, client, _per_model_budget(threshold=100.0, groups=groups))

    assert line == (
        "- `238852` · metric TOTAL_COST · -$6.00/$100.00 summed across groups"
        " · highest group 0% used (the figure the per-group alert uses)"
        " · 0 of 2 checked groups at or over the threshold"
    )


@pytest.mark.asyncio
async def test_an_answer_listing_no_groups_says_so_instead_of_summing_nothing(tools, client):
    line = await _single(tools, client, _per_model_budget(threshold=100.0, groups=[]))

    assert line == (
        "- `238852` · metric TOTAL_COST"
        " · no groups listed for this window, so there is no group spend to sum or check"
        " · threshold $100.00 per group"
    )


@pytest.mark.asyncio
async def test_a_zero_threshold_puts_no_group_over_and_gives_no_highest_share(tools, client):
    groups = [_group("gpt-4o", 0.0, None, None), _group("o3", 10.0, None, None)]

    line = await _single(tools, client, _per_model_budget(threshold=0.0, groups=groups))

    assert line == "- `238852` · metric TOTAL_COST · $10.00/$0.00 summed across groups · 0 of 2 checked groups at or over the threshold"


@pytest.mark.asyncio
async def test_a_threshold_that_is_not_a_number_is_not_added_up(tools, client):
    line = await _single(tools, client, _per_model_budget(threshold="100"))

    assert line == f"- `238852` — TOTAL_COST: {NO_FIGURES}"


@pytest.mark.asyncio
async def test_the_highest_share_comes_from_the_highest_groups_spend_when_its_share_is_missing(tools, client):
    groups = [_group("gpt-4o", 120.0, -20.0, None), _group("o3", 40.0, 60.0, 0.4)]

    line = await _single(tools, client, _per_model_budget(threshold=100.0, groups=groups))

    assert line == (
        "- `238852` · metric TOTAL_COST · $160.00/$100.00 summed across groups"
        " · highest group 120% used (the figure the per-group alert uses)"
        " · 1 of 2 checked groups at or over the threshold"
    )


@pytest.mark.asyncio
async def test_a_group_without_a_figure_is_not_added_up_and_the_line_says_why(tools, client):
    groups = [_group("gpt-4o", None, 0.0, 0.0), _group("o3", 10.0, 90.0, 0.1)]

    line = await _single(tools, client, _per_model_budget(threshold=100.0, groups=groups))

    assert line == f"- `238852` — TOTAL_COST: {NO_FIGURES}"


@pytest.mark.asyncio
async def test_the_platforms_summary_still_wins_over_the_groups(tools, client):
    summary = {"groupCount": 10, "groupsOverLimit": 0, "checkedGroupCount": 10,
               "worstPercentUsed": 1.368e-07, "totalCurrentValue": 0.1377691}
    body = _per_model_budget(groups=_per_model_budget()["groups"][:2], summary=summary)

    line = await _single(tools, client, body)

    assert line == PLATFORM_SUMMARY_LINE


@pytest.mark.asyncio
async def test_a_page_of_groups_without_a_summary_is_not_added_up(tools, client):
    body = _per_model_budget(groupPage={"size": 2, "totalElements": 10, "totalPages": 5, "number": 0})

    line = await _single(tools, client, body)

    assert line == f"- `238852` — TOTAL_COST: {NO_FIGURES}"


@pytest.mark.asyncio
async def test_a_portfolio_row_keeps_its_own_totals_over_its_top_groups(tools, client):
    row = _per_model_budget(
        alertId="l3mMA6", currentValue=0.1377691, percentUsed=0.0, groupCount=10, groupsOverLimit=0,
        worstPercentUsed=1.368e-07, groups=_per_model_budget()["groups"][:2],
    )
    client.get_budget_portfolio = AsyncMock(return_value={"_embedded": {}})
    client._extract_embedded_data = MagicMock(return_value=[row])

    result = await tools._handle_get_budget_portfolio(client, {"group_limit": 2})

    assert _line(result[0].text, "l3mMA6") == (
        "- `l3mMA6` · metric TOTAL_COST · $0.14/$999,999.00 summed across groups · 0% used summed across groups"
        " · highest group 0% used (the figure the per-group alert uses) · 0 of 10 groups at or over the threshold"
    )


@pytest.mark.asyncio
async def test_top_groups_beside_a_group_count_are_not_added_up_without_a_total(tools, client):
    body = _per_model_budget(groupCount=10, groups=_per_model_budget()["groups"][:2])

    line = await _single(tools, client, body)

    assert line == f"- `238852` — TOTAL_COST: {NO_FIGURES}"


@pytest.mark.asyncio
async def test_groups_beside_a_total_of_their_own_are_not_added_up(tools, client):
    body = _per_model_budget(currentValue=5.0, groups=_per_model_budget()["groups"][:2])

    line = await _single(tools, client, body)

    assert line == "- `238852` · metric TOTAL_COST · $5.00/$999,999.00"


def test_a_null_summed_total_reads_as_absent_not_as_the_budgets_own_spend():
    entry = _per_model_budget(threshold=100.0, currentValue=42.0)

    parts = _grouped_budget_summary_parts(entry, {"totalCurrentValue": None})

    assert parts[0] == "n/a/$100.00 summed across groups"


@pytest.mark.asyncio
async def test_an_entry_without_figures_says_why_it_is_unavailable(tools, client):
    client.get_budget_progress_bulk = AsyncMock(
        return_value={"items": [{"alertId": "d1", "metricType": "TOTAL_COST", "currentValue": None, "threshold": None}]}
    )

    result = await tools._handle_get_budget_progress(client, {"anomaly_ids": ["d1"]})

    assert _line(result[0].text, "d1") == f"- `d1` — TOTAL_COST: {NO_FIGURES}"


@pytest.mark.asyncio
async def test_the_group_page_schema_says_a_read_without_group_arguments_has_totals_too(tools):
    description = (await tools._get_input_schema())["properties"]["group_page"]["description"]

    assert "no totals" not in description
    assert "always gives the totals over every group" in description

