"""Tests for the manage_ai_insights tool (BACK-1455)."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.revenium_mcp_server.common.error_handling import ToolError


@pytest.mark.asyncio
async def test_list_investigators_action_returns_payload():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_investigators",
        new=AsyncMock(return_value=[
            {"id": "det1", "displayName": "Detector One",
             "category": "waste", "version": "1.0"},
        ]),
    ):
        result = await tool.handle_action("list_investigators", {})

    # Tool returns a list of MCP content items; verify the first chunk is text and contains the id.
    assert len(result) >= 1
    text_payload = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "det1" in text_payload


@pytest.mark.asyncio
async def test_get_run_uses_slim_true_by_default():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"id": "r1", "recommendationsSummary": []})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.get_recommendation_run",
        new=mock,
    ):
        await tool.handle_action("get_run", {"run_id": "r1"})

    mock.assert_awaited_once_with("r1", slim=True)


@pytest.mark.asyncio
async def test_get_run_honors_explicit_slim_false():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"id": "r1", "findingsJson": "[]"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.get_recommendation_run",
        new=mock,
    ):
        await tool.handle_action("get_run", {"run_id": "r1", "slim": False})

    mock.assert_awaited_once_with("r1", slim=False)


@pytest.mark.asyncio
async def test_get_run_missing_run_id_returns_validation_error():
    from src.revenium_mcp_server.common.error_handling import ToolError
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    with pytest.raises(ToolError) as exc:
        await tool.handle_action("get_run", {})
    assert "run_id" in exc.value.message.lower() or exc.value.field == "run_id"


@pytest.mark.asyncio
async def test_list_runs_uses_backend_response_when_under_one_page():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={
        "data": [{"runId": "r1"}, {"runId": "r2"}],
        "next_cursor": None,
    })
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_runs",
        new=mock,
    ):
        await tool.handle_action("list_runs", {"max_results": 50})

    assert mock.await_count == 1
    call = mock.await_args
    assert call.kwargs["limit"] == 50  # min(BACKEND_PAGE_LIMIT, 50)


@pytest.mark.asyncio
async def test_list_runs_auto_paginates_over_cursor():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    pages = [
        {"data": [{"runId": f"r{i}"} for i in range(100)], "next_cursor": "c1"},
        {"data": [{"runId": f"r{i}"} for i in range(100, 200)], "next_cursor": "c2"},
        {"data": [{"runId": f"r{i}"} for i in range(200, 250)], "next_cursor": None},
    ]
    mock = AsyncMock(side_effect=pages)
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_runs",
        new=mock,
    ):
        result = await tool.handle_action("list_runs", {"max_results": 250})

    assert mock.await_count == 3
    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "250" in text or "r249" in text


@pytest.mark.asyncio
async def test_list_runs_rejects_max_results_over_hard_cap():
    """Over-cap values are rejected pre-flight with the valid range — a
    silent clamp hid the constraint from the caller."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )
    from src.revenium_mcp_server.common.error_handling import ToolError
    tool = AIInsightsManagement()
    mock = AsyncMock()
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_runs",
        new=mock,
    ):
        with pytest.raises(ToolError) as exc:
            await tool.handle_action("list_runs", {"max_results": 5000})

    assert "1000" in exc.value.message
    assert "max_results" in exc.value.message
    mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_runs_stale_cursor_breaks_early():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    def stale_page(*_a, **_kw):
        return {"data": [{"runId": "x"}] * 5, "next_cursor": "stale"}

    mock = AsyncMock(side_effect=stale_page)
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_runs",
        new=mock,
    ):
        await tool.handle_action("list_runs", {"max_results": 1000})

    assert mock.await_count == 2


@pytest.mark.asyncio
async def test_list_runs_rejects_invalid_max_results_type():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    from src.revenium_mcp_server.common.error_handling import ToolError
    tool = AIInsightsManagement()
    with pytest.raises(ToolError) as exc:
        await tool.handle_action("list_runs", {"max_results": "abc"})
    assert "max_results" in exc.value.message
    assert "positive integer" in exc.value.message.lower()


@pytest.mark.asyncio
async def test_list_runs_rejects_nonpositive_max_results():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    from src.revenium_mcp_server.common.error_handling import ToolError
    tool = AIInsightsManagement()
    with pytest.raises(ToolError) as exc:
        await tool.handle_action("list_runs", {"max_results": 0})
    assert "max_results" in exc.value.message


@pytest.mark.asyncio
async def test_list_feedback_server_capped_page_is_flagged_ambiguous():
    """A cursorless page at the documented server cap (100) is ambiguous even
    when it is smaller than the requested limit: the backend may have capped
    the page, and comparing against the requested limit alone would declare
    the capped case provably complete."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"data": [{"id": f"f{i}"} for i in range(100)], "next_cursor": None})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=mock,
    ):
        result = await tool.handle_action("list_feedback", {"run_id": "r1", "max_results": 250})

    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert '"possibly_truncated": true' in text
    assert "may exist" in text.lower()


@pytest.mark.asyncio
async def test_list_feedback_small_partial_page_is_provably_complete():
    """Below both the requested limit and the documented cap, the page is
    provably complete and carries no ambiguity flag."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"data": [{"id": f"f{i}"} for i in range(40)], "next_cursor": None})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=mock,
    ):
        result = await tool.handle_action("list_feedback", {"run_id": "r1", "max_results": 250})

    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert '"possibly_truncated": false' in text
    assert "may exist" not in text.lower()


@pytest.mark.asyncio
async def test_list_feedback_stale_cursor_break_is_flagged_ambiguous():
    """A backend that repeats the same cursor strands the remaining items —
    that exit is ambiguous, not provably complete."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    pages = [
        {"data": [{"id": "f1"}], "next_cursor": "same"},
        {"data": [{"id": "f2"}], "next_cursor": "same"},
    ]
    mock = AsyncMock(side_effect=pages)
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=mock,
    ):
        result = await tool.handle_action("list_feedback", {"run_id": "r1", "max_results": 250})

    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert '"possibly_truncated": true' in text


@pytest.mark.asyncio
async def test_list_feedback_empty_page_after_a_cursor_is_end_of_results():
    """Resuming with a cursor onto an empty page means the listing ended, not
    that the run has no feedback — reporting "0 feedback items" there would be
    false for a run whose earlier pages returned items, and must not spend a
    run-existence lookup either."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    feedback = AsyncMock(return_value={"data": [], "next_cursor": None})
    run_lookup = AsyncMock(return_value={"id": "r1"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=feedback,
    ), patch(
        "src.revenium_mcp_server.client.ReveniumClient.get_recommendation_run",
        new=run_lookup,
    ):
        result = await tool.handle_action(
            "list_feedback", {"run_id": "r1", "cursor": "cont-123"}
        )

    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "has 0 feedback items" not in text
    assert "no further" in text.lower() or "end of" in text.lower()
    run_lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_feedback_resumes_from_a_supplied_cursor():
    """The next_cursor handed back on a budget stop must be consumable: the
    handler seeds the loop from an incoming cursor so a follow-up call
    resumes instead of silently restarting from the first page."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"data": [{"id": "f9"}], "next_cursor": None})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=mock,
    ):
        await tool.handle_action(
            "list_feedback", {"run_id": "r1", "max_results": 5, "cursor": "cont-123"}
        )

    assert mock.await_args.kwargs["cursor"] == "cont-123"


@pytest.mark.asyncio
async def test_list_feedback_budget_stop_exposes_next_cursor():
    """When the loop stops because max_results is reached while the backend
    still offers a cursor, the caller gets that cursor for continuation
    instead of an invisible cliff."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"data": [{"id": f"f{i}"} for i in range(5)], "next_cursor": "cont-123"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=mock,
    ):
        result = await tool.handle_action("list_feedback", {"run_id": "r1", "max_results": 5})

    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "cont-123" in text


@pytest.mark.asyncio
async def test_list_feedback_full_page_renders_truncation_caveat():
    """A cursorless page that comes back exactly at the requested limit is
    ambiguous — either the run has exactly that many items or the backend
    capped the page and dropped the tail with no cursor to recover it. The
    render must say so instead of presenting the count as complete."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"data": [{"id": f"f{i}"} for i in range(10)], "next_cursor": None})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=mock,
    ):
        result = await tool.handle_action("list_feedback", {"run_id": "r1", "max_results": 10})

    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "may exist" in text.lower() or "truncat" in text.lower()


@pytest.mark.asyncio
async def test_list_feedback_partial_page_has_no_truncation_caveat():
    """A page smaller than the requested limit is provably complete."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"data": [{"id": "f1"}], "next_cursor": None})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=mock,
    ):
        result = await tool.handle_action("list_feedback", {"run_id": "r1", "max_results": 10})

    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "may exist" not in text.lower()
    assert '"possibly_truncated": false' in text


@pytest.mark.asyncio
async def test_list_feedback_requests_full_remaining_limit():
    """The feedback endpoint is cursorless in practice (bare array), so the
    caller's max_results must reach it in the first request — capping at the
    100-item page size would silently truncate larger runs."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"data": [{"id": "f1"}], "next_cursor": None})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=mock,
    ):
        await tool.handle_action("list_feedback", {"run_id": "r1", "max_results": 250})

    assert mock.await_args.kwargs["limit"] == 250


@pytest.mark.asyncio
async def test_list_feedback_auto_paginates_for_a_run():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    pages = [
        {"data": [{"id": "f1"}, {"id": "f2"}], "next_cursor": "c"},
        {"data": [{"id": "f3"}], "next_cursor": None},
    ]
    mock = AsyncMock(side_effect=pages)
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=mock,
    ):
        await tool.handle_action("list_feedback", {"run_id": "r1", "max_results": 10})

    assert mock.await_count == 2
    for call in mock.await_args_list:
        assert call.args == ("r1",)


@pytest.mark.asyncio
async def test_list_feedback_survives_bare_array_wire_shape():
    """End-to-end through the real client method: the endpoint answers with a bare
    JSON array, which used to reach the handler's page.get("data", []) and raise
    AttributeError: 'list' object has no attribute 'get' for every run_id."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.get",
        new=AsyncMock(return_value=[{"id": "f1", "action": "implemented"}]),
    ):
        result = await tool.handle_action("list_feedback", {"run_id": "r1"})

    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "f1" in text
    assert "1 feedback item" in text


@pytest.mark.asyncio
async def test_list_feedback_single_page_stops_after_one_request():
    """A bare-array wire is inherently single-page (next_cursor always None); the
    pagination loop must terminate on the first response, not spin."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    feedback_mock = AsyncMock(return_value={
        "data": [{"id": "f1"}, {"id": "f2"}], "next_cursor": None,
    })
    run_mock = AsyncMock(return_value={"id": "r1"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=feedback_mock,
    ), patch(
        "src.revenium_mcp_server.client.ReveniumClient.get_recommendation_run",
        new=run_mock,
    ):
        result = await tool.handle_action("list_feedback", {"run_id": "r1"})

    assert feedback_mock.await_count == 1
    # Non-empty result: no existence check needed, so no extra upstream call.
    run_mock.assert_not_awaited()
    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "f1" in text and "f2" in text


@pytest.mark.asyncio
async def test_list_feedback_empty_confirms_run_exists_before_reporting_zero():
    """The endpoint returns 200 [] for an unknown run too, so an empty page alone
    cannot be reported as 'no feedback' — the run's existence is confirmed first."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    feedback_mock = AsyncMock(return_value={"data": [], "next_cursor": None})
    run_mock = AsyncMock(return_value={"id": "r1", "status": "completed"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=feedback_mock,
    ), patch(
        "src.revenium_mcp_server.client.ReveniumClient.get_recommendation_run",
        new=run_mock,
    ):
        result = await tool.handle_action("list_feedback", {"run_id": "r1"})

    run_mock.assert_awaited_once()
    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "exists" in text.lower()
    assert "0 feedback items" in text
    assert "r1" in text


@pytest.mark.asyncio
async def test_list_feedback_empty_for_unknown_run_renders_not_found():
    """Unknown run: the existence check surfaces the not-found instead of the
    misleading '0 feedback items' success render."""
    from src.revenium_mcp_server.client import ReveniumAPIError
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    feedback_mock = AsyncMock(return_value={"data": [], "next_cursor": None})
    err = ReveniumAPIError("run not found", status_code=404, code="NOT_FOUND")
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=feedback_mock,
    ), patch(
        "src.revenium_mcp_server.client.ReveniumClient.get_recommendation_run",
        new=AsyncMock(side_effect=err),
    ):
        with pytest.raises(ToolError) as exc_info:
            await tool.handle_action("list_feedback", {"run_id": "no-such-run"})

    text = exc_info.value.message
    assert "not found" in text.lower()
    assert "no-such-run" in text
    assert "0 feedback items" not in text


@pytest.mark.asyncio
async def test_list_feedback_empty_existence_check_reraises_non_not_found_error():
    """A non-not-found failure of the existence probe (e.g. auth) must not be
    laundered into an empty-result render — it propagates for isError:true."""
    from src.revenium_mcp_server.client import ReveniumAPIError
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    feedback_mock = AsyncMock(return_value={"data": [], "next_cursor": None})
    err = ReveniumAPIError("Unauthorized", status_code=401)
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_recommendation_feedback",
        new=feedback_mock,
    ), patch(
        "src.revenium_mcp_server.client.ReveniumClient.get_recommendation_run",
        new=AsyncMock(side_effect=err),
    ):
        with pytest.raises(ReveniumAPIError) as exc:
            await tool.handle_action("list_feedback", {"run_id": "r1"})

    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_list_feedback_missing_run_id_validation_error():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    from src.revenium_mcp_server.common.error_handling import ToolError
    tool = AIInsightsManagement()
    with pytest.raises(ToolError) as exc:
        await tool.handle_action("list_feedback", {})
    assert "run_id" in exc.value.message.lower() or exc.value.field == "run_id"


@pytest.mark.asyncio
async def test_trigger_run_passes_filters_to_client():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"runId": "r1", "status": "running"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.trigger_recommendation_run",
        new=mock,
    ):
        result = await tool.handle_action("trigger_run", {
            "period_start": "2026-01-01T00:00:00Z",
            "period_end":   "2026-01-31T23:59:59Z",
            "filter_agent": ["a"],
            "exclude_investigator_ids": ["x"],
        })

    mock.assert_awaited_once()
    call_kwargs = mock.await_args.kwargs
    assert call_kwargs["period_start"] == "2026-01-01T00:00:00Z"
    assert call_kwargs["period_end"] == "2026-01-31T23:59:59Z"
    assert call_kwargs["filter_agent"] == ["a"]
    assert call_kwargs["exclude_investigator_ids"] == ["x"]

    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "r1" in text


@pytest.mark.asyncio
async def test_trigger_run_missing_period_start_validation_error():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    from src.revenium_mcp_server.common.error_handling import ToolError
    tool = AIInsightsManagement()
    with pytest.raises(ToolError) as exc:
        await tool.handle_action("trigger_run", {
            "period_end": "2026-01-31T23:59:59Z",
        })
    assert "period_start" in exc.value.message.lower() or exc.value.field == "period_start"


@pytest.mark.asyncio
async def test_submit_feedback_passes_all_fields():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"id": "f1"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.submit_recommendation_feedback",
        new=mock,
    ):
        await tool.handle_action("submit_feedback", {
            "run_id": "r1",
            "recommendation_id": "rec1",
            "feedback_action": "implemented",
            "realized_savings": 42.5,
            "realized_savings_currency": "usd",
            "confidence_rating": 1,
        })

    call = mock.await_args
    # client signature: submit_recommendation_feedback(run_id, recommendation_id, action, *, ...)
    assert call.args == ("r1", "rec1", "implemented")
    assert call.kwargs["realized_savings"] == 42.5
    assert call.kwargs["realized_savings_currency"] == "usd"
    assert call.kwargs["confidence_rating"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_field", ["run_id", "recommendation_id", "feedback_action"])
async def test_submit_feedback_missing_required_field(missing_field):
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    from src.revenium_mcp_server.common.error_handling import ToolError
    tool = AIInsightsManagement()
    args = {
        "run_id": "r1",
        "recommendation_id": "rec1",
        "feedback_action": "implemented",
    }
    args.pop(missing_field)
    with pytest.raises(ToolError) as exc:
        await tool.handle_action("submit_feedback", args)
    assert missing_field in exc.value.message.lower() or exc.value.field == missing_field


@pytest.mark.asyncio
async def test_api_error_AI_RECOMMENDATIONS_DISABLED_raises_authorization_tool_error():
    """The disabled state is an authorization failure: it must propagate as a
    raised ToolError (isError:true envelope) carrying the friendly message and
    enablement suggestion, not render as success-shaped content."""
    from src.revenium_mcp_server.client import ReveniumAPIError
    from src.revenium_mcp_server.common.error_handling import ErrorCodes, ToolError
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    err = ReveniumAPIError(
        "AI recs disabled", status_code=403, code="AI_RECOMMENDATIONS_DISABLED",
    )
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_investigators",
        side_effect=err,
    ):
        with pytest.raises(ToolError) as exc:
            await tool.handle_action("list_investigators", {})

    assert "not enabled" in exc.value.message.lower()
    assert exc.value.error_code == ErrorCodes.API_AUTHORIZATION
    assert any("enable" in s.lower() for s in exc.value.suggestions)


@pytest.mark.asyncio
async def test_api_error_IDEMPOTENCY_BACKEND_UNAVAILABLE_yields_transient():
    from src.revenium_mcp_server.client import ReveniumAPIError
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    err = ReveniumAPIError(
        "MemoryDB down", status_code=503, code="IDEMPOTENCY_BACKEND_UNAVAILABLE",
    )
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.trigger_recommendation_run",
        side_effect=err,
    ):
        with pytest.raises(ToolError) as exc_info:
            await tool.handle_action("trigger_run", {
                "period_start": "2026-01-01T00:00:00Z",
                "period_end":   "2026-01-02T00:00:00Z",
            })

    text = exc_info.value.message
    assert "retry" in text.lower() or "temporarily" in text.lower()


@pytest.mark.asyncio
async def test_api_error_NOT_FOUND_yields_not_found():
    from src.revenium_mcp_server.client import ReveniumAPIError
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    err = ReveniumAPIError("run not found", status_code=404, code="NOT_FOUND")
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.get_recommendation_run",
        side_effect=err,
    ):
        with pytest.raises(ToolError) as exc_info:
            await tool.handle_action("get_run", {"run_id": "missing"})

    text = exc_info.value.message
    assert "not found" in text.lower()


@pytest.mark.asyncio
async def test_api_error_unknown_code_reraises():
    """A code with no bespoke RFC 7807 translation has no friendly render, so it
    must propagate out of handle_action for FastMCP to mark isError:true rather
    than be buried in success-shaped generic content text."""
    from src.revenium_mcp_server.client import ReveniumAPIError
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    err = ReveniumAPIError("weird", status_code=500, code="SOMETHING_NEW")
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_investigators",
        side_effect=err,
    ):
        with pytest.raises(ReveniumAPIError) as exc:
            await tool.handle_action("list_investigators", {})

    assert exc.value is err


@pytest.mark.asyncio
async def test_get_supported_actions_lists_all_six_endpoint_actions_and_meta():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    actions = await tool._get_supported_actions()
    for needed in (
        "trigger_run", "get_run", "list_runs",
        "submit_feedback", "list_feedback", "list_investigators",
        "get_capabilities", "get_examples", "get_agent_summary",
    ):
        assert needed in actions, f"missing action {needed}"


@pytest.mark.asyncio
async def test_get_capabilities_returns_payload():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    result = await tool.handle_action("get_capabilities", {})
    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "ai" in text.lower() or "insights" in text.lower()


@pytest.mark.asyncio
async def test_get_examples_mentions_trigger_run_and_polling():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    result = await tool.handle_action("get_examples", {})
    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "trigger_run" in text and "get_run" in text


@pytest.mark.asyncio
async def test_get_agent_summary_is_concise_and_mentions_polling_pattern():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    result = await tool.handle_action("get_agent_summary", {})
    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "poll" in text.lower() or "polling" in text.lower()


def test_ai_insights_is_published_as_a_read_tool_and_a_write_tool():
    from src.revenium_mcp_server.common.tool_surface import DOMAINS_BY_KEY

    assert DOMAINS_BY_KEY["manage_ai_insights"].public_names == (
        "get_ai_insights",
        "manage_ai_insights",
    )


@pytest.mark.asyncio
async def test_auth_failure_reraises_api_error():
    """A generic (auth) ReveniumAPIError with no RFC 7807 translation must
    propagate out of handle_action so FastMCP marks the envelope isError:true,
    not swallow it into generic content text."""
    from src.revenium_mcp_server.client import ReveniumAPIError
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    err = ReveniumAPIError("Unauthorized", status_code=401)
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_investigators",
        side_effect=err,
    ):
        with pytest.raises(ReveniumAPIError) as exc:
            await tool.handle_action("list_investigators", {})
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_tool_error_propagates():
    """A ToolError raised while handling an action must propagate, not be
    rendered as content text without isError:true."""
    from src.revenium_mcp_server.client import ReveniumAPIError  # noqa: F401
    from src.revenium_mcp_server.common.error_handling import (
        ErrorCodes,
        ToolError,
    )
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    boom = ToolError(message="unauthorized", error_code=ErrorCodes.API_AUTHORIZATION)
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.list_investigators",
        side_effect=boom,
    ):
        with pytest.raises(ToolError) as exc:
            await tool.handle_action("list_investigators", {})
    assert exc.value is boom


def test_business_profile_includes_manage_ai_insights():
    from src.revenium_mcp_server.tool_configuration.profiles import (
        PROFILE_DEFINITIONS, PROFILE_TOOL_COUNTS, validate_profile_definitions,
    )
    assert "manage_ai_insights" in PROFILE_DEFINITIONS["business"]
    assert PROFILE_TOOL_COUNTS["business"] == len(PROFILE_DEFINITIONS["business"])
    assert validate_profile_definitions() is True


@pytest.mark.asyncio
async def test_register_domain_dispatches_to_ai_insights_handler(monkeypatch):
    """_register_domain must reach the manage_ai_insights registration method."""
    from src.revenium_mcp_server.tool_configuration.config import ToolConfig
    from src.revenium_mcp_server.tool_configuration.registry import (
        ToolConfigurationRegistry,
    )

    config = ToolConfig()  # default profile = "business"
    registry = ToolConfigurationRegistry(config)

    called = {}

    async def fake_register_manage_ai_insights(mcp):
        called["yes"] = True

    monkeypatch.setattr(
        registry, "_register_manage_ai_insights",
        fake_register_manage_ai_insights, raising=False,
    )

    from unittest.mock import MagicMock
    from src.revenium_mcp_server.common.tool_surface import DOMAINS_BY_KEY

    await registry._register_domain(MagicMock(), DOMAINS_BY_KEY["manage_ai_insights"])
    assert called.get("yes") is True


@pytest.mark.asyncio
async def test_trigger_run_forwards_department_filter():
    """BACK-2757: a department-scoped run reaches the client as the two department kwargs."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"runId": "r1", "status": "running"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.trigger_recommendation_run",
        new=mock,
    ):
        await tool.handle_action("trigger_run", {
            "period_start": "2026-01-01T00:00:00Z",
            "period_end":   "2026-01-31T23:59:59Z",
            "filter_department_id": "173",
            "filter_include_descendants": False,
        })

    call_kwargs = mock.await_args.kwargs
    assert call_kwargs["filter_department_id"] == "173"
    assert call_kwargs["filter_include_descendants"] is False


@pytest.mark.asyncio
async def test_trigger_run_department_defaults_match_the_backend_contract():
    """Omitting the department filter runs tenant-wide, and descendants stay included."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    mock = AsyncMock(return_value={"runId": "r1", "status": "running"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.trigger_recommendation_run",
        new=mock,
    ):
        await tool.handle_action("trigger_run", {
            "period_start": "2026-01-01T00:00:00Z",
            "period_end":   "2026-01-31T23:59:59Z",
        })

    call_kwargs = mock.await_args.kwargs
    assert call_kwargs["filter_department_id"] == ""
    assert call_kwargs["filter_include_descendants"] is True


@pytest.mark.asyncio
async def test_input_schema_declares_department_filter_types():
    """The schema must type filter_department_id as a string, not an array.

    Agents copy the neighbouring array-typed filters; an array here would be
    rejected by the backend contract.
    """
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    schema = await AIInsightsManagement()._get_input_schema()
    props = schema["properties"]
    assert props["filter_department_id"]["type"] == "string"
    assert props["filter_include_descendants"]["type"] == "boolean"


@pytest.mark.asyncio
async def test_input_schema_points_at_the_department_lookup():
    """The id is not guessable, so the schema names the tool that resolves it."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    schema = await AIInsightsManagement()._get_input_schema()
    description = schema["properties"]["filter_department_id"]["description"]
    assert "list_departments" in description


@pytest.mark.asyncio
async def test_get_examples_documents_the_department_scoped_run():
    """A department-scoped run is only discoverable if the examples show it."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    result = await AIInsightsManagement().handle_action("get_examples", {})
    text = result[0].text if hasattr(result[0], "text") else str(result[0])
    assert "filter_department_id" in text
    assert "list_departments" in text


IGNORED_COST_DETECTOR_ARGUMENT = "filter_include_coding_assistants_for_cost_detectors"
IGNORED_COST_DETECTOR_FIELD = "filterIncludeCodingAssistantsForCostDetectors"
IGNORED_SWITCH_ARGUMENT = "filter_include_coding_assistants"
IGNORED_SWITCH_FIELD = "filterIncludeCodingAssistants"


def _assert_names_the_platform_rule(text: str) -> None:
    """The refusal quotes the snapshot's descriptions of the two ignored run fields."""
    assert f"Field '{IGNORED_SWITCH_ARGUMENT}' has no effect on trigger_run" in text
    assert "accepts filterIncludeCodingAssistants for compatibility and ignores it" in text
    assert "From platform release 2.30.0, Insights covers app and agent spend" in text
    assert "except assistant calls billed per call through a cloud provider" in text
    assert "coding-assistant savings are on Priorities and each assistant's page" in text
    assert "Nothing was sent or changed." in text
    assert "filter_include_descendants" not in text


def _recording_client(monkeypatch, captured: dict):
    from unittest.mock import MagicMock

    from src.revenium_mcp_server.auth import AuthConfig
    from src.revenium_mcp_server.client import ReveniumClient

    # Config auto-discovery (an unset app URL, or the first import of the
    # onboarding defaults) calls the platform with whatever key the
    # developer's shell exports; without a key it makes no call.
    monkeypatch.setenv("REVENIUM_APP_BASE_URL", "https://example.invalid")
    monkeypatch.delenv("REVENIUM_API_KEY", raising=False)
    client = ReveniumClient(auth_config=AuthConfig(
        api_key="hak_test_abcd1234",
        team_id="team_1",
        base_url="https://example.invalid",
    ))

    async def fake_request(method, url, params=None, json=None, headers=None):
        captured["body"] = json
        captured["params"] = params
        resp = MagicMock()
        resp.status_code = 202
        resp.content = b'{"runId":"r1","status":"running"}'
        resp.json = MagicMock(return_value={"runId": "r1", "status": "running"})
        resp.is_success = True
        resp.headers = {"content-type": "application/json"}
        return resp

    monkeypatch.setattr(client.client, "request", fake_request)
    return client


@pytest.mark.asyncio
async def test_trigger_run_never_sends_the_ignored_cost_detector_filter(monkeypatch):
    """BACK-3957: the platform ignores the cost-detector switch, so the run body omits it."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    captured: dict = {}
    tool = AIInsightsManagement()
    client = _recording_client(monkeypatch, captured)
    with patch.object(tool, "get_client", new=AsyncMock(return_value=client)):
        await tool.handle_action("trigger_run", {
            "period_start": "2026-01-01T00:00:00Z",
            "period_end":   "2026-01-31T23:59:59Z",
        })

    assert IGNORED_COST_DETECTOR_FIELD not in captured["body"]


@pytest.mark.asyncio
@pytest.mark.parametrize("omitted", [{}, {IGNORED_SWITCH_ARGUMENT: None}, {IGNORED_SWITCH_ARGUMENT: "  "}])
async def test_trigger_run_without_the_switch_sends_no_coding_assistant_field(monkeypatch, omitted):
    """BACK-7588: the platform ignores filterIncludeCodingAssistants from 2.30.0, so the body omits it."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    captured: dict = {}
    tool = AIInsightsManagement()
    client = _recording_client(monkeypatch, captured)
    with patch.object(tool, "get_client", new=AsyncMock(return_value=client)):
        result = await tool.handle_action("trigger_run", {**_RUN_PERIOD, **omitted})

    assert "Analysis run triggered: r1" in result[0].text
    assert IGNORED_SWITCH_FIELD not in captured["body"]
    assert IGNORED_COST_DETECTOR_FIELD not in captured["body"]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [True, False, "false", "maybe"])
async def test_trigger_run_refuses_the_ignored_switch_with_the_platform_rule(value):
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    mock = AsyncMock(return_value={"runId": "r1", "status": "running"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.trigger_recommendation_run",
        new=mock,
    ):
        with pytest.raises(ToolError) as refusal:
            await AIInsightsManagement().handle_action(
                "trigger_run", {**_RUN_PERIOD, IGNORED_SWITCH_ARGUMENT: value}
            )

    _assert_names_the_platform_rule(refusal.value.message)
    assert refusal.value.field == IGNORED_SWITCH_ARGUMENT
    mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_input_schema_does_not_offer_the_ignored_cost_detector_filter():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    props = (await AIInsightsManagement()._get_input_schema())["properties"]
    assert IGNORED_COST_DETECTOR_ARGUMENT not in props


@pytest.mark.asyncio
async def test_capabilities_neither_offer_the_ignored_switch_nor_hide_what_a_run_covers():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    props = (await tool._get_input_schema())["properties"]
    *answer, parameter_reference = await tool.handle_action("get_capabilities", {})
    capabilities = "\n".join(item.text for item in answer)
    examples = (await tool.handle_action("get_examples", {}))[0].text

    assert IGNORED_SWITCH_ARGUMENT not in props
    assert IGNORED_SWITCH_ARGUMENT not in parameter_reference.text
    assert IGNORED_SWITCH_ARGUMENT not in examples
    assert f'"{IGNORED_SWITCH_ARGUMENT}": "Refused by trigger_run: the platform accepts' in capabilities
    for text in (capabilities, examples):
        assert "except assistant calls billed per call through a cloud provider" in text
        assert "coding-assistant savings are on Priorities and each assistant's page" in text


async def _registered_insights_server():
    from fastmcp import FastMCP

    from src.revenium_mcp_server.tool_configuration.config import ToolConfig
    from src.revenium_mcp_server.tool_configuration.registry import (
        ToolConfigurationRegistry,
    )

    mcp = FastMCP("back-3957")
    registry = ToolConfigurationRegistry(
        tool_config=ToolConfig.create_for_testing(profile="business")
    )
    await registry._register_manage_ai_insights(mcp)
    return mcp


_RUN_PERIOD = {
    "period_start": "2026-01-01T00:00:00Z",
    "period_end":   "2026-01-31T23:59:59Z",
}


@pytest.mark.asyncio
async def test_registered_tool_does_not_accept_the_ignored_cost_detector_filter():
    """FastMCP validates calls against the closure signature, not the input schema."""
    mcp = await _registered_insights_server()
    tools = {tool.name: tool for tool in await mcp.list_tools(run_middleware=False)}
    properties = tools["manage_ai_insights"].parameters["properties"]

    assert IGNORED_COST_DETECTOR_ARGUMENT not in properties


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {**_RUN_PERIOD, IGNORED_SWITCH_ARGUMENT: True},
        {**_RUN_PERIOD, IGNORED_SWITCH_ARGUMENT: False},
        {"params": {**_RUN_PERIOD, IGNORED_SWITCH_ARGUMENT: True}},
        {"params": {**_RUN_PERIOD, IGNORED_SWITCH_ARGUMENT: "false"}},
    ],
    ids=["top-level-true", "top-level-false", "params-true", "params-false-text"],
)
async def test_registered_tool_refuses_the_ignored_switch_with_the_platform_rule(arguments):
    """BACK-7588: a caller who still sends the switch learns why, not just that the name is unknown."""
    from fastmcp import Client
    from fastmcp.exceptions import ToolError as FastMCPToolError

    mcp = await _registered_insights_server()
    mock = AsyncMock(return_value={"runId": "r1", "status": "running"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.trigger_recommendation_run",
        new=mock,
    ):
        async with Client(mcp) as client:
            with pytest.raises(FastMCPToolError) as refusal:
                await client.call_tool("manage_ai_insights", {"action": "trigger_run", **arguments})

    _assert_names_the_platform_rule(str(refusal.value))
    mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_listed_tool_descriptions_say_what_a_run_covers():
    """BACK-7588: a client choosing from list_tools learns a run leaves coding-assistant spend out."""
    mcp = await _registered_insights_server()
    tools = {tool.name: tool for tool in await mcp.list_tools(run_middleware=False)}

    for name in ("manage_ai_insights", "get_ai_insights"):
        description = tools[name].description
        assert "From platform release 2.30.0, Insights covers app and agent spend" in description, name
        assert "except assistant calls billed per call through a cloud provider" in description, name
        assert "coding-assistant savings are on Priorities and each assistant's page" in description, name


@pytest.mark.asyncio
async def test_reading_a_run_still_tolerates_the_ignored_switch():
    """Only trigger_run ever took the switch; the read actions keep ignoring it as before."""
    from fastmcp import Client

    mcp = await _registered_insights_server()
    mock = AsyncMock(return_value={"id": "r1", "recommendationsSummary": []})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.get_recommendation_run",
        new=mock,
    ):
        async with Client(mcp) as client:
            result = await client.call_tool("get_ai_insights", {
                "action": "get_run",
                "params": {"run_id": "r1", IGNORED_SWITCH_ARGUMENT: True},
            })

    assert not result.is_error
    mock.assert_awaited_once_with("r1", slim=True)


@pytest.mark.asyncio
async def test_top_level_cost_detector_filter_is_rejected_before_any_run():
    from fastmcp import Client
    from fastmcp.exceptions import ToolError as FastMCPToolError

    mcp = await _registered_insights_server()
    mock = AsyncMock(return_value={"runId": "r1", "status": "running"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.trigger_recommendation_run",
        new=mock,
    ):
        async with Client(mcp) as client:
            with pytest.raises(FastMCPToolError, match=IGNORED_COST_DETECTOR_ARGUMENT):
                await client.call_tool("manage_ai_insights", {
                    "action": "trigger_run",
                    **_RUN_PERIOD,
                    IGNORED_COST_DETECTOR_ARGUMENT: True,
                })

    mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_cost_detector_filter_inside_params_is_rejected_before_any_run():
    """BACK-5151: params is held to the same declared names as the top level."""
    from fastmcp import Client
    from fastmcp.exceptions import ToolError as FastMCPToolError

    mcp = await _registered_insights_server()
    mock = AsyncMock(return_value={"runId": "r1", "status": "running"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.trigger_recommendation_run",
        new=mock,
    ):
        async with Client(mcp) as client:
            with pytest.raises(FastMCPToolError, match=f"'{IGNORED_COST_DETECTOR_ARGUMENT}' inside params"):
                await client.call_tool("manage_ai_insights", {
                    "action": "trigger_run",
                    "params": {**_RUN_PERIOD, IGNORED_COST_DETECTOR_ARGUMENT: True},
                })

    mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_slim_false_text_inside_params_reads_the_full_run(monkeypatch):
    """BACK-4667: the thin schema steers slim into params, where it arrives as text."""
    from fastmcp import Client

    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    captured: dict = {}
    recording_client = _recording_client(monkeypatch, captured)
    mcp = await _registered_insights_server()
    with patch.object(
        AIInsightsManagement, "get_client", new=AsyncMock(return_value=recording_client)
    ):
        async with Client(mcp) as client:
            result = await client.call_tool("get_ai_insights", {
                "action": "get_run",
                "params": {"run_id": "r1", "slim": "false"},
            })

    assert not result.is_error
    assert "slim" not in captured["params"]
    assert "slim=False" in result.content[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "expected"), [("false", False), ("TRUE", True)])
async def test_yes_no_text_inside_params_reaches_the_run_body_as_booleans(
    monkeypatch, text, expected
):
    from fastmcp import Client

    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    captured: dict = {}
    recording_client = _recording_client(monkeypatch, captured)
    mcp = await _registered_insights_server()
    with patch.object(
        AIInsightsManagement, "get_client", new=AsyncMock(return_value=recording_client)
    ):
        async with Client(mcp) as client:
            await client.call_tool("manage_ai_insights", {
                "action": "trigger_run",
                "params": {
                    **_RUN_PERIOD,
                    "filter_include_descendants": text,
                },
            })

    assert captured["body"]["filterIncludeDescendants"] is expected


@pytest.mark.asyncio
async def test_unreadable_slim_text_is_refused_before_any_read(monkeypatch):
    from fastmcp import Client
    from fastmcp.exceptions import ToolError as FastMCPToolError

    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    captured: dict = {}
    recording_client = _recording_client(monkeypatch, captured)
    mcp = await _registered_insights_server()
    with patch.object(
        AIInsightsManagement, "get_client", new=AsyncMock(return_value=recording_client)
    ):
        async with Client(mcp) as client:
            with pytest.raises(FastMCPToolError, match="slim"):
                await client.call_tool("get_ai_insights", {
                    "action": "get_run",
                    "params": {"run_id": "r1", "slim": "maybe"},
                })

    assert "params" not in captured


@pytest.mark.asyncio
async def test_get_run_reads_slim_text_in_the_handler():
    """Direct callers skip the registry closure, so the handler does the reading."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    mock = AsyncMock(return_value={"id": "r1", "findingsJson": "[]"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.get_recommendation_run",
        new=mock,
    ):
        await AIInsightsManagement().handle_action(
            "get_run", {"run_id": "r1", "slim": "false"}
        )

    mock.assert_awaited_once_with("r1", slim=False)


@pytest.mark.asyncio
async def test_blank_slim_counts_as_omitted():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    mock = AsyncMock(return_value={"id": "r1", "recommendationsSummary": []})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.get_recommendation_run",
        new=mock,
    ):
        await AIInsightsManagement().handle_action("get_run", {"run_id": "r1", "slim": ""})

    mock.assert_awaited_once_with("r1", slim=True)


@pytest.mark.asyncio
async def test_blank_run_bounds_count_as_omitted(monkeypatch):
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    captured: dict = {}
    tool = AIInsightsManagement()
    client = _recording_client(monkeypatch, captured)
    with patch.object(tool, "get_client", new=AsyncMock(return_value=client)):
        await tool.handle_action("list_runs", {"since": "", "until": "  "})

    assert "since" not in captured["params"]
    assert "until" not in captured["params"]


async def _list_runs_through_the_registered_tool(monkeypatch, params: dict) -> dict:
    from fastmcp import Client

    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    captured: dict = {}
    recording_client = _recording_client(monkeypatch, captured)
    mcp = await _registered_insights_server()
    with patch.object(
        AIInsightsManagement, "get_client", new=AsyncMock(return_value=recording_client)
    ):
        async with Client(mcp) as client:
            await client.call_tool(
                "get_ai_insights", {"action": "list_runs", "params": params}
            )
    return captured["params"]


@pytest.mark.asyncio
async def test_list_runs_until_a_calendar_day_covers_that_whole_day(monkeypatch):
    """BACK-4667: the platform reads a bare day as its first instant, dropping that day's runs."""
    sent = await _list_runs_through_the_registered_tool(
        monkeypatch, {"since": "2026-10-01", "until": "2026-10-14"}
    )

    assert sent["since"] == "2026-10-01T00:00:00.000Z"
    assert sent["until"] == "2026-10-14T23:59:59.999Z"


@pytest.mark.asyncio
@pytest.mark.parametrize(("until", "expected"), [
    ("2026-10-14T23:59:59.999Z", "2026-10-14T23:59:59.999Z"),
    ("2026-10-14T12:00:00+02:00", "2026-10-14T10:00:00.000Z"),
    ("2026-10-14T18:00:00", "2026-10-14T18:00:00.000Z"),
])
async def test_list_runs_sends_a_time_as_the_same_utc_instant(monkeypatch, until, expected):
    sent = await _list_runs_through_the_registered_tool(monkeypatch, {"until": until})

    assert sent["until"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("arguments", "expected_field"), [
    ({"until": "garbage"}, "until"),
    ({"since": "nope"}, "since"),
    ({"since": "2026-10-15", "until": "2026-10-14"}, "since"),
])
async def test_list_runs_refuses_an_unreadable_bound_before_any_read(
    monkeypatch, arguments, expected_field
):
    from src.revenium_mcp_server.common.error_handling import ToolError
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    tool = AIInsightsManagement()
    get_client = AsyncMock(return_value=_recording_client(monkeypatch, {}))
    with patch.object(tool, "get_client", new=get_client):
        with pytest.raises(ToolError) as exc:
            await tool.handle_action("list_runs", arguments)

    assert exc.value.field == expected_field
    assert str(exc.value.message).startswith(expected_field)
    get_client.assert_not_awaited()


@pytest.mark.asyncio
async def test_input_schema_states_the_run_bound_formats():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )
    from src.revenium_mcp_server.tools_decomposed.unified_tool_base import (
        _PARAMETER_DESCRIPTION_MAX,
    )

    props = (await AIInsightsManagement()._get_input_schema())["properties"]
    since = props["since"].get("description", "")
    until = props["until"].get("description", "")

    for description in (since, until):
        assert 0 < len(description) <= _PARAMETER_DESCRIPTION_MAX
        assert "yyyy-MM-dd" in description
        assert "UTC" in description
    assert "whole day" in until


@pytest.mark.asyncio
async def test_list_runs_refusal_reaches_the_caller_with_the_field_detail(monkeypatch):
    """The analytics service names the refused field, the value and the accepted
    values; that detail must reach the caller in the raised error, after the
    same sanitising the tool execution layer applies."""
    import json as json_lib
    from unittest.mock import MagicMock

    from src.revenium_mcp_server.client import ReveniumAPIError
    from src.revenium_mcp_server.log_context import sanitize_error_message
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    statuses = ["running", "completed", "partial", "failed", "cancelled"]
    problem_body = {
        "type": "about:blank",
        "title": "Validation Error",
        "status": 400,
        "detail": "Invalid input",
        "code": "VALIDATION_ERROR",
        "errors": [{
            "received": "BOGUS",
            "code": "invalid_enum_value",
            "options": statuses,
            "path": ["status"],
            "message": "Invalid enum value.",
        }],
    }
    client = _recording_client(monkeypatch, {})
    sent: dict = {}

    async def refusing_request(method, url, params=None, json=None, headers=None):
        sent["params"] = params
        resp = MagicMock()
        resp.status_code = 400
        resp.content = json_lib.dumps(problem_body).encode()
        resp.text = json_lib.dumps(problem_body)
        resp.reason_phrase = "Bad Request"
        resp.headers = {"content-type": "application/problem+json"}
        resp.is_success = False
        resp.json = MagicMock(return_value=problem_body)
        return resp

    monkeypatch.setattr(client.client, "request", refusing_request)
    tool = AIInsightsManagement()
    with patch.object(tool, "get_client", new=AsyncMock(return_value=client)):
        with pytest.raises(ReveniumAPIError) as exc:
            await tool.handle_action("list_runs", {"status": "BOGUS"})

    assert sent["params"]["status"] == "BOGUS"
    caller_text = sanitize_error_message(str(exc.value))
    assert "status" in caller_text
    assert "BOGUS" in caller_text
    assert "running, completed, partial, failed, cancelled" in caller_text


async def _trigger_run_periods(period_start, period_end):
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    trigger = AsyncMock(return_value={"runId": "r1", "status": "running"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.trigger_recommendation_run",
        new=trigger,
    ):
        await AIInsightsManagement().handle_action(
            "trigger_run", {"period_start": period_start, "period_end": period_end}
        )
    sent = trigger.await_args.kwargs
    return sent["period_start"], sent["period_end"]


@pytest.mark.asyncio
async def test_trigger_run_period_end_given_as_a_day_covers_that_whole_day():
    """BACK-4734: the platform reads a bare day as its first instant, dropping the last day."""
    sent = await _trigger_run_periods("2026-01-01", "2026-01-31")

    assert sent == ("2026-01-01T00:00:00.000Z", "2026-01-31T23:59:59.999Z")


@pytest.mark.asyncio
@pytest.mark.parametrize(("period_start", "period_end"), [
    ("2026-01-01T00:00:00Z", "2026-01-31T23:59:59Z"),
    ("2026-01-01T06:00:00+02:00", "2026-01-31T18:30:00-05:00"),
])
async def test_trigger_run_sends_a_full_timestamp_unchanged(period_start, period_end):
    sent = await _trigger_run_periods(period_start, period_end)

    assert sent == (period_start, period_end)


@pytest.mark.asyncio
async def test_trigger_run_refuses_two_days_more_than_ninety_days_apart_before_the_call():
    """BACK-4734: both whole days are now sent, so 2026-01-01..2026-04-01 is 91 days, past the platform's cap."""
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    trigger = AsyncMock(return_value={"runId": "r1", "status": "running"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.trigger_recommendation_run",
        new=trigger,
    ), pytest.raises(ToolError) as exc:
        await AIInsightsManagement().handle_action(
            "trigger_run", {"period_start": "2026-01-01", "period_end": "2026-04-01"}
        )

    trigger.assert_not_awaited()
    assert exc.value.field == "period_end"
    assert "91 days" in exc.value.message
    assert any("2026-03-31" in suggestion for suggestion in exc.value.suggestions)


@pytest.mark.asyncio
async def test_trigger_run_sends_two_days_ninety_days_apart_both_included():
    sent = await _trigger_run_periods("2026-01-01", "2026-03-31")

    assert sent == ("2026-01-01T00:00:00.000Z", "2026-03-31T23:59:59.999Z")


@pytest.mark.asyncio
async def test_trigger_run_accepts_single_digit_month_and_day_as_whole_days():
    """2026-1-1 passes the day check, so the 90-day span check must read it the same way."""
    sent = await _trigger_run_periods("2026-1-1", "2026-1-31")

    assert sent == ("2026-01-01T00:00:00.000Z", "2026-01-31T23:59:59.999Z")


@pytest.mark.asyncio
async def test_trigger_run_refuses_single_digit_days_more_than_ninety_days_apart():
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    trigger = AsyncMock(return_value={"runId": "r1", "status": "running"})
    with patch(
        "src.revenium_mcp_server.client.ReveniumClient.trigger_recommendation_run",
        new=trigger,
    ), pytest.raises(ToolError) as exc:
        await AIInsightsManagement().handle_action(
            "trigger_run", {"period_start": "2026-1-1", "period_end": "2026-4-1"}
        )

    trigger.assert_not_awaited()
    assert "91 days" in exc.value.message


UNPAIRED_PLATFORM = "https://api.staging.example.invalid"


def _unpaired_client_answering(monkeypatch, status, problem):
    """A real client whose analytics reads go to the production analytics host
    because its non-production platform has no known pairing."""
    import httpx

    from src.revenium_mcp_server.auth import AuthConfig
    from src.revenium_mcp_server.client import ReveniumClient
    from src.revenium_mcp_server.endpoint_registry import DEFAULT_APP_BASE_URL

    monkeypatch.delenv("REVENIUM_API_KEY", raising=False)
    monkeypatch.delenv("REVENIUM_APP_BASE_URL", raising=False)
    monkeypatch.setenv("REVENIUM_BASE_URL", UNPAIRED_PLATFORM)
    client = ReveniumClient(auth_config=AuthConfig(
        api_key="hak_test_abcd1234", team_id="team_1", base_url=UNPAIRED_PLATFORM,
    ))
    assert client._get_app_base_url() == DEFAULT_APP_BASE_URL
    response = httpx.Response(
        status,
        json={"type": "about:blank", "title": "Refused", "status": status, **problem},
        headers={"content-type": "application/problem+json"},
        request=httpx.Request("GET", DEFAULT_APP_BASE_URL),
    )
    monkeypatch.setattr(client.client, "request", AsyncMock(return_value=response))
    return client


async def _unpaired_failure(monkeypatch, status, problem, action, arguments):
    from src.revenium_mcp_server.tools_decomposed.ai_insights_management import (
        AIInsightsManagement,
    )

    client = _unpaired_client_answering(monkeypatch, status, problem)
    tool = AIInsightsManagement()
    with patch.object(tool, "get_client", new=AsyncMock(return_value=client)):
        with pytest.raises(Exception) as exc:
            await tool.handle_action(action, arguments)
    return exc.value


class TestProblemCodesFromAnUnpairedAnalyticsHost:
    """A problem naming its own code reached a handler on the analytics host, so the
    tool's code mapping still applies when the platform has no known analytics pairing."""

    @pytest.mark.asyncio
    async def test_a_disabled_feature_is_still_an_authorization_failure(self, monkeypatch):
        from src.revenium_mcp_server.common.error_handling import ErrorCodes

        error = await _unpaired_failure(
            monkeypatch, 403,
            {"detail": "AI recommendations is disabled.", "code": "AI_RECOMMENDATIONS_DISABLED"},
            "list_investigators", {},
        )

        assert isinstance(error, ToolError)
        assert error.message == "AI recommendations is not enabled for this team."
        assert error.error_code == ErrorCodes.API_AUTHORIZATION
        assert "REVENIUM_APP_BASE_URL" not in error.message

    @pytest.mark.asyncio
    async def test_a_missing_run_is_still_not_found(self, monkeypatch):
        from src.revenium_mcp_server.common.error_handling import ErrorCodes

        error = await _unpaired_failure(
            monkeypatch, 404, {"detail": "Run missing not found", "code": "NOT_FOUND"},
            "get_run", {"run_id": "missing"},
        )

        assert isinstance(error, ToolError)
        assert error.error_code == ErrorCodes.RESOURCE_NOT_FOUND
        assert error.message == "Run missing not found"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status, problem",
        [
            (404, {"detail": "Not Found"}),
            (403, {"detail": "Not Found"}),
            (401, {"detail": "Not Found", "code": "UNAUTHORIZED"}),
            (403, {"detail": "Not Found", "code": "FORBIDDEN"}),
        ],
        ids=["404 no code", "403 no code", "401 UNAUTHORIZED", "403 FORBIDDEN"],
    )
    async def test_a_codeless_or_credential_refusal_carries_the_configuration_fix(
        self, monkeypatch, status, problem
    ):
        from src.revenium_mcp_server.client import ReveniumAPIError

        error = await _unpaired_failure(
            monkeypatch, status, problem, "get_run", {"run_id": "missing"},
        )

        assert isinstance(error, ReveniumAPIError)
        assert not isinstance(error, ToolError)
        assert error.blames_unpaired_analytics_host
        assert "set REVENIUM_APP_BASE_URL" in error.message
        assert error.platform_message == "Not Found"
