"""The first merge per coding tool on get_merged_prs, and the sync scope on get_pr_health (BACK-6895).

get_merged_prs asks the platform for firstMergedOnByVendor only when the caller
sets include_first_merged_on_by_vendor, and says what came back: the first day
per tool, that no tool is marked in the window, or that the platform returned
nothing. get_pr_health states the syncScope the report now carries, so counts
from a narrowed sync are not read as the whole organization's.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.revenium_mcp_server.common.error_handling import ToolError
from src.revenium_mcp_server.tools_decomposed.business_analytics_management import (
    BusinessAnalyticsManagement,
)

WINDOW = {"source": "github", "start_date": "2026-08-01", "end_date": "2026-08-31"}
HEALTH_WINDOW = {"source": "github", "start_date": "2026-05-17", "end_date": "2026-08-17"}

CONNECTED_SCOPE = {
    "source": "github",
    "connected": True,
    "credentialCount": 1,
    "deliveringCredentialCount": 1,
    "filterActive": False,
    "syncedRepositoryCount": None,
    "totalRepositoryCount": None,
    "repositoryBreakdownSupported": True,
    "unsupportedReason": None,
    "lastSyncedAt": None,
}

MERGED_REPORT = {
    "source": "github",
    "granularity": "window",
    "members": [{"platformLogin": "bob", "prsMerged": 5, "prsMergedWithCodingTool": 3}],
    "totalPrsMerged": 5,
    "totalPrsMergedWithCodingTool": 3,
    "totalPrsMergedByVendor": {"ClaudeCode": 3, "Cursor": 1},
    "historyStartDate": "2026-01-10",
    "syncScope": CONNECTED_SCOPE,
}

PR_HEALTH_REPORT = {
    "source": "github",
    "startDate": "2026-05-17",
    "endDate": "2026-08-17",
    "agingDays": 14,
    "rottingDays": 30,
    "totals": {"openPrs": 12, "draftPrs": 3, "agingPrs": 4, "rottingPrs": 2, "avgCostPerMergedPr": 12.5},
    "engineers": [],
    "oldest": [],
}


@pytest.fixture
def tool():
    with patch(
        "src.revenium_mcp_server.tools_decomposed.business_analytics_management.CHART_RENDERING_AVAILABLE",
        False,
    ):
        return BusinessAnalyticsManagement()


def _client(**payloads):
    client = MagicMock()
    for method, payload in payloads.items():
        setattr(client, method, AsyncMock(return_value=payload))
    return client


async def _text(tool, action, args, client):
    with patch.object(tool, "get_client", AsyncMock(return_value=client)):
        return (await tool.handle_action(action, args))[0].text


async def _refused(tool, action, args, client):
    with patch.object(tool, "get_client", AsyncMock(return_value=client)):
        with pytest.raises(ToolError) as exc:
            await tool.handle_action(action, args)
    return exc.value


class TestMergedPrsFirstMergePerCodingTool:
    @pytest.mark.asyncio
    async def test_the_flag_is_sent_to_the_client(self, tool):
        client = _client(get_vcs_prs=MERGED_REPORT)
        await _text(tool, "get_merged_prs", {**WINDOW, "include_first_merged_on_by_vendor": True}, client)
        assert client.get_vcs_prs.await_args.kwargs["include_first_merged_on_by_vendor"] is True

    @pytest.mark.asyncio
    async def test_without_the_flag_nothing_is_asked_for(self, tool):
        client = _client(get_vcs_prs=MERGED_REPORT)
        text = await _text(tool, "get_merged_prs", dict(WINDOW), client)
        assert client.get_vcs_prs.await_args.kwargs["include_first_merged_on_by_vendor"] is None
        assert "First merge per coding tool" not in text

    @pytest.mark.asyncio
    async def test_one_line_per_tool_with_its_first_day_in_the_window(self, tool):
        report = {**MERGED_REPORT, "firstMergedOnByVendor": {"Cursor": "2026-08-12", "ClaudeCode": "2026-08-04"}}
        text = await _text(
            tool, "get_merged_prs", {**WINDOW, "include_first_merged_on_by_vendor": True},
            _client(get_vcs_prs=report),
        )
        assert "**First merge per coding tool**" in text
        assert "first day in this window" in text
        assert "- ClaudeCode: 2026-08-04\n- Cursor: 2026-08-12" in text

    @pytest.mark.asyncio
    async def test_an_empty_map_says_no_tool_is_marked_in_the_window(self, tool):
        report = {**MERGED_REPORT, "firstMergedOnByVendor": {}}
        text = await _text(
            tool, "get_merged_prs", {**WINDOW, "include_first_merged_on_by_vendor": True},
            _client(get_vcs_prs=report),
        )
        assert "No merged pull request in this window is marked as made with a coding tool." in text

    @pytest.mark.asyncio
    async def test_a_platform_that_does_not_return_it_is_named_not_left_silent(self, tool):
        text = await _text(
            tool, "get_merged_prs", {**WINDOW, "include_first_merged_on_by_vendor": True},
            _client(get_vcs_prs=MERGED_REPORT),
        )
        assert "First merge per coding tool**: the platform did not return it" in text
        assert "None" not in text

    @pytest.mark.asyncio
    async def test_a_false_flag_reads_like_no_flag(self, tool):
        report = {**MERGED_REPORT, "firstMergedOnByVendor": {"ClaudeCode": "2026-08-04"}}
        text = await _text(
            tool, "get_merged_prs", {**WINDOW, "include_first_merged_on_by_vendor": False},
            _client(get_vcs_prs=report),
        )
        assert "First merge per coding tool" not in text

    @pytest.mark.asyncio
    async def test_refused_with_repository_grouping_which_never_fills_it(self, tool):
        client = _client(get_vcs_prs=MERGED_REPORT)
        error = await _refused(
            tool,
            "get_merged_prs",
            {**WINDOW, "group_by": "repository", "include_first_merged_on_by_vendor": True},
            client,
        )
        assert error.field == "include_first_merged_on_by_vendor"
        assert "group_by" in error.message
        client.get_vcs_prs.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_refused_when_the_window_is_wider_than_the_platform_allows(self, tool):
        client = _client(get_vcs_prs=MERGED_REPORT)
        error = await _refused(
            tool,
            "get_merged_prs",
            {"source": "github", "start_date": "2025-01-01", "end_date": "2026-01-03",
             "include_first_merged_on_by_vendor": True},
            client,
        )
        assert error.field == "end_date"
        assert "367" in error.message
        client.get_vcs_prs.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_widest_window_the_platform_accepts_is_read(self, tool):
        client = _client(get_vcs_prs=MERGED_REPORT)
        await _text(
            tool,
            "get_merged_prs",
            {"source": "github", "start_date": "2025-01-01", "end_date": "2026-01-02",
             "include_first_merged_on_by_vendor": True},
            client,
        )
        client.get_vcs_prs.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_wide_window_without_the_flag_stays_unbounded(self, tool):
        client = _client(get_vcs_prs=MERGED_REPORT)
        await _text(
            tool, "get_merged_prs", {"source": "github", "start_date": "2020-01-01", "end_date": "2026-08-31"},
            client,
        )
        client.get_vcs_prs.assert_awaited_once()


class TestPrHealthSyncScope:
    @pytest.mark.asyncio
    async def test_a_narrowed_sync_names_the_repositories_and_the_cost_basis_it_skews(self, tool):
        scope = {**CONNECTED_SCOPE, "filterActive": True, "syncedRepositoryCount": 4, "totalRepositoryCount": 30}
        text = await _text(
            tool, "get_pr_health", dict(HEALTH_WINDOW),
            _client(get_vcs_pr_health={**PR_HEALTH_REPORT, "syncScope": scope}),
        )
        assert "Repository filter active: 4 of 30 repositories are synced" in text
        assert "avgCostPerMergedPr" in text.split("Repository filter active", 1)[1].split("**Totals**", 1)[0]
        assert "reads higher" in text

    @pytest.mark.asyncio
    async def test_a_narrowed_sync_without_the_full_count_still_names_the_synced_ones(self, tool):
        scope = {**CONNECTED_SCOPE, "filterActive": True, "syncedRepositoryCount": 4}
        text = await _text(
            tool, "get_pr_health", dict(HEALTH_WINDOW),
            _client(get_vcs_pr_health={**PR_HEALTH_REPORT, "syncScope": scope}),
        )
        assert "Repository filter active: 4 repositories are synced" in text

    @pytest.mark.asyncio
    async def test_no_credential_is_stated_rather_than_read_as_an_empty_queue(self, tool):
        scope = {**CONNECTED_SCOPE, "connected": False, "credentialCount": 0}
        text = await _text(
            tool, "get_pr_health", dict(HEALTH_WINDOW),
            _client(get_vcs_pr_health={**PR_HEALTH_REPORT, "syncScope": scope}),
        )
        assert "**No VCS credential connected** for github" in text

    @pytest.mark.asyncio
    async def test_a_full_sync_adds_no_scope_warning(self, tool):
        text = await _text(
            tool, "get_pr_health", dict(HEALTH_WINDOW),
            _client(get_vcs_pr_health={**PR_HEALTH_REPORT, "syncScope": CONNECTED_SCOPE}),
        )
        assert "Repository filter active" not in text
        assert "No VCS credential" not in text

    @pytest.mark.asyncio
    async def test_a_missing_repository_breakdown_does_not_read_as_a_missing_report(self, tool):
        scope = {**CONNECTED_SCOPE, "unsupportedReason": "gitlab has no per-repository breakdown"}
        text = await _text(
            tool, "get_pr_health", dict(HEALTH_WINDOW),
            _client(get_vcs_pr_health={**PR_HEALTH_REPORT, "syncScope": scope}),
        )
        assert "Not available for this source" not in text
        assert "per-repository breakdown" not in text

    @pytest.mark.asyncio
    async def test_a_platform_without_sync_scope_reads_as_before(self, tool):
        text = await _text(
            tool, "get_pr_health", dict(HEALTH_WINDOW), _client(get_vcs_pr_health=PR_HEALTH_REPORT)
        )
        assert "Repository filter active" not in text
        assert "None" not in text
        assert "**Totals**" in text
