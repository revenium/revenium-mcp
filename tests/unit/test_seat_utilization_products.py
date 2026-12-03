"""Per-product activity on get_seat_utilization (BACK-6897).

A census day can carry products: active people per Claude product (chat,
claude_code, ...), each over the day, 7 days and the vendor's monthly window for
that product. A day read without the breakdown has none, and an older platform
sends no products key at all; both read as before.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.revenium_mcp_server.common.error_handling import ToolError
from src.revenium_mcp_server.tools_decomposed.business_analytics_management import (
    BusinessAnalyticsManagement,
)

RANGE = {"from_date": "2026-08-01", "to_date": "2026-08-03"}

DAY_COUNTS = {
    "seatsPaid": 1500,
    "seatsUsed": 900,
    "pendingInvites": 12,
    "dailyActive": 310,
    "weeklyActive": 640,
    "monthlyActive": 900,
}


@pytest.fixture
def tool():
    with patch(
        "src.revenium_mcp_server.tools_decomposed.business_analytics_management.CHART_RENDERING_AVAILABLE",
        False,
    ):
        return BusinessAnalyticsManagement()


async def _census(tool, days):
    client = MagicMock()
    client.get_seat_utilization = AsyncMock(return_value={"days": days, "censusState": "READ"})
    with patch.object(tool, "get_client", AsyncMock(return_value=client)):
        return (await tool.handle_action("get_seat_utilization", dict(RANGE)))[0].text


def _day_section(text, date):
    return text.split(f"**{date}**", 1)[1].split("\n- **", 1)[0]


class TestSeatUtilizationProducts:
    @pytest.mark.asyncio
    async def test_each_product_gets_its_own_line_and_a_day_without_products_gets_none(self, tool):
        text = await _census(tool, [
            {
                "date": "2026-08-01",
                **DAY_COUNTS,
                "products": {
                    "claude_code": {"daily": 120, "weekly": 260, "monthly": 410, "entitled": None},
                    "chat": {"daily": 200, "weekly": 500, "monthly": 1200},
                },
            },
            {"date": "2026-08-02", **DAY_COUNTS},
        ])
        first_day = _day_section(text, "2026-08-01")
        assert "    - chat: daily 200, weekly 500, monthly 1,200\n" in first_day
        assert "    - claude_code: daily 120, weekly 260, monthly 410" in first_day
        assert "entitled" not in first_day
        assert "by Claude product" not in _day_section(text, "2026-08-02")

    @pytest.mark.asyncio
    async def test_monthly_is_explained_as_the_vendor_window_per_product(self, tool):
        text = await _census(tool, [
            {"date": "2026-08-01", **DAY_COUNTS, "products": {"chat": {"daily": 1, "weekly": 2, "monthly": 3}}},
        ])
        assert "28 for claude_tag and chat_cowork_unified" in text

    @pytest.mark.asyncio
    async def test_entitled_is_shown_when_the_vendor_reports_it(self, tool):
        text = await _census(tool, [
            {
                "date": "2026-08-01",
                **DAY_COUNTS,
                "products": {"science": {"daily": 3, "weekly": 9, "monthly": 20, "entitled": 25}},
            },
        ])
        assert "    - science: daily 3, weekly 9, monthly 20, entitled 25" in text

    @pytest.mark.asyncio
    async def test_a_withheld_product_count_reads_as_withheld_not_zero(self, tool):
        text = await _census(tool, [
            {"date": "2026-08-01", **DAY_COUNTS, "products": {"chat": {"daily": None, "weekly": 9, "monthly": 20}}},
        ])
        assert "    - chat: daily unavailable (withheld by vendor), weekly 9, monthly 20" in text

    @pytest.mark.asyncio
    async def test_a_day_read_with_no_product_says_so(self, tool):
        text = await _census(tool, [{"date": "2026-08-01", **DAY_COUNTS, "products": {}}])
        assert "active people by Claude product: none reported by the vendor for this day" in text

    @pytest.mark.asyncio
    async def test_an_older_platform_without_products_reads_as_before(self, tool):
        text = await _census(tool, [
            {"date": "2026-08-01", **DAY_COUNTS},
            {"date": "2026-08-02", **DAY_COUNTS, "products": None},
        ])
        assert "Claude product" not in text
        assert "None" not in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "products",
        [
            ["chat"],
            {"chat": 5},
            {"chat": {"daily": "many", "weekly": 1, "monthly": 1}},
        ],
    )
    async def test_a_malformed_breakdown_is_a_contract_failure_not_a_withheld_count(self, tool, products):
        with pytest.raises(ToolError) as exc:
            await _census(tool, [{"date": "2026-08-01", **DAY_COUNTS, "products": products}])
        assert exc.value.field == "days"
