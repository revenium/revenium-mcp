"""BACK-6965: lookup_recent_transactions pages by the platform's own page object.

The completions list answers a HAL envelope whose ``page`` object carries
``size``, ``totalElements``, ``totalPages`` and ``number`` (``PageMetadata`` in
the platform contract) and nothing else. The lookup read "more pages follow"
from a ``last`` key that object never has, so it never said more existed, and it
never printed the platform's total. A page past the platform's integer range was
answered with page 0's rows under the requested page's heading.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.revenium_mcp_server.common.error_handling import ToolError
from src.revenium_mcp_server.common.validation import MAX_PAGE_INDEX
from src.revenium_mcp_server.tools_decomposed.metering_management import MeteringManagement
from tests.unit._registered_tool_harness import call_domain_tool


def _transactions(count: int):
    return [
        {"transactionId": f"tx_{index}", "model": "gpt-4o", "provider": "OPENAI"}
        for index in range(count)
    ]


def _platform_page(rows: int, *, size: int, number: int, total_elements: int, total_pages: int):
    return {
        "_embedded": {"aICompletionMetricResourceList": _transactions(rows)},
        "page": {
            "size": size,
            "totalElements": total_elements,
            "totalPages": total_pages,
            "number": number,
        },
    }


def _client_answering(response):
    client = MagicMock()
    client.team_id = "team_1"
    client.get = AsyncMock(return_value=response)
    return client


async def _lookup(response, **arguments):
    client = _client_answering(response)
    text = await MeteringManagement(ucm_helper=None)._handle_lookup_recent_transactions(
        client, arguments
    )
    return text, client


class TestMorePagesComeFromThePlatformPageObject:
    @pytest.mark.asyncio
    async def test_a_page_before_the_last_says_more_pages_follow(self):
        text, _ = await _lookup(
            _platform_page(5, size=5, number=0, total_elements=12, total_pages=3),
            page=0,
            page_size=5,
        )

        assert "**More Available**: Use page=1 with page_size=5 and the same filters for next page" in text

    @pytest.mark.asyncio
    async def test_the_platform_total_is_printed(self):
        text, _ = await _lookup(
            _platform_page(5, size=5, number=0, total_elements=12, total_pages=3),
            page=0,
            page_size=5,
        )

        assert "**Total**: 12 transactions on 3 pages" in text

    @pytest.mark.asyncio
    async def test_the_last_page_says_no_more_pages_follow(self):
        text, _ = await _lookup(
            _platform_page(2, size=5, number=2, total_elements=12, total_pages=3),
            page=2,
            page_size=5,
        )

        assert "More Available" not in text
        assert "**Total**: 12 transactions on 3 pages" in text

    @pytest.mark.asyncio
    async def test_a_full_last_page_says_no_more_pages_follow(self):
        text, _ = await _lookup(
            _platform_page(5, size=5, number=1, total_elements=10, total_pages=2),
            page=1,
            page_size=5,
        )

        assert "More Available" not in text

    @pytest.mark.asyncio
    async def test_a_page_past_the_last_names_the_pages_that_exist(self):
        text, _ = await _lookup(
            _platform_page(0, size=5, number=7, total_elements=12, total_pages=3),
            page=7,
            page_size=5,
        )

        assert "**Total**: 12 transactions on 3 pages" in text
        assert (
            "The report has 12 transactions on 3 pages, and the page requested (page=7) is past "
            "the last. Pass page=2 size=5 and the same filters for the last page, or "
            "page=0 size=5 and the same filters for the first."
        ) in text
        assert "No transactions found for the specified page." not in text
        assert "More Available" not in text

    @pytest.mark.asyncio
    async def test_an_empty_first_page_says_no_transactions_were_found(self):
        text, _ = await _lookup(
            _platform_page(0, size=5, number=0, total_elements=0, total_pages=0),
            page=0,
            page_size=5,
        )

        assert "No transactions found for the specified page." in text
        assert "past the last" not in text

    @pytest.mark.asyncio
    async def test_one_transaction_in_all_reads_in_the_singular(self):
        text, _ = await _lookup(
            _platform_page(1, size=5, number=0, total_elements=1, total_pages=1),
            page=0,
            page_size=5,
        )

        assert "**Total**: 1 transaction on 1 page" in text

    @pytest.mark.asyncio
    async def test_without_a_page_object_a_full_page_only_says_more_may_follow(self):
        text, _ = await _lookup(
            {"_embedded": {"aICompletionMetricResourceList": _transactions(5)}},
            page=0,
            page_size=5,
        )

        assert "**Total**: not reported by the platform" in text
        assert (
            "**More Available**: possibly; the platform sent no page count. "
            "Use page=1 with page_size=5 and the same filters to check"
        ) in text

    @pytest.mark.asyncio
    async def test_without_a_page_object_a_short_page_says_nothing_about_more(self):
        text, _ = await _lookup(
            {"_embedded": {"aICompletionMetricResourceList": _transactions(2)}},
            page=0,
            page_size=5,
        )

        assert "More Available" not in text


def _page_object_without(missing_key: str, rows: int, **page):
    response = _platform_page(rows, **page)
    del response["page"][missing_key]
    return response


class TestAPartialPageObjectKeepsWhatThePlatformReported:
    @pytest.mark.asyncio
    async def test_without_a_transaction_total_a_short_page_still_offers_the_known_next_page(self):
        text, _ = await _lookup(
            _page_object_without(
                "totalElements", 2, size=5, number=0, total_elements=12, total_pages=3
            ),
            page=0,
            page_size=5,
        )

        assert "**Total**: transaction count not reported, on 3 pages" in text
        assert "**More Available**: Use page=1 with page_size=5 and the same filters for next page" in text

    @pytest.mark.asyncio
    async def test_without_a_transaction_total_the_last_page_says_no_more_pages_follow(self):
        text, _ = await _lookup(
            _page_object_without(
                "totalElements", 5, size=5, number=2, total_elements=15, total_pages=3
            ),
            page=2,
            page_size=5,
        )

        assert "More Available" not in text

    @pytest.mark.asyncio
    async def test_without_a_transaction_total_a_page_past_the_last_names_the_pages_that_exist(self):
        text, _ = await _lookup(
            _page_object_without(
                "totalElements", 0, size=5, number=7, total_elements=12, total_pages=3
            ),
            page=7,
            page_size=5,
        )

        assert (
            "The report has transactions (count not reported) on 3 pages, and the page "
            "requested (page=7) is past the last. Pass page=2 size=5 and the same filters "
            "for the last page, or page=0 size=5 and the same filters for the first."
        ) in text
        assert "No transactions found for the specified page." not in text

    @pytest.mark.asyncio
    async def test_without_a_page_count_the_transaction_total_is_still_printed(self):
        text, _ = await _lookup(
            _page_object_without(
                "totalPages", 5, size=5, number=0, total_elements=12, total_pages=3
            ),
            page=0,
            page_size=5,
        )

        assert "**Total**: 12 transactions\n" in text
        assert "not reported" not in text
        assert (
            "**More Available**: possibly; the platform sent no page count. "
            "Use page=1 with page_size=5 and the same filters to check"
        ) in text

    @pytest.mark.asyncio
    async def test_without_a_page_number_a_full_page_says_which_count_is_missing(self):
        text, _ = await _lookup(
            _page_object_without(
                "number", 5, size=5, number=0, total_elements=12, total_pages=3
            ),
            page=0,
            page_size=5,
        )

        assert "**Total**: 12 transactions on 3 pages" in text
        assert (
            "**More Available**: possibly; the platform sent no page number. "
            "Use page=1 with page_size=5 and the same filters to check"
        ) in text


class TestNoNextPageIsOfferedPastTheReadableRange:
    """The lookup never offers a page its own bound refuses."""

    @pytest.mark.asyncio
    async def test_more_pages_past_the_bound_say_they_cannot_be_read(self):
        text, _ = await _lookup(
            _platform_page(1, size=1, number=MAX_PAGE_INDEX, total_elements=20_000, total_pages=20_000),
            page=MAX_PAGE_INDEX,
            page_size=1,
        )

        assert f"page={MAX_PAGE_INDEX + 1}" not in text
        assert (
            f"**More Available**: Further rows are past page {MAX_PAGE_INDEX}, the last page this "
            "tool can read; narrow the filters"
        ) in text

    @pytest.mark.asyncio
    async def test_a_full_last_readable_page_without_a_page_count_says_the_same(self):
        text, _ = await _lookup(
            {"_embedded": {"aICompletionMetricResourceList": _transactions(5)}},
            page=MAX_PAGE_INDEX,
            page_size=5,
        )

        assert f"page={MAX_PAGE_INDEX + 1}" not in text
        assert (
            "**More Available**: possibly; the platform sent no page count. Further rows are past "
            f"page {MAX_PAGE_INDEX}, the last page this tool can read"
        ) in text

    @pytest.mark.asyncio
    async def test_the_page_before_the_bound_still_offers_the_bound(self):
        text, _ = await _lookup(
            _platform_page(1, size=1, number=MAX_PAGE_INDEX - 1, total_elements=20_000, total_pages=20_000),
            page=MAX_PAGE_INDEX - 1,
            page_size=1,
        )

        assert (
            f"**More Available**: Use page={MAX_PAGE_INDEX} with page_size=1 and the same filters "
            "for next page"
        ) in text


class TestPageIsBoundedBeforeAnyRequest:
    @pytest.mark.parametrize(
        "page",
        [
            pytest.param(10_001, id="just_past_the_bound"),
            pytest.param(1_000_000_000_000_000, id="1e15"),
            pytest.param(2**63, id="past_int64"),
            pytest.param(-1, id="negative"),
        ],
    )
    @pytest.mark.asyncio
    async def test_lookup_refuses_a_page_outside_the_shared_range(self, page):
        client = _client_answering({})

        with pytest.raises(ToolError) as refusal:
            await MeteringManagement(ucm_helper=None)._handle_lookup_recent_transactions(
                client, {"page": page, "page_size": 1}
            )

        assert refusal.value.field == "page"
        client.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_refusal_names_the_shared_range(self):
        client = _client_answering({})

        with pytest.raises(ToolError) as refusal:
            await MeteringManagement(ucm_helper=None)._handle_lookup_recent_transactions(
                client, {"page": 1_000_000_000_000_000}
            )

        assert "page must be an integer in [0, 10000]" in refusal.value.message

    @pytest.mark.asyncio
    async def test_the_last_page_of_the_range_is_still_read(self):
        text, client = await _lookup(
            _platform_page(0, size=5, number=10_000, total_elements=12, total_pages=3),
            page=10_000,
            page_size=5,
        )

        assert client.get.await_args.kwargs["params"]["page"] == 10_000
        assert "**Page**: 10000 (size: 5)" in text

    @pytest.mark.asyncio
    async def test_the_registered_tool_flags_the_refusal_and_sends_nothing(
        self, monkeypatch, tmp_path
    ):
        result, text = await call_domain_tool(
            monkeypatch,
            tmp_path,
            "get_metering",
            {"action": "lookup_recent_transactions", "page": 1_000_000_000_000_000, "page_size": 1},
        )

        assert result.is_error is True, text
        assert "page must be an integer in [0, 10000]" in text


class TestAnalyzeRecentTransactionsTakesNoPage:
    """analyze_recent_transactions always samples the newest page, so a page it was sent is refused."""

    @pytest.mark.parametrize("page", [1, 1_000_000_000_000_000])
    @pytest.mark.asyncio
    async def test_a_page_is_refused_before_any_request(self, page):
        client = _client_answering({})

        with pytest.raises(ToolError) as refusal:
            await MeteringManagement(ucm_helper=None)._handle_analyze_recent_transactions(
                client, {"page": page}
            )

        assert refusal.value.field == "page"
        assert "lookup_recent_transactions" in refusal.value.message
        client.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_without_a_page_the_newest_transactions_are_analyzed(self):
        client = _client_answering(
            _platform_page(3, size=20, number=0, total_elements=3, total_pages=1)
        )

        result = await MeteringManagement(ucm_helper=None)._handle_analyze_recent_transactions(
            client, {}
        )

        assert client.get.await_args.kwargs["params"]["page"] == 0
        assert "**Transactions Analyzed:** 3" in result[0].text


class TestTheCapabilityTextStatesThePageRules:
    @pytest.mark.asyncio
    async def test_the_page_description_names_the_bound_and_the_analysis_refusal(self):
        schema = await MeteringManagement(ucm_helper=None)._get_input_schema()
        description = schema["properties"]["page"]["description"]

        assert f"0-{MAX_PAGE_INDEX}" in description
        assert "analyze_recent_transactions always samples the newest transactions and refuses a page" in description

    @pytest.mark.asyncio
    async def test_the_page_schema_carries_the_bound_as_constraints(self):
        schema = await MeteringManagement(ucm_helper=None)._get_input_schema()
        page = schema["properties"]["page"]

        assert (page["minimum"], page["maximum"]) == (0, MAX_PAGE_INDEX)
