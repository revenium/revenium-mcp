"""get_job_transactions reads a job one cursor page at a time (FRONT-4529).

The fake platform below pages exactly as revenium/hypercurrent#8503 does: an
opaque cursor, at most 1,000 rows per page, ``hasMore`` and a null cursor on the
last page, no total, and a 400 "invalid cursor" for a cursor it cannot read. The
job's total lives on the ROI read as ``transactionCount``.
"""

import base64
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.revenium_mcp_server.auth import AuthConfig
from src.revenium_mcp_server.client import ReveniumAPIError, ReveniumClient
from src.revenium_mcp_server.common.error_handling import ErrorCodes, ToolError
from src.revenium_mcp_server.tools_decomposed import job_transactions
from src.revenium_mcp_server.tools_decomposed.job_management import JobManagement, JobManager
from tests.unit._helpers_registered_closures import call_through_the_boundary

JOB_ID = "claims-batch-7"
TRANSACTIONS_PATH = f"/profitstream/v2/api/jobs/{JOB_ID}/transactions"
ROI_PATH = f"/profitstream/v2/api/jobs/{JOB_ID}/roi"
PLATFORM_PAGE_LIMIT = 1000


class FakeJobPlatform:
    """One job's transactions served the way the platform pages them.

    With ``pages=False`` it answers as the platform did before
    revenium/hypercurrent#8503: every transaction in one
    ``{"transactions": [...], "totalCount": N}`` body, with ``cursor`` and
    ``size`` ignored. A deployment without that change still answers this way.
    """

    def __init__(
        self, transaction_count: int, roi_count: Optional[int] = None, *, pages: bool = True
    ) -> None:
        self.pages = pages
        self.transactions = [
            {"transactionId": f"txn-{index:05d}", "cost": 0.001} for index in range(transaction_count)
        ]
        self.roi_status = 200
        self.roi_body: Dict[str, Any] = {
            "agenticJobId": JOB_ID,
            "transactionCount": transaction_count if roi_count is None else roi_count,
        }
        self.requests: List[Tuple[str, Dict[str, str]]] = []

    def transaction_requests(self) -> List[Dict[str, str]]:
        return [params for path, params in self.requests if path == TRANSACTIONS_PATH]

    def answer(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.requests.append((request.url.path, params))
        if request.url.path == ROI_PATH:
            return httpx.Response(self.roi_status, json=self.roi_body)
        if not self.pages:
            return httpx.Response(
                200, json={"transactions": self.transactions, "totalCount": len(self.transactions)}
            )
        return self._page(params)

    def _page(self, params: Dict[str, str]) -> httpx.Response:
        try:
            start = self._decode(params["cursor"]) if "cursor" in params else 0
        except ValueError:
            return httpx.Response(
                400,
                json={"status": 400, "message": "Bad Request", "details": {"error": "invalid cursor"}},
            )
        size = min(max(int(params.get("size", PLATFORM_PAGE_LIMIT)), 1), PLATFORM_PAGE_LIMIT)
        rows = self.transactions[start : start + size]
        end = start + len(rows)
        has_more = end < len(self.transactions)
        return httpx.Response(
            200,
            json={
                "transactions": rows,
                "hasMore": has_more,
                "cursor": self._encode(end) if has_more else None,
            },
        )

    @staticmethod
    def _encode(position: int) -> str:
        return base64.urlsafe_b64encode(f"after|{position}".encode()).decode()

    @staticmethod
    def _decode(cursor: str) -> int:
        try:
            label, position = base64.urlsafe_b64decode(cursor.encode()).decode().split("|")
        except Exception as error:
            raise ValueError(cursor) from error
        if label != "after":
            raise ValueError(cursor)
        return int(position)


def client_for(platform: FakeJobPlatform) -> ReveniumClient:
    client = ReveniumClient(
        auth_config=AuthConfig(
            api_key="test_key_12345",
            team_id="team_abc",
            base_url="https://api.test.revenium.ai",
            timeout=10.0,
        )
    )
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(platform.answer))
    return client


async def read_page(platform: FakeJobPlatform, **arguments: Any) -> Dict[str, Any]:
    return await JobManager(client_for(platform)).get_job_transactions(
        {"job_id": JOB_ID, **arguments}
    )


async def read_pages(
    platform: FakeJobPlatform, *, expected: int, **arguments: Any
) -> List[Dict[str, Any]]:
    """Follow the cursor for at most ``expected`` pages, so a lost or repeated cursor fails."""
    pages = [await read_page(platform, **arguments)]
    while pages[-1]["has_more"] and len(pages) < expected:
        cursor = pages[-1]["cursor"]
        assert cursor not in [page["cursor"] for page in pages[:-1]]
        pages.append(await read_page(platform, cursor=cursor, **arguments))
    assert pages[-1]["has_more"] is False
    return pages


async def rendered_page(platform: FakeJobPlatform, **arguments: Any) -> str:
    tool = JobManagement()
    with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client_for(platform)):
        result = await tool.handle_action("get_job_transactions", {"job_id": JOB_ID, **arguments})
    return result[0].text


class TestReadingABigJobPageByPage:
    @pytest.mark.asyncio
    async def test_a_2500_call_job_is_read_whole_across_three_calls(self):
        platform = FakeJobPlatform(2500)

        pages = await read_pages(platform, expected=3)

        assert [len(page["data"]) for page in pages] == [1000, 1000, 500]
        assert [page["has_more"] for page in pages] == [True, True, False]
        assert pages[-1]["cursor"] is None
        read_ids = [row["transactionId"] for page in pages for row in page["data"]]
        assert read_ids == [row["transactionId"] for row in platform.transactions]
        assert len(platform.transaction_requests()) == 3

    @pytest.mark.asyncio
    async def test_the_first_request_sends_no_cursor_and_later_ones_send_it_back_unchanged(self):
        platform = FakeJobPlatform(2500)

        first = await read_page(platform)
        await read_page(platform, cursor=first["cursor"])

        sent = platform.transaction_requests()
        assert "cursor" not in sent[0]
        assert sent[1]["cursor"] == first["cursor"]

    @pytest.mark.asyncio
    async def test_a_page_that_has_more_says_how_to_read_the_next_and_never_claims_the_whole_job(self):
        platform = FakeJobPlatform(2500)
        cursor = (await read_page(platform))["cursor"]

        text = await rendered_page(platform)

        assert "1000 on this page" in text
        assert "this page does not hold every transaction of the job" in text
        assert (
            f"get_jobs(action='get_job_transactions', job_id='{JOB_ID}', cursor='{cursor}')" in text
        )
        assert "holds every transaction" not in text
        assert "This is the last page" not in text

    @pytest.mark.asyncio
    async def test_the_answer_names_the_next_call_as_arguments(self):
        platform = FakeJobPlatform(1500)

        result = await read_page(platform)

        assert result["next_page"] == {
            "action": "get_job_transactions",
            "job_id": JOB_ID,
            "cursor": result["cursor"],
        }

    @pytest.mark.asyncio
    async def test_the_last_page_says_it_is_the_last(self):
        platform = FakeJobPlatform(2500)
        second = await read_page(platform, cursor=(await read_page(platform))["cursor"])

        text = await rendered_page(platform, cursor=second["cursor"])

        assert "500 on this page" in text
        assert "This is the last page." in text
        assert "next page" not in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("transaction_count", [0, 1, 999, 1000])
    async def test_a_job_of_at_most_1000_calls_is_one_transactions_request(self, transaction_count):
        platform = FakeJobPlatform(transaction_count)

        result = await read_page(platform)

        assert len(result["data"]) == transaction_count
        assert result["has_more"] is False
        assert "next_page" not in result
        assert len(platform.transaction_requests()) == 1


class TestTheTotalComesFromTheJobsRoi:
    @pytest.mark.asyncio
    async def test_the_total_is_transaction_count_not_the_rows_on_the_page(self):
        platform = FakeJobPlatform(2500)

        result = await read_page(platform)

        assert len(result["data"]) == 1000
        assert result["total_count"] == 2500
        assert "total_count_unavailable" not in result

    @pytest.mark.asyncio
    async def test_the_total_is_the_roi_figure_even_when_it_differs_from_what_was_read(self):
        platform = FakeJobPlatform(3, roi_count=39289)

        text = await rendered_page(platform)

        assert "The job has 39289 transactions in all" in text

    @pytest.mark.asyncio
    async def test_every_page_carries_the_total(self):
        platform = FakeJobPlatform(2500)

        first = await read_page(platform)
        second = await read_page(platform, cursor=first["cursor"])

        assert first["total_count"] == second["total_count"] == 2500

    @pytest.mark.asyncio
    async def test_a_failed_roi_read_still_returns_the_page_and_says_the_total_is_unavailable(self):
        platform = FakeJobPlatform(2500)
        platform.roi_status = 404
        platform.roi_body = {"status": 404, "message": "ROI not available for this job"}

        result = await read_page(platform)
        text = await rendered_page(platform)

        assert len(result["data"]) == 1000
        assert result["has_more"] is True
        assert result["total_count"] is None
        assert "ROI read failed" in result["total_count_unavailable"]
        assert "The job's total is unavailable" in text
        assert "is not the job's total" in text
        assert "in all" not in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "roi_body",
        [{"agenticJobId": JOB_ID}, {"transactionCount": "2500"}, {"transactionCount": True}, []],
        ids=["missing", "text", "boolean", "not_an_object"],
    )
    async def test_an_roi_answer_without_a_usable_count_gives_no_total(self, roi_body):
        platform = FakeJobPlatform(10)
        platform.roi_body = roi_body

        result = await read_page(platform)

        assert result["total_count"] is None
        assert result["total_count_unavailable"] == "the job's ROI answer carried no transactionCount"

    @pytest.mark.asyncio
    async def test_a_server_error_on_the_roi_read_does_not_fail_the_page(self):
        client = MagicMock()
        client.get_job_transactions = AsyncMock(
            return_value={"transactions": [{"transactionId": "t1"}], "hasMore": False, "cursor": None}
        )
        client.get_job_roi = AsyncMock(
            side_effect=ReveniumAPIError("HTTP 500: Internal Server Error", status_code=500)
        )

        result = await JobManager(client).get_job_transactions({"job_id": JOB_ID})

        assert [row["transactionId"] for row in result["data"]] == ["t1"]
        assert result["total_count"] is None
        assert "Internal Server Error" in result["total_count_unavailable"]


class TestCursorsTheCallerSends:
    @pytest.mark.asyncio
    async def test_a_cursor_the_platform_cannot_read_is_explained_in_plain_words(self):
        platform = FakeJobPlatform(2500)

        with pytest.raises(ToolError) as refusal:
            await read_page(platform, cursor="page-2")

        message = refusal.value.message
        assert refusal.value.field == "cursor"
        assert "could not read the cursor" in message
        assert "opaque" in message
        assert "previous get_job_transactions answer for this same job" in message
        assert "Start again without a cursor" in message
        assert "invalid cursor" in message
        assert platform.requests == [(TRANSACTIONS_PATH, {"teamId": "team_abc", "cursor": "page-2"})]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cursor", ["", "   ", 42, ["abc"]])
    async def test_a_cursor_that_is_not_text_is_refused_before_any_request(self, cursor):
        platform = FakeJobPlatform(10)

        with pytest.raises(ToolError) as refusal:
            await read_page(platform, cursor=cursor)

        assert refusal.value.field == "cursor"
        assert "Leave it out to read the first page" in refusal.value.message
        assert platform.requests == []

    @pytest.mark.asyncio
    async def test_a_400_without_a_cursor_is_left_to_the_general_error_path(self):
        client = MagicMock()
        client.get_job_transactions = AsyncMock(
            side_effect=ReveniumAPIError("HTTP 400: invalid cursor", status_code=400)
        )

        with pytest.raises(ReveniumAPIError):
            await JobManager(client).get_job_transactions({"job_id": JOB_ID})

    @pytest.mark.asyncio
    async def test_a_400_for_another_reason_on_a_later_page_is_not_called_a_bad_cursor(self):
        client = MagicMock()
        client.get_job_transactions = AsyncMock(
            side_effect=ReveniumAPIError("HTTP 400: teamId is required", status_code=400)
        )

        with pytest.raises(ReveniumAPIError):
            await JobManager(client).get_job_transactions({"job_id": JOB_ID, "cursor": "abc"})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["list_jobs", "get_job", "get_job_roi"])
    async def test_a_cursor_on_another_action_is_refused_instead_of_ignored(self, action):
        tool = JobManagement()
        with patch.object(tool, "get_client", new_callable=AsyncMock) as get_client:
            with pytest.raises(ToolError, match="cursor is read only by get_job_transactions"):
                await tool.handle_action(action, {"job_id": JOB_ID, "cursor": "abc"})

        get_client.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_published_usage_pattern_sends_nothing_get_job_transactions_refuses(self):
        patterns = [
            pattern
            for pattern in await JobManagement()._get_usage_patterns()
            if "get_job_transactions" in pattern.typical_sequence
        ]

        assert patterns
        for pattern in patterns:
            job_transactions.requested_page(pattern.common_parameters)

    @pytest.mark.asyncio
    async def test_a_query_timeout_on_a_call_without_size_blames_no_field_the_caller_did_not_send(self):
        client = MagicMock()
        client.get_job_transactions = AsyncMock(
            side_effect=ReveniumAPIError("HTTP 504: Gateway Timeout", status_code=504)
        )

        with pytest.raises(ToolError) as refusal:
            await JobManager(client).get_job_transactions({"job_id": JOB_ID})

        assert refusal.value.field is None
        assert any("size=500" in hint for hint in refusal.value.suggestions)

    @pytest.mark.asyncio
    async def test_a_query_timeout_at_size_one_does_not_suggest_the_size_that_timed_out(self):
        client = MagicMock()
        client.get_job_transactions = AsyncMock(
            side_effect=ReveniumAPIError("HTTP 504: Gateway Timeout", status_code=504)
        )

        with pytest.raises(ToolError) as refusal:
            await JobManager(client).get_job_transactions({"job_id": JOB_ID, "size": 1})

        assert not any("fewer rows" in hint for hint in refusal.value.suggestions)
        assert any("already the smallest page" in hint for hint in refusal.value.suggestions)

    @pytest.mark.asyncio
    async def test_a_query_timeout_says_the_cursor_still_holds_and_suggests_a_smaller_size(self):
        client = MagicMock()
        client.get_job_transactions = AsyncMock(
            side_effect=ReveniumAPIError("HTTP 504: Gateway Timeout", status_code=504)
        )
        client.get_job_roi = AsyncMock()

        with pytest.raises(ToolError) as refusal:
            await JobManager(client).get_job_transactions(
                {"job_id": JOB_ID, "cursor": "abc", "size": 800}
            )

        assert refusal.value.error_code == ErrorCodes.API_TIMEOUT
        assert "timed out" in refusal.value.message
        assert "The cursor, if any, is still good" in refusal.value.message
        assert any("size=400" in hint for hint in refusal.value.suggestions)
        client.get_job_roi.assert_not_awaited()


class TestPageIsRefused:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("page", [0, 1, "2"])
    async def test_any_page_is_refused_pointing_at_the_cursor(self, page):
        platform = FakeJobPlatform(2500)

        with pytest.raises(ToolError) as refusal:
            await read_page(platform, page=page)

        assert refusal.value.field == "page"
        assert "pages by cursor, not by page number" in refusal.value.message
        assert "not paged" not in refusal.value.message
        assert platform.requests == []


class TestSizeBounds:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [1, 250, 1000])
    async def test_a_size_from_1_to_1000_is_sent(self, size):
        platform = FakeJobPlatform(2500)

        result = await read_page(platform, size=size)

        assert platform.transaction_requests()[0]["size"] == str(size)
        assert len(result["data"]) == size

    @pytest.mark.asyncio
    async def test_no_size_lets_the_platform_default_to_1000(self):
        platform = FakeJobPlatform(2500)

        result = await read_page(platform)

        assert "size" not in platform.transaction_requests()[0]
        assert len(result["data"]) == 1000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [0, -5, 1001, 50_000])
    async def test_a_size_outside_1_to_1000_is_refused_instead_of_clamped(self, size):
        platform = FakeJobPlatform(2500)

        with pytest.raises(ToolError) as refusal:
            await read_page(platform, size=size)

        assert refusal.value.field == "size"
        assert "between 1 and 1000" in refusal.value.message
        assert platform.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", ["ten", 2.5, True])
    async def test_a_size_that_is_not_a_whole_number_is_refused(self, size):
        platform = FakeJobPlatform(2500)

        with pytest.raises(ToolError) as refusal:
            await read_page(platform, size=size)

        assert refusal.value.field == "size"
        assert "whole number" in refusal.value.message
        assert platform.requests == []

    @pytest.mark.asyncio
    async def test_a_smaller_size_pages_the_job_in_smaller_steps(self):
        platform = FakeJobPlatform(25)

        pages = await read_pages(platform, expected=3, size=10)

        assert [len(page["data"]) for page in pages] == [10, 10, 5]

    @pytest.mark.asyncio
    async def test_the_next_call_keeps_the_size_the_caller_chose(self):
        platform = FakeJobPlatform(25)

        result = await read_page(platform, size=10)
        text = await rendered_page(platform, size=10)

        assert result["next_page"] == {
            "action": "get_job_transactions",
            "job_id": JOB_ID,
            "cursor": result["cursor"],
            "size": 10,
        }
        assert f"cursor='{result['cursor']}', size=10)" in text


class TestAnAnswerThatDoesNotSayWhetherMoreFollow:
    @pytest.mark.asyncio
    async def test_a_body_without_has_more_is_not_presented_as_the_whole_job(self):
        client = MagicMock()
        client.get_job_transactions = AsyncMock(
            return_value={"transactions": [{"transactionId": "t1"}]}
        )
        client.get_job_roi = AsyncMock(return_value={"transactionCount": 1200})
        tool = JobManagement()

        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
            result = await tool.handle_action("get_job_transactions", {"job_id": JOB_ID})
        text = result[0].text

        assert '"has_more": null' in text
        assert "did not say whether more transactions follow" in text
        assert "This is the last page" not in text

    @pytest.mark.asyncio
    async def test_has_more_without_a_cursor_says_the_next_page_cannot_be_requested(self):
        client = MagicMock()
        client.get_job_transactions = AsyncMock(
            return_value={"transactions": [{"transactionId": "t1"}], "hasMore": True, "cursor": None}
        )
        client.get_job_roi = AsyncMock(return_value={"transactionCount": 2})
        tool = JobManagement()

        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
            result = await tool.handle_action("get_job_transactions", {"job_id": JOB_ID})
        text = result[0].text

        assert "the next page cannot be requested" in text
        assert "does not hold every transaction" in text
        assert '"next_page"' not in text


class TestAPlatformThatDoesNotPageYet:
    """Before revenium/hypercurrent#8503 ships, the platform ignores cursor and size."""

    @pytest.mark.asyncio
    async def test_a_read_without_paging_arguments_returns_the_unpaged_answer(self):
        platform = FakeJobPlatform(2500, pages=False)

        result = await read_page(platform)
        text = await rendered_page(platform)

        assert len(result["data"]) == 2500
        assert result["has_more"] is None
        assert result["total_count"] == 2500
        assert "did not say whether more transactions follow" in text
        assert platform.transaction_requests()[0] == {"teamId": "team_abc"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [None, 500], ids=["cursor-alone", "cursor-and-size"])
    async def test_a_cursor_it_ignored_is_refused_instead_of_answered_with_the_first_rows(self, size):
        platform = FakeJobPlatform(2500, pages=False)
        cursor = FakeJobPlatform._encode(1000)
        arguments = {"cursor": cursor} if size is None else {"cursor": cursor, "size": size}

        with pytest.raises(ToolError) as refusal:
            await read_page(platform, **arguments)

        assert refusal.value.field == "cursor"
        assert refusal.value.value == cursor
        assert refusal.value.error_code == ErrorCodes.API_ERROR
        message = refusal.value.message
        assert f"did not page this read of job '{JOB_ID}'" in message
        assert "ignored cursor" in message
        assert "No transactions were returned" in message
        assert "Your cursor is still good" in message
        assert any("Retry the same call later" in hint for hint in refusal.value.suggestions)
        assert any(
            f"get_jobs(action='get_job_transactions', job_id='{JOB_ID}')" in hint
            for hint in refusal.value.suggestions
        )
        assert [path for path, _ in platform.requests] == [TRANSACTIONS_PATH]

    @pytest.mark.asyncio
    async def test_a_size_it_ignored_is_refused_and_says_how_big_the_unpaged_answer_is(self):
        platform = FakeJobPlatform(2500, pages=False)

        with pytest.raises(ToolError) as refusal:
            await read_page(platform, size=100)

        assert refusal.value.field == "size"
        assert refusal.value.value == 100
        assert refusal.value.error_code == ErrorCodes.API_ERROR
        message = refusal.value.message
        assert "ignored size=100" in message
        assert "2500 transactions in one body" in message
        assert "No transactions were returned" in message
        assert any("without size" in hint for hint in refusal.value.suggestions)
        assert [path for path, _ in platform.requests] == [TRANSACTIONS_PATH]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body",
        [
            {"transactions": [{"transactionId": "t1"}]},
            {"transactions": [{"transactionId": "t1"}], "hasMore": "true", "cursor": "abc"},
        ],
        ids=["no-has-more", "has-more-not-a-boolean"],
    )
    async def test_any_body_without_a_boolean_has_more_is_not_taken_as_the_page_asked_for(self, body):
        client = MagicMock()
        client.get_job_transactions = AsyncMock(return_value=body)
        client.get_job_roi = AsyncMock(return_value={"transactionCount": 1})

        with pytest.raises(ToolError) as refusal:
            await JobManager(client).get_job_transactions({"job_id": JOB_ID, "cursor": "abc"})

        assert refusal.value.field == "cursor"
        client.get_job_roi.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_paged_answer_to_the_same_cursor_is_returned(self):
        platform = FakeJobPlatform(2500)

        result = await read_page(platform, cursor=FakeJobPlatform._encode(1000), size=500)

        assert result["data"][0]["transactionId"] == "txn-01000"
        assert result["has_more"] is True


class TestSizeThroughTheRegisteredTool:
    """What a client's size reaches get_job_transactions as, through FastMCP's binding."""

    @staticmethod
    async def _call(size: Any) -> Tuple[bool, str, Dict[str, Any]]:
        return await call_through_the_boundary(
            "_register_manage_jobs",
            "manage_jobs",
            {"action": "get_job_transactions", "job_id": JOB_ID, "size": size},
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [True, False, 25.0], ids=["true", "false", "whole-float"])
    async def test_a_size_that_is_not_an_integer_is_refused_before_the_handler(self, size):
        is_error, text, reached = await self._call(size)

        assert is_error
        assert f"Field 'size' must be an integer, got {size!r}" in text
        assert reached == {}

    @pytest.mark.asyncio
    async def test_a_size_sent_as_digits_reaches_the_handler_as_that_integer(self):
        is_error, text, reached = await self._call("10")

        assert not is_error, text
        assert reached["size"] == 10

    @pytest.mark.asyncio
    async def test_a_size_sent_as_other_text_reaches_the_handler_unchanged_for_it_to_refuse(self):
        is_error, text, reached = await self._call("ten")

        assert not is_error, text
        assert reached["size"] == "ten"
        with pytest.raises(ToolError, match="size must be a whole number"):
            job_transactions.requested_page(reached)
