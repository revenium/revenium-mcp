"""One page of a job's transactions, read by cursor, with the job's total beside it.

The platform pages a job's transactions by an opaque cursor and reports no
total, so the total is ``transactionCount`` from the job's ROI read. A page is
never presented as the whole job while the platform says more follow.
"""

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from ..client import ReveniumAPIError, ReveniumClient
from ..common.error_handling import ErrorCodes, ToolError
from ..common.tool_surface import tool_call

ACTION = "get_job_transactions"

# Both values are hypercurrent JobService.TRANSACTIONS_PAGE_SIZE (revenium/hypercurrent#8503):
# the platform clamps size to 1..1000 without saying so, and sends 1000 when size is left
# out. Refusing out-of-range sizes here keeps a caller from believing a larger size held.
MAX_JOB_TRANSACTIONS_PAGE_SIZE = 1000
PLATFORM_DEFAULT_JOB_TRANSACTIONS_PAGE_SIZE = 1000

# The text hypercurrent KeysetCursor.decode raises (revenium/hypercurrent#8503), matched
# ignoring case inside ReveniumAPIError.platform_message on a 400 sent with a cursor.
_UNREADABLE_CURSOR_REASON = "invalid cursor"

_QUERY_TIMED_OUT_STATUS = 504


@dataclass(frozen=True)
class JobTransactionsPage:
    """One page as the platform answered it; ``has_more`` is None when it did not say."""

    transactions: List[Any]
    has_more: Optional[bool]
    cursor: Optional[str]


@dataclass(frozen=True)
class JobTransactionTotal:
    """The job's transactionCount, or why it could not be read."""

    count: Optional[int]
    unavailable_reason: Optional[str] = None


def requested_page(arguments: Dict[str, Any]) -> Tuple[Optional[str], Optional[int]]:
    """The ``cursor`` and ``size`` to send, refusing ``page`` and out-of-range input.

    Raises:
        ToolError: for any ``page``, a ``size`` outside 1..1000 or not an
            integer, or a ``cursor`` that is not a non-empty string.
    """
    if "page" in arguments:
        raise _page_argument_refusal(arguments["page"])
    return _requested_cursor(arguments.get("cursor")), _requested_size(arguments.get("size"))


def _page_argument_refusal(page: Any) -> ToolError:
    return ToolError(
        message=(
            f"{ACTION} pages by cursor, not by page number, so page={page!r} cannot be "
            "honoured. Call it without page to read the first page; each answer that has "
            "more to read gives the cursor for the next one."
        ),
        error_code=ErrorCodes.VALIDATION_ERROR,
        field="page",
        value=page,
        suggestions=[
            "Remove page and call again; pass cursor only with the value a previous answer gave",
        ],
    )


def _requested_cursor(cursor: Any) -> Optional[str]:
    if cursor is None:
        return None
    if not isinstance(cursor, str) or not cursor.strip():
        raise ToolError(
            message=(
                f"cursor must be the text a previous {ACTION} answer gave for the same job "
                f"(got {cursor!r}). Leave it out to read the first page."
            ),
            error_code=ErrorCodes.VALIDATION_ERROR,
            field="cursor",
            value=cursor,
            suggestions=["Call again without cursor to start from the first page"],
        )
    return cursor


def _requested_size(size: Any) -> Optional[int]:
    if size is None:
        return None
    if not isinstance(size, int) or isinstance(size, bool):
        raise _size_refusal(size, f"size must be a whole number (got {size!r})")
    if not 1 <= size <= MAX_JOB_TRANSACTIONS_PAGE_SIZE:
        raise _size_refusal(
            size,
            f"size must be between 1 and {MAX_JOB_TRANSACTIONS_PAGE_SIZE} (got {size}); "
            f"the platform sends at most {MAX_JOB_TRANSACTIONS_PAGE_SIZE} transactions per page",
        )
    return size


def _size_refusal(size: Any, message: str) -> ToolError:
    return ToolError(
        message=message,
        error_code=ErrorCodes.VALIDATION_ERROR,
        field="size",
        value=size,
        suggestions=[
            "Leave size out to get the platform's default of "
            f"{PLATFORM_DEFAULT_JOB_TRANSACTIONS_PAGE_SIZE} "
            "per page, or pass a whole number between 1 and "
            f"{MAX_JOB_TRANSACTIONS_PAGE_SIZE}",
        ],
    )


def parse_page(
    job_id: str, response: Any, *, cursor_sent: Optional[str], size_sent: Optional[int]
) -> JobTransactionsPage:
    """Read the platform's ``{"transactions": [...], "hasMore": bool, "cursor": str | null}``.

    Anything without a ``transactions`` array raises: coercing it to ``[]``
    would report a contract failure as "this job made no calls". A body with
    no boolean ``hasMore`` comes from a platform that does not page this
    endpoint yet; it is answered as a page only when no paging was asked for.

    Raises:
        ToolError: when the body is not an object carrying a transactions
            array, or when ``cursor_sent`` or ``size_sent`` reached a platform
            that answered without paging.
    """
    transactions = response.get("transactions") if isinstance(response, dict) else None
    if not isinstance(transactions, list):
        raise _contract_error(job_id, response)
    has_more = response.get("hasMore")
    if not isinstance(has_more, bool):
        _refuse_paging_the_platform_ignored(
            job_id, len(transactions), cursor=cursor_sent, size=size_sent
        )
    cursor = response.get("cursor")
    return JobTransactionsPage(
        transactions=transactions,
        has_more=has_more if isinstance(has_more, bool) else None,
        cursor=cursor if isinstance(cursor, str) and cursor else None,
    )


def _refuse_paging_the_platform_ignored(
    job_id: str, rows_returned: int, *, cursor: Optional[str], size: Optional[int]
) -> None:
    if cursor is not None:
        raise _ignored_cursor_refusal(job_id, cursor)
    if size is not None:
        raise _ignored_size_refusal(job_id, size, rows_returned)


def _ignored_cursor_refusal(job_id: str, cursor: str) -> ToolError:
    return ToolError(
        message=(
            f"The platform did not page this read of job '{job_id}': it ignored cursor and "
            "answered with the job's transactions from the first one, in one body without "
            "hasMore, which is not the page after your cursor. No transactions were returned. "
            "Your cursor is still good."
        ),
        error_code=ErrorCodes.API_ERROR,
        field="cursor",
        value=cursor,
        context={"job_id": job_id},
        suggestions=[
            "Retry the same call later; the cursor works once the platform pages job transactions",
            f"Or call {tool_call('manage_jobs', ACTION, job_id=job_id)} without cursor or size "
            "to read the job in the platform's single unpaged answer",
        ],
    )


def _ignored_size_refusal(job_id: str, size: int, rows_returned: int) -> ToolError:
    return ToolError(
        message=(
            f"The platform did not page this read of job '{job_id}': it ignored size={size} "
            f"and answered with {rows_returned} transactions in one body without hasMore, "
            f"instead of a page of at most {size}. No transactions were returned."
        ),
        error_code=ErrorCodes.API_ERROR,
        field="size",
        value=size,
        context={"job_id": job_id, "rows_returned": rows_returned},
        suggestions=[
            f"Call {tool_call('manage_jobs', ACTION, job_id=job_id)} without size to accept "
            f"the platform's unpaged answer of {rows_returned} transactions",
            "Or retry with size later; size takes effect once the platform pages job transactions",
        ],
    )


def _contract_error(job_id: str, response: Any) -> ToolError:
    if isinstance(response, dict):
        observed = f"the body is an object with top-level keys {sorted(response.keys())}"
    else:
        observed = f"the body is a {type(response).__name__}, not an object"
    return ToolError(
        message=(
            f"The job transactions endpoint answered for job '{job_id}' with "
            f"something other than the published object carrying a transactions "
            f"array; {observed}. No transactions were returned, and this is NOT "
            "the same as the job having none."
        ),
        error_code=ErrorCodes.API_ERROR,
        field="job_id",
        value=job_id,
        context={"job_id": job_id, "observed_type": type(response).__name__},
        suggestions=[
            "Retry the request; a truncated or proxied response can produce this",
            "If it persists, the endpoint's response contract has changed and the MCP needs updating",
        ],
    )


def upstream_page_refusal(
    error: ReveniumAPIError, *, job_id: str, cursor: Optional[str], size: Optional[int]
) -> Optional[ToolError]:
    """Say in plain words why the platform refused a page, or None to let the error through."""
    if cursor is not None and _says_cursor_is_unreadable(error):
        return _cursor_refusal(error, job_id=job_id, cursor=cursor)
    if error.status_code == _QUERY_TIMED_OUT_STATUS:
        return _timeout_refusal(error, job_id=job_id, cursor=cursor, size=size)
    return None


def _says_cursor_is_unreadable(error: ReveniumAPIError) -> bool:
    return error.status_code == 400 and _UNREADABLE_CURSOR_REASON in error.platform_message.lower()


def _cursor_refusal(error: ReveniumAPIError, *, job_id: str, cursor: str) -> ToolError:
    return ToolError(
        message=(
            f"The platform could not read the cursor sent for job '{job_id}', so no "
            "transactions were returned. A cursor is opaque: it only works exactly as a "
            f"previous {ACTION} answer for this same job gave it, unchanged. Start again "
            f"without a cursor to read from the first page. The platform said: "
            f"{error.platform_message}"
        ),
        error_code=ErrorCodes.VALIDATION_ERROR,
        field="cursor",
        value=cursor,
        context={"job_id": job_id, "upstream_status": 400},
        suggestions=[
            f"Call {tool_call('manage_jobs', ACTION, job_id=job_id)} to start from the first page",
            "Never build, edit or reuse a cursor across jobs; copy it from the last answer",
        ],
    )


def _timeout_refusal(
    error: ReveniumAPIError, *, job_id: str, cursor: Optional[str], size: Optional[int]
) -> ToolError:
    smaller = (size or PLATFORM_DEFAULT_JOB_TRANSACTIONS_PAGE_SIZE) // 2
    retry_hint = (
        f"Retry the same call, or ask for fewer rows with size={smaller}"
        if smaller >= 1
        else "Retry the same call; size=1 is already the smallest page"
    )
    return ToolError(
        message=(
            f"The platform's query for this page of job '{job_id}' timed out, so no "
            "transactions were returned. The cursor, if any, is still good. "
            f"The platform said: {error.platform_message}"
        ),
        error_code=ErrorCodes.API_TIMEOUT,
        field="size" if size is not None else None,
        value=size,
        context={"job_id": job_id, "upstream_status": _QUERY_TIMED_OUT_STATUS},
        suggestions=[
            retry_hint,
            *(["Keep the same cursor so the read continues where it stopped"] if cursor else []),
        ],
    )


async def read_total(client: ReveniumClient, job_id: str) -> JobTransactionTotal:
    """Read the job's transactionCount from its ROI, never failing the page over it."""
    try:
        roi = await client.get_job_roi(job_id)
    except ReveniumAPIError as error:
        return JobTransactionTotal(
            count=None, unavailable_reason=f"the job's ROI read failed ({error.platform_message})"
        )
    count = roi.get("transactionCount") if isinstance(roi, dict) else None
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return JobTransactionTotal(
            count=None,
            unavailable_reason="the job's ROI answer carried no transactionCount",
        )
    return JobTransactionTotal(count=count)


def page_result(
    job_id: str,
    page: JobTransactionsPage,
    total: JobTransactionTotal,
    size: Optional[int],
) -> Dict[str, Any]:
    """The action's answer: the page's rows, whether more follow, and the job's total.

    The next call keeps the caller's ``size``, so a size lowered after a timeout
    is not lost on the following page.
    """
    result: Dict[str, Any] = {
        "action": ACTION,
        "job_id": job_id,
        "data": page.transactions,
        "has_more": page.has_more,
        "cursor": page.cursor,
        "total_count": total.count,
    }
    if total.count is None:
        result["total_count_unavailable"] = total.unavailable_reason
    if page.has_more and page.cursor:
        next_call: Dict[str, Any] = {"job_id": job_id, "cursor": page.cursor}
        if size is not None:
            next_call["size"] = size
        result["next_page"] = {"action": ACTION, **next_call}
    return result


def render(result: Dict[str, Any]) -> str:
    """Lead with how much of the job this page is and how to read the rest."""
    job_id = result["job_id"]
    lines = [
        f"Transactions for job {job_id}: {len(result['data'])} on this page.",
        _total_line(result),
        _continuation_line(result),
    ]
    return "\n".join(lines) + "\n\n" + json.dumps(result, indent=2)


def _total_line(result: Dict[str, Any]) -> str:
    total = result["total_count"]
    if total is None:
        return (
            f"The job's total is unavailable: {result['total_count_unavailable']}. "
            "The number of rows on this page is not the job's total."
        )
    return f"The job has {total} transactions in all (transactionCount from the job's ROI)."


def _continuation_line(result: Dict[str, Any]) -> str:
    has_more, cursor = result["has_more"], result["cursor"]
    if has_more is False:
        return "This is the last page."
    if has_more is None:
        return (
            "The platform did not say whether more transactions follow, so this page may "
            "not hold every transaction of the job; compare its rows with the total."
        )
    if cursor is None:
        return (
            "More transactions follow, but the platform sent no cursor, so the next page "
            "cannot be requested; this page does not hold every transaction of the job."
        )
    next_call = {name: value for name, value in result["next_page"].items() if name != "action"}
    return (
        "More transactions follow; this page does not hold every transaction of the job. "
        f"To read the next page, call {tool_call('manage_jobs', ACTION, **next_call)}, "
        "passing the cursor back unchanged."
    )


def refuse_cursor_on_another_action(action: str, arguments: Dict[str, Any]) -> None:
    """Refuse ``cursor`` on an action that would ignore it and answer as if it had applied.

    Raises:
        ToolError: when ``cursor`` is passed to any action but get_job_transactions.
    """
    cursor = arguments.get("cursor")
    if action == ACTION or cursor is None:
        return
    raise ToolError(
        message=(
            f"cursor is read only by {ACTION}; {action} does not page by cursor, so it "
            "would answer as if no cursor had been sent."
        ),
        error_code=ErrorCodes.VALIDATION_ERROR,
        field="cursor",
        value=cursor,
        suggestions=[
            f"Remove cursor from the {action} call",
            f"To read a job's next page of transactions, pass the cursor to {ACTION}",
        ],
    )
