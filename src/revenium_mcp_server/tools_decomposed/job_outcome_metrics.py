"""One page of the outcome metric values recorded on a job, corrections included.

The platform pages this read by page number and size, and keeps a corrected
value in the list with ``active`` false. The explanations shown to a caller
quote the operation's published description in ``specs/openapi/hypercurrent.json``
(GET /v2/api/jobs/{agenticJobId}/outcome/metrics).
"""

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, TypeGuard

from ..common.error_handling import ErrorCodes, ToolError
from ..common.tool_surface import tool_call

ACTION = "list_outcome_metrics"

# The operation's size parameter: "Values per page, at most 100; a larger size is
# served as 100." Refusing a larger size keeps a caller from believing it held.
MAX_OUTCOME_METRICS_PAGE_SIZE = 100
PLATFORM_DEFAULT_OUTCOME_METRICS_PAGE_SIZE = 100

# The operation declares page as int32.
_MAX_PAGE = 2**31 - 1

VALUE_FIELDS: Tuple[str, ...] = (
    "key",
    "value",
    "provenance",
    "recordedBy",
    "source",
    "recordedAt",
    "reason",
    "active",
)

_HAL_ENVELOPE_KEYS = frozenset({"_embedded", "_links", "page"})
EMBEDDED_VALUES_MEMBER = "jobOutcomeMetricResourceList"
_UNAVAILABLE = "unavailable"
_NO_REASON = "none"

CORRECTION_NOTE = (
    "active=false marks a value a later correction replaced. In the platform's words: "
    '"A value you corrected stays in the list with active set to false." The correcting '
    "value has active=true and carries the correction reason. Values are listed by the "
    "time the API server recorded each one, then by id, so a correction is not "
    "guaranteed to list after the value it replaced."
)

PAGING_NOTE = (
    "This listing is not exactly-once across pages. In the platform's words: "
    '"A value being saved while you read a page can appear only on a later read, and a '
    "value that commits between two page reads can shift the later pages so that one "
    "value repeats and another is skipped. To read every value exactly once, read all "
    'pages after writes to the job have stopped."'
)


@dataclass(frozen=True)
class OutcomeMetricsPage:
    """One page as the platform answered it; a figure it did not send is None."""

    values: List[Any]
    number: Optional[int]
    size: Optional[int]
    total_elements: Optional[int]
    total_pages: Optional[int]


def requested_page(arguments: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """The ``page`` and ``size`` to send, each None when the caller left it out.

    Raises:
        ToolError: for a ``page`` that is not a whole number from 0 up, or a
            ``size`` that is not a whole number from 1 to 100.
    """
    return _requested_page_number(arguments.get("page")), _requested_size(arguments.get("size"))


def _is_whole_number(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _requested_page_number(page: Any) -> Optional[int]:
    if page is None:
        return None
    if not _is_whole_number(page):
        raise _page_refusal(page, f"page must be a whole number (got {page!r})")
    if page < 0:
        raise _page_refusal(page, f"page must be 0 or more (got {page}); pages are zero-based")
    if page > _MAX_PAGE:
        raise _page_refusal(page, f"page must be at most {_MAX_PAGE} (got {page})")
    return page


def _page_refusal(page: Any, message: str) -> ToolError:
    return ToolError(
        message=message,
        error_code=ErrorCodes.VALIDATION_ERROR,
        field="page",
        value=page,
        suggestions=["Leave page out, or pass 0, to read the first page"],
    )


def _requested_size(size: Any) -> Optional[int]:
    if size is None:
        return None
    if not _is_whole_number(size):
        raise _size_refusal(size, f"size must be a whole number (got {size!r})")
    if not 1 <= size <= MAX_OUTCOME_METRICS_PAGE_SIZE:
        raise _size_refusal(
            size,
            f"size must be between 1 and {MAX_OUTCOME_METRICS_PAGE_SIZE} (got {size}); the "
            f"platform serves at most {MAX_OUTCOME_METRICS_PAGE_SIZE} values per page",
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
            f"{PLATFORM_DEFAULT_OUTCOME_METRICS_PAGE_SIZE} per page, or pass a whole number "
            f"between 1 and {MAX_OUTCOME_METRICS_PAGE_SIZE}",
        ],
    )


def parse_page(job_id: str, response: Any, *, page_sent: Optional[int]) -> OutcomeMetricsPage:
    """Read the platform's JobOutcomeMetricPagedModel for the page that was asked for.

    The values are the ``jobOutcomeMetricResourceList`` under ``_embedded``; the published empty page
    has no ``_embedded`` member and nothing but envelope keys. The ``page``
    metadata must describe the page asked for (``page_sent``, the first page
    when None) and its totals must agree with each other and with its size. A
    page that holds no values is accepted only when that metadata vouches for
    it: the job has 0 values, or the page is past the last one. Answering any
    other body as empty would report a contract failure as "this job has no values".

    Raises:
        ToolError: when the body is not that envelope, answers another page,
            carries totals that contradict each other, or holds no values its
            page metadata cannot account for.
    """
    if not isinstance(response, dict):
        raise _contract_error(job_id, f"the body is a {type(response).__name__}, not an object")
    metadata = response.get("page")
    page = OutcomeMetricsPage(values=_listed_values(job_id, response), **_page_metadata(metadata))
    _require_page_asked_for(job_id, page, page_sent or 0)
    _require_consistent_totals(job_id, page, metadata)
    if not page.values:
        _require_vouched_empty_page(job_id, page, metadata)
    return page


def _listed_values(job_id: str, response: Dict[str, Any]) -> List[Any]:
    if "_embedded" in response:
        return _embedded_values(job_id, response["_embedded"])
    unexpected = sorted(set(response) - _HAL_ENVELOPE_KEYS)
    if unexpected:
        raise _contract_error(job_id, f"the body has no _embedded member and carries {unexpected}")
    return []


def _require_page_asked_for(job_id: str, page: OutcomeMetricsPage, page_asked_for: int) -> None:
    if page.number is not None and page.number != page_asked_for:
        raise _contract_error(
            job_id, f"page {page.number}, although page {page_asked_for} was asked for"
        )


def _require_consistent_totals(job_id: str, page: OutcomeMetricsPage, metadata: Any) -> None:
    total, pages = page.total_elements, page.total_pages
    if total is None or pages is None:
        return
    if page.size:
        needed = _pages_to_hold(total, page.size)
        if pages != needed:
            raise _contract_error(
                job_id,
                f"page metadata {metadata!r} that counts {total} values across {pages} "
                f"page(s), although {total} values at {page.size} per page fill {needed}",
            )
    elif (total == 0) != (pages == 0):
        raise _contract_error(
            job_id, f"page metadata {metadata!r} that counts {total} values across {pages} page(s)"
        )


def _pages_to_hold(values: int, per_page: int) -> int:
    return -(-values // per_page)


def _require_vouched_empty_page(job_id: str, page: OutcomeMetricsPage, metadata: Any) -> None:
    if page.total_elements == 0:
        return
    if page.total_elements is None or page.number is None or page.total_pages is None:
        described = "no page metadata" if metadata is None else f"page metadata {metadata!r}"
        raise _contract_error(
            job_id,
            f"no values, and {described}, which does not show that the job has none or "
            "that this page is past the last one",
        )
    if page.number < page.total_pages:
        raise _contract_error(
            job_id,
            f"no values on page {page.number}, although its page metadata says the job has "
            f"{page.total_elements} values across {page.total_pages} page(s)",
        )


def _embedded_values(job_id: str, embedded: Any) -> List[Any]:
    if not isinstance(embedded, dict):
        raise _contract_error(job_id, f"_embedded is a {type(embedded).__name__}, not an object")
    values = embedded.get(EMBEDDED_VALUES_MEMBER)
    if not isinstance(values, list):
        raise _contract_error(
            job_id,
            f"_embedded has no {EMBEDDED_VALUES_MEMBER} list (members {sorted(embedded)})",
        )
    if not all(isinstance(value, dict) for value in values):
        raise _contract_error(job_id, "the embedded list holds an entry that is not an object")
    return values


def _page_metadata(page: Any) -> Dict[str, Optional[int]]:
    source = page if isinstance(page, dict) else {}
    return {
        "number": _count_or_none(source.get("number")),
        "size": _count_or_none(source.get("size")),
        "total_elements": _count_or_none(source.get("totalElements")),
        "total_pages": _count_or_none(source.get("totalPages")),
    }


def _count_or_none(value: Any) -> Optional[int]:
    return value if _is_whole_number(value) and value >= 0 else None


def _contract_error(job_id: str, observed: str) -> ToolError:
    return ToolError(
        message=(
            f"The outcome metrics endpoint answered for job '{job_id}' with something other "
            f"than the published page of values: {observed}. No values were returned, and "
            "this is NOT the same as the job having none."
        ),
        error_code=ErrorCodes.API_ERROR,
        field="job_id",
        value=job_id,
        context={"job_id": job_id},
        suggestions=[
            "Retry the request; a truncated or proxied response can produce this",
            "If it persists, the endpoint's response contract has changed and the MCP needs updating",
        ],
    )


def page_result(
    job_id: str,
    page: OutcomeMetricsPage,
    *,
    requested_page: Optional[int],
    requested_size: Optional[int],
) -> Dict[str, Any]:
    """The action's answer: the page's values, where it sits, and the call for the next one.

    The next call keeps the caller's ``size`` so a later page is cut the same way.
    It is offered when more values follow, and also when the platform sent no
    totals (``has_next`` None), as the way to check whether more follow.
    """
    number = page.number if page.number is not None else (requested_page or 0)
    has_next = _has_next(page, number)
    result: Dict[str, Any] = {
        "action": ACTION,
        "job_id": job_id,
        "data": page.values,
        "pagination": {
            "page": number,
            "size": page.size if page.size is not None else requested_size,
            "total_items": page.total_elements,
            "total_pages": page.total_pages,
            "has_next": has_next,
        },
    }
    if has_next is not False:
        next_call: Dict[str, Any] = {"job_id": job_id, "page": number + 1}
        if requested_size is not None:
            next_call["size"] = requested_size
        result["next_page"] = {"action": ACTION, **next_call}
    return result


def _has_next(page: OutcomeMetricsPage, number: int) -> Optional[bool]:
    if page.total_pages is not None:
        return number < page.total_pages - 1
    if page.total_elements == 0:
        return False
    return None


def render(result: Dict[str, Any]) -> str:
    """Lead with what the page holds, one line per value, then how to read the rest."""
    if not result["data"]:
        return _empty_page_text(result) + "\n\n" + json.dumps(result, indent=2)
    lines = [
        _heading(result),
        "",
        *(f"- {_value_line(value)}" for value in result["data"]),
        "",
        _continuation_line(result),
        "",
        CORRECTION_NOTE,
        "",
        PAGING_NOTE,
    ]
    return "\n".join(lines) + "\n\n" + json.dumps(result, indent=2)


def _heading(result: Dict[str, Any]) -> str:
    pagination = result["pagination"]
    per_page = (
        f" (up to {pagination['size']} per page)" if pagination["size"] is not None else ""
    )
    heading = (
        f"Outcome metric values for job {result['job_id']}: {len(result['data'])} on page "
        f"{pagination['page']}{per_page}."
    )
    return f"{heading} {_totals_sentence(pagination)}"


def _totals_sentence(pagination: Dict[str, Any]) -> str:
    total_items, total_pages = pagination["total_items"], pagination["total_pages"]
    if total_items is None:
        return (
            "The platform sent no totals, so the values on this page are not known to be "
            "all of the job's values."
        )
    if total_pages is None:
        return (
            f"The job has {total_items} values in all; the platform did not say how many pages."
        )
    return f"The job has {total_items} values in all, across {total_pages} page(s)."


def _value_line(value: Dict[str, Any]) -> str:
    return ", ".join(f"{field}={_shown(field, value.get(field))}" for field in VALUE_FIELDS)


def _shown(field: str, value: Any) -> str:
    if value is None:
        return _NO_REASON if field == "reason" else _UNAVAILABLE
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _continuation_line(result: Dict[str, Any]) -> str:
    has_next = result["pagination"]["has_next"]
    if has_next is False:
        return "This is the last page."
    next_call = {name: value for name, value in result["next_page"].items() if name != "action"}
    call = tool_call("manage_jobs", ACTION, **next_call)
    if has_next is None:
        return (
            "The platform did not say how many pages there are, so more values may follow. "
            f"To check whether they do, call {call}."
        )
    return f"More values follow on later pages. To read the next page, call {call}."


def _empty_page_text(result: Dict[str, Any]) -> str:
    """Word an empty page that ``parse_page`` accepted: a job with 0 values, or a page past the end."""
    job_id = result["job_id"]
    pagination = result["pagination"]
    total_items, total_pages = pagination["total_items"], pagination["total_pages"]
    if total_items == 0:
        return (
            f"Job {job_id} has no outcome metric values recorded: the platform reports a total "
            "of 0. This is an answer, not an error."
        )
    return (
        f"Page {pagination['page']} of job {job_id} holds no outcome metric values: the job "
        f"has {total_items} values across {total_pages} page(s), so this page is past the "
        "last one. This is an answer, not an error."
    )
