"""Consolidated AI Insights management tool.

Wraps the /api/v2/insights/* public API surface introduced in BACK-1381
(isotope phase-1). Six endpoint actions plus the three standard ToolBase
meta actions. Auto-paginates list endpoints. Defaults get_run to slim mode.
Maps RFC 7807 problem-details codes to structured tool errors.
"""
from __future__ import annotations

import base64
import binascii
import json
from datetime import date, datetime, timedelta
from typing import (
    TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional, Tuple, Union, cast,
)

if TYPE_CHECKING:
    from ..auth.tenant_context import TenantContext
    from ..client import ReveniumClient

from loguru import logger
from mcp.types import EmbeddedResource, ImageContent, TextContent

from ..agent_friendly import UnifiedResponseFormatter
from ..analytics_window import CalendarRangeError, utc_instant_bounds
from ..client import ReveniumAPIError
from ..common.department_aliases import deprecated_argument_properties
from ..common.error_handling import (
    ErrorCodes,
    ToolError,
    create_structured_validation_error,
    raise_refusal,
)
from ..common.insights_run_scope import INSIGHTS_RUN_SCOPE
from ..common.tool_surface import public_tool_for, tool_call
from ..common.unknown_arguments import NOTHING_SENT
from ..common.validation import preprocess_boolean_parameters
from ..introspection.metadata import ToolType
from .unified_tool_base import ToolBase


INSIGHT_RUN_MAX_DAYS = 90
"""The platform's longest run period (ApiV2InsightsRunsPostRequest.periodStart in generated/isotope_models.py)."""

# BACK-2757. The department id is an opaque number the agent cannot guess, and
# the only MCP surface that resolves a department name to it is
# get_customers' list_departments (BACK-2767) — so the schema says so rather
# than leaving the caller to invent an id. The feature-flag caveat is repeated
# here because a caller reaches this filter without ever touching the customers
# tool, where the 403 is explained.
DEPARTMENT_FILTER_DESCRIPTION = (
    "Single department id to scope the run to; omit for a "
    "tenant-wide run. A single id string, NOT a list, unlike the neighbouring "
    "filter_agent / filter_product_id arrays. Resolve the id with "
    f"{tool_call('manage_customers', 'list_departments')}. Departments are gated by the "
    "per-tenant org-unit-attribution-enabled feature flag: if that lookup "
    "answers 403 the dimension is unavailable for the tenant."
)


def _is_resumable_runs_cursor(value: Any) -> bool:
    """True when the platform can resume from this list_runs cursor.

    The platform does not refuse a cursor it cannot read: it silently starts
    again from the newest run (listRecommendationRuns in isotope's
    packages/db/src/data_access/recommendation-engine.ts). Its cursor is base64
    JSON holding the last run's ``created`` UTC instant and ``id``, so that
    shape is checked here to refuse instead of answering the first page again.
    """
    try:
        position = json.loads(base64.b64decode(value, validate=True))
    except (binascii.Error, ValueError, TypeError):
        return False
    return (
        isinstance(position, dict)
        and _is_utc_instant(position.get("created"))
        and isinstance(position.get("id"), str)
        and position["id"] != ""
    )


def _is_utc_instant(value: Any) -> bool:
    if not isinstance(value, str) or not value.endswith("Z"):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


LIST_RUNS_CONTINUATION_ADVICE = (
    "For more runs, pass the next_cursor of a list_runs response back as cursor"
)

INCLUDE_DESCENDANTS_DESCRIPTION = (
    "Whether a filter_department_id run also covers the department's sub-departments. "
    "Defaults to true (the backend's own default); pass false to analyze only "
    "the department's own rows. Ignored when filter_department_id is omitted."
)

IGNORED_CODING_ASSISTANT_SWITCH = "filter_include_coding_assistants"

IGNORED_CODING_ASSISTANT_SWITCH_REASON = (
    "the platform accepts filterIncludeCodingAssistants for compatibility and ignores it. "
    f"{INSIGHTS_RUN_SCOPE}"
)

IGNORED_CODING_ASSISTANT_SWITCH_REFUSAL = (
    f"Field '{IGNORED_CODING_ASSISTANT_SWITCH}' has no effect on trigger_run: "
    f"{IGNORED_CODING_ASSISTANT_SWITCH_REASON} Remove {IGNORED_CODING_ASSISTANT_SWITCH} "
    f"and call trigger_run again.\n\n{NOTHING_SENT}"
)


class AIInsightsManagement(ToolBase):
    """MCP tool wrapping AI Insights public API endpoints."""

    tool_name = "manage_ai_insights"
    tool_description = (
        "Trigger AI cost-intelligence analysis runs and retrieve findings. "
        "Actions: trigger_run (async, returns runId; poll get_run for status), "
        "get_run (slim summary by default; pass slim=False for raw findings), "
        "list_runs (auto-paginated, filterable), submit_feedback, list_feedback, "
        f"list_investigators. Use get_examples() for usage patterns. {INSIGHTS_RUN_SCOPE}"
    )
    business_category = "AI Cost Intelligence and Recommendations"
    tool_type = ToolType.ANALYTICS
    tool_version = "1.0.0"

    DEFAULT_MAX_RESULTS = 100
    HARD_CAP_MAX_RESULTS = 1000
    # The insights runs route's own limit bound (ApiV2InsightsRunsGetParametersQuery.limit
    # in generated/isotope_models.py), not the Spring page cap in common/platform_paging.py.
    BACKEND_PAGE_LIMIT = 100
    # The documented per-page cap of the feedback endpoint. It cannot be
    # verified client-side (a bare-array response carries no page metadata),
    # so a cursorless page at or above this size is treated as possibly
    # capped rather than provably complete.
    _FEEDBACK_DOCUMENTED_PAGE_CAP = 100

    def __init__(self, ucm_helper: Any = None) -> None:
        super().__init__(ucm_helper)
        self.formatter = UnifiedResponseFormatter("manage_ai_insights")

    async def handle_action(
        self,
        action: str,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        try:
            if action == "list_investigators":
                return await self._handle_list_investigators(arguments, ctx=ctx)
            elif action == "get_run":
                return await self._handle_get_run(arguments, ctx=ctx)
            elif action == "list_runs":
                return await self._handle_list_runs(arguments, ctx=ctx)
            elif action == "list_feedback":
                return await self._handle_list_feedback(arguments, ctx=ctx)
            elif action == "trigger_run":
                return await self._handle_trigger_run(arguments, ctx=ctx)
            elif action == "submit_feedback":
                return await self._handle_submit_feedback(arguments, ctx=ctx)
            elif action == "get_capabilities":
                return await self._handle_get_capabilities()
            elif action == "get_examples":
                return await self._handle_get_examples()
            elif action == "get_agent_summary":
                return await self._handle_get_agent_summary()
            else:
                raise create_structured_validation_error(
                    message=f"Unknown action '{action}'",
                    field="action",
                    value=action,
                    suggestions=await self._get_supported_actions(),
                )
        except ToolError as e:
            logger.error(f"Tool error in manage_ai_insights: {e}")
            raise e
        except ReveniumAPIError as e:
            logger.error(f"Revenium API error in manage_ai_insights: {e}")
            return self._format_api_error(e)

    async def _handle_list_investigators(
        self,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        client = await self.get_client(ctx=ctx)
        investigators = await client.list_investigators()
        return self.formatter.format_success_response(
            message=f"Retrieved {len(investigators)} investigators",
            data={"investigators": investigators, "count": len(investigators)},
            action="list_investigators",
        )

    def _validate_max_results(
        self, arguments: Dict[str, Any], more_results_advice: Tuple[str, ...] = (),
    ) -> int:
        raw = arguments.get("max_results", self.DEFAULT_MAX_RESULTS)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            raise create_structured_validation_error(
                message=f"max_results must be a positive integer, got {raw!r}",
                field="max_results",
                value=raw,
                suggestions=[f"Pass an integer between 1 and {self.HARD_CAP_MAX_RESULTS}"],
            )
        if value <= 0:
            raise create_structured_validation_error(
                message=f"max_results must be > 0, got {value}",
                field="max_results",
                value=value,
                suggestions=[f"Pass an integer between 1 and {self.HARD_CAP_MAX_RESULTS}"],
            )
        if value > self.HARD_CAP_MAX_RESULTS:
            raise create_structured_validation_error(
                message=(
                    f"max_results must be <= {self.HARD_CAP_MAX_RESULTS}, got {value}"
                ),
                field="max_results",
                value=value,
                suggestions=[
                    f"Pass an integer between 1 and {self.HARD_CAP_MAX_RESULTS}",
                    *more_results_advice,
                ],
            )
        return value

    @staticmethod
    def _read_yes_no(arguments: Dict[str, Any], field: str, default: bool) -> bool:
        """Read a yes/no argument given as a boolean or as text such as "false".

        The advertised schema is action + params, and params values arrive as
        typed, so "false" must not be truth-tested. None or blank text means the
        argument was omitted; any other value is refused.
        """
        value = arguments.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            return default
        read = preprocess_boolean_parameters({field: value}, [field])[field]
        if isinstance(read, bool):
            return read
        raise create_structured_validation_error(
            message=f"{field} must be true or false, got {value!r}",
            field=field,
            value=value,
            suggestions=[f"Pass {field}=true or {field}=false, or omit it"],
            examples={"correct_usage": {field: default}},
        )

    @staticmethod
    def _refuse_the_ignored_coding_assistant_switch(arguments: Dict[str, Any]) -> None:
        """Refuse a run given the switch the platform ignores; None or blank text counts as omitted."""
        value = arguments.get(IGNORED_CODING_ASSISTANT_SWITCH)
        if value is None or (isinstance(value, str) and not value.strip()):
            return
        raise_refusal(
            IGNORED_CODING_ASSISTANT_SWITCH_REFUSAL,
            error_code=ErrorCodes.INVALID_PARAMETER,
            field=IGNORED_CODING_ASSISTANT_SWITCH,
            value=value,
        )

    @staticmethod
    def _list_runs_window(arguments: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
        """since and until as the UTC instants list_runs sends, or None when absent.

        The platform reads a bare day as its first instant, so until=2026-10-14
        would drop the runs made that day. A yyyy-MM-dd day covers the whole UTC
        day (since from its first millisecond, until to its last); an ISO 8601
        time is sent as the same instant in UTC, and one without a zone is UTC,
        as the platform already reads it.
        """
        since = AIInsightsManagement._list_runs_bound(arguments, "since")
        until = AIInsightsManagement._list_runs_bound(arguments, "until")
        if since and until and datetime.fromisoformat(since) > datetime.fromisoformat(until):
            raise create_structured_validation_error(
                message=f"since ({since}) is after until ({until})",
                field="since",
                value=arguments.get("since"),
                suggestions=["Pass a since at or before until, or swap the two"],
                examples={"correct_usage": {"since": "2026-10-01", "until": "2026-10-14"}},
            )
        return since, until

    @staticmethod
    def _list_runs_bound(arguments: Dict[str, Any], field: str) -> Optional[str]:
        raw = arguments.get(field)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            return None
        value = raw
        if isinstance(raw, str) and not AIInsightsManagement._is_calendar_day(raw):
            try:
                zone_less = datetime.fromisoformat(raw.strip()).tzinfo is None
            except ValueError:
                zone_less = False
            if zone_less:
                value = f"{raw.strip()}+00:00"
        try:
            if field == "since":
                return utc_instant_bounds(value, None)[0]
            return utc_instant_bounds(None, value)[1]
        except CalendarRangeError:
            raise create_structured_validation_error(
                message=f"{field} {raw!r} is not a yyyy-MM-dd UTC day or an ISO 8601 time",
                field=field,
                value=raw,
                suggestions=[
                    f"Pass {field} as a day such as 2026-10-14 or a time such as "
                    "2026-10-14T18:00:00Z, or omit it",
                ],
                examples={"correct_usage": {field: "2026-10-14"}},
            ) from None

    @staticmethod
    def _period_start_of_a_whole_day(value: Any) -> str:
        """A yyyy-MM-dd day as its first UTC millisecond; anything else as given."""
        if AIInsightsManagement._is_calendar_day(value):
            return cast(str, utc_instant_bounds(value, None)[0])
        return cast(str, value)

    @staticmethod
    def _period_end_of_a_whole_day(value: Any) -> str:
        """A yyyy-MM-dd day as its last UTC millisecond; anything else as given."""
        if AIInsightsManagement._is_calendar_day(value):
            return cast(str, utc_instant_bounds(None, value)[1])
        return cast(str, value)

    @staticmethod
    def _refuse_more_days_than_a_run_covers(period_start: Any, period_end: Any) -> None:
        """Two yyyy-MM-dd days span both whole days, so the platform would refuse the run past its cap."""
        first_day = AIInsightsManagement._calendar_day(period_start)
        last_day = AIInsightsManagement._calendar_day(period_end)
        if first_day is None or last_day is None:
            return
        days = (last_day - first_day).days + 1
        if days <= INSIGHT_RUN_MAX_DAYS:
            return
        latest_end = first_day + timedelta(days=INSIGHT_RUN_MAX_DAYS - 1)
        raise create_structured_validation_error(
            message=(
                f"period_start {first_day} to period_end {last_day} covers {days} days, "
                f"both included; a run covers at most {INSIGHT_RUN_MAX_DAYS}"
            ),
            field="period_end",
            value=period_end,
            suggestions=[f"End the period on {latest_end} or earlier, or split it into two runs"],
            examples={"correct_usage": {"period_start": str(first_day), "period_end": str(latest_end)}},
        )

    @staticmethod
    def _is_calendar_day(value: Any) -> bool:
        return AIInsightsManagement._calendar_day(value) is not None

    @staticmethod
    def _calendar_day(value: Any) -> Optional[date]:
        """The day a yyyy-MM-dd string names, read as utc_instant_bounds reads it, or None."""
        if not isinstance(value, str):
            return None
        try:
            return datetime.strptime(value.strip(), "%Y-%m-%d").date()
        except ValueError:
            return None

    async def _autopaginate(
        self,
        client_method: Callable[..., Awaitable[Dict[str, Any]]],
        max_results: int,
        start_cursor: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Drain cursor-based pagination from start_cursor up to max_results.

        Stops on next_cursor=None, when collected length reaches max_results,
        or when the backend returns the same cursor we just used (no advance).
        Each request uses limit=min(BACKEND_PAGE_LIMIT, remaining). Returns the
        items and, when max_results stopped the loop while the backend still
        offered a page, the cursor to continue from.
        """
        collected: List[Dict[str, Any]] = []
        cursor: Optional[str] = start_cursor
        while len(collected) < max_results:
            remaining = max_results - len(collected)
            page_limit = min(self.BACKEND_PAGE_LIMIT, remaining)
            response = await client_method(limit=page_limit, cursor=cursor, **kwargs)
            page_data = response.get("data", [])
            if not page_data:
                return collected, None
            collected.extend(page_data)
            new_cursor = response.get("next_cursor")
            if new_cursor is None:
                return collected, None
            if new_cursor == cursor:
                return collected, None  # backend did not advance the cursor
            cursor = new_cursor
        return collected, cursor

    @staticmethod
    def _runs_resume_cursor(arguments: Dict[str, Any]) -> Optional[str]:
        cursor = arguments.get("cursor")
        if cursor is None:
            return None
        if not _is_resumable_runs_cursor(cursor):
            raise create_structured_validation_error(
                message=(
                    f"cursor {cursor!r} is not a list_runs next_cursor, so the "
                    "platform would ignore it and list from the newest run again"
                ),
                field="cursor",
                value=cursor,
                suggestions=[
                    "Pass the next_cursor value of a previous list_runs response unchanged",
                    "Omit cursor to list from the newest run",
                ],
            )
        return cast(str, cursor)

    async def _handle_list_runs(
        self,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        max_results = self._validate_max_results(
            arguments, more_results_advice=(LIST_RUNS_CONTINUATION_ADVICE,),
        )
        since, until = self._list_runs_window(arguments)
        resume_cursor = self._runs_resume_cursor(arguments)
        client = await self.get_client(ctx=ctx)
        runs, next_cursor = await self._autopaginate(
            client.list_recommendation_runs,
            max_results=max_results,
            start_cursor=resume_cursor,
            status=arguments.get("status"),
            since=since,
            until=until,
            triggered_by=arguments.get("triggered_by"),
        )
        if not runs and resume_cursor is not None:
            return self.formatter.format_success_response(
                message="No further runs beyond the supplied cursor (end of results)",
                data={"runs": [], "count": 0, "end_of_results": True},
                action="list_runs",
            )
        data: Dict[str, Any] = {"runs": runs, "count": len(runs)}
        message = f"Retrieved {len(runs)} runs"
        if next_cursor is not None:
            data["next_cursor"] = next_cursor
            message += "; more exist, pass next_cursor back as cursor for the following runs"
        return self.formatter.format_success_response(
            message=message, data=data, action="list_runs",
        )

    async def _handle_get_run(
        self,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        run_id = arguments.get("run_id")
        if not run_id:
            raise create_structured_validation_error(
                message="run_id is required for action='get_run'",
                field="run_id",
                value=run_id,
                suggestions=[
                    "Pass run_id from a prior trigger_run or list_runs response",
                ],
            )
        slim = self._read_yes_no(arguments, "slim", True)
        client = await self.get_client(ctx=ctx)
        # The run dict is rendered verbatim, so the filters the backend echoes
        # back — filterDepartmentId / filterIncludeDescendants included (BACK-2757),
        # present in both the slim and full responses — surface without any
        # per-field rendering here.
        run = await client.get_recommendation_run(run_id, slim=slim)
        return self.formatter.format_success_response(
            message=f"Retrieved run {run_id} (slim={slim})",
            data=run,
            action="get_run",
        )

    async def _handle_list_feedback(
        self,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        run_id = arguments.get("run_id")
        if not run_id:
            raise create_structured_validation_error(
                message="run_id is required for action='list_feedback'",
                field="run_id",
                value=run_id,
                suggestions=["Pass run_id from list_runs or trigger_run"],
            )
        max_results = self._validate_max_results(arguments)
        client = await self.get_client(ctx=ctx)

        # Inline loop mirrors _autopaginate but binds run_id positionally
        # because client.list_recommendation_feedback(run_id, *, limit, cursor)
        # doesn't fit the (limit, cursor, **kwargs) shape _autopaginate expects.
        collected: List[Dict[str, Any]] = []
        # Seed from a caller-supplied cursor so a next_cursor handed back on a
        # budget stop is actually consumable — resuming, not restarting.
        cursor_argument: Optional[str] = arguments.get("cursor")
        cursor: Optional[str] = cursor_argument
        possibly_truncated = False
        continuation_cursor: Optional[str] = None
        while len(collected) < max_results:
            remaining = max_results - len(collected)
            # The feedback endpoint is cursorless in practice (bare array), so
            # the caller's budget must reach it in the first request — a 100-item
            # page cap would silently truncate larger runs with no cursor to recover.
            page_limit = remaining
            page = await client.list_recommendation_feedback(
                run_id, limit=page_limit, cursor=cursor,
            )
            page_data = page.get("data", [])
            if not page_data:
                break
            collected.extend(page_data)
            new_cursor = page.get("next_cursor")
            if new_cursor is None:
                # A cursorless page is provably complete only when it is
                # smaller than BOTH bounds: the requested limit AND the
                # backend's documented per-page cap. A page at either bound
                # is ambiguous — the run may have exactly that many items,
                # or the server capped the page and dropped the tail with
                # no cursor to recover it.
                possibly_truncated = len(page_data) >= min(
                    page_limit, self._FEEDBACK_DOCUMENTED_PAGE_CAP
                )
                break
            if new_cursor == cursor:
                # The backend repeated the cursor: remaining items are
                # stranded, so the result cannot be presented as complete.
                possibly_truncated = True
                break
            cursor = new_cursor
        else:
            # Budget reached with the backend still offering a cursor —
            # expose it so the caller has a continuation instead of an
            # invisible cliff.
            continuation_cursor = cursor

        if not collected:
            if cursor_argument is not None:
                # Resumed past the end of the listing. The run's total is
                # unknown from here (earlier pages may have returned items),
                # so this is end-of-results — not a zero-feedback run, and
                # not worth a run-existence lookup.
                return self.formatter.format_success_response(
                    message=(
                        f"No further feedback items for run {run_id} beyond the"
                        " supplied cursor (end of results)"
                    ),
                    data={"feedback": [], "count": 0, "end_of_results": True},
                    action="list_feedback",
                )
            return await self._render_empty_feedback(client, cast(str, run_id))

        message = f"Retrieved {len(collected)} feedback items for run {run_id}"
        if possibly_truncated:
            message += (
                " (the response may have been capped by the server and the"
                " endpoint returned no usable cursor — more items may exist)"
            )

        data: Dict[str, Any] = {
            "feedback": collected,
            "count": len(collected),
            "possibly_truncated": possibly_truncated,
        }
        if continuation_cursor is not None:
            data["next_cursor"] = continuation_cursor

        return self.formatter.format_success_response(
            message=message,
            data=data,
            action="list_feedback",
        )

    @staticmethod
    def _is_not_found(error: ReveniumAPIError) -> bool:
        """True for the not-found family, matching _format_api_error's NOT_FOUND
        branch and covering 404s that arrive without an RFC 7807 code."""
        return (
            getattr(error, "code", None) == "NOT_FOUND"
            or getattr(error, "status_code", None) == 404
        )

    async def _render_empty_feedback(
        self,
        client: "ReveniumClient",
        run_id: str,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Resolve what an empty feedback list actually means before reporting it.

        The feedback endpoint answers 200 with an empty body for an unknown run as
        well as for a real run with no feedback, so the empty page is ambiguous on
        its own and reporting "0 items" for a typo'd run_id would be a false
        negative. One extra read of the run disambiguates: a not-found there means
        the run_id is wrong and gets the same structured not-found the get_run
        action produces, now naming the run_id; any other failure propagates
        untouched so the envelope stays isError:true.
        """
        try:
            await client.get_recommendation_run(run_id, slim=True)
        except ReveniumAPIError as error:
            if not self._is_not_found(error):
                raise
            raise ToolError(
                message=f"Run '{run_id}' was not found.",
                error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                suggestions=[
                    "Confirm the run_id / recommendation_id from list_runs or trigger_run",
                ],
            ) from error
        return self.formatter.format_success_response(
            message=f"Run {run_id} exists and has 0 feedback items",
            data={"feedback": [], "count": 0, "run_id": run_id, "run_exists": True},
            action="list_feedback",
        )

    async def _handle_trigger_run(
        self,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        self._refuse_the_ignored_coding_assistant_switch(arguments)
        period_start = arguments.get("period_start")
        period_end = arguments.get("period_end")
        for field, value in (("period_start", period_start), ("period_end", period_end)):
            if not value:
                raise create_structured_validation_error(
                    message=f"{field} is required (ISO 8601 string)",
                    field=field,
                    value=value,
                    suggestions=["e.g. 2026-01-01T00:00:00Z"],
                )

        self._refuse_more_days_than_a_run_covers(period_start, period_end)

        include_descendants = self._read_yes_no(arguments, "filter_include_descendants", True)

        client = await self.get_client(ctx=ctx)
        result = await client.trigger_recommendation_run(
            period_start=self._period_start_of_a_whole_day(period_start),
            period_end=self._period_end_of_a_whole_day(period_end),
            filter_agent=arguments.get("filter_agent"),
            filter_product_id=arguments.get("filter_product_id"),
            filter_trace_type=arguments.get("filter_trace_type"),
            filter_consuming_org_id=arguments.get("filter_consuming_org_id"),
            filter_environment=arguments.get("filter_environment", ""),
            filter_department_id=arguments.get("filter_department_id", ""),
            filter_include_descendants=include_descendants,
            exclude_investigator_ids=arguments.get("exclude_investigator_ids"),
        )
        run_id = result.get("runId")
        if run_id is None:
            raise ToolError(
                message="Backend returned no runId for trigger_run",
                error_code=ErrorCodes.API_ERROR,
                suggestions=[
                    "Retry the trigger_run call; if it persists, contact support",
                ],
            )
        return self.formatter.format_success_response(
            message=f"Analysis run triggered: {run_id} "
                    f"(status: {result.get('status', 'running')})",
            data=result,
            action="trigger_run",
        )

    async def _handle_submit_feedback(
        self,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        run_id = arguments.get("run_id")
        recommendation_id = arguments.get("recommendation_id")
        feedback_action = arguments.get("feedback_action")

        for field, value in (
            ("run_id", run_id),
            ("recommendation_id", recommendation_id),
            ("feedback_action", feedback_action),
        ):
            if not value:
                raise create_structured_validation_error(
                    message=f"{field} is required for action='submit_feedback'",
                    field=field, value=value,
                    suggestions=[
                        "feedback_action must be one of: acknowledged | implemented | "
                        "dismissed | not_applicable | already_aware"
                    ],
                )

        client = await self.get_client(ctx=ctx)
        result = await client.submit_recommendation_feedback(
            cast(str, run_id),
            cast(str, recommendation_id),
            cast(str, feedback_action),
            dismissal_reason=arguments.get("dismissal_reason", ""),
            confidence_rating=int(arguments.get("confidence_rating", 0)),
            realized_savings=arguments.get("realized_savings", 0),
            realized_savings_currency=arguments.get("realized_savings_currency", "USD"),
            realized_savings_measured_at=arguments.get("realized_savings_measured_at"),
        )
        return self.formatter.format_success_response(
            message=f"Feedback recorded for recommendation {recommendation_id}",
            data=result,
            action="submit_feedback",
        )

    async def _get_supported_actions(self) -> List[str]:
        return [
            "trigger_run", "get_run", "list_runs",
            "submit_feedback", "list_feedback", "list_investigators",
            "get_capabilities", "get_examples", "get_agent_summary",
        ]

    async def _handle_get_capabilities(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        response = self.formatter.format_success_response(
            message=f"Capabilities for {self.public_tool_name}",
            data={
                "tool_name": self.public_tool_name,
                "supported_actions": await self._get_actions_of_called_tool(),
                "description": self.tool_description,
                "default_max_results": self.DEFAULT_MAX_RESULTS,
                "hard_cap_max_results": self.HARD_CAP_MAX_RESULTS,
                "default_slim_on_get_run": True,
                "refused_arguments": {
                    IGNORED_CODING_ASSISTANT_SWITCH: (
                        f"Refused by trigger_run: {IGNORED_CODING_ASSISTANT_SWITCH_REASON}"
                    ),
                },
            },
            action="get_capabilities",
        )
        # BACK-3170: this tool's advertised MCP schema lists only action and a
        # params object, so the per-action names have to be documented here.
        return [*response, *await self.parameter_reference_block()]

    async def _handle_get_examples(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        examples_md = (
            f"# {self.public_tool_name} — Usage examples\n\n"
            "## Discover detectors\n"
            "`action=list_investigators` — returns the catalog so you can pass valid IDs "
            "to `exclude_investigator_ids` on trigger_run.\n\n"
            f"## Trigger an analysis run with {public_tool_for(self.tool_name, 'trigger_run')} (async)\n"
            "`action=trigger_run`, `period_start=2026-01-01T00:00:00Z`, "
            "`period_end=2026-01-31T23:59:59Z`. Returns immediately with `runId` and "
            "`status=running`. Poll `get_run` until status is one of "
            f"`completed | partial | failed | cancelled`. {INSIGHTS_RUN_SCOPE}\n\n"
            f"## Scope a run to one department with {public_tool_for(self.tool_name, 'trigger_run')}\n"
            "`action=trigger_run`, `period_start=...`, `period_end=...`, "
            "`filter_department_id=\"173\"` — a string, per the schema; resolve the id with "
            f"`{tool_call('manage_customers', 'list_departments')}`; the filter takes a single "
            "id string, not a list. Sub-departments are included by default; pass "
            "`filter_include_descendants=false` for that department alone. "
            "Departments are gated by the per-tenant org-unit-attribution-enabled "
            "feature flag, so `list_departments` answering 403 means the dimension "
            "is unavailable for the tenant.\n\n"
            "## Read a run (compact)\n"
            "`action=get_run`, `run_id=<id>` — defaults to slim mode (compact "
            "`recommendationsSummary`). Pass `slim=false` to get raw findingsJson + "
            "parsedFindings.\n\n"
            "## List recent runs\n"
            "`action=list_runs`, optional `status=completed`, `since=2026-10-01`, "
            "`until=2026-10-14` (both days included, as whole UTC days; an ISO 8601 "
            "time also works and is UTC when it has no zone), `triggered_by=api`, `max_results=200` (auto-paginates up to "
            f"{AIInsightsManagement.HARD_CAP_MAX_RESULTS}). When more runs exist the "
            "response carries `next_cursor`; pass it back unchanged as `cursor`, with "
            "the same filters, for the following runs.\n\n"
            f"## Submit feedback with {public_tool_for(self.tool_name, 'submit_feedback')}\n"
            "`action=submit_feedback`, `run_id`, `recommendation_id`, "
            "`feedback_action=implemented`, optional `realized_savings`, "
            "`realized_savings_currency` (default USD).\n"
        )
        return self.formatter.format_success_response(
            message=f"Usage examples for {self.public_tool_name}",
            data={"examples_markdown": examples_md},
            action="get_examples",
        )

    async def _handle_get_agent_summary(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        summary = (
            f"{self.public_tool_name} covers Revenium's AI cost-intelligence pipeline. "
            f"Trigger a run with {public_tool_for(self.tool_name, 'trigger_run')} "
            "(async: returns runId; poll get_run until status!=running), "
            f"then read findings via get_run on {public_tool_for(self.tool_name, 'get_run')} "
            "(defaults to compact slim mode). "
            "List endpoints auto-paginate up to a hard cap of "
            f"{AIInsightsManagement.HARD_CAP_MAX_RESULTS}; list_runs returns "
            "next_cursor when more runs exist (pass it back as cursor to continue), "
            "and list_feedback flags possibly_truncated instead. "
            f"Submit feedback per recommendation with {public_tool_for(self.tool_name, 'submit_feedback')} "
            "to record outcomes."
        )
        return self.formatter.format_success_response(
            message=f"Agent summary for {self.public_tool_name}",
            data={"summary": summary},
            action="get_agent_summary",
        )

    async def _get_input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": await self._get_supported_actions()},
                "run_id": {"type": "string"},
                "recommendation_id": {"type": "string"},
                "feedback_action": {
                    "type": "string",
                    "enum": [
                        "acknowledged", "implemented", "dismissed",
                        "not_applicable", "already_aware",
                    ],
                },
                "period_start": {
                    "type": "string",
                    "description": (
                        "ISO 8601 datetime, or a yyyy-MM-dd UTC day from its first instant"
                    ),
                },
                "period_end": {
                    "type": "string",
                    "description": (
                        "ISO 8601 datetime, or a yyyy-MM-dd UTC day through its last instant"
                    ),
                },
                "filter_agent":             {"type": "array", "items": {"type": "string"}},
                "filter_product_id":        {"type": "array", "items": {"type": "string"}},
                "filter_trace_type":        {"type": "array", "items": {"type": "string"}},
                "filter_consuming_org_id":  {"type": "array", "items": {"type": "string"}},
                "filter_environment":       {"type": "string"},
                "filter_department_id": {
                    "type": "string",
                    "description": DEPARTMENT_FILTER_DESCRIPTION,
                },
                **deprecated_argument_properties("filter_department_id", "string"),
                "filter_include_descendants": {
                    "type": "boolean",
                    "description": INCLUDE_DESCENDANTS_DESCRIPTION,
                },
                "exclude_investigator_ids": {"type": "array", "items": {"type": "string"}},
                "slim": {"type": "boolean"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 1000},
                "cursor": {"type": "string"},
                "status": {"type": "string"},
                "since": {
                    "type": "string",
                    "description": "Runs created at or after this: a yyyy-MM-dd UTC day "
                                   "or an ISO 8601 time; a time without a zone is UTC",
                },
                "until": {
                    "type": "string",
                    "description": "Runs created at or before this: a yyyy-MM-dd UTC day "
                                   "(the whole day is included) or an ISO 8601 time; a "
                                   "time without a zone is UTC",
                },
                "triggered_by": {"type": "string"},
                "dismissal_reason": {"type": "string"},
                "confidence_rating": {"type": "integer", "minimum": -1, "maximum": 1},
                "realized_savings": {
                    "type": "number",
                    "description": "Savings realized by implementing the recommendation, in realized_savings_currency (default USD); used with feedback_action=implemented",
                },
                "realized_savings_currency": {"type": "string"},
                "realized_savings_measured_at": {"type": "string"},
            },
            "required": ["action"],
        }

    def _format_api_error(
        self, error: ReveniumAPIError,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Translate the handful of known RFC 7807 codes into friendly guidance.

        Only codes with a bespoke, actionable render are handled here (the
        not-found / disabled / backend-unavailable translations). Every other
        error — including auth failures — is re-raised so FastMCP marks the
        response envelope isError:true instead of hiding the failure in
        success-shaped content text.
        """
        code = getattr(error, "code", None)
        raw_message = str(getattr(error, "message", None) or error)

        if code == "AI_RECOMMENDATIONS_DISABLED":
            # An authorization state, not an informational one: raise so the
            # envelope carries isError:true while keeping the friendly guidance.
            raise ToolError(
                message="AI recommendations is not enabled for this team.",
                error_code=ErrorCodes.API_AUTHORIZATION,
                suggestions=[
                    "Contact your Revenium admin to enable AI Recommendations for this tenant",
                ],
            )
        if code == "IDEMPOTENCY_BACKEND_UNAVAILABLE":
            raise ToolError(
                message="AI Insights backend is temporarily unavailable. Retry shortly.",
                error_code=ErrorCodes.RESOURCE_UNAVAILABLE,
                suggestions=[
                    "Wait 10-30 seconds and retry; if it persists, contact support",
                ],
            )
        if code == "NOT_FOUND":
            raise ToolError(
                message=raw_message,
                error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                suggestions=[
                    "Confirm the run_id / recommendation_id from list_runs or trigger_run",
                ],
            )
        # Unknown code (or no code, e.g. auth failures) has no bespoke render;
        # re-raise so FastMCP surfaces it with isError:true rather than burying
        # it in success-shaped content text.
        raise error
