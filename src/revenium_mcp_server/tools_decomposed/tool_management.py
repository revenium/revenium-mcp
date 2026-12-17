"""Consolidated tool registry management following MCP best practices.

This module implements ToolManagement(ToolBase) for the Revenium Tool
Registry API, covering 26 actions: 9 CRUD, 4 event-metering, 10 analytics, 3 introspection.
"""

import difflib
import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    FrozenSet,
    List,
    NoReturn,
    Optional,
    Tuple,
    Union,
    get_args,
)

if TYPE_CHECKING:
    from ..analytics.tool_reports import ToolReportRead
    from ..auth.tenant_context import TenantContext

from loguru import logger
from mcp.types import EmbeddedResource, ImageContent, TextContent

from ..analytics_parameters import TimePeriod
from ..auth import auth_mode
from ..analytics_window import CALENDAR_RANGE_MAX_DAYS, CalendarRangeError, capped_utc_instant_bounds
from ..client import ReveniumAPIError, ReveniumClient
from ..common.tool_surface import public_tool_for
from ..common.error_handling import (
    ErrorCodes,
    ToolError,
    create_structured_missing_parameter_error,
    create_structured_validation_error,
    raise_unknown_action_error,
)
from ..common.formatting import format_page_count_heading
from ..common.sample_coverage import platform_total
from ..common.tool_surface import tool_call
from ..common.usage_submission import (
    TOOL_EVENTS_UNAVAILABLE_NOTE,
    refuse_metering_write_without_metering_key,
    submission_text,
    without_refused_metering_writes,
)
from ..common.validation import apply_filter_allowlist, validate_pagination_params
from ..introspection.metadata import (
    ToolCapability,
    ToolType,
)
from ..validators import InputValidator
from ..tool_analytics_reports import (
    AGENT_TOOL_BREAKDOWN,
    COST_BY_TOOL,
    COST_BY_TOOL_AGENT,
    COST_BY_TOOL_AGGREGATED,
    COST_BY_TOOL_PROVIDER,
    COST_BY_TOOL_PROVIDER_AGGREGATED,
    TOOL_LATENCY,
    TOOL_SUCCESS_RATE,
    TOP_TOOLS_BY_CALL_COUNT,
    ToolReport,
    ToolReportWindow,
)
from .unified_tool_base import ToolBase

# snake_case filter name -> camelCase query parameter, bounded to what the
# endpoint declares. Verified 2026-08-28 against hypercurrent origin/develop
# ToolController.list: @RequestParam query / teamId / type plus a Pageable
# (page, size, sort). teamId and page/size are set by the client. `query` and
# `type` are declared but not yet applied server-side ("reserved for future
# use" in the controller), so they are accepted here without being advertised
# as working filters.
_TOOL_FILTER_MAP: Dict[str, str] = {
    "query": "query",
    "type": "type",
    "sort": "sort",
}

# Verified 2026-08-28 against hypercurrent origin/develop
# ToolEventController.list ("/events"): @RequestParam query / teamId / type,
# a Pageable (page, size, sort) and a ToolEventSearchRequest @ParameterObject
# whose fields are the remaining names below
# (model/repository/specification/ToolEventSearchRequest.kt).
_TOOL_EVENT_FILTER_MAP: Dict[str, str] = {
    "query": "query",
    "type": "type",
    "sort": "sort",
    "start_date": "startDate",
    "end_date": "endDate",
    "tool_id": "toolId",
    "tool_name": "toolName",
    "tool_type": "toolType",
    "operation": "operation",
    "transaction_id": "transactionId",
    "product_id": "productId",
    "charge_min": "chargeMin",
    "charge_max": "chargeMax",
}


@dataclass(frozen=True)
class _ToolReportAction:
    """The report behind a manage_tools analytics action, the title its answer carries, and whether it holds cost."""

    report: ToolReport
    title: str
    has_cost: bool = True


_TOOL_REPORT_ACTIONS: Dict[str, _ToolReportAction] = {
    "get_cost_breakdown": _ToolReportAction(COST_BY_TOOL, "Cost breakdown"),
    "get_top_tools": _ToolReportAction(TOP_TOOLS_BY_CALL_COUNT, "Top tools", has_cost=False),
    "get_success_rate": _ToolReportAction(TOOL_SUCCESS_RATE, "Success rate", has_cost=False),
    "get_latency": _ToolReportAction(TOOL_LATENCY, "Tool latency", has_cost=False),
    "get_cost_aggregated": _ToolReportAction(COST_BY_TOOL_AGGREGATED, "Aggregated cost per tool"),
    "get_cost_by_agent": _ToolReportAction(COST_BY_TOOL_AGENT, "Cost by agent"),
    "get_agent_breakdown": _ToolReportAction(AGENT_TOOL_BREAKDOWN, "Agent-tool breakdown"),
    "get_cost_by_provider": _ToolReportAction(COST_BY_TOOL_PROVIDER, "Cost by provider"),
    "get_cost_by_provider_aggregated": _ToolReportAction(
        COST_BY_TOOL_PROVIDER_AGGREGATED, "Aggregated cost by provider"
    ),
}

_TOOL_REPORT_WINDOW_ARGUMENTS = ("start_date", "end_date", "period")
_TOOL_REPORT_FILTER_ARGUMENTS = ("tool_id", "provider", "agent", "tool_name", "granularity", "group")
_TOOL_PERIODS = tuple(member.value for member in TimePeriod)


def _refuse_tool_report_argument(action: str, name: str, value: Any, accepted: List[str]) -> ToolError:
    return create_structured_validation_error(
        message=(
            f"{name} is not accepted by {action}: the platform's report for this action has no "
            "such filter, so the value would be dropped and the answer would cover every row."
        ),
        field=name,
        value=value,
        suggestions=[
            f"{action} accepts: {', '.join(accepted) or 'no window or filter'}",
            "Remove the argument and retry",
        ],
    )


def _as_list(value: Any) -> List[Any]:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _tool_report_filters(action: str, report: ToolReport, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """The caller's filters under the names ``report`` declares; any other filter is refused."""
    accepted = [*_TOOL_REPORT_WINDOW_ARGUMENTS, *report.filters]
    filters: Dict[str, Any] = {}
    for name in _TOOL_REPORT_FILTER_ARGUMENTS:
        value = arguments.get(name)
        if value is None:
            continue
        if name not in report.filters:
            raise _refuse_tool_report_argument(action, name, value, accepted)
        filters[report.filters[name]] = _as_list(value)
    return filters


def _tool_report_window(arguments: Dict[str, Any]) -> Optional[ToolReportWindow]:
    """start_date/end_date (a yyyy-MM-dd day or an ISO-8601 instant, at most CALENDAR_RANGE_MAX_DAYS apart), or a period name, or the platform default."""
    start, end, period = (arguments.get(name) for name in _TOOL_REPORT_WINDOW_ARGUMENTS)
    if period is not None and (start is not None or end is not None):
        raise create_structured_validation_error(
            message="Pass either period or start_date/end_date, not both",
            field="period",
            value=period,
            suggestions=["Drop period to read start_date to end_date", "Or drop the dates to read the period"],
        )
    if period is not None:
        period = str(period).upper()
        if period not in _TOOL_PERIODS:
            raise create_structured_validation_error(
                message=f"Unsupported period: {period}",
                field="period",
                value=period,
                suggestions=[f"Pass one of: {', '.join(_TOOL_PERIODS)}"],
            )
        return ToolReportWindow.of(period)
    if start is None and end is None:
        return None
    if start is None or end is None:
        missing = "start_date" if start is None else "end_date"
        raise create_structured_validation_error(
            message="start_date and end_date go together: pass both or neither",
            field=missing,
            value=None,
            suggestions=["Pass both, for example start_date='2026-09-01' and end_date='2026-09-30'"],
        )
    try:
        start_date, end_date = capped_utc_instant_bounds(start, end)
    except CalendarRangeError as error:
        raise create_structured_validation_error(
            message=str(error),
            field=error.field,
            value=arguments.get(error.field),
            suggestions=[
                "Pass yyyy-MM-dd days (both included) or ISO-8601 instants with Z or an offset",
                f"Keep the range to at most {CALENDAR_RANGE_MAX_DAYS} days",
            ],
        ) from None
    return ToolReportWindow(start=start_date, end=end_date)


def _render_tool_report(action: str, read: "ToolReportRead") -> str:
    # Deferred import: module-level import would trigger a circular
    # import chain through analytics/__init__.py.
    from ..analytics.cost_enrichment import enrich_cost_response  # noqa: PLC0415
    from ..analytics.envelope_reads import with_unread_pages_notice  # noqa: PLC0415

    report_action = _TOOL_REPORT_ACTIONS[action]
    body: Any = read.envelope
    if report_action.has_cost:
        body = enrich_cost_response(body)
    text = f"{report_action.title} ({read.window}):\n{json.dumps(body, indent=2)}"
    return with_unread_pages_notice(text, read.unread)


@lru_cache(maxsize=1)
def _tool_type_values() -> Tuple[str, ...]:
    """Tool categories the platform accepts, read off the generated contract model.

    BACK-2936: this list used to be hand-typed here and had drifted a value
    short (``HUMAN`` was missing), so a client that validated against the
    advertised schema could not create a category the server persists happily.
    Deriving it from ``ToolResource.toolType`` in the BACK-2868 generated models
    means the next contract change lands here with the codegen refresh instead
    of waiting for someone to notice.

    The generated module is large and nothing on the startup path needs it, so
    it is imported on first use rather than at module import.
    """
    from ..generated.hypercurrent_models import ToolResource  # noqa: PLC0415

    annotation = ToolResource.model_fields["toolType"].annotation
    for candidate in (annotation, *get_args(annotation)):
        if isinstance(candidate, type) and issubclass(candidate, Enum):
            return tuple(str(member.value) for member in candidate)
    raise RuntimeError(
        "ToolResource.toolType is no longer an enum in the generated models — "
        "refresh specs/openapi/hypercurrent.json and the generated models, then "
        "re-derive the advertised tool categories."
    )


# The ToolResource fields a create or update writes (specs/openapi/hypercurrent.json).
# The platform ignores any other key without an error, so a misspelled or
# invented field read as success and changed nothing (BACK-2936 for version,
# BACK-5083 for the rest).
_TOOL_WRITE_FIELDS: Tuple[str, ...] = (
    "name",
    "toolId",
    "toolType",
    "toolProvider",
    "description",
    "enabled",
    "pricing",
    "teamId",
)
# The rest of the record, which the platform sets itself, each with the write
# that changes it. An update may echo these back unchanged from a get.
_PLATFORM_SET_TOOL_FIELDS: Dict[str, str] = {
    "id": "",
    "label": "send name to change it",
    "plan": "send pricing to change it",
    "team": "send teamId to change it",
    "created": "",
    "updated": "",
    "resourceType": "",
    "configSource": "",
    "_links": "",
}
_NO_VERSION_FIELD_REASON = (
    "The platform's tool record has no version field, so a value sent here "
    "would be accepted and then discarded, and no read would ever return it."
)


# BACK-4696: the platform PUT requires name, toolId and toolType, keeps the
# stored value of any other field left out, and defaults a missing enabled to
# true. An update sends these four from the stored tool under the caller's
# change. Stored pricing is not resent: a non-null pricing rebuilds the plan.
_TOOL_PUT_FIELDS: Tuple[str, ...] = ("name", "toolId", "toolType", "enabled")
_PARTIAL_UPDATE_NOTE = (
    "replace is an alias for update; both are partial updates: the stored tool's "
    f"{', '.join(_TOOL_PUT_FIELDS[:-1])} and {_TOOL_PUT_FIELDS[-1]} are sent back with only "
    "the fields in tool_data changed"
)


def _folded(key: str) -> str:
    return key.replace("_", "").replace("-", "").lower()


def _stored_spelling(key: str) -> Optional[str]:
    """The written tool field ``key`` most likely means, or None."""
    for field in _TOOL_WRITE_FIELDS:
        if _folded(field) == _folded(key):
            return field
    close = difflib.get_close_matches(key, _TOOL_WRITE_FIELDS, n=1, cutoff=0.6)
    return close[0] if close else None


def _refused_key_label(key: str) -> str:
    if key in _PLATFORM_SET_TOOL_FIELDS:
        hint = _PLATFORM_SET_TOOL_FIELDS[key]
        return f"{key} (set by the platform; {hint})" if hint else f"{key} (set by the platform)"
    spelling = _stored_spelling(key)
    return f"{key} (did you mean {spelling}?)" if spelling else key


def _refused_key_suggestions(refused: List[str]) -> List[str]:
    renames = [
        f"Send {spelling} instead of {key}"
        for key in refused
        if key not in _PLATFORM_SET_TOOL_FIELDS and (spelling := _stored_spelling(key))
    ]
    suggestions = [*renames, f"Remove {', '.join(refused)} from tool_data and retry"]
    if "version" in refused:
        suggestions.append("Carry the version in the tool name or description if you need to track it")
    suggestions.append(f"Use {tool_call('manage_tools', 'get_capabilities')} to see the fields the tool record stores")
    return suggestions


def _refuse_tool_fields(refused: List[str], tool_data: Dict[str, Any]) -> NoReturn:
    message = (
        f"The Tool Registry cannot write tool_data {', '.join(_refused_key_label(key) for key in refused)}. "
        "Nothing was sent: the platform ignores these keys and would have reported success. "
        f"Fields a create or update writes: {', '.join(_TOOL_WRITE_FIELDS)}."
    )
    if "version" in refused:
        message += f" {_NO_VERSION_FIELD_REASON}"
    raise create_structured_validation_error(
        message=message,
        field=f"tool_data.{refused[0]}",
        value={key: tool_data[key] for key in refused},
        suggestions=_refused_key_suggestions(refused),
        examples={"stored_fields": list(_TOOL_WRITE_FIELDS)},
    )


def _reject_unstored_tool_fields(tool_data: Dict[str, Any], *, echo_allowed: bool = False) -> None:
    """Refuse every tool_data key a write cannot store, before any request.

    With ``echo_allowed`` the platform-set keys of a get record pass here and
    are compared with the stored tool by ``_reject_changed_platform_fields``.
    """
    accepted = set(_TOOL_WRITE_FIELDS) | (set(_PLATFORM_SET_TOOL_FIELDS) if echo_allowed else set())
    refused = [key for key in tool_data if key not in accepted]
    if refused:
        _refuse_tool_fields(refused, tool_data)


def _reject_changed_platform_fields(tool_data: Dict[str, Any], stored: Dict[str, Any]) -> None:
    """Refuse a platform-set key whose value differs from the stored tool's."""
    changed = [
        key for key in tool_data if key in _PLATFORM_SET_TOOL_FIELDS and tool_data[key] != stored.get(key)
    ]
    if changed:
        _refuse_tool_fields(changed, tool_data)


# Observed on dev 2026-10-28: the registry GET answers 400 for a value that is
# not a registry id at all and 403 for an unknown or deleted one; the by-toolId
# GET answers 404. A 5xx is not read as "no such tool" by the event lookups,
# because that refusal tells the caller to register the tool again.
_NO_SUCH_TOOL: FrozenSet[int] = frozenset({403, 404})
_NOT_A_REGISTRY_ID: FrozenSet[int] = _NO_SUCH_TOOL | {400}
# BACK-1098: get and get_by_tool_id keep folding a 500 into "Tool not found",
# the answer the registry gave for a missing id when they were written.
_TOOL_READ_NOT_FOUND: FrozenSet[int] = _NO_SUCH_TOOL | {500}
# Observed on dev 2026-12-02 (BACK-6966): DELETE of an already-deleted id answers
# 403 "Access Denied", the status a refused permission gets too, so a 403 on delete
# is settled by reading the tool.
_DELETE_GONE_OR_REFUSED = 403
_DELETE_NOT_FOUND = 404
_DELETE_ANSWERS_NOTE = (
    "delete of an already-deleted or unknown id answers Tool not found when the registry "
    "answers the delete with 404, or a 403 on it and then 403 or 404 on the read that follows; "
    "unlike get, a 500 on that read is not taken as not found. A refused delete of a tool get still reads is "
    "reported as a missing permission, and one whose read fails says the tool's existence "
    "could not be confirmed"
)


async def _tool_or_none(
    lookup: Callable[[str], Awaitable[Dict[str, Any]]],
    value: str,
    missing: FrozenSet[int],
) -> Optional[Dict[str, Any]]:
    try:
        return await lookup(value)
    except ReveniumAPIError as error:
        if error.status_code in missing:
            return None
        raise


@dataclass(frozen=True)
class _EventToolLookup:
    """What an event action says when the tool_id it was given cannot be resolved."""

    nothing_done: str
    unregistered_suggestions: Tuple[str, ...]
    as_given: str


_RECORD_LOOKUP = _EventToolLookup(
    nothing_done=(
        "Nothing was recorded: the metering endpoint registers an unknown toolId as a new "
        "tool and meters the event against it."
    ),
    unregistered_suggestions=(
        f"Register the tool first with {tool_call('manage_tools', 'create_simple', tool_name='...')}",
    ),
    as_given=(
        f"{tool_call('manage_tools', 'meter_event', event_data={'toolId': '...'})} records "
        "against a toolId exactly as given, and registers it as a new tool if it is unknown"
    ),
)
_READ_LOOKUP = _EventToolLookup(
    nothing_done="No events were read.",
    unregistered_suggestions=(
        "Events of a deleted tool stay readable with "
        f"{tool_call('manage_tools', 'list_events', filters={'tool_id': '...'})}",
    ),
    as_given=(
        f"{tool_call('manage_tools', 'list_events', filters={'tool_id': '...'})} reads the "
        "events of a toolId exactly as given"
    ),
)
_FIND_THE_ID = f"Find the tool's registry id with {tool_call('manage_tools', 'list')}"

_SIMPLE_PRICING_ELEMENT_NAMES: Dict[str, str] = {
    "per_request": "requests",
    "tiered": "requests",
    "flat": "access",
}


def _pricing_help_suggestion() -> str:
    return f"Use {tool_call('manage_tools', 'get_pricing_help')} for pricing structure reference"


def _simple_pricing(pricing_model: str, unit_price: Any) -> Dict[str, Any]:
    element = {
        "name": _SIMPLE_PRICING_ELEMENT_NAMES[pricing_model],
        "unitPrice": unit_price,
        "aggregationType": "COUNT",
    }
    return {"currency": "USD", "elements": [element]}


def _volume_tiers(unit_price: float) -> List[Dict[str, Any]]:
    return [
        {"upTo": 1000, "unitPrice": unit_price},
        {"upTo": 10000, "unitPrice": round(unit_price * 0.8, 6)},
        {"upTo": None, "unitPrice": round(unit_price * 0.5, 6)},
    ]


def _refuse_unregistered_tool(tool_id: str, lookup: _EventToolLookup) -> NoReturn:
    raise ToolError(
        message=f"No registered tool has the registry id or toolId {tool_id!r}. {lookup.nothing_done}",
        error_code=ErrorCodes.RESOURCE_NOT_FOUND,
        field="tool_id",
        value=tool_id,
        suggestions=[
            _FIND_THE_ID,
            *lookup.unregistered_suggestions,
            "IDs are case-sensitive; copy them verbatim",
        ],
    )


def _refuse_a_transaction_id_the_event_log_cannot_find(event_data: Dict[str, Any]) -> None:
    # The metering ingest accepts any text here, but the line item it writes
    # keys on a UUID: LineItemProcessor (hypercurrent transaction-engine)
    # replaces a non-UUID id with one derived from it, and the list_events
    # transactionId filter accepts only a UUID.
    transaction_id = event_data.get("transactionId")
    if transaction_id is None:
        return
    if isinstance(transaction_id, str) and InputValidator.UUID_PATTERN.fullmatch(transaction_id):
        return
    raise create_structured_validation_error(
        message=(
            f"event_data.transactionId {transaction_id!r} is not a UUID. The platform would "
            "meter the event under a different id it derives from this one, so neither this id "
            "nor list_events(filters={'transaction_id': ...}) would find it. Nothing was sent."
        ),
        field="event_data.transactionId",
        value=transaction_id,
        suggestions=[
            "Pass a UUID in the 8-4-4-4-12 form, e.g. '123e4567-e89b-12d3-a456-426614174000'",
            "Or omit transactionId and the platform assigns a UUID",
        ],
    )


def _refuse_unresolvable_tool_id(tool_id: str, lookup: _EventToolLookup) -> NoReturn:
    raise ToolError(
        message=(
            f"{tool_id!r} cannot be checked against the Tool Registry: it has no lookup for a "
            f"toolId containing '/'. {lookup.nothing_done}"
        ),
        error_code=ErrorCodes.VALIDATION_ERROR,
        field="tool_id",
        value=tool_id,
        suggestions=[f"{_FIND_THE_ID} and pass that instead", lookup.as_given],
    )


class ToolManager:
    """Internal manager for tool registry CRUD, event-metering, and analytics operations."""

    def __init__(self, client: ReveniumClient) -> None:
        """Initialize tool manager with client."""
        self.client = client

    async def list_tools(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List tools with pagination."""
        arguments = validate_pagination_params(arguments, action="list tools")
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        filters = apply_filter_allowlist(
            arguments.get("filters"), _TOOL_FILTER_MAP, action="list"
        )
        response = await self.client.list_tools(page=page, size=size, **filters)
        tools = self.client._extract_embedded_data(response)
        page_info = self.client._extract_pagination_info(response)
        return {
            "action": "list",
            "tools": tools,
            "pagination": page_info,
            "total_found": len(tools),
            "total_records": platform_total(page_info),
            "page": page,
        }

    @staticmethod
    def _raise_tool_not_found(tool_id: str, lookup: str) -> NoReturn:
        """Raise a structured RESOURCE_NOT_FOUND ToolError for a missing tool.

        Mirrors the pattern manage_customers uses for team/user lookups so the
        caller sees "Tool not found" instead of a passthrough HTTP 500
        (BACK-1098, same class as BACK-910).
        """
        raise ToolError(
            message=f"Tool not found for {lookup}: {tool_id!r}",
            error_code=ErrorCodes.RESOURCE_NOT_FOUND,
            field="tool_id",
            value=tool_id,
            suggestions=[
                "Verify the tool ID exists using list(action='list')",
                "Use search(query='...') to look up tools by name",
                "Check that the ID was copied verbatim — IDs are case-sensitive",
            ],
        )

    async def get_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get specific tool by ID."""
        tool_id = arguments.get("tool_id")
        if not tool_id:
            raise create_structured_missing_parameter_error(
                parameter_name="tool_id",
                action="get tool",
                examples={
                    "usage": "get(tool_id='X5oon5')",
                    "valid_format": "Tool ID should be a string identifier",
                },
            )
        # Folding these statuses into "Tool not found" also keeps cross-tenant
        # existence from being inferred.
        tool = await _tool_or_none(self.client.get_tool, tool_id, _TOOL_READ_NOT_FOUND)
        if tool is None:
            self._raise_tool_not_found(tool_id, lookup="id")
        return tool

    async def get_by_tool_id(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get specific tool by team-scoped toolId."""
        tool_id = arguments.get("tool_id")
        if not tool_id:
            raise create_structured_missing_parameter_error(
                parameter_name="tool_id",
                action="get tool by tool ID",
                examples={
                    "usage": "get_by_tool_id(tool_id='my-tool-id')",
                    "valid_format": "Team-scoped tool identifier",
                },
            )
        tool = await _tool_or_none(self.client.get_tool_by_tool_id, tool_id, _TOOL_READ_NOT_FOUND)
        if tool is None:
            self._raise_tool_not_found(tool_id, lookup="toolId")
        return tool

    async def create_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new tool."""
        tool_data = arguments.get("tool_data")
        if not tool_data:
            raise create_structured_missing_parameter_error(
                parameter_name="tool_data",
                action="create tool",
                examples={
                    "usage": tool_call(
                        "manage_tools",
                        "create",
                        tool_data={"name": "My Tool", "toolId": "my-tool", "toolType": "MCP_SERVER"},
                    ),
                    "required_fields": ["name"],
                },
            )
        _reject_unstored_tool_fields(tool_data)
        if "pricing" in tool_data:
            self._require_valid_pricing(
                tool_data["pricing"],
                [
                    _pricing_help_suggestion(),
                    "Use create_simple action for convenience pricing setup",
                ],
            )
        # Inject teamId from auth context — server requires it and rejects with HTTP 400
        # otherwise. Mirrors the pattern used by create_simple and customer_management
        # subscriber/team creation. See BACK-1095 (and BACK-911 for the broader pattern).
        if "teamId" not in tool_data:
            tool_data["teamId"] = self.client.team_id
        return await self.client.create_tool(tool_data)

    async def update_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Update a tool (PUT)."""
        tool_id = arguments.get("tool_id")
        if not tool_id:
            raise create_structured_missing_parameter_error(
                parameter_name="tool_id",
                action="update tool",
                examples={"usage": "update(tool_id='X5oon5', tool_data={...})"},
            )
        tool_data = arguments.get("tool_data", {})
        if not tool_data:
            raise create_structured_missing_parameter_error(
                parameter_name="tool_data",
                action="update tool",
                examples={"usage": "update(tool_id='X5oon5', tool_data={'name': 'Updated Name'})"},
            )
        _reject_unstored_tool_fields(tool_data, echo_allowed=True)
        if "pricing" in tool_data:
            self._require_valid_pricing(tool_data["pricing"], [_pricing_help_suggestion()])
        stored = await self.get_tool({"tool_id": tool_id})
        if not isinstance(stored, dict) or not stored.get("toolId") or not stored.get("toolType"):
            raise ToolError(
                message=f"Could not read tool {tool_id} to update it",
                error_code=ErrorCodes.API_ERROR,
                field="tool_id",
                value=tool_id,
                suggestions=["Check the id with get or list"],
            )
        _reject_changed_platform_fields(tool_data, stored)
        body = {field: stored[field] for field in _TOOL_PUT_FIELDS if stored.get(field) is not None}
        body.update({field: value for field, value in tool_data.items() if field in _TOOL_WRITE_FIELDS})
        body.setdefault("teamId", self.client.team_id)
        return await self.client.update_tool(tool_id, body)

    async def delete_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Delete a tool by ID."""
        tool_id = arguments.get("tool_id")
        if not tool_id:
            raise create_structured_missing_parameter_error(
                parameter_name="tool_id",
                action="delete tool",
                examples={"usage": "delete(tool_id='X5oon5')"},
            )
        try:
            return await self.client.delete_tool(tool_id)
        except ReveniumAPIError as error:
            if error.status_code == _DELETE_NOT_FOUND:
                self._raise_tool_not_found(tool_id, lookup="id")
            if error.status_code != _DELETE_GONE_OR_REFUSED:
                raise
        await self._settle_refused_delete(tool_id)

    async def _settle_refused_delete(self, tool_id: str) -> NoReturn:
        """Tell a tool that is gone from one this key may not delete, by reading it."""
        try:
            stored = await _tool_or_none(self.client.get_tool, tool_id, _NO_SUCH_TOOL)
        except ReveniumAPIError as read_failure:
            raise self._delete_unconfirmed(tool_id, read_failure) from read_failure
        if stored is None:
            self._raise_tool_not_found(tool_id, lookup="id")
        raise self._delete_refused(tool_id)

    @staticmethod
    def _delete_unconfirmed(tool_id: str, read_failure: ReveniumAPIError) -> ToolError:
        return ToolError(
            message=(
                f"The Tool Registry refused to delete tool {tool_id!r} (HTTP 403), the answer it "
                "gives both for a tool that is already gone and for an API key not allowed to "
                f"delete it. Reading the tool to tell the two apart failed ({read_failure}), so "
                "whether the tool still exists is not confirmed."
            ),
            error_code=ErrorCodes.API_ERROR,
            field="tool_id",
            value=tool_id,
            suggestions=[
                "Retry the delete: once the registry answers the read, a tool that is gone "
                "answers Tool not found and one this key may not delete answers a refused permission",
                f"Look for the tool with {tool_call('manage_tools', 'list')}",
            ],
        )

    @staticmethod
    def _delete_refused(tool_id: str) -> ToolError:
        return ToolError(
            message=(
                f"The Tool Registry refused to delete tool {tool_id!r} (HTTP 403), and the tool "
                "still exists: get reads it. This API key can read the tool but is not allowed "
                "to delete it."
            ),
            error_code=ErrorCodes.API_AUTHORIZATION,
            field="tool_id",
            value=tool_id,
            suggestions=[
                "Delete it with an API key or login allowed to change the Tool Registry",
                f"Confirm the tool with {tool_call('manage_tools', 'get', tool_id=tool_id)}",
            ],
        )

    async def search_tools(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Search tools by query.

        The Tool Registry GET endpoint accepts a ``name`` query parameter but
        the live server currently ignores it and returns the unfiltered list,
        so callers got every tool back regardless of ``query`` (BACK-1138 —
        same shape as BACK-927 for ``search_ai_models``). Until the server
        implements proper filtering, fall back to a client-side substring
        match on the returned page and surface a ``filter_warning`` so the
        caller knows the search is limited to the requested page of the
        unfiltered list.
        """
        arguments = validate_pagination_params(arguments, action="search tools")
        query = (arguments.get("query") or "").strip()
        if not query:
            raise create_structured_missing_parameter_error(
                parameter_name="query",
                action="search tools",
                examples={
                    "usage": "search(query='billing')",
                    "valid_format": "non-empty substring matched against tool name and description",
                    "examples": [
                        "search(query='billing')",
                        "search(query='openai')",
                    ],
                },
            )
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        response = await self.client.search_tools(query=query, page=page, size=size)
        tools = self.client._extract_embedded_data(response)
        page_info = self.client._extract_pagination_info(response)

        needle = query.lower()
        matched = [
            t
            for t in tools
            if needle in str(t.get("name", "")).lower()
            or needle in str(t.get("description", "")).lower()
        ]
        result: Dict[str, Any] = {
            "action": "search",
            "query": query,
            # Raw server page metadata (totalElements/totalPages reflect the
            # unfiltered tenant list, not the client-filtered match set —
            # use total_found below for the actual match count on this page).
            "pagination": page_info,
            "tools": matched,
            "total_found": len(matched),
        }
        # Emit filter_warning whenever there is a possibility the caller is
        # missing matches: either we found some on this page (more may exist
        # on other pages) OR this page returned zero matches but the server
        # reports more pages to scan. Suppressing the warning on a true dead
        # end (zero matches AND only one page) avoids the misleading "phantom
        # matches elsewhere" hint Tessie iter-1 flagged, while still keeping
        # callers from prematurely concluding "no such tool exists" when the
        # server actually has more pages to look at (Greptile iter-1 P1).
        more_pages = page_info.get("totalPages", 1) > 1
        if matched or more_pages:
            result["filter_warning"] = (
                "Search is applied client-side on the requested page only. The "
                "Tool Registry server does not yet filter by query, so matches "
                "beyond this page are not returned. Increase 'size' or paginate "
                "via list_tools for a wider sweep."
            )
        return result

    async def meter_event(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Submit a tool/function call for metering via global endpoint."""
        event_data = arguments.get("event_data", {})
        if not event_data:
            raise create_structured_missing_parameter_error(
                parameter_name="event_data",
                action="meter tool event",
                examples={"usage": "meter_event(event_data={'toolId': 'tool_123', ...})"},
            )
        _refuse_a_transaction_id_the_event_log_cannot_find(event_data)
        return await self.client.meter_tool_event(event_data)

    async def list_events(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List tool event logs via global filterable endpoint."""
        arguments = validate_pagination_params(arguments, action="list tool events")
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        filters = apply_filter_allowlist(
            arguments.get("filters"), _TOOL_EVENT_FILTER_MAP, action="list_events"
        )
        return await self.client.list_tool_events(page=page, size=size, **filters)

    async def read_tool_report(self, action: str, arguments: Dict[str, Any]) -> "ToolReportRead":
        """Read every page of the report behind a tool analytics action, under the platform's names."""
        # Deferred import: module-level import would trigger a circular
        # import chain through analytics/__init__.py.
        from ..analytics.tool_reports import read_tool_report  # noqa: PLC0415

        report = _TOOL_REPORT_ACTIONS[action].report
        filters = _tool_report_filters(action, report, arguments)
        return await read_tool_report(self.client, report, _tool_report_window(arguments), filters)

    async def get_cost_breakdown(self, arguments: Dict[str, Any]) -> "ToolReportRead":
        """Get cost breakdown by tool over time."""
        return await self.read_tool_report("get_cost_breakdown", arguments)

    async def get_top_tools(self, arguments: Dict[str, Any]) -> "ToolReportRead":
        """Get tools ranked by call count."""
        return await self.read_tool_report("get_top_tools", arguments)

    async def get_success_rate(self, arguments: Dict[str, Any]) -> "ToolReportRead":
        """Get success rate per tool."""
        return await self.read_tool_report("get_success_rate", arguments)

    async def get_latency(self, arguments: Dict[str, Any]) -> "ToolReportRead":
        """Get average execution duration per tool."""
        return await self.read_tool_report("get_latency", arguments)

    async def _registered_tool_id(self, tool_id: str, lookup: _EventToolLookup) -> str:
        """The toolId of the registered tool ``tool_id`` names, read as a registry id first.

        The event endpoints key on toolId while get, update and delete take the
        registry id, and the metering ingest registers any toolId it has not
        seen as a new tool (BACK-5127), so a value naming no tool is refused.
        """
        tool = await _tool_or_none(self.client.get_tool, tool_id, _NOT_A_REGISTRY_ID)
        if tool is None:
            if "/" in tool_id:
                _refuse_unresolvable_tool_id(tool_id, lookup)
            tool = await _tool_or_none(
                self.client.get_tool_by_tool_id, tool_id, _NO_SUCH_TOOL
            )
        if not tool or not tool.get("toolId"):
            _refuse_unregistered_tool(tool_id, lookup)
        return str(tool["toolId"])

    async def record_event(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Record an event for a specific tool via per-tool endpoint."""
        tool_id = arguments.get("tool_id")
        if not tool_id:
            raise create_structured_missing_parameter_error(
                parameter_name="tool_id",
                action="record tool event",
                examples={"usage": "record_event(tool_id='X5oon5', event_data={...})"},
            )
        event_data = arguments.get("event_data", {})
        if not event_data:
            raise create_structured_missing_parameter_error(
                parameter_name="event_data",
                action="record tool event",
                examples={
                    "usage": "record_event(tool_id='X5oon5', event_data={'type': 'invocation', 'durationMs': 150})"
                },
            )
        _refuse_a_transaction_id_the_event_log_cannot_find(event_data)
        registered = await self._registered_tool_id(tool_id, _RECORD_LOOKUP)
        return await self.client.record_tool_event(registered, event_data)

    async def get_events(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get events for a specific tool via per-tool endpoint."""
        tool_id = arguments.get("tool_id")
        if not tool_id:
            raise create_structured_missing_parameter_error(
                parameter_name="tool_id",
                action="get tool events",
                examples={"usage": "get_events(tool_id='X5oon5', page=0, size=20)"},
            )
        arguments = validate_pagination_params(arguments, action="get tool events")
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        registered = await self._registered_tool_id(tool_id, _READ_LOOKUP)
        return await self.client.get_tool_events(registered, page=page, size=size)

    async def get_cost_aggregated(self, arguments: Dict[str, Any]) -> "ToolReportRead":
        """Get aggregated cost per tool."""
        return await self.read_tool_report("get_cost_aggregated", arguments)

    async def get_cost_by_agent(self, arguments: Dict[str, Any]) -> "ToolReportRead":
        """Get tool cost grouped by agent."""
        return await self.read_tool_report("get_cost_by_agent", arguments)

    async def get_agent_breakdown(self, arguments: Dict[str, Any]) -> "ToolReportRead":
        """Get cost per (agent, tool) pair."""
        return await self.read_tool_report("get_agent_breakdown", arguments)

    async def get_cost_by_provider(self, arguments: Dict[str, Any]) -> "ToolReportRead":
        """Get cost by tool provider over time."""
        return await self.read_tool_report("get_cost_by_provider", arguments)

    async def get_cost_by_provider_aggregated(self, arguments: Dict[str, Any]) -> "ToolReportRead":
        """Get aggregated cost by provider."""
        return await self.read_tool_report("get_cost_by_provider_aggregated", arguments)

    async def get_filter_options(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get available tool IDs for filter dropdowns; the read takes no window or filter."""
        for name in (*_TOOL_REPORT_WINDOW_ARGUMENTS, *_TOOL_REPORT_FILTER_ARGUMENTS):
            if arguments.get(name) is not None:
                raise _refuse_tool_report_argument("get_filter_options", name, arguments[name], [])
        return await self.client.get_tool_filter_options()

    async def create_simple(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Create a tool with smart pricing defaults.

        Convenience method modeled on product create_simple. Accepts pricing_model
        and per_unit_price to auto-build the pricing structure.
        """
        name = arguments.get("tool_name") or arguments.get("name")
        if not name:
            raise create_structured_missing_parameter_error(
                parameter_name="tool_name",
                action="create_simple",
                examples={
                    "usage": "create_simple(tool_name='My API Tool', pricing_model='per_request', per_unit_price=0.01)",
                    "valid_models": ["per_request", "tiered", "flat"],
                },
            )

        pricing_model = arguments.get("pricing_model", "per_request")

        tool_data = {
            "name": name,
            "toolId": arguments.get("tool_id") or name.lower().replace(" ", "-"),
            "teamId": self.client.team_id,
            "description": arguments.get("tool_description") or arguments.get("description", f"Tool: {name}"),
            "toolType": arguments.get("tool_type") or arguments.get("type") or arguments.get("toolType", "MCP_SERVER"),
            "toolProvider": arguments.get("tool_provider") or arguments.get("toolProvider", ""),
        }
        # BACK-2936: reject on presence, not truthiness, so an empty string is
        # refused too instead of being silently ignored.
        if any(arguments.get(key) is not None for key in ("tool_version", "version")):
            raise create_structured_validation_error(
                message=(
                    "tool_version is not supported by the Tool Registry. "
                    + _NO_VERSION_FIELD_REASON
                ),
                field="tool_version",
                value=arguments.get("tool_version") or arguments.get("version"),
                suggestions=[
                    "Drop tool_version from the call and retry",
                    "Carry the version in tool_name or tool_description if you need to track it",
                    "Use get_capabilities() to see the fields the tool record actually stores",
                ],
            )

        if pricing_model not in _SIMPLE_PRICING_ELEMENT_NAMES:
            raise create_structured_validation_error(
                message=f"Unknown pricing_model '{pricing_model}'",
                field="pricing_model",
                value=pricing_model,
                suggestions=["Use one of: per_request, tiered, flat"],
            )
        tool_data["pricing"] = self._create_simple_pricing(
            pricing_model, arguments.get("per_unit_price", 0.01)
        )

        return await self.client.create_tool(tool_data)

    async def get_pricing_help(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Return tool pricing structure documentation and examples."""
        return {
            "pricing_structure": {
                "description": "Tool pricing uses the same tiered model as product plans",
                "location": "Embedded in tool_data.pricing when creating/updating tools",
                "fields": {
                    "currency": "ISO currency code (default: USD)",
                    "elements": "Array of billable pricing elements",
                },
            },
            "element_fields": {
                "name": "What is being billed (e.g. 'requests', 'tokens', 'compute_seconds')",
                "unitPrice": "Price per unit (e.g. 0.01 for $0.01/request)",
                "aggregationType": {
                    "SUM": "Total amount/volume (e.g. total tokens)",
                    "COUNT": "Number of discrete calls (most common for tools)",
                    "AVERAGE": "Average value across events",
                    "MAXIMUM": "Peak usage value",
                    "DISTINCT": "Count of distinct values",
                },
                "tiers": "Optional graduated pricing tiers (volume discounts)",
            },
            "tier_rules": [
                "Tiers are ordered by upTo ascending",
                "Final tier must have upTo: null (unlimited)",
                "Each tier specifies unitPrice for that usage range",
                "Single-element tools can omit tiers (flat per-unit pricing)",
            ],
            "examples": {
                "simple_per_request": {
                    "description": "Flat $0.01 per request",
                    "pricing": {
                        "currency": "USD",
                        "elements": [{"name": "requests", "unitPrice": 0.01, "aggregationType": "COUNT"}],
                    },
                },
                "tiered_pricing": {
                    "description": "Volume discounts: $0.01 up to 1000, $0.008 up to 10000, $0.005 after",
                    "pricing": {
                        "currency": "USD",
                        "elements": [{
                            "name": "requests",
                            "unitPrice": 0.01,
                            "aggregationType": "COUNT",
                            "tiers": [
                                {"upTo": 1000, "unitPrice": 0.01},
                                {"upTo": 10000, "unitPrice": 0.008},
                                {"upTo": None, "unitPrice": 0.005},
                            ],
                        }],
                    },
                },
                "token_based": {
                    "description": "AI/LLM tool billed per token",
                    "pricing": {
                        "currency": "USD",
                        "elements": [{"name": "tokens", "unitPrice": 0.00001, "aggregationType": "SUM"}],
                    },
                },
            },
            "convenience_actions": {
                "create_simple": {
                    "description": "Create tool with pricing using convenience params",
                    "params": {
                        "tool_name": "required - tool name",
                        "pricing_model": "'per_request' | 'tiered' | 'flat' (default: per_request)",
                        "per_unit_price": "number (default: 0.01)",
                    },
                    "examples": [
                        {"action": "create_simple", "tool_name": "My API Tool", "pricing_model": "per_request", "per_unit_price": 0.005},
                        {"action": "create_simple", "tool_name": "AI Agent", "pricing_model": "tiered", "per_unit_price": 0.01},
                    ],
                },
            },
        }

    def _create_simple_pricing(self, pricing_model: str, per_unit_price: Any) -> Dict[str, Any]:
        """The pricing create_simple sends, refusing every price create refuses."""
        self._require_valid_pricing(
            _simple_pricing(pricing_model, per_unit_price),
            [
                "Pass per_unit_price as a number of 0 or more, e.g. per_unit_price=0.01",
                _pricing_help_suggestion(),
            ],
            field="per_unit_price",
            value=per_unit_price,
        )
        unit_price = float(per_unit_price)
        pricing = _simple_pricing(pricing_model, unit_price)
        if pricing_model == "tiered":
            pricing["elements"][0]["tiers"] = _volume_tiers(unit_price)
        return pricing

    def _require_valid_pricing(
        self,
        pricing: Dict[str, Any],
        suggestions: List[str],
        *,
        field: str = "pricing",
        value: Any = None,
    ) -> None:
        errors = self._validate_tool_pricing(pricing)
        if errors:
            raise create_structured_validation_error(
                message=f"Tool pricing validation failed: {'; '.join(errors)}",
                field=field,
                value=pricing if value is None else value,
                suggestions=suggestions,
            )

    @staticmethod
    def _coerce_decimal(
        value: Any, field_label: str, errors: List[str]
    ) -> Optional[Decimal]:
        """Coerce a numeric or numeric-string value to Decimal for comparison.

        The upstream API serializes BigDecimal fields (e.g. unitPrice, upTo) as
        JSON strings. Accept both `number` and numeric `string` inputs so a
        round-tripped GET payload (which returns strings) can be re-submitted
        via create/update/replace without raising a TypeError. On failure,
        appends a structured error message and returns None.
        """
        try:
            decimal_value = Decimal(str(value))
        except (InvalidOperation, ValueError, TypeError):
            errors.append(f"{field_label} must be a number")
            return None
        if not decimal_value.is_finite():
            errors.append(f"{field_label} must be a number")
            return None
        return decimal_value

    def _validate_tool_pricing(self, pricing: Dict[str, Any]) -> List[str]:
        """Validate pricing structure, return list of error messages."""
        errors: List[str] = []
        valid_agg_types = {"SUM", "COUNT", "AVERAGE", "MAXIMUM", "DISTINCT"}

        if not isinstance(pricing.get("elements"), list):
            errors.append("pricing.elements must be an array")
            return errors

        for i, element in enumerate(pricing["elements"]):
            if "name" not in element:
                errors.append(f"pricing.elements[{i}].name is required")
            if "unitPrice" in element:
                unit_price = self._coerce_decimal(
                    element["unitPrice"], f"pricing.elements[{i}].unitPrice", errors
                )
                if unit_price is not None and unit_price < 0:
                    errors.append(f"pricing.elements[{i}].unitPrice must be >= 0")
            agg = element.get("aggregationType")
            if agg and agg not in valid_agg_types:
                errors.append(
                    f"pricing.elements[{i}].aggregationType '{agg}' must be one of {sorted(valid_agg_types)}"
                )

            tiers = element.get("tiers", [])
            if tiers:
                for j, tier in enumerate(tiers):
                    if "unitPrice" in tier:
                        tier_unit_price = self._coerce_decimal(
                            tier["unitPrice"],
                            f"pricing.elements[{i}].tiers[{j}].unitPrice",
                            errors,
                        )
                        if tier_unit_price is not None and tier_unit_price < 0:
                            errors.append(
                                f"pricing.elements[{i}].tiers[{j}].unitPrice must be >= 0"
                            )
                if tiers[-1].get("upTo") is not None:
                    errors.append(f"pricing.elements[{i}].tiers: final tier must have upTo: null")
                coerced_up: List[Optional[Decimal]] = []
                for j, tier in enumerate(tiers):
                    up_raw = tier.get("upTo")
                    if up_raw is None:
                        coerced_up.append(None)
                    else:
                        coerced_up.append(
                            self._coerce_decimal(
                                up_raw, f"pricing.elements[{i}].tiers[{j}].upTo", errors
                            )
                        )
                for j in range(1, len(tiers)):
                    prev_up = coerced_up[j - 1]
                    curr_up = coerced_up[j]
                    if (
                        prev_up is not None
                        and curr_up is not None
                        and curr_up <= prev_up
                    ):
                        errors.append(
                            f"pricing.elements[{i}].tiers: upTo values must be ascending"
                        )

        return errors


def _offered_examples(tool_name: str, examples: Dict[str, Any]) -> Dict[str, Any]:
    return {action: examples[action] for action in without_refused_metering_writes(tool_name, examples)}


def _event_metering_capability() -> ToolCapability:
    return ToolCapability(
        name="Event Metering",
        description=(
            "Record tool usage events through the metering ingest path so they become "
            "billable and analyzable. Recording only — reading the resulting log is the "
            "Tool Usage Events capability."
        ),
        parameters={
            "meter_event": {
                "event_data": (
                    "dict (toolId, durationMs, success, timestamp optional; "
                    "agenticJobId optional — links the cost to an agentic job)"
                )
            },
            "record_event": {
                "tool_id": "str (registry id from create or list, or the tool's toolId)",
                "event_data": (
                    "dict (durationMs, success, timestamp optional; toolId is taken "
                    "from tool_id; agenticJobId optional — links the cost to an "
                    "agentic job)"
                ),
            },
        },
        examples=[
            "meter_event(event_data={'toolId': 'tool_123', 'durationMs': 1500, 'success': True})",
            "meter_event(event_data={'toolId': 'tool_123', 'durationMs': 1500, 'success': True, "
            "'agenticJobId': 'job-abc-123'})",
            "record_event(tool_id='X5oon5', event_data={'durationMs': 150, 'success': True})",
            "record_event(tool_id='X5oon5', event_data={'durationMs': 150, 'agenticJobId': 'job-abc-123'})",
        ],
        limitations=[
            "Events are append-only and cannot be modified after creation",
            "Timestamp defaults to server time if not provided",
            "Subscriber-credential attribution is not supported on meter_event — use "
            "manage_metering (e.g. submit_ai_transaction) when attribution to a specific "
            "subscriber credential is required",
            # Payoff caveat, stated so an agent does not promise a report that
            # does not exist yet: ingest carries the field onto the tool-event
            # record, but the ROI rollup of tool cost into jobs is still open
            # backend work (BACK-780, BACK-803, BACK-2552).
            "agenticJobId is optional and links a tool event to the agentic job that "
            "incurred it; omit it and the cost cannot be attributed to any job. The "
            "value is carried through ingest today, but the rollup of tool cost into "
            "job ROI and conversion-funnel reporting is still pending backend work — "
            "sending it is necessary but not yet sufficient for those reports",
            "agenticJobId is not validated client-side: a value the server rejects "
            "(leading non-alphanumeric character, or the reserved words types / "
            "conversion-funnel) comes back as an HTTP 400",
        ],
    )


_KEY_ACTIONS_BEFORE_EVENTS = "list, get, get_by_tool_id, create, create_simple, update, replace, delete, search, "
_KEY_ACTIONS_AFTER_EVENTS = (
    "get_cost_breakdown, get_cost_aggregated, get_top_tools, get_success_rate, get_latency, "
    "get_cost_by_agent, get_agent_breakdown, get_cost_by_provider, get_cost_by_provider_aggregated, "
    "get_filter_options, get_pricing_help. "
)
_TOOL_DESCRIPTION_WITHOUT_TOOL_EVENTS = (
    "Tool Registry management for Revenium platform. "
    f"Key actions: {_KEY_ACTIONS_BEFORE_EVENTS}list_events, get_events, {_KEY_ACTIONS_AFTER_EVENTS}"
    "Usage events are read-only once logged: list_events and get_events read the log, "
    "and no action edits or removes an entry. "
    f"{TOOL_EVENTS_UNAVAILABLE_NOTE} Use get_capabilities for full action list."
)


class ToolManagement(ToolBase):
    """Consolidated tool registry management MCP tool.

    Exposes the Revenium Tool Registry API with 26 actions:
    - 9 CRUD: list, get, get_by_tool_id, create, create_simple, update, replace, delete, search
    - 4 event-metering: meter_event, list_events, record_event, get_events
    - 10 analytics: get_cost_breakdown, get_top_tools, get_success_rate, get_latency,
                     get_cost_aggregated, get_cost_by_agent, get_agent_breakdown,
                     get_cost_by_provider, get_cost_by_provider_aggregated, get_filter_options
    - 3 introspection: get_pricing_help, get_capabilities, get_tool_metadata
    """

    tool_name = "manage_tools"
    tool_description = (
        "Tool Registry management for Revenium platform. "
        f"Key actions: {_KEY_ACTIONS_BEFORE_EVENTS}"
        "meter_event, list_events, record_event, get_events, "
        f"{_KEY_ACTIONS_AFTER_EVENTS}"
        "Usage events are read-only once logged: list_events and get_events read the log, "
        "meter_event and record_event add to it, and no action edits or removes an entry. "
        "Use get_capabilities for full action list."
    )
    business_category = "Core Business Management Tools"
    tool_type = ToolType.CRUD
    tool_version = "1.0.0"

    def __init__(self, ucm_helper=None) -> None:
        """Initialize consolidated tool management."""
        super().__init__(ucm_helper)

    def _published_tool_description(self) -> str:
        return submission_text(self.tool_description, _TOOL_DESCRIPTION_WITHOUT_TOOL_EVENTS)

    async def _get_input_schema(self) -> Dict[str, Any]:
        """Return the JSON schema for manage_tools."""
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": await self._get_supported_actions(),
                    "description": "Action to perform on tools",
                },
                "tool_id": {
                    "type": "string",
                    "description": (
                        "Tool identifier. get, update, replace and delete take the registry id "
                        "that create and list return; get_by_tool_id takes the team-scoped toolId; "
                        "record_event and get_events take either and send the tool's toolId, "
                        "refusing a value that names no registered tool. Among the analytics "
                        "actions only get_cost_breakdown takes it (sent as toolIds)"
                    ),
                },
                "tool_name": {
                    "type": "string",
                    "description": "Tool name for create or search operations",
                },
                "tool_data": {
                    "type": "object",
                    "description": (
                        "Tool configuration data for create, update, or replace operations. "
                        "Only the fields listed here are stored; a call with any other key sends nothing."
                    ),
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string", "description": "Tool name (required for creation)"},
                        "toolId": {"type": "string", "description": "Team-scoped tool identifier"},
                        "toolType": {
                            "type": "string",
                            # Derived from the generated contract model, never
                            # re-typed here — see _tool_type_values (BACK-2936).
                            "enum": list(_tool_type_values()),
                            "description": "Type of tool",
                        },
                        "toolProvider": {"type": "string", "description": "Tool provider (e.g. 'anthropic')"},
                        "description": {"type": "string", "description": "Tool description"},
                        "enabled": {"type": "boolean", "description": "Whether tool is enabled (default: true)"},
                        "teamId": {"type": "string", "description": "Owning team (default: the authenticated team)"},
                        "pricing": {
                            "type": "object",
                            "description": "Pricing configuration (same tiered structure as product plans). Use get_pricing_help for details.",
                            "properties": {
                                "currency": {"type": "string", "description": "ISO currency code (default: USD)"},
                                "elements": {
                                    "type": "array",
                                    "description": "Billable pricing elements",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "name": {"type": "string", "description": "Element name (e.g. 'requests', 'tokens')"},
                                            "unitPrice": {
                                                "type": ["number", "string"],
                                                "description": "Price per unit (number or numeric string, e.g. from a prior GET response)",
                                            },
                                            "aggregationType": {
                                                "type": "string",
                                                "enum": ["SUM", "COUNT", "AVERAGE", "MAXIMUM", "DISTINCT"],
                                                "description": "How usage is aggregated for billing",
                                            },
                                            "tiers": {
                                                "type": "array",
                                                "description": "Volume-based pricing tiers (optional)",
                                                "items": {
                                                    "type": "object",
                                                    "properties": {
                                                        "upTo": {
                                                            "description": "Upper limit (null for unlimited/final tier; number or numeric string)"
                                                        },
                                                        "unitPrice": {
                                                            "type": [
                                                                "number",
                                                                "string",
                                                            ],
                                                            "description": "Price per unit in this tier (number or numeric string, e.g. from a prior GET response)",
                                                        },
                                                    },
                                                },
                                            },
                                        },
                                    },
                                },
                            },
                        },
                    },
                },
                "event_data": {
                    "type": "object",
                    "description": (
                        "Event data payload for meter_event and record_event actions. "
                        "Note: subscriber-credential attribution is not supported on this path"
                        + submission_text(
                            " — use manage_metering (e.g. submit_ai_transaction) when attribution to a "
                            "specific subscriber credential is required.",
                            ".",
                        )
                    ),
                    "properties": {
                        "toolId": {"type": "string", "description": "Tool identifier (required for meter_event; not needed for record_event since tool_id is provided separately)"},
                        "durationMs": {"type": "integer", "description": "Execution duration in milliseconds (required)"},
                        "success": {"type": "boolean", "description": "Whether the tool call succeeded (required)"},
                        "timestamp": {"type": "string", "description": "ISO 8601 timestamp (required)"},
                        "operation": {"type": "string", "description": "Operation name (optional)"},
                        "costUsd": {"type": "number", "description": "Pre-calculated cost in USD (optional)"},
                        "agent": {"type": "string", "description": "Agent identifier (optional)"},
                        "transactionId": {
                            "type": "string",
                            "description": (
                                "Transaction ID for correlation (optional): a UUID in the "
                                "8-4-4-4-12 form. meter_event and record_event refuse any other "
                                "value, which the platform would replace with an id derived from "
                                "it. Omit it and the platform assigns one."
                            ),
                        },
                        # agenticJobId is declared for discoverability only and stays a
                        # pass-through: this path is synchronous, so a value the
                        # server rejects (HTTP 400) reaches the calling agent as a
                        # structured validation error carrying the server's message
                        # (standardized_tool_execution formats ReveniumAPIError via
                        # _format_api_validation_error rather than re-raising it).
                        # No "pattern" keyword and no client-side check, since gating
                        # here would reject values the server accepts. transactionId
                        # is the exception: the ingest accepts a bad one with success
                        # and stores the event under a different id.
                        "agenticJobId": {
                            "type": "string",
                            "description": (
                                "Agentic job instance this tool call belongs to (optional). Use the "
                                "same identifier reported on the job's AI completion events and read "
                                "back through manage_jobs (get_job, get_job_roi), so the tool cost "
                                "attributes to the job that incurred it. Server contract: "
                                "^(?!types$|conversion-funnel$)[a-zA-Z0-9][a-zA-Z0-9._-]{0,254}$ — "
                                "agenticJobId must start with an alphanumeric character and contain "
                                "only alphanumeric, dot, underscore and dash characters; reserved "
                                "words (types, conversion-funnel) are not allowed. Not validated "
                                "here: a rejected value returns an HTTP 400 from the server."
                            ),
                        },
                    },
                },
                "event_type": {
                    "type": "string",
                    "description": "Type of event for meter_event action",
                },
                "pricing_model": {
                    "type": "string",
                    "enum": ["per_request", "tiered", "flat"],
                    "description": "Convenience pricing model for create_simple action",
                },
                "per_unit_price": {
                    "type": "number",
                    "description": "Convenience per-unit price for create_simple action (default: 0.01)",
                },
                "tool_type": {
                    "type": "string",
                    "enum": list(_tool_type_values()),
                    "description": (
                        "Tool type for create_simple action (default: MCP_SERVER). Valid values: "
                        + ", ".join(_tool_type_values())
                    ),
                },
                "tool_description": {
                    "type": "string",
                    "description": "Tool description for create_simple action",
                },
                "tool_provider": {
                    "type": "string",
                    "description": "Tool provider for create_simple action",
                },
                "query": {
                    "type": "string",
                    "description": "Search query for search action",
                },
                "page": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Page number for pagination (0-based)",
                },
                "size": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Number of items per page",
                },
                "filters": {
                    "type": "object",
                    "description": (
                        "Filters for list operations. Only keys the target endpoint "
                        "declares are accepted; anything else is rejected rather than "
                        "silently ignored. list: "
                        + ", ".join(sorted(_TOOL_FILTER_MAP))
                        + " (note: the backend declares query and type on this "
                        "endpoint but does not apply them yet - reserved for "
                        "future use, so they will not narrow results today)"
                        + ". list_events: "
                        + ", ".join(sorted(_TOOL_EVENT_FILTER_MAP))
                        + "."
                    ),
                },
                "start_date": {
                    "type": "string",
                    "description": (
                        "Start of the window for the tool analytics actions: a yyyy-MM-dd day "
                        "(from its first millisecond, UTC) or an ISO-8601 instant with Z or an "
                        "offset. Goes with end_date; replaces period."
                    ),
                },
                "end_date": {
                    "type": "string",
                    "description": (
                        "End of the window for the tool analytics actions: a yyyy-MM-dd day "
                        "(to its last millisecond, UTC) or an ISO-8601 instant. Goes with start_date."
                    ),
                },
                "granularity": {
                    "type": "string",
                    "description": (
                        "Not accepted by the tool analytics actions: the platform picks the time "
                        "bucket from the window's length, and a value sent here is refused."
                    ),
                },
                "provider": {
                    "type": "string",
                    "description": "Tool provider to keep, sent as providers; only get_cost_by_provider takes it",
                },
                "period": {
                    "type": "string",
                    "enum": list(_TOOL_PERIODS),
                    "description": (
                        "Rolling window for the tool analytics actions (e.g. SEVEN_DAYS), sent as "
                        "the startDate and endDate it covers. Without period or start_date/end_date "
                        "the platform answers for the last 24 hours."
                    ),
                },
                "group": {
                    "type": "string",
                    "description": (
                        "Not accepted by the tool analytics actions: none of their reports takes a "
                        "grouping, and a value sent here is refused."
                    ),
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        }

    async def _get_supported_actions(self) -> List[str]:
        """Get list of supported actions for this tool."""
        return without_refused_metering_writes(self.tool_name, [
            # CRUD actions
            "list",
            "get",
            "get_by_tool_id",
            "create",
            "create_simple",
            "update",
            "replace",
            "delete",
            "search",
            # Event-metering actions
            "meter_event",
            "list_events",
            "record_event",
            "get_events",
            # Analytics actions
            "get_cost_breakdown",
            "get_cost_aggregated",
            "get_top_tools",
            "get_success_rate",
            "get_latency",
            "get_cost_by_agent",
            "get_agent_breakdown",
            "get_cost_by_provider",
            "get_cost_by_provider_aggregated",
            "get_filter_options",
            # Pricing
            "get_pricing_help",
            # Introspection
            "get_capabilities",
            "get_examples",
            "get_tool_metadata",
        ])

    async def _get_tool_capabilities(self) -> List[ToolCapability]:
        event_metering = [_event_metering_capability()] if auth_mode.usage_submission_available() else []
        return [
            ToolCapability(
                name="Tool CRUD Operations",
                description=(
                    "Full lifecycle management for tool registry entries. Deletion is permanent: "
                    "the platform exposes no restore endpoint for tools."
                ),
                parameters={
                    "list": {"page": "int (optional)", "size": "int (optional)"},
                    "get": {"tool_id": "str (registry id from create or list)"},
                    "get_by_tool_id": {"tool_id": "str (team-scoped toolId)"},
                    "create": {"tool_data": "dict (required: name, toolType, pricing)"},
                    "create_simple": {"tool_name": "str", "pricing_model": "str", "per_unit_price": "float"},
                    "update": {"tool_id": "str (registry id)", "tool_data": "dict (partial update)"},
                    "replace": {"tool_id": "str (registry id)", "tool_data": "dict (alias for update; partial update)"},
                    "delete": {"tool_id": "str (registry id; permanent, cannot be undone)"},
                    "search": {"query": "str", "page": "int (optional)", "size": "int (optional)"},
                },
                examples=[
                    "list(page=0, size=20)",
                    "get(tool_id='X5oon5')",
                    "create_simple(tool_name='My API', pricing_model='per_request', per_unit_price=0.005)",
                    "create(tool_data={'name': 'My Tool', 'toolType': 'MCP_SERVER', 'pricing': {...}})",
                    "update(tool_id='X5oon5', tool_data={'toolProvider': 'internal'})",
                    "search(query='billing')",
                    "delete(tool_id='X5oon5')",
                ],
                limitations=[
                    "Requires valid API authentication",
                    "Tool names must be unique within the organization",
                    "id is fixed after creation; toolId and toolType can be changed with update "
                    "(a toolId already used in the organization is refused)",
                    "get, update and delete use the registry id; get_by_tool_id uses the team-scoped toolId",
                    _PARTIAL_UPDATE_NOTE,
                    "delete is permanent — the Tool Registry API has no restore endpoint, so a "
                    "deleted tool has to be created again from scratch",
                    _DELETE_ANSWERS_NOTE,
                ],
            ),
            *event_metering,
            ToolCapability(
                name="Tool Usage Events",
                description=(
                    "Read-only access to the tool usage event log — the metered tool and function "
                    "calls that back the platform's tool usage view. Reads only: no action here "
                    "creates, updates or deletes a logged usage event."
                ),
                parameters={
                    "list_events": {
                        "page": "int (optional)",
                        "size": "int (optional)",
                        "filters": (
                            "dict (optional, e.g. {'tool_id': 'my-tool'}). Supports 'query' for "
                            "server-side search: exact transaction-ID match for UUID terms, then "
                            "partial match across tool name, tool ID and resource/operation"
                        ),
                    },
                    "get_events": {
                        "tool_id": "str (registry id from create or list, or the tool's toolId)",
                        "page": "int (optional)",
                        "size": "int (optional)",
                    },
                },
                examples=[
                    "list_events(page=0, size=20)",
                    "list_events(filters={'tool_id': 'my-tool'})",
                    "list_events(filters={'query': 'vector-search'})",
                    "get_events(tool_id='X5oon5', page=0, size=20)",
                ],
                limitations=[
                    "Read-only by design — creating, updating or deleting a logged usage event is "
                    "deliberately not exposed, so an agent cannot rewrite billing history. "
                    + submission_text(
                        "Recording new usage goes through the metering ingest actions instead "
                        "(meter_event, record_event).",
                        TOOL_EVENTS_UNAVAILABLE_NOTE,
                    ),
                    "There is no read of a single usage event by its own event ID: the upstream "
                    "log offers the list read only. Narrow with list_events(filters={...}) or "
                    "scope to one tool with get_events(tool_id='...').",
                    "Results come back newest first and only exist once events have been metered; "
                    "a tool with no metered calls returns an empty page.",
                ],
            ),
            ToolCapability(
                name="Tool Analytics",
                description="Cost, performance, and usage analytics across registered tools",
                parameters={
                    "get_cost_breakdown": {
                        "tool_id": "str (optional, sent as toolIds)",
                        "start_date": "str (optional, yyyy-MM-dd or ISO 8601, with end_date)",
                        "end_date": "str (optional, yyyy-MM-dd or ISO 8601, with start_date)",
                        "period": "str (optional, in place of start_date/end_date)",
                    },
                    "get_cost_by_provider": {
                        "provider": "str (optional, sent as providers)",
                        "start_date": "str (optional)",
                        "end_date": "str (optional)",
                        "period": "str (optional)",
                    },
                    "get_top_tools": {"start_date": "str (optional)", "end_date": "str (optional)", "period": "str (optional)"},
                    "get_success_rate": {"start_date": "str (optional)", "end_date": "str (optional)", "period": "str (optional)"},
                    "get_latency": {"start_date": "str (optional)", "end_date": "str (optional)", "period": "str (optional)"},
                },
                examples=[
                    "get_cost_breakdown(tool_id='tool_123', start_date='2026-09-01', end_date='2026-09-30')",
                    "get_cost_aggregated(period='SEVEN_DAYS')",
                    "get_cost_by_provider(provider='anthropic', period='TWENTY_FOUR_HOURS')",
                    "get_top_tools(start_date='2026-04-01', end_date='2026-04-07')",
                ],
                limitations=[
                    "Analytics data availability depends on metered events",
                    "Every action takes start_date/end_date or period; without them the platform answers for the last 24 hours",
                    "tool_id is taken only by get_cost_breakdown and provider only by get_cost_by_provider; "
                    "agent, tool_name, granularity and group are refused because no report takes them",
                    "Every page of the report is read; an answer that stops early says so",
                ],
            ),
            ToolCapability(
                name="Pricing Discovery",
                description="Guidance on tool pricing models and configuration",
                parameters={
                    "get_pricing_help": {"pricing_model": "str (optional)"},
                },
                examples=[
                    "get_pricing_help()",
                    "get_pricing_help(pricing_model='per_request')",
                ],
                limitations=[
                    "Returns guidance only; does not modify pricing",
                ],
            ),
            ToolCapability(
                name="Tool Introspection",
                description="Discover available actions, parameters, and metadata for manage_tools",
                parameters={
                    "get_capabilities": {},
                    "get_tool_metadata": {},
                },
                examples=[
                    "get_capabilities()",
                    "get_tool_metadata()",
                ],
                limitations=[
                    "Read-only; does not modify tool configuration or metrics",
                ],
            ),
        ]

    async def _get_quick_start_guide(self) -> List[str]:
        return [
            "Use get_capabilities() to discover all actions and their parameters",
            "List existing tools with list(page=0, size=20)",
            "Create a tool quickly with create_simple(tool_name='...', pricing_model='per_request', per_unit_price=0.01)",
            submission_text(
                "Record usage with meter_event(event_data={'toolId': '...', 'durationMs': 500, 'success': True})",
                TOOL_EVENTS_UNAVAILABLE_NOTE,
            ),
            "Analyze costs with get_cost_breakdown(tool_id='...') and get_top_tools()",
            "Use get_pricing_help() for guidance on pricing model configuration",
        ]

    async def _get_agent_summary(self) -> str:
        return (
            f"{public_tool_for(self.tool_name, 'list')} and {public_tool_for(self.tool_name, 'create')} "
            "register, configure and monitor tools in the Revenium platform: the first reads the "
            "registry, its analytics (cost, latency, success rate) and pricing model discovery; the "
            + submission_text(
                "second creates, updates and deletes entries (deletion is permanent) and meters events "
                "for billing. Analytics are only available once events have been metered. "
                "Start with get_capabilities or list to explore the registry, use create_simple for quick "
                "onboarding, and meter_event to record usage for monetization.",
                "second creates, updates and deletes entries (deletion is permanent). Analytics are "
                "only available once events have been metered. Start with get_capabilities or list "
                "to explore the registry and use create_simple for quick onboarding. "
                f"{TOOL_EVENTS_UNAVAILABLE_NOTE}",
            )
        )

    async def _get_common_use_cases(self) -> List[str]:
        return [
            "Register a new API or MCP tool with pricing configuration",
            "Search and browse the tool registry",
            *(
                ["Record tool invocation events for usage-based billing"]
                if auth_mode.usage_submission_available()
                else []
            ),
            "Analyze cost breakdown and top tools by spend",
            "Monitor tool reliability via success rate and latency analytics",
        ]

    async def _get_troubleshooting_tips(self) -> List[str]:
        return [
            "Use get_by_tool_id for the team-scoped toolId field; use get for the registry id that create and list return",
            "create requires a pricing.elements array; use create_simple for a shortcut",
            "delete is permanent and there is no restore action: confirm the tool_id before deleting, "
            "and re-create the entry with create or create_simple if it was removed by mistake",
            _DELETE_ANSWERS_NOTE,
            "Analytics return empty results when no events have been metered for the tool",
            "Tool cost that does not attribute to an agentic job was metered without "
            "agenticJobId in event_data; pass the same identifier the job reports on its "
            "AI completion events (get_jobs get_job / get_job_roi)",
            submission_text(
                "The usage event log is read-only: list_events / get_events read it, meter_event / "
                "record_event add to it, and no action edits or removes a logged event",
                "The usage event log is read-only: list_events / get_events read it, and no action "
                "edits or removes a logged event",
            ),
            "Ensure tool_data includes 'name' and 'toolType' when using create",
            _PARTIAL_UPDATE_NOTE,
        ]

    async def handle_action(
        self,
        action: str,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle tool registry management actions."""
        refuse_metering_write_without_metering_key(self.tool_name, action)
        try:
            if action == "get_tool_metadata":
                metadata = await self.get_tool_metadata()
                return [TextContent(type="text", text=json.dumps(metadata.to_dict(), indent=2))]

            if action in ("get_capabilities", "get_examples"):
                capabilities = {
                    "supported_actions": await self._get_supported_actions(),
                    "schema": await self._get_input_schema(),
                    "examples": _offered_examples(self.tool_name, {
                        "list": {"action": "list", "page": 0, "size": 20},
                        "get": {"action": "get", "tool_id": "X5oon5"},
                        "get_by_tool_id": {"action": "get_by_tool_id", "tool_id": "my-tool-id"},
                        "create": {
                            "action": "create",
                            "tool_data": {
                                "name": "My Tool",
                                "toolType": "MCP_SERVER",
                                "pricing": {
                                    "currency": "USD",
                                    "elements": [{"name": "requests", "unitPrice": 0.01, "aggregationType": "COUNT"}],
                                },
                            },
                        },
                        "update": {
                            "action": "update",
                            "tool_id": "X5oon5",
                            "tool_data": {"toolProvider": "internal", "description": "Updated description"},
                        },
                        "create_simple": {
                            "action": "create_simple",
                            "tool_name": "My API Tool",
                            "pricing_model": "per_request",
                            "per_unit_price": 0.005,
                        },
                        "meter_event": {
                            "action": "meter_event",
                            "event_data": {
                                "toolId": "tool_123",
                                "durationMs": 1500,
                                "success": True,
                                "timestamp": "2025-01-15T12:00:00Z",
                                "agenticJobId": "job-abc-123",
                            },
                        },
                        "list_events": {"action": "list_events", "page": 0, "size": 20},
                        "record_event": {
                            "action": "record_event",
                            "tool_id": "X5oon5",
                            "event_data": {
                                "type": "invocation",
                                "durationMs": 150,
                                "success": True,
                                "agenticJobId": "job-abc-123",
                            },
                        },
                        "get_events": {"action": "get_events", "tool_id": "X5oon5", "page": 0, "size": 20},
                        "get_cost_breakdown": {"action": "get_cost_breakdown"},
                        "get_cost_aggregated": {"action": "get_cost_aggregated"},
                        "get_top_tools": {"action": "get_top_tools"},
                        "get_success_rate": {"action": "get_success_rate"},
                        "get_latency": {"action": "get_latency"},
                        "get_cost_by_agent": {"action": "get_cost_by_agent"},
                        "get_agent_breakdown": {"action": "get_agent_breakdown"},
                        "get_cost_by_provider": {"action": "get_cost_by_provider"},
                        "get_cost_by_provider_aggregated": {"action": "get_cost_by_provider_aggregated"},
                        "get_filter_options": {"action": "get_filter_options"},
                        "get_pricing_help": {"action": "get_pricing_help"},
                    }),
                }
                if action == "get_examples":
                    return [
                        TextContent(
                            type="text",
                            text=f"Tool Registry Examples:\n{json.dumps({'action': 'get_examples', 'examples': capabilities['examples']}, indent=2)}",
                        )
                    ]
                # BACK-3170: this tool's advertised MCP schema lists only
                # action, the paging parameters and a params object, so the
                # per-action names have to be readable here.
                return [
                    TextContent(
                        type="text", text=f"Tool Registry Management Capabilities:\n{json.dumps(capabilities, indent=2)}"
                    ),
                    *await self.parameter_reference_block(),
                ]

            if action == "restore":
                # BACK-2935: restore was advertised for as long as this tool has
                # existed and never worked — the platform publishes no restore
                # path for tools (specs/openapi/hypercurrent.json declares only
                # /v2/api/tools, /v2/api/tools/by-tool-id/{toolId} and
                # /v2/api/tools/{id}), so every call returned a raw HTTP 404.
                # The action is retired; say so instead of proxying a 404.
                raise ToolError(
                    message=(
                        "restore is not supported: the Revenium Tool Registry has no restore "
                        "endpoint, so a deleted tool cannot be recovered. Deleting a tool is "
                        "permanent."
                    ),
                    error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                    field="action",
                    value=action,
                    suggestions=[
                        "Re-create the tool with create(tool_data={...}) or create_simple(tool_name='...')",
                        "Use list(action='list') or search(query='...') to confirm whether the tool is really gone",
                        "Use get_capabilities() for the actions this tool actually supports",
                    ],
                    examples={
                        "recreate": "create_simple(tool_name='My API Tool', pricing_model='per_request', per_unit_price=0.01)",
                        "verify": "search(query='My API Tool')",
                    },
                )

            client = await self.get_client(ctx=ctx)
            manager = ToolManager(client)

            if action == "list":
                result = await manager.list_tools(arguments)
                return [
                    TextContent(
                        type="text",
                        text=format_page_count_heading(
                            "tools",
                            len(result["tools"]),
                            result["pagination"],
                            result["page"],
                        )
                        + "\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            elif action == "get":
                result = await manager.get_tool(arguments)
                return [TextContent(type="text", text=json.dumps(result, indent=2))]

            elif action == "get_by_tool_id":
                result = await manager.get_by_tool_id(arguments)
                return [TextContent(type="text", text=json.dumps(result, indent=2))]

            elif action == "create":
                result = await manager.create_tool(arguments)
                return [TextContent(type="text", text=f"Tool created:\n{json.dumps(result, indent=2)}")]

            elif action == "create_simple":
                result = await manager.create_simple(arguments)
                return [TextContent(type="text", text=f"Tool created with pricing:\n{json.dumps(result, indent=2)}")]

            elif action == "update":
                result = await manager.update_tool(arguments)
                return [TextContent(type="text", text=f"Tool updated:\n{json.dumps(result, indent=2)}")]

            elif action == "replace":
                result = await manager.update_tool(arguments)
                return [TextContent(type="text", text=f"Tool updated:\n{json.dumps(result, indent=2)}")]

            elif action == "delete":
                result = await manager.delete_tool(arguments)
                deleted_tool_id = arguments.get("tool_id", "")
                return [
                    TextContent(
                        type="text",
                        text=(
                            f"Tool {deleted_tool_id} deleted:\n{json.dumps(result, indent=2)}\n\n"
                            "This deletion is permanent. The Tool Registry API has no restore "
                            "endpoint, so recovering this entry means creating it again."
                        ),
                    )
                ]

            elif action == "search":
                result = await manager.search_tools(arguments)
                return [TextContent(type="text", text=f"Search results:\n{json.dumps(result, indent=2)}")]

            elif action == "meter_event":
                result = await manager.meter_event(arguments)
                return [TextContent(type="text", text=f"Event metered:\n{json.dumps(result, indent=2)}")]

            elif action == "list_events":
                result = await manager.list_events(arguments)
                return [TextContent(type="text", text=f"Tool events:\n{json.dumps(result, indent=2)}")]

            elif action == "record_event":
                result = await manager.record_event(arguments)
                return [TextContent(type="text", text=f"Event recorded:\n{json.dumps(result, indent=2)}")]

            elif action == "get_events":
                result = await manager.get_events(arguments)
                return [TextContent(type="text", text=f"Tool events:\n{json.dumps(result, indent=2)}")]

            elif action in _TOOL_REPORT_ACTIONS:
                read = await manager.read_tool_report(action, arguments)
                return [TextContent(type="text", text=_render_tool_report(action, read))]

            elif action == "get_filter_options":
                result = await manager.get_filter_options(arguments)
                return [TextContent(type="text", text=f"Filter options:\n{json.dumps(result, indent=2)}")]

            elif action == "get_pricing_help":
                result = await manager.get_pricing_help(arguments)
                return [TextContent(type="text", text=f"Tool Pricing Guide:\n{json.dumps(result, indent=2)}")]

            else:
                # BACK-2937: raise so the envelope carries the error flag.
                raise_unknown_action_error(action)

        except ToolError as e:
            logger.error(f"Tool error in manage_tools: {e}")
            raise e
        except ReveniumAPIError as e:
            logger.error(f"Revenium API error in manage_tools: {e}")
            raise e
        except Exception as e:
            logger.error(f"Unexpected error in manage_tools action '{action}': {e}")
            raise e
