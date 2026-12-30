"""Consolidated Alert Management Tool.

This module provides comprehensive alert and anomaly management functionality
by consolidating the previous dual-layer architecture into a single, unified tool.

Combines functionality from:
- enhanced_alert_tools.py (metadata provider, natural language processing)
- alert_tools.py (business logic, API interactions)
- alert_bulk_methods.py (bulk operations)
- alert_enable_disable_methods.py (enable/disable operations)

Follows MCP best practices:
- Single responsibility: All alert functionality in one place
- Direct implementation: No delegation patterns
- Clear entry points: Unified routing and error handling
"""

import json
import re
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple, Union

if TYPE_CHECKING:
    from ..auth.tenant_context import TenantContext

from loguru import logger
from mcp.types import EmbeddedResource, ImageContent, TextContent

from ..agent_friendly import UnifiedResponseFormatter
from ..alerts import AlertManager, AlertSemanticProcessor, AnalyticsEngine, AnomalyManager
from ..alerts.alert_manager import (
    ALERT_FILTER_KEYS,
    ALERT_HISTORY_DATE_FORMS,
    ALERT_NAME_SEARCH_NOTE,
    NAME_SEARCH_EXAMPLE,
    alert_history_filters,
)
from ..alerts.anomaly_inventory import read_every_anomaly
from ..alerts.anomaly_manager import (
    alert_label,
    put_anomaly,
)
from ..common.person_confirmation import (
    CONFIRM_PERSON_FIELD,
    CONFIRM_PERSON_NOTE,
    confirm_person_field_schema,
)
from ..alerts.rule_metric_filter import (
    RULE_METRIC_FILTER_KEY,
    RULE_METRIC_FILTER_NOTE,
    RULE_METRIC_PARAMETER,
    upper_cased_rule_metric,
)
from ..alerts.notification_recipients import (
    NO_RECIPIENT_MESSAGE,
    RECIPIENT_FIELDS,
    union_named_recipients,
    union_recipients,
    union_slack_configurations,
)
from ..alerts.quick_actions import (
    FLAT_UPDATE_FIELDS,
    quick_action_is_percentage,
    quick_action_metric,
    quick_action_threshold,
    refuse_unhonoured_arguments,
)
from ..alerts.semantic_processor import (
    TOOL_METRIC_PHRASES,
    refuse_a_filter_read_from_text,
    refuse_a_very_long_text,
    refuse_an_undecided_threshold,
    threshold_read_from_text,
)
from ..alerts.update_fidelity import (
    DEPARTMENT_ALERT_BUDGET_SHAPE,
    DEPARTMENT_ALERT_FORMS,
    DEPARTMENT_ALERT_OTHER_GROUPINGS,
    DEPARTMENT_ALERT_SWITCHES,
    DEPARTMENT_INCLUDE_DESCENDANTS_DEFAULT,
    MODEL_MAKER_FILTER_NOTE,
    PROVIDER_ALERT_TYPES,
    PROVIDER_FILTER_DIMENSIONS,
    PROVIDER_METRICS,
    THRESHOLD_FLOOR_REFUSAL,
    TOOL_DIMENSION_METRICS,
    advertised_metric_types,
    advertised_metrics,
    periods_by_alert_type_and_data_source,
    platform_periods_for,
    refuse_negative_threshold,
    refuse_stored_alert_rule_breach,
    refuse_unsupported_alert_fields,
    stored_alert_refusal,
    tool_dimension_note,
    tool_metric_guidance,
    unsupported_alert_fields_note,
    agreed_percent_setting,
    with_percent_settings_read,
    percent_setting_turned_off_note,
    without_percent_setting_on_an_amount,
)
from ..auth.auth_mode import credentials_are_per_request
from ..auth.scoped_login_refusal import caller_may_run
from ..client import ReveniumAPIError, ReveniumClient
from ..common.change_history import CHANGE_AUTHOR_NOTE, CHANGE_ENTRY_FIELDS_NOTE
from ..common.change_reason import (
    ALERT_CHANGE_REASON,
    CHANGE_REASON_ARGUMENT,
    CHANGE_REASON_FIELD,
    CHANGE_REASON_FIELD_NOTE,
    change_reason_field_schema,
)
from ..common.platform_paging import PLATFORM_MAX_PAGE_SIZE
from ..common.default_slack_configuration import get_default_slack_config_id
from ..common.error_handling import (
    ErrorCodes,
    ResourceError,
    ToolError,
    create_structured_missing_parameter_error,
    create_structured_validation_error,
    raise_refusal,
    raise_structured_error,
)
from ..common.creator_filter import (
    CREATOR_FILTER_EXAMPLE,
    CREATOR_FILTER_KEY,
    CREATOR_FILTER_NOTE,
    CREATOR_QUERY_PARAMETER,
    creator_checked_filters,
)
from ..common.money import is_finite_number, render_dollars, render_plain_amount
from ..common.one_line import one_line
from ..common.pagination_performance import validate_pagination_with_performance
from ..common.thin_tool_defaults import arguments_filled_on_every_call
from ..common.validation import (
    refuse_arguments_the_action_ignores,
    refuse_every_argument_the_read_ignores,
    refuse_ignored_filter,
    validate_pagination_params,
)
from ..common.ucm_config import log_ucm_status
from ..config_store import default_notification_email
from ..exceptions import ValidationError
from ..introspection.metadata import (
    DependencyType,
    ResourceRelationship,
    ToolCapability,
    ToolDependency,
    ToolType,
    UsagePattern,
)
from ..mixins.slack_prompting_mixin import SlackPromptingMixin
from ..alert_metrics import (
    QUALITY_RATE,
    QUALITY_RATE_PREREQUISITES,
    QUALITY_RATE_SUMMARY,
    format_alert_value,
    is_money_metric,
)
from ..alert_operators import (
    FILTER_IN_OPERATOR_NOTE,
    FILTER_OPERATORS,
    OPERATORS_BY_ALERT_TYPE,
    REJECTED_OPERATOR_GUIDANCE,
    REJECTED_OPERATORS,
    is_rejected_operator,
)
from ..models import AlertType
from ..schema.alert_schema import get_alert_metrics_capabilities
from ..validators import refuse_sub_fifteen_minute_period
from .unified_tool_base import ToolBase


_UNAVAILABLE_ACTIONS: Dict[str, str] = {
    "get_metrics": (
        "get_metrics is not available: the platform has no per-alert metrics read. "
        "Use get(anomaly_id=...) for the rule and its firing state, "
        "get_budget_progress(anomaly_id=...) for a budget's spend against its "
        "threshold, or list(resource_type=\"alerts\", filters={\"anomaly_id\": ...}) "
        "for when it fired."
    ),
}

# AIAnomalyController.listByCreator (hypercurrent origin/develop and
# origin/release/v2.28.0, re-read 2026-11-18) binds query / teamId / a hidden type /
# createdById plus a Pageable (page, size, sort), and passes type to none of its
# three reads (find, search, findByCreator). teamId and page/size are set by the
# client, so query, sort and createdById (checked by creator_checked_filters,
# BACK-5958) are what a caller may set; type is refused in _rule_search_filters.
# metricType arrives with hypercurrent release/v2.29.0 (see alerts/rule_metric_filter.py).
_ANOMALY_FILTER_MAP: Dict[str, str] = {
    "query": "query",
    "sort": "sort",
    CREATOR_FILTER_KEY: CREATOR_QUERY_PARAMETER,
    RULE_METRIC_FILTER_KEY: RULE_METRIC_PARAMETER,
}

ANOMALY_FILTER_KEYS = ", ".join(sorted(_ANOMALY_FILTER_MAP))

_RULE_TYPE_FILTER_ALTERNATIVE = (
    "List without the type filter and read each rule's Type line (its alertType), or "
    "search by name with filters={'query': '<name>'}."
)

RULE_LIST_FILTERS_NOTE = (
    f"accepted keys: {ANOMALY_FILTER_KEYS}; type is refused, because the platform returns "
    "every rule whatever type is sent, so read each rule's type from the list. "
    f"{RULE_METRIC_FILTER_NOTE} {CREATOR_FILTER_NOTE}"
)

ALERT_RULES_BY_CREATOR_EXAMPLE = f"list(resource_type='anomalies', filters={CREATOR_FILTER_EXAMPLE!r})"
ALERT_HISTORY_BY_NAME_EXAMPLE = f"list(resource_type='alerts', filters={NAME_SEARCH_EXAMPLE!r})"


# The portfolio's documented groupLimit bounds; the platform answers 400 outside them.
BUDGET_PORTFOLIO_GROUP_LIMIT_RANGE = (1, 100)

# The single budget-progress read's documented group bounds (GroupPageQuery,
# hypercurrent release/v2.29.0); the platform answers 400 outside them. It reads
# groupPage as a Java int, and measures the trimmed groupSearch in UTF-16 units.
BUDGET_GROUP_PAGE_RANGE = (0, 2**31 - 1)
BUDGET_GROUP_SIZE_RANGE = (1, 100)
BUDGET_GROUP_SEARCH_MAX_LENGTH = 100
BUDGET_GROUP_SEARCH_LIMIT = (
    f"at most {BUDGET_GROUP_SEARCH_MAX_LENGTH} UTF-16 units after trimming (a character outside "
    "the Basic Multilingual Plane, such as an emoji, counts as 2)"
)

_BUDGET_GROUP_PAGE_FILTER_MAP = {
    "group_page": "groupPage",
    "group_size": "groupSize",
    "group_search": "groupSearch",
}
BUDGET_GROUP_PAGE_ARGUMENTS = tuple(_BUDGET_GROUP_PAGE_FILTER_MAP)
BUDGET_GROUP_PAGE_PARAMETERS = tuple(_BUDGET_GROUP_PAGE_FILTER_MAP.values())

# AIAnomalyProgressController.getBudgetProgress (hypercurrent release/v2.29.0) answers such an
# alert with InvalidRequestException, a 400, with or without a group argument; only the budget
# reset answers it with 422.
_NOT_A_BUDGET_WITH_A_PERIOD = "an alert that is not a CUMULATIVE_USAGE budget with a tracking period"
_CHECK_THE_ALERT_TYPE = "Use get(anomaly_id=...) to check the alert's alertType"

# The key search's documented page-size bounds. ProviderDimensionsService.searchApiKeys
# clamps a size outside them rather than refusing it, which would answer for a page
# size nobody asked for. Its own bound, not the Spring page cap in common/platform_paging.py.
PROVIDER_API_KEY_PAGE_SIZE_RANGE = (1, 100)

# A key-search page starting at or past this result comes back empty with only the total.
PROVIDER_API_KEY_SEARCH_DEPTH = 1000

# An SDK alert stores an API_KEY row without complaint and then cannot evaluate it
# (AIAlertCriteriaQueryBuilder refuses the dimension), so the data source is half of the rule.
API_KEY_FILTER_GUIDANCE = (
    "An API_KEY filter row takes a key's `id` as its `value` (or several ids in `values` "
    "with IN) and only works on a provider alert, so set `dataSource` to `PROVIDER` in "
    f"anomaly_data. Provider alerts take {' or '.join(PROVIDER_ALERT_TYPES)}, a DAILY, "
    "WEEKLY or MONTHLY period (QUARTERLY for budgets), the metrics "
    f"{', '.join(PROVIDER_METRICS)}, and only {', '.join(PROVIDER_FILTER_DIMENSIONS)} "
    "filters; the platform refuses anything else."
)

ANOMALY_DATA_CHANGE_REASON_NOTE = (
    f"anomaly_data also takes {CHANGE_REASON_FIELD} on create and update. "
    f"{CHANGE_REASON_FIELD_NOTE} The quick create actions take none."
)

ANOMALY_DATA_WRITE_ONLY_NOTE = f"{ANOMALY_DATA_CHANGE_REASON_NOTE} {CONFIRM_PERSON_NOTE}"

API_KEY_FILTER_EXAMPLE = (
    'create(anomaly_data={"name": "Production key budget", "dataSource": "PROVIDER", '
    '"alertType": "CUMULATIVE_USAGE", "metricType": "TOTAL_COST", '
    '"operatorType": "GREATER_THAN", "threshold": 500, "periodDuration": "MONTHLY", '
    '"filters": [{"dimension": "API_KEY", "operator": "IS", "value": "<id>"}]})'
)

DEPARTMENT_FILTER_GUIDANCE = (
    "A DEPARTMENT filter row takes the department's numeric id as its `value` with the IS "
    "operator (find the id with manage_customers `list_departments`), and "
    f"`includeDescendants` ({DEPARTMENT_INCLUDE_DESCENDANTS_DEFAULT}). On an alert, which "
    "notifies and does not stop spend, DEPARTMENT fits only "
    f"{DEPARTMENT_ALERT_BUDGET_SHAPE}, in one of these forms: {DEPARTMENT_ALERT_FORMS}. "
    f"On an alert, {DEPARTMENT_ALERT_OTHER_GROUPINGS}. "
    "To combine a Department filter with other filters, use \"Enforce a hard stop\" in "
    "manage_cost_controls instead. The platform refuses any other shape, and accepts these "
    f"only for a company with {DEPARTMENT_ALERT_SWITCHES}. Its refusal is shown as is."
)

DEPARTMENT_FILTER_EXAMPLE = (
    'create(anomaly_data={"name": "Department budget", "alertType": "CUMULATIVE_USAGE", '
    '"metricType": "TOTAL_COST", "operatorType": "GREATER_THAN", "threshold": 500, '
    '"periodDuration": "MONTHLY", '
    '"filters": [{"dimension": "DEPARTMENT", "operator": "IS", "value": "<department id>", '
    '"includeDescendants": true}]})'
)

DEPARTMENT_PER_PERSON_EXAMPLE = (
    'create(anomaly_data={"name": "Engineering per-person budget", '
    '"alertType": "CUMULATIVE_USAGE", "metricType": "TOTAL_COST", '
    '"operatorType": "GREATER_THAN", "threshold": 500, "periodDuration": "MONTHLY", '
    '"groupBy": "SUBSCRIBER", '
    '"filters": [{"dimension": "DEPARTMENT", "operator": "IS", "value": "<department id>", '
    '"includeDescendants": true}]})'
)

TEAM_LOG_TOOL_PROFILE_NOTE = (
    "get_cost_controls is published by the business profile, not the starter one"
)

TEAM_CHANGE_LOG_POINTER = (
    "Every budget and alert change of the team within a window is "
    "get_cost_controls list_control_changes, which requires since and until; "
    + TEAM_LOG_TOOL_PROFILE_NOTE
)

ONE_ALERT_IN_A_WINDOW = (
    "For one alert's changes in a window, call get_cost_controls list_control_changes with "
    "since, until, subject_type='ALERT' and subject_id set to the alert id; "
    + TEAM_LOG_TOOL_PROFILE_NOTE
)

HISTORY_READ_ARGUMENTS: Dict[str, Tuple[str, ...]] = {
    "list_changes": ("anomaly_id", "alert_id", "page", "size"),
    "get_changes_summary": ("anomaly_id", "alert_id"),
}


def refuse_history_arguments_the_read_ignores(action: str, arguments: Dict[str, Any]) -> None:
    """Refuse every argument a history read does not take, by the rule both guardrail tools share."""
    reads = HISTORY_READ_ARGUMENTS.get(action)
    if reads is not None:
        refuse_every_argument_the_read_ignores(
            action,
            arguments,
            reads=reads,
            sent_on_every_call=arguments_filled_on_every_call("manage_alerts", action),
            alternative=ONE_ALERT_IN_A_WINDOW,
        )


ALERT_HISTORY_EXAMPLES = """```bash
list_changes(anomaly_id="anom_123")             # Who changed an alert rule, when, why, and each setting before and after (paged)
get_changes_summary(anomaly_id="anom_123")      # Who created the alert rule, who changed it last and the reason given
```"""

# Module-level — must stay in sync with AlertType enum members.
_ALERT_TYPE_DESCRIPTIONS = {
    AlertType.THRESHOLD.value: "real-time spike detection on a metric crossing a threshold",
    AlertType.CUMULATIVE_USAGE.value: "budget / quota tracking across a billing period",
    AlertType.RELATIVE_CHANGE.value: "trend detection: alert on a change by a percentage (PERCENT_INCREASE/PERCENT_DECREASE) or by an amount such as dollars (INCREASES_BY/DECREASES_BY)",
}


def _bulk_answer(
    result_text: str, successful: int, failed: int
) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
    """A bulk switch answer, flagged as an error when every attempt failed."""
    if successful == 0 and failed > 0:
        raise_refusal(result_text, error_code=ErrorCodes.API_ERROR)
    return [TextContent(type="text", text=result_text)]


_UNAMBIGUOUS_HISTORY_WORDS = frozenset(
    {"history", "historical", "fired", "triggered", "events", "incidents", "occurred",
     "happened", "timeline", "resolved"}
)
_UNAMBIGUOUS_RULE_WORDS = frozenset(
    {"rule", "rules", "definition", "definitions", "configuration", "config", "setup"}
)
_HISTORY_LEANING_WORDS = frozenset(
    {"recent", "last", "past", "when", "active", "ongoing", "duration", "frequency"}
)
_RULE_LEANING_WORDS = frozenset(
    {"create", "define", "configure", "manage", "enable", "disable", "threshold", "budget",
     "quota", "monitoring", "watch", "track"}
)
_NOTHING_WAS = {"enable": "enabled", "disable": "disabled", "toggle": "toggled"}


def _switch_action(enabled: bool) -> str:
    return "enable" if enabled else "disable"


async def _put_switched(
    client: ReveniumClient, anomaly_id: str, body: Dict[str, Any], action: str
) -> Dict[str, Any]:
    """PUT a switched alert; a refusal over a missing Slack channel says nothing was switched."""
    return await put_anomaly(client, anomaly_id, body, _NOTHING_WAS[action])


def _refuse_a_contradicted_percent_setting(
    arguments: Dict[str, Any], anomaly_data: Dict[str, Any]
) -> None:
    """Refuse a create whose flat percent setting anomaly_data contradicts, instead of dropping it."""
    flat = arguments.get("isPercentage")
    if flat is None:
        return
    agreed_percent_setting(
        [
            ("isPercentage", flat),
            ("anomaly_data.isPercentage", anomaly_data.get("isPercentage")),
            ("anomaly_data.is_percentage", anomaly_data.get("is_percentage")),
        ],
        "created",
    )


def _switched_body(stored: Dict[str, Any], enabled: bool) -> Dict[str, Any]:
    """The stored alert with `enabled` changed and no percent setting left on an amount."""
    return without_percent_setting_on_an_amount({**stored, "enabled": enabled})


def _note_paragraph(note: Optional[str]) -> str:
    return f"\n\n{note}" if note else ""


def _noted_line(line: str, note: Optional[str]) -> str:
    return f"{line}. {note}" if note else line


_BULK_LINES_LISTED = 10


def _first_lines(lines: List[str], rest_label: str) -> str:
    listed = "\n".join(lines[:_BULK_LINES_LISTED])
    if len(lines) <= _BULK_LINES_LISTED:
        return listed
    return f"{listed}\n... and {len(lines) - _BULK_LINES_LISTED} {rest_label}"


async def _put_enabled(
    client: ReveniumClient,
    anomaly_id: str,
    stored: Dict[str, Any],
    enabled: bool,
    action: str,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """PUT the stored alert back switched, once the platform's rules pass on it.

    Answers the platform's alert, and the note when a percent setting was turned off.
    """
    body = _switched_body(stored, enabled)
    refuse_stored_alert_rule_breach(body, stored, action)
    try:
        updated = await _put_switched(client, anomaly_id, body, action)
        return updated, percent_setting_turned_off_note(stored)
    except ValidationError as e:
        raise_refusal(e.format_user_message(), error_code=e.error_code, field=e.details.get("field"))


def _whole_number(value: Any) -> Optional[int]:
    """``value`` as a whole number, or None for anything else, a boolean included."""
    if isinstance(value, bool):
        return None
    try:
        return int(str(value))
    except ValueError:
        return None


def _utf16_length(text: str) -> int:
    """The length a Java or Kotlin String gives ``text``: a character outside the BMP counts twice."""
    return len(text.encode("utf-16-le")) // 2


def _format_budget_share(share: float) -> str:
    """Render a budget-progress share (0.75 means 75%) as a percentage."""
    return f"{share * 100:.1f}".rstrip("0").rstrip(".") + "%"


def _budget_figure(entry: Dict[str, Any], value: Any) -> str:
    """One of a budget's figures in its metric's unit, or without a unit when the entry names no metric."""
    metric = entry.get("metricType")
    if not (metric and is_finite_number(value)):
        return render_plain_amount(value)
    if is_money_metric(metric):
        return _signed_dollars(value)
    return format_alert_value(value, metric)


def _signed_dollars(value: Any) -> str:
    """render_dollars with the sign ahead of the symbol; n/a when missing."""
    if is_finite_number(value) and value < 0:
        return f"-{render_dollars(-value)}"
    return render_dollars(value)


def _format_budget_spend(entry: Dict[str, Any], spend: Any) -> str:
    return f"{_budget_figure(entry, spend)}/{_budget_figure(entry, entry.get('threshold'))}"


def _metric_type_reference() -> str:
    named = ", ".join(
        ["TOTAL_COST", "COST_PER_TRANSACTION", "TOKEN_COUNT", "ERROR_RATE", "QUALITY_RATE",
         *advertised_metrics(TOOL_DIMENSION_METRICS)]
    )
    reference = (
        f"Metric the alert monitors ({named} and others). Checked against the platform's "
        "metric list before the request."
    )
    if tool_metric_guidance():
        reference += (
            " TOOL_COST and TOOL_CALL_COUNT count tool events and take their own alert types "
            "and scopes; see TOOL_COST and TOOL_CALL_COUNT in get_capabilities"
        )
    return reference


def _is_over_budget(entry: Dict[str, Any], share: float) -> bool:
    """A grouped budget's threshold applies to each group, so its summed share cannot say it is over."""
    groups = entry.get("groups")
    if not (isinstance(groups, list) and groups):
        return share > 1
    group_shares = (g.get("percentUsed") for g in groups if isinstance(g, dict))
    return any(isinstance(s, (int, float)) and s > 1 for s in group_shares)


def _format_budget_usage(entry: Dict[str, Any], share: float) -> str:
    """Render percentUsed, a fraction per the BudgetProgressResource schema, as "N% used"."""
    usage = f"{_format_budget_share(share)} used"
    return f"{usage} (over budget)" if _is_over_budget(entry, share) else usage


def _spend_outside_every_department(entry: Dict[str, Any]) -> Optional[str]:
    """The spend a department-grouped budget leaves uncovered, or None when the platform measured none.

    It stays apart from the summed figures because it is not covered by this budget.
    """
    spend = entry.get("spendNotInAnyDepartment")
    if not is_finite_number(spend):
        return None
    return f"{_budget_figure(entry, spend)} outside every department (not covered by this budget)"


def _grouped_budget_parts(entry: Dict[str, Any], group_count: int) -> List[str]:
    """Render a grouped budget's figures, leading with the totals' scope.

    The threshold of a grouped budget applies to each group on its own and
    the alert fires per group, so currentValue/percentUsed (every group added
    together) can read as safe while one group is over. worstPercentUsed and
    risk come from the highest group.
    """
    parts = [f"{_format_budget_spend(entry, entry.get('currentValue'))} summed across groups"]
    percent = entry.get("percentUsed")
    if isinstance(percent, (int, float)):
        parts.append(f"{_format_budget_share(percent)} used summed across groups")
    parts.extend(_highest_group_part(entry.get("worstPercentUsed")))
    risk = entry.get("risk")
    if risk:
        parts.append(f"risk {risk} (from the highest group)")
    over = entry.get("groupsOverLimit")
    if isinstance(over, int):
        parts.append(f"{over} of {group_count} groups at or over the threshold")
    else:
        parts.append(f"{group_count} groups")
    close = entry.get("groupsCloseToLimit")
    if isinstance(close, int):
        parts.append(
            f"groups at 80% or more of the threshold and under 100%: {close} (the unattributed group "
            "and deleted departments' groups are not counted)"
        )
    closest = entry.get("closestGroups")
    if closest:
        named = ", ".join(_group_with_spend(entry, group) for group in closest)
        parts.append(f"groups nearest the threshold and still under it: {named}")
    return parts


def _group_with_spend(entry: Dict[str, Any], group: Dict[str, Any]) -> str:
    name = group.get("groupDisplayName") or group.get("groupValue")
    return f"{_single_line(name, _NAME_MAX_LENGTH)} {_budget_figure(entry, group.get('currentValue'))}"


def _highest_group_part(worst: Any) -> List[str]:
    if not isinstance(worst, (int, float)):
        return []
    return [f"highest group {_format_budget_share(worst)} used (the figure the per-group alert uses)"]


def _grouped_budget_summary(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The figures over every group, or None without them.

    The single read sends them as ``summary`` with a group page; without group arguments
    it sends every group and no summary, so the same figures are added up from the groups.
    """
    summary = entry.get("summary")
    if not isinstance(summary, dict):
        summary = _summary_of_every_group(entry)
    if summary is None:
        return None
    if not (is_finite_number(summary.get("totalCurrentValue")) and is_finite_number(entry.get("threshold"))):
        return None
    return summary


def _every_group(entry: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """The groups of an answer that lists all of them with their spend, or None.

    A portfolio row lists only its highest groups beside totals of its own, and a group
    page only one page, so neither is added up.
    """
    groups = entry.get("groups")
    if not isinstance(groups, list) or is_finite_number(entry.get("currentValue")):
        return None
    if isinstance(entry.get("groupPage"), dict) or "groupCount" in entry:
        return None
    if not all(isinstance(group, dict) and is_finite_number(group.get("currentValue")) for group in groups):
        return None
    return groups


def _lists_no_groups(entry: Dict[str, Any]) -> bool:
    return _every_group(entry) == []


def _no_groups_parts(entry: Dict[str, Any]) -> List[str]:
    parts = ["no groups listed for this window, so there is no group spend to sum or check"]
    threshold = entry.get("threshold")
    if is_finite_number(threshold):
        parts.append(f"threshold {_budget_figure(entry, threshold)} per group")
    return parts


def _positive_number(value: Any) -> Optional[float]:
    return float(value) if is_finite_number(value) and value > 0 else None


def _summary_of_every_group(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The platform's group summary, added up from an answer that lists every group.

    As the platform counts it (GroupedBudgetSummary.kt detailSummary), only a threshold
    above zero puts a group over the limit or gives the highest group's share: the highest
    checked group's currentValue / threshold, floored at 0, so it reads 0 when every
    group is a deleted department's.
    """
    groups = _every_group(entry)
    threshold = entry.get("threshold")
    if not groups or not is_finite_number(threshold):
        return None
    limit = _positive_number(threshold)
    checked = [group for group in groups if not group.get("departmentDeleted")]
    checked_spend = [group["currentValue"] for group in checked]
    summary: Dict[str, Any] = {
        "groupCount": len(groups),
        "checkedGroupCount": len(checked),
        "groupsOverLimit": 0 if limit is None else sum(1 for spend in checked_spend if spend >= limit),
        "totalCurrentValue": sum(group["currentValue"] for group in groups),
    }
    if limit is not None:
        summary["worstPercentUsed"] = max([0.0, *checked_spend]) / limit
    return summary


def _grouped_budget_summary_parts(entry: Dict[str, Any], summary: Dict[str, Any]) -> List[str]:
    """Render a per-group budget's figures over every group, whatever page or search was asked for.

    A deleted department's group is listed but never checked against the limit, so
    groupsOverLimit counts out of checkedGroupCount rather than groupCount.
    """
    parts = [f"{_format_budget_spend(entry, summary['totalCurrentValue'])} summed across groups"]
    parts.extend(_highest_group_part(summary.get("worstPercentUsed")))
    over = summary.get("groupsOverLimit")
    checked = summary.get("checkedGroupCount")
    if isinstance(over, int) and isinstance(checked, int):
        parts.append(f"{over} of {checked} checked groups at or over the threshold")
    group_count = summary.get("groupCount")
    if isinstance(group_count, int) and isinstance(checked, int) and group_count > checked:
        parts.append(
            f"{group_count} groups, {group_count - checked} of them deleted departments' "
            "groups that are never checked"
        )
    return parts


def _group_page_lines(entry: Dict[str, Any]) -> List[str]:
    """Say which page of a per-group budget's groups the answer holds, when it holds one."""
    page = entry.get("groupPage")
    if not isinstance(page, dict):
        return []
    number, total_pages, matching = page.get("number"), page.get("totalPages"), page.get("totalElements")
    if not (isinstance(number, int) and isinstance(total_pages, int) and isinstance(matching, int)):
        return []
    lines = [f"Groups: {_group_page_position(number, total_pages)} · {matching} matching"]
    if number + 1 < total_pages:
        lines.append(
            f"More groups exist: pass group_page={number + 1} with the same group_size and "
            "group_search for the next page."
        )
    return lines


def _group_page_position(number: int, total_pages: int) -> str:
    """The page counted from 1 for the reader, beside the 0-based group_page that asks for it."""
    if total_pages == 0:
        return "no group matches"
    if number >= total_pages:
        return f"group_page={number} is past the last page, group_page={total_pages - 1}"
    return f"page {number + 1} of {total_pages} (group_page={number})"


_DELETED_DEPARTMENT_FIX = "edit the budget to pick another department, or delete the budget."

_BLOCKED_BUDGET_ACTIONS = {
    "SPEND_UNAVAILABLE": ("Retry later", None),
    "DEPARTMENT_DELETED": ("Not retryable", _DELETED_DEPARTMENT_FIX),
    "NO_BILLING_DATA": ("Retry later", "check the billing connection if this persists."),
}

_NO_FIGURES_REASON = "The platform's answer carries no spend and threshold figures for this budget."

_MARKDOWN_SPECIALS = re.compile(r"[\\`*\[\]<>|]|(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])")

# Department.name is a 256-character column upstream, so a real name, id or code is
# never cut; a platform sentence gets the bound customer_management gives a warning line.
_NAME_MAX_LENGTH = 256
_MESSAGE_MAX_LENGTH = 500


def _single_line(text: Any, max_length: int) -> str:
    """Platform or user text made safe for one markdown bullet: one bounded line, no live markup."""
    return _MARKDOWN_SPECIALS.sub(lambda m: "\\" + m.group(0), one_line(text, max_length))


def _blocked_budget_action(code: Optional[str], reason: str) -> Optional[str]:
    """What to do about a blocked budget, without repeating advice the reason already gives."""
    lead, advice = _BLOCKED_BUDGET_ACTIONS.get(code or "", (None, None))
    if lead is None:
        return None
    if advice is None or advice in reason.casefold():
        return f"{lead}."
    return f"{lead}: {advice}"


def _budget_blocker(entry: Dict[str, Any]) -> Optional[Tuple[Optional[str], Optional[str]]]:
    """The (code, reason) of a budget the platform could not read, from a portfolio row or a bulk error item."""
    unavailable = entry.get("unavailable")
    if isinstance(unavailable, dict):
        code, reason = _shown_text(unavailable.get("code")), _shown_text(unavailable.get("reason"))
        if code or reason:
            return code, reason
    error = entry.get("error")
    if isinstance(error, dict):
        code = _shown_text(error.get("code")) or _shown_text(error.get("type"))
        message = _shown_text(error.get("message"))
        if code or message:
            return code, message
    return None


def _shown_text(value: Any) -> Optional[Any]:
    """The value, or None when nothing of it would show on the rendered line."""
    return value if value is not None and one_line(value, _MESSAGE_MAX_LENGTH) else None


def _format_budget_blocker(code: Optional[str], reason: Optional[str]) -> str:
    code = _single_line(code, _NAME_MAX_LENGTH) if code else None
    reason = _single_line(reason, _MESSAGE_MAX_LENGTH) if reason else ""
    text = f"state unavailable ({code})." if code else "state unavailable."
    if reason:
        text += f" {reason}"
    action = _blocked_budget_action(code, reason)
    return f"{text} {action}" if action else text


def _format_budget_department(entry: Dict[str, Any]) -> Optional[str]:
    department = entry.get("departmentFilter")
    if not isinstance(department, dict):
        return None
    name = department.get("name")
    department_id = department.get("departmentId")
    suffix = " (including sub-departments)" if department.get("includeSubDepartments") else ""
    if name:
        return f"department {_single_line(name, _NAME_MAX_LENGTH)}{suffix}"
    unnamed = "an unnamed department"
    if department_id is not None:
        unnamed += f" (`{_single_line(department_id, _NAME_MAX_LENGTH)}`)"
    return unnamed + suffix


def _format_budget_notice(entry: Dict[str, Any]) -> Optional[str]:
    notice = entry.get("notice")
    text = notice.get("text") if isinstance(notice, dict) else None
    return f"note: {_single_line(text, _MESSAGE_MAX_LENGTH)}" if text else None


EMPTY_BUDGET_PORTFOLIO = (
    "**Budget Progress Portfolio**\n\n"
    "No budget alerts you can read on the team your credentials resolve to "
    "(other teams you can read may have some)."
)
CREATE_A_BUDGET_ALERT_HINT = " Create one with `create_cumulative_usage_alert(...)` to start tracking period spend."


def _empty_budget_portfolio() -> str:
    """The empty portfolio, suggesting a budget alert only to a caller who may create one."""
    if caller_may_run("manage_alerts", "create_cumulative_usage_alert"):
        return EMPTY_BUDGET_PORTFOLIO + CREATE_A_BUDGET_ALERT_HINT
    return EMPTY_BUDGET_PORTFOLIO


def _empty_budget_portfolio_page(page: Any, total: Any) -> Optional[str]:
    """What an empty page after the first says when the portfolio itself is not known to be empty."""
    if str(page).strip() in ("", "0") or total == 0:
        return None
    return (
        "**Budget Progress Portfolio**\n\n"
        f"No budget alert on page {one_line(page, 20)}; read page=0 for the first ones."
    )


PERIOD_TOTALS_HEADING = "**Totals per budget period**"
PERIOD_TOTALS_SCOPE_NOTE = (
    "Over every budget on the team your credentials resolve to that you can read, on every page, "
    "not only this one. A dollar covered by two budgets counts in both, so these totals can double "
    "count. Budgets split per group are their own line and are never added to the one-limit line."
)
PERIOD_TOTALS_MISSING = (
    f"{PERIOD_TOTALS_HEADING}: period_totals was asked for, but the platform's answer carries no periodTotals."
)
# A metric such as COST_PER_TRANSACTION is in dollars but still sits in otherMetricCounts, so the
# label names the two metrics the contract totals rather than calling the others "not dollars".
PERIOD_TOTALS_OTHER_METRICS_LABEL = (
    "Budgets on other metrics, not in the totals above (those cover TOTAL_COST and TOOL_COST budgets only)"
)

# notInTotals reason codes, in the words of BudgetPeriodTotalsResource in the platform contract.
_PERIOD_TOTALS_LEFT_OUT_REASONS = {
    "INVALID_LIMIT": "the limit is zero or negative",
    "SPEND_UNAVAILABLE": "spend could not be loaded just now",
    "DEPARTMENT_DELETED": "the budget's department was deleted",
    "NO_BILLING_DATA": "a billed budget whose provider has no billing data yet",
    "BILLING_DATA_STALE": "a billed budget whose provider's billing data has stopped updating",
    "NOT_CALCULATED": "the budget cannot be calculated; the items leave it out",
}


def _whole_count(value: Any) -> str:
    return "n/a" if isinstance(value, bool) or not isinstance(value, int) else str(value)


def _budgets(value: Any) -> str:
    return "1 budget" if value == 1 and not isinstance(value, bool) else f"{_whole_count(value)} budgets"


def _named_counts(counts: Any, explanations: Dict[str, str]) -> Optional[str]:
    if not isinstance(counts, dict) or not counts:
        return None
    named = []
    for name, count in counts.items():
        explanation = explanations.get(name)
        suffix = f" ({explanation})" if explanation else ""
        named.append(f"{_single_line(name, _NAME_MAX_LENGTH)} {_whole_count(count)}{suffix}")
    return ", ".join(named)


def _dollar_budget_counts(block: Dict[str, Any], at_risk: str, over: str) -> str:
    return (
        f"{_budgets(block.get('budgetCount'))}, switched-off ones included"
        f" · {_whole_count(block.get('atRiskCount'))} enabled {at_risk}"
        f" · {_whole_count(block.get('limitReachedCount'))} enabled {over}"
    )


def _ungrouped_dollar_line(block: Any) -> str:
    label = "One limit per budget"
    if not isinstance(block, dict):
        return f"  - {label}: not in the platform's answer"
    return (
        f"  - {label}: {_signed_dollars(block.get('spendTotal'))} spent of "
        f"{_signed_dollars(block.get('limitTotal'))} budgeted · "
        + _dollar_budget_counts(block, "at risk (70% to 100% used)", "over the limit (more than 100% used)")
    )


def _grouped_dollar_line(block: Any) -> str:
    label = "Split per group (no limit total: each group has its own limit)"
    if not isinstance(block, dict):
        return f"  - {label}: not in the platform's answer"
    return (
        f"  - {label}: {_signed_dollars(block.get('spendTotal'))} spent · "
        + _dollar_budget_counts(
            block,
            "with the highest group at risk (70% to 100% used)",
            "with the highest group over the limit (more than 100% used)",
        )
    )


def _period_totals_entry(entry: Dict[str, Any]) -> List[str]:
    period = entry.get("period")
    period_label = _single_line(period, _NAME_MAX_LENGTH) if period else "Unnamed period"
    lines = [
        f"- {period_label} · {_budgets(entry.get('budgetCount'))}",
        _ungrouped_dollar_line(entry.get("ungroupedDollar")),
        _grouped_dollar_line(entry.get("groupedDollar")),
    ]
    other_metrics = _named_counts(entry.get("otherMetricCounts"), {})
    if other_metrics:
        lines.append(f"  - {PERIOD_TOTALS_OTHER_METRICS_LABEL}: {other_metrics}")
    left_out = _named_counts(entry.get("notInTotals"), _PERIOD_TOTALS_LEFT_OUT_REASONS)
    if left_out:
        lines.append(f"  - Left out of both dollar lines: {left_out}")
    return lines


def _period_totals_list(answer: Any) -> Optional[List[Any]]:
    """The answer's periodTotals list; None when the answer carries none."""
    totals = answer.get("periodTotals") if isinstance(answer, dict) else None
    return totals if isinstance(totals, list) else None


def _render_period_totals(totals: Optional[List[Any]], requested: bool) -> Optional[str]:
    """The portfolio's periodTotals block; None when it was neither asked for nor answered."""
    if totals is None:
        return PERIOD_TOTALS_MISSING if requested else None
    if not totals:
        return f"{PERIOD_TOTALS_HEADING}\n\nNo budget to total."
    lines = [line for entry in totals if isinstance(entry, dict) for line in _period_totals_entry(entry)]
    return f"{PERIOD_TOTALS_HEADING}\n{PERIOD_TOTALS_SCOPE_NOTE}\n\n" + "\n".join(lines)


def _coded_refusal_details(error: ReveniumAPIError) -> Optional[Tuple[str, str]]:
    """The (code, message) of any 422 whose body names a ``details.code``, whatever the code is."""
    data = error.response_data if isinstance(error.response_data, dict) else {}
    body = data.get("error_data", data)
    if not isinstance(body, dict):
        return None
    details = body.get("details")
    code = details.get("code") if isinstance(details, dict) else None
    if not isinstance(code, str) or not code:
        return None
    return code, _single_line(body.get("message") or error.platform_message, _MESSAGE_MAX_LENGTH)


def _coded_refusal(error: ReveniumAPIError, anomaly_id: Any) -> Optional[ToolError]:
    refusal = _coded_refusal_details(error)
    if refusal is None:
        return None
    code, message = refusal
    code = _single_line(code, _NAME_MAX_LENGTH)
    action = _blocked_budget_action(code, message or "")
    return ToolError(
        message=f"{message} ({code})" if message else f"The platform refused this request ({code})",
        error_code=ErrorCodes.BUSINESS_RULE_VIOLATION,
        field="anomaly_id",
        value=str(anomaly_id),
        suggestions=[action] if action else [],
    )


_SELF_TEST_BUILT_IN_LISTS_EXPECTED = """**Alerts self-test**

**Result**: Alerts use the built-in lists of alert types, metrics and operators. This is expected on a server where each caller signs in or sends their own API key. There is nothing you need to do.
"""

_SELF_TEST_SERVICE_NOT_STARTED = """**Alerts self-test**

**Result**: The capability service did not start on this server, so alerts use the built-in lists of alert types, metrics and operators.

**What to check**:
- `REVENIUM_API_KEY` is set to your full Revenium API key.
- `REVENIUM_TEAM_ID` is set to your team's ID. Without it, the server looks the team up with your API key, and that can fail.
- If both are right, look in the server's log for an error written when it started.

Then restart the server.
"""


def _self_test_without_capability_service() -> str:
    if credentials_are_per_request():
        return _SELF_TEST_BUILT_IN_LISTS_EXPECTED
    return _SELF_TEST_SERVICE_NOT_STARTED


def _quick_threshold_label(threshold: Any, is_percentage: bool) -> str:
    return f"{threshold}%" if is_percentage else str(threshold)


@contextmanager
def _refusing_without_an_email() -> Iterator[None]:
    """Turn the missing-email ValidationError into a refusal the MCP envelope flags."""
    try:
        yield
    except ValidationError as e:
        raise_refusal(e.format_user_message(), field="email")


class AlertManagement(ToolBase, SlackPromptingMixin):
    """Consolidated alert and anomaly management tool.

    Provides comprehensive alert management functionality including:
    - AI anomaly detection and management
    - Alert querying and investigation
    - Natural language processing for alert creation
    - Bulk operations for enable/disable
    - Analytics and metrics
    - Metadata provider capabilities
    """

    tool_name = "manage_alerts"
    tool_description = "AI spending alerts and anomaly monitoring with three alert types: (1) Spike Detection - create_threshold_alert for real-time monitoring, (2) Budget Threshold - create_cumulative_usage_alert for period tracking, (3) Relative Change - create with alertType RELATIVE_CHANGE and PERCENT_INCREASE/PERCENT_DECREASE (percent) or INCREASES_BY/DECREASES_BY (amount) operators for trend detection. Supports persistence-based triggering with triggerAfterPersistsDuration. Use get_examples() for comprehensive usage guidance."
    business_category = "Revenium Cost Alert Functionality"
    tool_type = ToolType.ANALYTICS
    tool_version = "2.0.0"

    def __init__(self, ucm_helper=None) -> None:
        """Initialize the consolidated alert management tool.

        Args:
            ucm_helper: UCM integration helper for capability management
        """
        super().__init__(ucm_helper)

        # Initialize core managers
        self.anomaly_manager = AnomalyManager()
        self.alert_manager = AlertManager()
        self.semantic_processor = AlertSemanticProcessor()
        self.analytics_engine = AnalyticsEngine()
        self.formatter = UnifiedResponseFormatter("manage_alerts")

    async def close(self):
        """Close the alert management tool and cleanup resources."""
        # Close any resources if needed
        pass

    async def handle_action(
        self,
        action: str,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle alert management actions with unified routing.

        Args:
            action: Action to perform
            arguments: Action arguments

        Returns:
            Formatted response
        """
        try:
            refuse_history_arguments_the_read_ignores(action, arguments)
            known_actions = await self._get_supported_actions()
            refuse_arguments_the_action_ignores(
                action,
                arguments,
                BUDGET_GROUP_PAGE_ARGUMENTS,
                honoured_by=("get_budget_progress",),
                known_actions=known_actions,
                alternative="To page one per-group budget's groups, call get_budget_progress with anomaly_id",
            )
            refuse_arguments_the_action_ignores(
                action,
                arguments,
                ("period_totals",),
                honoured_by=("get_budget_portfolio",),
                known_actions=known_actions,
                alternative=(
                    "For totals per budget period over every budget on the team, call "
                    "get_budget_portfolio with page=0 and period_totals=true"
                ),
            )
            # Get client
            client = await self.get_client(ctx=ctx)

            # Compatibility alias for the anomaly_id parameter. The capabilities
            # text and several example payloads still call the resource
            # identifier "alert_id" in places where the underlying handler
            # expects anomaly_id (e.g. get/update/delete/disable on anomaly
            # resources). Treat alert_id as a synonym when anomaly_id is
            # missing so callers following the docs do not hit a 400 for the
            # parameter name alone. Alerts-resource paths are unaffected: the
            # alert_operations branch reads alert_id directly and never
            # consults anomaly_id.
            #
            # Use key-presence (not truthiness) so an explicitly-passed
            # falsy anomaly_id (None, "", 0) still wins over alert_id —
            # silently overwriting an explicit value would violate the
            # "anomaly_id wins when both are passed" invariant.
            if "anomaly_id" not in arguments and arguments.get("alert_id"):
                arguments = {**arguments, "anomaly_id": arguments["alert_id"]}

            # Route to appropriate handler based on action
            if action == "list":
                return await self._handle_list(client, arguments)
            elif action == "get":
                return await self._handle_get(client, arguments)
            elif action == "create":
                return await self._handle_create(client, arguments)
            elif action == "update":
                return await self._handle_update(client, arguments)
            elif action == "delete":
                return await self._handle_delete(client, arguments)
            elif action == "clear_all":
                return await self._handle_clear_all(client, arguments)
            elif action == "query":
                return await self._handle_query(client, arguments)
            elif action == "validate":
                return await self._handle_validate(client, arguments)
            elif action == "get_capabilities":
                return await self._handle_get_capabilities()
            elif action == "test_ucm_integration":
                return await self._handle_test_ucm_integration()
            elif action == "get_examples":
                return await self._handle_get_examples(arguments)
            elif action == "get_agent_summary":
                return await self._handle_get_agent_summary()
            elif action == "create_cumulative_usage_alert":
                return await self._handle_create_cumulative_usage_alert(client, arguments)
            elif action == "create_threshold_alert":
                return await self._handle_create_threshold_alert(client, arguments)
            elif action == "create_from_text":
                return await self._handle_create_from_text(client, arguments)
            elif action == "create_simple":
                return await self._handle_create_simple(client, arguments)
            elif action == "enable":
                return await self._handle_enable_anomaly(client, arguments)
            elif action == "disable":
                return await self._handle_disable_anomaly(client, arguments)
            elif action == "enable_multiple":
                return await self._handle_enable_multiple(client, arguments)
            elif action == "disable_multiple":
                return await self._handle_disable_multiple(client, arguments)
            elif action == "enable_all":
                return await self._handle_enable_all_anomalies(client, arguments)
            elif action == "disable_all":
                return await self._handle_disable_all_anomalies(client, arguments)
            elif action == "toggle_status":
                return await self._handle_toggle_anomaly_status(client, arguments)
            elif action == "get_status":
                return await self._handle_get_anomaly_status(client, arguments)
            elif action == "reset_budget":
                return await self._handle_reset_budget(client, arguments)
            elif action == "get_budget_portfolio":
                return await self._handle_get_budget_portfolio(client, arguments)
            elif action == "get_budget_progress":
                return await self._handle_get_budget_progress(client, arguments)
            elif action == "search_provider_api_keys":
                return await self._handle_search_provider_api_keys(client, arguments)
            elif action == "list_changes":
                return await self._handle_list_changes(client, arguments)
            elif action == "get_changes_summary":
                return await self._handle_get_changes_summary(client, arguments)
            elif action in _UNAVAILABLE_ACTIONS:
                raise ToolError(
                    message=_UNAVAILABLE_ACTIONS[action],
                    error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                    field="action",
                    value=action,
                )
            else:
                # Use structured error for unknown action
                raise ToolError(
                    message=f"Unknown action '{action}' is not supported",
                    error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                    field="action",
                    value=action,
                    suggestions=[
                        "IMPORTANT: Always start with get_capabilities() and get_examples() to understand alert types!",
                        "Use get_capabilities() to see all available actions",
                        "Use get_examples() to see working examples",
                        "Check the action name for typos",
                    ],
                    examples={
                        "discovery_actions": [
                            "get_capabilities",
                            "get_examples",
                            "get_agent_summary",
                        ],
                        "creation_actions": [
                            "create_threshold_alert",
                            "create_cumulative_usage_alert",
                            "create_from_text",
                        ],
                        "management_actions": ["list", "get", "update", "delete", "clear_all"],
                        "analysis_actions": ["query", "validate"],
                        "bulk_operations": [
                            "enable_all",
                            "disable_all",
                            "enable_multiple",
                            "disable_multiple",
                        ],
                        "individual_control": [
                            "enable",
                            "disable",
                            "toggle_status",
                            "get_status",
                            "reset_budget",
                        ],
                        "budget_progress": [
                            "get_budget_portfolio",
                            "get_budget_progress",
                        ],
                        "filter_lookups": ["search_provider_api_keys"],
                        "change_history": ["list_changes", "get_changes_summary"],
                    },
                )

        except ToolError as e:
            logger.error(f"Tool error in alert management: {e}")
            # Re-raise ToolError to be handled by standardized_tool_execution
            raise e
        except ReveniumAPIError as e:
            logger.error(f"Revenium API error in alert management: {e}")
            # Re-raise ReveniumAPIError to be handled by standardized_tool_execution
            raise e
        except Exception as e:
            logger.error(f"Unexpected error in alert management: {e}")
            # Re-raise Exception to be handled by standardized_tool_execution
            raise e

    # ============================================================================
    # METADATA PROVIDER IMPLEMENTATION (from enhanced_alert_tools.py)
    # ============================================================================

    async def _get_tool_capabilities(self) -> List[ToolCapability]:
        """Get alert tool capabilities with UCM integration for dynamic parameter validation."""
        # Get UCM capabilities for dynamic trigger duration values
        ucm_trigger_durations = None
        if self.ucm_helper:
            try:
                ucm_capabilities = await self.ucm_helper.ucm.get_capabilities("alerts")
                ucm_trigger_durations = (
                    ucm_capabilities.get("trigger_durations") if ucm_capabilities else None
                )
            except Exception:
                # Fall back to static values if UCM is not available
                pass

        # Build trigger duration documentation
        if ucm_trigger_durations:
            trigger_duration_doc = f"str (optional) - Duration alert condition must persist before triggering. Valid values (UCM-verified): {', '.join(ucm_trigger_durations)}"
        else:
            # Fall back to TriggerDuration enum values
            trigger_duration_doc = "str (optional) - Duration alert condition must persist before triggering. Valid values from TriggerDuration enum: ONE_MINUTE, FIVE_MINUTES, FIFTEEN_MINUTES, THIRTY_MINUTES, ONE_HOUR, TWELVE_HOURS, TWENTY_FOUR_HOURS, SEVEN_DAYS, THIRTY_DAYS, DAILY, WEEKLY, MONTHLY, QUARTERLY"

        return [
            ToolCapability(
                name="AI Anomaly Detection",
                description="Create and manage AI-powered anomaly detection rules",
                parameters={
                    "resource_type": "str (anomalies, alerts)",
                    "list": {"filters": f"dict - {RULE_LIST_FILTERS_NOTE}"},
                    "query": {"filters": f"dict - {RULE_LIST_FILTERS_NOTE}"},
                    "create": {"anomaly_data": f"dict. {ANOMALY_DATA_WRITE_ONLY_NOTE}"},
                    "update": {
                        "anomaly_id": "str",
                        "anomaly_data": f"dict. {ANOMALY_DATA_WRITE_ONLY_NOTE}",
                    },
                    "delete": {
                        "anomaly_id": "str",
                        CHANGE_REASON_ARGUMENT: ALERT_CHANGE_REASON.capability_text(),
                    },
                    "clear_all": {
                        CHANGE_REASON_ARGUMENT: ALERT_CHANGE_REASON.capability_text(),
                    },
                },
                examples=[
                    "create(resource_type='anomalies', anomaly_data={'metric': 'TOTAL_COST', 'threshold': 100})",
                    "update(anomaly_id='anom_123', anomaly_data={'threshold': 150})",
                    "update(anomaly_id='anom_123', anomaly_data={'threshold': 150, "
                    "'changeReason': 'Threshold lowered after the October invoice'})",
                    "delete(anomaly_id='anom_123', change_reason='Retired and replaced by a budget')",
                    "clear_all(change_reason='Clean slate before the audit')",
                    ALERT_RULES_BY_CREATOR_EXAMPLE,
                    "create(resource_type='anomalies', anomaly_data={'name': 'Frontier model spend', "
                    "'alertType': 'THRESHOLD', 'metricType': 'TOTAL_COST', 'operatorType': "
                    "'GREATER_THAN', 'threshold': 500, 'filters': [{'dimension': 'MODEL', "
                    "'operator': 'IN', 'values': ['gpt-4', 'claude-sonnet-4-5']}]})",
                ],
                limitations=[
                    "Requires valid metric types",
                    "Threshold values must be positive",
                    "Some metrics require specific configurations",
                    f"Filter operators are {', '.join(FILTER_OPERATORS)}. "
                    + FILTER_IN_OPERATOR_NOTE,
                ],
            ),
            ToolCapability(
                name="Alert Investigation",
                description="Query and analyze triggered alerts with natural language",
                parameters={
                    "resource_type": "str (alerts)",
                    "query": "str (natural language)",
                    "filters": (
                        f"dict - accepted keys: {ALERT_FILTER_KEYS} (the endpoint declares no "
                        f"severity or status filter). {ALERT_HISTORY_DATE_FORMS} "
                        f"{ALERT_NAME_SEARCH_NOTE}"
                    ),
                },
                examples=[
                    "query(resource_type='alerts', query='show high cost alerts from last week')",
                    "list(resource_type='alerts', filters={'resolved': False})",
                    ALERT_HISTORY_BY_NAME_EXAMPLE,
                ],
                limitations=[
                    "Natural language parsing is best-effort",
                    "Complex queries may need manual filters",
                    "Severity is not a filter the alerts endpoint declares - "
                    "narrow by type or date instead",
                ],
            ),
            ToolCapability(
                name="Change History",
                description=(
                    "Read who changed an alert rule, when and why. "
                    + CHANGE_ENTRY_FIELDS_NOTE
                    + " "
                    + CHANGE_AUTHOR_NOTE
                ),
                parameters={
                    "list_changes": {
                        "anomaly_id": "str (required, the alert rule id; alert_id is read as the same)",
                        "page": "int (optional, 0-based)",
                        "size": f"int (optional, 1-{PLATFORM_MAX_PAGE_SIZE}, default 20)",
                    },
                    "get_changes_summary": {"anomaly_id": "str (required)"},
                },
                examples=[
                    'list_changes(anomaly_id="anom_123")',
                    'list_changes(anomaly_id="anom_123", page=1, size=50)',
                    'get_changes_summary(anomaly_id="anom_123")',
                ],
                limitations=[
                    "Both actions are read-only",
                    "get_changes_summary is unpaged: one object, so page and size are ignored",
                    TEAM_CHANGE_LOG_POINTER,
                ],
            ),
            ToolCapability(
                name="Enhanced Alert Creation",
                description="Simplified alert creation with Budget Threshold and Spike Detection methods, supporting all metric types and persistence-based triggering",
                parameters={
                    "create_cumulative_usage_alert (Budget Threshold)": {
                        "name": "str (required)",
                        "threshold": "float (required)",
                        "period": "str (required)",
                        "email": "str (required)",
                        "metric": "str (optional) - TOTAL_COST, TOKEN_COUNT, ERROR_RATE, etc.",
                        "triggerAfterPersistsDuration": trigger_duration_doc,
                    },
                    "create_threshold_alert (Spike Detection)": {
                        "name": "str (required)",
                        "threshold": "float (required)",
                        "period_minutes": "float (optional, default 15)",
                        "email": "str (required)",
                        "metric": "str (optional) - TOTAL_COST, TOKEN_COUNT, ERROR_RATE, etc.",
                        "triggerAfterPersistsDuration": trigger_duration_doc,
                    },
                    "create_from_text": {
                        "text": (
                            "str (required) - Natural language description including metric type "
                            "and the threshold number. A text with no number to read as the "
                            "threshold is refused, never given one; state it in the text or use "
                            "create. A text the parser reads a filter from is refused; state "
                            "filters with create"
                        ),
                        "name": "str (optional) - the alert's name; generated from the text when absent",
                        "email": "str (optional)",
                        "notificationAddresses": "list (optional) - further recipients",
                        "slack_config_id": "str (optional) - the default Slack configuration when absent",
                    },
                    "Advanced Alert Configuration": {
                        "triggerAfterPersistsDuration": trigger_duration_doc
                    },
                },
                examples=[
                    "# Budget Threshold alerts - track usage over time periods",
                    "create_cumulative_usage_alert(name='Budget Alert', threshold=5000, period='monthly', email='admin@co.com')",
                    "create_cumulative_usage_alert(name='Token Budget', metric='TOKEN_COUNT', threshold=1000, period='monthly', email='admin@co.com')",
                    "# Spike Detection alerts - immediate threshold monitoring",
                    "create_threshold_alert(name='Error Spike', metric='ERROR_RATE', threshold=1, period_minutes=15, email='ops@co.com')",
                    "# Persistence-based alerting - only trigger if condition persists",
                    "create_threshold_alert(name='Sustained Cost Spike', threshold=100, period_minutes=15, email='ops@co.com', triggerAfterPersistsDuration='FIFTEEN_MINUTES')",
                    "create_from_text(text='Alert when monthly token count exceeds 1000')",
                ],
                limitations=[
                    "Email addresses are required for notifications",
                    "Period values must be valid (daily, weekly, monthly, quarterly)",
                    "create_threshold_alert now supports triggerAfterPersistsDuration parameter",
                    "create_cumulative_usage_alert does not support triggerAfterPersistsDuration (use create() action)",
                    "triggerAfterPersistsDuration works with periodDuration to create persistence-based alerting",
                    f"Valid metrics: {', '.join(advertised_metric_types())}",
                ],
            ),
        ]

    async def _get_supported_actions(self) -> List[str]:
        """Get supported actions."""
        return [
            "list",
            "get",
            "create",
            "update",
            "delete",
            "clear_all",
            "query",
            "validate",
            "get_capabilities",
            "get_examples",
            "get_agent_summary",
            "create_cumulative_usage_alert",
            "create_threshold_alert",
            "create_from_text",
            "create_simple",
            "enable",
            "disable",
            "enable_multiple",
            "disable_multiple",
            "enable_all",
            "disable_all",
            "toggle_status",
            "get_status",
            "reset_budget",
            "get_budget_portfolio",
            "get_budget_progress",
            "search_provider_api_keys",
            "list_changes",
            "get_changes_summary",
        ]

    async def _get_tool_dependencies(self) -> List[ToolDependency]:
        """Get tool dependencies."""
        return [
            ToolDependency(
                tool_name="revenium_api",
                dependency_type=DependencyType.REQUIRES,
                description="Revenium Platform API for anomaly and alert operations",
                required_version="v1",
                conditional=False,
            ),
            ToolDependency(
                tool_name="alert_semantic_processor",
                dependency_type=DependencyType.ENHANCES,
                description="Natural language processing for alert creation",
                required_version=None,
                conditional=True,
            ),
        ]

    async def _get_resource_relationships(self) -> List[ResourceRelationship]:
        """Get resource relationships."""
        return [
            ResourceRelationship(
                resource_type="anomalies",
                relationship_type="generates",
                description="Anomalies generate alerts when conditions are met",
                cardinality="1:N",
                optional=False,
            ),
            ResourceRelationship(
                resource_type="products",
                relationship_type="monitors",
                description="Alerts can monitor specific products",
                cardinality="N:N",
                optional=True,
            ),
            ResourceRelationship(
                resource_type="sources",
                relationship_type="tracks",
                description="Alerts can track metrics from specific sources",
                cardinality="N:N",
                optional=True,
            ),
        ]

    async def _get_usage_patterns(self) -> List[UsagePattern]:
        """Get usage patterns."""
        return [
            UsagePattern(
                pattern_name="Cost Monitoring Setup",
                description="Set up comprehensive cost monitoring alerts",
                frequency=0.2,  # Setup once, so low frequency
                typical_sequence=[
                    "get_capabilities()",
                    "create_threshold_alert()  # Spike Detection - real-time monitoring",
                    "create_cumulative_usage_alert()  # Budget Threshold - period tracking",
                    "list()",
                ],
                common_parameters={"threshold": "float", "email": "str", "metric": "TOTAL_COST"},
                success_indicators=[
                    "Alerts created successfully",
                    "Notifications configured",
                    "Alerts enabled and active",
                ],
            ),
            UsagePattern(
                pattern_name="Alert Investigation",
                description="Investigate triggered alerts and analyze patterns",
                frequency=0.8,  # Daily usage, high frequency
                typical_sequence=["query()", "get(anomaly_id=...)", "list(resource_type='alerts')"],
                common_parameters={"query": "str", "resource_type": "alerts", "filters": "dict"},
                success_indicators=[
                    "Relevant alerts found",
                    "Patterns identified",
                    "Issues resolved",
                ],
            ),
        ]

    async def _get_agent_summary(self) -> str:
        """Get agent summary."""
        return """
Comprehensive AI anomaly detection and alert management for the Revenium platform. Create intelligent monitoring rules, investigate triggered alerts, and analyze patterns with advanced metrics and natural language querying.

**Key Features:**
• AI-powered anomaly detection with configurable thresholds
• Real-time alert monitoring and investigation
• Natural language alert querying and analysis
• Comprehensive metrics and analytics
• Integration with products, sources, and teams"""

    async def _get_quick_start_guide(self) -> List[str]:
        """Get quick start guide."""
        return [
            "**ALWAYS START HERE**: get_capabilities() - Understand alert types and required fields",
            "**See Examples**: get_examples(alert_type='budget_threshold'), get_examples(alert_type='threshold'), or get_examples(alert_type='relative_change')",
            "**Quick Creation**: create_cumulative_usage_alert() for budget tracking, create_threshold_alert() for spike detection, or create with alertType RELATIVE_CHANGE for trend detection",
            "**Investigation**: query(text='show alerts from last week') for natural language search",
        ]

    async def _get_common_use_cases(self) -> List[str]:
        """Get common use cases."""
        return [
            "Monthly budget tracking with Budget Threshold alerts",
            "Real-time cost spike detection with Spike Detection alerts",
            "Error rate monitoring for API reliability",
            "Token usage tracking for AI model consumption",
            "Performance monitoring with response time alerts",
        ]

    async def _get_troubleshooting_tips(self) -> List[str]:
        """Get troubleshooting tips."""
        return [
            "Always specify 'alertType' explicitly to avoid confusion between Spike Detection and Budget Threshold alerts",
            "Include notification email addresses - alerts without emails won't notify anyone",
            "Use get_capabilities() to see all available metrics before creating alerts",
            "For Budget Threshold alerts, specify the tracking period (daily, weekly, monthly, quarterly)",
            "Test alert configurations with validate() before creating them",
        ]

    async def _get_tool_tags(self) -> List[str]:
        """Get tool tags."""
        return ["analytics", "alerts", "monitoring", "anomalies", "ai"]

    def _detect_semantic_intent(self, arguments: Dict[str, Any]) -> str:
        """Detect semantic intent to help route between alerts (history) and anomalies (definitions)."""
        # Check if resource_type is explicitly specified
        resource_type = arguments.get("resource_type")
        if resource_type:
            return resource_type

        query = arguments.get("query", "").lower()
        action = arguments.get("action", "").lower()

        if query:
            words = set(re.findall(r"[a-z]+", query))
            if words & _UNAMBIGUOUS_HISTORY_WORDS:
                return "alerts"
            if words & _UNAMBIGUOUS_RULE_WORDS:
                return "anomalies"
            if words & _HISTORY_LEANING_WORDS or self.alert_manager.date_parser.match_date_range(query):
                return "alerts"
            if words & _RULE_LEANING_WORDS:
                return "anomalies"

        # Check action for semantic clues
        if action in ["create", "update", "delete", "enable", "disable"]:
            return "anomalies"  # These actions work on definitions

        # Default to anomalies for backward compatibility
        return "anomalies"

    @staticmethod
    def _without_routing_prose(arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Arguments minus the query that semantic routing read as a question, not a rule name."""
        return {key: value for key, value in arguments.items() if key != "query"}

    # ============================================================================
    # CORE BUSINESS LOGIC METHODS (from alert_tools.py)
    # ============================================================================

    async def _handle_list(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle list operations for both anomalies and alerts with semantic detection."""
        # Use semantic detection if resource_type not explicitly specified
        resource_type = arguments.get("resource_type")
        rule_arguments = arguments
        if not resource_type:
            resource_type = self._detect_semantic_intent(arguments)
            rule_arguments = self._without_routing_prose(arguments)
            logger.info(f"Semantic detection determined resource_type='{resource_type}'")

        logger.info(f"Alert Management: _handle_list called with resource_type='{resource_type}'")

        if resource_type == "anomalies":
            logger.info("Routing to anomaly operations for list")
            return await self._handle_anomaly_operations(client, "list", rule_arguments)
        elif resource_type == "alerts":
            logger.info("Routing to alert operations for list")
            # BACK-1270 (item #5): reject malformed page/size at the tool boundary
            # before the underlying client receives a non-int (Pydantic-leak guard).
            arguments = validate_pagination_params(arguments, action="list_alerts")
            try:
                # Extract and validate pagination parameters with performance guidance
                page = arguments.get("page", 0)
                size = arguments.get("size", 20)
                filters = alert_history_filters(arguments.get("filters"), action="list alerts")
                query = arguments.get("query")

                # Validate pagination with performance guidance
                validation_result = validate_pagination_with_performance(
                    page, size, "Alert Management"
                )

                logger.info(
                    f"Calling alert_manager.list_alerts with page={page}, size={size} (tier: {validation_result['performance_tier']})"
                )
                return await self.alert_manager.list_alerts(client, page, size, filters, query)
            except (ToolError, ReveniumAPIError):
                # Re-raise ToolError exceptions without modification
                # This preserves helpful error messages with specific suggestions
                raise
            except Exception as e:
                logger.error(f"Error in alert list operation: {e}")
                raise ToolError(
                    message="Failed to list alerts",
                    error_code=ErrorCodes.API_ERROR,
                    field="resource_type",
                    value=resource_type,
                    suggestions=[
                        "Check your API connection and credentials",
                        "Verify the resource_type parameter is correct",
                        'Use resource_type="alerts" for historical events',
                        'Use resource_type="anomalies" for alert definitions',
                        "Try again in a few moments",
                    ],
                    context={
                        "resource_type": resource_type,
                        "action": "list",
                        "original_error": str(e),
                    },
                )
        else:
            raise create_structured_validation_error(
                message=f"Invalid resource_type '{resource_type}'",
                field="resource_type",
                value=resource_type,
                suggestions=[
                    "Use 'anomalies' for alert definitions/rules",
                    "Use 'alerts' for historical events/incidents",
                    'For alert history/events: list(resource_type="alerts")',
                    'For alert rules/config: list(resource_type="anomalies")',
                ],
                examples={
                    "valid_resource_types": ["anomalies", "alerts"],
                    "alert_definitions": 'list(resource_type="anomalies")',
                    "alert_history": 'list(resource_type="alerts")',
                },
            )

    async def _handle_get(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle get operations for both anomalies and alerts."""
        resource_type = arguments.get("resource_type", "anomalies")

        if resource_type == "anomalies":
            return await self._handle_anomaly_operations(client, "get", arguments)
        elif resource_type == "alerts":
            return await self._handle_alert_operations(client, "get", arguments)
        else:
            raise create_structured_validation_error(
                message=f"Invalid resource_type '{resource_type}' for get operation",
                field="resource_type",
                value=resource_type,
                suggestions=[
                    "Use 'anomalies' to get alert definitions/rules",
                    "Use 'alerts' to get historical alert events",
                    "Check the resource_type parameter for typos",
                ],
                examples={
                    "valid_resource_types": ["anomalies", "alerts"],
                    "get_anomaly": 'get(resource_type="anomalies", anomaly_id="anom_123")',
                    "get_alert": 'get(resource_type="alerts", alert_id="alert_456")',
                },
            )

    async def _handle_create(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle create operations for anomalies."""
        resource_type = arguments.get("resource_type", "anomalies")
        dry_run = arguments.get("dry_run", False)

        if resource_type == "anomalies":
            # Handle dry_run mode for create operations
            if dry_run:
                return self._preview_create(client, "create", arguments)

            return await self._handle_anomaly_operations(client, "create", arguments)
        else:
            raise ToolError(
                message=f"Cannot create '{resource_type}' directly",
                error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                field="resource_type",
                value=resource_type,
                suggestions=[
                    "Use resource_type='anomalies' to create alert definitions",
                    "Alerts are generated automatically when anomaly conditions are met",
                    "Create Spike Detection rules using create_threshold_alert() or Budget Threshold rules using create_cumulative_usage_alert()",
                    "Use get_examples() to see alert creation examples",
                ],
                examples={
                    "create_monitoring": 'create(resource_type="anomalies", anomaly_data={...})',
                    "threshold": 'create_threshold_alert(name="Error Spike", threshold=5, period_minutes=15)  # Spike Detection',
                    "budget_threshold": 'create_cumulative_usage_alert(name="Budget Alert", threshold=1000, period="monthly")  # Budget Threshold',
                },
            )

    async def _handle_update(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle update operations for anomalies."""
        resource_type = arguments.get("resource_type", "anomalies")
        dry_run = arguments.get("dry_run", False)

        if resource_type == "anomalies":
            # Handle dry_run mode for update operations
            if dry_run:
                # The same arguments and the same checks as the live update, minus the write.
                anomaly_id, update_data = self._update_request(arguments)
                preview: List[Union[TextContent, ImageContent, EmbeddedResource]] = (
                    await self.anomaly_manager.preview_update(client, anomaly_id, update_data)
                )
                return preview

            return await self._handle_anomaly_operations(client, "update", arguments)
        else:
            raise ToolError(
                message=f"Cannot update '{resource_type}' - alerts are read-only",
                error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                field="resource_type",
                value=resource_type,
                suggestions=[
                    "Use resource_type='anomalies' to update alert definitions",
                    "Alerts are read-only historical events",
                    "To modify monitoring rules, update the corresponding anomaly",
                    'Use get(resource_type="alerts") to view alert history only',
                ],
                examples={
                    "update_monitoring": 'update(resource_type="anomalies", anomaly_id="anom_123", anomaly_data={...})',
                    "view_alerts": 'get(resource_type="alerts", alert_id="alert_456")',
                },
            )

    async def _handle_delete(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle delete operations for anomalies."""
        resource_type = arguments.get("resource_type", "anomalies")

        if resource_type == "anomalies":
            return await self._handle_anomaly_operations(client, "delete", arguments)
        else:
            raise ToolError(
                message=f"Cannot delete '{resource_type}' - alerts are historical records",
                error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                field="resource_type",
                value=resource_type,
                suggestions=[
                    "Use resource_type='anomalies' to delete alert definitions",
                    "Alerts are historical events and cannot be deleted",
                    "To stop monitoring, delete the corresponding anomaly",
                    "Use disable() to temporarily stop alert generation",
                ],
                examples={
                    "delete_monitoring": 'delete(resource_type="anomalies", anomaly_id="anom_123")',
                    "disable_monitoring": 'disable(anomaly_id="anom_123")',
                },
            )

    async def _handle_clear_all(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle clear all operations for anomalies."""
        resource_type = arguments.get("resource_type", "anomalies")

        if resource_type == "anomalies":
            return await self._handle_anomaly_operations(client, "clear_all", arguments)
        else:
            raise ToolError(
                message=f"Cannot clear '{resource_type}' - alerts are historical records",
                error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                field="resource_type",
                value=resource_type,
                suggestions=[
                    "Use resource_type='anomalies' to clear alert definitions",
                    "Alerts are historical events and cannot be cleared",
                    "To remove all monitoring, use clear_all with resource_type='anomalies'",
                    "Use disable_all() to stop all alert generation temporarily",
                ],
                examples={
                    "clear_monitoring": 'clear_all(resource_type="anomalies")',
                    "disable_all_monitoring": "disable_all()",
                },
            )

    async def _handle_query(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle query operations for alerts."""
        resource_type = arguments.get("resource_type", "alerts")

        if resource_type == "alerts":
            return await self._handle_alert_operations(client, "query", arguments)
        elif resource_type == "anomalies":
            return await self._handle_anomaly_operations(client, "query", arguments)
        else:
            raise create_structured_validation_error(
                message=f"Invalid resource_type '{resource_type}' for query operation",
                field="resource_type",
                value=resource_type,
                suggestions=[
                    "Use 'alerts' to query historical alert events",
                    "Use 'anomalies' to query alert definitions/rules",
                    "Check the resource_type parameter for typos",
                ],
                examples={
                    "valid_resource_types": ["anomalies", "alerts"],
                    "query_alerts": 'query(resource_type="alerts", query="show high cost alerts")',
                    "query_anomalies": 'query(resource_type="anomalies", query="budget")',
                },
            )

    async def _handle_validate(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Check an alert the way create would, without creating it."""
        return self._preview_create(client, "validate", arguments)

    def _preview_create(
        self, client: ReveniumClient, action: str, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Answer what a live create would do with these arguments, without creating anything.

        Shared by validate and create's dry run. It uses the same assembly the live
        create uses (flat-field merge, aliases, operator default) and the same checks,
        conversion and banned-period guard (AnomalyManager.prepare_create), so it cannot
        approve a payload the live create refuses. A refusal is raised with the live
        create's text, so it carries the failure flag exactly as the live create's does.
        """
        anomaly_data = self._assemble_anomaly_data(arguments)
        if not anomaly_data:
            error = create_structured_missing_parameter_error(
                parameter_name="anomaly_data",
                action=action,
                examples={
                    "usage": f'{action}(anomaly_data={{"name": "Validation Test", "metricType": "TOTAL_COST", "threshold": 100, "alertType": "THRESHOLD"}})',
                    "required_fields": ["name", "metricType", "threshold", "alertType"],
                },
            )
            raise_structured_error(error)

        try:
            api_data = self.anomaly_manager.prepare_create(anomaly_data, client.team_id)
        except ValidationError as exc:
            raise_refusal(exc.format_user_message(), error_code=exc.error_code)
        message = (
            "**Validation passed**: create would accept this alert"
            if action == "validate"
            else "**Dry Run Successful**: Anomaly data is valid and ready for creation"
        )
        validation_result = {
            "dry_run": True,
            "operation": "create_anomaly",
            "valid": True,
            "message": message,
            "would_create": {
                "name": api_data.get("name", "Unnamed Alert"),
                "type": api_data.get("alertType", "THRESHOLD"),
                "metric": api_data.get("metricType", "TOTAL_COST"),
                "threshold": api_data.get("threshold", 0),
                "periodDuration": api_data.get("periodDuration"),
            },
        }
        return [
            TextContent(
                type="text",
                text=f"**DRY RUN MODE**\n\n{json.dumps(validation_result, indent=2)}",
            )
        ]

    # ============================================================================
    # ANOMALY OPERATIONS (from alert_tools.py)
    # ============================================================================

    def _assemble_anomaly_data(self, arguments: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Assemble the effective anomaly payload from nested + flat arguments.

        Single assembly source for the live create path AND dry-run, so the
        preview always sees exactly what a live create would send. A flat field the
        platform's alert does not have is refused here; the period floor and the other
        create checks run after it, in AnomalyManager.prepare_create.
        """
        refuse_unsupported_alert_fields(arguments, "created")
        arguments = with_percent_settings_read(arguments)
        anomaly_data = arguments.get("anomaly_data")
        if isinstance(anomaly_data, dict):
            anomaly_data = with_percent_settings_read(anomaly_data, "anomaly_data.")
            _refuse_a_contradicted_percent_setting(arguments, anomaly_data)
        # The MCP signature and the get_examples payloads document these
        # alert fields as flat top-level kwargs, so callers routinely pass
        # them that way — fold every one of them into anomaly_data so the
        # documented payload shape actually creates an alert (previously
        # only periodDuration/triggerAfterPersistsDuration were folded and
        # the rest were silently dropped, so a documented flat payload
        # failed with "Anomaly name is required").
        # Nested values win over flat kwargs (explicit > implicit), except the
        # recipients and Slack channels, which are the union of both.
        #
        # Use `is not None` (not truthiness) so falsy-but-meaningful
        # values like "" are forwarded to the backend rather than
        # silently dropped at the MCP layer — let the API surface the
        # error instead of pretending the caller never sent the field.
        # isPercentage is the exception to both: a flat value that disagrees
        # with the nested one is refused, and a blank one counts as not given.
        flat_fields = (
            "name",
            "alertType",
            "metricType",
            "threshold",
            "isPercentage",
            "enabled",
            "description",
            "period",
            "periodDuration",
            "triggerAfterPersistsDuration",
            "notificationAddresses",
            "slackConfigurations",
            "filters",
        )
        merged = {
            field: arguments[field]
            for field in flat_fields
            if arguments.get(field) is not None
        }
        # Aliases the signature also exposes: `metric` for metricType, and
        # the flat `email` the examples use for notificationAddresses.
        if arguments.get("metric") is not None:
            merged.setdefault("metricType", arguments["metric"])
        if arguments.get("email") is not None:
            merged.setdefault("notificationAddresses", [arguments["email"]])
        if merged:
            if isinstance(anomaly_data, dict):
                for field, flat_value in merged.items():
                    anomaly_data.setdefault(field, flat_value)
            elif anomaly_data is None:
                anomaly_data = merged
        # operatorType is nested-only in the signature, yet the direct API
        # format requires it. Threshold-style alerts always mean "fires
        # above the threshold" — the same GREATER_THAN the
        # create_threshold_alert convenience hardcodes — so default it.
        # RELATIVE_CHANGE keeps requiring an explicit operator
        # (INCREASES_BY / DECREASES_BY is a semantic choice).
        if (
            isinstance(anomaly_data, dict)
            and "operatorType" not in anomaly_data
            and anomaly_data.get("alertType") in ("THRESHOLD", "CUMULATIVE_USAGE")
        ):
            anomaly_data["operatorType"] = "GREATER_THAN"
        if isinstance(anomaly_data, dict):
            refuse_sub_fifteen_minute_period(
                anomaly_data.get("alertType"), anomaly_data.get("periodDuration")
            )
        if isinstance(anomaly_data, dict) and anomaly_data:
            self._settle_notification_targets(anomaly_data, arguments)
        return anomaly_data

    def _settle_notification_targets(
        self, anomaly_data: Dict[str, Any], arguments: Dict[str, Any]
    ) -> None:
        """Write who a generic create notifies into ``anomaly_data``.

        Every recipient and Slack channel named, flat or nested, is kept once. A
        Slack-only alert is sent as given; with neither, the default email is used,
        or the create is refused when none is known. The default Slack channel is
        never added: a generic create sets every field itself.
        """
        recipients = union_named_recipients(
            [
                ("email", arguments.get("email")),
                ("notificationAddresses", arguments.get("notificationAddresses")),
                *((field, anomaly_data.pop(field, None)) for field in RECIPIENT_FIELDS),
            ]
        )
        slack_configurations = union_slack_configurations(
            [
                ("slack_config_id", arguments.get("slack_config_id")),
                ("slackConfigurations", arguments.get("slackConfigurations")),
                *(
                    (field, anomaly_data.pop(field, None))
                    for field in ("slackConfigurations", "slackConfigId", "slack_configurations")
                ),
            ]
        )
        if not recipients and not slack_configurations:
            with _refusing_without_an_email():
                recipients = [self._resolve_notification_email()]
        anomaly_data["notificationAddresses"] = recipients
        anomaly_data["slackConfigurations"] = slack_configurations

    def _update_request(self, arguments: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """The alert id and update data an update call carries, refused the way the update refuses.

        Shared by the live update and its dry run, so both read the same arguments.
        """
        anomaly_id = arguments.get("anomaly_id")
        anomaly_data = arguments.get("anomaly_data")

        if not anomaly_id:
            error = create_structured_missing_parameter_error(
                parameter_name="anomaly_id",
                action="update",
                examples={
                    "usage": 'update(anomaly_id="alert_123", anomaly_data={...})',
                    "valid_format": "Anomaly ID should be a string identifier",
                    "example_ids": ["alert_123", "threshold_alert", "usage_monitor"],
                },
            )
            raise_structured_error(error)

        refuse_unhonoured_arguments("update", arguments)

        # Support both direct parameters AND anomaly_data for improved UX
        # Direct parameters take precedence over anomaly_data if both provided
        updatable_fields = list(FLAT_UPDATE_FIELDS)

        # Build update data from direct parameters
        direct_params = {}
        for field in updatable_fields:
            if field in arguments:
                direct_params[field] = arguments[field]

        direct_params = with_percent_settings_read(direct_params)

        # Merge anomaly_data with direct parameters (direct params win)
        if anomaly_data:
            if not isinstance(anomaly_data, dict):
                error = create_structured_missing_parameter_error(
                    parameter_name="anomaly_data",
                    action="update",
                    examples={
                        "usage": 'update(anomaly_id="alert_123", anomaly_data={"threshold": 200})',
                        "error": "anomaly_data must be a dictionary/object",
                        "received_type": str(type(anomaly_data).__name__),
                    },
                )
                raise_structured_error(error)
            anomaly_data = with_percent_settings_read(anomaly_data, "anomaly_data.")
            if "isPercentage" in direct_params:
                anomaly_data = {
                    key: value for key, value in anomaly_data.items() if key != "is_percentage"
                }
            # Start with anomaly_data, then override with direct params
            final_update_data = {**anomaly_data, **direct_params}
        elif direct_params:
            # Only direct parameters provided
            final_update_data = direct_params
        else:
            # Neither anomaly_data nor direct parameters provided
            error = create_structured_missing_parameter_error(
                parameter_name="update_data",
                action="update",
                examples={
                    "direct_params": 'update(anomaly_id="alert_123", name="New Name", threshold=200)',
                    "anomaly_data": 'update(anomaly_id="alert_123", anomaly_data={"threshold": 200})',
                    "hybrid": 'update(anomaly_id="alert_123", anomaly_data={"name": "Base"}, threshold=300)',
                    "updatable_fields": updatable_fields,
                    "slack_config_example": {"slackConfigurations": ["5jpABv"]},
                    "email_example": 'update(anomaly_id="alert_123", email="user@example.com")',
                    "combined_example": {
                        "threshold": 200,
                        "enabled": True,
                        "slackConfigurations": ["5jpABv"],
                    },
                    "note": "Supports direct params, anomaly_data object, or both (direct params take precedence)",
                },
            )
            raise_structured_error(error)
        return anomaly_id, final_update_data

    async def _handle_anomaly_operations(
        self, client: ReveniumClient, action: str, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle anomaly-related operations."""
        if action == "list":
            # BACK-1270 (item #5): reject malformed page/size at the tool boundary
            # before the underlying client receives a non-int (Pydantic-leak guard).
            arguments = validate_pagination_params(arguments, action="list_anomalies")
            page = arguments.get("page", 0)
            size = arguments.get("size", 20)
            filters = self._rule_search_filters(arguments, action="list anomalies")

            # Validate pagination with performance guidance
            validate_pagination_with_performance(page, size, "Alert Management")

            return await self.anomaly_manager.list_anomalies(client, page, size, filters)

        elif action == "get":
            anomaly_id = arguments.get("anomaly_id")
            if not anomaly_id:
                error = create_structured_missing_parameter_error(
                    parameter_name="anomaly_id",
                    action="get",
                    examples={
                        "usage": 'get(anomaly_id="alert_123")',
                        "valid_format": "Anomaly ID should be a string identifier",
                        "example_ids": ["alert_123", "threshold_alert", "usage_monitor"],
                    },
                )
                raise_structured_error(error)
            return await self.anomaly_manager.get_anomaly(client, anomaly_id)

        elif action == "create":
            anomaly_data = self._assemble_anomaly_data(arguments)
            if not anomaly_data:
                error = create_structured_missing_parameter_error(
                    parameter_name="anomaly_data",
                    action="create",
                    examples={
                        "convenience_methods": {
                            "real_time_monitoring": 'create_threshold_alert(name="Cost Spike", threshold=100, period_minutes=15)',
                            "budget_tracking": 'create_cumulative_usage_alert(name="Monthly Budget", threshold=1000, period="monthly")',
                            "note": "Convenience methods are easier and handle all required fields automatically!",
                        },
                        "advanced_usage": 'create(anomaly_data={"name": "High Usage Alert", "metricType": "TOTAL_COST", "threshold": 100, "alertType": "THRESHOLD", "operatorType": "GREATER_THAN"})',
                        "required_fields": [
                            "name",
                            "metricType",
                            "threshold",
                            "alertType",
                            "operatorType",
                        ],
                        "example_data": {
                            "name": "Cost Alert",
                            "metricType": "TOTAL_COST",
                            "threshold": 100,
                            "alertType": "THRESHOLD",
                            "operatorType": "GREATER_THAN",
                        },
                    },
                )
                # BACK-2937: raise so the envelope carries the error flag.
                raise_structured_error(error)
            return await self.anomaly_manager.create_anomaly(client, anomaly_data)

        elif action == "update":
            anomaly_id, update_data = self._update_request(arguments)
            return await self.anomaly_manager.update_anomaly(client, anomaly_id, update_data)

        elif action == "delete":
            anomaly_id = arguments.get("anomaly_id")
            if not anomaly_id:
                error = create_structured_missing_parameter_error(
                    parameter_name="anomaly_id",
                    action="delete",
                    examples={
                        "usage": 'delete(anomaly_id="alert_123")',
                        "valid_format": "Anomaly ID should be a string identifier",
                        "example_ids": ["alert_123", "threshold_alert", "usage_monitor"],
                        "warning": "This action permanently removes the alert",
                    },
                )
                raise_structured_error(error)
            return await self.anomaly_manager.delete_anomaly(
                client, anomaly_id, change_reason=arguments.get(CHANGE_REASON_ARGUMENT)
            )

        elif action == "clear_all":
            return await self.anomaly_manager.clear_all_anomalies(
                client, change_reason=arguments.get(CHANGE_REASON_ARGUMENT)
            )

        elif action == "query":
            arguments = validate_pagination_params(arguments, action="query_anomalies")
            return await self.anomaly_manager.list_anomalies(
                client,
                arguments.get("page", 0),
                arguments.get("size", 20),
                self._rule_search_filters(arguments, action="query anomalies"),
            )

        else:
            error = ToolError(
                message=f"Unknown anomaly action '{action}' is not supported",
                error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                field="action",
                value=action,
                suggestions=[
                    "Use get_capabilities() to see all available anomaly actions",
                    "Check the action name for typos",
                    "Use get_examples() to see working examples",
                    "For alert creation, use 'create' with proper anomaly_data",
                ],
                examples={
                    "basic_actions": ["list", "get", "create", "update", "delete"],
                    "monitoring_actions": ["query", "validate"],
                    "management_actions": ["clear_all"],
                    "example_usage": {
                        "create_alert": 'create(anomaly_data={"name": "Cost Alert", "metricType": "TOTAL_COST", "threshold": 100})',
                        "list_alerts": "list(page=0, size=10)",
                    },
                },
            )
            raise_structured_error(error)

    @staticmethod
    def _rule_search_filters(arguments: Dict[str, Any], action: str) -> Dict[str, Any]:
        """Filters a rule list or query sends, its top-level query as the platform's name search."""
        refuse_ignored_filter(
            arguments.get("filters"),
            "type",
            listing="Alert rules",
            instead=_RULE_TYPE_FILTER_ALTERNATIVE,
        )
        raw_filters = arguments.get("filters")
        filters = upper_cased_rule_metric(
            raw_filters, creator_checked_filters(raw_filters, _ANOMALY_FILTER_MAP, action=action)
        )
        query = arguments.get("query")
        if not query:
            return filters
        named = filters.get("query")
        if named is not None and named != query:
            raise_refusal(
                f"query {query!r} and filters.query {named!r} name two different searches; "
                "a rule query searches alert rule names once, so send one of them",
                field="query",
                value=query,
            )
        return {**filters, "query": query}

    # ============================================================================
    # ALERT OPERATIONS (from alert_tools.py)
    # ============================================================================

    async def _handle_alert_operations(
        self, client: ReveniumClient, action: str, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle alert-related operations."""
        if action == "get":
            alert_id = arguments.get("alert_id")
            if not alert_id:
                error = create_structured_missing_parameter_error(
                    parameter_name="alert_id",
                    action="get",
                    examples={
                        "usage": 'get(alert_id="alert_123")',
                        "valid_format": "Alert ID should be a string identifier",
                        "example_ids": ["alert_123", "cost_alert", "usage_alert"],
                        "note": "Alerts are read-only - use anomalies for creating new alerts",
                    },
                )
                raise_structured_error(error)
            return await self.alert_manager.get_alert(client, alert_id)

        elif action == "query":
            arguments = validate_pagination_params(arguments, action="query_alerts")
            query = arguments.get("query")
            filters = alert_history_filters(arguments.get("filters"), action="query alerts")
            # Use list with query parameter for natural language search
            return await self.alert_manager.list_alerts(
                client, arguments.get("page", 0), arguments.get("size", 20), filters, query
            )

        else:
            error = ToolError(
                message=f"Unknown alert action '{action}' is not supported",
                error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                field="action",
                value=action,
                suggestions=[
                    "Alerts are read-only - use anomaly actions for creating new alerts",
                    "Use get_capabilities() to see all available alert actions",
                    "Check the action name for typos",
                    "For creating alerts, use anomaly management instead",
                ],
                examples={
                    "alert_actions": ["get", "query"],
                    "anomaly_actions": ["create", "update", "delete"],
                    "example_usage": {
                        "list_alerts": "list() to see existing alerts",
                        "get_alert": 'get(alert_id="alert_123")',
                        "create_new": "Use anomaly create() to create new alerts",
                    },
                    "note": "Alerts are read-only. To create monitoring, use anomalies.",
                },
            )
            raise_structured_error(error)

    # ============================================================================
    # ENHANCED CREATION METHODS (from enhanced_alert_tools.py)
    # ============================================================================

    async def _handle_get_capabilities(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Enhanced capabilities with clear alert type guidance and semantic distinction."""
        # Get UCM capabilities if available for API-verified data
        ucm_capabilities = None
        if self.ucm_helper:
            try:
                ucm_capabilities = await self.ucm_helper.ucm.get_capabilities("alerts")
                log_ucm_status("Alert Management", True, True)
            except ToolError:
                # Re-raise ToolError exceptions without modification
                # This preserves helpful error messages with specific suggestions
                raise
            except Exception as e:
                log_ucm_status("Alert Management", True, False)
                logger.warning(f"Failed to get UCM alert capabilities, using static data: {e}")
        else:
            log_ucm_status("Alert Management", False)

        # Build enhanced capabilities with UCM data. BACK-3170: this tool's
        # advertised MCP schema lists only action, the paging parameters and a
        # params object, so the per-action names have to be documented here.
        return [
            TextContent(
                type="text", text=await self._build_enhanced_capabilities_text(ucm_capabilities)
            ),
            *await self.parameter_reference_block(),
            TextContent(
                type="text", text=f"## Not alert fields\n\n{unsupported_alert_fields_note()}"
            ),
        ]

    async def _build_enhanced_capabilities_text(
        self, ucm_capabilities: Optional[Dict[str, Any]]
    ) -> str:
        """Build enhanced capabilities text combining semantic guidance with UCM data."""
        text = f"""# **Alert Management Capabilities**

**Important Distinction**
### **ANOMALIES** (Alert Definitions/Rules)
- **What**: Configuration rules that define when to trigger alerts
- **Use**: `resource_type="anomalies"` or `list()` (default)
- **Actions**: create, update, delete, enable, disable
- **Think**: "Alert rules", "monitoring configuration", "alert definitions"

### **ALERTS** (Historical Events)
- **What**: Historical records of when anomalies actually fired
- **Use**: `resource_type="alerts"`
- **Actions**: list, get, query (read-only)
- **Think**: "Alert history", "fired alerts", "triggered events", "alert incidents"

**Common Use Cases"**                    **Recommended Actions:**
• "Show me alerts"                       → `list(resource_type="alerts")` (history)
• "List alert rules"                     → `list(resource_type="anomalies")` (definitions)
• "Alert history"                        → `list(resource_type="alerts")` (history)
• "Triggered alerts"                     → `list(resource_type="alerts")` (history)
• "Alert definitions"                    → `list(resource_type="anomalies")` (definitions)
• "Configure alerts"                     → `create_*_alert()` (definitions)
• "Recent alerts"                        → `list(resource_type="alerts")` (history)
• "Alert incidents"                      → `list(resource_type="alerts")` (history)

## **Quick Start Commands**

### **View Historical Fired Alerts**
```bash
list(resource_type="alerts")                    # Recent alert events
list(resource_type="alerts", filters={{"start": "2026-10-01", "end": "2026-10-15"}})
query(resource_type="alerts", query="last week") # Natural language search
{ALERT_HISTORY_BY_NAME_EXAMPLE}  # Firings for one person or group
get(resource_type="alerts", alert_id="evt_123")  # Specific alert event
```
{ALERT_HISTORY_DATE_FORMS}
{ALERT_NAME_SEARCH_NOTE}
A change firing also shows the previous period's value, the measured window and the signed change.

### **Manage Alert Definitions/Rules**
```bash
list(resource_type="anomalies")                 # Alert rules/definitions
{ALERT_RULES_BY_CREATOR_EXAMPLE}  # Only the rules one person created
create_cumulative_usage_alert(...)              # Budget tracking rule
create_threshold_alert(...)                     # Real-time monitoring rule
reset_budget(anomaly_id="anom_123")             # Restart a budget alert's current-period accumulation (id from list(resource_type="anomalies"))
get_budget_portfolio()                          # Budget-progress snapshot for every CUMULATIVE_USAGE alert on your team
get_budget_progress(anomaly_id="anom_123")      # Current period spend vs. threshold for one budget alert (or anomaly_ids=[...] for several)
get_budget_progress(anomaly_id="anom_123", group_size=25, group_search="eng")  # One page of a per-group budget's groups, with totals over every group
search_provider_api_keys(query="prod")          # Find a provider API key's id for an API_KEY filter (ids and masked hints only)
```
A rule list or query takes filters with {RULE_LIST_FILTERS_NOTE}

### **Read Who Changed an Alert Rule**
{ALERT_HISTORY_EXAMPLES}
{TEAM_CHANGE_LOG_POINTER}.

## **Alert Type Decision Tree**

### **Need Budget/Quota Tracking?** → Budget Threshold
- Monthly spending limits: `create_cumulative_usage_alert(...)`
- Weekly token quotas: `create_cumulative_usage_alert(...)`
- Daily API call limits: `create_cumulative_usage_alert(...)`

### **Need Real-time Monitoring?** → Spike Detection
- Cost spike alerts: `create_threshold_alert(...)`
- Error rate monitoring: `create_threshold_alert(...)`
- Performance alerts: `create_threshold_alert(...)`

### **Need Trend/Change Detection?** → Relative Change
- Cost increase alerts: `create` with `alertType: RELATIVE_CHANGE`, `operatorType: PERCENT_INCREASE` (percent) or `INCREASES_BY` (amount, such as dollars)
- Cost decrease alerts: `create` with `alertType: RELATIVE_CHANGE`, `operatorType: PERCENT_DECREASE` (percent) or `DECREASES_BY` (amount, such as dollars)
- Change monitoring over daily, weekly, or monthly periods"""

        # Get metrics using single source of truth with UCM integration
        try:
            metrics_capabilities = await get_alert_metrics_capabilities(self.ucm_helper)
            text += "\n\n## **Available Metrics**\n"

            # Display categorized metrics if available
            if "cost_metrics" in metrics_capabilities:
                for category, metric_list in metrics_capabilities.items():
                    if category != "all" and metric_list:  # Skip 'all' category and empty lists
                        category_name = category.replace("_", " ").title()
                        text += f"\n### {category_name}\n"
                        for metric in metric_list:
                            text += f"- **{metric}**\n"
            else:
                # Fallback to flat list if categorization not available
                all_metrics = metrics_capabilities.get("all", advertised_metric_types())
                for metric in all_metrics:
                    text += f"- **{metric}**\n"

        except Exception as e:
            logger.warning(f"Failed to get metrics capabilities, using MetricType fallback: {e}")
            # Final fallback to MetricType enum
            text += "\n\n## **Available Metrics**\n"
            for name in advertised_metric_types():
                text += f"- **{name}**\n"

        # QUALITY_RATE reads like any other metric in the list above and behaves like
        # nothing else in it: the platform evaluates it from job outcome facts. Without
        # this section an agent composes the obvious call and gets either a refusal it
        # cannot interpret or an alert that stores fine and never fires (BACK-3103).
        text += f"\n\n### **{QUALITY_RATE} — read this before using it**\n"
        text += f"\n{QUALITY_RATE_SUMMARY}\n\n"
        for prerequisite in QUALITY_RATE_PREREQUISITES:
            text += f"- {prerequisite}\n"
        text += (
            "\n```bash\n"
            'create(anomaly_data={"name": "Code review quality floor", '
            '"alertType": "THRESHOLD", "metricType": "QUALITY_RATE", '
            '"operatorType": "LESS_THAN", "threshold": 95, "minSampleCount": 30, '
            '"filters": [{"dimension": "TASK_TYPE", "operator": "IS", '
            '"value": "code-review"}]})\n'
            "```\n"
        )

        tool_guidance = tool_metric_guidance()
        tool_rules_pointer = ""
        if tool_guidance:
            text += "\n\n### **TOOL_COST and TOOL_CALL_COUNT — tool metrics**\n"
            text += f"\n{tool_guidance.note}\n\n```bash\n{tool_guidance.example}\n```\n"
            tool_rules_pointer = (
                " The rules of a tool rule are under TOOL_COST and TOOL_CALL_COUNT above."
            )

        # Available Operators — the platform narrows operators per alert type, so
        # render them per type rather than as one flat list an agent has to guess
        # from. Prefer UCM's per-type map, then its flat list, then the
        # platform-mirroring constants; the constants are the fallback (not the
        # OperatorType enum, whose members are not platform operatorType values).
        ucm_by_type = (
            dict(ucm_capabilities.get("operators_by_alert_type") or {})
            if ucm_capabilities
            else {}
        )
        ucm_flat = list(ucm_capabilities.get("operators") or []) if ucm_capabilities else []
        text += "\n\n## **Available Operators**\n"
        for alert_type, defaults in OPERATORS_BY_ALERT_TYPE.items():
            # A refused operator never becomes a bullet, whatever UCM sent: UCM
            # discovery can be fed by a platform build that still publishes the
            # declared enum, and this section is what an agent copies from.
            operators = [
                op for op in (ucm_by_type.get(alert_type) or []) if not is_rejected_operator(op)
            ]
            if not operators:
                # Keep the per-type narrowing even when UCM only sent a flat list.
                operators = [op for op in ucm_flat if op in defaults] or list(defaults)
            text += f"\n### **{alert_type}**\n"
            for operator in operators:
                text += f"- **{operator}**\n"
        text += (
            f"\n**Not accepted on create, update, enable, disable or toggle_status**: "
            f"{', '.join(REJECTED_OPERATORS)}. {REJECTED_OPERATOR_GUIDANCE} "
            "Alerts already stored with either operator keep listing and rendering "
            "normally; change the operator with update before you switch one on or "
            "off.\n"
        )

        text += "\n\n## **Available Windows** (periodDuration)\n"
        for alert_type, periods_by_data_source in periods_by_alert_type_and_data_source().items():
            for data_source, periods in periods_by_data_source.items():
                text += f"- **{alert_type}**, dataSource {data_source}: {', '.join(periods)}\n"
        text += (
            "\nWith periodDuration, a new alert that leaves dataSource out takes the SDK windows.\n"
        )

        # Filter operators are a separate vocabulary from the operatorType values
        # above: they compare a dimension against a value, not a metric against a
        # threshold. Rendered here because this section is what an agent copies.
        text += "\n\n## **Filter Operators** (anomaly_data.filters)\n"
        for operator in FILTER_OPERATORS:
            text += f"- **{operator}**\n"
        text += (
            f"\n{FILTER_IN_OPERATOR_NOTE}\n\n"
            "```json\n"
            '{"dimension": "MODEL", "operator": "IN", '
            '"values": ["gpt-4", "claude-sonnet-4-5"]}\n'
            "```\n"
            "\n**API_KEY filters**: find the key's id with "
            "`search_provider_api_keys(query=...)`. "
            f"{API_KEY_FILTER_GUIDANCE}\n\n"
            f"```bash\n{API_KEY_FILTER_EXAMPLE}\n```\n"
            f"\n**DEPARTMENT filters**: {DEPARTMENT_FILTER_GUIDANCE}\n\n"
            f"```bash\n{DEPARTMENT_FILTER_EXAMPLE}\n{DEPARTMENT_PER_PERSON_EXAMPLE}\n```\n"
            f"\n**MODEL_MAKER filters**: {MODEL_MAKER_FILTER_NOTE}\n"
            f"\n**TOOL filters and groupings**: {tool_dimension_note()}{tool_rules_pointer}\n"
        )

        # Alert Types — same fallback chain. Each enum value carries a short
        # description so the rendered section is informative even when UCM
        # is unavailable.
        alert_types = list(ucm_capabilities.get("alert_types") or []) if ucm_capabilities else []
        if not alert_types:
            alert_types = [t.value for t in AlertType]
        text += "\n\n## **Alert Types**\n"
        for alert_type in alert_types:
            description = _ALERT_TYPE_DESCRIPTIONS.get(alert_type)
            if description:
                text += f"- **{alert_type}** — {description}\n"
            else:
                text += f"- **{alert_type}**\n"

        text += """

## **Persistence-Based Alerting**

The `triggerAfterPersistsDuration` parameter enables sophisticated alert behavior by requiring the alert condition to persist for a specified duration before triggering. This prevents false alarms from temporary spikes.

### **How It Works**
- **periodDuration**: How frequently the alert condition is evaluated (e.g., every 15 minutes)
- **triggerAfterPersistsDuration**: How long the condition must persist before triggering (e.g., 15 minutes)
- **Example**: With `periodDuration="FIFTEEN_MINUTES"` and `triggerAfterPersistsDuration="THIRTY_MINUTES"`, the alert checks every 15 minutes and only triggers if the threshold is exceeded for 2 consecutive checks

### **Use Cases**
- **Sustained Cost Spikes**: Only alert if costs remain high for 30 minutes
- **Persistent Error Rates**: Only alert if error rate stays elevated for 15 minutes
- **Long-term Budget Overruns**: Only alert if monthly budget exceeded for 3 consecutive days"""

        # Add UCM-enhanced trigger duration values if available
        if ucm_capabilities and "trigger_durations" in ucm_capabilities:
            text += "\n\n### **Valid Duration Values**\n"
            trigger_durations = ucm_capabilities["trigger_durations"]

            # Group durations by category if they're provided as a list
            if isinstance(trigger_durations, list):
                # Categorize durations
                short_term = [
                    d
                    for d in trigger_durations
                    if d in ["ONE_MINUTE", "FIVE_MINUTES", "FIFTEEN_MINUTES", "THIRTY_MINUTES"]
                ]
                medium_term = [
                    d
                    for d in trigger_durations
                    if d in ["ONE_HOUR", "TWELVE_HOURS", "TWENTY_FOUR_HOURS"]
                ]
                long_term = [d for d in trigger_durations if d in ["SEVEN_DAYS", "THIRTY_DAYS"]]
                periodic = [
                    d for d in trigger_durations if d in ["DAILY", "WEEKLY", "MONTHLY", "QUARTERLY"]
                ]

                if short_term:
                    text += f"- **Short Term**: {', '.join(short_term)}\n"
                if medium_term:
                    text += f"- **Medium Term**: {', '.join(medium_term)}\n"
                if long_term:
                    text += f"- **Long Term**: {', '.join(long_term)}\n"
                if periodic:
                    text += f"- **Periodic**: {', '.join(periodic)}\n"
            else:
                # Handle other formats
                for duration in trigger_durations:
                    text += f"- **{duration}**\n"
        else:
            # Fallback to UCM-validated static values from TriggerDuration enum
            text += """

### **Valid Duration Values**
- **Short Term**: ONE_MINUTE, FIVE_MINUTES, FIFTEEN_MINUTES, THIRTY_MINUTES
- **Medium Term**: ONE_HOUR, TWELVE_HOURS, TWENTY_FOUR_HOURS
- **Long Term**: SEVEN_DAYS, THIRTY_DAYS
- **Periodic**: DAILY, WEEKLY, MONTHLY, QUARTERLY"""

        text += """

**Pro Tip**: When in doubt, use `resource_type="alerts"` for history and `resource_type="anomalies"` for configuration!"""

        return text

    async def _handle_test_ucm_integration(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Test UCM integration status and capabilities."""
        if not self.ucm_helper:
            return [TextContent(type="text", text=_self_test_without_capability_service())]

        result_text = "**UCM Integration Test Results**\n\n"
        result_text += "**UCM Helper**: Available\n"

        # Test UCM capabilities call
        try:
            ucm_capabilities = await self.ucm_helper.get_capabilities("alerts")
            if ucm_capabilities:
                result_text += "**UCM Capabilities**: Successfully retrieved\n"
                result_text += (
                    f"**Alert Types**: {len(ucm_capabilities.get('alert_types', []))} types\n"
                )
                result_text += (
                    f"**Metrics**: {len(ucm_capabilities.get('metrics', {}))} categories\n"
                )
                result_text += (
                    f"**Operators**: {len(ucm_capabilities.get('operators', []))} operators\n"
                )

                # Show sample metrics
                metrics = ucm_capabilities.get("metrics", {})
                if metrics:
                    result_text += "\n**Sample UCM Metrics**:\n"
                    for category, metric_list in list(metrics.items())[
                        :2
                    ]:  # Show first 2 categories
                        result_text += f"- **{category}**: {', '.join(metric_list[:3])}{'...' if len(metric_list) > 3 else ''}\n"
            else:
                result_text += "**UCM Capabilities**: Retrieved but empty\n"
        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except Exception as e:
            result_text += f"**UCM Capabilities**: Failed to retrieve - {str(e)}\n"

        result_text += "\n**Diagnosis**:\n"
        result_text += "- UCM integration is working correctly\n"
        result_text += "- Enhanced metrics should be available in get_capabilities()\n"

        return [TextContent(type="text", text=result_text)]

    async def _handle_get_examples(
        self, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Get examples based on alert type."""
        try:
            alert_type = (arguments.get("alert_type") or "").lower()

            # Support both old and new terminology for backward compatibility
            if alert_type in ["cumulative_usage", "budget_threshold"]:
                return [
                    TextContent(
                        type="text",
                        text="""**Budget Threshold Alert Examples**

These alerts track usage over time periods and reset each period.
Perfect for budget tracking and quota management.

## **Monthly Budget Alerts**
```json
{
  "name": "Monthly Budget Alert",
  "alertType": "CUMULATIVE_USAGE",
  "metricType": "TOTAL_COST",
  "threshold": 5000,
  "periodDuration": "MONTHLY",
  "email": "finance@company.com"
}
```

## **Weekly Token Quota**
```json
{
  "name": "Weekly Token Limit",
  "alertType": "CUMULATIVE_USAGE",
  "metricType": "TOKEN_COUNT",
  "threshold": 1000000,
  "periodDuration": "WEEKLY",
  "email": "engineering@company.com"
}
```

## **Provider-Specific Budget Tracking** (With Metric Filtering)
```json
{
  "name": "OpenAI Monthly Budget",
  "alertType": "CUMULATIVE_USAGE",
  "metricType": "TOTAL_COST",
  "threshold": 2000,
  "periodDuration": "MONTHLY",
  "email": "ai-team@company.com",
  "filters": [
    {
      "dimension": "PROVIDER",
      "operator": "CONTAINS",
      "value": "openai"
    }
  ]
}
```

## **Model-Specific Budget Tracking** (With Metric Filtering)
```json
{
  "name": "GPT-4 Weekly Budget",
  "alertType": "CUMULATIVE_USAGE",
  "metricType": "TOTAL_COST",
  "threshold": 1500,
  "periodDuration": "WEEKLY",
  "email": "ai-team@company.com",
  "filters": [
    {
      "dimension": "MODEL",
      "operator": "CONTAINS",
      "value": "gpt-4"
    }
  ]
}
```

## **Customer-Specific Budget Tracking** (With Metric Filtering)
```json
{
  "name": "Enterprise Customer Monthly Budget",
  "alertType": "CUMULATIVE_USAGE",
  "metricType": "TOTAL_COST",
  "threshold": 10000,
  "periodDuration": "MONTHLY",
  "email": "account-management@company.com",
  "filters": [
    {
      "dimension": "ORGANIZATION",
      "operator": "CONTAINS",
      "value": "enterprise-client"
    }
  ]
}
```

## **Product-Specific Budget Tracking** (With Metric Filtering)
```json
{
  "name": "API Service Monthly Budget",
  "alertType": "CUMULATIVE_USAGE",
  "metricType": "TOTAL_COST",
  "threshold": 3000,
  "periodDuration": "MONTHLY",
  "email": "product-team@company.com",
  "filters": [
    {
      "dimension": "PRODUCT",
      "operator": "CONTAINS",
      "value": "api-service"
    }
  ]
}
```

## **⏱️ Persistent Budget Monitoring**
```json
{
  "name": "Sustained Budget Overrun Alert",
  "alertType": "CUMULATIVE_USAGE",
  "metricType": "TOTAL_COST",
  "threshold": 5000,
  "periodDuration": "MONTHLY",
  "triggerAfterPersistsDuration": "SEVEN_DAYS",
  "email": "finance@company.com"
}
```

## **Persistent Token Usage Monitoring**
```json
{
  "name": "Sustained Token Usage Alert",
  "alertType": "CUMULATIVE_USAGE",
  "metricType": "TOKEN_COUNT",
  "threshold": 100000,
  "periodDuration": "WEEKLY",
  "triggerAfterPersistsDuration": "DAILY",
  "email": "engineering@company.com"
}
```

## **Quick Creation**
```bash
# Basic budget alert (email optional: defaults to your own email when hosted; locally, the address saved with manage_system_setup update_email, then REVENIUM_DEFAULT_EMAIL)
create_cumulative_usage_alert(
  name="Monthly Budget",
  threshold=5000,
  period="monthly"
)

# With explicit email
create_cumulative_usage_alert(
  name="Monthly Budget",
  threshold=5000,
  period="monthly",
  email="admin@company.com"
)

# Provider-specific budget alert (using create action with filters)
create(
  resource_type="anomalies",
  anomaly_data={
    "name": "OpenAI Monthly Budget",
    "alertType": "CUMULATIVE_USAGE",
    "metricType": "TOTAL_COST",
    "threshold": 2000,
    "periodDuration": "MONTHLY",
    "filters": [{"dimension": "PROVIDER", "operator": "CONTAINS", "value": "openai"}]
  }
)
```

## **Budget Accumulation Reset**
```bash
# Restart the current period's accumulation for a tripped budget alert
# (the natural period boundary is unchanged; CUMULATIVE_USAGE alerts only).
# Use the anomaly definition id from list(resource_type="anomalies") —
# not a historical alert-event id from list(resource_type="alerts").
reset_budget(anomaly_id="anom_123")
```

## **Budget Progress (read-only)**
```bash
# Team snapshot — every CUMULATIVE_USAGE alert's current-period spend
# vs. its threshold, with pace-vs-linear status. Paginated.
get_budget_portfolio(page=0, size=20)

# For each budget split per group, also name the groups nearest the limit
# that are still under it, at most 10 and never more than group_limit.
get_budget_portfolio(page=0, group_limit=10)

# Page 0 plus, per budget period, spend and limit totals and at-risk and
# limit-reached counts over every budget you can read on the team, not only
# the page. A dollar covered by two budgets counts in both; budgets split per
# group are their own line, with no limit total. Refused on any other page.
get_budget_portfolio(page=0, period_totals=True)

# Progress for one budget alert (period spend, remaining, percent used,
# and ahead/behind-vs-linear).
get_budget_progress(anomaly_id="anom_123")

# Progress for a specific set of budget alerts in one call.
get_budget_progress(anomaly_ids=["anom_123", "anom_456"])

# One page of a per-group budget's groups (anomaly_id only), searched by
# name or value. A read of one per-group budget gives the totals over
# every group: summed spend, the highest group's share, and how many groups
# are over. Without group_* arguments every group is listed.
get_budget_progress(anomaly_id="anom_123", group_page=0, group_size=25, group_search="eng")
```

A budget on one department names it (and "including sub-departments" when it covers them). A budget on a deleted department, whose spend cannot be loaded, or that is billed by a provider with no billing data yet, prints "state unavailable" with the reason and what to do, never a figure: retry later, or edit the budget to pick another department or delete it. Any other budget the platform could not read, or sent without figures, prints "state unavailable" with the platform's reason or with that missing figures are the reason. A department nobody is assigned to prints its $0 figures with the note "No one is assigned to this department."

**Pro Tip**: Use metric filtering to create targeted budget alerts that track spending for specific providers, models, customers, or products instead of global budgets!""",
                    )
                ]

            elif alert_type in ["threshold", "spike_detection"]:
                return [
                    TextContent(
                        type="text",
                        text="""**Spike Detection Alert Examples**

These alerts trigger immediately when values exceed thresholds.
Perfect for real-time monitoring and spike detection.

## **Cost Spike Detection**
```json
{
  "name": "High Cost Alert",
  "alertType": "THRESHOLD",
  "metricType": "TOTAL_COST",
  "threshold": 100,
  "periodDuration": "FIFTEEN_MINUTES",
  "email": "alerts@company.com"
}
```

## **Error Rate Monitoring**
```json
{
  "name": "Error Rate Alert",
  "alertType": "THRESHOLD",
  "metricType": "ERROR_RATE",
  "threshold": 5,
  "isPercentage": true,
  "periodDuration": "FIFTEEN_MINUTES",
  "email": "engineering@company.com"
}
```

## **⏱️ Persistence-Based Alerting**
```json
{
  "name": "Sustained Cost Spike Alert",
  "alertType": "THRESHOLD",
  "metricType": "TOTAL_COST",
  "threshold": 200,
  "periodDuration": "FIFTEEN_MINUTES",
  "triggerAfterPersistsDuration": "FIFTEEN_MINUTES",
  "email": "finance@company.com"
}
```

## **Persistent Error Monitoring**
```json
{
  "name": "Persistent Error Alert",
  "alertType": "THRESHOLD",
  "metricType": "ERROR_RATE",
  "threshold": 3,
  "isPercentage": true,
  "periodDuration": "FIFTEEN_MINUTES",
  "triggerAfterPersistsDuration": "FIFTEEN_MINUTES",
  "email": "ops@company.com"
}
```

## **Performance Monitoring**
```json
{
  "name": "Token Rate Alert",
  "alertType": "THRESHOLD",
  "metricType": "TOKENS_PER_MINUTE",
  "threshold": 1000,
  "periodDuration": "FIFTEEN_MINUTES",
  "email": "ops@company.com"
}
```

## **Provider-Specific Monitoring** (With Metric Filtering)
```json
{
  "name": "OpenAI Cost Alert",
  "alertType": "THRESHOLD",
  "metricType": "TOTAL_COST",
  "threshold": 500,
  "periodDuration": "FIFTEEN_MINUTES",
  "email": "ai-team@company.com",
  "filters": [
    {
      "dimension": "PROVIDER",
      "operator": "CONTAINS",
      "value": "openai"
    }
  ]
}
```

## **Model-Specific Monitoring** (With Metric Filtering)
```json
{
  "name": "GPT-4 Usage Alert",
  "alertType": "THRESHOLD",
  "metricType": "TOTAL_COST",
  "threshold": 200,
  "periodDuration": "THIRTY_MINUTES",
  "email": "ai-team@company.com",
  "filters": [
    {
      "dimension": "MODEL",
      "operator": "CONTAINS",
      "value": "gpt-4"
    }
  ]
}
```

## **Customer-Specific Monitoring** (With Metric Filtering)
```json
{
  "name": "Enterprise Customer Alert",
  "alertType": "THRESHOLD",
  "metricType": "TOTAL_COST",
  "threshold": 1000,
  "periodDuration": "ONE_HOUR",
  "email": "account-management@company.com",
  "filters": [
    {
      "dimension": "ORGANIZATION",
      "operator": "CONTAINS",
      "value": "enterprise-client"
    }
  ]
}
```

## **Product-Specific Monitoring** (With Metric Filtering)
```json
{
  "name": "API Service Cost Alert",
  "alertType": "THRESHOLD",
  "metricType": "TOTAL_COST",
  "threshold": 300,
  "periodDuration": "FIFTEEN_MINUTES",
  "email": "product-team@company.com",
  "filters": [
    {
      "dimension": "PRODUCT",
      "operator": "CONTAINS",
      "value": "api-service"
    }
  ]
}
```

## **Quick Creation**
```bash
# Basic alert (email optional: defaults to your own email when hosted; locally, the address saved with manage_system_setup update_email, then REVENIUM_DEFAULT_EMAIL)
create_threshold_alert(
  name="Cost Spike",
  threshold=100,
  period_minutes=15
)

# With explicit email
create_threshold_alert(
  name="Cost Spike",
  threshold=100,
  period_minutes=15,
  email="alerts@company.com"
)

# With persistence-based alerting
create_threshold_alert(
  name="Sustained Cost Spike",
  threshold=200,
  period_minutes=15,
  triggerAfterPersistsDuration="FIFTEEN_MINUTES",
  email="alerts@company.com"
)

# Provider-specific alert (using create action with filters)
create(
  resource_type="anomalies",
  anomaly_data={
    "name": "OpenAI Cost Alert",
    "alertType": "THRESHOLD",
    "metricType": "TOTAL_COST",
    "threshold": 500,
    "periodDuration": "FIFTEEN_MINUTES",
    "filters": [{"dimension": "PROVIDER", "operator": "CONTAINS", "value": "openai"}]
  }
)
```

## **Available Filter Dimensions**
- **PROVIDER**: Filter by AI provider (openai, anthropic, google, etc.)
- **MODEL**: Filter by AI model (gpt-4, claude-3, gemini, etc.)
- **ORGANIZATION**: Filter by customer/organization name
- **PRODUCT**: Filter by product or service name
- **AGENT**: Filter by agent/user identifier
- **SUBSCRIBER**: Filter by subscriber name or email

## **Available Filter Operators**
- **CONTAINS**: Partial match (case-insensitive)
- **IS**: Exact match
- **IS_NOT**: Exact non-match
- **STARTS_WITH**: Prefix match
- **ENDS_WITH**: Suffix match
- **IN**: Is one of a list, carried in `values` instead of `value`

## **Matching Several Values in One Row**
"""
                        + FILTER_IN_OPERATOR_NOTE
                        + """

```json
{
  "action": "create",
  "anomaly_data": {
    "name": "Frontier Model Cost Alert",
    "alertType": "THRESHOLD",
    "metricType": "TOTAL_COST",
    "operatorType": "GREATER_THAN",
    "threshold": 500,
    "periodDuration": "FIFTEEN_MINUTES",
    "filters": [{"dimension": "MODEL", "operator": "IN", "values": ["gpt-4", "claude-sonnet-4-5"]}]
  }
}
```

**Pro Tip**: Use metric filtering to create targeted alerts that monitor specific providers, models, customers, or products instead of global thresholds!""",
                    )
                ]

            elif alert_type in ["relative_change"]:
                return [
                    TextContent(
                        type="text",
                        text="""**Relative Change Alert Examples**

These alerts detect changes over time periods, daily, weekly, or monthly.
PERCENT_INCREASE and PERCENT_DECREASE compare a percentage; INCREASES_BY and DECREASES_BY compare an amount, such as dollars.

## **Daily Cost Increase Detection**
```json
{
  "action": "create",
  "anomaly_data": {
    "name": "Daily Cost Increase Alert",
    "alertType": "RELATIVE_CHANGE",
    "metricType": "TOTAL_COST",
    "operatorType": "PERCENT_INCREASE",
    "threshold": 20,
    "isPercentage": true,
    "periodDuration": "DAILY",
    "notificationAddresses": ["finance@company.com"]
  }
}
```

## **Weekly Cost Decrease Detection**
```json
{
  "action": "create",
  "anomaly_data": {
    "name": "Weekly Cost Drop Alert",
    "alertType": "RELATIVE_CHANGE",
    "metricType": "TOTAL_COST",
    "operatorType": "PERCENT_DECREASE",
    "threshold": 30,
    "isPercentage": true,
    "periodDuration": "WEEKLY",
    "notificationAddresses": ["ops@company.com"]
  }
}
```

## **Monthly Token Usage Change**
```json
{
  "action": "create",
  "anomaly_data": {
    "name": "Monthly Token Increase Alert",
    "alertType": "RELATIVE_CHANGE",
    "metricType": "INPUT_TOKEN_COUNT",
    "operatorType": "PERCENT_INCREASE",
    "threshold": 50,
    "isPercentage": true,
    "periodDuration": "MONTHLY",
    "notificationAddresses": ["engineering@company.com"]
  }
}
```

## **Using Detection Rules Format**
```json
{
  "action": "create",
  "anomaly_data": {
    "name": "Cost Trend Alert",
    "detection_rules": [
      {
        "rule_type": "RELATIVE_CHANGE",
        "metric": "total_cost",
        "operator": "PERCENT_INCREASE",
        "value": 25,
        "time_window": "weekly"
      }
    ],
    "notification_addresses": ["alerts@company.com"],
    "is_percentage": true
  }
}
```

**Key Points**:
- Valid operators: PERCENT_INCREASE, PERCENT_DECREASE (percentage); INCREASES_BY, DECREASES_BY (amount)
- Valid periods: DAILY, WEEKLY, MONTHLY, QUARTERLY
- Periods outside the valid list above are refused, never clamped; create_from_text turns a sub-daily phrase into DAILY
- `PERCENT_INCREASE` and `PERCENT_DECREASE` take a percentage; `INCREASES_BY` and `DECREASES_BY` take an amount, such as dollars for a cost metric. Only ERROR_RATE and QUALITY_RATE limits are percentages.""",
                    )
                ]

            elif alert_type == "update":
                return [
                    TextContent(
                        type="text",
                        text="""**Update Alert Examples**

These examples show how to update existing alerts with new configurations, including filters and user-friendly parameter names.

## **Required Parameters**
- `anomaly_id`: The ID of the alert to update
- `anomaly_data`: Dictionary containing the fields to update

## **Basic Alert Updates**

### **Update Alert Threshold**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={"threshold": 500}
)
```

### **Enable/Disable Alert**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={"enabled": false}
)
```

## **Filter Updates**

### **Add Provider Filter (API Format)**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={
        "filters": [
            {"dimension": "PROVIDER", "operator": "CONTAINS", "value": "openai"}
        ]
    }
)
```

### **Add Provider Filter (User-Friendly Format)**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={
        "filters": [
            {"field": "provider", "operator": "contains", "value": "openai"}
        ]
    }
)
```

### **Multiple Filters**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={
        "filters": [
            {"dimension": "PROVIDER", "operator": "CONTAINS", "value": "anthropic"},
            {"dimension": "MODEL", "operator": "IS", "value": "claude-3-sonnet"}
        ]
    }
)
```

### **Remove All Filters**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={"filters": []}
)
```

## **User-Friendly Parameter Updates**

### **Update Alert Type and Metric (User-Friendly)**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={
        "alert_type": "threshold",
        "metric_type": "token_count"
    }
)
```

### **Update Period Using Minutes**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={
        "period_minutes": 15  # Converts to "FIFTEEN_MINUTES"
    }
)
```

### **Update Email Notifications (User-Friendly)**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={
        "email": "admin@company.com"  # Converts to notificationAddresses
    }
)
```

### **Update Percentage Flag**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={
        "metric_type": "error_rate",
        "threshold": 5,
        "is_percentage": true  # Converts to isPercentage
    }
)
```

### **Update Alert Name**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={"name": "Updated Monthly Budget Alert"}
)
```

## **Slack Configuration Updates**

### **Add Slack Notifications**
```python
# First get available Slack configs with: get_slack(action="list_configurations")
update(
    anomaly_id="5jXPdv",
    anomaly_data={"slackConfigurations": ["5jpABv"]}
)
```

### **Add Multiple Slack Channels**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={"slackConfigurations": ["5jpABv", "config_2", "config_3"]}
)
```

### **Remove Slack Notifications**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={"slackConfigurations": []}
)
```

## **Email Configuration Updates**

### **Add Email Notifications**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={"notificationAddresses": ["admin@company.com"]}
)
```

### **Update Multiple Email Recipients**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={"notificationAddresses": ["admin@company.com", "finance@company.com"]}
)
```

## **Combined Updates**

### **Update Threshold + Add Slack + Email**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={
        "threshold": 1000,
        "slackConfigurations": ["5jpABv"],
        "notificationAddresses": ["admin@company.com"],
        "enabled": true
    }
)
```

### **Complete Alert Reconfiguration**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={
        "name": "Updated Daily Budget Alert",
        "threshold": 750,
        "alertType": "CUMULATIVE_USAGE",
        "enabled": true,
        "slackConfigurations": ["5jpABv", "backup_channel"],
        "notificationAddresses": ["primary@company.com", "backup@company.com"]
    }
)
```

### **Complex Update with User-Friendly Parameters**
```python
update(
    anomaly_id="5jXPdv",
    anomaly_data={
        "threshold": 1000,
        "period_minutes": 30,
        "alert_type": "threshold",
        "metric_type": "total_cost",
        "is_percentage": false,
        "email": "ops@company.com",
        "slack_config_id": "5jpABv",
        "filters": [
            {"field": "provider", "operator": "contains", "value": "openai"}
        ]
    }
)
```

## **Parameter Conversion Reference**

The update action supports user-friendly parameter names that are automatically converted:

| User-Friendly | API Format | Example |
|----------------|------------|---------|
| `email` | `notificationAddresses` | `"email": "user@co.com"` |
| `slack_config_id` | `slackConfigurations` | `"slack_config_id": "5jpABv"` |
| `alert_type` | `alertType` | `"alert_type": "threshold"` |
| `metric_type` | `metricType` | `"metric_type": "total_cost"` |
| `operator_type` | `operatorType` | `"operator_type": "greater_than"` |
| `period_minutes` | `periodDuration` | `"period_minutes": 15` |
| `is_percentage` | `isPercentage` | `"metric_type": "error_rate", "is_percentage": true` |
| `trigger_after_persists_duration` | `triggerAfterPersistsDuration` | `"trigger_after_persists_duration": "FIFTEEN_MINUTES"` |

### **Period Minutes Conversion**
- `15` → `"FIFTEEN_MINUTES"`
- `30` → `"THIRTY_MINUTES"`
- `60` → `"ONE_HOUR"`
- `720` → `"TWELVE_HOURS"`
- `1440` → `"DAILY"`

## **Common Error Fix**

**Common Mistake:**
```python
# Missing anomaly_data parameter
update(anomaly_id="5jXPdv", slack_config_id="5jpABv")
```

**Correct Usage:**
```python
# Properly structured with anomaly_data
update(
    anomaly_id="5jXPdv",
    anomaly_data={"slackConfigurations": ["5jpABv"]}
)
```

## **Available Fields for Updates**
- `name` - Alert name
- `threshold` - Alert threshold value
- `alertType` - Type of alert (THRESHOLD, CUMULATIVE_USAGE, RELATIVE_CHANGE)
- `enabled` - Enable/disable status
- `slackConfigurations` - Array of Slack config IDs
- `notificationAddresses` - Array of email addresses

**Pro Tip**: Use `get(anomaly_id="your_id")` first to see current alert configuration, then update specific fields as needed!""",
                    )
                ]

            else:
                return [
                    TextContent(
                        type="text",
                        text="""**Alert Examples**

## **Quick Start**
- `get_examples(alert_type="budget_threshold")` - Budget/quota examples with filtering
- `get_examples(alert_type="threshold")` - Real-time monitoring examples with filtering
- `get_examples(alert_type="relative_change")` - Trend detection with PERCENT_INCREASE/PERCENT_DECREASE (percent) or INCREASES_BY/DECREASES_BY (amount)
- `get_examples(alert_type="update")` - How to update existing alerts (including Slack setup)

## **Alert Type Decision**

### **Budget Threshold** (CUMULATIVE_USAGE)
- Tracks usage over time periods (daily, weekly, monthly, quarterly)
- Resets at the beginning of each period
- Perfect for budget limits and quota management
- **Supports metric filtering** for provider, model, customer, or product-specific budgets
- Example: "Alert when monthly spending exceeds $2000"

### **Spike Detection** (THRESHOLD)
- Triggers immediately when values exceed thresholds
- Continuous monitoring with configurable check periods
- Perfect for spike detection and performance monitoring
- **Supports metric filtering** for provider, model, customer, or product-specific monitoring
- **Supports persistence-based triggering** with triggerAfterPersistsDuration
- Example: "Alert when cost per 15 minutes exceeds $200"

### **Relative Change** (RELATIVE_CHANGE)
- Detects changes over time
- PERCENT_INCREASE and PERCENT_DECREASE compare a percentage; INCREASES_BY and DECREASES_BY compare an amount, such as dollars
- Supports daily, weekly, monthly, and quarterly periods
- Example: `create(anomaly_data={"name": "Daily cost jump", "alertType": "RELATIVE_CHANGE", "metricType": "TOTAL_COST", "operatorType": "PERCENT_INCREASE", "threshold": 20, "isPercentage": true, "periodDuration": "DAILY"})`

## **Persistence-Based Alerting**

All alert types support the `triggerAfterPersistsDuration` parameter for sophisticated alert behavior:

### **How It Works**
- **periodDuration**: Evaluation frequency (e.g., every 15 minutes)
- **triggerAfterPersistsDuration**: Required persistence duration (e.g., 15 minutes)
- **Behavior**: Alert only triggers if condition persists for the specified duration

### **Example Use Cases**
- **Sustained Cost Spikes**: Only alert if costs stay high for 30 minutes
- **Persistent Errors**: Only alert if error rate remains elevated for 10 minutes
- **Budget Overruns**: Only alert if monthly budget exceeded for 3 consecutive days

### **Valid Duration Values**
ONE_MINUTE, FIVE_MINUTES, FIFTEEN_MINUTES, THIRTY_MINUTES, ONE_HOUR, TWELVE_HOURS, TWENTY_FOUR_HOURS, SEVEN_DAYS, THIRTY_DAYS, DAILY, WEEKLY, MONTHLY, QUARTERLY

## **Change History (read-only)**
"""
                        + ALERT_HISTORY_EXAMPLES
                        + f"\n{TEAM_CHANGE_LOG_POINTER}.\n"
                        + """
## **Metric Filtering Capabilities**
Both alert types support advanced filtering to target specific entities:
- **Provider filtering**: Monitor specific AI providers (OpenAI, Anthropic, Google, etc.)
- **Model filtering**: Monitor specific AI models (GPT-4, Claude-3, Gemini, etc.)
- **Customer filtering**: Monitor specific customers or organizations
- **Product filtering**: Monitor specific products or services

### **Filter Row Shape**
"""
                        + FILTER_IN_OPERATOR_NOTE
                        + """
```json
{"dimension": "MODEL", "operator": "IN", "values": ["gpt-4", "claude-sonnet-4-5"]}
```

## **Creation Method Selection Guide**

The manage_alerts tool provides two complementary approaches for creating alerts:

### **Convenience Methods** (Recommended)
Simplified methods for common alert scenarios with automatic configuration:

**Features:**
- **Automatic field handling**: All required fields configured automatically
- **Type safety**: Direct parameters with built-in validation
- **Clear interface**: Simple function parameters, no complex objects
- **Reliable operation**: Designed for immediate success

**Use cases:**
- Basic threshold monitoring without advanced features
- Simple budget tracking and quota management
- Quick alert setup with minimal configuration
- Standard real-time monitoring scenarios

### **Standard Method** (Advanced)
Full-featured method for complex alert configurations:

**Features:**
- **Maximum flexibility**: Support for all configuration options
- **Advanced filtering**: Provider, model, customer, and product filtering
- **Custom operators**: Full control over comparison logic
- **Complex scenarios**: Multiple conditions and advanced rules

**Use cases:**
- Budget alerts with persistence-based triggering
- Advanced filtering by provider, model, or customer
- Custom operator configurations beyond standard thresholds
- Complex notification settings and webhook integrations

### **Method Selection Guide**
```
Basic threshold monitoring → create_threshold_alert()
Budget tracking → create_cumulative_usage_alert()
Advanced filtering/operators → create() with anomaly_data
Complex configurations → create() with anomaly_data
```

## **Quick Creation Methods** (Basic Alerts)
```bash
# Basic budget tracking (email optional: defaults to your own email when hosted; locally, the address saved with manage_system_setup update_email, then REVENIUM_DEFAULT_EMAIL)
create_cumulative_usage_alert(name="Budget", threshold=5000, period="monthly")

# Basic real-time monitoring (email optional: defaults to your own email when hosted; locally, the address saved with manage_system_setup update_email, then REVENIUM_DEFAULT_EMAIL)
create_threshold_alert(name="Cost Spike", threshold=100, period_minutes=15)

# With explicit email
create_cumulative_usage_alert(name="Budget", threshold=5000, period="monthly", email="admin@co.com")
create_threshold_alert(name="Cost Spike", threshold=100, period_minutes=15, email="ops@co.com")

# Threshold alerts with persistence
create_threshold_alert(name="Sustained Cost Spike", threshold=200, period_minutes=15, triggerAfterPersistsDuration="FIFTEEN_MINUTES", email="ops@co.com")

```

## **Advanced Alert Creation** (Full create() Action)

### **When You Need Advanced Features:**
- **Persistence-based alerting**: triggerAfterPersistsDuration parameter
- **Provider/model filtering**: Monitor specific AI providers or models
- **Complex configurations**: Multiple filters, custom operators

```bash
# Advanced filtering (use create action)
create(resource_type="anomalies", anomaly_data={
  "name": "OpenAI Budget Alert",
  "alertType": "CUMULATIVE_USAGE",
  "metricType": "TOTAL_COST",
  "threshold": 2000,
  "periodDuration": "MONTHLY",
  "filters": [{"dimension": "PROVIDER", "operator": "CONTAINS", "value": "openai"}]
})

# Persistence-based alerting (use create action)
create(resource_type="anomalies", anomaly_data={
  "name": "Sustained Cost Spike Alert",
  "alertType": "THRESHOLD",
  "metricType": "TOTAL_COST",
  "threshold": 200,
  "periodDuration": "FIFTEEN_MINUTES",
  "triggerAfterPersistsDuration": "FIFTEEN_MINUTES",
  "email": "finance@company.com"
})

create(resource_type="anomalies", anomaly_data={
  "name": "Persistent Budget Overrun",
  "alertType": "CUMULATIVE_USAGE",
  "metricType": "TOTAL_COST",
  "threshold": 5000,
  "periodDuration": "MONTHLY",
  "triggerAfterPersistsDuration": "SEVEN_DAYS",
  "email": "finance@company.com"
})

# Natural language (email optional: defaults to your own email when hosted; locally, the address saved with manage_system_setup update_email, then REVENIUM_DEFAULT_EMAIL)
create_from_text(text="Alert when monthly spending exceeds $2000")
```

## **Best Practices and Common Patterns**

### **Recommended Approach: Convenience Methods**
For most alert scenarios, convenience methods provide the simplest and most reliable approach:
```bash
# Real-time monitoring
create_threshold_alert(name="Cost Spike Alert", threshold=100, period_minutes=15)

# Budget tracking
create_cumulative_usage_alert(name="Monthly Budget", threshold=1000, period="monthly")
```

### **Advanced Configuration: Standard Method**
Use the standard method when you need complex configurations:
```bash
# Advanced filtering and custom operators
create(resource_type="anomalies", anomaly_data={
  "name": "Advanced Alert",
  "alertType": "THRESHOLD",
  "metricType": "TOTAL_COST",
  "operatorType": "GREATER_THAN",
  "threshold": 100,
  "filters": [{"dimension": "PROVIDER", "operator": "CONTAINS", "value": "openai"}]
})
```

### **Method Selection Guide**
- **Simple alerts**: Use convenience methods (`create_threshold_alert`, `create_cumulative_usage_alert`)
- **Relative change detection**: Use `create` with `alertType: RELATIVE_CHANGE` and `PERCENT_INCREASE`/`PERCENT_DECREASE` (percent) or `INCREASES_BY`/`DECREASES_BY` (amount) operators
- **Complex filtering**: Use standard method with `anomaly_data`
- **Custom operators**: Use standard method with `anomaly_data`
- **Multiple conditions**: Use standard method with `anomaly_data`

**Usage Guidance**:
- Use metric filtering to create targeted alerts instead of global thresholds
- Always specify the alert type explicitly to get the behavior you want
- Check specific alert type examples for detailed filtering syntax""",
                    )
                ]

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except Exception as e:
            logger.error(f"Error in get_examples: {e}")
            raise ToolError(
                message=f"Failed to get alert examples: {str(e)}",
                error_code=ErrorCodes.API_ERROR,
                field="get_examples",
                value=str(e),
                suggestions=[
                    "Try calling get_examples() without parameters for general examples",
                    "Use alert_type='budget_threshold' for budget tracking examples",
                    "Use alert_type='threshold' for real-time monitoring examples",
                    "Use alert_type='relative_change' for trend detection examples",
                    "Check if the alert_type parameter is spelled correctly",
                ],
                examples={
                    "general_examples": "get_examples()",
                    "budget_examples": "get_examples(alert_type='budget_threshold')",
                    "monitoring_examples": "get_examples(alert_type='threshold')",
                    "relative_change_examples": "get_examples(alert_type='relative_change')",
                },
            )

    async def _handle_get_agent_summary(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Get agent summary."""
        return [
            TextContent(
                type="text",
                text="""**Alert Management Agent Summary**

**Primary Purpose**: Comprehensive AI anomaly detection and alert management for the Revenium platform.

**Key Capabilities**:
• **Smart Alert Creation**: Natural language processing for intuitive alert setup
• **Three Alert Types**: Budget Threshold tracking, Spike Detection monitoring, and Relative Change trend detection
• **Rich Analytics**: Pattern analysis, frequency tracking, and performance metrics
• **Bulk Operations**: Enable/disable multiple alerts efficiently
• **Investigation Tools**: Natural language querying of alert history

**Best Practices**:
1. **Always start with** `get_capabilities()` to understand available options
2. **Use specific methods** like `create_cumulative_usage_alert()` for clarity
3. **Email notifications**: Provide the email parameter, or leave it out to notify the signed-in user's own email on the hosted server, or on a local server the address saved with manage_system_setup update_email, then REVENIUM_DEFAULT_EMAIL
4. **Test configurations** with `validate()` before creating alerts
5. **Monitor alert patterns** with analytics to optimize thresholds

**Common Workflows**:
• **Setup**: capabilities → examples → validate → create
• **Investigation**: query → get → list(resource_type="alerts")
• **Maintenance**: list → update thresholds → bulk enable/disable

**Integration**: Works seamlessly with products, sources, and team management for comprehensive monitoring.""",
            )
        ]

    def _resolve_notification_email(self, provided_email: Optional[str] = None) -> str:
        """Resolve notification email address with smart fallback logic.

        Args:
            provided_email: Email provided by user (optional)

        Returns:
            Resolved email address

        Raises:
            ValidationError: If no email can be resolved
        """
        if provided_email and provided_email.strip():
            return provided_email.strip()

        default_email = default_notification_email()
        if default_email:
            return default_email

        from ..auth.claims_middleware import current_tenant_context
        from ..exceptions import ValidationError

        if current_tenant_context() is not None:
            raise ValidationError(
                message=NO_RECIPIENT_MESSAGE,
                field="email",
                expected="Valid email address: your account profile has no email address on file",
                suggestion="Provide the email parameter; a signed-in request never reads REVENIUM_DEFAULT_EMAIL",
                example={
                    "with_email": "create_threshold_alert(name='Alert', threshold=100, email='admin@company.com')",
                    "best_practice": "MONITORING: Set a dedicated monitoring email for all alerts",
                },
            )

        raise ValidationError(
            message=NO_RECIPIENT_MESSAGE,
            field="email",
            expected="Valid email address or REVENIUM_DEFAULT_EMAIL environment variable",
            suggestion="Provide email parameter or set REVENIUM_DEFAULT_EMAIL environment variable",
            example={
                "with_email": "create_threshold_alert(name='Alert', threshold=100, email='admin@company.com')",
                "env_setup": "Add REVENIUM_DEFAULT_EMAIL='monitoring@company.com' to your .env file",
                "mcp_config": "Add REVENIUM_DEFAULT_EMAIL to your Claude Desktop configuration",
                "best_practice": "MONITORING: Set a dedicated monitoring email for all alerts",
            },
        )

    def _resolve_notification_config(
        self,
        provided_email: Optional[str] = None,
        slack_config_id: Optional[str] = None,
        notification_addresses: Any = None,
    ) -> Dict[str, Any]:
        """Resolve notification configuration with email and Slack support.

        Args:
            provided_email: Email provided by user (optional)
            slack_config_id: Slack configuration ID provided by user (optional)
            notification_addresses: Further recipients provided by user (optional)

        Returns:
            Dictionary containing notification configuration

        Raises:
            ValidationError: If no email can be resolved
        """
        config: Dict[str, Any] = {}

        recipients = union_recipients(provided_email, notification_addresses)
        config["notificationAddresses"] = recipients or [self._resolve_notification_email()]

        # Slack resolution (new pattern)
        if slack_config_id:
            config["slackConfigurations"] = [slack_config_id]
        else:
            default_slack = get_default_slack_config_id()
            if default_slack:
                config["slackConfigurations"] = [default_slack]
                logger.debug(f"Using default Slack configuration: {default_slack}")
            else:
                config["slackConfigurations"] = []

        return config

    def _notification_config_or_refuse(
        self, arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        """The alert's recipients, or a refusal the MCP envelope flags as an error."""
        with _refusing_without_an_email():
            return self._resolve_notification_config(
                arguments.get("email"),
                arguments.get("slack_config_id"),
                arguments.get("notificationAddresses"),
            )

    async def _post_alert_creation_prompting(
        self,
        alert_data: Dict[str, Any],  # noqa: ARG002
        notification_config: Dict[str, Any],
        alert_context: Dict[str, Any],
    ) -> str:
        """Handle post-creation Slack prompting and configuration.

        Args:
            alert_data: The created alert data
            notification_config: Current notification configuration
            alert_context: Context about the alert (name, type, etc.)

        Returns:
            Formatted prompting result message
        """
        try:
            # Check if Slack prompting is appropriate
            if not self.should_prompt_for_slack(notification_config):
                return ""

            # Generate the prompt
            prompt_result = await self.prompt_for_slack_addition(alert_context)

            if not prompt_result.get("should_prompt"):
                return ""

            # Format the prompting message
            prompting_message = self.format_slack_prompting_result(prompt_result)

            return prompting_message

        except PermissionError:
            # Auth failures must fail closed — do not swallow the mixin guard.
            raise
        except Exception as e:
            # If prompting fails, don't block the main workflow
            logger.warning(f"Slack prompting failed: {e}")
            return ""

    async def _handle_create_cumulative_usage_alert(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Create a Budget Threshold alert for budget/quota tracking."""
        refuse_unhonoured_arguments("create_cumulative_usage_alert", arguments)
        try:
            name = arguments.get("name")
            threshold = arguments.get("threshold")
            period = arguments.get("period", "monthly").lower()
            metric_type = quick_action_metric(arguments)
            is_percentage = quick_action_is_percentage(arguments)

            notification_config = self._notification_config_or_refuse(arguments)

            # Validation
            if not name:
                error = create_structured_missing_parameter_error(
                    parameter_name="name",
                    action="create_cumulative_usage_alert",
                    examples={
                        "usage": "create_cumulative_usage_alert(name='Monthly Usage Alert', threshold=1000, period='monthly', email='admin@company.com')",
                        "valid_format": "Alert name should be descriptive",
                        "example_names": [
                            "Monthly Usage Alert",
                            "Cost Threshold Alert",
                            "Token Limit Alert",
                        ],
                    },
                )
                raise_structured_error(error)
            if threshold is None or threshold == "":
                error = create_structured_missing_parameter_error(
                    parameter_name="threshold",
                    action="create_cumulative_usage_alert",
                    examples={
                        "usage": "create_cumulative_usage_alert(name='Usage Alert', threshold=1000, period='monthly', email='admin@company.com')",
                        "valid_format": "Threshold should be a number, zero or more",
                        "example_values": [0, 100, 1000, 5000],
                    },
                )
                raise_structured_error(error)

            try:
                if isinstance(threshold, bool):
                    raise TypeError("Threshold must be a number, not true or false")
                threshold_value = float(threshold)
            except (ValueError, TypeError):
                error = create_structured_validation_error(
                    message=f"Invalid threshold value: {threshold}",
                    field="threshold",
                    value=threshold,
                    suggestions=[
                        "Provide a numeric threshold value, zero or more",
                        "Use a reasonable threshold based on your usage patterns",
                        "Consider your metric scale (e.g., $1000 for monthly costs, 10000 for token counts)",
                    ],
                    examples={
                        "monthly_cost_budget": 1000.0,
                        "weekly_token_budget": 50000.0,
                        "daily_request_budget": 10000.0,
                        "quarterly_cost_budget": 5000.0,
                    },
                )
                raise_structured_error(error)
            refuse_negative_threshold(threshold_value)

            # Let the API handle metric validation based on UCM capabilities
            if metric_type:
                logger.info(f"Creating cumulative usage alert with metric: {metric_type}")
                # Note: Metric validation is handled by the API based on UCM capabilities

            # Map period to API format
            period_mapping = {
                "daily": "DAILY",
                "weekly": "WEEKLY",
                "monthly": "MONTHLY",
                "quarterly": "QUARTERLY",
            }

            tracking_period = period_mapping.get(period)
            if not tracking_period:
                error = create_structured_validation_error(
                    message=f"Invalid period '{period}'",
                    field="period",
                    value=period,
                    suggestions=[
                        "Use one of the supported period values",
                        "Check the period name for typos",
                        "Choose a period that matches your monitoring needs",
                    ],
                    examples={
                        "valid_periods": ["daily", "weekly", "monthly", "quarterly"],
                        "usage": "create_cumulative_usage_alert(period='monthly')",
                        "recommendations": {
                            "daily": "For high-frequency monitoring",
                            "weekly": "For regular usage tracking",
                            "monthly": "For billing cycle monitoring",
                            "quarterly": "For long-term trend analysis",
                        },
                    },
                )
                raise_structured_error(error)

            # Create anomaly data using correct direct Revenium API format
            anomaly_data = {
                "label": name,
                "name": name,
                "alertType": "CUMULATIVE_USAGE",
                "metricType": metric_type,  # CRITICAL FIX: Use the specified metric type instead of hardcoded TOTAL_COST
                "operatorType": "GREATER_THAN",
                "threshold": float(threshold),
                "isPercentage": is_percentage,
                "periodDuration": tracking_period,  # For cumulative usage: DAILY, WEEKLY, MONTHLY, QUARTERLY
                "description": f"Cumulative usage alert for {metric_type} {period} tracking (threshold: {_quick_threshold_label(threshold, is_percentage)})",
                "enabled": True,
                "notificationAddresses": notification_config["notificationAddresses"],
                "slackConfigurations": notification_config["slackConfigurations"],
                "triggerAfterPersistsDuration": "",
                "filters": [],
            }

            # Use AnomalyManager with direct API format validation
            result = await self.anomaly_manager.create_anomaly(client, anomaly_data)

            # Add Slack prompting if appropriate
            alert_context = {
                "name": name,
                "type": "cumulative usage alert",
                "metric": metric_type,
                "threshold": threshold,
                "period": period,
            }

            prompting_message = await self._post_alert_creation_prompting(
                anomaly_data, notification_config, alert_context
            )

            # If we have prompting message, append it to the result
            if prompting_message and result:
                # Extract the text from the result and append prompting
                if isinstance(result, list) and len(result) > 0:
                    original_text = result[0].text if hasattr(result[0], "text") else str(result[0])
                    enhanced_text = original_text + prompting_message
                    result[0] = TextContent(type="text", text=enhanced_text)

            return result

        except ToolError:
            raise
        except Exception as e:
            logger.error(f"Error creating cumulative usage alert: {e}")
            error = ResourceError(
                message=f"Failed to create cumulative usage alert: {str(e)}",
                error_code=ErrorCodes.RESOURCE_ERROR,
                resource_type="cumulative_usage_alert",
                suggestions=[
                    "Check that all required parameters are valid",
                    "Verify your API credentials and permissions",
                    "Try creating a simpler alert first",
                    "Use validate() to check your alert configuration",
                ],
                examples={
                    "retry": "Try the same request again",
                    "validate_first": "validate(anomaly_data={...}) before creating",
                    "simple_alert": "Use create_simple() for basic alerts",
                },
            )
            raise_structured_error(error)

    async def _handle_create_threshold_alert(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Create a Spike Detection alert for real-time monitoring with optional persistence support."""
        refuse_unhonoured_arguments("create_threshold_alert", arguments)
        try:
            name = arguments.get("name")
            threshold = arguments.get("threshold")
            period_minutes = arguments.get("period_minutes", 15)
            metric_type = quick_action_metric(arguments)
            is_percentage = quick_action_is_percentage(arguments)
            trigger_after_persists_duration = arguments.get("triggerAfterPersistsDuration", "")

            notification_config = self._notification_config_or_refuse(arguments)

            # Validation with structured error handling
            if not name:
                raise create_structured_missing_parameter_error(
                    parameter_name="name",
                    action="create threshold alert",
                    examples={
                        "usage": "create_threshold_alert(name='High API Usage', threshold=1000, email='admin@company.com')",
                        "valid_format": "Alert name should be descriptive and unique",
                        "example_names": [
                            "High API Usage",
                            "Error Rate Alert",
                            "Token Limit Warning",
                        ],
                    },
                )
            if threshold is None or threshold == "":
                raise create_structured_missing_parameter_error(
                    parameter_name="threshold",
                    action="create threshold alert",
                    examples={
                        "usage": "create_threshold_alert(name='High Usage', threshold=1000, email='admin@company.com')",
                        "valid_format": "Threshold should be a number, zero or more",
                        "example_values": [0, 100, 1000, 5000, 10000],
                    },
                )

            try:
                if isinstance(threshold, bool):
                    raise TypeError("Threshold must be a number, not true or false")
                threshold_value = float(threshold)
            except (ValueError, TypeError):
                raise create_structured_validation_error(
                    message=THRESHOLD_FLOOR_REFUSAL.format(threshold),
                    field="threshold",
                    value=threshold,
                    suggestions=[
                        "Provide a numeric threshold value, zero or more",
                        "Use a reasonable threshold based on your monitoring needs",
                        "Consider your metric scale (e.g., $100 for costs, 1000 for token counts)",
                    ],
                    examples={
                        "cost_monitoring": 100.0,
                        "token_monitoring": 1000.0,
                        "error_rate_monitoring": 5.0,
                        "performance_monitoring": 500.0,
                    },
                )
            refuse_negative_threshold(threshold_value)

            # Let the API handle metric validation based on UCM capabilities
            if metric_type:
                logger.info(f"Creating threshold alert with metric: {metric_type}")
                # Note: Metric validation is handled by the API based on UCM capabilities

            # Map period minutes to API format. The platform rejects tracking
            # periods shorter than FIFTEEN_MINUTES ("no longer supported; use
            # FIFTEEN_MINUTES or longer"), so 1/5/10 are not offered.
            period_mapping = {
                15: "FIFTEEN_MINUTES",
                30: "THIRTY_MINUTES",
                60: "ONE_HOUR",
                720: "TWELVE_HOURS",
                1440: "DAILY",
            }

            period_duration = period_mapping.get(int(period_minutes))
            if not period_duration:
                raise create_structured_validation_error(
                    message=f"Invalid period_minutes '{period_minutes}' — the platform requires FIFTEEN_MINUTES or longer",
                    field="period_minutes",
                    value=period_minutes,
                    suggestions=[
                        "Use one of the supported period durations (periods shorter than 15 minutes are no longer supported by the platform)",
                        "Check the period_minutes value for typos",
                        "Ensure the period aligns with monitoring requirements",
                    ],
                    examples={
                        "valid_periods": [15, 30, 60, 720, 1440],
                        "usage": "create_threshold_alert(period_minutes=15, ...)",
                        "monitoring_context": "Period determines how frequently the alert condition is evaluated",
                    },
                )

            # Validate triggerAfterPersistsDuration if provided
            if trigger_after_persists_duration:
                # Valid duration values from TriggerDuration enum
                valid_durations = [
                    "ONE_MINUTE",
                    "FIVE_MINUTES",
                    "FIFTEEN_MINUTES",
                    "THIRTY_MINUTES",
                    "ONE_HOUR",
                    "TWELVE_HOURS",
                    "TWENTY_FOUR_HOURS",
                    "SEVEN_DAYS",
                    "THIRTY_DAYS",
                    "DAILY",
                    "WEEKLY",
                    "MONTHLY",
                    "QUARTERLY",
                ]

                if trigger_after_persists_duration not in valid_durations:
                    raise create_structured_validation_error(
                        message=f"Invalid triggerAfterPersistsDuration '{trigger_after_persists_duration}'",
                        field="triggerAfterPersistsDuration",
                        value=trigger_after_persists_duration,
                        suggestions=[
                            "Use one of the supported duration values",
                            "Check the triggerAfterPersistsDuration value for typos",
                            "Ensure the duration aligns with your persistence requirements",
                            "Consider how long the condition should persist before triggering",
                        ],
                        examples={
                            "short_term": [
                                "ONE_MINUTE",
                                "FIVE_MINUTES",
                                "FIFTEEN_MINUTES",
                                "THIRTY_MINUTES",
                            ],
                            "medium_term": ["ONE_HOUR", "TWELVE_HOURS", "TWENTY_FOUR_HOURS"],
                            "long_term": ["SEVEN_DAYS", "THIRTY_DAYS"],
                            "periodic": ["DAILY", "WEEKLY", "MONTHLY", "QUARTERLY"],
                            "usage": "create_threshold_alert(triggerAfterPersistsDuration='FIFTEEN_MINUTES', ...)",
                            "persistence_context": "Duration the alert condition must persist before triggering",
                        },
                    )

            # Create anomaly data using correct direct Revenium API format
            description = f"Threshold alert for {metric_type} monitoring every {period_minutes} minutes (threshold: {_quick_threshold_label(threshold, is_percentage)})"
            if trigger_after_persists_duration:
                description += f" with {trigger_after_persists_duration} persistence"

            anomaly_data = {
                "label": name,
                "name": name,
                "alertType": "THRESHOLD",
                "metricType": metric_type,  # CRITICAL FIX: Use the specified metric type instead of hardcoded TOTAL_COST
                "operatorType": "GREATER_THAN",
                "threshold": float(threshold),
                "isPercentage": is_percentage,
                "periodDuration": period_duration,
                "description": description,
                "enabled": True,
                "notificationAddresses": notification_config["notificationAddresses"],
                "slackConfigurations": notification_config["slackConfigurations"],
                "triggerAfterPersistsDuration": trigger_after_persists_duration,
                "filters": [],
            }

            # Use AnomalyManager with direct API format validation
            return await self.anomaly_manager.create_anomaly(client, anomaly_data)

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except Exception as e:
            logger.error(f"Error creating threshold alert: {e}")
            raise ToolError(
                message=f"Failed to create threshold alert: {str(e)}",
                error_code=ErrorCodes.API_ERROR,
                field="threshold_alert_creation",
                value=str(e),
                suggestions=[
                    "Check that all required parameters are provided correctly",
                    "Verify API connectivity and authentication",
                    "Ensure the alert name is unique",
                    "Use get_capabilities() to verify alert creation requirements",
                    "Try creating a simpler alert first to test connectivity",
                ],
                examples={
                    "retry_guidance": "Fix the identified issue and retry the alert creation",
                    "troubleshooting": [
                        "Check API credentials",
                        "Verify alert parameters",
                        "Test with basic alert",
                    ],
                    "monitoring_context": "CRITICAL: Alert creation failure means no monitoring will be active",
                },
            )

    async def _handle_create_from_text(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Create alert from natural language text."""
        try:
            refuse_unhonoured_arguments("create_from_text", arguments)
            text = arguments.get("text")
            if not text:
                raise create_structured_missing_parameter_error(
                    parameter_name="text",
                    action="create alert from text",
                    examples={
                        "usage": "create_from_text(text='Alert when costs exceed $50 per hour')",
                        "valid_format": "Natural language description of the alert condition",
                        "example_descriptions": [
                            "Alert when costs exceed $50 per hour",
                            "Notify when token usage goes above 10000 per hour",
                            "Send alert if request rate drops below 100 per minute",
                        ],
                    },
                )
            refuse_a_very_long_text(text)
            refuse_an_undecided_threshold(text)

            notification_config = self._notification_config_or_refuse(arguments)

            parsed_data = self.semantic_processor.parse_alert_request(text)
            refuse_a_filter_read_from_text(text, (parsed_data or {}).get("filters") or [])

            if parsed_data and parsed_data.get("detection_rules"):
                parsed_data.pop("notification_addresses", None)
                parsed_data["notificationAddresses"] = notification_config[
                    "notificationAddresses"
                ]
                parsed_data["slackConfigurations"] = notification_config[
                    "slackConfigurations"
                ]
            else:
                parsed_data = self._simple_parse_alert_text(text, notification_config)
            if arguments.get("name") is not None:
                parsed_data["name"] = arguments["name"]
                if "label" in parsed_data:
                    parsed_data["label"] = arguments["name"]

            # Use AnomalyManager with direct API format validation
            return await self.anomaly_manager.create_anomaly(client, parsed_data)

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except Exception as e:
            logger.error(f"Error creating alert from text: {e}")
            raise ToolError(
                message=f"Failed to create alert from text: {str(e)}",
                error_code=ErrorCodes.API_ERROR,
                field="natural_language_alert_creation",
                value=str(e),
                suggestions=[
                    "Try using specific creation methods like create_cumulative_usage_alert() or create_threshold_alert()",
                    "Ensure the natural language description is clear and specific",
                    "Check that all required alert parameters can be extracted from the text",
                    "Verify API connectivity and authentication",
                    "Use simpler, more direct language for alert conditions",
                ],
                examples={
                    "alternative_methods": [
                        "create_threshold_alert()",
                        "create_cumulative_usage_alert()",
                    ],
                    "better_descriptions": [
                        "Alert when costs exceed $50 per hour",
                        "Notify when token usage goes above 10000 per hour",
                    ],
                    "troubleshooting": "Natural language processing may fail with complex or ambiguous descriptions",
                },
            )

    def _simple_parse_alert_text(
        self, text: str, notification_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Simple fallback parsing for natural language text."""
        text_lower = text.lower()

        # Determine alert type with better logic
        cumulative_keywords = [
            "monthly",
            "weekly",
            "daily",
            "budget",
            "quota",
            "limit",
            "total",
            "cumulative",
            "period",
        ]
        threshold_keywords = [
            "spike",
            "exceeds",
            "above",
            "real-time",
            "immediate",
            "instant",
            "per minute",
            "per hour",
        ]

        # Check for explicit threshold indicators first
        is_threshold = any(word in text_lower for word in threshold_keywords)
        is_cumulative = any(word in text_lower for word in cumulative_keywords)

        # Default logic: if both or neither, prefer cumulative for budget-like terms
        if is_threshold and not is_cumulative:
            alert_type = "THRESHOLD"
            period_duration = "FIFTEEN_MINUTES"
            tracking_period = None
        elif is_cumulative or "budget" in text_lower or "monthly" in text_lower:
            alert_type = "CUMULATIVE_USAGE"
            period_duration = None
            # Determine tracking period
            if "daily" in text_lower:
                tracking_period = "DAILY"
            elif "weekly" in text_lower:
                tracking_period = "WEEKLY"
            elif "quarterly" in text_lower:
                tracking_period = "QUARTERLY"
            else:
                tracking_period = "MONTHLY"  # default
        else:
            # Default to threshold for unclear cases
            alert_type = "THRESHOLD"
            period_duration = "FIFTEEN_MINUTES"
            tracking_period = None

        # CRITICAL FIX: Extract metric type from text
        metric_type = "TOTAL_COST"  # default
        metric_keywords = {
            **TOOL_METRIC_PHRASES,
            "token": "TOKEN_COUNT",
            "tokens": "TOKEN_COUNT",
            "input token": "INPUT_TOKEN_COUNT",
            "output token": "OUTPUT_TOKEN_COUNT",
            "tokens per minute": "TOKENS_PER_MINUTE",
            "token rate": "TOKENS_PER_MINUTE",
            "requests per minute": "REQUESTS_PER_MINUTE",
            "request rate": "REQUESTS_PER_MINUTE",
            "error rate": "ERROR_RATE",
            "error count": "ERROR_COUNT",
            "errors": "ERROR_COUNT",
            "cost per transaction": "COST_PER_TRANSACTION",
            "cost": "TOTAL_COST",
            "spending": "TOTAL_COST",
        }

        # Check for metric keywords in text (case insensitive)
        for keyword, metric in metric_keywords.items():
            if keyword in text_lower:
                metric_type = metric
                break

        found = threshold_read_from_text(text)
        threshold = found.value
        is_percentage = found.is_percentage

        # Generate name from text
        name = (
            f"Auto-generated Alert: {text[:50]}..."
            if len(text) > 50
            else f"Auto-generated Alert: {text}"
        )

        if notification_config is None:
            notification_config = self._resolve_notification_config()

        # Build alert data using correct direct Revenium API format
        alert_data = {
            "label": name,
            "name": name,
            "alertType": alert_type,
            "metricType": metric_type,  # CRITICAL FIX: Use parsed metric type instead of hardcoded TOTAL_COST
            "operatorType": "GREATER_THAN",
            "threshold": threshold,
            "isPercentage": is_percentage,
            "description": f"Alert created from: {text} (metric: {metric_type})",
            "enabled": True,
            "notificationAddresses": notification_config["notificationAddresses"],
            "slackConfigurations": notification_config["slackConfigurations"],
            "triggerAfterPersistsDuration": "",
            "filters": [],
        }

        # Add type-specific period duration
        if alert_type == "CUMULATIVE_USAGE":
            alert_data["periodDuration"] = tracking_period  # DAILY, WEEKLY, MONTHLY, QUARTERLY
        else:  # THRESHOLD
            alert_data["periodDuration"] = period_duration  # FIVE_MINUTES, ONE_HOUR, etc.

        return alert_data

    async def _handle_create_simple(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Create a simple alert with smart defaults."""
        refuse_unhonoured_arguments("create_simple", arguments)
        try:
            name = arguments.get("name", "Simple Alert")
            metric = quick_action_metric(arguments)
            threshold = quick_action_threshold(arguments, default=100)
            dry_run = arguments.get("dry_run", False)
            is_percentage = quick_action_is_percentage(arguments)

            notification_config = self._notification_config_or_refuse(arguments)

            # Create simple threshold alert using correct direct Revenium API format
            anomaly_data = {
                "label": name,
                "name": name,
                "alertType": "THRESHOLD",
                "metricType": metric,
                "operatorType": "GREATER_THAN",
                "threshold": threshold,
                "isPercentage": is_percentage,
                "periodDuration": "FIFTEEN_MINUTES",
                "description": f"Simple alert for {metric} monitoring",
                "enabled": True,
                "notificationAddresses": notification_config["notificationAddresses"],
                "slackConfigurations": notification_config["slackConfigurations"],
                "triggerAfterPersistsDuration": "",
                "filters": [],
            }

            if dry_run:
                try:
                    api_data = self.anomaly_manager.prepare_create(anomaly_data, client.team_id)
                except ValidationError as exc:
                    raise_refusal(exc.format_user_message(), error_code=exc.error_code)
                preview = {
                    "dry_run": True,
                    "operation": "create_simple",
                    "valid": True,
                    "message": "**Dry Run Successful**: Simple alert is valid and ready for creation",
                    "would_create": api_data,
                }
                return [
                    TextContent(
                        type="text",
                        text=f"**DRY RUN MODE**\n\n{json.dumps(preview, indent=2)}",
                    )
                ]

            # Use AnomalyManager with direct API format validation
            return await self.anomaly_manager.create_anomaly(client, anomaly_data)

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except Exception as e:
            logger.error(f"Error creating simple alert: {e}")
            raise ToolError(
                message=f"Failed to create simple alert: {str(e)}",
                error_code=ErrorCodes.API_ERROR,
                field="simple_alert_creation",
                value=str(e),
                suggestions=[
                    "Check that all required parameters are provided correctly",
                    "Verify API connectivity and authentication",
                    "Ensure the alert configuration is valid",
                    "Try using create_threshold_alert() for more specific control",
                    "Use get_capabilities() to verify alert creation requirements",
                ],
                examples={
                    "alternative_methods": [
                        "create_threshold_alert()",
                        "create_cumulative_usage_alert()",
                    ],
                    "retry_guidance": "Fix the identified issue and retry the alert creation",
                    "monitoring_context": "BILLING SAFETY: Simple alerts help prevent unexpected usage charges",
                },
            )

    # ============================================================================
    # BULK OPERATIONS (from alert_bulk_methods.py and alert_enable_disable_methods.py)
    # ============================================================================

    async def _handle_enable_anomaly(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Enable a single anomaly/alert."""
        anomaly_id = arguments.get("anomaly_id")

        if not anomaly_id:
            raise create_structured_missing_parameter_error(
                parameter_name="anomaly_id",
                action="enable anomaly",
                examples={
                    "usage": "enable(anomaly_id='alert-123')",
                    "valid_format": "Anomaly ID should be a string identifier",
                    "example_ids": ["alert-123", "anomaly-456", "threshold-789"],
                    "monitoring_context": "CRITICAL: Enabling anomalies activates monitoring and alerting",
                },
            )

        try:
            current_anomaly = await client.get_anomaly_by_id(str(anomaly_id))
            updated_anomaly, note = await _put_enabled(
                client, str(anomaly_id), current_anomaly, True, "enable"
            )

            return [
                TextContent(
                    type="text",
                    text=f"**Alert Enabled Successfully**\n\n"
                    f"**Name**: {updated_anomaly.get('name') or 'Unnamed'}\n"
                    f"**ID**: `{anomaly_id}`\n"
                    f"**Status**: Now enabled and monitoring{_note_paragraph(note)}",
                )
            ]

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except Exception as e:
            logger.error(f"Error enabling anomaly {anomaly_id}: {e}")
            raise ToolError(
                message=f"Failed to enable alert {anomaly_id}: {str(e)}",
                error_code=ErrorCodes.API_ERROR,
                field="anomaly_enable",
                value=str(e),
                suggestions=[
                    "Verify the anomaly_id exists and is valid",
                    "Check API connectivity and authentication",
                    "Ensure the alert is not already enabled",
                    "Use list() to verify the alert exists before enabling",
                    "Try get_status() to check current state",
                ],
                examples={
                    "verification_steps": [
                        "list()",
                        "get_status()",
                        "enable(anomaly_id='valid_id')",
                    ],
                    "troubleshooting": [
                        "Check anomaly ID spelling",
                        "Verify alert exists",
                        "Test API connectivity",
                    ],
                    "monitoring_context": "CRITICAL: Failed enable means monitoring will not be active",
                },
            )

    async def _handle_disable_anomaly(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Disable a single anomaly/alert."""
        anomaly_id = arguments.get("anomaly_id")

        if not anomaly_id:
            raise create_structured_missing_parameter_error(
                parameter_name="anomaly_id",
                action="disable anomaly",
                examples={
                    "usage": "disable(anomaly_id='alert-123')",
                    "valid_format": "Anomaly ID should be a string identifier",
                    "example_ids": ["alert-123", "anomaly-456", "threshold-789"],
                    "monitoring_context": "CRITICAL: Disabling anomalies stops monitoring and alerting",
                },
            )

        try:
            current_anomaly = await client.get_anomaly_by_id(str(anomaly_id))
            updated_anomaly, note = await _put_enabled(
                client, str(anomaly_id), current_anomaly, False, "disable"
            )

            return [
                TextContent(
                    type="text",
                    text=f"**Alert Disabled Successfully**\n\n"
                    f"**Name**: {updated_anomaly.get('name') or 'Unnamed'}\n"
                    f"**ID**: `{anomaly_id}`\n"
                    f"**Status**: Now disabled and not monitoring{_note_paragraph(note)}",
                )
            ]

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except Exception as e:
            logger.error(f"Error disabling anomaly {anomaly_id}: {e}")
            raise ToolError(
                message=f"Failed to disable alert {anomaly_id}: {str(e)}",
                error_code=ErrorCodes.API_ERROR,
                field="anomaly_disable",
                value=str(e),
                suggestions=[
                    "Verify the anomaly_id exists and is valid",
                    "Check API connectivity and authentication",
                    "Ensure the alert is not already disabled",
                    "Use list() to verify the alert exists before disabling",
                    "Try get_status() to check current state",
                ],
                examples={
                    "verification_steps": [
                        "list()",
                        "get_status()",
                        "disable(anomaly_id='valid_id')",
                    ],
                    "troubleshooting": [
                        "Check anomaly ID spelling",
                        "Verify alert exists",
                        "Test API connectivity",
                    ],
                    "monitoring_context": "CRITICAL: Failed disable means monitoring may remain active unexpectedly",
                },
            )

    async def _handle_enable_multiple(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Enable multiple anomalies/alerts."""
        anomaly_ids = arguments.get("anomaly_ids", [])

        if not anomaly_ids:
            raise create_structured_missing_parameter_error(
                parameter_name="anomaly_ids",
                action="enable multiple anomalies",
                examples={
                    "usage": "enable_multiple(anomaly_ids=['alert-123', 'alert-456'])",
                    "valid_format": "List of anomaly ID strings",
                    "example_lists": [
                        ["alert-123", "alert-456"],
                        ["threshold-789", "error-rate-101"],
                    ],
                    "monitoring_context": "CRITICAL: Bulk enabling activates monitoring for multiple alerts simultaneously",
                },
            )

        return await self._set_listed_anomalies_enabled(client, anomaly_ids, enabled=True)

    async def _handle_disable_multiple(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Disable multiple anomalies/alerts."""
        anomaly_ids = arguments.get("anomaly_ids", [])

        if not anomaly_ids:
            raise create_structured_missing_parameter_error(
                parameter_name="anomaly_ids",
                action="disable multiple anomalies",
                examples={
                    "usage": "disable_multiple(anomaly_ids=['alert-123', 'alert-456'])",
                    "valid_format": "List of anomaly ID strings",
                    "example_lists": [
                        ["alert-123", "alert-456"],
                        ["threshold-789", "error-rate-101"],
                    ],
                    "monitoring_context": "CRITICAL: Bulk disabling stops monitoring for multiple alerts simultaneously",
                },
            )

        return await self._set_listed_anomalies_enabled(client, anomaly_ids, enabled=False)

    async def _set_listed_anomalies_enabled(
        self, client: ReveniumClient, anomaly_ids: List[str], *, enabled: bool
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Set ``enabled`` on each listed alert, skipping any whose stored values a rule refuses."""
        action = _switch_action(enabled)
        results = []
        successful = 0
        failed = 0

        for anomaly_id in anomaly_ids:
            try:
                current_anomaly = await client.get_anomaly_by_id(anomaly_id)
                body = _switched_body(current_anomaly, enabled)
                breach = stored_alert_refusal(body, current_anomaly, action)
                if breach is not None:
                    results.append(f"Failed: {anomaly_id}: {breach.message}")
                    failed += 1
                    continue
                updated_anomaly = await _put_switched(client, anomaly_id, body, action)
                line = f"Success: {alert_label(updated_anomaly.get('name'), anomaly_id)}"
                results.append(_noted_line(line, percent_setting_turned_off_note(current_anomaly)))
                successful += 1
            except ToolError:
                # Re-raise ToolError exceptions without modification
                # This preserves helpful error messages with specific suggestions
                raise
            except Exception as e:
                results.append(f"Failed: {anomaly_id}: {str(e)}")
                failed += 1

        result_text = (
            f"**Bulk {action.capitalize()} Results**\n\n"
            f"**Total Processed:** {len(anomaly_ids)}\n"
            f"**Successful:** {successful}\n"
            f"**Failed:** {failed}\n\n"
            f"**Details:**\n" + "\n".join(results)
        )

        return _bulk_answer(result_text, successful, failed)

    async def _handle_enable_all_anomalies(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Enable all anomalies/alerts."""
        try:
            return await self._set_every_anomaly_enabled(client, enabled=True)

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except Exception as e:
            logger.error(f"Error enabling all anomalies: {e}")
            raise ToolError(
                message=f"Failed to enable all alerts: {str(e)}",
                error_code=ErrorCodes.API_ERROR,
                field="bulk_anomaly_enable",
                value=str(e),
                suggestions=[
                    "Check API connectivity and authentication",
                    "Verify that alerts exist before bulk enabling",
                    "Try enabling alerts individually to identify problematic ones",
                    "Use list() to verify available alerts",
                    "Ensure sufficient API permissions for bulk operations",
                ],
                examples={
                    "alternative_approach": "Enable alerts individually: enable(anomaly_id='alert-123')",
                    "verification_steps": ["list()", "enable_multiple(anomaly_ids=['id1', 'id2'])"],
                    "monitoring_context": "CRITICAL: Bulk enable failure means multiple monitoring systems may not be active",
                },
            )

    async def _handle_disable_all_anomalies(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Disable all anomalies/alerts."""
        try:
            return await self._set_every_anomaly_enabled(client, enabled=False)

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except Exception as e:
            logger.error(f"Error disabling all anomalies: {e}")
            raise ToolError(
                message=f"Failed to disable all alerts: {str(e)}",
                error_code=ErrorCodes.API_ERROR,
                field="bulk_anomaly_disable",
                value=str(e),
                suggestions=[
                    "Check API connectivity and authentication",
                    "Verify that alerts exist before bulk disabling",
                    "Try disabling alerts individually to identify problematic ones",
                    "Use list() to verify available alerts",
                    "Ensure sufficient API permissions for bulk operations",
                ],
                examples={
                    "alternative_approach": "Disable alerts individually: disable(anomaly_id='alert-123')",
                    "verification_steps": [
                        "list()",
                        "disable_multiple(anomaly_ids=['id1', 'id2'])",
                    ],
                    "monitoring_context": "CRITICAL: Bulk disable failure means some monitoring systems may remain active unexpectedly",
                },
            )

    async def _set_every_anomaly_enabled(
        self, client: ReveniumClient, *, enabled: bool
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Set ``enabled`` on every alert of the team and report how far it got."""
        action = _switch_action(enabled)
        state = "active" if enabled else "inactive"
        done_label = "Enabled" if enabled else "Disabled"
        inventory = await read_every_anomaly(client)

        if not inventory.anomalies and inventory.complete:
            return [
                TextContent(
                    type="text",
                    text=f"**No alerts found**\n\nThere are no alerts in the system to {action}.",
                )
            ]

        results = []
        successful = 0
        failed = 0
        already_set = 0
        turned_off_lines: List[str] = []

        for anomaly in inventory.anomalies:
            anomaly_id = anomaly.get("id")
            anomaly_name = alert_label(anomaly.get("name"), anomaly_id)

            if bool(anomaly.get("enabled", True)) == enabled:
                already_set += 1
                continue

            try:
                current_anomaly = await client.get_anomaly_by_id(str(anomaly_id))
                body = _switched_body(current_anomaly, enabled)
                breach = stored_alert_refusal(body, current_anomaly, action)
                if breach is not None:
                    results.append(f"Failed: {anomaly_name}: {breach.message}")
                    failed += 1
                    continue
                await _put_switched(client, str(anomaly_id), body, action)
                note = percent_setting_turned_off_note(current_anomaly)
                line = _noted_line(f"{done_label}: {anomaly_name}", note)
                (turned_off_lines if note else results).append(line)
                successful += 1
            except Exception as e:
                results.append(f"Failed: {anomaly_name}: {str(e)}")
                failed += 1

        heading = "Complete" if inventory.complete else "Partial"
        result_text = (
            f"**{action.capitalize()} All Alerts - {heading}**\n\n"
            f"**Total Alerts:** {inventory.total}\n"
            f"**{done_label}:** {successful}\n"
            f"**Already {done_label}:** {already_set}\n"
            f"**Failed:** {failed}\n\n"
            f"**Summary:** {successful + already_set} of {inventory.total} alerts are now {state}"
        )
        result_text += inventory.coverage_note(f"alerts were {done_label.lower()}")

        if turned_off_lines:
            result_text += f"\n\n**Percent setting turned off:** {len(turned_off_lines)}\n"
            result_text += _first_lines(turned_off_lines, "more not listed")

        if results:
            result_text += "\n\n**Details:**\n" + _first_lines(results, "more")

        return _bulk_answer(result_text, successful, failed)

    async def _handle_toggle_anomaly_status(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Toggle the enabled/disabled status of an anomaly."""
        anomaly_id = arguments.get("anomaly_id")

        if not anomaly_id:
            raise create_structured_missing_parameter_error(
                parameter_name="anomaly_id",
                action="toggle anomaly status",
                examples={
                    "usage": "toggle_status(anomaly_id='alert-123')",
                    "valid_format": "Anomaly ID should be a string identifier",
                    "example_ids": ["alert-123", "anomaly-456", "threshold-789"],
                    "monitoring_context": "CRITICAL: Toggling status changes monitoring state (enabled ↔ disabled)",
                },
            )

        try:
            current_anomaly = await client.get_anomaly_by_id(str(anomaly_id))
            current_status = current_anomaly.get("enabled", True)
            new_status = not current_status

            updated_anomaly, note = await _put_enabled(
                client, str(anomaly_id), current_anomaly, new_status, "toggle"
            )

            status_text = "enabled" if new_status else "disabled"

            return [
                TextContent(
                    type="text",
                    text=f"**Alert Status Toggled**\n\n"
                    f"**Name**: {updated_anomaly.get('name') or 'Unnamed'}\n"
                    f"**ID**: `{anomaly_id}`\n"
                    f"**Previous Status**: {'Enabled' if current_status else 'Disabled'}\n"
                    f"**New Status**: {'Enabled' if new_status else 'Disabled'}\n\n"
                    f"The alert is now {status_text}.{_note_paragraph(note)}",
                )
            ]

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except Exception as e:
            logger.error(f"Error toggling anomaly status {anomaly_id}: {e}")
            raise ToolError(
                message=f"Failed to toggle alert status {anomaly_id}: {repr(e)}",
                error_code=ErrorCodes.API_ERROR,
                field="anomaly_toggle",
                value=str(e),
                suggestions=[
                    "Verify the anomaly_id exists and is valid",
                    "Check API connectivity and authentication",
                    "Use get_status() to check current state before toggling",
                    "Try enable() or disable() directly instead of toggle",
                    "Use list() to verify the alert exists",
                ],
                examples={
                    "alternative_methods": [
                        "enable(anomaly_id='alert-123')",
                        "disable(anomaly_id='alert-123')",
                    ],
                    "verification_steps": [
                        "get_status()",
                        "list()",
                        "toggle_status(anomaly_id='valid_id')",
                    ],
                    "monitoring_context": "CRITICAL: Toggle failure means monitoring state is uncertain",
                },
            )

    async def _handle_get_anomaly_status(
        self, client: ReveniumClient, arguments: Dict[str, Any]  # noqa: ARG002
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Get the current enabled/disabled status of anomalies."""
        try:
            inventory = await read_every_anomaly(client)
            anomalies = inventory.anomalies

            if not anomalies and inventory.complete:
                return [
                    TextContent(
                        type="text",
                        text="📋 **No alerts found**\n\nThere are no alerts in the system.",
                    )
                ]

            enabled_count = 0
            disabled_count = 0
            status_list = []

            for anomaly in anomalies:
                anomaly_id = anomaly.get("id")
                anomaly_name = anomaly.get("name") or f"Alert {anomaly_id}"
                enabled = anomaly.get("enabled", True)

                if enabled:
                    enabled_count += 1
                    status_text = "Enabled"
                else:
                    disabled_count += 1
                    status_text = "Disabled"

                status_list.append(f"**{anomaly_name}** - {status_text} (`{anomaly_id}`)")

            result_text = (
                f"**Alert Status Summary**\n\n"
                f"**Total Alerts:** {inventory.total}\n"
                f"**Enabled:** {enabled_count}\n"
                f"**Disabled:** {disabled_count}"
                + inventory.coverage_note("the enabled and disabled counts are")
                + "\n\n**Individual Status:**\n"
                + "\n".join(status_list[:20])
            )

            if len(status_list) > 20:
                result_text += f"\n... and {len(status_list) - 20} more alerts"

            return [TextContent(type="text", text=result_text)]

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except Exception as e:
            logger.error(f"Error getting anomaly status: {e}")
            raise ToolError(
                message=f"Failed to get alert status: {repr(e)}",
                error_code=ErrorCodes.API_ERROR,
                field="anomaly_status_retrieval",
                value=str(e),
                suggestions=[
                    "Check API connectivity and authentication",
                    "Verify that alerts exist in the system",
                    "Try list() to see available alerts first",
                    "Ensure sufficient API permissions for status queries",
                    "Check if the alert management service is running",
                ],
                examples={
                    "verification_steps": ["list()", "get_capabilities()", "get_status()"],
                    "troubleshooting": [
                        "Test API connectivity",
                        "Verify authentication",
                        "Check service status",
                    ],
                    "monitoring_context": "Status retrieval failure means monitoring state visibility is limited",
                },
            )

    async def _handle_reset_budget(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Reset the in-flight budget accumulation for a CUMULATIVE_USAGE alert.

        The natural period boundary is unchanged — only the current period's
        accumulation restarts, so a tripped budget alert can re-arm without
        waiting for the period to roll over.
        """
        anomaly_id = arguments.get("anomaly_id")

        if not anomaly_id:
            raise create_structured_missing_parameter_error(
                parameter_name="anomaly_id",
                action="reset budget",
                examples={
                    "usage": "reset_budget(anomaly_id='anom_123')",
                    "valid_format": "Anomaly ID should be a string identifier",
                    "monitoring_context": (
                        "Budget reset applies to CUMULATIVE_USAGE alerts only — "
                        "it restarts the current period's accumulation"
                    ),
                },
            )

        try:
            result = await client.reset_anomaly_budget(str(anomaly_id))
        except ReveniumAPIError as e:
            if e.status_code == 404:
                raise ToolError(
                    message=f"Alert not found for id: {anomaly_id!r}",
                    error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                    field="anomaly_id",
                    value=str(anomaly_id),
                    suggestions=[
                        "Verify the anomaly_id exists using list()",
                        "Budget reset only applies to alerts in your organization",
                    ],
                )
            if e.status_code == 422:
                refusal = _coded_refusal(e, anomaly_id)
                if refusal is not None:
                    raise refusal
                raise ToolError(
                    message=(
                        f"Alert {anomaly_id!r} is not a CUMULATIVE_USAGE budget alert — "
                        "only cumulative-usage budgets accumulate spend that can be reset"
                    ),
                    error_code=ErrorCodes.VALIDATION_ERROR,
                    field="anomaly_id",
                    value=str(anomaly_id),
                    suggestions=[
                        "Use get(anomaly_id=...) to check the alert's alertType",
                        "Budget reset applies to alerts created via create_cumulative_usage_alert",
                    ],
                )
            raise

        outside = _spend_outside_every_department(result) if isinstance(result, dict) else None
        department_gap = f"**Department gap**: {outside}\n\n" if outside else ""
        return [
            TextContent(
                type="text",
                text=(
                    f"**Budget Accumulation Reset**\n\n"
                    f"**Alert ID**: `{anomaly_id}`\n"
                    f"**Effect**: current period accumulation restarted; the natural "
                    f"period boundary is unchanged\n\n"
                    + department_gap
                    + json.dumps(result, indent=2, default=str)
                ),
            )
        ]

    @classmethod
    def _budget_portfolio_filters(cls, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """The budget-progress filters plus ``groupLimit`` and ``periodTotals``, which only the portfolio declares."""
        filters = cls._budget_progress_filters(arguments)
        group_limit = arguments.get("group_limit")
        if group_limit is not None:
            filters["groupLimit"] = cls._validated_group_limit(group_limit)
        if cls._period_totals_requested(arguments):
            filters["periodTotals"] = True
        return filters

    @staticmethod
    def _period_totals_requested(arguments: Dict[str, Any]) -> bool:
        """Whether the caller asked for period totals; refused off page 0, where the platform ignores it."""
        requested = arguments.get("period_totals")
        if requested is None or requested is False:
            return False
        if requested is not True:
            raise create_structured_validation_error(
                message="period_totals must be true or false",
                field="period_totals",
                value=requested,
                suggestions=["Pass period_totals=true on page 0 for the totals per budget period"],
            )
        page = arguments.get("page", 0)
        if _whole_number(page) != 0:
            raise create_structured_validation_error(
                message=(
                    f"period_totals is answered on page 0 only; the platform ignores it on every "
                    f"other page, so page={page} would come back without the totals"
                ),
                field="period_totals",
                value=requested,
                suggestions=[
                    "Pass page=0 with period_totals=true: the totals cover every budget, not only that page",
                    f"Omit period_totals to read page {page}",
                ],
            )
        return True

    @classmethod
    def _validated_group_limit(cls, value: Any) -> int:
        return cls._whole_number_in_range(
            value,
            "group_limit",
            BUDGET_PORTFOLIO_GROUP_LIMIT_RANGE,
            [
                "Pass group_limit=10 for the 10 highest groups of each per-group budget",
                "Omit group_limit to return every group",
            ],
        )

    @classmethod
    def _single_budget_progress_filters(cls, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """The budget-progress filters plus the group page, which only the single read declares."""
        filters = cls._budget_progress_filters(arguments)
        if arguments.get("group_page") is not None:
            filters[_BUDGET_GROUP_PAGE_FILTER_MAP["group_page"]] = cls._whole_number_in_range(
                arguments["group_page"],
                "group_page",
                BUDGET_GROUP_PAGE_RANGE,
                ["Pass group_page=0 for the first page of groups"],
            )
        if arguments.get("group_size") is not None:
            filters[_BUDGET_GROUP_PAGE_FILTER_MAP["group_size"]] = cls._whole_number_in_range(
                arguments["group_size"],
                "group_size",
                BUDGET_GROUP_SIZE_RANGE,
                ["Pass group_size=25 for 25 groups per page", "Omit it for every group"],
            )
        if arguments.get("group_search") is not None:
            filters[_BUDGET_GROUP_PAGE_FILTER_MAP["group_search"]] = cls._validated_group_search(
                arguments["group_search"]
            )
        return filters

    @staticmethod
    def _validated_group_search(value: Any) -> str:
        search = str(value)
        length = _utf16_length(search.strip())
        if length > BUDGET_GROUP_SEARCH_MAX_LENGTH:
            raise create_structured_validation_error(
                message=(
                    f"group_search must be {BUDGET_GROUP_SEARCH_LIMIT}; it has {length}"
                ),
                field="group_search",
                value=None,
                suggestions=["Search for part of the group's name or value"],
            )
        return search

    @staticmethod
    def _refuse_group_page_on_the_bulk_read(arguments: Dict[str, Any]) -> None:
        sent = [name for name in BUDGET_GROUP_PAGE_ARGUMENTS if arguments.get(name) is not None]
        if not sent:
            return
        raise create_structured_validation_error(
            message=(
                f"{', '.join(sent)} page the groups of one per-group budget, so they are read "
                "only with anomaly_id, not with anomaly_ids"
            ),
            field=sent[0],
            value=None,
            suggestions=[
                "get_budget_progress(anomaly_id='anom_123', group_size=25) for one budget's groups",
                f"Drop {', '.join(sent)} to read several budgets with anomaly_ids",
            ],
        )

    @staticmethod
    def _refused_by_the_platform(error: ReveniumAPIError) -> bool:
        """A 400 about anything but an id the platform cannot decode."""
        return error.status_code == 400 and not error.names_a_missing_id

    @staticmethod
    def _budget_progress_refusal(
        anomaly_id: Any, error: ReveniumAPIError, filters: Dict[str, Any]
    ) -> ToolError:
        reason = _single_line(error.platform_message, _MESSAGE_MAX_LENGTH)
        refused = f"The platform refused the budget progress of {anomaly_id!r} ({reason}). It answers 400 for"
        if any(name in filters for name in BUDGET_GROUP_PAGE_PARAMETERS):
            return ToolError(
                message=(
                    f"{refused} a group_page, group_size or group_search it does not accept, and "
                    f"for {_NOT_A_BUDGET_WITH_A_PERIOD}."
                ),
                error_code=ErrorCodes.INVALID_PARAMETER,
                field="anomaly_id",
                value=str(anomaly_id),
                suggestions=[
                    f"Send group_page from {BUDGET_GROUP_PAGE_RANGE[0]}, group_size from "
                    f"{BUDGET_GROUP_SIZE_RANGE[0]} to {BUDGET_GROUP_SIZE_RANGE[1]} and group_search "
                    f"of {BUDGET_GROUP_SEARCH_LIMIT}",
                    _CHECK_THE_ALERT_TYPE,
                ],
            )
        return ToolError(
            message=f"{refused} {_NOT_A_BUDGET_WITH_A_PERIOD}.",
            error_code=ErrorCodes.VALIDATION_ERROR,
            field="anomaly_id",
            value=str(anomaly_id),
            suggestions=[
                _CHECK_THE_ALERT_TYPE,
                "Budget progress applies to alerts created via create_cumulative_usage_alert",
            ],
        )

    @staticmethod
    def _uncalculated_budget_progress(anomaly_id: Any, error: ReveniumAPIError) -> ToolError:
        reason = _single_line(error.platform_message, _MESSAGE_MAX_LENGTH)
        return ToolError(
            message=(
                f"The platform could not calculate the budget progress of {anomaly_id!r} ({reason}). "
                "It answers 422 for a now that is not an ISO-8601 timestamp, and for a budget whose "
                "settings it cannot calculate."
            ),
            error_code=ErrorCodes.VALIDATION_ERROR,
            field="anomaly_id",
            value=str(anomaly_id),
            suggestions=[
                "Send now as an ISO-8601 timestamp with an offset, such as 2026-07-10T00:00:00Z, or omit it",
                "Use get(anomaly_id=...) to review the budget's filters, grouping and period",
            ],
        )

    @staticmethod
    def _whole_number_in_range(
        value: Any, field: str, bounds: Tuple[int, int], suggestions: List[str]
    ) -> int:
        low, high = bounds
        number = _whole_number(value)
        if number is None or not low <= number <= high:
            raise create_structured_validation_error(
                message=f"{field} must be a whole number from {low} to {high}",
                field=field,
                value=value,
                suggestions=suggestions,
            )
        return number

    @staticmethod
    def _budget_progress_filters(arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Map the tool-level ``include_trend``/``now`` args to API query params.

        Only forwards params the caller actually supplied so the controller
        applies its own defaults for the rest. Already bounded: the two names
        are built here rather than splatted from a caller dict. Verified
        2026-08-28 against hypercurrent origin/develop
        AIAnomalyProgressController.getBudgetPortfolio / .getBudgetProgress /
        .getBudgetProgressBulk — all three declare exactly @RequestParam now and
        includeTrend (plus ids on the bulk endpoint and a Pageable on the
        portfolio one); the portfolio has since added groupLimit and periodTotals, forwarded by
        ``_budget_portfolio_filters``, and getBudgetProgress groupPage, groupSize
        and groupSearch (release/v2.29.0), forwarded by
        ``_single_budget_progress_filters``.
        """
        filters: Dict[str, Any] = {}
        if "include_trend" in arguments and arguments["include_trend"] is not None:
            filters["includeTrend"] = arguments["include_trend"]
        if arguments.get("now") is not None:
            filters["now"] = arguments["now"]
        return filters

    @staticmethod
    def _render_budget_progress_entry(entry: Dict[str, Any]) -> str:
        """Render one budget-progress resource as a compact bullet.

        Numeric/shape honesty (BACK-2354 precedent): an entry reads as
        "state unavailable", not as fabricated zeros, only when it has neither
        a numeric currentValue and threshold nor, on a single per-group read,
        the totals ``_grouped_budget_summary`` gives, and always with its reason.
        A per-group answer that lists no groups says so rather than summing
        nothing to zero. A missing scalar is omitted rather than printed as Python ``None``.
        """
        # Portfolio/bulk items carry the hashed id under alertId; only the
        # single per-anomaly endpoint returns anomalyId (the numeric internal
        # id) — live dev evidence. Prefer the caller-usable hashed id. A failed
        # bulk item (BudgetProgressItemError) carries it under id.
        entry_id = entry.get("alertId") or entry.get("anomalyId") or entry.get("id")
        name = entry.get("name")
        label = f"{name} (`{entry_id}`)" if name else f"`{entry_id}`"

        metric = entry.get("metricType")
        current = entry.get("currentValue")
        threshold = entry.get("threshold")
        status = None
        ahead_behind = entry.get("aheadBehindVsLinear")
        if isinstance(ahead_behind, dict):
            status = ahead_behind.get("status")
        outside = _spend_outside_every_department(entry)

        department = _format_budget_department(entry)
        blocker = _budget_blocker(entry)
        if blocker is not None:
            blocked = [f"- {label}"]
            if metric:
                blocked.append(f"metric {metric}")
            if department:
                blocked.append(department)
            return " · ".join(blocked) + ": " + _format_budget_blocker(*blocker)

        summary = _grouped_budget_summary(entry)
        lists_no_groups = summary is None and _lists_no_groups(entry)
        numeric_ok = isinstance(current, (int, float)) and isinstance(threshold, (int, float))
        if not (summary is not None or lists_no_groups or numeric_ok):
            metric_suffix = f" — {metric}" if metric else ""
            unavailable = f"- {label}{metric_suffix}: {_format_budget_blocker(None, _NO_FIGURES_REASON)}"
            return f"{unavailable} · {outside}" if outside else unavailable

        parts = [f"- {label}"]
        if metric:
            parts.append(f"metric {metric}")
        if department:
            parts.append(department)

        group_count = entry.get("groupCount")
        if summary is not None:
            parts.extend(_grouped_budget_summary_parts(entry, summary))
        elif lists_no_groups:
            parts.extend(_no_groups_parts(entry))
        elif isinstance(group_count, int):
            parts.extend(_grouped_budget_parts(entry, group_count))
        else:
            parts.append(_format_budget_spend(entry, entry.get("currentValue")))
            percent = entry.get("percentUsed")
            if isinstance(percent, (int, float)):
                parts.append(_format_budget_usage(entry, percent))

        if outside:
            parts.append(outside)

        notice = _format_budget_notice(entry)
        if notice:
            parts.append(notice)
        if status:
            parts.append(f"vs-linear {status}")

        return " · ".join(parts)

    async def _handle_get_budget_portfolio(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """List budget progress for every CUMULATIVE_USAGE alert on the resolved team.

        Read-only companion to reset_budget: the same budget-progress resource,
        rendered as a compact per-alert list with pagination. Scoped to the team
        the session resolved (``ReveniumClient.get_budget_portfolio`` sends it) —
        no id path param, so API errors propagate through the tool's standard
        tail (no not-found translation here).
        """
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        filters = self._budget_portfolio_filters(arguments)

        result = await client.get_budget_portfolio(page=page, size=size, **filters)

        entries = client._extract_embedded_data(result)
        pagination = client._extract_pagination_info(result)
        totals_requested = "periodTotals" in filters
        totals = _period_totals_list(result)

        if not entries and not totals:
            text = (
                _empty_budget_portfolio_page(page, pagination.get("totalElements"))
                or _empty_budget_portfolio()
            )
            if totals_requested and totals is None:
                text += f"\n\n{PERIOD_TOTALS_MISSING}"
            return [TextContent(type="text", text=text)]

        period_totals = _render_period_totals(totals, totals_requested)
        lines = [self._render_budget_progress_entry(e) for e in entries] or ["No budget on this page."]

        total_elements = pagination.get("totalElements")
        total_pages = pagination.get("totalPages")
        page_number = pagination.get("number", page)
        pagination_line = f"Page {page_number}"
        if total_pages is not None:
            pagination_line += f" of {total_pages}"
        if total_elements is not None:
            pagination_line += f" · {total_elements} total"

        text = (
            "**Budget Progress Portfolio**\n\n"
            + "\n".join(lines)
            + f"\n\n{pagination_line}"
        )
        if period_totals is not None:
            text += f"\n\n{period_totals}"
        return [TextContent(type="text", text=text)]

    async def _handle_get_budget_progress(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Read current budget progress for one anomaly or a specific set.

        Exactly one of ``anomaly_id`` (single) or ``anomaly_ids`` (list) is
        required. The single path uses the per-anomaly endpoint (an id the
        platform does not hold folds to a structured not-found, any other 400 to
        the refusal it answers for, 422 to the reason it cannot calculate the
        budget, 5xx propagates). The bulk path uses /budgets/progress and renders
        each item.
        """
        anomaly_id = arguments.get("anomaly_id")
        anomaly_ids = arguments.get("anomaly_ids")
        has_single = anomaly_id is not None and anomaly_id != ""
        # bool() so an empty list counts as "not provided" — the bulk endpoint
        # requires a non-empty ids param.
        has_bulk = bool(anomaly_ids)

        if has_single == has_bulk:
            # Both provided, or neither — exactly one is required.
            raise create_structured_validation_error(
                message=(
                    "Provide exactly one of anomaly_id (single) or anomaly_ids (list)"
                ),
                field="anomaly_id",
                value={"anomaly_id": anomaly_id, "anomaly_ids": anomaly_ids},
                suggestions=[
                    "Pass anomaly_id='anom_123' for a single alert's progress",
                    "Pass anomaly_ids=['anom_1', 'anom_2'] for several at once",
                    "Do not pass both — they select different endpoints",
                ],
                examples={
                    "single": "get_budget_progress(anomaly_id='anom_123')",
                    "bulk": "get_budget_progress(anomaly_ids=['anom_1', 'anom_2'])",
                },
            )

        if has_single:
            filters = self._single_budget_progress_filters(arguments)
            try:
                result = await client.get_anomaly_budget_progress(str(anomaly_id), **filters)
            except ReveniumAPIError as e:
                if self._refused_by_the_platform(e):
                    raise self._budget_progress_refusal(anomaly_id, e, filters)
                # Live dev evidence: bogus ids 400 (the id does not decode), deleted
                # ids 403. 5xx propagates.
                if e.status_code in (400, 403, 404):
                    raise ToolError(
                        message=f"Alert not found for id: {anomaly_id!r}",
                        error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                        field="anomaly_id",
                        value=str(anomaly_id),
                        suggestions=[
                            "Verify the anomaly_id exists using list()",
                            "Budget progress only applies to alerts in your organization",
                        ],
                    )
                if e.status_code == 422:
                    raise _coded_refusal(e, anomaly_id) or self._uncalculated_budget_progress(anomaly_id, e)
                raise

            # The payload's anomalyId is the numeric internal id; label the
            # response with the hashed id the caller passed so it stays
            # correlatable (live dev evidence: 178302 vs 5jgQQ7).
            sections = [
                f"**Budget Progress** for `{anomaly_id}`",
                self._render_budget_progress_entry(result),
                "\n".join(_group_page_lines(result)),
                json.dumps(result, indent=2, default=str),
            ]
            return [TextContent(type="text", text="\n\n".join(s for s in sections if s))]

        self._refuse_group_page_on_the_bulk_read(arguments)
        # Bulk path — /budgets/progress returns {"items": [...]}.
        # anomaly_ids is guaranteed non-None here (has_bulk branch); coerce to
        # a concrete list of ids for the client call.
        ids = list(anomaly_ids or [])
        result = await client.get_budget_progress_bulk(ids, **self._budget_progress_filters(arguments))
        items = result.get("items", []) if isinstance(result, dict) else []

        if not items:
            return [
                TextContent(
                    type="text",
                    text=(
                        "**Budget Progress**\n\n"
                        "No budget progress found for the requested alert ids."
                    ),
                )
            ]

        lines = [self._render_budget_progress_entry(item) for item in items]
        text = "**Budget Progress**\n\n" + "\n".join(lines)
        return [TextContent(type="text", text=text)]

    async def _handle_search_provider_api_keys(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Find provider API keys by name or id so an API_KEY filter can name one.

        One page of the resolved team's keys (``ReveniumClient.search_provider_api_keys``
        sends the team). Only the fields the option declares are rendered, so a
        field the platform might add later never reaches the caller unreviewed.
        """
        query = arguments.get("query")
        provider = arguments.get("provider")
        page = arguments.get("page", 0)
        size = self._whole_number_in_range(
            arguments.get("size", 20),
            "size",
            PROVIDER_API_KEY_PAGE_SIZE_RANGE,
            ["Pass size=50 for 50 keys per page", "Narrow the search with query or provider"],
        )

        result = await client.search_provider_api_keys(
            query=query, provider=provider, page=page, size=size
        )
        items = result.get("items") or []
        total = result.get("total")

        heading = "**Provider API Keys**" + self._key_search_scope(query, provider)
        if not items:
            return [
                TextContent(
                    type="text",
                    text=heading + "\n\n" + self._empty_key_search_note(page, size, total),
                )
            ]

        lines = [self._render_provider_api_key(item) for item in items]
        footer = f"Page {page} · {len(items)} shown"
        if isinstance(total, int):
            footer += f" of {total} matching"
        text = (
            heading
            + "\n\n"
            + "\n".join(lines)
            + f"\n\n{footer}\n\n"
            + API_KEY_FILTER_GUIDANCE
            + f"\n\n```bash\n{API_KEY_FILTER_EXAMPLE}\n```"
        )
        return [TextContent(type="text", text=text)]

    @staticmethod
    def _key_search_scope(query: Optional[str], provider: Optional[str]) -> str:
        scope = []
        if query:
            scope.append(f"matching `{query}`")
        if provider:
            scope.append(f"for provider `{provider}`")
        return (" " + " ".join(scope)) if scope else ""

    @staticmethod
    def _empty_key_search_note(page: int, size: int, total: Any) -> str:
        if not (isinstance(total, int) and total > 0):
            return (
                "No provider API keys match on the team your credentials resolve to. "
                "Keys appear here once a provider's billing data has synced for the team."
            )
        last_page = (min(total, PROVIDER_API_KEY_SEARCH_DEPTH) - 1) // size
        if page * size >= PROVIDER_API_KEY_SEARCH_DEPTH:
            return (
                f"{total} keys match, but pages starting at result "
                f"{PROVIDER_API_KEY_SEARCH_DEPTH} or later come back empty; the last page "
                f"with results at size {size} is page {last_page}. Narrow the search with "
                "query or provider instead of paging further."
            )
        return (
            f"{total} keys match, but page {page} starts past the last result at size "
            f"{size}. The matches are on pages 0 to {last_page}."
        )

    @staticmethod
    def _render_provider_api_key(item: Dict[str, Any]) -> str:
        name = item.get("name")
        parts = [f"- {name}" if name else "- (unnamed)", f"id `{item.get('id')}`"]
        if item.get("provider"):
            parts.append(str(item["provider"]))
        hint = item.get("partialKeyHint")
        parts.append(f"hint `{hint}`" if hint else "no hint")
        active = item.get("active")
        if isinstance(active, bool):
            parts.append("live" if active else "inactive")
        return " · ".join(parts)

    async def _handle_list_changes(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """One page of an alert rule's change history."""
        anomaly_id = self._history_anomaly_id(arguments, "list_changes")
        arguments = validate_pagination_params(arguments, action="list alert changes")
        history: List[Union[TextContent, ImageContent, EmbeddedResource]] = (
            await self.anomaly_manager.list_anomaly_changes(
                client, anomaly_id, arguments.get("page", 0), arguments.get("size", 20)
            )
        )
        return history

    async def _handle_get_changes_summary(
        self, client: ReveniumClient, arguments: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Who created an alert rule, who changed it last and why."""
        anomaly_id = self._history_anomaly_id(arguments, "get_changes_summary")
        summary: List[Union[TextContent, ImageContent, EmbeddedResource]] = (
            await self.anomaly_manager.get_anomaly_change_summary(client, anomaly_id)
        )
        return summary

    @staticmethod
    def _history_anomaly_id(arguments: Dict[str, Any], action: str) -> str:
        """The alert id a history read names."""
        anomaly_id = arguments.get("anomaly_id")
        if not anomaly_id:
            raise_structured_error(
                create_structured_missing_parameter_error(
                    parameter_name="anomaly_id",
                    action=action,
                    examples={
                        "usage": f'{action}(anomaly_id="anom_123")',
                        "valid_format": 'The alert rule id, from list(resource_type="anomalies")',
                    },
                )
            )
        return str(anomaly_id)

    async def _get_input_schema(self) -> Dict[str, Any]:
        """Context7 single source of truth for manage_alerts schema."""
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": await self._get_supported_actions(),
                    "description": "Action to perform - create_threshold_alert for real-time monitoring, create_cumulative_usage_alert for budget tracking, list for viewing alerts",
                },
                # Core alert creation fields
                "name": {
                    "type": "string",
                    "description": "Alert name (required for creating alerts)",
                },
                "threshold": {
                    "anyOf": [{"type": "number"}, {"type": "string"}],
                    "description": "Alert threshold value (required for creating alerts)",
                },
                "isPercentage": {
                    "anyOf": [{"type": "boolean"}, {"type": "string"}, {"type": "null"}],
                    "description": "Whether the threshold is a percentage. Only ERROR_RATE, QUALITY_RATE and PERCENT_INCREASE/PERCENT_DECREASE thresholds are; any other is an amount, such as dollars",
                },
                # Optional alert configuration
                "period": {
                    "type": "string",
                    "description": "Period for budget alerts (daily, weekly, monthly, quarterly); any other alert takes the periodDuration values it accepts, in lower case (for example weekly or thirty_days)",
                },
                "period_minutes": {
                    "anyOf": [{"type": "number"}, {"type": "string"}],
                    "description": "Check frequency in minutes for threshold alerts (default: 15)",
                },
                "email": {
                    "type": "string",
                    "description": "Email for notifications (optional: defaults to the signed-in user's own email on the hosted server; on a local server, the address saved with manage_system_setup update_email, then REVENIUM_DEFAULT_EMAIL)",
                },
                "slack_config_id": {
                    "type": "string",
                    "description": "Slack configuration ID for notifications (optional)",
                },
                # Platform field names accepted flat on create and update.
                # BACK-3170: declared here because this is the reference
                # get_capabilities renders, and the advertised MCP schema no
                # longer lists them.
                "alertType": {
                    "type": "string",
                    "enum": ["THRESHOLD", "CUMULATIVE_USAGE", "RELATIVE_CHANGE"],
                    "description": "Monitoring strategy: an absolute threshold, accumulation over a period, or period-over-period change. RELATIVE_CHANGE requires PERCENT_INCREASE/PERCENT_DECREASE (percent) or INCREASES_BY/DECREASES_BY (amount, such as dollars)",
                },
                "metricType": {
                    "type": "string",
                    "description": _metric_type_reference(),
                },
                "periodDuration": {
                    "type": "string",
                    "description": (
                        "Evaluation window for THRESHOLD/RELATIVE_CHANGE or accumulation period "
                        f"for CUMULATIVE_USAGE ({', '.join(platform_periods_for('THRESHOLD', None))}). "
                        "Nothing under FIFTEEN_MINUTES is accepted. CUMULATIVE_USAGE takes "
                        f"{', '.join(platform_periods_for('CUMULATIVE_USAGE', None))} only, a THRESHOLD alert "
                        "with dataSource PROVIDER takes "
                        f"{', '.join(platform_periods_for('THRESHOLD', 'PROVIDER'))} only, and a "
                        "RELATIVE_CHANGE alert cannot use dataSource PROVIDER"
                    ),
                },
                "description": {
                    "type": "string",
                    "description": "Free-text description of the alert (max 2000 characters)",
                },
                "enabled": {
                    "anyOf": [{"type": "boolean"}, {"type": "string"}],
                    "description": "Whether the alert actively monitors. Defaults to true on create",
                },
                "notificationAddresses": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Email addresses notified when the alert fires - the list form of the flat email parameter",
                },
                "slackConfigurations": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Slack configuration IDs notified when the alert fires - the list form of the flat slack_config_id parameter",
                },
                # Alert management fields
                "resource_type": {
                    "type": "string",
                    "enum": ["anomalies", "alerts"],
                    "description": "Type of resource - 'anomalies' for alert rules/definitions, 'alerts' for historical events",
                },
                "anomaly_id": {
                    "type": "string",
                    "description": "Alert rule ID for get/update/delete operations and the list_changes and get_changes_summary history reads",
                },
                CHANGE_REASON_ARGUMENT: ALERT_CHANGE_REASON.schema(),
                "anomaly_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Alert rule IDs for bulk get_budget_progress reads",
                },
                "alert_id": {
                    "type": "string",
                    "description": "Historical alert event ID for querying specific incidents",
                },
                "include_trend": {
                    "anyOf": [{"type": "boolean"}, {"type": "string"}],
                    "description": "Include trend data in budget-progress reads (get_budget_portfolio, get_budget_progress)",
                },
                "now": {
                    "type": "string",
                    "description": "ISO timestamp anchoring the budget-progress window (defaults to server time)",
                },
                "group_limit": {
                    "type": "integer",
                    "minimum": BUDGET_PORTFOLIO_GROUP_LIMIT_RANGE[0],
                    "maximum": BUDGET_PORTFOLIO_GROUP_LIMIT_RANGE[1],
                    "description": (
                        "get_budget_portfolio only: for a per-group budget, return only this many of its "
                        "highest groups (omit for every group) and also name the groups nearest the limit "
                        "that are still under it, at most 10 and never more than group_limit"
                    ),
                },
                "period_totals": {
                    "anyOf": [{"type": "boolean"}, {"type": "string"}],
                    "description": (
                        "get_budget_portfolio with page 0 only (the platform ignores it on any other "
                        "page, so pair it with page 0): true adds, per budget period, spend and limit totals and "
                        "at-risk and limit-reached counts over every budget you can read on the team, "
                        "not only the page. A dollar covered by two budgets counts in both"
                    ),
                },
                "group_page": {
                    "type": "integer",
                    "minimum": BUDGET_GROUP_PAGE_RANGE[0],
                    "maximum": BUDGET_GROUP_PAGE_RANGE[1],
                    "description": (
                        "get_budget_progress with anomaly_id only: for a per-group budget, the page of "
                        "its groups to return, starting at 0 (0 when group_size or group_search is given "
                        "without it). A read of one per-group budget always gives the totals over "
                        "every group; without any group_* argument it lists every group"
                    ),
                },
                "group_size": {
                    "type": "integer",
                    "minimum": BUDGET_GROUP_SIZE_RANGE[0],
                    "maximum": BUDGET_GROUP_SIZE_RANGE[1],
                    "description": (
                        "get_budget_progress with anomaly_id only: groups per page for a per-group "
                        "budget (25 when group_page or group_search is given without it)"
                    ),
                },
                "group_search": {
                    "type": "string",
                    "description": (
                        "get_budget_progress with anomaly_id only: return only the groups whose name "
                        "or value contains this text, ignoring case; blank matches every group. The "
                        f"totals still cover every group. The text may be {BUDGET_GROUP_SEARCH_LIMIT}"
                    ),
                },
                # Query and filtering fields
                "query": {
                    "type": "string",
                    "description": "Natural language query for searching alerts; with resource_type=anomalies, text matched against the alert rule name; for search_provider_api_keys, text matched against the key name or id (% and _ are wildcards)",
                },
                "provider": {
                    "type": "string",
                    "description": "search_provider_api_keys only: scope the key search to one provider (e.g. anthropic, openai)",
                },
                "text": {
                    "type": "string",
                    "description": "Natural language description for create_from_text action",
                },
                # Advanced configuration
                "anomaly_data": {
                    "type": "object",
                    "description": (
                        "Detailed alert configuration object (advanced usage). Its "
                        "'filters' entries are {dimension, operator, value} rows, one "
                        "dimension each. " + FILTER_IN_OPERATOR_NOTE + " "
                        + ANOMALY_DATA_WRITE_ONLY_NOTE
                    ),
                    "properties": {
                        CHANGE_REASON_FIELD: change_reason_field_schema(),
                        CONFIRM_PERSON_FIELD: confirm_person_field_schema(),
                    },
                },
                "metric": {
                    "type": "string",
                    "description": "Metric type for alert (TOTAL_COST, TOKEN_COUNT, etc.)",
                },
                "triggerAfterPersistsDuration": {
                    "type": "string",
                    "description": "Duration alert condition must persist before triggering (optional) - valid values: ONE_MINUTE, FIVE_MINUTES, FIFTEEN_MINUTES, THIRTY_MINUTES, ONE_HOUR, TWELVE_HOURS, TWENTY_FOUR_HOURS, SEVEN_DAYS, THIRTY_DAYS, DAILY, WEEKLY, MONTHLY, QUARTERLY",
                },
                "alert_type": {
                    "type": "string",
                    "description": "Alert type for examples (cumulative_usage, threshold)",
                },
            },
            "required": [
                "action"
            ],  # Context7: User-centric - only action required, other fields depend on action
            "additionalProperties": True,  # Context7: Allow all supported fields for maximum flexibility
        }


# Create singleton instance for easy access
# Module-level instantiation removed to prevent UCM warnings during import
# alert_management = AlertManagement(ucm_helper=None)
