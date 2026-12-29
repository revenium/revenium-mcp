"""Making an alert update either apply what it was given or say what it did not apply."""

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    cast,
)

from ..alert_metrics import (
    METRIC_BUCKETS,
    check_metric_rules,
    format_alert_value,
    is_money_metric,
    is_quality_rate,
)
from ..alert_operators import (
    ACCEPTED_OPERATORS,
    CHANGE_OPERATORS,
    COMPARISON_OPERATORS,
    FILTER_IN_OPERATOR_NOTE,
    FILTER_LIST_OPERATOR,
    FILTER_OPERATORS,
    OPERATORS_BY_ALERT_TYPE,
    REJECTED_OPERATORS,
    normalize_filter_operator,
    rejected_operator_message,
    threshold_is_percentage,
)
from ..change_reason_contract import CHANGE_REASON_FIELD
from ..client import ReveniumAPIError, ReveniumClient
from ..common.error_handling import ErrorCodes, ToolError, create_structured_validation_error
from ..common.person_confirmation import CONFIRM_PERSON_FIELD
from ..models import MetricType
from .alert_periods import accepted_period_durations

# A flat `period` takes what periodDuration takes for that alert type and data source:
# the budget periods of create_cumulative_usage_alert, the windows a threshold or
# relative-change alert keeps, and for provider alerts what AlertCapabilityRegistry
# accepts on the platform.
_BUDGET_PERIODS = frozenset({"DAILY", "WEEKLY", "MONTHLY", "QUARTERLY"})
_PROVIDER_WINDOW_PERIODS = frozenset({"DAILY", "WEEKLY", "MONTHLY"})

# The platform answers any other alert type on a provider-sourced alert with
# "Provider alerts support only THRESHOLD, CUMULATIVE_USAGE alert types".
PROVIDER_ALERT_TYPES = ("THRESHOLD", "CUMULATIVE_USAGE")
# "Metric ERROR_RATE is not supported for provider alerts": dev refuses every other metric,
# CACHED_TOKEN_COUNT among them.
PROVIDER_METRICS = ("TOTAL_COST", "TOKEN_COUNT", "INPUT_TOKEN_COUNT", "OUTPUT_TOKEN_COUNT")
# "Provider alerts support only WORKSPACE, API_KEY, MODEL and PROVIDER filter dimensions".
PROVIDER_FILTER_DIMENSIONS = ("WORKSPACE", "API_KEY", "MODEL", "PROVIDER")
# The platform's DataSource values; it refuses any other spelling as invalid JSON.
DATA_SOURCES = ("SDK", "PROVIDER")
# AIAlertType in AIAnomaly.kt.
ALERT_TYPES = ("THRESHOLD", "CUMULATIVE_USAGE", "RELATIVE_CHANGE")
# AIAlertTrackingPeriod in AIAnomaly.kt: what triggerAfterPersistsDuration deserializes to.
TRACKING_PERIODS = (
    "ONE_MINUTE", "FIVE_MINUTES", "FIFTEEN_MINUTES", "THIRTY_MINUTES", "ONE_HOUR",
    "TWELVE_HOURS", "TWENTY_FOUR_HOURS", "SEVEN_DAYS", "THIRTY_DAYS", "DAILY", "WEEKLY",
    "MONTHLY", "QUARTERLY",
)
# Dimension in Dimension.kt less JOB_TYPE, which alerts refuse (AIAnomalyFilter.dimension
# in hypercurrent release/v2.29.0). Whether a DEPARTMENT filter fits the rest of the alert
# is the platform's call, and its refusal passes through.
GROUP_BY_DIMENSIONS = (
    "ORGANIZATION", "CREDENTIAL", "PRODUCT", "MODEL", "PROVIDER", "AGENT", "SUBSCRIBER",
    "TASK_TYPE", "TOOL", "WORKSPACE", "API_KEY", "MODEL_MAKER", "DEPARTMENT",
)
ALERT_FILTER_DIMENSIONS = GROUP_BY_DIMENSIONS


def _either(names: Sequence[str]) -> str:
    return f"{', '.join(names[:-1])} or {names[-1]}" if len(names) > 1 else names[0]


TOOL_DIMENSION_METRICS = METRIC_BUCKETS["tool_metrics"]
# ToolAlertValidator.TOOL_ALERT_TYPES and EnforceableMetricType.TOOL_EVENT_SCOPES
# (hypercurrent release/v2.29.0).
TOOL_METRIC_ALERT_TYPES = ("THRESHOLD", "CUMULATIVE_USAGE")
TOOL_METRIC_SCOPES = ("TOOL", "AGENT", "PRODUCT")
_TOOL_METRICS = " or ".join(TOOL_DIMENSION_METRICS)
# AlertFeatureFlags.TOOL_METRICS_ENABLED, and what ToolAlertValidator.requireFlagOn answers
# (HTTP 422) when it is off for the organization.
TOOL_METRICS_FLAG = "alert-tool-metrics-enabled"
TOOL_METRICS_FLAG_REFUSAL = "Alerts on tool usage are not switched on for this organization"


def refuses_tool_metrics_for_the_organization(error: Exception) -> bool:
    """Whether ``error`` is the platform's refusal of a tool rule while the organization's switch is off.

    That UnprocessableEntityException carries no code, so its message is all that
    tells it apart from the other 422s an alert write can get.
    """
    return (
        isinstance(error, ReveniumAPIError)
        and error.status_code == 422
        and error.platform_message.strip() == TOOL_METRICS_FLAG_REFUSAL
    )


_TOOL_METRICS_NOTE = (
    f"{' and '.join(TOOL_DIMENSION_METRICS)} count tool events, not AI calls: TOOL_COST is the "
    "charge of the tool calls in dollars, TOOL_CALL_COUNT how many there were. A rule on either "
    f"takes only {_either(TOOL_METRIC_ALERT_TYPES)}, on metered data (dataSource SDK), and "
    f"groups and filters only by {_either(TOOL_METRIC_SCOPES)}. Tool metrics are switched on "
    f"per organization ({TOOL_METRICS_FLAG}): where they are off, creating a tool rule, "
    "switching a rule to a tool metric or giving one its first TOOL filter is refused with "
    f"HTTP 422 \"{TOOL_METRICS_FLAG_REFUSAL}\"; a tool rule the organization already has "
    "can still be renamed, switched on or off, or have its threshold changed."
)


def _tool_scope_rule(tool_metrics: Sequence[str]) -> str:
    return (
        f"A TOOL grouping or filter works only on a {' or '.join(tool_metrics)} rule; on any "
        "other metric it is refused before the request."
    )


TOOL_SCOPE_RULE = _tool_scope_rule(TOOL_DIMENSION_METRICS)
_TOOL_METRICS_NOT_ACCEPTED = (
    f"{' and '.join(TOOL_DIMENSION_METRICS)} are not in the metric list this server accepts yet"
)
_TOOL_METRIC_EXAMPLE = (
    'create(anomaly_data={"name": "Web search spend", "alertType": "CUMULATIVE_USAGE", '
    '"metricType": "TOOL_COST", "operatorType": "GREATER_THAN", "threshold": 50, '
    '"periodDuration": "MONTHLY", "filters": [{"dimension": "TOOL", "operator": "IS", '
    '"value": "web_search"}]})\n'
    'create(anomaly_data={"name": "Tool calls per agent", "alertType": "THRESHOLD", '
    '"metricType": "TOOL_CALL_COUNT", "operatorType": "GREATER_THAN", "threshold": 1000, '
    '"periodDuration": "DAILY", "groupBy": "AGENT"})'
)


@dataclass(frozen=True)
class ToolMetricGuidance:
    """What the capabilities and the alert schema say about a rule on a tool metric."""

    note: str
    example: str
    usage_pattern: Mapping[str, Any]


_TOOL_METRIC_GUIDANCE = ToolMetricGuidance(
    note=_TOOL_METRICS_NOTE,
    example=_TOOL_METRIC_EXAMPLE,
    usage_pattern={
        "alert_types": list(TOOL_METRIC_ALERT_TYPES),
        "group_by_and_filter_dimensions": list(TOOL_METRIC_SCOPES),
        "operators": ["GREATER_THAN", "GREATER_THAN_OR_EQUAL_TO"],
        "typical_values": "TOOL_COST in dollars, TOOL_CALL_COUNT in tool calls",
        "description": _TOOL_METRICS_NOTE,
    },
)


# MakerHostFilterRules (hypercurrent release/v2.29.0): a MODEL_MAKER row takes only
# EnforcementFilterMatcher.MAKER_HOST_OPERATORS, and only ModelMaker.kt keys, matched exactly.
MODEL_MAKER_CALLER_OPERATORS = ("EQUALS", "NOT_EQUALS", FILTER_LIST_OPERATOR)
MODEL_MAKER_OPERATORS = tuple(normalize_filter_operator(name) for name in MODEL_MAKER_CALLER_OPERATORS)
MODEL_MAKER_KEYS = (
    "anthropic", "openai", "google", "xai", "meta", "mistral", "deepseek", "alibaba",
    "zhipu", "moonshot", "amazon", "cohere", "other", "unclassified",
)
MODEL_MAKER_FILTER_NOTE = (
    f"A MODEL_MAKER filter takes only {_either(MODEL_MAKER_OPERATORS)} (EQUALS and "
    "NOT_EQUALS are sent as IS and IS_NOT), and only these model maker keys, in lower "
    f"case: {', '.join(MODEL_MAKER_KEYS)}."
)

# What DepartmentAlertGate (hypercurrent) admits, written once for every text that teaches it.
DEPARTMENT_ALERT_BUDGET_SHAPE = (
    "a TOTAL_COST CUMULATIVE_USAGE budget on metered data (dataSource SDK, not PROVIDER) "
    "with a budget period and operatorType GREATER_THAN or GREATER_THAN_OR_EQUAL_TO"
)
DEPARTMENT_ALERT_FORMS = (
    "one DEPARTMENT filter on its own (the department's total), that one DEPARTMENT filter "
    "with groupBy SUBSCRIBER (split per person: each person in the department against the "
    "limit), or groupBy DEPARTMENT with no filters (each department against the limit)"
)
DEPARTMENT_ALERT_OTHER_GROUPINGS = (
    "beside a DEPARTMENT filter, groupBy may only be left out or SUBSCRIBER; any other "
    "grouping, API_KEY and CREDENTIAL included, is refused"
)
DEPARTMENT_ALERT_SWITCHES = (
    "department attribution, department budgets and department alert budgets all turned on"
)
DEPARTMENT_INCLUDE_DESCENDANTS_DEFAULT = (
    "true counts its sub-departments, false only the department itself; if you leave it "
    "out, it counts as true, so sub-departments are included"
)
# FilterValueValidation.MAX_VALUES.
FILTER_MAX_VALUES = 50

_SHORT_PERIODS = ("ONE_MINUTE", "FIVE_MINUTES", "TEN_MINUTES")

# The contract lists THIRTY_DAYS ahead of DAILY.
_LISTED_AFTER = {"THIRTY_DAYS": "MONTHLY"}


def periods_for(alert_type: Optional[str], data_source: Optional[str]) -> FrozenSet[str]:
    """The flat `period` values an alert of this type and data source can take."""
    if alert_type == "CUMULATIVE_USAGE":
        return _BUDGET_PERIODS
    if data_source == "PROVIDER":
        return _PROVIDER_WINDOW_PERIODS
    return frozenset(accepted_period_durations())


def ordered_periods_for(alert_type: Optional[str], data_source: Optional[str]) -> List[str]:
    """periods_for in the contract's order, THIRTY_DAYS after MONTHLY, for naming the valid values."""
    return _in_order(periods_for(alert_type, data_source))


def platform_periods_for(alert_type: Optional[str], data_source: Optional[str]) -> List[str]:
    """The periodDuration values a new alert of this type and data source can take.

    In the contract's order, THIRTY_DAYS after MONTHLY.
    """
    if provider_refuses_alert_type(alert_type, data_source):
        return []
    return ordered_periods_for(str(alert_type or "").upper(), str(data_source or "").upper())


def periods_by_alert_type_and_data_source() -> Dict[str, Dict[str, List[str]]]:
    """platform_periods_for for every alert type and data source that takes a period."""
    return {
        alert_type: {
            data_source: periods
            for data_source in DATA_SOURCES
            if (periods := platform_periods_for(alert_type, data_source))
        }
        for alert_type in ALERT_TYPES
    }


def provider_refuses_alert_type(alert_type: Optional[str], data_source: Optional[str]) -> bool:
    """Whether the platform refuses this alert type on a provider-sourced alert."""
    alert_type = str(alert_type or "").upper()
    return _is_provider(data_source) and bool(alert_type) and alert_type not in PROVIDER_ALERT_TYPES


def _is_provider(data_source: Any) -> bool:
    return str(data_source or "").upper() == "PROVIDER"


@dataclass(frozen=True)
class RuleBreach:
    """What a platform rule refuses, worded for the caller."""

    field: str
    value: Any
    message: str
    suggestions: Tuple[str, ...] = ()
    examples: Optional[Dict[str, Any]] = None
    accepted: Tuple[str, ...] = ()


Check = Callable[[Mapping[str, Any], Optional[Mapping[str, Any]]], Optional[RuleBreach]]


@dataclass(frozen=True)
class PlatformRule:
    """One rule the platform enforces when an AI anomaly is created or updated."""

    name: str
    platform_source: str
    reads: FrozenSet[str]
    check: Check


def _filter_rows(alert: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    rows = alert.get("filters")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, Mapping) and "dimension" in row]


def _check_alert_type(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    alert_type = alert.get("alertType")
    if alert_type is None or alert_type in ALERT_TYPES:
        return None
    return RuleBreach(
        "alertType",
        alert_type,
        f"alertType {alert_type} is not an alert type the platform has; "
        f"use {_either(ALERT_TYPES)}, in capitals",
        (f"Send alertType as one of: {', '.join(ALERT_TYPES)}",),
        accepted=ALERT_TYPES,
    )


def _check_data_source(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    # A null dataSource is absent: the platform stores it as SDK.
    data_source = alert.get("dataSource")
    if data_source is None or data_source in DATA_SOURCES:
        return None
    return RuleBreach(
        "dataSource",
        data_source,
        f"dataSource {data_source!r} is not a data source the platform accepts; "
        f"use {_either(DATA_SOURCES)}, in capitals",
        (f"Send dataSource as one of: {', '.join(DATA_SOURCES)}",),
        accepted=DATA_SOURCES,
    )


@lru_cache(maxsize=1)
def platform_metric_types() -> Tuple[str, ...]:
    """AIAlertMetricType as the generated contract lists it; getMetricType refuses any other name.

    Imported on first use, as ``accepted_period_durations`` does, so loading this module
    does not load the generated models.
    """
    from ..generated.hypercurrent_models import MetricType  # noqa: PLC0415

    return tuple(member.value for member in MetricType)


def _check_metric(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    metric = alert.get("metricType")
    accepted = platform_metric_types()
    if metric is None or metric in accepted:
        return None
    return RuleBreach(
        "metricType",
        metric,
        f"metricType {metric} is not a metric the platform has",
        (f"Send metricType as one of: {', '.join(accepted)}",),
        accepted=accepted,
    )


def _check_operator(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    operator = alert.get("operatorType")
    if operator is None or operator in ACCEPTED_OPERATORS:
        return None
    if operator in REJECTED_OPERATORS:
        message = rejected_operator_message(operator)
    else:
        message = f"operatorType {operator} is not an operator the platform accepts"
    return RuleBreach(
        "operatorType",
        operator,
        message,
        (f"Use one of: {', '.join(ACCEPTED_OPERATORS)}",),
        accepted=ACCEPTED_OPERATORS,
    )


def _check_operator_for_alert_type(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    operator, alert_type = alert.get("operatorType"), alert.get("alertType")
    allowed = OPERATORS_BY_ALERT_TYPE.get(str(alert_type))
    if operator not in ACCEPTED_OPERATORS or allowed is None or operator in allowed:
        return None
    return RuleBreach(
        "operatorType",
        operator,
        f"Operator {operator} is not supported for a {alert_type} alert; "
        f"it accepts only {', '.join(allowed)}",
        (f"Use one of: {', '.join(allowed)}",),
        accepted=allowed,
    )


def _blank(value: Any) -> bool:
    return value is None or not str(value).strip()


def _check_persist_period(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    persist = alert.get("triggerAfterPersistsDuration")
    if _blank(persist) or persist in TRACKING_PERIODS:
        return None
    return RuleBreach(
        "triggerAfterPersistsDuration",
        persist,
        f"triggerAfterPersistsDuration {persist} is not a period the platform has",
        (f"Use one of: {', '.join(TRACKING_PERIODS)}, or leave it out",),
        accepted=TRACKING_PERIODS,
    )


def _check_persist_on_relative_change(
    alert: Mapping[str, Any], stored: Optional[Mapping[str, Any]]
) -> Optional[RuleBreach]:
    persist = alert.get("triggerAfterPersistsDuration")
    if alert.get("alertType") != "RELATIVE_CHANGE" or _blank(persist):
        return None
    if stored and stored.get("alertType") == "RELATIVE_CHANGE" and (
        stored.get("triggerAfterPersistsDuration") == persist
    ):
        return None
    return RuleBreach(
        "triggerAfterPersistsDuration",
        persist,
        "triggerAfterPersistsDuration is not supported on RELATIVE_CHANGE alerts",
        ("Leave triggerAfterPersistsDuration out of a RELATIVE_CHANGE alert",),
    )


def _check_period(
    alert: Mapping[str, Any], stored: Optional[Mapping[str, Any]]
) -> Optional[RuleBreach]:
    period = alert.get("periodDuration")
    alert_type, data_source = alert.get("alertType"), alert.get("dataSource")
    if not period or provider_refuses_alert_type(alert_type, data_source):
        return None
    allowed = platform_periods_for(alert_type, data_source)
    if _keeps_stored_budget_period(alert, stored):
        # update() starts a budget's calendar period only when the period changes.
        allowed = platform_periods_for("THRESHOLD", None)
    if period in allowed:
        return None
    listed = ", ".join(allowed)
    return RuleBreach(
        "periodDuration",
        period,
        _period_refusal(period, alert_type, data_source, listed),
        (f"Use one of: {listed}",),
        {"valid_period_durations": allowed},
        accepted=tuple(allowed),
    )


def _keeps_stored_budget_period(
    alert: Mapping[str, Any], stored: Optional[Mapping[str, Any]]
) -> bool:
    return (
        stored is not None
        and alert.get("alertType") == "CUMULATIVE_USAGE"
        and not _is_provider(alert.get("dataSource"))
        and alert.get("periodDuration") == stored.get("periodDuration")
    )


def _period_refusal(period: Any, alert_type: Any, data_source: Any, listed: str) -> str:
    alert_type = str(alert_type or "").upper()
    if alert_type == "CUMULATIVE_USAGE":
        return (
            f"periodDuration {period} is not supported for a CUMULATIVE_USAGE (budget) alert; "
            f"use one of {listed}"
        )
    if _is_provider(data_source):
        return (
            f"periodDuration {period} is not supported for a provider-sourced "
            f"(dataSource PROVIDER) {alert_type or 'THRESHOLD'} alert; use one of {listed}"
        )
    if str(period).upper() == "TWENTY_FOUR_HOURS":
        return (
            f"periodDuration {period} is not a tracking period the platform recognises; "
            "use DAILY for a day"
        )
    if period in _SHORT_PERIODS:
        return f"periodDuration {period} is not supported by the platform; use FIFTEEN_MINUTES or longer"
    return (
        f"periodDuration {period} is not a tracking period the platform recognises; "
        f"use one of {listed}"
    )


# The platform binds threshold as a BigDecimal, which reads a decimal number with digits
# on at least one side of the point (".5" and "5." included): "1_000", "NaN" and
# "Infinity" parse in Python but the platform refuses them.
_JSON_NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")


def threshold_number(value: Any) -> Optional[float]:
    """The finite number a threshold stands for, or None when the platform cannot read it."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and _JSON_NUMBER.fullmatch(value.strip()):
        value = float(value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


THRESHOLD_FLOOR_REFUSAL = "Invalid threshold value: {}; use a number, zero or more"


def refuse_negative_threshold(threshold: Any) -> None:
    """Refuse a threshold below zero, the floor create_threshold_alert has always applied.

    The platform stores a negative threshold as sent, and a cost rule at -$1.00 fires
    on every evaluation, so every write path holds the same floor.
    """
    number = threshold_number(threshold)
    if number is None or number >= 0:
        return
    raise create_structured_validation_error(
        message=THRESHOLD_FLOOR_REFUSAL.format(_plain_number(number)),
        field="threshold",
        value=threshold,
        suggestions=[
            "Provide a numeric threshold value, zero or more",
            "Use the operator for direction: LESS_THAN fires below the threshold",
        ],
    )


def _plain_number(number: float) -> str:
    """A number as a caller writes it, so -1 and -1.0 read the same on every path."""
    return str(int(number)) if number.is_integer() else str(number)


def _check_threshold(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    if "threshold" not in alert:
        return None
    threshold = alert["threshold"]
    if threshold_number(threshold) is not None:
        return None
    return RuleBreach("threshold", threshold, "threshold must be a number", ("Send threshold as a number",))


def _check_filter_dimensions(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    for row in _filter_rows(alert):
        dimension = str(row["dimension"]).upper()
        if dimension in ALERT_FILTER_DIMENSIONS:
            continue
        return RuleBreach(
            "filters",
            row["dimension"],
            f"filter dimension {row['dimension']} is not supported for AI alerts",
            (f"Filter on one of: {', '.join(ALERT_FILTER_DIMENSIONS)}",),
            accepted=ALERT_FILTER_DIMENSIONS,
        )
    return None


def _check_filter_operators(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    for row in _filter_rows(alert):
        if normalize_filter_operator(row.get("operator")) in FILTER_OPERATORS:
            continue
        return RuleBreach(
            "filters",
            row.get("operator"),
            f"filter operator {row.get('operator')} is not one the platform accepts",
            (f"Use one of: {', '.join(FILTER_OPERATORS)}",),
        )
    return None


def _check_filter_list_values(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    for row in _filter_rows(alert):
        if normalize_filter_operator(row.get("operator")) != FILTER_LIST_OPERATOR:
            continue
        values = row.get("values")
        if not isinstance(values, list) or not values:
            message = "filter values is required and must not be empty when operator is IN"
        elif len(values) > FILTER_MAX_VALUES:
            message = f"filter values supports at most {FILTER_MAX_VALUES} entries"
        elif any(_blank(entry) for entry in values):
            message = "filter values entries must not be blank"
        elif any("\n" in str(entry) or "\r" in str(entry) for entry in values):
            message = "filter values entries must not contain line breaks"
        else:
            continue
        return RuleBreach("values", values, message, (FILTER_IN_OPERATOR_NOTE,))
    return None


def _check_filter_scalar_value(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    for row in _filter_rows(alert):
        if normalize_filter_operator(row.get("operator")) == FILTER_LIST_OPERATOR:
            continue
        if row.get("values"):
            message = "filter values is only valid with the IN operator"
        elif row.get("value") is None:
            message = "filter value is required"
        else:
            continue
        return RuleBreach("filters", row, message, (FILTER_IN_OPERATOR_NOTE,))
    return None


def _check_model_maker_rows(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    for row in _filter_rows(alert):
        if str(row["dimension"]).upper() != "MODEL_MAKER":
            continue
        operator = normalize_filter_operator(row.get("operator"))
        if operator not in MODEL_MAKER_OPERATORS:
            return RuleBreach(
                "filters",
                row.get("operator"),
                f"MODEL_MAKER accepts only {_either(MODEL_MAKER_OPERATORS)}; got {row.get('operator')}",
                (MODEL_MAKER_FILTER_NOTE,),
                accepted=MODEL_MAKER_OPERATORS,
            )
        unlisted = next((key for key in _model_maker_keys(row, operator) if key not in MODEL_MAKER_KEYS), None)
        if unlisted is not None:
            return RuleBreach(
                "filters",
                unlisted,
                f"{unlisted!r} is not a MODEL_MAKER value; use one of {', '.join(MODEL_MAKER_KEYS)}",
                (MODEL_MAKER_FILTER_NOTE,),
                accepted=MODEL_MAKER_KEYS,
            )
    return None


def _model_maker_keys(row: Mapping[str, Any], operator: str) -> List[str]:
    if operator == FILTER_LIST_OPERATOR:
        return [str(entry) for entry in row.get("values") or [] if not _blank(entry)]
    value = row.get("value")
    return [] if value is None else [str(value)]


def _check_group_by(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    group_by = alert.get("groupBy")
    if group_by is None or group_by in GROUP_BY_DIMENSIONS:
        return None
    return RuleBreach(
        "groupBy",
        group_by,
        f"groupBy {group_by!r} is not a dimension the platform has",
        (f"Use one of: {', '.join(GROUP_BY_DIMENSIONS)}, or leave groupBy out",),
        accepted=GROUP_BY_DIMENSIONS,
    )


def _counts_tool_events(alert: Mapping[str, Any]) -> bool:
    return alert.get("metricType") in TOOL_DIMENSION_METRICS


def _filter_dimensions(alert: Mapping[str, Any]) -> List[str]:
    return [str(row["dimension"]).upper() for row in _filter_rows(alert)]


def _accepted_tool_metrics() -> List[str]:
    return [metric for metric in TOOL_DIMENSION_METRICS if metric in platform_metric_types()]


def advertised_metrics(metrics: Iterable[str]) -> List[str]:
    """``metrics`` in order, less any tool metric the metric list does not accept."""
    accepted = _accepted_tool_metrics()
    return [metric for metric in metrics if metric not in TOOL_DIMENSION_METRICS or metric in accepted]


def advertised_metric_types() -> List[str]:
    """The ``MetricType`` names a capability, schema or summary answer publishes."""
    return advertised_metrics(metric.value for metric in MetricType)


def tool_metric_guidance() -> Optional[ToolMetricGuidance]:
    """The tool-rule guidance while every tool metric is accepted, else ``None``."""
    if len(_accepted_tool_metrics()) == len(TOOL_DIMENSION_METRICS):
        return _TOOL_METRIC_GUIDANCE
    return None


def tool_dimension_note() -> str:
    usable = _accepted_tool_metrics()
    if usable:
        return _tool_scope_rule(usable)
    return (
        f"{TOOL_SCOPE_RULE} {_TOOL_METRICS_NOT_ACCEPTED}, so a TOOL rule can be neither "
        "created nor updated through the MCP."
    )


def _tool_scope_remedy(on_a_tool_metric: str, without_tool: str) -> str:
    usable = _accepted_tool_metrics()
    if usable:
        return f"{on_a_tool_metric} on a {' or '.join(usable)} rule, or {without_tool}"
    return f"{_TOOL_METRICS_NOT_ACCEPTED}, so {without_tool}"


def _check_tool_scope_on_ai_metric(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    if _counts_tool_events(alert):
        return None
    if alert.get("groupBy") == "TOOL":
        return RuleBreach(
            "groupBy",
            "TOOL",
            f"TOOL is supported as an alert groupBy only on a {_TOOL_METRICS} alert",
            (_tool_scope_remedy("Group by TOOL", "leave groupBy out"),),
        )
    if "TOOL" in _filter_dimensions(alert):
        return RuleBreach(
            "filters",
            "TOOL",
            f"A TOOL filter is supported only on a {_TOOL_METRICS} alert",
            (_tool_scope_remedy("Filter by TOOL", "send filters without it"),),
        )
    return None


def _check_tool_metric_alert_type(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    alert_type = alert.get("alertType")
    if not _counts_tool_events(alert) or alert_type is None or alert_type in TOOL_METRIC_ALERT_TYPES:
        return None
    return RuleBreach(
        "alertType",
        alert_type,
        f"{alert['metricType']} supports only {' and '.join(TOOL_METRIC_ALERT_TYPES)} alerts",
        (f"Use alertType {_either(TOOL_METRIC_ALERT_TYPES)} for a tool metric",),
        accepted=TOOL_METRIC_ALERT_TYPES,
    )


def _check_tool_metric_filters(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    if not _counts_tool_events(alert):
        return None
    outside = next((name for name in _filter_dimensions(alert) if name not in TOOL_METRIC_SCOPES), None)
    if outside is None:
        return None
    return RuleBreach(
        "filters",
        outside,
        f"{alert['metricType']} alerts can filter only by {', '.join(TOOL_METRIC_SCOPES)}; got {outside}",
        (f"Filter a tool metric on {_either(TOOL_METRIC_SCOPES)} only",),
        accepted=TOOL_METRIC_SCOPES,
    )


def _check_tool_metric_group_by(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    group_by = alert.get("groupBy")
    if not _counts_tool_events(alert) or group_by is None or group_by in TOOL_METRIC_SCOPES:
        return None
    return RuleBreach(
        "groupBy",
        group_by,
        f"Alerts on tool usage support grouping only by {', '.join(TOOL_METRIC_SCOPES)}; got {group_by}",
        (f"Group a tool metric by {_either(TOOL_METRIC_SCOPES)}, or leave groupBy out",),
        accepted=TOOL_METRIC_SCOPES,
    )


def _check_quality_rate(alert: Mapping[str, Any], stored: Any) -> Optional[RuleBreach]:
    if _keeps_stored_unread_floor(alert, stored):
        alert = {key: value for key, value in alert.items() if key != "minSampleCount"}
    violation = check_metric_rules(alert)
    if violation is None:
        return None
    return RuleBreach(violation.field, violation.value, violation.message, (violation.suggestion,))


def _keeps_stored_unread_floor(alert: Mapping[str, Any], stored: Any) -> bool:
    """Whether an update leaves alone a minSampleCount the alert stores off QUALITY_RATE.

    The platform stores such a value and never reads it, so an update that does not
    change it (a rename) is not refused for it; setting or changing one still is.
    """
    if not stored or stored.get("minSampleCount") is None:
        return False
    return (
        stored.get("minSampleCount") == alert.get("minSampleCount")
        and not is_quality_rate(stored.get("metricType"))
        and not is_quality_rate(alert.get("metricType"))
    )


def _check_provider_alert_type(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    alert_type = alert.get("alertType")
    if not provider_refuses_alert_type(alert_type, alert.get("dataSource")):
        return None
    return RuleBreach(
        "alertType",
        alert_type,
        f"alertType {alert_type} cannot have dataSource PROVIDER: "
        f"a provider-sourced alert takes {_either(PROVIDER_ALERT_TYPES)} only",
        (
            f"Use alertType {_either(PROVIDER_ALERT_TYPES)} with dataSource PROVIDER",
            f"Use dataSource SDK for a {alert_type} alert",
        ),
        accepted=PROVIDER_ALERT_TYPES,
    )


def _check_provider_operator(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    operator = alert.get("operatorType")
    if not _is_provider(alert.get("dataSource")) or operator not in CHANGE_OPERATORS:
        return None
    return RuleBreach(
        "operatorType",
        operator,
        f"Provider alerts support only comparison operators; got {operator}",
        (f"Use one of: {', '.join(COMPARISON_OPERATORS)}",),
        accepted=COMPARISON_OPERATORS,
    )


def _check_provider_metric(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    metric = alert.get("metricType")
    if not _is_provider(alert.get("dataSource")) or metric is None or metric in PROVIDER_METRICS:
        return None
    return RuleBreach(
        "metricType",
        metric,
        f"metricType {metric} is not supported for provider alerts: "
        f"a provider-sourced alert takes {_either(PROVIDER_METRICS)} only",
        (
            f"Use metricType {_either(PROVIDER_METRICS)} with dataSource PROVIDER",
            f"Use dataSource SDK for a {metric} alert",
        ),
        accepted=PROVIDER_METRICS,
    )


def _check_provider_filter_dimensions(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    if not _is_provider(alert.get("dataSource")):
        return None
    for row in _filter_rows(alert):
        dimension = row["dimension"]
        if str(dimension).upper() in PROVIDER_FILTER_DIMENSIONS:
            continue
        return RuleBreach(
            "filters",
            dimension,
            f"filter dimension {dimension} is not supported for provider alerts: "
            f"a provider-sourced alert filters on {_either(PROVIDER_FILTER_DIMENSIONS)} only",
            (
                f"Filter a provider alert on {_either(PROVIDER_FILTER_DIMENSIONS)}",
                f"Use dataSource SDK for a {dimension} filter",
            ),
            accepted=PROVIDER_FILTER_DIMENSIONS,
        )
    return None


def _check_provider_group_by(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    group_by = alert.get("groupBy")
    if not _is_provider(alert.get("dataSource")) or group_by is None:
        return None
    if group_by in PROVIDER_FILTER_DIMENSIONS:
        return None
    return RuleBreach(
        "groupBy",
        group_by,
        f"Provider alerts support grouping only by {', '.join(PROVIDER_FILTER_DIMENSIONS)}; "
        f"got {group_by}",
        (f"Group a provider alert by {_either(PROVIDER_FILTER_DIMENSIONS)}, or leave groupBy out",),
        accepted=PROVIDER_FILTER_DIMENSIONS,
    )


_PERCENT_SETTING_ON = ("true", "1", "yes")
_PERCENT_OPERATOR_FOR = {"INCREASES_BY": "PERCENT_INCREASE", "DECREASES_BY": "PERCENT_DECREASE"}


_Setting = TypeVar("_Setting")


def percent_setting_is_on(value: Any) -> bool:
    """Whether a percent setting, sent as a boolean or as text, is on."""
    if isinstance(value, bool):
        return value
    return str(value).lower() in _PERCENT_SETTING_ON


PERCENT_SETTING_SPELLINGS = ("isPercentage", "is_percentage")


def read_percent_setting(value: Any, field: str) -> Optional[bool]:
    """The one reader of a percent setting a caller sent; None means it was not given."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if not text:
            return None
        if text in ("true", "false"):
            return text == "true"
    raise create_structured_validation_error(
        message=f"{field} must be true or false, got {value!r}",
        field=field,
        value=value,
        suggestions=["Send true or false; true is for a percentage threshold such as an error rate"],
    )


def with_percent_settings_read(place: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    """A copy of ``place`` whose percent settings are booleans, or absent when not given."""
    read = dict(place)
    for name in PERCENT_SETTING_SPELLINGS:
        if name not in read:
            continue
        setting = read_percent_setting(read[name], prefix + name)
        if setting is None:
            del read[name]
        else:
            read[name] = setting
    return read


def agreed_percent_setting(
    named: Sequence[Tuple[str, Optional[_Setting]]], outcome: str
) -> Optional[_Setting]:
    """The percent setting every named place gives, None when none does; refuses a disagreement."""
    given = [(field, value) for field, value in named if value is not None]
    if not given:
        return None
    first_field, first = given[0]
    for field, value in given[1:]:
        if percent_setting_is_on(value) != percent_setting_is_on(first):
            raise create_structured_validation_error(
                message=(
                    f"{first_field} '{first}' and {field} '{value}' disagree; "
                    f"send one of them. Nothing was {outcome}."
                ),
                field=first_field,
                value=first,
            )
    return first


def percent_setting_on_an_amount(alert: Mapping[str, Any]) -> bool:
    """Whether the percent setting is on for a threshold the platform compares as an amount."""
    return (
        percent_setting_is_on(alert.get("isPercentage"))
        and bool(alert.get("metricType"))
        and bool(alert.get("operatorType"))
        and threshold_number(alert.get("threshold")) is not None
        and not threshold_is_percentage(alert)
    )


def _written_threshold(alert: Mapping[str, Any]) -> str:
    return _plain_number(cast(float, threshold_number(alert["threshold"])))


def _worded_amount(alert: Mapping[str, Any]) -> str:
    """What an amount threshold stands for, such as "$5.00" or "a change of 20"."""
    metric = alert["metricType"]
    money = is_money_metric(metric)
    figure = (
        format_alert_value(cast(float, threshold_number(alert["threshold"])), metric)
        if money
        else _written_threshold(alert)
    )
    if str(alert["operatorType"]).upper() in _PERCENT_OPERATOR_FOR:
        return f"a change of {figure}"
    return figure if money else f"an amount of {figure}"


def _amount_meaning(alert: Mapping[str, Any]) -> str:
    return f"{_written_threshold(alert)} on {alert['metricType']} means {_worded_amount(alert)}"


OPEN_FIRING_CLOSED = "Any open firing of this alert is closed by this change."


def percent_setting_turned_off_note(alert: Mapping[str, Any]) -> Optional[str]:
    """What a write says when it turns off a percent setting left on an amount."""
    if not percent_setting_on_an_amount(alert):
        return None
    sentences = [f"The percent setting was turned off: {_amount_meaning(alert)}."]
    percent_operator = _PERCENT_OPERATOR_FOR.get(str(alert["operatorType"]).upper())
    if percent_operator:
        sentences.append(f"For a percentage change, use the {percent_operator} operator.")
    return " ".join([*sentences, OPEN_FIRING_CLOSED])


def without_percent_setting_on_an_amount(alert: Mapping[str, Any]) -> Dict[str, Any]:
    if not percent_setting_on_an_amount(alert):
        return dict(alert)
    return {**alert, "isPercentage": False}


def _percentage_change_advice(alert: Mapping[str, Any]) -> str:
    if _is_provider(alert.get("dataSource")) or _counts_tool_events(alert):
        return ""
    return (
        "For a percentage change from one period to the next, use a RELATIVE_CHANGE alert with "
        "PERCENT_INCREASE or PERCENT_DECREASE. "
    )


def _check_percent_setting(alert: Mapping[str, Any], _stored: Any) -> Optional[RuleBreach]:
    if not percent_setting_on_an_amount(alert):
        return None
    operator = str(alert["operatorType"]).upper()
    asked = f"You asked for {_written_threshold(alert)}%, but {_amount_meaning(alert)}."
    percent_operator = _PERCENT_OPERATOR_FOR.get(operator)
    if percent_operator:
        message = (
            f"{operator} compares an amount, such as dollars, not a percentage. {asked} "
            f"Use {percent_operator} for a percentage change, or send isPercentage false if you "
            f"mean {_worded_amount(alert)}."
        )
    else:
        message = (
            f"The limit is an amount, such as dollars, not a percentage. {asked} "
            "Send the amount you want: for a share of a budget, work it out first "
            f"(5% of 1,000 is 50). {_percentage_change_advice(alert)}"
            f"Send isPercentage false only if you mean {_worded_amount(alert)}."
        )
    return RuleBreach(
        "isPercentage",
        alert["isPercentage"],
        message,
        ("State the amount you want as the threshold, such as dollars for a cost metric",),
    )


_SERVICE = "AIAnomalyService.kt"
_REGISTRY = "AlertCapabilityRegistry.kt validate()"
_FILTERS = "AIAnomalyFilterService.parseFilters / FilterValueValidation.kt"
_FILTER_FIELDS = frozenset({"filters"})
_TOOL_VALIDATOR = "ToolAlertValidator.validate"

# Every rule platform-rules.md lists that the server can check without live data, in the
# order the refusal is reported. `reads` names the fields each rule looks at.
PLATFORM_ALERT_RULES: Tuple[PlatformRule, ...] = (
    PlatformRule("alert type is known", f"{_SERVICE} getAlertType", frozenset({"alertType"}), _check_alert_type),
    PlatformRule("data source is known", "AlertDataSource enum (AIAnomaly.kt)", frozenset({"dataSource"}), _check_data_source),
    PlatformRule(
        "provider alert type", f"{_REGISTRY} SUPPORTED_ALERT_TYPES",
        frozenset({"alertType", "dataSource"}), _check_provider_alert_type,
    ),
    PlatformRule("metric is known", f"{_SERVICE} getMetricType", frozenset({"metricType"}), _check_metric),
    PlatformRule(
        "provider metric", f"{_REGISTRY} PROVIDER_METRICS",
        frozenset({"metricType", "dataSource"}), _check_provider_metric,
    ),
    PlatformRule("filter dimension is known", _FILTERS, _FILTER_FIELDS, _check_filter_dimensions),
    PlatformRule(
        "provider filter dimension", f"{_REGISTRY} filter types",
        frozenset({"filters", "dataSource"}), _check_provider_filter_dimensions,
    ),
    PlatformRule("filter operator is known", "Operator enum (Operator.kt)", _FILTER_FIELDS, _check_filter_operators),
    PlatformRule("IN filter values", f"{_FILTERS} requireInValues", _FILTER_FIELDS, _check_filter_list_values),
    PlatformRule("scalar filter value", f"{_FILTERS} requireScalarValue", _FILTER_FIELDS, _check_filter_scalar_value),
    PlatformRule(
        "model maker filter row", "MakerHostFilterRules requireOperator, requireListed",
        _FILTER_FIELDS, _check_model_maker_rows,
    ),
    PlatformRule(
        "period by alert type and data source",
        f"{_SERVICE} getTrackingPeriod, BudgetAccumulationWindowService.periodStart, {_REGISTRY} periodsFor",
        frozenset({"periodDuration", "alertType", "dataSource"}), _check_period,
    ),
    PlatformRule("operator is accepted", f"{_SERVICE} getOperator ACCEPTED_OPERATORS", frozenset({"operatorType"}), _check_operator),
    PlatformRule(
        "operator by alert type", f"{_SERVICE} acceptedOperatorsFor",
        frozenset({"operatorType", "alertType"}), _check_operator_for_alert_type,
    ),
    PlatformRule(
        "provider operator", f"{_REGISTRY} CHANGE_OPERATORS",
        frozenset({"operatorType", "dataSource"}), _check_provider_operator,
    ),
    PlatformRule("threshold is a number", "AIAnomalyResource.threshold (BigDecimal)", frozenset({"threshold"}), _check_threshold),
    PlatformRule(
        "persist period is known", "AIAnomalyResource EmptyStringToNullDeserializer",
        frozenset({"triggerAfterPersistsDuration"}), _check_persist_period,
    ),
    PlatformRule(
        "no persist period on relative change", f"{_SERVICE} refusePersistForOnChangeAlert",
        frozenset({"triggerAfterPersistsDuration", "alertType"}), _check_persist_on_relative_change,
    ),
    PlatformRule("groupBy is a dimension", "AIAnomalyResource.groupBy (Dimension)", frozenset({"groupBy"}), _check_group_by),
    PlatformRule(
        "provider groupBy", f"{_REGISTRY} PROVIDER_DIMENSIONS",
        frozenset({"groupBy", "dataSource"}), _check_provider_group_by,
    ),
    PlatformRule(
        "TOOL scope needs a tool metric", f"{_TOOL_VALIDATOR} refuseToolScopeOnAiMetric",
        frozenset({"metricType", "groupBy", "filters"}), _check_tool_scope_on_ai_metric,
    ),
    PlatformRule(
        "tool metric alert type", f"{_TOOL_VALIDATOR} TOOL_ALERT_TYPES",
        frozenset({"metricType", "alertType"}), _check_tool_metric_alert_type,
    ),
    PlatformRule(
        "tool metric filter dimension", f"{_TOOL_VALIDATOR} TOOL_EVENT_SCOPES",
        frozenset({"metricType", "filters"}), _check_tool_metric_filters,
    ),
    PlatformRule(
        "tool metric groupBy", f"{_REGISTRY} groupableDimensions (TOOL_EVENT_SCOPES)",
        frozenset({"metricType", "groupBy"}), _check_tool_metric_group_by,
    ),
    PlatformRule(
        "QUALITY_RATE rule",
        f"{_SERVICE} validateQualityRateRule (minSampleCount off QUALITY_RATE: stricter than the platform)",
        frozenset({"metricType", "alertType", "groupBy", "filters", "minSampleCount"}), _check_quality_rate,
    ),
    PlatformRule(
        "percent setting on an amount",
        "AIAnomaly.condition() and AIAlertMonitor.PERCENT_CHANGE_OPERATORS "
        "(INCREASES_BY and DECREASES_BY: stricter than the platform)",
        frozenset({"isPercentage", "metricType", "operatorType"}), _check_percent_setting,
    ),
)


def _first_breach(
    alert: Mapping[str, Any], stored: Optional[Mapping[str, Any]]
) -> Optional[Tuple[PlatformRule, RuleBreach]]:
    for rule in PLATFORM_ALERT_RULES:
        breach = rule.check(alert, stored)
        if breach is not None:
            return rule, breach
    return None


def platform_rule_breach(
    alert: Mapping[str, Any], stored: Optional[Mapping[str, Any]] = None
) -> Optional[RuleBreach]:
    """The first platform rule `alert` breaks; `stored` is the alert an update starts from."""
    found = _first_breach(alert, stored)
    return found[1] if found else None


def refuse_platform_rule_breach(alert: Mapping[str, Any]) -> None:
    """Refuse, before anything is sent, an alert the platform would refuse on create."""
    _raise_breach(platform_rule_breach(alert))


def refuse_update_rule_breach(
    merged: Mapping[str, Any], stored: Mapping[str, Any], moved: Iterable[str]
) -> None:
    """Refuse an update the platform would refuse; it checks the whole merged alert every time.

    A breach of a rule whose fields the update did not move is a value the alert
    already stores, so the refusal names it and asks for an accepted value in the
    same update.
    """
    found = _first_breach(merged, stored)
    if found is None:
        return
    rule, breach = found
    if not rule.reads & frozenset(moved):
        breach = _stored_value_breach(breach)
    _raise_breach(breach)


def stored_alert_refusal(
    body: Mapping[str, Any], stored: Mapping[str, Any], action: str
) -> Optional[RuleBreach]:
    """The first platform rule `body` breaks when `action` resends the stored alert.

    No rule reads `enabled`, so every breach is a value the alert already stores, and
    the remedy is an update before the alert can be switched.
    """
    found = _first_breach(body, stored)
    if found is None:
        return None
    return _stored_value_breach(found[1], f"in an update before you {action} this alert")


def refuse_stored_alert_rule_breach(
    body: Mapping[str, Any], stored: Mapping[str, Any], action: str
) -> None:
    """Refuse, before anything is sent, resending a stored alert the platform would refuse."""
    _raise_breach(stored_alert_refusal(body, stored, action))


def _stored_value_breach(breach: RuleBreach, remedy: str = "in this update") -> RuleBreach:
    field = "filters" if breach.field == "values" else breach.field
    if breach.accepted:
        fix = f"include {field} with one of {', '.join(breach.accepted)} {remedy}"
    else:
        fix = f"change {field} {remedy}"
    return RuleBreach(
        field,
        breach.value,
        f"This alert's stored {field} {breach.value} is no longer accepted; {fix}. "
        f"{breach.message}",
        (fix[0].upper() + fix[1:], *breach.suggestions),
        breach.examples,
        breach.accepted,
    )


def _raise_breach(breach: Optional[RuleBreach]) -> None:
    if breach is None:
        return
    raise create_structured_validation_error(
        message=breach.message,
        field=breach.field,
        value=breach.value,
        suggestions=list(breach.suggestions),
        examples=breach.examples,
    )


def refuse_unknown_data_source(alert_fields: Mapping[str, Any]) -> None:
    """Refuse a dataSource other than SDK, PROVIDER or null."""
    _raise_breach(_check_data_source(alert_fields, None))


def _in_order(periods: FrozenSet[str]) -> List[str]:
    contract = accepted_period_durations()

    def position(name: str) -> Tuple[int, bool]:
        anchor = _LISTED_AFTER.get(name, name)
        if anchor not in contract:
            anchor = name
        return contract.index(anchor), anchor != name

    return sorted((name for name in contract if name in periods), key=position)


def resolve_flat_period(
    period: Any,
    alert_type: Optional[str],
    data_source: Optional[str],
    outcome: str,
    field: str = "period",
    given: Any = None,
) -> str:
    """The platform's periodDuration for a flat period field, or a refusal naming the valid ones.

    ``outcome`` is the past tense of the write, "created" or "updated".
    """
    allowed = periods_for(alert_type, data_source)
    candidate = str(period).strip().upper().replace(" ", "_").replace("-", "_")
    if candidate in allowed:
        return candidate
    valid = ordered_periods_for(alert_type, data_source)
    quoted = period if given is None else given
    raise create_structured_validation_error(
        message=(
            f"{field} '{quoted}' is not valid for a {alert_type or 'this'} alert; "
            f"use one of {', '.join(valid)}. Nothing was {outcome}."
        ),
        field=field,
        value=quoted,
        suggestions=[
            f"Send {field} as one of: {', '.join(name.lower() for name in valid)}",
        ],
    )


@dataclass(frozen=True)
class NamedPeriod:
    """A period field the caller sent, and the periodDuration it stands for."""

    field: str
    given: Any
    period_duration: str


def agreed_period(named: Sequence[NamedPeriod], outcome: str) -> Optional[str]:
    """The periodDuration every named field stands for, None when none is named; refuses a disagreement."""
    if not named:
        return None
    first = named[0]
    for other in named[1:]:
        if other.period_duration != first.period_duration:
            raise create_structured_validation_error(
                message=(
                    f"{first.field} '{first.given}' and {other.field} '{other.given}' disagree; "
                    f"send one of them. Nothing was {outcome}."
                ),
                field=first.field,
                value=first.given,
            )
    return first.period_duration


_FILTER_ROW_KEYS = ("dimension", "operator", "value", "values")


def _normalized_filters(rows: Any) -> Any:
    if rows is None:
        return []
    if not isinstance(rows, list):
        return rows
    normalized = [
        {key: row[key] for key in _FILTER_ROW_KEYS if row.get(key) not in (None, [])}
        if isinstance(row, dict)
        else row
        for row in rows
    ]
    return sorted(normalized, key=repr)


def _normalized(field: str, value: Any) -> Any:
    if field == "threshold":
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    if field == "filters":
        return _normalized_filters(value)
    if field in ("notificationAddresses", "slackConfigurations") and isinstance(value, list):
        return sorted(str(entry).strip().lower() for entry in value)
    if value == "":
        return None
    return value


def _is_empty(field: str, value: Any) -> bool:
    return _normalized(field, value) in (None, [])


# Write-only on the platform's alert: never returned, so neither the update answer
# nor a fresh read can confirm them, and no stored value can match them.
WRITE_ONLY_ALERT_FIELDS = frozenset({CHANGE_REASON_FIELD, CONFIRM_PERSON_FIELD})

# Read-only and worked out afresh for each answer: an echoed read carries values the
# platform recomputes rather than stores, so no alert write sends them.
RECOMPUTED_ALERT_FIELDS = frozenset({"billingData", "warnings"})


def without_recomputed_fields(alert: Mapping[str, Any]) -> Dict[str, Any]:
    """A copy of ``alert`` without the fields the platform recomputes on every answer."""
    return {field: value for field, value in alert.items() if field not in RECOMPUTED_ALERT_FIELDS}


# Sent fields the update cannot confirm from what the platform echoes back.
UNVERIFIED_UPDATE_FIELDS = (
    WRITE_ONLY_ALERT_FIELDS
    | frozenset(
        {
            # The alert reads only count webhookConfigurations; whether the platform echoes
            # the ids it was sent or resolved webhook objects has not been established.
            "webhookConfigurations",
            # Stamped by the platform on every write, so a caller that echoes a read alert
            # back sends values the platform replaces by design.
            "createdAt",
            "updatedAt",
            "created",
            "updated",
            "_links",
        }
    )
)

# The platform's alert has no tags field.
UNSUPPORTED_ALERT_FIELDS = ("tags",)


@dataclass(frozen=True)
class _AlertWrite:
    noun: str
    subject: str
    verb: str


_ALERT_WRITES = {
    "created": _AlertWrite(noun="create", subject="a create", verb="set"),
    "updated": _AlertWrite(noun="update", subject="an update", verb="change"),
}


def unsupported_alert_fields_note() -> str:
    """Name the fields create and update refuse, for get_capabilities."""
    names = ", ".join(f"`{field}`" for field in UNSUPPORTED_ALERT_FIELDS)
    return (
        f"Alerts have no {names} field on the platform, so create and update refuse it "
        "before anything is sent; put labels in name or description."
    )


def refuse_unsupported_alert_fields(data: Mapping[str, Any], outcome: str) -> None:
    """Refuse a create or update naming a field the platform's alert does not have.

    ``outcome`` is the past tense of the write, "created" or "updated".
    """
    write = _ALERT_WRITES[outcome]
    for field in UNSUPPORTED_ALERT_FIELDS:
        if data.get(field) is not None:
            raise create_structured_validation_error(
                message=(
                    f"Alerts have no {field} field on the platform, so {write.subject} cannot "
                    f"{write.verb} {field}. Nothing was {outcome}."
                ),
                field=field,
                value=data[field],
                suggestions=[
                    f"Remove {field} from the {write.noun}; put labels in name or description"
                ],
            )


def _requested_verified(requested: Mapping[str, Any]) -> List[str]:
    return [field for field in requested if field not in UNVERIFIED_UPDATE_FIELDS]


def unverified_fields(requested: Mapping[str, Any], answer: Mapping[str, Any]) -> List[str]:
    """Each requested field the update answer does not carry, so it cannot be verified from it."""
    return [field for field in _requested_verified(requested) if field not in answer]


def unapplied_fields(requested: Mapping[str, Any], stored: Mapping[str, Any]) -> List[str]:
    """Each requested field the stored alert does not carry, as ``field (sent X, stored Y)``.

    A field the stored alert omits counts as applied only when the request cleared it.
    """
    differences = []
    for field in _requested_verified(requested):
        sent = requested[field]
        if field not in stored:
            if not _is_empty(field, sent):
                differences.append(f"{field} (sent {sent!r}, not returned by the platform)")
            continue
        if _normalized(field, sent) != _normalized(field, stored[field]):
            differences.append(f"{field} (sent {sent!r}, stored {stored[field]!r})")
    return differences


async def verify_update_applied(
    client: ReveniumClient,
    anomaly_id: str,
    requested: Mapping[str, Any],
    answer: Mapping[str, Any],
) -> None:
    """Refuse an update whose requested fields the platform did not store.

    A field missing from the update answer is confirmed against a fresh read of the alert.
    """
    stored: Mapping[str, Any] = answer
    if unverified_fields(requested, answer):
        stored = {**answer, **await client.get_anomaly_by_id(anomaly_id)}
    differences = unapplied_fields(requested, stored)
    if differences:
        raise_unapplied(anomaly_id, differences)


def raise_unapplied(anomaly_id: str, differences: List[str]) -> NoReturn:
    raise ToolError(
        message=(
            f"Alert {anomaly_id} was not fully updated: the platform did not apply "
            f"{'; '.join(differences)}"
        ),
        error_code=ErrorCodes.API_ERROR,
        field="update",
        value=anomaly_id,
        suggestions=[
            f"Read the alert with get(anomaly_id='{anomaly_id}') to see what it stores now",
            "Retry with anomaly_data={...} naming the fields to change",
        ],
    )
