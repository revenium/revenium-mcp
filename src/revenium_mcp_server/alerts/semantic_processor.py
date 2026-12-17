"""Semantic Search Processor for Alert Creation.

This module provides natural language processing capabilities for creating alerts
using user-friendly terms that map to Revenium API parameters.
"""

import re
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from loguru import logger

from ..alert_metrics import is_money_metric
from ..common.error_handling import create_structured_validation_error
from ..config_store import default_notification_email

_ORDINAL_BRIDGE_WORDS = (
    r"(?:tokens?|requests?|rate|cost|spend|spending|error|usage"
    r"|daily|weekly|monthly|hourly|new|separate)"
)
_ALERT_NOUNS = r"(?:alerts?|rules?|budgets?|thresholds?|notifications?|monitors?|one)"
# "a second" is an ordinal only when an alert noun follows, after at most two bridge words.
PER_SECOND_UNIT = re.compile(
    r"\b(?:per|each|every)\s+sec(?:ond)?s?\b"
    rf"|\ba\s+sec(?:ond)?\b(?!(?:\s+{_ORDINAL_BRIDGE_WORDS}){{0,2}}\s+{_ALERT_NOUNS}\b)"
    r"|(?<=\w)/\s?s(?:ec(?:ond)?)?\b",
    re.IGNORECASE,
)
PER_SECOND_COUNTERPARTS = {
    "TOKENS_PER_MINUTE": "TOKENS_PER_SECOND",
    "REQUESTS_PER_MINUTE": "REQUESTS_PER_SECOND",
}

TOOL_METRIC_PHRASES: Dict[str, str] = {
    "tool cost": "TOOL_COST",
    "tool costs": "TOOL_COST",
    "tool spend": "TOOL_COST",
    "tool spending": "TOOL_COST",
    "tool calls": "TOOL_CALL_COUNT",
    "tool call count": "TOOL_CALL_COUNT",
}


_EXPONENT = r"(?:e[+-]?\d+)?"
_NUMBER = rf"(?<![\w.,-])(\d+(?:,\d{{3}})*(?:\.\d+)?{_EXPONENT})(?!\d|[.,]\d)"
_AMOUNT = rf"(?<![\w.,-])((?:\d+(?:,\d{{3}})*(?:\.\d+)?|\.\d+){_EXPONENT})(?!\d|[.,]\d)"
_NOT_A_WINDOW = (
    r"(?![\s-]*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|h|days?|d|weeks?|wks?|months?)\b)"
)
_NOT_A_WINDOW_OR_MINUTES = rf"{_NOT_A_WINDOW}(?!m\b)"
_COUNTED = r"(?:tokens?|calls?|requests?|transactions?)"
_MULTIPLIER_VALUES = {
    "thousand": 1_000,
    "k": 1_000,
    "million": 1_000_000,
    "mil": 1_000_000,
    "billion": 1_000_000_000,
    "bil": 1_000_000_000,
}
_MULTIPLIER_WORDS = "|".join(sorted(_MULTIPLIER_VALUES, key=len, reverse=True))
_MULTIPLIER = re.compile(rf"\s*({_MULTIPLIER_WORDS})\b", re.IGNORECASE)
_PERCENT_SUFFIX = r"\s*(?:%|(?:percent|pct)\b)"
_PERCENT_AFTER_NUMBER = re.compile(_PERCENT_SUFFIX, re.IGNORECASE)


_STANDS_APART = r"(?!\w|-(?!dollar))"
# Must stay the last deciding pattern so money, percent, comparison and count words keep priority.
_NAMED_THRESHOLD = r"(?:\b(?:budgets?|limits?|caps?)(?:\s+(?:of|is|at))?|\bcapped\s+at)"


def _deciding_patterns(not_a_window: str) -> Tuple[re.Pattern[str], ...]:
    return tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            rf"\${_AMOUNT}",
            rf"{_NUMBER}{_PERCENT_SUFFIX}",
            rf"{_NUMBER}(?:\s*|-)(?:dollars?|usd)",
            rf"(?:over|above|exceeds?|exceed|greater than|more than|reaches?|reach)\s+{_NUMBER}{not_a_window}",
            rf"(?:under|below|less than)\s+{_NUMBER}{not_a_window}",
            rf"(?:at least|minimum|min)\s+{_NUMBER}{not_a_window}",
            rf"(?:at most|maximum|max)\s+{_NUMBER}{not_a_window}",
            rf"(?:for|of)\s+{_NUMBER}\s+{_COUNTED}",
            rf"{_NUMBER}\s+{_COUNTED}",
            rf"{_NUMBER}{not_a_window}\s*(?:{_MULTIPLIER_WORDS})\b",
            rf"(?:increases?\s+by|decreases?\s+by)\s+{_NUMBER}",
            rf"{_NAMED_THRESHOLD}\s+{_NUMBER}{_STANDS_APART}{not_a_window}",
        )
    )


class _ThresholdPass(NamedTuple):
    deciding: Tuple[re.Pattern[str], ...]
    standalone: re.Pattern[str]


def _threshold_pass(not_a_window: str) -> _ThresholdPass:
    return _ThresholdPass(
        _deciding_patterns(not_a_window),
        re.compile(rf"{_NUMBER}{_STANDS_APART}{not_a_window}", re.IGNORECASE),
    )


# "15m" is read as a minute window first; only a sentence with no other number keeps it.
_THRESHOLD_PASSES = (
    _threshold_pass(_NOT_A_WINDOW_OR_MINUTES),
    _threshold_pass(_NOT_A_WINDOW),
)


class NumberInText(NamedTuple):
    value: float
    end: int
    ambiguous_between: Tuple[float, ...] = ()
    is_percentage: bool = False


def _number_at(text: str, match: re.Match[str]) -> NumberInText:
    value = float(match.group(1).replace(",", ""))
    multiplier = _MULTIPLIER.match(text, match.end(1))
    if multiplier:
        value *= _MULTIPLIER_VALUES[multiplier.group(1).lower()]
    is_percentage = _PERCENT_AFTER_NUMBER.match(text, match.end(1)) is not None
    return NumberInText(value, match.end(1), is_percentage=is_percentage)


def _first_standalone_number(text: str, standalone: re.Pattern[str]) -> Optional[NumberInText]:
    numbers = [_number_at(text, match) for match in standalone.finditer(text)]
    if not numbers:
        return None
    distinct = tuple(dict.fromkeys(number.value for number in numbers))
    return numbers[0]._replace(ambiguous_between=distinct if len(distinct) > 1 else ())


def threshold_in_text(text: str) -> Optional[NumberInText]:
    """The number a sentence sets its threshold to, and where its digits end.

    Numbers next to a money, percent, comparison or count word come first, then the
    number after a ``_NAMED_THRESHOLD`` word, then the first number standing on its own. A
    number inside a name (gpt-4, team-3, budget 2026-Q1) or one that measures a window
    ("over 24 hours") is never the threshold. When no word decides and several numbers
    stand on their own, ``ambiguous_between`` lists them so the caller can ask instead
    of guessing.
    """
    for reading in _THRESHOLD_PASSES:
        for pattern in reading.deciding:
            match = pattern.search(text)
            if match:
                return _number_at(text, match)
        found = _first_standalone_number(text, reading.standalone)
        if found:
            return found
    return None


def _plain_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def refuse_an_undecided_threshold(text: str) -> None:
    """Refuse a sentence whose threshold could be any of several numbers, naming them."""
    found = threshold_in_text(text)
    if found is None or not found.ambiguous_between:
        return
    candidates = [_plain_number(value) for value in found.ambiguous_between]
    named = ", ".join(candidates[:-1]) + f" or {candidates[-1]}"
    raise create_structured_validation_error(
        message=(
            f"The text has more than one number that could be the threshold ({named}) "
            "and no word that says which; nothing was created. Which one is the threshold?"
        ),
        field="text",
        value=text,
        suggestions=[
            "Put 'over' or '$' right before the number you mean "
            "and call create_from_text again",
            "Writing 'budget of <number>' instead creates a cumulative budget alert; "
            "write its period (daily, weekly or monthly) in the text as well",
            "Or use create_threshold_alert or create_cumulative_usage_alert with threshold=<number>",
        ],
    )


_EXPLICIT_THRESHOLD_CREATE = (
    "create(anomaly_data={'name': ..., 'alertType': 'CUMULATIVE_USAGE', 'metricType': 'TOTAL_COST', "
    "'operatorType': 'GREATER_THAN', 'threshold': 1500, 'periodDuration': 'WEEKLY'})"
)


def threshold_read_from_text(text: str) -> NumberInText:
    """The threshold a sentence names, or a refusal when it names none to read."""
    found = threshold_in_text(text)
    if found is not None:
        return found
    raise create_structured_validation_error(
        message=(
            "create_from_text could not read a threshold from the text: it names no number "
            "for the alert to fire at, and the tool does not choose one. Nothing was created."
        ),
        field="text",
        value=text,
        suggestions=[
            "Put the threshold in the text, e.g. 'Notify when weekly spending exceeds $1500', "
            "and call create_from_text again",
            f"Or call create with the threshold stated, e.g. {_EXPLICIT_THRESHOLD_CREATE}",
        ],
    )


_EXPLICIT_FILTER_CREATE = (
    "create(anomaly_data={'name': ..., 'alertType': 'THRESHOLD', 'metricType': 'TOTAL_COST', "
    "'operatorType': 'GREATER_THAN', 'threshold': 50, 'periodDuration': 'ONE_HOUR', "
    "'filters': [{'dimension': 'PROVIDER', 'operator': 'CONTAINS', 'value': 'openai'}]})"
)


def refuse_a_filter_read_from_text(text: str, filters: List[Dict[str, Any]]) -> None:
    """Refuse to create an alert with a filter the text parser read, showing what it read.

    The parser's filter patterns misread ordinary sentences ('OpenAI model costs' becomes a
    MODEL filter on 'costs', 'excluding test traffic' a PRODUCT filter that keeps 'test'),
    so only a caller who states a filter explicitly gets an alert with one.
    """
    if not filters:
        return
    read = ", ".join(repr(row) for row in filters)
    raise create_structured_validation_error(
        message=(
            f"create_from_text read the filter {read} from the text, and its text parser "
            "cannot be relied on to read filters as meant. Nothing was created."
        ),
        field="text",
        value=text,
        suggestions=[
            "To create the alert with a filter, call create with anomaly_data.filters "
            f"stating it, e.g. {_EXPLICIT_FILTER_CREATE}",
            "If the alert should cover all usage, leave the filter words out of the text "
            "and call create_from_text again",
        ],
    )


class AlertSemanticProcessor:
    """Processes natural language for alert creation with semantic search support."""

    def __init__(self):
        """Initialize the semantic processor with mappings."""
        self.metric_mappings = self._build_metric_mappings()
        self.operator_mappings = self._build_operator_mappings()
        self.time_period_mappings = self._build_time_period_mappings()
        self.filter_dimension_mappings = self._build_filter_dimension_mappings()
        self.filter_operator_mappings = self._build_filter_operator_mappings()
        self.alert_type_mappings = self._build_alert_type_mappings()

    def _build_metric_mappings(self) -> Dict[str, str]:
        """Build semantic mappings for metrics."""
        return {
            # Direct UI labels - FIXED: Use uppercase API format
            "total cost": "TOTAL_COST",
            "cost per transaction": "COST_PER_TRANSACTION",
            "tokens per second": "TOKENS_PER_SECOND",
            "requests per second": "REQUESTS_PER_SECOND",
            "tokens per minute": "TOKENS_PER_MINUTE",
            "requests per minute": "REQUESTS_PER_MINUTE",
            "error rate": "ERROR_RATE",
            "error count": "ERROR_COUNT",
            "token count": "TOKEN_COUNT",
            "input tokens": "INPUT_TOKEN_COUNT",
            "output tokens": "OUTPUT_TOKEN_COUNT",
            "cached tokens": "CACHED_TOKEN_COUNT",
            **TOOL_METRIC_PHRASES,
            # Common variations - FIXED: Use uppercase API format
            "total spending": "TOTAL_COST",
            "total costs": "TOTAL_COST",
            "spending": "TOTAL_COST",
            "costs": "TOTAL_COST",
            "spend": "TOTAL_COST",
            "spends": "TOTAL_COST",
            "cost per request": "COST_PER_TRANSACTION",
            "cost per task": "COST_PER_TRANSACTION",
            "average cost": "COST_PER_TRANSACTION",
            "token rate": "TOKENS_PER_MINUTE",
            "token generation rate": "TOKENS_PER_MINUTE",
            "api calls per second": "REQUESTS_PER_SECOND",
            "requests rate": "REQUESTS_PER_MINUTE",
            "request rate": "REQUESTS_PER_MINUTE",
            "error percentage": "ERROR_RATE",
            "error rate (%)": "ERROR_RATE",
            "number of errors": "ERROR_COUNT",
            "total errors": "ERROR_COUNT",
            "error frequency": "ERROR_COUNT",
            "total tokens": "TOKEN_COUNT",
            "tokens processed": "TOKEN_COUNT",
            "input token count": "INPUT_TOKEN_COUNT",
            "output token count": "OUTPUT_TOKEN_COUNT",
            "cached token count": "CACHED_TOKEN_COUNT",
            # Additional mappings for cumulative usage - FIXED: Use uppercase API format
            "token usage": "TOKEN_COUNT",
            "usage": "TOKEN_COUNT",
            "api calls": "REQUESTS_PER_MINUTE",
            "api call": "REQUESTS_PER_MINUTE",
            "requests": "REQUESTS_PER_MINUTE",
            "calls": "REQUESTS_PER_MINUTE",
            "quarterly costs": "TOTAL_COST",
            "monthly costs": "TOTAL_COST",
            "weekly costs": "TOTAL_COST",
            "daily costs": "TOTAL_COST",
        }

    def _build_operator_mappings(self) -> Dict[str, str]:
        """Build semantic mappings for operators."""
        return {
            # Threshold operators
            "greater than": ">",
            "above": ">",
            "exceeds": ">",
            "exceed": ">",
            "over": ">",
            "more than": ">",
            "higher than": ">",
            "reaches": ">=",
            "reach": ">=",
            "less than": "<",
            "below": "<",
            "under": "<",
            "lower than": "<",
            "at least": ">=",
            "minimum": ">=",
            "min": ">=",
            "at most": "<=",
            "maximum": "<=",
            "max": "<=",
            "equals": "==",
            "equal to": "==",
            "exactly": "==",
            "not equal": "!=",
            "not equals": "!=",
            "different from": "!=",
            # Relative change operators
            "increases by": "INCREASES_BY",
            "increase by": "INCREASES_BY",
            "decreases by": "DECREASES_BY",
            "decrease by": "DECREASES_BY",
        }

    def _build_time_period_mappings(self) -> Dict[str, str]:
        """Build semantic mappings for time periods.

        Maps natural language to either:
        - Calendar periods (daily, weekly, monthly, quarterly) for CUMULATIVE_USAGE alerts
        - Time intervals (1m, 5m, 1h, etc.) for THRESHOLD alerts
        """
        return {
            # === THRESHOLD ALERT TIME INTERVALS ===
            # Direct UI labels for real-time monitoring
            "1 minute": "1m",
            "5 minutes": "5m",
            "15 minutes": "15m",
            "30 minutes": "30m",
            "1 hour": "1h",
            "2 hours": "2h",
            "4 hours": "4h",
            "8 hours": "8h",
            "12 hours": "12h",
            "24 hours": "daily",  # 24 hours → DAILY for THRESHOLD alerts
            "7 days": "weekly",  # 7 days → WEEKLY for THRESHOLD alerts
            "30 days": "30d",
            # Common variations for time intervals
            "every minute": "1m",
            "every 5 minutes": "5m",
            "every 15 minutes": "15m",
            "every 30 minutes": "30m",
            "every hour": "1h",
            "hourly": "1h",
            "every 12 hours": "12h",
            "twice daily": "12h",
            "per hour": "1h",
            # Daily/Weekly variations for THRESHOLD alerts
            "daily check": "daily",
            "daily monitoring": "daily",
            "check daily": "daily",
            "monitor daily": "daily",
            "24h": "daily",
            "24-hour": "daily",
            "24-hours": "daily",
            "24 hour": "daily",
            "weekly check": "weekly",
            "weekly monitoring": "weekly",
            "check weekly": "weekly",
            "monitor weekly": "weekly",
            "7d": "weekly",
            "7-day": "weekly",
            "7-days": "weekly",
            "7 day": "weekly",
            # === CUMULATIVE_USAGE CALENDAR PERIODS ===
            # Direct calendar period mappings
            "daily": "daily",
            "weekly": "weekly",
            "monthly": "monthly",
            "quarterly": "quarterly",
            # Natural language variations for calendar periods
            "every day": "daily",
            "each day": "daily",
            "per day": "daily",
            "day": "daily",
            "a day": "daily",
            "in a day": "daily",
            "every week": "weekly",
            "each week": "weekly",
            "per week": "weekly",
            "week": "weekly",
            "a week": "weekly",
            "in a week": "weekly",
            "weekly basis": "weekly",
            "every month": "monthly",
            "each month": "monthly",
            "per month": "monthly",
            "month": "monthly",
            "a month": "monthly",
            "in a month": "monthly",
            "monthly basis": "monthly",
            "every quarter": "quarterly",
            "each quarter": "quarterly",
            "per quarter": "quarterly",
            "quarter": "quarterly",
            "a quarter": "quarterly",
            "in a quarter": "quarterly",
            "quarterly basis": "quarterly",
            # Budget/tracking period language
            "tracking period": "monthly",  # Default for budget tracking
            "budget period": "monthly",
            "billing period": "monthly",
            "reporting period": "monthly",
        }

    def _build_filter_dimension_mappings(self) -> Dict[str, str]:
        """Build semantic mappings for filter dimensions."""
        return {
            # Organization/Customer
            "organization": "organization",
            "customer": "organization",
            "client": "organization",
            "business": "organization",
            "business unit": "organization",
            "company": "organization",
            # Credential/API Key
            "credential": "credential",
            "api key": "credential",
            "key": "credential",
            "api alias": "credential",
            "key alias": "credential",
            # Product
            "product": "product",
            "service": "product",
            "plan": "product",
            "tier": "product",
            # AI Model
            "model": "model",
            "ai model": "model",
            "language model": "model",
            "llm": "model",
            # Provider
            "provider": "provider",
            "ai provider": "provider",
            "vendor": "provider",
            # Agent
            "agent": "agent",
            "support agent": "agent",
            "sales agent": "agent",
            "chat agent": "agent",
            # Subscriber
            "subscriber": "subscriber",
            "user": "subscriber",
            "individual": "subscriber",
        }

    def _build_filter_operator_mappings(self) -> Dict[str, str]:
        """Build semantic mappings for filter operators."""
        return {
            "is": "equals",
            "equals": "equals",
            "equal to": "equals",
            "is not": "not_equals",
            "not equal": "not_equals",
            "not equals": "not_equals",
            "contains": "contains",
            "includes": "contains",
            "has": "contains",
            "starts with": "starts_with",
            "begins with": "starts_with",
            "ends with": "ends_with",
            "finishes with": "ends_with",
        }

    def _build_alert_type_mappings(self) -> Dict[str, str]:
        """Build semantic mappings for alert types."""
        return {
            # Threshold/Spike Detection mappings (old and new terminology)
            "threshold": "THRESHOLD",
            "threshold alert": "THRESHOLD",
            "spike detection": "THRESHOLD",
            "spike detection alert": "THRESHOLD",
            "spike": "THRESHOLD",
            "real-time": "THRESHOLD",
            # Cumulative Usage/Budget Threshold mappings (old and new terminology)
            "cumulative": "CUMULATIVE_USAGE",
            "cumulative usage": "CUMULATIVE_USAGE",
            "budget threshold": "CUMULATIVE_USAGE",
            "budget threshold alert": "CUMULATIVE_USAGE",
            "usage": "CUMULATIVE_USAGE",
            "period": "CUMULATIVE_USAGE",
            "budget": "CUMULATIVE_USAGE",
            "budget alert": "CUMULATIVE_USAGE",
            "budget monitoring": "CUMULATIVE_USAGE",
            "spending limit": "CUMULATIVE_USAGE",
            "cost limit": "CUMULATIVE_USAGE",
            "usage limit": "CUMULATIVE_USAGE",
            "quota": "CUMULATIVE_USAGE",
            "monthly budget": "CUMULATIVE_USAGE",
            "weekly budget": "CUMULATIVE_USAGE",
            "daily budget": "CUMULATIVE_USAGE",
            "quarterly budget": "CUMULATIVE_USAGE",
            "monthly spending": "CUMULATIVE_USAGE",
            "weekly spending": "CUMULATIVE_USAGE",
            "daily spending": "CUMULATIVE_USAGE",
            "quarterly spending": "CUMULATIVE_USAGE",
            # Note: "daily", "weekly" alone are ambiguous - context determines alert type
            # Relative Change mappings
            "relative change": "RELATIVE_CHANGE",
            "relative change alert": "RELATIVE_CHANGE",
            "percentage change": "RELATIVE_CHANGE",
            "rate of change": "RELATIVE_CHANGE",
            "trending": "RELATIVE_CHANGE",
            "trend": "RELATIVE_CHANGE",
            "trend alert": "RELATIVE_CHANGE",
            "increases by": "RELATIVE_CHANGE",
            "decreases by": "RELATIVE_CHANGE",
            # Other alert types
            "statistical": "STATISTICAL",
            "pattern": "PATTERN",
            "anomaly": "ANOMALY",
        }

    def parse_alert_request(self, text: str) -> Dict[str, Any]:
        """Parse natural language alert request into structured data.

        Args:
            text: Natural language alert description

        Returns:
            Structured alert data dictionary
        """
        logger.info(f"Parsing alert request: {text}")

        # Add conceptual guidance for ambiguous language
        conceptual_guidance = self._analyze_conceptual_intent(text.lower())

        notification_email = default_notification_email()
        recipients = [notification_email] if notification_email else []

        result = {
            "name": "",
            "description": text,
            "detection_rules": [],
            "filters": [],
            "notification_addresses": recipients,
            "enabled": True,
            "is_percentage": False,
            "_conceptual_guidance": conceptual_guidance,  # Internal guidance for agents
        }

        # Extract metric
        metric = self._extract_metric(text)
        if metric:
            result["metric"] = metric

        # Extract operator and threshold
        operator, threshold, is_percentage = self._extract_threshold(text)
        if operator and threshold is not None:
            result["operator"] = operator
            result["threshold"] = threshold
            result["is_percentage"] = is_percentage

        # Extract time period
        time_period = self._extract_time_period(text)
        if time_period:
            result["time_period"] = time_period

        # Extract alert type
        alert_type = self._extract_alert_type(text)
        if alert_type:
            result["alertType"] = alert_type

        # Extract filters
        filters = self._extract_filters(text)
        if filters:
            result["filters"] = filters

        # Generate name if not provided
        if not result["name"]:
            result["name"] = self._generate_alert_name(result)

        # Build detection rule
        calendar_periods = ("daily", "weekly", "monthly", "quarterly")
        if metric and operator and threshold is not None:
            # For cumulative usage and relative change alerts, use calendar periods only
            if alert_type in ("CUMULATIVE_USAGE", "RELATIVE_CHANGE"):
                # Clamp to valid calendar period; ignore time intervals like "5m" or "1h"
                time_window = time_period if time_period in calendar_periods else "daily"
            else:
                time_window = time_period or "15m"

            detection_rule = {
                "rule_type": alert_type or "THRESHOLD",
                "metric": metric,
                "operator": operator,
                "value": threshold,
                "time_window": time_window,
            }
            result["detection_rules"] = [detection_rule]

        return result

    def _extract_metric(self, text: str) -> Optional[str]:
        """Extract metric from natural language text."""
        text_lower = text.lower()

        # Try exact matches first (longer phrases first)
        sorted_metrics = sorted(self.metric_mappings.items(), key=lambda x: len(x[0]), reverse=True)

        for phrase, metric in sorted_metrics:
            if phrase in text_lower:
                logger.debug(f"Found metric: {phrase} -> {metric}")
                if PER_SECOND_UNIT.search(text_lower):
                    return PER_SECOND_COUNTERPARTS.get(metric, metric)
                return metric

        return None

    def _extract_threshold(self, text: str) -> Tuple[Optional[str], Optional[float], bool]:
        """Extract operator, threshold value, and percentage flag from text.

        Returns:
            Tuple of (operator, threshold_value, is_percentage)
        """
        text_lower = text.lower()

        found = threshold_in_text(text)
        if found is None:
            return None, None, False
        threshold_value = found.value
        is_percentage = found.is_percentage

        # Extract operator (look for operator words near the number)
        operator = None
        sorted_operators = sorted(
            self.operator_mappings.items(), key=lambda x: len(x[0]), reverse=True
        )

        for phrase, op in sorted_operators:
            if phrase in text_lower:
                operator = op
                break

        return operator, threshold_value, is_percentage

    def _extract_time_period(self, text: str) -> Optional[str]:
        """Extract time period from natural language text."""
        text_lower = text.lower()

        # Try exact matches first (longer phrases first)
        sorted_periods = sorted(
            self.time_period_mappings.items(), key=lambda x: len(x[0]), reverse=True
        )

        for phrase, period in sorted_periods:
            if phrase in text_lower:
                logger.debug(f"Found time period: {phrase} -> {period}")
                return period

        return None

    def _extract_alert_type(self, text: str) -> Optional[str]:
        """Extract alert type from natural language text.

        Key distinction:
        - CUMULATIVE_USAGE: Budget/quota tracking over calendar periods (resets each period)
        - THRESHOLD: Real-time monitoring over time windows (continuous)
        """
        text_lower = text.lower()

        # Priority check for unambiguous RELATIVE_CHANGE phrases — must run before
        # CUMULATIVE_USAGE check because calendar words like "daily"/"weekly" also
        # appear in RELATIVE_CHANGE inputs (e.g. "increases by 20% daily")
        relative_change_priority_indicators = [
            "increases by",
            "increase by",
            "decreases by",
            "decrease by",
            "percentage change",
            "relative change",
        ]
        if any(indicator in text_lower for indicator in relative_change_priority_indicators):
            return "RELATIVE_CHANGE"

        # Strong indicators for CUMULATIVE_USAGE (budget/quota tracking)
        cumulative_strong_indicators = [
            # Budget/spending language
            "budget",
            "spending limit",
            "cost limit",
            "usage limit",
            "quota",
            "budget alert",
            "budget monitoring",
            "spending cap",
            "cost cap",
            "monthly budget",
            "weekly budget",
            "daily budget",
            "quarterly budget",
            # Calendar period language (key indicator)
            "monthly",
            "weekly",
            "daily",
            "quarterly",
            "per month",
            "per week",
            "per day",
            "per quarter",
            "in a month",
            "in a week",
            "in a day",
            "in a quarter",
            "each month",
            "each week",
            "each day",
            "each quarter",
            "every month",
            "every week",
            "every day",
            "every quarter",
            # Cumulative/total language
            "cumulative",
            "total usage",
            "period usage",
            "total spending",
            "total cost",
            "aggregate",
            "sum",
            "accumulate",
            # Tracking period language
            "tracking period",
            "budget period",
            "billing period",
            "reporting period",
            # Reset/period language
            "resets",
            "period",
            "calendar",
            "billing cycle",
        ]

        # Check for strong CUMULATIVE_USAGE indicators
        if any(indicator in text_lower for indicator in cumulative_strong_indicators):
            return "CUMULATIVE_USAGE"

        # Additional pattern matching for budget-style language
        budget_patterns = [
            r"alert.*when.*cost.*go.*over.*\$?\d+.*(?:month|week|day|quarter)",
            r"notify.*when.*spending.*exceeds.*\$?\d+.*(?:month|week|day|quarter)",
            r"budget.*alert.*\$?\d+.*(?:month|week|day|quarter)",
            r"(?:month|week|day|quarter)ly.*limit.*\$?\d+",
            r"track.*(?:month|week|day|quarter)ly.*usage",
            r"monitor.*(?:month|week|day|quarter)ly.*spending",
        ]

        for pattern in budget_patterns:
            if re.search(pattern, text_lower):
                return "CUMULATIVE_USAGE"

        # Check for RELATIVE_CHANGE indicators (after CUMULATIVE_USAGE checks)
        # Note: "increases by", "decreases by", "percentage change", "relative change"
        # are handled by the priority check above
        relative_change_indicators = [
            "rate of change",
            "trend alert",
            "trending",
        ]
        if any(indicator in text_lower for indicator in relative_change_indicators):
            return "RELATIVE_CHANGE"
        # Use word-boundary match for bare "trend" to avoid false positives
        # on substrings like "trendy", "detrended", "the cost trend is"
        if re.search(r"\btrend\b", text_lower):
            return "RELATIVE_CHANGE"

        # Default to threshold for real-time monitoring
        return "THRESHOLD"

    def _extract_filters(self, text: str) -> List[Dict[str, Any]]:
        """Extract filters from natural language text."""
        filters = []
        text_lower = text.lower()

        # Pattern for extracting filter information
        # Examples: "customer named Acme Corp", "for gpt-4o", "API key called Jason's Key"

        # Customer/Organization filters
        org_patterns = [
            r'(?:customer|organization|client|business|company)\s+(?:named|called)?\s*(["\']?)([^"\']+?)\1(?:\s|$|,|\.|;)',
            r'for\s+(?:customer|organization|client)\s+(["\']?)([^"\']+?)\1(?:\s|$|,|\.|;)',
        ]

        for pattern in org_patterns:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                value = match.group(2).strip()
                if value:
                    filters.append(
                        {"dimension": "ORGANIZATION", "operator": "CONTAINS", "value": value}
                    )

        # Product filters (including exclude patterns)
        product_patterns = [
            r'(?:product|service)\s+(?:named|called)?\s*(["\']?)([^"\']+?)\1(?:\s|$|,|\.|;)',
            r'for\s+(?:product|service)\s+(["\']?)([^"\']+?)\1(?:\s|$|,|\.|;)',
            r'(?:exclude|excluding|except|but not|ignore)\s+(?:product|service)?\s*(["\']?)([^"\']+?)\1(?:\s|$|,|\.|;)',
        ]

        for pattern in product_patterns:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                value = match.group(2).strip()
                if value:
                    # Determine if this is an exclusion
                    is_exclusion = (
                        "exclude" in match.group(0)
                        or "except" in match.group(0)
                        or "but not" in match.group(0)
                        or "ignore" in match.group(0)
                    )
                    operator = "IS_NOT" if is_exclusion else "CONTAINS"

                    filters.append({"dimension": "PRODUCT", "operator": operator, "value": value})

        # AI Model filters
        model_patterns = [
            r"(?:for|using|with)\s+(gpt-?4o?|claude|gemini|anthropic|openai|google)(?:\s|$|,|\.|;)",
            r'(?:model|ai model)\s+(["\']?)([^"\']+?)\1(?:\s|$|,|\.|;)',
        ]

        for pattern in model_patterns:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                value = match.group(1) if len(match.groups()) == 1 else match.group(2)
                value = value.strip()
                if value:
                    # Determine if it's a model or provider
                    if value in ["anthropic", "openai", "google"]:
                        filters.append(
                            {"dimension": "PROVIDER", "operator": "CONTAINS", "value": value}
                        )
                    else:
                        filters.append(
                            {"dimension": "MODEL", "operator": "CONTAINS", "value": value}
                        )

        # API Key/Credential filters (use original text for case-sensitive matching)
        key_patterns = [
            r'(?i)(?:api key|key|credential)\s+(?:named|called)\s+(["\']?)([^"\']+?)\1(?=\s|$|,|\.|;)',
            r'(?i)(?:using|with|via)\s+(?:api key|key|credential)\s+(["\']?)([^"\']+?)\1(?=\s|$|,|\.|;)',
            r"(?i)(?:via|using)\s+([A-Z][a-zA-Z\s\']+(?:Key|key))(?=\s|$|,|\.|;)",  # "via Jason's Key"
            r"(?i)(?:api key|key|credential)\s+called\s+([A-Z][a-zA-Z\s\']+Key)(?=\s|$|,|\.|;)",  # "API key called Jason's Key"
        ]

        for pattern in key_patterns:
            # Use original text for API key detection to preserve case
            matches = re.finditer(pattern, text)
            for match in matches:
                # Handle different group patterns
                if len(match.groups()) >= 2:
                    value = match.group(2).strip()
                else:
                    value = match.group(1).strip()

                if value:
                    filters.append(
                        {
                            "dimension": "SUBSCRIBER_CREDENTIAL_NAME",
                            "operator": "CONTAINS",
                            "value": value,
                        }
                    )

        # Subscriber filters (look for email patterns or first/last names)
        email_pattern = r"\b([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b"
        email_matches = re.finditer(email_pattern, text)
        for match in email_matches:
            filters.append({"dimension": "SUBSCRIBER", "operator": "IS", "value": match.group(1)})

        # Name patterns for subscribers (first and last name)
        name_patterns = [
            r"(?:subscriber|user)\s+(?:named|called)?\s*([A-Z][a-z]+\s+[A-Z][a-z]+)",
            r"for\s+([A-Z][a-z]+\s+[A-Z][a-z]+)(?:\s|$|,|\.|;)",
        ]

        for pattern in name_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                value = match.group(1).strip()
                if value and len(value.split()) == 2:  # First and last name
                    filters.append(
                        {"dimension": "SUBSCRIBER", "operator": "CONTAINS", "value": value}
                    )

        # Remove duplicate filters
        unique_filters = []
        seen = set()
        for filter_item in filters:
            filter_key = (filter_item["dimension"], filter_item["operator"], filter_item["value"])
            if filter_key not in seen:
                seen.add(filter_key)
                unique_filters.append(filter_item)

        return unique_filters

    def _generate_alert_name(self, alert_data: Dict[str, Any]) -> str:
        """Generate a descriptive name for the alert."""
        parts = []

        # Add metric
        if "metric" in alert_data:
            metric_name = alert_data["metric"].replace("_", " ").title()
            parts.append(metric_name)

        # Add operator and threshold
        if "operator" in alert_data and "threshold" in alert_data:
            op_text = {
                ">": "Above",
                "<": "Below",
                ">=": "At Least",
                "<=": "At Most",
                "==": "Equals",
                "!=": "Not Equal",
            }.get(alert_data["operator"], alert_data["operator"])

            threshold = alert_data["threshold"]
            if isinstance(threshold, (int, float)):
                threshold = _plain_number(threshold)
            if alert_data.get("is_percentage"):
                parts.append(f"{op_text} {threshold}%")
            elif is_money_metric(alert_data.get("metric")):
                parts.append(f"{op_text} ${threshold}")
            else:
                parts.append(f"{op_text} {threshold}")

        # Add filter context
        if alert_data.get("filters"):
            filter_parts = []
            for f in alert_data["filters"]:
                if f["dimension"] == "ORGANIZATION":
                    filter_parts.append(f"Customer {f['value']}")
                elif f["dimension"] == "MODEL":
                    filter_parts.append(f"Model {f['value']}")
                elif f["dimension"] == "PROVIDER":
                    filter_parts.append(f"Provider {f['value']}")
                elif f["dimension"] == "SUBSCRIBER_CREDENTIAL_NAME":
                    filter_parts.append(f"Key {f['value']}")
                elif f["dimension"] == "PRODUCT":
                    filter_parts.append(f"Product {f['value']}")

            if filter_parts:
                parts.append(f"({', '.join(filter_parts)})")

        return " ".join(parts) if parts else "Custom Alert"

    def validate_and_warn_limitations(self, text: str, parsed_data: Dict[str, Any]) -> List[str]:
        """Validate parsed data and return warnings about limitations.

        Args:
            text: Original natural language text
            parsed_data: Parsed alert data

        Returns:
            List of warning messages
        """
        warnings = []
        text_lower = text.lower()

        # Check for OR logic attempts
        or_indicators = [" or ", " either ", " alternatively ", " otherwise "]
        if any(indicator in text_lower for indicator in or_indicators):
            warnings.append(
                "⚠️ **Filter Limitation**: Revenium only supports AND logic between filters. "
                "OR conditions are not supported. All specified filters will be combined with AND logic."
            )

        # Check for unsupported operators
        unsupported_ops = ["not contains", "not_contains"]
        for op in unsupported_ops:
            if op in text_lower:
                warnings.append(
                    "⚠️ **Operator Limitation**: 'not contains' operator is not supported. "
                    "Use 'is not' for exact exclusions instead."
                )

        # Check for missing required fields
        if not parsed_data.get("metric"):
            warnings.append(
                "❌ **Missing Metric**: Could not identify a valid metric to monitor. "
                f"Supported metrics: {', '.join(self.metric_mappings.values())}"
            )

        if not parsed_data.get("operator") or parsed_data.get("threshold") is None:
            warnings.append(
                "❌ **Missing Threshold**: Could not identify threshold condition. "
                "Please specify when the alert should trigger (e.g., 'above $100', 'over 5%')."
            )

        return warnings

    def enhance_with_semantic_search(self, user_input: Dict[str, Any]) -> Dict[str, Any]:
        """Enhance user input with semantic search mappings.

        Args:
            user_input: Raw user input dictionary

        Returns:
            Enhanced input with semantic mappings applied
        """
        enhanced = user_input.copy()

        # Enhance detection rules
        if "detection_rules" in enhanced:
            for rule in enhanced["detection_rules"]:
                # Map metric names
                if "metric" in rule:
                    metric_lower = rule["metric"].lower()
                    if metric_lower in self.metric_mappings:
                        rule["metric"] = self.metric_mappings[metric_lower]

                # Map operators
                if "operator" in rule:
                    op_lower = rule["operator"].lower()
                    if op_lower in self.operator_mappings:
                        rule["operator"] = self.operator_mappings[op_lower]

                # Map time windows
                if "time_window" in rule:
                    period_lower = rule["time_window"].lower()
                    if period_lower in self.time_period_mappings:
                        rule["time_window"] = self.time_period_mappings[period_lower]

        # Enhance filters
        if "filters" in enhanced:
            for filter_item in enhanced["filters"]:
                # Map filter dimensions
                if "dimension" in filter_item:
                    dimension_lower = filter_item["dimension"].lower()
                    if dimension_lower in self.filter_dimension_mappings:
                        filter_item["dimension"] = self.filter_dimension_mappings[
                            dimension_lower
                        ].upper()

                # Map filter operators
                if "operator" in filter_item:
                    op_lower = filter_item["operator"].lower()
                    if op_lower in self.filter_operator_mappings:
                        filter_item["operator"] = self.filter_operator_mappings[op_lower].upper()

        return enhanced

    def _analyze_conceptual_intent(self, text_lower: str) -> Dict[str, Any]:
        """Analyze text for conceptual intent and provide guidance for ambiguous language.

        Args:
            text_lower: Lowercase text to analyze

        Returns:
            Dictionary with conceptual guidance
        """
        guidance = {
            "intent": "create_anomaly",  # Default intent
            "confidence": "high",
            "suggestions": [],
            "cross_references": [],
        }

        # Analyze for "create alert" vs "create anomaly" confusion
        create_alert_patterns = [
            "create alert",
            "create an alert",
            "make alert",
            "make an alert",
            "set up alert",
            "set up an alert",
            "add alert",
            "add an alert",
        ]

        show_alerts_patterns = [
            "show alerts",
            "show me alerts",
            "list alerts",
            "get alerts",
            "see alerts",
            "view alerts",
            "display alerts",
            "find alerts",
        ]

        if any(pattern in text_lower for pattern in create_alert_patterns):
            guidance["intent"] = "create_anomaly"
            guidance["confidence"] = "medium"
            guidance["suggestions"].append(
                "💡 You said 'create alert' but likely mean 'create anomaly definition'. "
                "Anomalies are the rules that trigger alerts."
            )
            guidance["cross_references"].append(
                {
                    "action": "Use resource_type='anomalies' with action='create'",
                    "explanation": "Creates alert definitions/conditions",
                }
            )

        elif any(pattern in text_lower for pattern in show_alerts_patterns):
            guidance["intent"] = "list_alerts"
            guidance["confidence"] = "high"
            guidance["suggestions"].append(
                "💡 You want to see triggered alert events. "
                "Use resource_type='alerts' with action='list'."
            )
            guidance["cross_references"].append(
                {
                    "action": "Use resource_type='alerts' with action='list'",
                    "explanation": "Shows historical alert events that were triggered",
                }
            )

        # Analyze for monitoring vs alerting intent
        monitoring_patterns = ["monitor", "track", "watch", "observe", "keep an eye on"]

        if any(pattern in text_lower for pattern in monitoring_patterns):
            guidance["suggestions"].append(
                "💡 For monitoring, you'll create an anomaly definition that continuously "
                "watches your metrics and triggers alerts when conditions are met."
            )

        # Analyze for budget/usage patterns (CUMULATIVE_USAGE)
        budget_patterns = [
            "budget",
            "spending",
            "usage",
            "quota",
            "limit",
            "monthly",
            "weekly",
            "daily",
            "quarterly",
        ]

        if any(pattern in text_lower for pattern in budget_patterns):
            guidance["suggestions"].append(
                "💡 **Budget Threshold Alert Recommended**: For budget/usage monitoring, use CUMULATIVE_USAGE alerts. "
                "These track totals over calendar periods (daily/weekly/monthly/quarterly) and reset the counter "
                "to zero at the start of each period. Perfect for budget limits and usage quotas."
            )
            guidance["cross_references"].append(
                {
                    "action": "Use alertType='CUMULATIVE_USAGE' with calendar periods",
                    "explanation": "Tracks cumulative totals that reset each period (vs continuous monitoring)",
                }
            )

        # Analyze for real-time monitoring patterns (THRESHOLD)
        realtime_patterns = [
            "real-time",
            "immediate",
            "instant",
            "right now",
            "currently",
            "at the moment",
            "per minute",
            "per hour",
            "rate",
            "speed",
            "performance",
        ]

        if any(pattern in text_lower for pattern in realtime_patterns):
            guidance["suggestions"].append(
                "💡 **Spike Detection Alert Recommended**: For real-time monitoring, use THRESHOLD alerts. "
                "These continuously monitor metrics over time windows (minutes/hours) without resetting. "
                "Perfect for performance monitoring and immediate issue detection."
            )
            guidance["cross_references"].append(
                {
                    "action": "Use alertType='THRESHOLD' with time intervals",
                    "explanation": "Continuous monitoring over time windows (vs period-based tracking)",
                }
            )

        return guidance
