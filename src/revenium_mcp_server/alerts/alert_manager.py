"""Alert management functionality for Revenium MCP server.

This module provides management functionality for triggered alerts
in the Revenium platform.
"""

import math
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from loguru import logger

try:
    import dateutil.parser
except ImportError:
    dateutil = None

from mcp.types import EmbeddedResource, ImageContent, TextContent

from ..alert_operators import OPERATOR_LABELS, threshold_is_percentage
from ..analytics_window import CalendarRangeError, utc_instant_bounds
from ..client import ReveniumAPIError, ReveniumClient
from ..common.error_handling import ErrorCodes, ToolError
from ..common.money import is_finite_number, render_rounded_amount, render_rounded_dollars
from ..common.unapplied_filter import unapplied_filter_note
from ..common.validation import apply_filter_allowlist, sent_text_filter
from ..date_parser import DEFAULT_WINDOW_DAYS, DateRangeParser
from ..exceptions import AlertNotFoundError, ValidationError
from ..log_context import sanitize_error_message
from ..models import MetricType

PRE_RULE_ACTIVITY_LABEL = "Pre-Rule Activity"
PRE_RULE_ACTIVITY_VALUE = "Counted (usage from before the rule was created)"

# snake_case filter name -> camelCase query parameter, bounded to what the
# endpoint declares. Verified 2026-08-28 against hypercurrent origin/develop
# AIAlertController.find: @RequestParam teamId / type / start / end /
# anomalyId / ownerId / resolved plus a Pageable (page, size, sort). teamId and
# page/size are set by the client. There is no `severity` and no `status` on
# this endpoint; both were being sent by the natural-language path and
# discarded upstream. `query`, the person or group name search, arrives with
# hypercurrent release/v2.29.0; the tool's own `query` argument stays the date
# window, so the name search has a key of its own.
NAME_SEARCH_KEY = "name_search"
ALERT_FILTER_MAP: Dict[str, str] = {
    "type": "type",
    "start": "start",
    "end": "end",
    "anomaly_id": "anomalyId",
    "owner_id": "ownerId",
    "resolved": "resolved",
    "sort": "sort",
    NAME_SEARCH_KEY: "query",
}
ALERT_FILTER_KEYS = ", ".join(sorted(ALERT_FILTER_MAP))

NAME_SEARCH_FIELD = f"filters.{NAME_SEARCH_KEY}"
NAME_SEARCH_EXAMPLE = {NAME_SEARCH_KEY: "alice"}
_NAME_SEARCH_PARAMETER = ALERT_FILTER_MAP[NAME_SEARCH_KEY]
ALERT_NAME_SEARCH_NOTE = (
    f"{NAME_SEARCH_KEY} returns only firings whose person or group name contains this text, "
    "ignoring case; a firing that recorded no name is matched on its grouped value instead. "
    "The alert rule name is not searched, and the query argument stays a date window."
)

NON_FINITE_ALERT_VALUE = "n/a"

ALERT_HISTORY_DATE_FORMS = (
    "start and end take a yyyy-MM-dd day (an end day covers the whole UTC day) "
    "or an ISO-8601 instant with Z or an offset, such as 2026-10-01T09:30:00Z or "
    "2026-10-01T09:30:00+02:00; a time of day without Z or an offset is refused. "
    "Both are sent to the platform as UTC timestamps with millisecond precision."
)

# A short or boolean value (resolved=true, type=X) would match almost any reason.
_SHORTEST_VALUE_NAMED_IN_A_REFUSAL = 4
_CALLER_FILTER_NAMES = {sent: caller for caller, sent in ALERT_FILTER_MAP.items()}
_WINDOW_FILTER_NAMES = {"start_date": "filters.start", "end_date": "filters.end"}


def _caller_name(key: str, window_from_query: bool) -> str:
    if window_from_query and key in ("start", "end"):
        return "query"
    return f"filters.{_CALLER_FILTER_NAMES.get(key, key)}"


def _refused_filter_names(
    reason: str, sent_filters: Dict[str, Any], window_from_query: bool
) -> List[str]:
    names = [
        _caller_name(key, window_from_query)
        for key, value in sent_filters.items()
        if not isinstance(value, bool)
        and len(str(value)) >= _SHORTEST_VALUE_NAMED_IN_A_REFUSAL
        and str(value) in reason
    ]
    return list(dict.fromkeys(names))


def _platform_refusal(
    exc: ReveniumAPIError, sent_filters: Dict[str, Any], window_from_query: bool
) -> ToolError:
    reason = sanitize_error_message(exc.message)
    named = _refused_filter_names(reason, sent_filters, window_from_query)
    fields = ", ".join(named) or "filters"
    return ToolError(
        message=f"The platform refused the alert history filters ({fields}): {reason}",
        error_code=ErrorCodes.INVALID_PARAMETER,
        field=named[0] if named else "filters",
        suggestions=[ALERT_HISTORY_DATE_FORMS],
    )


def alert_history_filters(raw_filters: Any, *, action: str) -> Dict[str, Any]:
    """The alert history filters bounded to the endpoint, with a name search that cannot narrow refused."""
    filters = apply_filter_allowlist(raw_filters, ALERT_FILTER_MAP, action=action)
    name_search = sent_text_filter(
        raw_filters,
        filters,
        NAME_SEARCH_KEY,
        _NAME_SEARCH_PARAMETER,
        takes="the text to look for in a person or group name, such as 'alice'",
    )
    if name_search is None:
        return filters
    return {**filters, _NAME_SEARCH_PARAMETER: name_search}


# Import error handlers with fallback
try:
    from ..error_handlers import (
        handle_alert_tool_errors,
        validate_alert_id,
    )
except ImportError:
    # Fallback decorators and validators
    def handle_alert_tool_errors(
        operation_name: str,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            # Use operation_name to satisfy linter
            _ = operation_name
            return func

        return decorator

    def validate_alert_id(alert_id: Any) -> str:
        if not alert_id or not isinstance(alert_id, str):
            raise ValidationError("Invalid alert ID", field="alert_id", value=alert_id)
        return str(alert_id.strip())



def format_alert_value(value: float, metric_type: str) -> str:
    """One alert value: a cost metric through render_rounded_dollars (cents from a dollar up,
    six decimals below); anything else through render_rounded_amount (six decimals, or two
    significant digits when smaller) with thousands separators.

    No K or M shortening: a $1,023.49 overshoot of a $1,000 limit must not
    read 1.0K beside "> 1.0K".
    """
    if "COST" in metric_type:
        return render_rounded_dollars(value)
    if float(value).is_integer():
        return f"{int(value):,}"
    return render_rounded_amount(value, min_decimals=0, grouped=True)


def _window_line(start: Optional[str], end: Optional[str], note: str = "") -> str:
    """The line an alert history answer uses to say which window it read."""
    if start and end:
        return f"**Window:** {start} to {end} (UTC){note}"
    if start:
        return f"**Window:** from {start} (UTC){note}"
    if end:
        return f"**Window:** up to {end} (UTC){note}"
    return ""


def _name_search_ignored(term: Any, alerts: List[Dict[str, Any]]) -> bool:
    """Whether a firing came back whose name proves the platform skipped the name search.

    The platform matches groupDisplayName, or groupValue when no name was recorded; only
    a recorded name that lacks the term is proof, since groupValue is not in the answer.
    """
    if not isinstance(term, str) or not term.strip():
        return False
    needle = term.strip().lower()
    for alert in alerts:
        name = alert.get("groupDisplayName")
        if isinstance(name, str) and name.strip() and needle not in name.lower():
            return True
    return False


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _names_a_non_finite_number(value: Any) -> bool:
    """A non-finite float, or the quoted "NaN" / "Infinity" Jackson writes for one by default."""
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return False
    return _is_number(value) and not math.isfinite(value)


def _without_unit_or_sign(value: Any) -> str:
    return NON_FINITE_ALERT_VALUE if _names_a_non_finite_number(value) else str(value)


def _with_plus_when_positive(rendered: str, value: float) -> str:
    return f"+{rendered}" if value > 0 else rendered


class AlertManager:
    """Manages AI alert operations and investigation functionality."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the alert manager.

        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self.date_parser = DateRangeParser()


    def _get_severity_emoji(self, severity: str) -> str:
        """Get emoji for alert severity."""
        if not severity or not isinstance(severity, str):
            severity = "unknown"

        # Return empty string - no decorative emojis for severity
        return ""

    def _get_status_emoji(self, status: str) -> str:
        """Get emoji for alert status."""
        if not status or not isinstance(status, str):
            status = "unknown"

        # Return empty string - no decorative emojis for status
        return ""

    def _parse_natural_language_query(self, query: str) -> Dict[str, Any]:
        """Parse natural language query into API parameters.

        Supports common phrases for alert history retrieval:
        - "alert history", "show alerts", "list alerts"
        - "firing alerts", "active alerts", "triggered alerts"
        - "recent alerts", "latest alerts"
        - Date ranges: "last 24 hours", "yesterday", "this week"

        Only date ranges reach the API: `start` and `end` are the sole
        query params GET /sources/ai/alert declares that this parser can
        derive from free text. Everything else is display-side.
        """
        filters = {}
        query_lower = query.lower()

        # Parse date ranges first (most specific)
        date_range = self.date_parser.parse_natural_language_date_range(query)
        if date_range:
            filters.update(date_range)

        # Parse common alert history phrases
        # These phrases indicate the user wants to see alert/anomaly data
        alert_history_phrases = [
            "alert history",
            "show alerts",
            "list alerts",
            "get alerts",
            "alert events",
            "triggered alerts",
            "alert activity",
            "anomaly history",
            "show anomalies",
            "list anomalies",
            "recent alerts",
            "latest alerts",
            "current alerts",
        ]

        # Check if query contains alert history phrases
        is_alert_history_query = any(phrase in query_lower for phrase in alert_history_phrases)
        if is_alert_history_query:
            # For alert history queries, we want to show all alerts by default
            # The API endpoint change to /anomaly already handles this
            pass

        # Parse firing/active status keywords
        if any(word in query_lower for word in ["firing", "active", "triggered", "live"]):
            # Note: The API uses 'firing' boolean field, but we'll let the display logic handle this
            # since we can't filter by firing status in the API parameters
            pass
        elif any(word in query_lower for word in ["resolved", "closed", "completed"]):
            # Similarly, resolved alerts would be those with 'updated' timestamps
            pass
        elif any(word in query_lower for word in ["disabled", "paused", "inactive"]):
            # Disabled alerts would have 'enabled': false
            pass

        # BACK-2783: severity and status keywords used to become `severity=` and
        # `status=` query params here. GET /sources/ai/alert declares neither
        # (AIAlertController.find: teamId, type, start, end, anomalyId, ownerId,
        # resolved, Pageable — verified 2026-08-28 against origin/develop), so
        # they never filtered anything: the caller got the unfiltered list back
        # and believed it was severity-filtered. They are no longer sent.

        # Parse metric type keywords using user-validated metrics
        all_metrics = [metric.value for metric in MetricType]
        metric_keywords = {
            "cost": [m for m in all_metrics if "COST" in m],
            "token": [m for m in all_metrics if "TOKEN" in m],
            "error": [m for m in all_metrics if "ERROR" in m],
            "request": [m for m in all_metrics if "REQUEST" in m],
            "performance": [
                m for m in all_metrics if any(perf in m for perf in ["PER_MINUTE", "RATE"])
            ],
        }

        for keyword, _ in metric_keywords.items():
            if keyword in query_lower:
                # Could add metric filtering in the future
                break

        return filters

    @handle_alert_tool_errors("list_alerts")
    async def list_alerts(
        self,
        client: ReveniumClient,
        page: int = 0,
        size: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        query: Optional[str] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """List AI alerts with pagination and filtering.

        Args:
            client: Revenium API client
            page: Page number (0-based)
            size: Page size
            filters: Optional filters
            query: Optional natural language query

        Returns:
            Formatted response with alert list
        """
        logger.info(f"Listing alerts: page={page}, size={size}")

        filters = dict(filters) if filters else {}

        # A date range named in the question wins over explicit filters. An
        # undated question with no explicit dates reads the default window,
        # and the answer says so.
        default_window_note = ""
        window_from_query = False
        if query:
            date_range = self.date_parser.match_date_range(query)
            if date_range is not None:
                filters.update(date_range)
                window_from_query = True
            elif filters.get("start") is None and filters.get("end") is None:
                filters.update(self.date_parser.default_window())
                window_from_query = True
                default_window_note = (
                    " (no date range recognized in the question, so the last "
                    f"{DEFAULT_WINDOW_DAYS} days)"
                )

        # The platform takes start and end only as yyyy-MM-ddTHH:mm:ss.SSSZ.
        try:
            start, end = utc_instant_bounds(filters.get("start"), filters.get("end"))
        except CalendarRangeError as exc:
            reason = str(exc).replace("start_date", "start").replace("end_date", "end")
            raise ToolError(
                message=f"Window refused: {reason}",
                error_code=ErrorCodes.INVALID_PARAMETER,
                field="query" if window_from_query else _WINDOW_FILTER_NAMES.get(exc.field, "filters"),
                suggestions=[ALERT_HISTORY_DATE_FORMS],
            ) from exc
        for key, bound in (("start", start), ("end", end)):
            if bound is None:
                filters.pop(key, None)
            else:
                filters[key] = bound
        window_line = _window_line(start, end, default_window_note)

        try:
            response = await client.get_alerts(page=page, size=size, **filters)
        except ReveniumAPIError as exc:
            if exc.status_code == 400:
                raise _platform_refusal(exc, filters, window_from_query) from exc
            raise

        # Extract alerts from response
        alerts = client._extract_embedded_data(response)
        page_info = client._extract_pagination_info(response)

        if not alerts:
            no_alerts_text = "📋 **No alerts found**\n\nNo alerts match your criteria."
            if window_line:
                no_alerts_text += f"\n\n{window_line}"
            return [TextContent(type="text", text=no_alerts_text)]

        # Format the response with enhanced field mapping
        alert_list = []
        for alert in alerts:
            # Enhanced field mapping for alert history
            alert_name = self._extract_alert_name(alert)
            triggered_time = self._format_timestamp(self._extract_triggered_time(alert))
            resolved_time = self._format_timestamp(self._extract_resolved_time(alert))
            state = self._extract_alert_state(alert)
            condition = self._extract_threshold_condition(alert)
            metric_type = self._extract_metric_type(alert)
            alert_type = self._extract_alert_type(alert)
            period_duration = self._extract_period_duration(alert)
            triggered_value = self._extract_triggered_value(alert)
            team_info = self._extract_team_info(alert)
            duration = self._calculate_duration(alert)
            pre_rule_activity = self._extract_pre_rule_activity(alert)

            # Use resolved status for display (for alert history events)
            resolved = alert.get("resolved", False)
            status_text = "Resolved" if resolved else "Active"

            change_lines = "".join(
                f"  • {label}: {value}\n" for label, value in self._extract_change_details(alert)
            )
            alert_text = (
                f"**{alert_name}** ({status_text})\n"
                f"  • ID: `{alert.get('id', 'N/A')}`\n"
                f"  • State: {state}\n"
                f"  • Type: {alert_type}\n"
                f"  • Metric: {metric_type}\n"
                f"  • Condition: {condition}\n"
                f"  • Triggered Value: {triggered_value}\n"
                f"{change_lines}"
                f"  • Period: {period_duration}\n"
                f"  • Team: {team_info}\n"
                f"  • Detected: {triggered_time}\n"
                f"  • Resolved: {resolved_time or 'Still Active'}\n"
                f"  • Duration: {duration}"
            )
            if pre_rule_activity:
                alert_text += f"\n  • {PRE_RULE_ACTIVITY_LABEL}: {pre_rule_activity}"
            alert_list.append(alert_text)

        # Create pagination info
        total_pages = page_info.get("totalPages", 1)
        current_page = page + 1
        total_elements = page_info.get("totalElements", len(alerts))

        result_text = (
            f"**AI Alerts** (Page {current_page} of {total_pages})\n\n"
            f'**Note**: These are a history of triggered alerts. To see alert definitions/rules, use `resource_type="anomalies"` with `action="list"`\n\n'
            f"Found {len(alerts)} alerts (Total: {total_elements})\n\n"
            + (f"{window_line}\n\n" if window_line else "")
            + "\n\n".join(alert_list)
        )

        if query:
            result_text = f'🔍 **Query:** "{query}"\n\n{result_text}'

        name_search = filters.get(_NAME_SEARCH_PARAMETER)
        if _name_search_ignored(name_search, alerts):
            note = unapplied_filter_note(NAME_SEARCH_FIELD, name_search, "firings")
            result_text = f"{note}\n\n{result_text}"

        return [TextContent(type="text", text=result_text)]

    @handle_alert_tool_errors("get_alert")
    async def get_alert(
        self, client: ReveniumClient, alert_id: str
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Get a specific alert by ID.

        Args:
            client: Revenium API client
            alert_id: ID of the alert to retrieve

        Returns:
            Formatted response with alert details
        """
        # Validate alert ID
        alert_id = validate_alert_id(alert_id)

        logger.info(f"Getting alert: {alert_id}")

        # On dev a well-formed id this team has no alert under answers 403
        # (404 for one that never existed), folded into AlertNotFoundError
        # (BACK-1142). A malformed id answers 400, which ReveniumClient._request
        # already reports as "Invalid Alert ID". A 5xx is a broken service, not
        # a missing alert (BACK-4705).
        try:
            alert = await client.get_alert_by_id(alert_id)
        except ReveniumAPIError as e:
            if e.status_code in (403, 404):
                raise AlertNotFoundError(alert_id) from e
            if e.status_code is not None and e.status_code >= 500:
                raise ToolError(
                    message=(
                        f"The alerts service answered HTTP {e.status_code} (a server "
                        f"error) while reading alert '{alert_id}'. This does not mean "
                        "the alert is missing; try again shortly."
                    ),
                    error_code=ErrorCodes.API_ERROR,
                    field="alert_id",
                    value=alert_id,
                ) from e
            raise

        # Enhanced field extraction for alert history
        alert_name = self._extract_alert_name(alert)
        triggered_time = self._format_timestamp(self._extract_triggered_time(alert))
        resolved_time = self._format_timestamp(self._extract_resolved_time(alert))
        state = self._extract_alert_state(alert)
        condition = self._extract_threshold_condition(alert)
        metric_type = self._extract_metric_type(alert)
        alert_type = self._extract_alert_type(alert)
        period_duration = self._extract_period_duration(alert)
        triggered_value = self._extract_triggered_value(alert)
        team_info = self._extract_team_info(alert)
        duration = self._calculate_duration(alert)
        pre_rule_activity = self._extract_pre_rule_activity(alert)

        # Use resolved status for display (for alert history events)
        resolved = alert.get("resolved", False)

        # Get description from nested anomaly object
        anomaly = alert.get("anomaly", {})
        description = (
            anomaly.get("description", "No description")
            if isinstance(anomaly, dict)
            else "No description"
        )

        change_lines = "".join(
            f"**{label}:** {value}\n" for label, value in self._extract_change_details(alert)
        )
        result_text = (
            f"**Alert Event Details**\n\n"
            f"**Alert Name:** {alert_name}\n"
            f"**Event ID:** `{alert.get('id', 'N/A')}`\n"
            f"**State:** {state}\n"
            f"**Type:** {alert_type}\n"
            f"**Metric:** {metric_type}\n"
            f"**Condition:** {condition}\n"
            f"**Triggered Value:** {triggered_value}\n"
            f"{change_lines}"
            f"**Period:** {period_duration}\n"
            f"**Team:** {team_info}\n"
            f"**Description:** {description}\n"
            f"**Detected:** {triggered_time}\n"
            f"**Resolved:** {resolved_time or 'Still Active'}\n"
            f"**Duration:** {duration}\n"
            f"**Resolved Status:** {'Yes' if resolved else 'No'}"
        )

        if pre_rule_activity:
            result_text += f"\n**{PRE_RULE_ACTIVITY_LABEL}:** {pre_rule_activity}"

        # Add additional API response details
        filters = alert.get("filters", [])
        if filters:
            result_text += f"\n\n**Filters:** {len(filters)} configured"
            for i, filter_item in enumerate(filters):
                if isinstance(filter_item, dict):
                    result_text += f"\n  {i+1}. {filter_item}"

        slack_configs = alert.get("slackConfigurations", [])
        webhook_configs = alert.get("webhookConfigurations", [])
        if slack_configs or webhook_configs:
            result_text += "\n\n**Integrations:**"
            if slack_configs:
                result_text += f"\n  • Slack: {len(slack_configs)} configured"
            if webhook_configs:
                result_text += f"\n  • Webhooks: {len(webhook_configs)} configured"

        # Add percentage flag if relevant
        is_percentage = alert.get("isPercentage", False)
        if is_percentage:
            result_text += "\n\n**Note:** Threshold is configured as a percentage value"

        # Add trigger persistence duration if available
        trigger_duration = alert.get("triggerAfterPersistsDuration")
        if trigger_duration:
            result_text += f"\n**Trigger Persistence:** {trigger_duration}"

        # Add group by information if available
        group_by = alert.get("groupBy")
        if group_by:
            result_text += f"\n**Grouped By:** {group_by}"

        # Add resource type and links
        resource_type = alert.get("resourceType")
        if resource_type:
            result_text += f"\n**Resource Type:** {resource_type}"

        links = alert.get("_links", {})
        if links and isinstance(links, dict):
            self_link = links.get("self", {}).get("href")
            if self_link:
                result_text += f"\n**API Link:** {self_link}"

        return [TextContent(type="text", text=result_text)]

    @handle_alert_tool_errors("update_alert")
    async def update_alert(
        self, client: ReveniumClient, alert_id: str, update_data: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Update an existing alert.

        Args:
            client: Revenium API client
            alert_id: ID of the alert to update
            update_data: Data to update

        Returns:
            Formatted response with updated alert details
        """
        # Validate alert ID
        alert_id = validate_alert_id(alert_id)

        if not isinstance(update_data, dict):
            raise ValidationError(
                message="update_data must be a dictionary",
                field="update_data",
                value=type(update_data).__name__,
                expected="Dictionary with update fields",
            )

        logger.info(f"Updating alert: {alert_id}")

        # Call the API client method
        updated_alert = await client.update_alert(alert_id, update_data)

        # Enhanced field extraction for updated alert
        alert_name = self._extract_alert_name(updated_alert)
        state = self._extract_alert_state(updated_alert)

        result_text = (
            f"**Alert Updated Successfully**\n\n"
            f"**Name:** {alert_name}\n"
            f"**ID:** `{updated_alert.get('id', 'N/A')}`\n"
            f"**State:** {state}\n"
            f"**Updated:** {updated_alert.get('updated_at', 'N/A')}"
        )

        return [TextContent(type="text", text=result_text)]

    @handle_alert_tool_errors("delete_alert")
    async def delete_alert(
        self, client: ReveniumClient, alert_id: str
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Delete an alert.

        Args:
            client: Revenium API client
            alert_id: ID of the alert to delete

        Returns:
            Formatted response confirming deletion
        """
        # Validate alert ID
        alert_id = validate_alert_id(alert_id)

        logger.info(f"Deleting alert: {alert_id}")

        # Call the API client method
        await client.delete_alert(alert_id)

        result_text = (
            f"**Alert Deleted Successfully**\n\n"
            f"**ID:** `{alert_id}`\n"
            f"The alert has been permanently removed."
        )

        return [TextContent(type="text", text=result_text)]

    @handle_alert_tool_errors("acknowledge_alert")
    async def acknowledge_alert(
        self, client: ReveniumClient, alert_id: str, acknowledged_by: Optional[str] = None
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Acknowledge an alert.

        Args:
            client: Revenium API client
            alert_id: ID of the alert to acknowledge
            acknowledged_by: Who acknowledged the alert

        Returns:
            Formatted response confirming acknowledgment
        """
        # Validate alert ID
        alert_id = validate_alert_id(alert_id)

        logger.info(f"Acknowledging alert: {alert_id}")

        # Prepare update data
        update_data = {
            "status": "acknowledged",
            "acknowledged_at": datetime.now(timezone.utc).isoformat(),
        }

        if acknowledged_by:
            update_data["acknowledged_by"] = acknowledged_by

        # Call the API client method
        updated_alert = await client.update_alert(alert_id, update_data)

        # Enhanced field extraction
        alert_name = self._extract_alert_name(updated_alert)

        result_text = (
            f"**Alert Acknowledged Successfully**\n\n"
            f"**Name:** {alert_name}\n"
            f"**ID:** `{alert_id}`\n"
            f"**Status:** Acknowledged\n"
            f"**Acknowledged By:** {acknowledged_by or 'System'}\n"
            f"**Acknowledged At:** {update_data['acknowledged_at']}"
        )

        return [TextContent(type="text", text=result_text)]

    def _extract_alert_name(self, alert: Dict[str, Any]) -> str:
        """Extract alert name from alert history response."""
        # For alert history, the name comes from the nested anomaly object
        anomaly = alert.get("anomaly", {})
        if isinstance(anomaly, dict):
            # Try name and label from the anomaly definition
            for field in ["name", "label"]:
                value = anomaly.get(field)
                if value and isinstance(value, str) and value.strip():
                    return str(value.strip())

        # Fallback to alert event fields
        for field in ["name", "label", "description", "title"]:
            value = alert.get(field)
            if value and isinstance(value, str) and value.strip():
                return str(value.strip())

        # If no name found, construct from alert event ID
        alert_id = alert.get("id")
        if alert_id:
            return f"Alert Event {alert_id}"

        return "Untitled Alert"

    def _extract_triggered_time(self, alert: Dict[str, Any]) -> Optional[str]:
        """Extract triggered timestamp from alert history response."""
        # For alert history, use the triggeredTimestamp field
        triggered_timestamp = alert.get("triggeredTimestamp")
        if triggered_timestamp:
            if isinstance(triggered_timestamp, str):
                return triggered_timestamp
            elif hasattr(triggered_timestamp, "isoformat"):
                return str(triggered_timestamp.isoformat())
            else:
                return str(triggered_timestamp)

        # Fallback to other timestamp fields
        for field in ["created", "triggered_at", "trigger_timestamp", "detectedTime"]:
            value = alert.get(field)
            if value:
                if isinstance(value, str):
                    return value
                elif hasattr(value, "isoformat"):
                    return str(value.isoformat())
                else:
                    return str(value)
        return None

    def _extract_resolved_time(self, alert: Dict[str, Any]) -> Optional[str]:
        """Extract resolved timestamp from alert history response."""
        # For alert history, use the resolvedTimestamp field
        resolved_timestamp = alert.get("resolvedTimestamp")
        if resolved_timestamp:
            if isinstance(resolved_timestamp, str):
                return resolved_timestamp
            elif hasattr(resolved_timestamp, "isoformat"):
                return str(resolved_timestamp.isoformat())
            else:
                return str(resolved_timestamp)

        # Fallback to other resolution timestamp fields
        for field in ["updated", "resolved_at", "resolvedTime", "resolved_timestamp"]:
            value = alert.get(field)
            if value:
                if isinstance(value, str):
                    return value
                elif hasattr(value, "isoformat"):
                    return str(value.isoformat())
                else:
                    return str(value)
        return None

    def _extract_alert_state(self, alert: Dict[str, Any]) -> str:
        """Extract alert state from alert history response."""
        # For alert history, use the resolved boolean field first
        resolved = alert.get("resolved")
        if resolved is not None:
            return "Resolved" if resolved else "Firing"

        # Check if we have resolvedTimestamp to determine state
        resolved_timestamp = alert.get("resolvedTimestamp")
        if resolved_timestamp is not None:
            return "Resolved"  # Has resolution timestamp

        # Check for triggeredTimestamp - if present but no resolution, it's firing
        triggered_timestamp = alert.get("triggeredTimestamp")
        if triggered_timestamp is not None:
            return "Firing"  # Triggered but not resolved

        # Fallback: check the nested anomaly firing status
        anomaly = alert.get("anomaly", {})
        if isinstance(anomaly, dict):
            firing = anomaly.get("firing")
            enabled = anomaly.get("enabled")

            if enabled is False:
                return "Disabled"
            elif firing:
                return "Firing"
            else:
                return "Ready"

        # Final fallback to traditional state/status fields
        state = alert.get("state") or alert.get("status", "unknown")
        if not isinstance(state, str):
            state = str(state) if state is not None else "unknown"

        state_mapping = {
            "open": "Firing",
            "active": "Firing",
            "firing": "Firing",
            "resolved": "Resolved",
            "closed": "Resolved",
            "acknowledged": "Acknowledged",
            "acked": "Acknowledged",
        }

        return state_mapping.get(state.lower(), state.title())

    def _calculate_duration(self, alert: Dict[str, Any]) -> str:
        """Calculate alert duration if timestamps are available."""
        triggered = self._extract_triggered_time(alert)
        resolved = self._extract_resolved_time(alert)

        if not triggered:
            return "N/A"

        try:
            if dateutil is None:
                return "N/A (dateutil not available)"

            triggered_dt = dateutil.parser.parse(triggered)

            if resolved:
                resolved_dt = dateutil.parser.parse(resolved)
                duration = resolved_dt - triggered_dt

                # Format duration in a human-readable way
                total_seconds = int(duration.total_seconds())
                if total_seconds < 60:
                    return f"{total_seconds}s"
                elif total_seconds < 3600:
                    minutes = total_seconds // 60
                    seconds = total_seconds % 60
                    return f"{minutes}m {seconds}s"
                else:
                    hours = total_seconds // 3600
                    minutes = (total_seconds % 3600) // 60
                    return f"{hours}h {minutes}m"
            else:
                # Alert is still active, calculate time since triggered
                from datetime import datetime, timezone

                now = datetime.now(timezone.utc)
                if triggered_dt.tzinfo is None:
                    triggered_dt = triggered_dt.replace(tzinfo=timezone.utc)
                duration = now - triggered_dt

                total_seconds = int(duration.total_seconds())
                if total_seconds < 60:
                    return f"{total_seconds}s (ongoing)"
                elif total_seconds < 3600:
                    minutes = total_seconds // 60
                    return f"{minutes}m (ongoing)"
                else:
                    hours = total_seconds // 3600
                    minutes = (total_seconds % 3600) // 60
                    return f"{hours}h {minutes}m (ongoing)"

        except Exception as e:
            logger.debug(f"Error calculating duration: {e}")
            return "N/A"

    def _extract_threshold_condition(self, alert: Dict[str, Any]) -> str:
        """Extract threshold condition from alert history response."""
        # For alert history, get threshold info from the nested anomaly object
        anomaly = alert.get("anomaly", {})
        if isinstance(anomaly, dict):
            operator_type = anomaly.get("operatorType")
            threshold = anomaly.get("threshold")

            if operator_type and threshold is not None:
                operator_symbol = OPERATOR_LABELS.get(operator_type, operator_type)
                threshold_str = self._format_threshold(alert, threshold)
                return f"{operator_symbol} {threshold_str}"

        # Fallback to direct alert fields
        operator_type = alert.get("operatorType")
        threshold = alert.get("threshold")

        if operator_type and threshold is not None:
            operator_symbol = OPERATOR_LABELS.get(operator_type, operator_type)
            threshold_str = self._format_threshold(alert, threshold)
            return f"{operator_symbol} {threshold_str}"

        return "N/A"

    def _format_threshold(self, alert: Dict[str, Any], threshold: Any) -> str:
        """A rule threshold: a percentage as given, a number in the metric's unit."""
        if self._extract_is_percentage(alert):
            return f"{threshold}%"
        if isinstance(threshold, (int, float)) and not isinstance(threshold, bool):
            return format_alert_value(threshold, self._extract_metric_type(alert))
        return str(threshold)

    def _extract_is_percentage(self, alert: Dict[str, Any]) -> bool:
        """Whether the rule's threshold is a percentage, read from the nested anomaly first.

        The measured values keep the metric's unit whatever this says.
        """
        anomaly = alert.get("anomaly")
        rule = {**alert, **anomaly} if isinstance(anomaly, dict) else alert
        return threshold_is_percentage(rule)

    def _extract_metric_type(self, alert: Dict[str, Any]) -> str:
        """Extract metric type from alert history response."""
        # For alert history, get metric type from the nested anomaly object
        anomaly = alert.get("anomaly", {})
        if isinstance(anomaly, dict):
            metric_type = anomaly.get("metricType")
            if metric_type and isinstance(metric_type, str):
                return str(metric_type.strip())

        # Fallback to direct alert fields
        metric_type = alert.get("metricType")
        if metric_type and isinstance(metric_type, str):
            return str(metric_type.strip())

        # Try other field names as fallback
        for field in ["metric_type", "metric", "metric_name"]:
            value = alert.get(field)
            if value and isinstance(value, str) and value.strip():
                return str(value.strip())

        return "N/A"

    def _extract_anomaly_name(self, alert: Dict[str, Any]) -> str:
        """Extract anomaly name from alert data."""
        # Based on the actual API response structure:
        # The alert itself IS the anomaly, so use the alert name
        # This is different from our original assumption

        # Try the alert's own name/label first
        for field in ["name", "label"]:
            value = alert.get(field)
            if value and isinstance(value, str) and value.strip():
                return str(value.strip())

        # Try other anomaly-specific field names as fallback
        for field in ["anomaly_name", "anomalyName", "anomaly_title"]:
            value = alert.get(field)
            if value and isinstance(value, str) and value.strip():
                return str(value.strip())

        # Fall back to anomaly ID if name not available
        anomaly_id = alert.get("id") or alert.get("anomaly_id") or alert.get("anomalyId")
        if anomaly_id:
            return f"ID: {anomaly_id}"

        return "N/A"

    def _extract_triggered_value(self, alert: Dict[str, Any]) -> str:
        """Extract the triggered value from alert history response."""
        # For alert history, get the actual value that triggered the alert
        triggered_value = alert.get("triggeredValue")
        if triggered_value is None:
            return "N/A"
        return self._in_metric_unit(alert, triggered_value)

    def _extract_change_details(self, alert: Dict[str, Any]) -> List[Tuple[str, str]]:
        """The (label, value) lines of a change or model maker firing, in reading order.

        The platform leaves each field out on budget firings, on other threshold firings
        and on firings recorded before it existed, so an absent field adds no line.
        """
        details = []
        previous = self._extract_previous_period_value(alert)
        if previous:
            details.append(("Previous Period Value", previous))
        measured = self._period_span(alert.get("measuredPeriodStart"), alert.get("measuredPeriodEnd"))
        if measured:
            details.append(("Measured Period", measured))
        change = self._extract_change(alert)
        if change:
            details.append(("Change", change))
        return details

    def _extract_previous_period_value(self, alert: Dict[str, Any]) -> Optional[str]:
        value = alert.get("previousPeriodValue")
        if value is None:
            return None
        rendered = self._in_metric_unit(alert, value)
        # The firing carries no previous-period end: the platform's previous period
        # ends at measuredPeriodStart (AIAlertResource.previousPeriodStart, release/v2.29.0).
        window = self._period_span(alert.get("previousPeriodStart"), alert.get("measuredPeriodStart"))
        return f"{rendered} ({window})" if window else rendered

    def _extract_change(self, alert: Dict[str, Any]) -> Optional[str]:
        value = alert.get("changeValue")
        if value is None:
            return None
        if not is_finite_number(value):
            return _without_unit_or_sign(value)
        if alert.get("changeUnit") == "PERCENT":
            rendered = render_rounded_amount(value, min_decimals=0, grouped=True)
            return _with_plus_when_positive(f"{rendered}%", value)
        return _with_plus_when_positive(self._in_metric_unit(alert, value), value)

    def _in_metric_unit(self, alert: Dict[str, Any], value: Any) -> str:
        """A measured value of the rule's metric; isPercentage says only how the threshold reads.

        The platform's alert monitor never reads isPercentage: triggeredValue and
        previousPeriodValue are totals of the metric itself (AIAlertResource, release/v2.29.0).
        """
        if not is_finite_number(value):
            return _without_unit_or_sign(value)
        return format_alert_value(value, self._extract_metric_type(alert))

    def _period_span(self, start: Any, end: Any) -> Optional[str]:
        if start and end:
            return f"{self._format_timestamp(start)} to {self._format_timestamp(end)}"
        if start:
            return f"from {self._format_timestamp(start)}"
        if end:
            return f"up to {self._format_timestamp(end)}"
        return None

    def _extract_alert_type(self, alert: Dict[str, Any]) -> str:
        """Extract alert type from alert history response."""
        # For alert history, get alert type from the nested anomaly object
        anomaly = alert.get("anomaly", {})
        if isinstance(anomaly, dict):
            alert_type = anomaly.get("alertType")
            if alert_type and isinstance(alert_type, str):
                # Make it more readable
                type_mapping = {
                    "CUMULATIVE_USAGE": "Cumulative Usage",
                    "THRESHOLD": "Threshold",
                    "RELATIVE_CHANGE": "Relative Change",
                }
                return str(type_mapping.get(alert_type, alert_type.replace("_", " ").title()))

        # Fallback to direct alert fields
        alert_type = alert.get("alertType")
        if alert_type and isinstance(alert_type, str):
            type_mapping = {
                "CUMULATIVE_USAGE": "Cumulative Usage",
                "THRESHOLD": "Threshold",
                "RELATIVE_CHANGE": "Relative Change",
            }
            return str(type_mapping.get(alert_type, alert_type.replace("_", " ").title()))
        return "N/A"

    def _extract_period_duration(self, alert: Dict[str, Any]) -> str:
        """Extract period duration from alert history response."""
        # For alert history, get period duration from the nested anomaly object
        anomaly = alert.get("anomaly", {})
        if isinstance(anomaly, dict):
            period = anomaly.get("periodDuration")
            if period and isinstance(period, str):
                # Make it more readable
                period_mapping = {
                    "ONE_MINUTE": "1 minute",
                    "FIVE_MINUTES": "5 minutes",
                    "FIFTEEN_MINUTES": "15 minutes",
                    "THIRTY_MINUTES": "30 minutes",
                    "HOURLY": "Hourly",
                    "DAILY": "Daily",
                    "WEEKLY": "Weekly",
                    "MONTHLY": "Monthly",
                }
                return str(period_mapping.get(period, period.replace("_", " ").title()))

        # Fallback to direct alert fields
        period = alert.get("periodDuration")
        if period and isinstance(period, str):
            period_mapping = {
                "ONE_MINUTE": "1 minute",
                "FIVE_MINUTES": "5 minutes",
                "FIFTEEN_MINUTES": "15 minutes",
                "THIRTY_MINUTES": "30 minutes",
                "HOURLY": "Hourly",
                "DAILY": "Daily",
                "WEEKLY": "Weekly",
                "MONTHLY": "Monthly",
            }
            return str(period_mapping.get(period, period.replace("_", " ").title()))
        return "N/A"

    def _extract_notification_addresses(self, alert: Dict[str, Any]) -> str:
        """Extract notification addresses from alert data."""
        # Based on the actual API response structure:
        # 'notificationAddresses' - array of email addresses
        addresses = alert.get("notificationAddresses", [])
        if addresses and isinstance(addresses, list):
            return ", ".join(addresses)
        return "None"

    def _extract_team_info(self, alert: Dict[str, Any]) -> str:
        """Extract team information from alert data."""
        # Based on the actual API response structure:
        # 'team' - nested object with team details
        team = alert.get("team", {})
        if isinstance(team, dict):
            team_label = team.get("label", team.get("name", ""))
            team_id = team.get("id", "")
            if team_label:
                return f"{team_label} ({team_id})" if team_id else team_label
            elif team_id:
                return str(team_id)
        return "N/A"

    def _extract_pre_rule_activity(self, alert: Dict[str, Any]) -> Optional[str]:
        """Describe the pre-rule activity an alert counted, if it counted any.

        Returns None when the alert counted none and when the payload predates
        includesPreRuleActivity, so those alerts render exactly as before.
        """
        if alert.get("includesPreRuleActivity"):
            return PRE_RULE_ACTIVITY_VALUE
        return None

    def _extract_severity(self, alert: Dict[str, Any]) -> str:
        """Extract severity from alert data."""
        # Try different field names for severity
        for field in ["severity", "priority", "level"]:
            value = alert.get(field)
            if value and isinstance(value, str) and value.strip():
                return str(value.strip().title())

        # Try to get from threshold violation
        threshold_violation = alert.get("threshold_violation")
        if threshold_violation and isinstance(threshold_violation, dict):
            severity = threshold_violation.get("severity")
            if severity and isinstance(severity, str):
                return str(severity.strip().title())

        # Default severity
        return "Medium"

    def _format_timestamp(self, timestamp: Optional[str]) -> str:
        """Format timestamp for display."""
        if not timestamp:
            return "N/A"

        try:
            if dateutil is None:
                # Fallback: return first 19 characters if dateutil not available
                return timestamp[:19] if len(timestamp) >= 19 else timestamp

            dt = dateutil.parser.parse(timestamp)
            # Format as readable datetime
            return str(dt.strftime("%Y-%m-%d %H:%M:%S UTC"))
        except Exception as e:
            logger.debug(f"Error formatting timestamp {timestamp}: {e}")
            # Return first 19 characters (YYYY-MM-DD HH:MM:SS) if parsing fails
            return timestamp[:19] if len(timestamp) >= 19 else timestamp
