"""Unit tests for AnomalyManager in alerts/anomaly_manager.py.

Tests formatting helpers, validation logic, notification processing,
and CRUD operations with mocked API client.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from src.revenium_mcp_server.alerts.anomaly_manager import AnomalyManager
from src.revenium_mcp_server.client import ReveniumAPIError
from src.revenium_mcp_server.common.error_handling import ToolError
from src.revenium_mcp_server.exceptions import ValidationError
from tests.unit.anomaly_platform_fake import answer


@pytest.fixture
def manager():
    return AnomalyManager()


# ---------------------------------------------------------------------------
# _format_frequency_info: maps API period codes to human-readable strings
# ---------------------------------------------------------------------------


class TestFormatFrequencyInfo:
    def test_known_frequencies(self, manager):
        assert manager._format_frequency_info("ONE_MINUTE") == "Every minute"
        assert manager._format_frequency_info("FIVE_MINUTES") == "Every 5 minutes"
        assert manager._format_frequency_info("ONE_HOUR") == "Every hour"
        assert manager._format_frequency_info("ONE_DAY") == "Daily"
        assert manager._format_frequency_info("SEVEN_DAYS") == "Weekly"
        assert manager._format_frequency_info("THIRTY_DAYS") == "Monthly"

    def test_unknown_frequency_passthrough(self, manager):
        assert manager._format_frequency_info("UNKNOWN_PERIOD") == "UNKNOWN_PERIOD"


# ---------------------------------------------------------------------------
# _format_trigger_duration_info: maps trigger persistence codes
# ---------------------------------------------------------------------------


class TestFormatTriggerDurationInfo:
    def test_known_durations(self, manager):
        assert manager._format_trigger_duration_info("FIVE_MINUTES") == "5 minutes"
        assert manager._format_trigger_duration_info("ONE_HOUR") == "1 hour"
        assert manager._format_trigger_duration_info("ONE_DAY") == "1 day"
        assert manager._format_trigger_duration_info("SEVEN_DAYS") == "1 week"

    def test_unknown_duration_passthrough(self, manager):
        assert manager._format_trigger_duration_info("CUSTOM_DURATION") == "CUSTOM_DURATION"


# ---------------------------------------------------------------------------
# _format_notification_summary: concise notification count for list views
# ---------------------------------------------------------------------------


class TestFormatNotificationSummary:
    def test_email_only(self, manager):
        data = {"notificationAddresses": ["a@b.com", "c@d.com"]}
        assert manager._format_notification_summary(data) == "2 emails"

    def test_single_email(self, manager):
        data = {"notificationAddresses": ["a@b.com"]}
        assert manager._format_notification_summary(data) == "1 email"

    def test_slack_only(self, manager):
        data = {"slackConfigurations": ["cfg-1", "cfg-2", "cfg-3"]}
        assert manager._format_notification_summary(data) == "3 Slack"

    def test_email_and_slack(self, manager):
        data = {
            "notificationAddresses": ["a@b.com"],
            "slackConfigurations": ["cfg-1"],
        }
        result = manager._format_notification_summary(data)
        assert "1 email" in result
        assert "1 Slack" in result

    def test_no_notifications(self, manager):
        assert manager._format_notification_summary({}) == "No notifications"


# ---------------------------------------------------------------------------
# _process_advanced_configuration: copies advanced fields to validated dict
# ---------------------------------------------------------------------------


class TestProcessAdvancedConfiguration:
    def test_notification_addresses(self, manager):
        validated = {}
        manager._process_advanced_configuration(
            {"notification_addresses": ["a@b.com"]}, validated
        )
        assert validated["notification_addresses"] == ["a@b.com"]

    def test_alert_type_snake_case(self, manager):
        validated = {}
        manager._process_advanced_configuration({"alert_type": "THRESHOLD"}, validated)
        assert validated["alert_type"] == "THRESHOLD"

    def test_alert_type_camel_case(self, manager):
        validated = {}
        manager._process_advanced_configuration({"alertType": "CUMULATIVE_USAGE"}, validated)
        assert validated["alert_type"] == "CUMULATIVE_USAGE"

    def test_empty_lists_ignored(self, manager):
        validated = {}
        manager._process_advanced_configuration(
            {"notification_addresses": [], "filters": []}, validated
        )
        assert "notification_addresses" not in validated
        assert "filters" not in validated


# ---------------------------------------------------------------------------
# _has_direct_api_format / _validate_direct_api_format
# ---------------------------------------------------------------------------


class TestHasDirectApiFormat:
    def test_complete_api_format(self, manager):
        data = {
            "alertType": "THRESHOLD",
            "metricType": "TOTAL_COST",
            "operatorType": "GREATER_THAN",
            "threshold": 100,
        }
        assert manager._has_direct_api_format(data) is True

    def test_missing_fields(self, manager):
        assert manager._has_direct_api_format({"alertType": "THRESHOLD"}) is False
        assert manager._has_direct_api_format({}) is False


class TestValidateDirectApiFormat:
    def test_valid_data(self, manager):
        data = {
            "alertType": "THRESHOLD",
            "metricType": "TOTAL_COST",
            "operatorType": "GREATER_THAN",
            "threshold": 100,
        }
        result = manager._validate_direct_api_format(data)
        assert result["alertType"] == "THRESHOLD"
        assert result["threshold"] == 100.0

    def test_invalid_alert_type_raises(self, manager):
        data = {
            "alertType": "INVALID_TYPE",
            "metricType": "TOTAL_COST",
            "operatorType": "GREATER_THAN",
            "threshold": 100,
        }
        with pytest.raises(ValidationError):
            manager._validate_direct_api_format(data)

    def test_invalid_threshold_raises(self, manager):
        data = {
            "alertType": "THRESHOLD",
            "metricType": "TOTAL_COST",
            "operatorType": "GREATER_THAN",
            "threshold": "not-a-number",
        }
        with pytest.raises(ValidationError):
            manager._validate_direct_api_format(data)

    def test_missing_required_field_raises(self, manager):
        data = {
            "alertType": "THRESHOLD",
            "metricType": "TOTAL_COST",
            # missing operatorType and threshold
        }
        with pytest.raises(ValidationError):
            manager._validate_direct_api_format(data)

    def test_optional_period_duration_validated(self, manager):
        data = {
            "alertType": "THRESHOLD",
            "metricType": "TOTAL_COST",
            "operatorType": "GREATER_THAN",
            "threshold": 100,
            "periodDuration": "INVALID_PERIOD",
        }
        with pytest.raises(ToolError) as refusal:
            manager._validate_direct_api_format(data)
        assert refusal.value.field == "periodDuration"

    def test_optional_boolean_validated(self, manager):
        data = {
            "alertType": "THRESHOLD",
            "metricType": "TOTAL_COST",
            "operatorType": "GREATER_THAN",
            "threshold": 100,
            "isPercentage": "not-a-bool",
        }
        with pytest.raises(ValidationError):
            manager._validate_direct_api_format(data)

    def test_optional_list_validated(self, manager):
        data = {
            "alertType": "THRESHOLD",
            "metricType": "TOTAL_COST",
            "operatorType": "GREATER_THAN",
            "threshold": 100,
            "notificationAddresses": "not-a-list",
        }
        with pytest.raises(ValidationError):
            manager._validate_direct_api_format(data)

    def test_increases_by_with_non_relative_change_raises(self, manager):
        data = {
            "alertType": "THRESHOLD",
            "metricType": "TOTAL_COST",
            "operatorType": "INCREASES_BY",
            "threshold": 10,
        }
        with pytest.raises(ValidationError) as exc_info:
            manager._validate_direct_api_format(data)
        assert "RELATIVE_CHANGE" in exc_info.value.message

    def test_decreases_by_with_non_relative_change_raises(self, manager):
        data = {
            "alertType": "CUMULATIVE_USAGE",
            "metricType": "TOTAL_COST",
            "operatorType": "DECREASES_BY",
            "threshold": 10,
        }
        with pytest.raises(ValidationError) as exc_info:
            manager._validate_direct_api_format(data)
        assert "RELATIVE_CHANGE" in exc_info.value.message

    def test_relative_change_with_threshold_operator_raises(self, manager):
        data = {
            "alertType": "RELATIVE_CHANGE",
            "metricType": "TOTAL_COST",
            "operatorType": "GREATER_THAN",
            "threshold": 10,
        }
        with pytest.raises(ValidationError) as exc_info:
            manager._validate_direct_api_format(data)
        assert "relative operator" in exc_info.value.message

    def test_relative_change_with_increases_by_valid(self, manager):
        data = {
            "alertType": "RELATIVE_CHANGE",
            "metricType": "TOTAL_COST",
            "operatorType": "INCREASES_BY",
            "threshold": 10,
        }
        result = manager._validate_direct_api_format(data)
        assert result["alertType"] == "RELATIVE_CHANGE"
        assert result["operatorType"] == "INCREASES_BY"

    def test_relative_change_with_decreases_by_valid(self, manager):
        data = {
            "alertType": "RELATIVE_CHANGE",
            "metricType": "TOTAL_COST",
            "operatorType": "DECREASES_BY",
            "threshold": 10,
        }
        result = manager._validate_direct_api_format(data)
        assert result["alertType"] == "RELATIVE_CHANGE"
        assert result["operatorType"] == "DECREASES_BY"


# ---------------------------------------------------------------------------
# _process_convenience_notification_fields
# ---------------------------------------------------------------------------


class TestProcessConvenienceNotificationFields:
    def test_email_convenience(self, manager):
        data = {"email": "user@co.com", "alertType": "THRESHOLD"}
        result = manager._process_convenience_notification_fields(data)
        assert "email" not in result
        assert result["notificationAddresses"] == ["user@co.com"]

    def test_slack_config_id_convenience(self, manager):
        data = {"slackConfigId": "slack-123"}
        result = manager._process_convenience_notification_fields(data)
        assert "slackConfigId" not in result
        assert result["slackConfigurations"] == ["slack-123"]

    def test_tracking_period_daily(self, manager):
        data = {"trackingPeriod": "daily"}
        result = manager._process_convenience_notification_fields(data)
        assert result["periodDuration"] == "DAILY"

    def test_tracking_period_monthly(self, manager):
        data = {"trackingPeriod": "monthly"}
        result = manager._process_convenience_notification_fields(data)
        assert result["periodDuration"] == "MONTHLY"

    def test_tracking_period_unknown_passthrough(self, manager):
        data = {"trackingPeriod": "biweekly"}
        result = manager._process_convenience_notification_fields(data)
        assert result["periodDuration"] == "biweekly"

    def test_does_not_duplicate_email(self, manager):
        data = {
            "email": "user@co.com",
            "notificationAddresses": ["user@co.com"],
        }
        result = manager._process_convenience_notification_fields(data)
        assert result["notificationAddresses"] == ["user@co.com"]

    def test_empty_email_ignored(self, manager):
        data = {"email": "  "}
        result = manager._process_convenience_notification_fields(data)
        assert "notificationAddresses" not in result


# ---------------------------------------------------------------------------
# Async CRUD operations
# ---------------------------------------------------------------------------


class TestListAnomalies:
    @pytest.mark.asyncio
    async def test_empty_response_no_anomalies(self, manager):
        client = MagicMock()
        client.get_anomalies = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[])
        client._extract_pagination_info = MagicMock(
            return_value={"totalElements": 0, "totalPages": 1}
        )

        result = await manager.list_anomalies(client)
        assert "No AI anomalies found" in result[0].text

    @pytest.mark.asyncio
    async def test_page_beyond_results(self, manager):
        client = MagicMock()
        client.get_anomalies = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[])
        client._extract_pagination_info = MagicMock(
            return_value={"totalElements": 10, "totalPages": 2}
        )

        result = await manager.list_anomalies(client, page=5)
        assert "beyond available results" in result[0].text

    @pytest.mark.asyncio
    async def test_formats_anomaly_list(self, manager):
        anomaly = {
            "id": "anom-1",
            "name": "Cost Spike",
            "alertType": "THRESHOLD",
            "metricType": "TOTAL_COST",
            "enabled": True,
            "threshold": 100,
            "createdAt": "2024-01-15T10:00:00Z",
            "filters": [],
        }
        client = MagicMock()
        client.get_anomalies = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[anomaly])
        client._extract_pagination_info = MagicMock(
            return_value={"totalPages": 1, "totalElements": 1}
        )

        result = await manager.list_anomalies(client)
        text = result[0].text
        assert "Cost Spike" in text
        assert "anom-1" in text
        assert "Enabled" in text

    @pytest.mark.asyncio
    async def test_filter_summary_single_filter(self, manager):
        anomaly = {
            "id": "anom-2",
            "name": "Filtered",
            "enabled": True,
            "filters": [{"dimension": "MODEL", "operator": "CONTAINS", "value": "gpt-4"}],
            "createdAt": "2024-01-15",
        }
        client = MagicMock()
        client.get_anomalies = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[anomaly])
        client._extract_pagination_info = MagicMock(
            return_value={"totalPages": 1, "totalElements": 1}
        )

        result = await manager.list_anomalies(client)
        text = result[0].text
        assert "MODEL" in text
        assert "gpt-4" in text

    @pytest.mark.asyncio
    async def test_persistence_duration_shown(self, manager):
        anomaly = {
            "id": "anom-3",
            "name": "Persistent",
            "enabled": True,
            "filters": [],
            "triggerAfterPersistsDuration": "FIVE_MINUTES",
            "createdAt": "2024-01-15",
        }
        client = MagicMock()
        client.get_anomalies = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[anomaly])
        client._extract_pagination_info = MagicMock(
            return_value={"totalPages": 1, "totalElements": 1}
        )

        result = await manager.list_anomalies(client)
        assert "5 minutes" in result[0].text


class TestGetAnomaly:
    @pytest.mark.asyncio
    async def test_formats_anomaly_details(self, manager):
        anomaly = {
            "id": "anom-1",
            "name": "Cost Alert",
            "enabled": True,
            "description": "Monitors total cost",
            "createdAt": "2024-01-15",
            "updatedAt": "2024-01-16",
            "alertType": "THRESHOLD",
            "metricType": "TOTAL_COST",
            "operatorType": "GREATER_THAN",
            "threshold": 100,
            "periodDuration": "FIFTEEN_MINUTES",
        }
        client = MagicMock()
        client.get_anomaly_by_id = AsyncMock(return_value=anomaly)
        client.get_slack_configuration_by_id = AsyncMock()

        result = await manager.get_anomaly(client, "anom-1")
        text = result[0].text
        assert "Cost Alert" in text
        assert "TOTAL_COST" in text
        assert "> $100.00" in text
        assert "15 minutes" in text or "Every 15 minutes" in text

    @pytest.mark.asyncio
    async def test_shows_filters(self, manager):
        anomaly = {
            "id": "anom-2",
            "name": "Filtered Alert",
            "filters": [{"dimension": "PROVIDER", "operator": "IS", "value": "openai"}],
        }
        client = MagicMock()
        client.get_anomaly_by_id = AsyncMock(return_value=anomaly)
        client.get_slack_configuration_by_id = AsyncMock()

        result = await manager.get_anomaly(client, "anom-2")
        text = result[0].text
        assert "PROVIDER" in text
        assert "openai" in text


FIRING_STATE_CASES = [
    ({"enabled": True, "firingState": "FIRING"}, "Enabled; firing state: Firing"),
    ({"enabled": True, "firingState": "NOT_FIRING"}, "Enabled; firing state: Not firing"),
    (
        {"enabled": True, "firingState": "UNKNOWN"},
        "Enabled; firing state: Unknown (could not be read just now)",
    ),
    ({"enabled": False, "firingState": "FIRING"}, "Disabled; last firing state: Firing"),
    ({"enabled": True, "firingState": "THROTTLED"}, "Enabled; firing state: THROTTLED"),
]

ABSENT_FIRING_STATE_CASES = [
    ({"enabled": True}, "Enabled"),
    ({"enabled": True, "firingState": None}, "Enabled"),
    ({"enabled": False}, "Disabled"),
]


def _list_client(anomaly):
    client = MagicMock()
    client.get_anomalies = AsyncMock(return_value={})
    client._extract_embedded_data = MagicMock(return_value=[anomaly])
    client._extract_pagination_info = MagicMock(
        return_value={"totalPages": 1, "totalElements": 1}
    )
    return client


def _get_client(anomaly):
    client = MagicMock()
    client.get_anomaly_by_id = AsyncMock(return_value=anomaly)
    client.get_slack_configuration_by_id = AsyncMock()
    return client


class TestFiringState:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("fields,expected", FIRING_STATE_CASES)
    async def test_list_row_shows_firing_state_beside_status(self, manager, fields, expected):
        anomaly = {"id": "anom-1", "name": "Cost Spike", "filters": [], **fields}

        result = await manager.list_anomalies(_list_client(anomaly))

        assert f"  • {expected}\n" in result[0].text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fields,expected", FIRING_STATE_CASES)
    async def test_details_show_firing_state_beside_status(self, manager, fields, expected):
        anomaly = {"id": "anom-1", "name": "Cost Spike", **fields}

        result = await manager.get_anomaly(_get_client(anomaly), "anom-1")

        assert f"**Status:** {expected}\n" in result[0].text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fields,expected", ABSENT_FIRING_STATE_CASES)
    async def test_list_row_without_firing_state_shows_status_only(
        self, manager, fields, expected
    ):
        anomaly = {"id": "anom-1", "name": "Cost Spike", "filters": [], **fields}

        result = await manager.list_anomalies(_list_client(anomaly))

        text = result[0].text
        assert f"  • {expected}\n" in text
        assert "firing state" not in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fields,expected", ABSENT_FIRING_STATE_CASES)
    async def test_details_without_firing_state_show_status_only(
        self, manager, fields, expected
    ):
        anomaly = {"id": "anom-1", "name": "Cost Spike", **fields}

        result = await manager.get_anomaly(_get_client(anomaly), "anom-1")

        text = result[0].text
        assert f"**Status:** {expected}\n" in text
        assert "firing state" not in text


class TestGetAnomalyNotFound:
    """BACK-2938: the default manage_alerts get lands here, and the platform
    answers 403 for an id that simply does not exist."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [403, 404])
    async def test_unknown_id_reads_as_not_found(self, manager, status):
        client = MagicMock()
        client.get_anomaly_by_id = AsyncMock(
            side_effect=ReveniumAPIError("Access Denied", status_code=status)
        )

        with pytest.raises(ToolError) as exc_info:
            await manager.get_anomaly(client, "jM7Bz8P")
        text = exc_info.value.message

        assert exc_info.value.error_code == "ANOMALY_NOT_FOUND"
        assert "jM7Bz8P" in text
        assert "not found" in text.lower()
        assert "Access Denied" not in text
        assert "403" not in text

    @pytest.mark.asyncio
    async def test_server_error_propagates(self, manager):
        """A 500 is a backend outage, not evidence the anomaly is missing.

        Folding it into not-found would send the caller looking for a deleted
        record instead of a broken service.
        """
        client = MagicMock()
        client.get_anomaly_by_id = AsyncMock(
            side_effect=ReveniumAPIError("internal server error", status_code=500)
        )

        with pytest.raises(ReveniumAPIError) as exc_info:
            await manager.get_anomaly(client, "anom-1")

        assert exc_info.value.status_code == 500

    @pytest.mark.asyncio
    async def test_other_status_propagates(self, manager):
        """A 502 is an upstream failure, not evidence the anomaly is missing."""
        client = MagicMock()
        client.get_anomaly_by_id = AsyncMock(
            side_effect=ReveniumAPIError("bad gateway", status_code=502)
        )

        with pytest.raises(ReveniumAPIError):
            await manager.get_anomaly(client, "anom-1")


class TestCreateAnomaly:
    @pytest.mark.asyncio
    async def test_non_dict_returns_error(self, manager):
        """Validation errors are caught by the decorator and raised flagged."""
        client = MagicMock()
        with pytest.raises(ToolError) as exc_info:
            await manager.create_anomaly(client, "not-a-dict")
        assert "must be a dictionary" in exc_info.value.message

    @pytest.mark.asyncio
    async def test_missing_name_returns_error(self, manager):
        client = MagicMock()
        with pytest.raises(ToolError) as exc_info:
            await manager.create_anomaly(client, {"metricType": "TOTAL_COST"})
        assert "name" in exc_info.value.message.lower()

    @pytest.mark.asyncio
    async def test_missing_rules_and_api_format_returns_error(self, manager):
        """Must have either detection_rules or direct API format."""
        client = MagicMock()
        with pytest.raises(ToolError) as exc_info:
            await manager.create_anomaly(client, {"name": "Test Alert"})
        text = exc_info.value.message
        assert "detection_rules" in text or "required" in text.lower()

    @pytest.mark.asyncio
    async def test_successful_create_with_direct_api_format(self, manager):
        created = {
            "id": "new-1",
            "name": "Budget Alert",
            "alertType": "CUMULATIVE_USAGE",
            "metricType": "TOTAL_COST",
            "operatorType": "GREATER_THAN",
            "threshold": 1000,
            "enabled": True,
            "createdAt": "2024-01-15",
        }
        client = MagicMock()
        client.team_id = "team-1"
        client.create_anomaly = AsyncMock(return_value=created)

        result = await manager.create_anomaly(
            client,
            {
                "name": "Budget Alert",
                "alertType": "CUMULATIVE_USAGE",
                "metricType": "TOTAL_COST",
                "operatorType": "GREATER_THAN",
                "threshold": 1000,
            },
        )
        text = result[0].text
        assert "Created Successfully" in text
        assert "Budget Alert" in text


class TestUpdateAnomaly:
    @pytest.mark.asyncio
    async def test_non_dict_returns_error(self, manager):
        """Validation errors are caught by the decorator and raised flagged."""
        client = MagicMock()
        with pytest.raises(ToolError) as exc_info:
            await manager.update_anomaly(client, "anom-1", "bad")
        assert "must be a dictionary" in exc_info.value.message

    @pytest.mark.asyncio
    async def test_email_field_conversion(self, manager):
        """Email convenience field should be converted to notificationAddresses."""
        current = {"id": "anom-1", "name": "Test", "enabled": True}
        client = MagicMock()
        client.get_anomaly_by_id = AsyncMock(return_value=current)
        client.update_anomaly = AsyncMock(side_effect=_stores_the_body)
        client.get_slack_configuration_by_id = AsyncMock()

        await manager.update_anomaly(client, "anom-1", {"email": "test@co.com"})
        call_args = client.update_anomaly.call_args[0]
        merged_data = call_args[1]
        assert merged_data["notificationAddresses"] == ["test@co.com"]

    @pytest.mark.asyncio
    async def test_period_minutes_conversion(self, manager):
        """period_minutes should be converted to periodDuration."""
        current = {"id": "anom-1", "name": "Test"}
        client = MagicMock()
        client.get_anomaly_by_id = AsyncMock(return_value=current)
        client.update_anomaly = AsyncMock(side_effect=_stores_the_body)
        client.get_slack_configuration_by_id = AsyncMock()

        await manager.update_anomaly(client, "anom-1", {"period_minutes": 15})
        merged_data = client.update_anomaly.call_args[0][1]
        assert merged_data["periodDuration"] == "FIFTEEN_MINUTES"

    @pytest.mark.asyncio
    async def test_invalid_period_minutes_returns_error(self, manager):
        """Invalid period_minutes caught by the decorator and raised flagged."""
        current = {"id": "anom-1", "name": "Test"}
        client = MagicMock()
        client.get_anomaly_by_id = AsyncMock(return_value=current)

        with pytest.raises(ToolError) as exc_info:
            await manager.update_anomaly(client, "anom-1", {"period_minutes": 99})
        text = exc_info.value.message.lower()
        assert "period_minutes" in text or "invalid" in text

    @pytest.mark.asyncio
    async def test_is_percentage_bool_conversion(self, manager):
        current = {"id": "anom-1", "name": "Test"}
        client = MagicMock()
        client.get_anomaly_by_id = AsyncMock(return_value=current)
        client.update_anomaly = AsyncMock(side_effect=_stores_the_body)
        client.get_slack_configuration_by_id = AsyncMock()

        await manager.update_anomaly(client, "anom-1", {"is_percentage": "true"})
        merged_data = client.update_anomaly.call_args[0][1]
        assert merged_data["isPercentage"] is True

    @pytest.mark.asyncio
    async def test_tracking_period_conversion(self, manager):
        current = {"id": "anom-1", "name": "Test"}
        client = MagicMock()
        client.get_anomaly_by_id = AsyncMock(return_value=current)
        client.update_anomaly = AsyncMock(side_effect=_stores_the_body)
        client.get_slack_configuration_by_id = AsyncMock()

        await manager.update_anomaly(client, "anom-1", {"tracking_period": "monthly"})
        merged_data = client.update_anomaly.call_args[0][1]
        assert merged_data["periodDuration"] == "MONTHLY"


def _stores_the_body(_anomaly_id, body):
    return dict(body)


class TestDeleteAnomaly:
    @pytest.mark.asyncio
    async def test_successful_delete(self, manager):
        client = MagicMock()
        client.delete_anomaly = AsyncMock(return_value=None)

        result = await manager.delete_anomaly(client, "anom-1")
        assert "Deleted Successfully" in result[0].text
        assert "anom-1" in result[0].text


class TestClearAllAnomalies:
    @pytest.mark.asyncio
    async def test_no_anomalies_to_clear(self, manager):
        client = MagicMock()
        client.get_anomalies = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[])

        result = await manager.clear_all_anomalies(client)
        assert "No anomalies to clear" in result[0].text

    @pytest.mark.asyncio
    async def test_clears_all_anomalies(self, manager):
        client = MagicMock()
        client.get_anomalies = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(
            return_value=[{"id": "a1"}, {"id": "a2"}, {"id": "a3"}]
        )
        client.delete_anomaly = AsyncMock(return_value=None)

        result = await manager.clear_all_anomalies(client)
        text = result[0].text
        assert "3" in text
        assert client.delete_anomaly.call_count == 3

    @pytest.mark.asyncio
    async def test_partial_failure_warning(self, manager):
        """Should warn when some deletions fail."""
        client = MagicMock()
        client.get_anomalies = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(
            return_value=[{"id": "a1"}, {"id": "a2"}]
        )
        client.delete_anomaly = AsyncMock(side_effect=[None, Exception("API error")])

        result = await manager.clear_all_anomalies(client)
        text = result[0].text
        assert "1" in text  # 1 deleted
        assert "could not be deleted" in text

    @staticmethod
    def _client_over(rows, delete_side_effect):
        client = MagicMock()
        client.get_anomalies = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=rows)
        client.delete_anomaly = AsyncMock(side_effect=delete_side_effect)
        return client

    @pytest.mark.asyncio
    async def test_every_delete_refused_says_nothing_was_cleared_and_why(self, manager):
        rows = [{"id": f"a{index}", "name": f"Budget {index}"} for index in range(1, 4)]
        client = self._client_over(
            rows, ReveniumAPIError("HTTP 403: Access denied", status_code=403)
        )

        flagged, text = await answer(manager.clear_all_anomalies(client))

        assert flagged is True
        assert "Anomalies Not Cleared" in text
        assert "Cleared Successfully" not in text
        assert "Partly" not in text
        assert "**Deleted:** 0 of 3 anomalies" in text
        for row in rows:
            assert f"{row['name']} ({row['id']}): HTTP 403: Access denied" in text
        assert client.delete_anomaly.await_count == 3

    @pytest.mark.asyncio
    async def test_a_nameless_alert_is_listed_by_its_id(self, manager):
        rows = [{"id": "a0", "name": "Budget 0"}, {"id": "a1", "name": None}]
        client = self._client_over(
            rows, [None, ReveniumAPIError("HTTP 403: Access denied", status_code=403)]
        )

        flagged, text = await answer(manager.clear_all_anomalies(client))

        assert flagged is False
        assert "a1 (no name): HTTP 403: Access denied" in text
        assert "None (a1)" not in text

    @pytest.mark.asyncio
    async def test_a_refused_delete_is_named_with_the_platform_reason(self, manager):
        rows = [{"id": f"a{index}", "name": f"Budget {index}"} for index in range(1, 4)]
        client = self._client_over(
            rows,
            [
                None,
                ReveniumAPIError(
                    "HTTP 403: Access denied\n\n**Suggestions:** retry", status_code=403
                ),
                None,
            ],
        )

        result = await manager.clear_all_anomalies(client)
        text = result[0].text

        assert "Anomalies Partly Cleared" in text
        assert "**Deleted:** 2 of 3 anomalies" in text
        refused_lines = [line for line in text.splitlines() if line.startswith("Budget 2 (a2): ")]
        assert len(refused_lines) == 1
        assert refused_lines[0].endswith("HTTP 403: Access denied **Suggestions:** retry")
        assert "(a1):" not in text
        assert "(a3):" not in text

    @pytest.mark.asyncio
    async def test_more_than_ten_refusals_list_ten_and_count_the_rest(self, manager):
        rows = [{"id": f"a{index}", "name": f"Budget {index}"} for index in range(1, 13)]
        client = self._client_over(
            rows, ReveniumAPIError("HTTP 403: Access denied", status_code=403)
        )

        flagged, text = await answer(manager.clear_all_anomalies(client))

        assert flagged is True
        refused_lines = [line for line in text.splitlines() if line.endswith(": HTTP 403: Access denied")]
        assert len(refused_lines) == 10
        assert "... and 2 more" in text


class TestFormatNotificationConfiguration:
    @pytest.mark.asyncio
    async def test_no_notifications(self, manager):
        client = MagicMock()
        result = await manager._format_notification_configuration(client, {})
        assert "No notifications configured" in result

    @pytest.mark.asyncio
    async def test_email_notifications(self, manager):
        client = MagicMock()
        data = {"notificationAddresses": ["admin@co.com", "ops@co.com"]}
        result = await manager._format_notification_configuration(client, data)
        assert "admin@co.com" in result
        assert "ops@co.com" in result

    @pytest.mark.asyncio
    async def test_slack_notifications_fetched(self, manager):
        client = MagicMock()
        client.get_slack_configuration_by_id = AsyncMock(
            return_value={
                "name": "Prod Alerts",
                "channelName": "alerts",
                "teamName": "Engineering",
            }
        )
        data = {"slackConfigurations": ["slack-1"]}
        result = await manager._format_notification_configuration(client, data)
        assert "Prod Alerts" in result
        assert "#alerts" in result

    @pytest.mark.asyncio
    async def test_slack_fetch_failure_graceful(self, manager):
        client = MagicMock()
        client.get_slack_configuration_by_id = AsyncMock(
            side_effect=Exception("Not found")
        )
        data = {"slackConfigurations": ["slack-1"]}
        result = await manager._format_notification_configuration(client, data)
        assert "Details unavailable" in result


_PERCENT_RULE = {
    "id": "5jgY4G",
    "name": "Spend jumps >20% week-over-week",
    "alertType": "RELATIVE_CHANGE",
    "metricType": "TOTAL_COST",
    "operatorType": "PERCENT_INCREASE",
    "threshold": 20.0,
    "isPercentage": True,
    "enabled": True,
    "filters": [],
}

_DOLLAR_RULE = {
    "id": "l3mYaA",
    "name": "Monthly Budget",
    "alertType": "CUMULATIVE_USAGE",
    "metricType": "TOTAL_COST",
    "operatorType": "GREATER_THAN",
    "threshold": 6321.87,
    "isPercentage": False,
    "enabled": True,
    "filters": [],
}


def _listing_client(*anomalies):
    client = MagicMock()
    client.get_anomalies = AsyncMock(return_value={})
    client._extract_embedded_data = MagicMock(return_value=list(anomalies))
    client._extract_pagination_info = MagicMock(
        return_value={"totalPages": 1, "totalElements": len(anomalies)}
    )
    return client


def _reading_client(anomaly):
    client = MagicMock()
    client.get_anomaly_by_id = AsyncMock(return_value=anomaly)
    client.get_slack_configuration_by_id = AsyncMock()
    return client


class TestThresholdUnits:
    """A threshold always carries its unit: percent, dollars, or a plain count (BACK-4703)."""

    @pytest.mark.asyncio
    async def test_list_prints_percent_and_dollar_thresholds(self, manager):
        result = await manager.list_anomalies(_listing_client(_PERCENT_RULE, _DOLLAR_RULE))
        text = result[0].text
        assert "Threshold: 20.0% (percentage)" in text
        assert "Threshold: $6,321.87" in text

    @pytest.mark.asyncio
    async def test_get_prints_percent_increase_in_words(self, manager):
        result = await manager.get_anomaly(_reading_client(dict(_PERCENT_RULE)), "5jgY4G")
        assert "**Threshold:** increases by 20.0% (percentage)" in result[0].text

    @pytest.mark.asyncio
    async def test_get_prints_a_cost_threshold_in_dollars(self, manager):
        result = await manager.get_anomaly(_reading_client(dict(_DOLLAR_RULE)), "l3mYaA")
        assert "**Threshold:** > $6,321.87" in result[0].text

    @pytest.mark.asyncio
    async def test_percent_operator_without_flag_reads_as_percent(self, manager):
        rule = {key: value for key, value in _PERCENT_RULE.items() if key != "isPercentage"}

        listed = (await manager.list_anomalies(_listing_client(rule)))[0].text
        read = (await manager.get_anomaly(_reading_client(dict(rule)), "5jgY4G"))[0].text

        assert "Threshold: 20.0%" in listed
        assert "**Threshold:** increases by 20.0%" in read
        assert "$" not in listed
        assert "$" not in read

    @pytest.mark.asyncio
    async def test_error_rate_threshold_reads_as_percent(self, manager):
        rule = {
            **_DOLLAR_RULE,
            "alertType": "THRESHOLD",
            "metricType": "ERROR_RATE",
            "threshold": 5.0,
            "isPercentage": False,
        }

        listed = (await manager.list_anomalies(_listing_client(rule)))[0].text
        read = (await manager.get_anomaly(_reading_client(dict(rule)), "l3mYaA"))[0].text

        assert "Threshold: 5.0% (percentage)" in listed
        assert "**Threshold:** > 5.0% (percentage)" in read

    @pytest.mark.asyncio
    async def test_a_cost_limit_saved_with_the_percent_setting_reads_as_dollars(self, manager):
        rule = {**_DOLLAR_RULE, "isPercentage": True}

        listed = (await manager.list_anomalies(_listing_client(rule)))[0].text
        read = (await manager.get_anomaly(_reading_client(dict(rule)), "l3mYaA"))[0].text

        assert "Threshold: $6,321.87" in listed
        assert "**Threshold:** > $6,321.87" in read
        assert "percentage" not in listed
        assert "percentage" not in read

    @pytest.mark.asyncio
    async def test_token_count_threshold_has_no_dollar_sign(self, manager):
        rule = {
            **_DOLLAR_RULE,
            "alertType": "THRESHOLD",
            "metricType": "TOKEN_COUNT",
            "threshold": 1000000,
        }

        listed = (await manager.list_anomalies(_listing_client(rule)))[0].text
        read = (await manager.get_anomaly(_reading_client(dict(rule)), "l3mYaA"))[0].text

        assert "Threshold: 1,000,000" in listed or "Threshold: 1000000" in listed
        assert "$" not in listed
        assert "$" not in read


# ---------------------------------------------------------------------------
# BACK-7507: billingData and warnings on an alert rule, and confirmPerson
# ---------------------------------------------------------------------------

PERSON = "newhire@acme.com"
# Shaped like a fully qualified class name up to the @, which the error sanitizer shortens.
DOTTED_PERSON = "jane.doe.Smith@acme.com"

STALE_BILLING = {
    "code": "BILLING_DATA_STALE",
    "lastSyncedOn": "2026-11-25",
    "reason": "Billing data has not updated since 2026-11-25.",
}
STALE_BILLING_TEXT = (
    "BILLING_DATA_STALE: the billing data the rule reads has not updated for two full days, "
    "so it is not being checked against current spend. Billing data is complete through "
    "2026-11-25 (UTC)"
)
NO_SPEND_WARNING = {
    "code": "NO_SPEND_SEEN_FOR_PERSON",
    "message": "No spend that counts toward budgets seen under this value in the last 7 days.",
}
NO_SPEND_WARNING_TEXT = f"{NO_SPEND_WARNING['code']}: {NO_SPEND_WARNING['message']}"
NOT_CHECKED_WARNING = {
    "code": "PERSON_SPEND_NOT_CHECKED",
    "message": "The person's spend could not be read, so the budget was saved without the check.",
}


def _person_budget(**extra):
    return {
        "name": "New hire budget",
        "alertType": "CUMULATIVE_USAGE",
        "metricType": "TOTAL_COST",
        "operatorType": "GREATER_THAN",
        "threshold": 50,
        "periodDuration": "MONTHLY",
        "notificationAddresses": ["owner@acme.com"],
        "filters": [{"dimension": "SUBSCRIBER", "operator": "IS", "value": PERSON}],
        **extra,
    }


def _detection_rules_person_budget(**extra):
    return {
        "name": "New hire budget",
        "detection_rules": [
            {"rule_type": "THRESHOLD", "metric": "total_cost", "operator": ">", "value": 50, "time_window": "1h"}
        ],
        "notificationAddresses": ["owner@acme.com"],
        "filters": [{"dimension": "SUBSCRIBER", "operator": "IS", "value": PERSON}],
        **extra,
    }


def _creating_client(answer_fields):
    client = MagicMock()
    client.team_id = "team-1"
    client.create_anomaly = AsyncMock(
        side_effect=lambda body: {"id": "new-1", **body, **answer_fields}
    )
    client.get_slack_configuration_by_id = AsyncMock()
    return client


class TestBillingDataAndWarningsOnARule:
    @pytest.mark.asyncio
    async def test_get_shows_stale_billing_data_with_its_last_synced_day(self, manager):
        rule = {"id": "anom-1", "name": "Budget", "billingData": STALE_BILLING}

        text = (await manager.get_anomaly(_get_client(rule), "anom-1"))[0].text

        assert f"**Billing data:** {STALE_BILLING_TEXT}" in text
        assert STALE_BILLING["reason"] not in text

    @pytest.mark.asyncio
    async def test_get_shows_missing_billing_data_without_a_day(self, manager):
        rule = {
            "id": "anom-1",
            "name": "Budget",
            "billingData": {"code": "NO_BILLING_DATA", "lastSyncedOn": None, "reason": "No data."},
        }

        text = (await manager.get_anomaly(_get_client(rule), "anom-1"))[0].text

        assert (
            "**Billing data:** NO_BILLING_DATA: the rule has no billing data to read, "
            "so it is not being checked against current spend" in text
        )
        assert "complete through" not in text
        assert "None" not in text

    @pytest.mark.asyncio
    async def test_get_shows_each_warning_with_its_code_and_message(self, manager):
        rule = {"id": "anom-1", "name": "Budget", "warnings": [NO_SPEND_WARNING]}

        text = (await manager.get_anomaly(_get_client(rule), "anom-1"))[0].text

        assert f"**Warnings:**\n  • {NO_SPEND_WARNING_TEXT}" in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "fields", [{}, {"billingData": None, "warnings": None}, {"warnings": []}]
    )
    async def test_get_without_either_prints_no_heading(self, manager, fields):
        rule = {"id": "anom-1", "name": "Budget", **fields}

        text = (await manager.get_anomaly(_get_client(rule), "anom-1"))[0].text

        assert "Billing data" not in text
        assert "Warning" not in text

    @pytest.mark.asyncio
    async def test_list_rows_show_billing_data_and_warnings(self, manager):
        rule = {
            "id": "anom-1",
            "name": "Budget",
            "filters": [],
            "billingData": STALE_BILLING,
            "warnings": [NO_SPEND_WARNING],
        }

        text = (await manager.list_anomalies(_list_client(rule)))[0].text

        assert f"\n  • Billing data: {STALE_BILLING_TEXT}" in text
        assert f"\n  • Warning: {NO_SPEND_WARNING_TEXT}" in text

    @pytest.mark.asyncio
    async def test_list_rows_without_either_show_neither(self, manager):
        rule = {"id": "anom-1", "name": "Budget", "filters": []}

        text = (await manager.list_anomalies(_list_client(rule)))[0].text

        assert "Billing data" not in text
        assert "Warning" not in text

    @pytest.mark.asyncio
    async def test_create_shows_the_no_spend_warning(self, manager):
        client = _creating_client({"warnings": [NO_SPEND_WARNING]})

        text = (await manager.create_anomaly(client, _person_budget()))[0].text

        assert "Created Successfully" in text
        assert f"**Warnings:**\n  • {NO_SPEND_WARNING_TEXT}" in text

    @pytest.mark.asyncio
    async def test_create_without_warnings_prints_no_heading(self, manager):
        client = _creating_client({})

        text = (await manager.create_anomaly(client, _person_budget()))[0].text

        assert "Created Successfully" in text
        assert "Warning" not in text
        assert "Billing data" not in text

    @pytest.mark.asyncio
    async def test_update_shows_the_spend_not_checked_warning(self, manager):
        current = {"id": "anom-1", "name": "Budget", "enabled": True}
        client = MagicMock()
        client.get_anomaly_by_id = AsyncMock(return_value=current)
        client.update_anomaly = AsyncMock(
            side_effect=lambda _id, body: {**body, "warnings": [NOT_CHECKED_WARNING]}
        )
        client.get_slack_configuration_by_id = AsyncMock()

        text = (await manager.update_anomaly(client, "anom-1", {"name": "Renamed"}))[0].text

        assert "Updated Successfully" in text
        assert f"  • {NOT_CHECKED_WARNING['code']}: {NOT_CHECKED_WARNING['message']}" in text

    @pytest.mark.asyncio
    async def test_a_multi_line_warning_message_stays_on_its_bullet(self, manager):
        warning = {"code": "NO_SPEND_SEEN_FOR_PERSON", "message": "No spend yet.\n\n  • Fake bullet\r\nend"}
        rule = {"id": "anom-1", "name": "Budget", "warnings": [warning]}

        text = (await manager.get_anomaly(_get_client(rule), "anom-1"))[0].text

        assert "**Warnings:**\n  • NO_SPEND_SEEN_FOR_PERSON: No spend yet. • Fake bullet end" in text
        assert "\n  • Fake bullet" not in text

    @pytest.mark.asyncio
    async def test_an_overlong_warning_message_is_cut_at_the_shared_warning_bound(self, manager):
        from src.revenium_mcp_server.common.one_line import PLATFORM_WARNING_MAX_LENGTH

        message = "x" * (PLATFORM_WARNING_MAX_LENGTH + 100)
        rule = {"id": "anom-1", "name": "Budget", "warnings": [{"code": "LONG", "message": message}]}

        text = (await manager.get_anomaly(_get_client(rule), "anom-1"))[0].text

        shown = "x" * (PLATFORM_WARNING_MAX_LENGTH - 3) + "..."
        assert f"  • LONG: {shown}" in text
        assert "x" * (PLATFORM_WARNING_MAX_LENGTH - 2) not in text

    @pytest.mark.asyncio
    async def test_a_whitespace_only_message_leaves_the_code_alone(self, manager):
        rule = {
            "id": "anom-1",
            "name": "Budget",
            "warnings": [{"code": "NO_SPEND_SEEN_FOR_PERSON", "message": " \n\t "}],
        }

        text = (await manager.get_anomaly(_get_client(rule), "anom-1"))[0].text

        assert "**Warnings:**\n  • NO_SPEND_SEEN_FOR_PERSON" in text
        assert "NO_SPEND_SEEN_FOR_PERSON:" not in text

    @pytest.mark.asyncio
    async def test_a_whitespace_only_warning_prints_no_bullet(self, manager):
        rule = {
            "id": "anom-1",
            "name": "Budget",
            "filters": [],
            "warnings": [{"code": "  ", "message": "\n"}],
        }

        get_text = (await manager.get_anomaly(_get_client(rule), "anom-1"))[0].text
        list_text = (await manager.list_anomalies(_list_client(rule)))[0].text

        assert "Warning" not in get_text
        assert "Warning" not in list_text

    @pytest.mark.asyncio
    async def test_whitespace_only_billing_data_parts_are_missing(self, manager):
        blank_code = {"id": "anom-1", "name": "Budget", "billingData": {"code": "  ", "lastSyncedOn": "2026-11-25"}}
        blank_day = {"id": "anom-1", "name": "Budget", "billingData": {"code": "BILLING_DATA_STALE", "lastSyncedOn": " "}}

        blank_code_text = (await manager.get_anomaly(_get_client(blank_code), "anom-1"))[0].text
        blank_day_text = (await manager.get_anomaly(_get_client(blank_day), "anom-1"))[0].text

        assert "Billing data" not in blank_code_text
        assert "**Billing data:** BILLING_DATA_STALE: " in blank_day_text
        assert "complete through" not in blank_day_text

    def test_every_billing_data_code_the_contract_has_is_explained(self):
        from src.revenium_mcp_server.alerts.rule_notices import BILLING_DATA_STATES
        from src.revenium_mcp_server.generated.hypercurrent_models import AlertBillingDataResource

        contract_codes = AlertBillingDataResource.model_fields["code"].annotation

        assert set(BILLING_DATA_STATES) == {member.value for member in contract_codes}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("payload", [_person_budget, _detection_rules_person_budget])
    async def test_a_create_echoing_them_sends_neither(self, manager, payload):
        client = _creating_client({})

        await manager.create_anomaly(
            client, payload(billingData=STALE_BILLING, warnings=[NO_SPEND_WARNING])
        )

        sent = client.create_anomaly.await_args.args[0]
        assert sent["name"] == "New hire budget"
        assert "billingData" not in sent
        assert "warnings" not in sent


class TestConfirmPersonOnCreate:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("payload", [_person_budget, _detection_rules_person_budget])
    async def test_a_given_confirmation_is_sent_from_either_payload_shape(self, manager, payload):
        client = _creating_client({})

        await manager.create_anomaly(client, payload(confirmPerson=PERSON))

        assert client.create_anomaly.await_args.args[0]["confirmPerson"] == PERSON

    @pytest.mark.asyncio
    @pytest.mark.parametrize("payload", [_person_budget, _detection_rules_person_budget])
    async def test_without_a_confirmation_none_is_sent(self, manager, payload):
        client = _creating_client({})

        await manager.create_anomaly(client, payload())

        assert "confirmPerson" not in client.create_anomaly.await_args.args[0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("blank", [None, "", "   "])
    async def test_a_blank_confirmation_is_not_sent(self, manager, blank):
        client = _creating_client({})

        await manager.create_anomaly(client, _person_budget(confirmPerson=blank))

        assert "confirmPerson" not in client.create_anomaly.await_args.args[0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("not_text", [42, True, [PERSON]])
    async def test_a_confirmation_that_is_not_text_is_refused_and_nothing_created(
        self, manager, not_text
    ):
        client = _creating_client({})

        with pytest.raises(ToolError) as refusal:
            await manager.create_anomaly(client, _person_budget(confirmPerson=not_text))

        assert "confirmPerson" in refusal.value.message
        client.create_anomaly.assert_not_awaited()


# The platform's 400 for an unmatched one-person budget: ErrorHandler.handleInvalidRequestException
# around PersonValueValidator's refusal (hypercurrent develop).
def _person_not_recorded(person):
    instruction = (
        f"No spend that counts toward budgets is recorded under '{person}' for this team in the "
        "last 7 days, and it does not match a person in the team's directory. Check the address "
        "for a typo, add this person to the team's directory, or, if the address is right and "
        "their spend has not started yet, send confirmPerson with this value to save the budget "
        "anyway."
    )
    body = {
        "timestamp": "2026-12-15T13:00:00Z",
        "status": 400,
        "error": "Bad Request",
        "message": "Invalid request",
        "path": "/profitstream/v2/api/sources/ai/anomaly",
        "details": {"error": instruction},
        "errors": [
            {
                "code": "PERSON_NOT_RECORDED",
                "field": "filters",
                "value": person,
                "message": instruction.split(" Check")[0],
                "resolution": "Check the address for a typo, ... send confirmPerson with this value.",
            }
        ],
    }
    return instruction, body


SLACK_CONFIGURATION_PATH = "/profitstream/v2/api/configurations/slack/"


def _alert_tools_over_the_wire(stored_rule, refusal_body, requests=None):
    """The alert tool over a real ReveniumClient whose platform refuses every write with ``refusal_body``.

    The platform holds no Slack configuration; each request's path is appended to ``requests``.
    """
    import httpx

    from src.revenium_mcp_server.auth import AuthConfig
    from src.revenium_mcp_server.client import ReveniumClient
    from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement

    def respond(request):
        if requests is not None:
            requests.append(request.url.path)
        if SLACK_CONFIGURATION_PATH in request.url.path:
            return httpx.Response(404, json={"status": 404, "message": "Slack configuration not found"})
        if request.method == "GET":
            return httpx.Response(200, json=stored_rule)
        return httpx.Response(400, json=refusal_body)

    client = ReveniumClient(
        auth_config=AuthConfig(
            api_key="test_key_12345",
            team_id="team_abc",
            base_url="https://api.test.revenium.ai",
            timeout=10.0,
        )
    )
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    tools = AlertManagement()
    tools.get_client = AsyncMock(return_value=client)
    tools._post_alert_creation_prompting = AsyncMock(return_value="")
    return tools


class TestThePersonNotRecordedRefusalReachesTheCaller:
    """The platform's sentence already names confirmPerson and the value; the tool passes it on whole."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "person", [PERSON, "information@acme.com", "jsonsmith@acme.com", DOTTED_PERSON]
    )
    async def test_a_create_refusal_carries_the_platform_instruction(self, person):
        instruction, body = _person_not_recorded(person)
        tools = _alert_tools_over_the_wire({}, body)
        payload = _person_budget()
        payload["filters"][0]["value"] = person

        with pytest.raises(Exception) as refusal:
            await tools.handle_action("create", {"anomaly_data": payload})

        assert instruction in str(refusal.value)
        assert "data format issues" not in str(refusal.value)
        assert "Request Data Refused" not in str(refusal.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("person", [PERSON, "jsonsmith@acme.com", DOTTED_PERSON])
    async def test_an_update_refusal_carries_the_platform_instruction(self, person):
        instruction, body = _person_not_recorded(person)
        stored = {**_person_budget(), "id": "anom-1", "enabled": True}
        tools = _alert_tools_over_the_wire(stored, body)

        with pytest.raises(Exception) as refusal:
            await tools.handle_action(
                "update", {"anomaly_id": "anom-1", "anomaly_data": {"threshold": 75}}
            )

        assert instruction in str(refusal.value)
        assert "Request Data Refused" not in str(refusal.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["create", "update"])
    async def test_it_outranks_a_slack_configuration_the_organization_lacks(self, action):
        instruction, body = _person_not_recorded(PERSON)
        stored = {**_person_budget(), "id": "anom-1", "enabled": True}
        requests = []
        tools = _alert_tools_over_the_wire(stored, body, requests)
        arguments = (
            {"anomaly_data": _person_budget(slackConfigurations=["zzzzzz"])}
            if action == "create"
            else {"anomaly_id": "anom-1", "anomaly_data": {"threshold": 75, "slackConfigurations": ["zzzzzz"]}}
        )

        with pytest.raises(Exception) as refusal:
            await tools.handle_action(action, arguments)

        assert instruction in str(refusal.value)
        assert "Slack configuration" not in str(refusal.value)
        assert not any(SLACK_CONFIGURATION_PATH in path for path in requests)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["create", "update"])
    async def test_an_uncoded_refusal_still_names_the_missing_slack_configuration(self, action):
        stored = {**_person_budget(), "id": "anom-1", "enabled": True}
        uncoded = {"status": 400, "message": "Invalid request", "details": {"error": "Invalid request"}}
        tools = _alert_tools_over_the_wire(stored, uncoded)
        arguments = (
            {"anomaly_data": _person_budget(slackConfigurations=["zzzzzz"])}
            if action == "create"
            else {"anomaly_id": "anom-1", "anomaly_data": {"threshold": 75, "slackConfigurations": ["zzzzzz"]}}
        )

        with pytest.raises(Exception) as refusal:
            await tools.handle_action(action, arguments)

        assert "Slack configuration zzzzzz was not found in this organization" in str(refusal.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wrapped", [True, False], ids=["under-error_data", "bare-body"])
    async def test_a_coded_refusal_is_recognised_however_the_error_carries_its_body(
        self, manager, wrapped
    ):
        instruction, body = _person_not_recorded("jsonsmith@acme.com")
        client = _creating_client({})
        client.create_anomaly = AsyncMock(
            side_effect=ReveniumAPIError(
                f"HTTP 400: {instruction}",
                status_code=400,
                response_data={"error_data": body} if wrapped else body,
            )
        )

        with pytest.raises(Exception) as refusal:
            await manager.create_anomaly(client, _person_budget())

        assert instruction in str(refusal.value)
        assert "data format issues" not in str(refusal.value)


class TestAMalformedCreateRefusal:
    @pytest.mark.asyncio
    async def test_it_names_the_platform_text_and_not_the_debug_logs(self):
        """PR #673 review: a caller of a hosted server cannot read the server's debug logs."""
        from src.revenium_mcp_server.common.error_handling import format_structured_error

        platform_text = 'JSON parse error: Cannot deserialize value of type `PeriodDuration` from String "FORTNIGHTLY"'
        tools = _alert_tools_over_the_wire({}, {"status": 400, "message": platform_text})

        with pytest.raises(ToolError) as refusal:
            await tools.handle_action("create", {"anomaly_data": _person_budget()})

        rendered = format_structured_error(refusal.value)
        assert refusal.value.message == f"Alert creation failed: {platform_text}"
        assert "debug logs" not in rendered.lower()
        assert "create_threshold_alert" in rendered


class TestTheToolNamesConfirmPerson:
    @pytest.mark.asyncio
    async def test_the_input_schema_declares_it_inside_anomaly_data(self):
        from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement

        schema = await AlertManagement()._get_input_schema()

        field = schema["properties"]["anomaly_data"]["properties"]["confirmPerson"]
        assert field["type"] == ["string", "null"]
        assert "PERSON_NOT_RECORDED" in field["description"]
        assert "confirmPerson" in schema["properties"]["anomaly_data"]["description"]

    @pytest.mark.asyncio
    async def test_the_capabilities_name_it_on_create_and_update(self):
        from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement

        capabilities = await AlertManagement()._get_tool_capabilities()
        parameters = capabilities[0].parameters

        assert "confirmPerson" in parameters["create"]["anomaly_data"]
        assert "confirmPerson" in parameters["update"]["anomaly_data"]

    @pytest.mark.asyncio
    async def test_a_create_through_the_registered_tool_sends_it(self):
        from unittest.mock import patch

        from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement
        from tests.unit._helpers_registered_closures import call_through_the_boundary
        from tests.unit.anomaly_platform_fake import FakeAnomalyPlatform

        platform = FakeAnomalyPlatform()
        with patch.object(
            AlertManagement, "get_client", AsyncMock(return_value=platform)
        ), patch.object(
            AlertManagement, "_post_alert_creation_prompting", AsyncMock(return_value="")
        ):
            is_error, text, _ = await call_through_the_boundary(
                "_register_manage_alerts",
                "manage_alerts",
                {"action": "create", "anomaly_data": _person_budget(confirmPerson=PERSON)},
                execute=True,
            )

        assert not is_error, text
        assert platform.created_bodies[-1]["confirmPerson"] == PERSON
