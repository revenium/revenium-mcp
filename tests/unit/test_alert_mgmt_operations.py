"""Unit tests for Alert Management CRUD and Enable/Disable operations.

Covers:
- Part A: _handle_list, _handle_get, _handle_update, _handle_delete,
          _handle_clear_all, _handle_query
- Part B: _handle_enable_anomaly, _handle_disable_anomaly,
          _handle_enable_multiple, _handle_disable_multiple,
          _handle_enable_all_anomalies, _handle_disable_all_anomalies,
          _handle_toggle_anomaly_status, _handle_get_anomaly_status
"""

import ast
import re

import jsonschema
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from mcp.types import TextContent

from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement
from src.revenium_mcp_server.alerts.anomaly_manager import AnomalyManager
from src.revenium_mcp_server.client import ReveniumAPIError
from src.revenium_mcp_server.common.error_handling import ToolError
from src.revenium_mcp_server.alert_operators import rejected_operator_message
from src.revenium_mcp_server.validators import InputValidator
from tests.unit.anomaly_platform_fake import FakeAnomalyPlatform, answer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_client():
    """Create a mock ReveniumClient."""
    client = AsyncMock()
    client.get_anomaly_by_id = AsyncMock()
    client.update_anomaly = AsyncMock()
    client.get_anomalies = AsyncMock()
    client._extract_embedded_data = MagicMock()
    return client


@pytest.fixture
def alert_mgmt(mock_client):
    """AlertManagement with get_client patched to return mock_client."""
    tools = AlertManagement()
    tools.get_client = AsyncMock(return_value=mock_client)
    # Mock sub-managers so they don't hit the network
    tools.anomaly_manager = MagicMock()
    tools.alert_manager = MagicMock()
    return tools


def _text(content_list):
    """Extract text from a list of TextContent."""
    return content_list[0].text


# ===========================================================================
# Part A — CRUD Operations
# ===========================================================================

class TestHandleList:
    """Tests for _handle_list."""

    @pytest.mark.asyncio
    async def test_list_anomalies_routes_to_anomaly_operations(self, alert_mgmt, mock_client):
        """List with resource_type=anomalies delegates to _handle_anomaly_operations."""
        expected = [TextContent(type="text", text="anomaly list")]
        with patch.object(alert_mgmt, "_handle_anomaly_operations", new_callable=AsyncMock, return_value=expected) as mock_op:
            result = await alert_mgmt._handle_list(mock_client, {"resource_type": "anomalies"})
            mock_op.assert_called_once_with(mock_client, "list", {"resource_type": "anomalies"})
            assert result == expected

    @pytest.mark.asyncio
    async def test_list_alerts_calls_alert_manager(self, alert_mgmt, mock_client):
        """List with resource_type=alerts delegates to alert_manager.list_alerts."""
        expected = [TextContent(type="text", text="alert list")]
        alert_mgmt.alert_manager.list_alerts = AsyncMock(return_value=expected)
        result = await alert_mgmt._handle_list(mock_client, {"resource_type": "alerts"})
        alert_mgmt.alert_manager.list_alerts.assert_called_once()
        assert result == expected

    @pytest.mark.asyncio
    async def test_list_alerts_passes_pagination(self, alert_mgmt, mock_client):
        """Pagination params are forwarded to alert_manager.list_alerts."""
        expected = [TextContent(type="text", text="ok")]
        alert_mgmt.alert_manager.list_alerts = AsyncMock(return_value=expected)
        args = {"resource_type": "alerts", "page": 2, "size": 10, "filters": {"resolved": False}, "query": "cost"}
        await alert_mgmt._handle_list(mock_client, args)
        alert_mgmt.alert_manager.list_alerts.assert_called_once_with(mock_client, 2, 10, {"resolved": False}, "cost")

    @pytest.mark.asyncio
    async def test_list_alerts_defaults_pagination(self, alert_mgmt, mock_client):
        """Default pagination is page=0, size=20."""
        expected = [TextContent(type="text", text="ok")]
        alert_mgmt.alert_manager.list_alerts = AsyncMock(return_value=expected)
        await alert_mgmt._handle_list(mock_client, {"resource_type": "alerts"})
        alert_mgmt.alert_manager.list_alerts.assert_called_once_with(mock_client, 0, 20, {}, None)

    @pytest.mark.asyncio
    async def test_list_invalid_resource_type_raises(self, alert_mgmt, mock_client):
        """Invalid resource_type raises ToolError."""
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_list(mock_client, {"resource_type": "widgets"})
        assert "widgets" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_list_alerts_api_error_raises_tool_error(self, alert_mgmt, mock_client):
        """API error in list_alerts is wrapped in ToolError."""
        alert_mgmt.alert_manager.list_alerts = AsyncMock(side_effect=RuntimeError("connection refused"))
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_list(mock_client, {"resource_type": "alerts"})
        assert "Failed to list alerts" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_list_alerts_tool_error_reraises(self, alert_mgmt, mock_client):
        """ToolError from list_alerts is re-raised without wrapping."""
        original = ToolError(message="original error")
        alert_mgmt.alert_manager.list_alerts = AsyncMock(side_effect=original)
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_list(mock_client, {"resource_type": "alerts"})
        assert exc_info.value is original

    @pytest.mark.asyncio
    async def test_list_semantic_detection_when_no_resource_type(self, alert_mgmt, mock_client):
        """When resource_type is absent, _detect_semantic_intent is called."""
        expected = [TextContent(type="text", text="ok")]
        with patch.object(alert_mgmt, "_detect_semantic_intent", return_value="anomalies") as mock_detect:
            with patch.object(alert_mgmt, "_handle_anomaly_operations", new_callable=AsyncMock, return_value=expected):
                await alert_mgmt._handle_list(mock_client, {"query": "show me alerts"})
                mock_detect.assert_called_once()


class TestHandleGet:
    """Tests for _handle_get."""

    @pytest.mark.asyncio
    async def test_get_anomalies_routes_correctly(self, alert_mgmt, mock_client):
        """Get with resource_type=anomalies delegates to anomaly operations."""
        expected = [TextContent(type="text", text="anomaly detail")]
        with patch.object(alert_mgmt, "_handle_anomaly_operations", new_callable=AsyncMock, return_value=expected) as mock_op:
            result = await alert_mgmt._handle_get(mock_client, {"resource_type": "anomalies", "anomaly_id": "123"})
            mock_op.assert_called_once_with(mock_client, "get", {"resource_type": "anomalies", "anomaly_id": "123"})
            assert result == expected

    @pytest.mark.asyncio
    async def test_get_alerts_routes_correctly(self, alert_mgmt, mock_client):
        """Get with resource_type=alerts delegates to alert operations."""
        expected = [TextContent(type="text", text="alert detail")]
        with patch.object(alert_mgmt, "_handle_alert_operations", new_callable=AsyncMock, return_value=expected) as mock_op:
            result = await alert_mgmt._handle_get(mock_client, {"resource_type": "alerts", "alert_id": "456"})
            mock_op.assert_called_once_with(mock_client, "get", {"resource_type": "alerts", "alert_id": "456"})
            assert result == expected

    @pytest.mark.asyncio
    async def test_get_defaults_to_anomalies(self, alert_mgmt, mock_client):
        """When resource_type is missing, defaults to anomalies."""
        expected = [TextContent(type="text", text="ok")]
        with patch.object(alert_mgmt, "_handle_anomaly_operations", new_callable=AsyncMock, return_value=expected) as mock_op:
            await alert_mgmt._handle_get(mock_client, {"anomaly_id": "123"})
            mock_op.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_invalid_resource_type_raises(self, alert_mgmt, mock_client):
        """Invalid resource_type raises ToolError."""
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_get(mock_client, {"resource_type": "invalid"})
        assert "invalid" in str(exc_info.value).lower()


class TestHandleUpdate:
    """Tests for _handle_update."""

    @pytest.mark.asyncio
    async def test_update_anomalies_routes_correctly(self, alert_mgmt, mock_client):
        """Update with resource_type=anomalies delegates to anomaly operations."""
        expected = [TextContent(type="text", text="updated")]
        with patch.object(alert_mgmt, "_handle_anomaly_operations", new_callable=AsyncMock, return_value=expected) as mock_op:
            result = await alert_mgmt._handle_update(mock_client, {"resource_type": "anomalies", "anomaly_id": "123", "anomaly_data": {"name": "x"}})
            mock_op.assert_called_once()
            assert result == expected

    @pytest.mark.asyncio
    async def test_update_non_anomalies_raises(self, alert_mgmt, mock_client):
        """Update with resource_type=alerts raises ToolError (alerts are read-only)."""
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_update(mock_client, {"resource_type": "alerts"})
        assert "read-only" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_update_defaults_to_anomalies(self, alert_mgmt, mock_client):
        """When resource_type is missing, defaults to anomalies."""
        expected = [TextContent(type="text", text="ok")]
        with patch.object(alert_mgmt, "_handle_anomaly_operations", new_callable=AsyncMock, return_value=expected):
            result = await alert_mgmt._handle_update(mock_client, {"anomaly_id": "123", "anomaly_data": {"name": "x"}})
            assert result == expected

    @pytest.mark.asyncio
    async def test_update_dry_run_success(self, alert_mgmt, mock_client):
        """Dry run answers through the preview, which runs the update's checks and never writes."""
        expected = [TextContent(type="text", text="**DRY RUN MODE**")]
        alert_mgmt.anomaly_manager.preview_update = AsyncMock(return_value=expected)
        alert_mgmt.anomaly_manager.update_anomaly = AsyncMock()
        result = await alert_mgmt._handle_update(mock_client, {
            "resource_type": "anomalies",
            "dry_run": True,
            "anomaly_id": "123",
            "anomaly_data": {"name": "Test"}
        })
        assert result == expected
        alert_mgmt.anomaly_manager.preview_update.assert_awaited_once_with(
            mock_client, "123", {"name": "Test"}
        )
        alert_mgmt.anomaly_manager.update_anomaly.assert_not_called()

    @pytest.mark.asyncio
    async def test_update_dry_run_missing_id(self, alert_mgmt, mock_client):
        """Dry run with missing anomaly_id is refused like the live update."""
        with pytest.raises(ToolError) as refusal:
            await alert_mgmt._handle_update(mock_client, {
                "resource_type": "anomalies",
                "dry_run": True,
                "anomaly_data": {"name": "Test"}
            })
        assert refusal.value.field == "anomaly_id"

    @pytest.mark.asyncio
    async def test_update_dry_run_missing_data(self, alert_mgmt, mock_client):
        """Dry run with nothing to change is refused like the live update."""
        with pytest.raises(ToolError) as refusal:
            await alert_mgmt._handle_update(mock_client, {
                "resource_type": "anomalies",
                "dry_run": True,
                "anomaly_id": "123"
            })
        assert refusal.value.field == "update_data"


class TestHandleDelete:
    """Tests for _handle_delete."""

    @pytest.mark.asyncio
    async def test_delete_anomalies_routes_correctly(self, alert_mgmt, mock_client):
        """Delete with resource_type=anomalies delegates to anomaly operations."""
        expected = [TextContent(type="text", text="deleted")]
        with patch.object(alert_mgmt, "_handle_anomaly_operations", new_callable=AsyncMock, return_value=expected) as mock_op:
            result = await alert_mgmt._handle_delete(mock_client, {"resource_type": "anomalies", "anomaly_id": "123"})
            mock_op.assert_called_once_with(mock_client, "delete", {"resource_type": "anomalies", "anomaly_id": "123"})
            assert result == expected

    @pytest.mark.asyncio
    async def test_delete_non_anomalies_raises(self, alert_mgmt, mock_client):
        """Delete with resource_type=alerts raises ToolError."""
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_delete(mock_client, {"resource_type": "alerts"})
        assert "historical" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_delete_defaults_to_anomalies(self, alert_mgmt, mock_client):
        """When resource_type is missing, defaults to anomalies."""
        expected = [TextContent(type="text", text="ok")]
        with patch.object(alert_mgmt, "_handle_anomaly_operations", new_callable=AsyncMock, return_value=expected):
            result = await alert_mgmt._handle_delete(mock_client, {"anomaly_id": "123"})
            assert result == expected


class TestHandleClearAll:
    """Tests for _handle_clear_all."""

    @pytest.mark.asyncio
    async def test_clear_all_anomalies_routes_correctly(self, alert_mgmt, mock_client):
        """Clear all with resource_type=anomalies delegates to anomaly operations."""
        expected = [TextContent(type="text", text="cleared")]
        with patch.object(alert_mgmt, "_handle_anomaly_operations", new_callable=AsyncMock, return_value=expected) as mock_op:
            result = await alert_mgmt._handle_clear_all(mock_client, {"resource_type": "anomalies"})
            mock_op.assert_called_once_with(mock_client, "clear_all", {"resource_type": "anomalies"})
            assert result == expected

    @pytest.mark.asyncio
    async def test_clear_all_non_anomalies_raises(self, alert_mgmt, mock_client):
        """Clear all with resource_type=alerts raises ToolError."""
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_clear_all(mock_client, {"resource_type": "alerts"})
        assert "historical" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_clear_all_defaults_to_anomalies(self, alert_mgmt, mock_client):
        """When resource_type is missing, defaults to anomalies."""
        expected = [TextContent(type="text", text="ok")]
        with patch.object(alert_mgmt, "_handle_anomaly_operations", new_callable=AsyncMock, return_value=expected):
            result = await alert_mgmt._handle_clear_all(mock_client, {})
            assert result == expected


class TestHandleQuery:
    """Tests for _handle_query."""

    @pytest.mark.asyncio
    async def test_query_alerts_routes_correctly(self, alert_mgmt, mock_client):
        """Query with resource_type=alerts delegates to alert operations."""
        expected = [TextContent(type="text", text="query results")]
        with patch.object(alert_mgmt, "_handle_alert_operations", new_callable=AsyncMock, return_value=expected) as mock_op:
            result = await alert_mgmt._handle_query(mock_client, {"resource_type": "alerts", "query": "high cost"})
            mock_op.assert_called_once_with(mock_client, "query", {"resource_type": "alerts", "query": "high cost"})
            assert result == expected

    @pytest.mark.asyncio
    async def test_query_anomalies_routes_correctly(self, alert_mgmt, mock_client):
        """Query with resource_type=anomalies delegates to anomaly operations."""
        expected = [TextContent(type="text", text="anomaly query")]
        with patch.object(alert_mgmt, "_handle_anomaly_operations", new_callable=AsyncMock, return_value=expected) as mock_op:
            result = await alert_mgmt._handle_query(mock_client, {"resource_type": "anomalies"})
            mock_op.assert_called_once_with(mock_client, "query", {"resource_type": "anomalies"})
            assert result == expected

    @pytest.mark.asyncio
    async def test_query_defaults_to_alerts(self, alert_mgmt, mock_client):
        """When resource_type is missing, defaults to alerts."""
        expected = [TextContent(type="text", text="ok")]
        with patch.object(alert_mgmt, "_handle_alert_operations", new_callable=AsyncMock, return_value=expected) as mock_op:
            await alert_mgmt._handle_query(mock_client, {"query": "show all"})
            mock_op.assert_called_once()

    @pytest.mark.asyncio
    async def test_query_invalid_resource_type_raises(self, alert_mgmt, mock_client):
        """Invalid resource_type raises ToolError."""
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_query(mock_client, {"resource_type": "invalid"})
        assert "invalid" in str(exc_info.value).lower()


class TestAlertRuleListByCreator:
    """BACK-5958: an admin lists only the alert rules one person created."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["list", "query"])
    @pytest.mark.parametrize("key", ["created_by_id", "createdById"])
    async def test_the_creator_id_is_sent_as_created_by_id(
        self, alert_mgmt, mock_client, action, key
    ):
        alert_mgmt.anomaly_manager.list_anomalies = AsyncMock(return_value=[])

        await alert_mgmt._handle_anomaly_operations(
            mock_client, action, {"filters": {key: " jR2kmLs ", "sort": "name,asc"}}
        )

        sent = alert_mgmt.anomaly_manager.list_anomalies.call_args.args[3]
        assert sent == {"createdById": "jR2kmLs", "sort": "name,asc"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", ["created_by_id", "createdById"])
    @pytest.mark.parametrize(
        "creator", [None, "", "   ", "jane@acme.com", 42, ["jR2kmLs"]],
        ids=["null", "empty", "blank", "email", "number", "list"],
    )
    async def test_a_creator_id_that_cannot_name_a_user_is_refused_before_any_read(
        self, alert_mgmt, mock_client, key, creator
    ):
        alert_mgmt.anomaly_manager.list_anomalies = AsyncMock(return_value=[])

        with pytest.raises(ToolError) as refused:
            await alert_mgmt._handle_anomaly_operations(
                mock_client, "list", {"filters": {key: creator}}
            )

        assert refused.value.field == "filters.created_by_id"
        assert "not an email address" in refused.value.message
        alert_mgmt.anomaly_manager.list_anomalies.assert_not_called()

    @pytest.mark.asyncio
    async def test_an_unrelated_key_beside_it_is_still_refused(self, alert_mgmt, mock_client):
        alert_mgmt.anomaly_manager.list_anomalies = AsyncMock(return_value=[])

        with pytest.raises(ToolError) as refused:
            await alert_mgmt._handle_anomaly_operations(
                mock_client, "list", {"filters": {"created_by_id": "jR2kmLs", "owner": "jane"}}
            )

        assert "Unknown filter key 'owner'" in refused.value.message
        assert refused.value.message.endswith(
            "Valid filter keys for 'list anomalies': created_by_id, metric_type, query, sort"
        )
        alert_mgmt.anomaly_manager.list_anomalies.assert_not_called()

    @staticmethod
    def _empty_page_client():
        client = MagicMock()
        client.get_anomalies = AsyncMock(return_value={})
        client._extract_embedded_data = MagicMock(return_value=[])
        client._extract_pagination_info = MagicMock(return_value={"totalElements": 0})
        return client

    @pytest.mark.asyncio
    async def test_an_empty_page_names_the_creator_id(self):
        client = self._empty_page_client()

        text = _text(
            await AnomalyManager().list_anomalies(client, 0, 20, {"createdById": "zzNoUser"})
        )

        assert "No alert rule matched creator id 'zzNoUser'" in text
        assert client.get_anomalies.call_args.kwargs["createdById"] == "zzNoUser"

    @pytest.mark.asyncio
    async def test_an_empty_page_narrowed_by_a_name_search_too_does_not_blame_the_creator(self):
        text = _text(
            await AnomalyManager().list_anomalies(
                self._empty_page_client(),
                0,
                20,
                {"createdById": "jR2kmLs", "query": "gpt", "type": "THRESHOLD"},
            )
        )

        assert (
            "No alert rule matched creator id 'jR2kmLs' together with the other filters (query)"
            in text
        )
        assert "names no user" not in text
        assert "created no alert rule" not in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "others",
        [{"sort": "name"}, {"type": "THRESHOLD"}],
        ids=["sort", "type ignored by the platform"],
    )
    async def test_a_filter_that_does_not_narrow_keeps_the_creator_wording(self, others):
        text = _text(
            await AnomalyManager().list_anomalies(
                self._empty_page_client(), 0, 20, {"createdById": "jR2kmLs", **others}
            )
        )

        assert "either the id names no user" in text
        assert "other filters" not in text

    @pytest.mark.asyncio
    async def test_an_empty_page_without_the_filter_reads_as_before(self):
        text = _text(await AnomalyManager().list_anomalies(self._empty_page_client(), 0, 20, {}))

        assert "creator id" not in text
        assert "No anomalies match your criteria." in text

    @pytest.mark.asyncio
    async def test_capabilities_name_the_filter_and_where_the_id_comes_from(self, alert_mgmt):
        text = _text(await alert_mgmt.handle_action("get_capabilities", {}))

        assert "created_by_id" in text
        assert "lookup_user(email=...)" in text
        assert "not an email address" in text


class TestAlertRuleListRefusesType:
    """AIAnomalyController.listByCreator binds `type` and reads it on no path."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["list", "query"])
    @pytest.mark.parametrize("rule_type", ["THRESHOLD", "CUMULATIVE_USAGE", "ZZZ_NOT_A_TYPE"])
    async def test_a_type_filter_is_refused_before_any_read(
        self, alert_mgmt, mock_client, action, rule_type
    ):
        alert_mgmt.anomaly_manager.list_anomalies = AsyncMock(return_value=[])

        with pytest.raises(ToolError) as refused:
            await alert_mgmt._handle_anomaly_operations(
                mock_client, action, {"filters": {"type": rule_type}}
            )

        assert refused.value.field == "filters.type"
        assert "Alert rules cannot be filtered by type" in refused.value.message
        alert_mgmt.anomaly_manager.list_anomalies.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_refusal_says_where_each_rules_type_is_read(self, alert_mgmt, mock_client):
        alert_mgmt.anomaly_manager.list_anomalies = AsyncMock(return_value=[])

        with pytest.raises(ToolError) as refused:
            await alert_mgmt._handle_anomaly_operations(
                mock_client, "list", {"filters": {"type": "THRESHOLD", "created_by_id": "jR2kmLs"}}
            )

        assert "read each rule's Type line" in refused.value.message

    @pytest.mark.asyncio
    async def test_capabilities_say_type_is_refused(self, alert_mgmt):
        text = _text(await alert_mgmt.handle_action("get_capabilities", {}))

        assert "accepted keys: created_by_id, metric_type, query, sort;" in text
        assert "type is refused" in text
        assert "query, sort, type" not in text


def _refusing_platform(error):
    client = MagicMock()
    client.team_id = "team_test"
    client.get_alerts = AsyncMock(side_effect=error)
    tools = AlertManagement()
    tools.get_client = AsyncMock(return_value=client)
    return tools, client


class TestAlertHistoryRefusalsReachTheCaller:
    """The platform's reason for refusing an alert history read reaches the caller (BACK-4703)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reason, named, not_named",
        [
            (
                "Invalid date format: 2026-10-01T00:00:00.000Z",
                "filters.start",
                "filters.end",
            ),
            (
                "Invalid date format: 2026-10-15T23:59:59.999Z",
                "filters.end",
                "filters.start",
            ),
            ("Request could not be read", "filters", "filters.start"),
        ],
    )
    async def test_list_platform_refusal_keeps_the_reason_and_names_the_filter(
        self, reason, named, not_named
    ):
        from src.revenium_mcp_server.client import ReveniumAPIError

        tools, _ = _refusing_platform(ReveniumAPIError(f"HTTP 400: {reason}", status_code=400))

        with pytest.raises(ToolError) as exc_info:
            await tools.handle_action(
                "list",
                {
                    "resource_type": "alerts",
                    "filters": {"start": "2026-10-01", "end": "2026-10-15"},
                },
            )

        message = str(exc_info.value)
        assert reason in message
        assert named in message
        assert not_named not in message

    @pytest.mark.asyncio
    async def test_query_platform_refusal_keeps_the_reason_and_names_the_filter(self):
        from src.revenium_mcp_server.client import ReveniumAPIError

        tools, client = _refusing_platform(
            ReveniumAPIError(
                "HTTP 400: Invalid date format: 2026-10-01T00:00:00.000Z", status_code=400
            )
        )

        with pytest.raises(ToolError) as exc_info:
            await tools.handle_action(
                "query",
                {
                    "resource_type": "alerts",
                    "query": "show high cost alerts",
                    "filters": {"start": "2026-10-01", "end": "2026-10-15"},
                },
            )

        message = str(exc_info.value)
        assert "Invalid date format" in message
        assert "filters.start" in message
        assert client.get_alerts.await_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, query",
        [
            ("query", "show high cost alerts"),
            ("query", "show alerts in the last 7 days"),
            ("list", "show alerts in the last 7 days"),
        ],
    )
    async def test_a_refused_window_from_the_question_names_the_query(self, action, query):
        from src.revenium_mcp_server.client import ReveniumAPIError

        async def refuse_the_start(**sent):
            raise ReveniumAPIError(f"HTTP 400: Invalid date format: {sent['start']}", status_code=400)

        tools, _ = _refusing_platform(None)
        client = await tools.get_client()
        client.get_alerts = AsyncMock(side_effect=refuse_the_start)

        with pytest.raises(ToolError) as exc_info:
            await tools.handle_action(action, {"resource_type": "alerts", "query": query})

        message = str(exc_info.value)
        assert "Invalid date format" in message
        assert "filters.start" not in message
        assert "(query)" in message
        assert exc_info.value.field == "query"

    @pytest.mark.asyncio
    async def test_list_other_platform_errors_keep_their_message(self):
        from src.revenium_mcp_server.client import ReveniumAPIError

        tools, _ = _refusing_platform(
            ReveniumAPIError("HTTP 500: Internal Server Error", status_code=500)
        )

        with pytest.raises(Exception) as exc_info:
            await tools.handle_action(
                "list", {"resource_type": "alerts", "filters": {"start": "2026-10-01", "end": "2026-10-15"}}
            )

        assert "HTTP 500: Internal Server Error" in str(exc_info.value)
        assert "Failed to list alerts" not in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_platform_refusal_is_sanitized(self):
        from src.revenium_mcp_server.client import ReveniumAPIError

        tools, _ = _refusing_platform(
            ReveniumAPIError(
                "HTTP 400: Invalid date format: 2026-10-01T00:00:00.000Z "
                "see https://internal.example/x at /srv/app/file.py",
                status_code=400,
            )
        )

        with pytest.raises(ToolError) as exc_info:
            await tools.handle_action(
                "list", {"resource_type": "alerts", "filters": {"start": "2026-10-01", "end": "2026-10-15"}}
            )

        message = str(exc_info.value)
        assert "Invalid date format" in message
        assert "internal.example" not in message
        assert "/srv/app/file.py" not in message

    @pytest.mark.asyncio
    async def test_refusal_names_the_filter_as_the_caller_wrote_it(self):
        from src.revenium_mcp_server.client import ReveniumAPIError

        tools, _ = _refusing_platform(
            ReveniumAPIError("HTTP 400: Unknown anomaly: rule_5jgY4G", status_code=400)
        )

        with pytest.raises(ToolError) as exc_info:
            await tools.handle_action(
                "list", {"resource_type": "alerts", "filters": {"anomaly_id": "rule_5jgY4G"}}
            )

        message = str(exc_info.value)
        assert "filters.anomaly_id" in message
        assert "anomalyId" not in message


# ===========================================================================
# Part B — Enable/Disable Operations
# ===========================================================================

class TestHandleEnableAnomaly:
    """Tests for _handle_enable_anomaly."""

    @pytest.mark.asyncio
    async def test_enable_success(self, alert_mgmt, mock_client):
        """Enable anomaly fetches, sets enabled=True, updates."""
        mock_client.get_anomaly_by_id.return_value = {"id": "a1", "name": "Test", "enabled": False}
        mock_client.update_anomaly.return_value = {"id": "a1", "name": "Test", "enabled": True}

        result = await alert_mgmt._handle_enable_anomaly(mock_client, {"anomaly_id": "a1"})
        text = _text(result)
        assert "Enabled" in text
        assert "a1" in text

        # Verify update was called with enabled=True
        call_data = mock_client.update_anomaly.call_args[0][1]
        assert call_data["enabled"] is True

    @pytest.mark.asyncio
    async def test_enable_missing_id_raises(self, alert_mgmt, mock_client):
        """Enable without anomaly_id raises ToolError."""
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_enable_anomaly(mock_client, {})
        assert "anomaly_id" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_enable_api_error_raises_tool_error(self, alert_mgmt, mock_client):
        """API error during enable is wrapped in ToolError."""
        mock_client.get_anomaly_by_id.side_effect = RuntimeError("network down")
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_enable_anomaly(mock_client, {"anomaly_id": "a1"})
        assert "Failed to enable" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_enable_tool_error_reraises(self, alert_mgmt, mock_client):
        """ToolError from client is re-raised without wrapping."""
        original = ToolError(message="not found")
        mock_client.get_anomaly_by_id.side_effect = original
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_enable_anomaly(mock_client, {"anomaly_id": "a1"})
        assert exc_info.value is original


class TestHandleDisableAnomaly:
    """Tests for _handle_disable_anomaly."""

    @pytest.mark.asyncio
    async def test_disable_success(self, alert_mgmt, mock_client):
        """Disable anomaly fetches, sets enabled=False, updates."""
        mock_client.get_anomaly_by_id.return_value = {"id": "a1", "name": "Test", "enabled": True}
        mock_client.update_anomaly.return_value = {"id": "a1", "name": "Test", "enabled": False}

        result = await alert_mgmt._handle_disable_anomaly(mock_client, {"anomaly_id": "a1"})
        text = _text(result)
        assert "Disabled" in text
        assert "a1" in text

        call_data = mock_client.update_anomaly.call_args[0][1]
        assert call_data["enabled"] is False

    @pytest.mark.asyncio
    async def test_disable_missing_id_raises(self, alert_mgmt, mock_client):
        """Disable without anomaly_id raises ToolError."""
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_disable_anomaly(mock_client, {})
        assert "anomaly_id" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_disable_api_error_raises_tool_error(self, alert_mgmt, mock_client):
        """API error during disable is wrapped in ToolError."""
        mock_client.get_anomaly_by_id.side_effect = RuntimeError("timeout")
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_disable_anomaly(mock_client, {"anomaly_id": "a1"})
        assert "Failed to disable" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_disable_tool_error_reraises(self, alert_mgmt, mock_client):
        """ToolError from client is re-raised without wrapping."""
        original = ToolError(message="not found")
        mock_client.get_anomaly_by_id.side_effect = original
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_disable_anomaly(mock_client, {"anomaly_id": "a1"})
        assert exc_info.value is original


class TestHandleEnableMultiple:
    """Tests for _handle_enable_multiple."""

    @pytest.mark.asyncio
    async def test_enable_multiple_success(self, alert_mgmt, mock_client):
        """Enable multiple anomalies reports success counts."""
        mock_client.get_anomaly_by_id.side_effect = [
            {"id": "a1", "name": "Alert 1", "enabled": False},
            {"id": "a2", "name": "Alert 2", "enabled": False},
        ]
        mock_client.update_anomaly.side_effect = [
            {"id": "a1", "name": "Alert 1", "enabled": True},
            {"id": "a2", "name": "Alert 2", "enabled": True},
        ]

        result = await alert_mgmt._handle_enable_multiple(mock_client, {"anomaly_ids": ["a1", "a2"]})
        text = _text(result)
        assert "Successful" in text
        assert "2" in text

    @pytest.mark.asyncio
    async def test_enable_multiple_empty_list_raises(self, alert_mgmt, mock_client):
        """Empty anomaly_ids list raises ToolError."""
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_enable_multiple(mock_client, {"anomaly_ids": []})
        assert "anomaly_ids" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_enable_multiple_missing_param_raises(self, alert_mgmt, mock_client):
        """Missing anomaly_ids raises ToolError."""
        with pytest.raises(ToolError):
            await alert_mgmt._handle_enable_multiple(mock_client, {})

    @pytest.mark.asyncio
    async def test_enable_multiple_partial_failure(self, alert_mgmt, mock_client):
        """Partial failures are counted and reported."""
        mock_client.get_anomaly_by_id.side_effect = [
            {"id": "a1", "name": "Alert 1", "enabled": False},
            RuntimeError("not found"),
        ]
        mock_client.update_anomaly.return_value = {"id": "a1", "name": "Alert 1", "enabled": True}

        result = await alert_mgmt._handle_enable_multiple(mock_client, {"anomaly_ids": ["a1", "a2"]})
        text = _text(result)
        assert "Successful" in text
        assert "Failed" in text

    @pytest.mark.asyncio
    async def test_enable_multiple_tool_error_reraises(self, alert_mgmt, mock_client):
        """ToolError from client is re-raised, not counted as failure."""
        original = ToolError(message="auth error")
        mock_client.get_anomaly_by_id.side_effect = original
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_enable_multiple(mock_client, {"anomaly_ids": ["a1"]})
        assert exc_info.value is original


class TestHandleDisableMultiple:
    """Tests for _handle_disable_multiple."""

    @pytest.mark.asyncio
    async def test_disable_multiple_success(self, alert_mgmt, mock_client):
        """Disable multiple anomalies reports success counts."""
        mock_client.get_anomaly_by_id.side_effect = [
            {"id": "a1", "name": "Alert 1", "enabled": True},
            {"id": "a2", "name": "Alert 2", "enabled": True},
        ]
        mock_client.update_anomaly.side_effect = [
            {"id": "a1", "name": "Alert 1", "enabled": False},
            {"id": "a2", "name": "Alert 2", "enabled": False},
        ]

        result = await alert_mgmt._handle_disable_multiple(mock_client, {"anomaly_ids": ["a1", "a2"]})
        text = _text(result)
        assert "Successful" in text
        assert "2" in text

    @pytest.mark.asyncio
    async def test_disable_multiple_empty_list_raises(self, alert_mgmt, mock_client):
        """Empty anomaly_ids list raises ToolError."""
        with pytest.raises(ToolError):
            await alert_mgmt._handle_disable_multiple(mock_client, {"anomaly_ids": []})

    @pytest.mark.asyncio
    async def test_disable_multiple_partial_failure(self, alert_mgmt, mock_client):
        """Partial failures are counted and reported."""
        mock_client.get_anomaly_by_id.side_effect = [
            {"id": "a1", "name": "Alert 1", "enabled": True},
            RuntimeError("timeout"),
        ]
        mock_client.update_anomaly.return_value = {"id": "a1", "name": "Alert 1", "enabled": False}

        result = await alert_mgmt._handle_disable_multiple(mock_client, {"anomaly_ids": ["a1", "a2"]})
        text = _text(result)
        assert "Failed" in text

    @pytest.mark.asyncio
    async def test_disable_multiple_tool_error_reraises(self, alert_mgmt, mock_client):
        """ToolError from client is re-raised, not counted as failure."""
        original = ToolError(message="forbidden")
        mock_client.get_anomaly_by_id.side_effect = original
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_disable_multiple(mock_client, {"anomaly_ids": ["a1"]})
        assert exc_info.value is original


class TestHandleEnableAllAnomalies:
    """Tests for _handle_enable_all_anomalies."""

    @pytest.mark.asyncio
    async def test_enable_all_no_anomalies(self, alert_mgmt, mock_client):
        """When no anomalies exist, returns appropriate message."""
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = []

        result = await alert_mgmt._handle_enable_all_anomalies(mock_client, {})
        text = _text(result)
        assert "No alerts found" in text

    @pytest.mark.asyncio
    async def test_enable_all_enables_disabled_only(self, alert_mgmt, mock_client):
        """Already-enabled anomalies are skipped; disabled ones are enabled."""
        mock_client.get_anomalies.return_value = {"_embedded": {"anomalies": []}}
        mock_client._extract_embedded_data.return_value = [
            {"id": "1", "name": "Enabled Alert", "enabled": True},
            {"id": "2", "name": "Disabled Alert", "enabled": False},
        ]
        mock_client.get_anomaly_by_id.return_value = {"id": "2", "name": "Disabled Alert", "enabled": False}
        mock_client.update_anomaly.return_value = {"id": "2", "name": "Disabled Alert", "enabled": True}

        result = await alert_mgmt._handle_enable_all_anomalies(mock_client, {})
        text = _text(result)
        assert "Already Enabled" in text
        assert "1" in text  # already_enabled count
        assert "Enabled:" in text  # the one that was enabled

    @pytest.mark.asyncio
    async def test_enable_all_handles_individual_failure(self, alert_mgmt, mock_client):
        """Individual anomaly failure during enable_all is counted."""
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = [
            {"id": "1", "name": "Alert 1", "enabled": False},
        ]
        mock_client.get_anomaly_by_id.side_effect = RuntimeError("not found")

        flagged, text = await answer(
            alert_mgmt._handle_enable_all_anomalies(mock_client, {})
        )
        assert flagged is True
        assert "Failed" in text

    @pytest.mark.asyncio
    async def test_enable_all_api_error_raises_tool_error(self, alert_mgmt, mock_client):
        """API error in get_anomalies is wrapped in ToolError."""
        mock_client.get_anomalies.side_effect = RuntimeError("server error")
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_enable_all_anomalies(mock_client, {})
        assert "Failed to enable all" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_enable_all_tool_error_reraises(self, alert_mgmt, mock_client):
        """ToolError from get_anomalies is re-raised."""
        original = ToolError(message="auth failed")
        mock_client.get_anomalies.side_effect = original
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_enable_all_anomalies(mock_client, {})
        assert exc_info.value is original

    @pytest.mark.asyncio
    async def test_enable_all_truncates_details_over_10(self, alert_mgmt, mock_client):
        """Results list is truncated to 10 with '... and N more' message."""
        anomalies = [{"id": str(i), "name": f"Alert {i}", "enabled": False} for i in range(15)]
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = anomalies
        mock_client.get_anomaly_by_id.side_effect = [
            {"id": str(i), "name": f"Alert {i}", "enabled": False} for i in range(15)
        ]
        mock_client.update_anomaly.side_effect = [
            {"id": str(i), "name": f"Alert {i}", "enabled": True} for i in range(15)
        ]

        result = await alert_mgmt._handle_enable_all_anomalies(mock_client, {})
        text = _text(result)
        assert "more" in text


class TestHandleDisableAllAnomalies:
    """Tests for _handle_disable_all_anomalies."""

    @pytest.mark.asyncio
    async def test_disable_all_no_anomalies(self, alert_mgmt, mock_client):
        """When no anomalies exist, returns appropriate message."""
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = []

        result = await alert_mgmt._handle_disable_all_anomalies(mock_client, {})
        text = _text(result)
        assert "No alerts found" in text

    @pytest.mark.asyncio
    async def test_disable_all_disables_enabled_only(self, alert_mgmt, mock_client):
        """Already-disabled anomalies are skipped; enabled ones are disabled."""
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = [
            {"id": "1", "name": "Enabled Alert", "enabled": True},
            {"id": "2", "name": "Disabled Alert", "enabled": False},
        ]
        mock_client.get_anomaly_by_id.return_value = {"id": "1", "name": "Enabled Alert", "enabled": True}
        mock_client.update_anomaly.return_value = {"id": "1", "name": "Enabled Alert", "enabled": False}

        result = await alert_mgmt._handle_disable_all_anomalies(mock_client, {})
        text = _text(result)
        assert "Already Disabled" in text
        assert "Disabled:" in text

    @pytest.mark.asyncio
    async def test_disable_all_handles_individual_failure(self, alert_mgmt, mock_client):
        """Individual anomaly failure during disable_all is counted."""
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = [
            {"id": "1", "name": "Alert 1", "enabled": True},
        ]
        mock_client.get_anomaly_by_id.side_effect = RuntimeError("not found")

        flagged, text = await answer(
            alert_mgmt._handle_disable_all_anomalies(mock_client, {})
        )
        assert flagged is True
        assert "Failed" in text

    @pytest.mark.asyncio
    async def test_disable_all_api_error_raises_tool_error(self, alert_mgmt, mock_client):
        """API error in get_anomalies is wrapped in ToolError."""
        mock_client.get_anomalies.side_effect = RuntimeError("server error")
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_disable_all_anomalies(mock_client, {})
        assert "Failed to disable all" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_disable_all_tool_error_reraises(self, alert_mgmt, mock_client):
        """ToolError from get_anomalies is re-raised."""
        original = ToolError(message="auth failed")
        mock_client.get_anomalies.side_effect = original
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_disable_all_anomalies(mock_client, {})
        assert exc_info.value is original

    @pytest.mark.asyncio
    async def test_disable_all_truncates_details_over_10(self, alert_mgmt, mock_client):
        """Results list is truncated to 10 with '... and N more' message."""
        anomalies = [{"id": str(i), "name": f"Alert {i}", "enabled": True} for i in range(15)]
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = anomalies
        mock_client.get_anomaly_by_id.side_effect = [
            {"id": str(i), "name": f"Alert {i}", "enabled": True} for i in range(15)
        ]
        mock_client.update_anomaly.side_effect = [
            {"id": str(i), "name": f"Alert {i}", "enabled": False} for i in range(15)
        ]

        result = await alert_mgmt._handle_disable_all_anomalies(mock_client, {})
        text = _text(result)
        assert "more" in text


class TestHandleToggleAnomalyStatus:
    """Tests for _handle_toggle_anomaly_status."""

    @pytest.mark.asyncio
    async def test_toggle_from_enabled_to_disabled(self, alert_mgmt, mock_client):
        """Toggle from enabled to disabled."""
        mock_client.get_anomaly_by_id.return_value = {"id": "a1", "name": "Test", "enabled": True}
        mock_client.update_anomaly.return_value = {"id": "a1", "name": "Test", "enabled": False}

        result = await alert_mgmt._handle_toggle_anomaly_status(mock_client, {"anomaly_id": "a1"})
        text = _text(result)
        assert "Toggled" in text
        assert "Disabled" in text
        assert "Previous Status" in text

    @pytest.mark.asyncio
    async def test_toggle_from_disabled_to_enabled(self, alert_mgmt, mock_client):
        """Toggle from disabled to enabled."""
        mock_client.get_anomaly_by_id.return_value = {"id": "a1", "name": "Test", "enabled": False}
        mock_client.update_anomaly.return_value = {"id": "a1", "name": "Test", "enabled": True}

        result = await alert_mgmt._handle_toggle_anomaly_status(mock_client, {"anomaly_id": "a1"})
        text = _text(result)
        assert "Toggled" in text
        assert "Enabled" in text

    @pytest.mark.asyncio
    async def test_toggle_missing_id_raises(self, alert_mgmt, mock_client):
        """Toggle without anomaly_id raises ToolError."""
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_toggle_anomaly_status(mock_client, {})
        assert "anomaly_id" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_toggle_api_error_raises_tool_error(self, alert_mgmt, mock_client):
        """API error during toggle is wrapped in ToolError."""
        mock_client.get_anomaly_by_id.side_effect = RuntimeError("network error")
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_toggle_anomaly_status(mock_client, {"anomaly_id": "a1"})
        assert "Failed to toggle" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_toggle_tool_error_reraises(self, alert_mgmt, mock_client):
        """ToolError from client is re-raised without wrapping."""
        original = ToolError(message="not found")
        mock_client.get_anomaly_by_id.side_effect = original
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_toggle_anomaly_status(mock_client, {"anomaly_id": "a1"})
        assert exc_info.value is original

    @pytest.mark.asyncio
    async def test_toggle_passes_correct_enabled_value(self, alert_mgmt, mock_client):
        """Toggle sets enabled to opposite of current value."""
        mock_client.get_anomaly_by_id.return_value = {"id": "a1", "name": "Test", "enabled": True}
        mock_client.update_anomaly.return_value = {"id": "a1", "name": "Test", "enabled": False}

        await alert_mgmt._handle_toggle_anomaly_status(mock_client, {"anomaly_id": "a1"})
        call_data = mock_client.update_anomaly.call_args[0][1]
        assert call_data["enabled"] is False


class TestHandleGetAnomalyStatus:
    """Tests for _handle_get_anomaly_status."""

    @pytest.mark.asyncio
    async def test_get_status_success(self, alert_mgmt, mock_client):
        """Get status returns summary of enabled/disabled counts."""
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = [
            {"id": "1", "name": "Alert 1", "enabled": True},
            {"id": "2", "name": "Alert 2", "enabled": False},
            {"id": "3", "name": "Alert 3", "enabled": True},
        ]

        result = await alert_mgmt._handle_get_anomaly_status(mock_client, {})
        text = _text(result)
        assert "Alert Status Summary" in text
        assert "Enabled" in text
        assert "Disabled" in text
        assert "3" in text  # total

    @pytest.mark.asyncio
    async def test_get_status_no_anomalies(self, alert_mgmt, mock_client):
        """When no anomalies exist, returns appropriate message."""
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = []

        result = await alert_mgmt._handle_get_anomaly_status(mock_client, {})
        text = _text(result)
        assert "No alerts found" in text

    @pytest.mark.asyncio
    async def test_get_status_api_error_raises_tool_error(self, alert_mgmt, mock_client):
        """API error is wrapped in ToolError."""
        mock_client.get_anomalies.side_effect = RuntimeError("server error")
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_get_anomaly_status(mock_client, {})
        assert "Failed to get alert status" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_get_status_tool_error_reraises(self, alert_mgmt, mock_client):
        """ToolError from client is re-raised."""
        original = ToolError(message="auth failed")
        mock_client.get_anomalies.side_effect = original
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_get_anomaly_status(mock_client, {})
        assert exc_info.value is original

    @pytest.mark.asyncio
    async def test_get_status_truncates_over_20(self, alert_mgmt, mock_client):
        """Status list is truncated to 20 entries."""
        anomalies = [{"id": str(i), "name": f"Alert {i}", "enabled": True} for i in range(25)]
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = anomalies

        result = await alert_mgmt._handle_get_anomaly_status(mock_client, {})
        text = _text(result)
        assert "more" in text

    @pytest.mark.asyncio
    async def test_get_status_all_enabled(self, alert_mgmt, mock_client):
        """All anomalies enabled shows correct counts."""
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = [
            {"id": "1", "name": "Alert 1", "enabled": True},
            {"id": "2", "name": "Alert 2", "enabled": True},
        ]

        result = await alert_mgmt._handle_get_anomaly_status(mock_client, {})
        text = _text(result)
        assert "Enabled" in text
        assert "Disabled" in text

    @pytest.mark.asyncio
    async def test_get_status_uses_fallback_name(self, alert_mgmt, mock_client):
        """Anomaly without name uses 'Alert {id}' as fallback."""
        mock_client.get_anomalies.return_value = {}
        mock_client._extract_embedded_data.return_value = [
            {"id": "42", "enabled": True},
        ]

        result = await alert_mgmt._handle_get_anomaly_status(mock_client, {})
        text = _text(result)
        assert "Alert 42" in text


# ===========================================================================
# BACK-1136 — periodDuration accepted as flat kwarg on create/update
# ===========================================================================

@pytest.mark.usefixtures("alert_owner_email")
class TestPeriodDurationFlatKwarg:
    """Regression for BACK-1136 — periodDuration is documented in get_examples
    but the MCP signature previously omitted it, so the FastMCP-generated
    schema rejected callers that passed it as a top-level kwarg with
    extra_forbidden. The fix exposes it as a signature parameter and threads
    it into anomaly_data on create + the updatable_fields list on update."""

    @pytest.mark.asyncio
    async def test_create_injects_flat_period_duration_into_empty_anomaly_data(
        self, alert_mgmt, mock_client, alert_owner_email
    ):
        """A flat periodDuration with no anomaly_data wraps into a dict and
        reaches anomaly_manager.create_anomaly."""
        alert_mgmt.anomaly_manager.create_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="created")]
        )
        await alert_mgmt._handle_anomaly_operations(
            mock_client, "create", {"periodDuration": "FIFTEEN_MINUTES"}
        )
        called_data = alert_mgmt.anomaly_manager.create_anomaly.call_args[0][1]
        assert called_data == {
            "periodDuration": "FIFTEEN_MINUTES",
            "notificationAddresses": [alert_owner_email],
            "slackConfigurations": [],
        }

    @pytest.mark.asyncio
    async def test_create_merges_flat_period_duration_when_anomaly_data_lacks_it(
        self, alert_mgmt, mock_client
    ):
        """A flat periodDuration is added to anomaly_data when not nested."""
        alert_mgmt.anomaly_manager.create_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="created")]
        )
        await alert_mgmt._handle_anomaly_operations(
            mock_client,
            "create",
            {
                "anomaly_data": {"name": "Spike", "alertType": "THRESHOLD"},
                "periodDuration": "FIFTEEN_MINUTES",
            },
        )
        called_data = alert_mgmt.anomaly_manager.create_anomaly.call_args[0][1]
        assert called_data["periodDuration"] == "FIFTEEN_MINUTES"
        assert called_data["name"] == "Spike"

    @pytest.mark.asyncio
    async def test_create_does_not_overwrite_nested_period_duration(
        self, alert_mgmt, mock_client
    ):
        """Nested periodDuration wins over flat kwarg (explicit > implicit)."""
        alert_mgmt.anomaly_manager.create_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="created")]
        )
        await alert_mgmt._handle_anomaly_operations(
            mock_client,
            "create",
            {
                "anomaly_data": {"name": "Spike", "periodDuration": "ONE_HOUR"},
                "periodDuration": "FIVE_MINUTES",
            },
        )
        called_data = alert_mgmt.anomaly_manager.create_anomaly.call_args[0][1]
        assert called_data["periodDuration"] == "ONE_HOUR"

    @pytest.mark.asyncio
    async def test_update_threads_flat_period_duration_through_direct_params(
        self, alert_mgmt, mock_client
    ):
        """periodDuration is part of updatable_fields and reaches update_anomaly."""
        alert_mgmt.anomaly_manager.update_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="updated")]
        )
        await alert_mgmt._handle_anomaly_operations(
            mock_client,
            "update",
            {"anomaly_id": "anom_42", "periodDuration": "MONTHLY"},
        )
        called_id = alert_mgmt.anomaly_manager.update_anomaly.call_args[0][1]
        called_data = alert_mgmt.anomaly_manager.update_anomaly.call_args[0][2]
        assert called_id == "anom_42"
        assert called_data["periodDuration"] == "MONTHLY"


@pytest.mark.usefixtures("alert_owner_email")
class TestTriggerAfterPersistsDurationFlatKwarg:
    """Parallel regression to TestPeriodDurationFlatKwarg: triggerAfterPersistsDuration
    is exposed as a top-level kwarg and documented in get_examples payloads, so a
    caller who passes it flat on create must have it threaded into anomaly_data
    rather than silently dropped."""

    @pytest.mark.asyncio
    async def test_create_injects_flat_trigger_into_empty_anomaly_data(
        self, alert_mgmt, mock_client, alert_owner_email
    ):
        """A flat triggerAfterPersistsDuration with no anomaly_data wraps into a dict."""
        alert_mgmt.anomaly_manager.create_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="created")]
        )
        await alert_mgmt._handle_anomaly_operations(
            mock_client, "create", {"triggerAfterPersistsDuration": "FIFTEEN_MINUTES"}
        )
        called_data = alert_mgmt.anomaly_manager.create_anomaly.call_args[0][1]
        assert called_data == {
            "triggerAfterPersistsDuration": "FIFTEEN_MINUTES",
            "notificationAddresses": [alert_owner_email],
            "slackConfigurations": [],
        }

    @pytest.mark.asyncio
    async def test_create_merges_flat_trigger_when_anomaly_data_lacks_it(
        self, alert_mgmt, mock_client
    ):
        """A flat triggerAfterPersistsDuration is added to anomaly_data when not nested."""
        alert_mgmt.anomaly_manager.create_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="created")]
        )
        await alert_mgmt._handle_anomaly_operations(
            mock_client,
            "create",
            {
                "anomaly_data": {"name": "Spike", "alertType": "THRESHOLD"},
                "triggerAfterPersistsDuration": "FIFTEEN_MINUTES",
            },
        )
        called_data = alert_mgmt.anomaly_manager.create_anomaly.call_args[0][1]
        assert called_data["triggerAfterPersistsDuration"] == "FIFTEEN_MINUTES"
        assert called_data["name"] == "Spike"

    @pytest.mark.asyncio
    async def test_create_does_not_overwrite_nested_trigger(
        self, alert_mgmt, mock_client
    ):
        """Nested triggerAfterPersistsDuration wins over flat kwarg (explicit > implicit)."""
        alert_mgmt.anomaly_manager.create_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="created")]
        )
        await alert_mgmt._handle_anomaly_operations(
            mock_client,
            "create",
            {
                "anomaly_data": {
                    "name": "Spike",
                    "triggerAfterPersistsDuration": "ONE_HOUR",
                },
                "triggerAfterPersistsDuration": "FIVE_MINUTES",
            },
        )
        called_data = alert_mgmt.anomaly_manager.create_anomaly.call_args[0][1]
        assert called_data["triggerAfterPersistsDuration"] == "ONE_HOUR"


@pytest.mark.usefixtures("alert_owner_email")
class TestFlatKwargInjectionPreservesFalsyValues:
    """Regression for code-review feedback (PR #150): the injection guard must
    use `is not None` (not truthiness) so falsy-but-explicitly-passed values
    like "" reach the backend rather than being silently dropped at the MCP
    layer. The backend is the correct place to reject semantically invalid
    durations — silently dropping them masks the caller's intent."""

    @pytest.mark.asyncio
    async def test_create_forwards_explicit_empty_string_period_duration(
        self, alert_mgmt, mock_client
    ):
        """An explicit periodDuration='' is forwarded, not dropped."""
        alert_mgmt.anomaly_manager.create_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="created")]
        )
        await alert_mgmt._handle_anomaly_operations(
            mock_client,
            "create",
            {
                "anomaly_data": {"name": "Spike"},
                "periodDuration": "",
            },
        )
        called_data = alert_mgmt.anomaly_manager.create_anomaly.call_args[0][1]
        assert "periodDuration" in called_data
        assert called_data["periodDuration"] == ""

    @pytest.mark.asyncio
    async def test_create_forwards_explicit_empty_string_trigger(
        self, alert_mgmt, mock_client
    ):
        """An explicit triggerAfterPersistsDuration='' is forwarded, not dropped."""
        alert_mgmt.anomaly_manager.create_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="created")]
        )
        await alert_mgmt._handle_anomaly_operations(
            mock_client,
            "create",
            {
                "anomaly_data": {"name": "Spike"},
                "triggerAfterPersistsDuration": "",
            },
        )
        called_data = alert_mgmt.anomaly_manager.create_anomaly.call_args[0][1]
        assert "triggerAfterPersistsDuration" in called_data
        assert called_data["triggerAfterPersistsDuration"] == ""

    @pytest.mark.asyncio
    async def test_create_skips_truly_absent_fields(
        self, alert_mgmt, mock_client, alert_owner_email
    ):
        """When neither flat kwarg is passed (key absent or None), neither
        is injected — the loop must distinguish absent from explicitly empty."""
        alert_mgmt.anomaly_manager.create_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="created")]
        )
        await alert_mgmt._handle_anomaly_operations(
            mock_client,
            "create",
            {
                "anomaly_data": {"name": "Spike"},
                "periodDuration": None,
                # triggerAfterPersistsDuration not in dict at all
            },
        )
        called_data = alert_mgmt.anomaly_manager.create_anomaly.call_args[0][1]
        assert "periodDuration" not in called_data
        assert "triggerAfterPersistsDuration" not in called_data
        assert called_data == {
            "name": "Spike",
            "notificationAddresses": [alert_owner_email],
            "slackConfigurations": [],
        }


# ===========================================================================
# BACK-1137 — alert_id accepted as alias for anomaly_id
# ===========================================================================

class TestAlertIdAlias:
    """Regression for BACK-1137 — capabilities text references alert_id while
    anomaly handlers require anomaly_id, so callers following the docs hit a
    'missing anomaly_id' error. handle_action now coerces alert_id into
    anomaly_id when anomaly_id is absent, leaving alerts-resource paths
    untouched (they read alert_id directly)."""

    @pytest.mark.asyncio
    async def test_get_anomaly_accepts_alert_id_alias(self, alert_mgmt, mock_client):
        """get with alert_id (no anomaly_id) reaches the anomaly handler."""
        alert_mgmt.anomaly_manager.get_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="anomaly")]
        )
        await alert_mgmt.handle_action("get", {"alert_id": "anom_42"})
        called_id = alert_mgmt.anomaly_manager.get_anomaly.call_args[0][1]
        assert called_id == "anom_42"

    @pytest.mark.asyncio
    async def test_anomaly_id_wins_when_both_provided(self, alert_mgmt, mock_client):
        """Explicit anomaly_id is preserved when alert_id is also passed."""
        alert_mgmt.anomaly_manager.get_anomaly = AsyncMock(
            return_value=[TextContent(type="text", text="anomaly")]
        )
        await alert_mgmt.handle_action(
            "get", {"anomaly_id": "anom_real", "alert_id": "anom_alias"}
        )
        called_id = alert_mgmt.anomaly_manager.get_anomaly.call_args[0][1]
        assert called_id == "anom_real"

    @pytest.mark.asyncio
    async def test_explicit_falsy_anomaly_id_is_not_overwritten_by_alias(
        self, alert_mgmt, mock_client
    ):
        """anomaly_id="" must still win over alert_id (PR #151 review): the
        alias guard now uses key-presence, not truthiness, so an explicitly-
        passed falsy value reaches the handler unchanged rather than being
        silently overwritten by alert_id. The downstream handler may still
        reject the empty value — the contract enforced here is only that
        the dispatch-level coercion does not mutate arguments when
        anomaly_id is present (even if falsy).
        """
        captured_args: dict = {}

        async def capture_args(client, arguments):  # noqa: ARG001
            captured_args.update(arguments)
            return [TextContent(type="text", text="captured")]

        with patch.object(
            alert_mgmt, "_handle_get", new=AsyncMock(side_effect=capture_args),
        ):
            await alert_mgmt.handle_action(
                "get", {"anomaly_id": "", "alert_id": "anom_alias"}
            )

        # The dispatch must not have copied alert_id over the explicit
        # (falsy) anomaly_id — the empty value is preserved.
        assert captured_args["anomaly_id"] == ""
        assert captured_args["alert_id"] == "anom_alias"

    @pytest.mark.asyncio
    async def test_alerts_resource_get_still_uses_alert_id(self, alert_mgmt, mock_client):
        """resource_type=alerts paths read alert_id directly; the alias does
        not break them or shadow alert_id with a stale anomaly_id."""
        alert_mgmt.alert_manager.get_alert = AsyncMock(
            return_value=[TextContent(type="text", text="alert event")]
        )
        await alert_mgmt.handle_action(
            "get", {"resource_type": "alerts", "alert_id": "evt_123"}
        )
        called_id = alert_mgmt.alert_manager.get_alert.call_args[0][1]
        assert called_id == "evt_123"

    @pytest.mark.asyncio
    async def test_disable_anomaly_accepts_alert_id_alias(self, alert_mgmt, mock_client):
        """The standalone disable handler also benefits from the alias since
        the coercion happens at handle_action dispatch."""
        mock_client.get_anomaly_by_id.return_value = {
            "id": "anom_99",
            "name": "X",
            "enabled": True,
        }
        mock_client.update_anomaly.return_value = {
            "id": "anom_99",
            "name": "X",
            "enabled": False,
        }
        result = await alert_mgmt.handle_action("disable", {"alert_id": "anom_99"})
        text = _text(result)
        assert "anom_99" in text


from tests.unit._helpers_no_framework_leak import assert_no_framework_leak


class TestAlertListPaginationValidation:
    """BACK-1270 / item #5 — Pydantic leak guard on manage_alerts list."""

    @pytest.mark.asyncio
    async def test_list_alerts_rejects_float_size_with_structured_error(
        self, alert_mgmt, mock_client
    ):
        with pytest.raises(ToolError) as exc:
            await alert_mgmt._handle_list(
                mock_client, {"resource_type": "alerts", "page": 0, "size": 3.7}
            )
        assert exc.value.field == "size"
        assert_no_framework_leak(exc.value.message)

    @pytest.mark.asyncio
    async def test_list_anomalies_rejects_float_size_with_structured_error(
        self, alert_mgmt, mock_client
    ):
        with pytest.raises(ToolError) as exc:
            await alert_mgmt._handle_anomaly_operations(
                mock_client, "list", {"page": 0, "size": 3.7}
            )
        assert exc.value.field == "size"
        assert_no_framework_leak(exc.value.message)


@pytest.mark.usefixtures("alert_owner_email")
class TestDryRunLiveParity:
    """dry_run must accept-or-reject exactly like live create — a false-green
    dry-run tells the caller a create will succeed when it will 400."""

    @pytest.mark.asyncio
    async def test_dry_run_rejects_payload_live_would_reject(self):
        """The audit probe: direct-format payload missing operatorType (and
        the rest of the direct-API quartet) passed dry-run but 400'd live."""
        from src.revenium_mcp_server.tools_decomposed.alert_management import (
            AlertManagement,
        )

        tools = AlertManagement()
        client = MagicMock()
        tools.get_client = AsyncMock(return_value=client)
        flagged, text = await answer(
            tools.handle_action(
                "create",
                {
                    "dry_run": True,
                    "anomaly_data": {"name": "Spike", "alertType": "THRESHOLD"},
                },
            )
        )
        assert flagged is True
        assert "ready for creation" not in text.lower()
        assert "detection_rules or direct api format" in text.lower()

    @pytest.mark.asyncio
    async def test_dry_run_accepts_payload_live_would_accept(self):
        from src.revenium_mcp_server.tools_decomposed.alert_management import (
            AlertManagement,
        )

        tools = AlertManagement()
        client = MagicMock()
        tools.get_client = AsyncMock(return_value=client)
        result = await tools.handle_action(
            "create",
            {
                "dry_run": True,
                "anomaly_data": {
                    "name": "Spike",
                    "alertType": "THRESHOLD",
                    "metricType": "TOTAL_COST",
                    "operatorType": "GREATER_THAN",
                    "threshold": 100,
                },
            },
        )
        text = result[0].text
        assert "DRY RUN" in text
        assert "valid" in text.lower()

    @pytest.mark.asyncio
    async def test_dry_run_lets_unexpected_errors_propagate(self):
        """Only validation failures become a flagged refusal. A
        programming error inside the validator must reach error monitoring."""
        from unittest.mock import patch as _patch
        from src.revenium_mcp_server.tools_decomposed.alert_management import (
            AlertManagement,
        )

        tools = AlertManagement()
        client = MagicMock()
        with _patch.object(
            tools.anomaly_manager, "validate_anomaly_payload",
            side_effect=RuntimeError("validator bug"),
        ):
            with pytest.raises(RuntimeError):
                await tools._handle_create(
                    client,
                    {"resource_type": "anomalies", "dry_run": True, "anomaly_data": {"name": "x"}},
                )

    @pytest.mark.asyncio
    async def test_dry_run_accepts_documented_flat_payload(self):
        """dry_run must see the SAME assembled payload live create sees — the
        flat-field merge applies to both, or a documented flat payload
        false-fails in preview while succeeding live."""
        from src.revenium_mcp_server.tools_decomposed.alert_management import (
            AlertManagement,
        )

        tools = AlertManagement()
        client = MagicMock()
        tools.get_client = AsyncMock(return_value=client)
        result = await tools.handle_action(
            "create",
            {
                "dry_run": True,
                "name": "High Cost Alert",
                "alertType": "THRESHOLD",
                "metricType": "TOTAL_COST",
                "threshold": 100,
                "periodDuration": "FIFTEEN_MINUTES",
                "email": "alerts@company.com",
            },
        )
        text = result[0].text
        assert "Dry Run Successful" in text or "DRY RUN" in text
        assert "Missing anomaly_data" not in text

    @pytest.mark.asyncio
    async def test_dry_run_rejects_banned_period_like_live(self):
        from src.revenium_mcp_server.tools_decomposed.alert_management import (
            AlertManagement,
        )
        from src.revenium_mcp_server.common.error_handling import ToolError

        tools = AlertManagement()
        client = MagicMock()
        tools.get_client = AsyncMock(return_value=client)
        with pytest.raises(ToolError) as exc_info:
            await tools.handle_action(
                "create",
                {
                    "dry_run": True,
                    "name": "Spike",
                    "alertType": "THRESHOLD",
                    "metricType": "TOTAL_COST",
                    "threshold": 100,
                    "periodDuration": "FIVE_MINUTES",
                    "email": "a@b.io",
                },
            )
        assert "FIFTEEN_MINUTES" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Part C: _handle_reset_budget (budget accumulation reset)
# ---------------------------------------------------------------------------

class TestHandleResetBudget:
    """Tests for _handle_reset_budget."""

    @pytest.mark.asyncio
    async def test_reset_budget_success(self, alert_mgmt, mock_client):
        """Successful reset renders the anomaly id and reset confirmation."""
        mock_client.reset_anomaly_budget.return_value = {
            "anomalyId": "a1",
            "currentAccumulation": 0,
        }
        result = await alert_mgmt._handle_reset_budget(mock_client, {"anomaly_id": "a1"})
        text = _text(result)
        assert "a1" in text
        assert "reset" in text.lower()
        mock_client.reset_anomaly_budget.assert_awaited_once_with("a1")

    @pytest.mark.asyncio
    async def test_reset_of_a_department_grouped_budget_names_the_spend_outside_every_department(
        self, alert_mgmt, mock_client
    ):
        """BACK-5954: a reset answers the grouped resource, figure included."""
        mock_client.reset_anomaly_budget.return_value = {
            "anomalyId": 178302,
            "threshold": 500.0,
            "groups": [],
            "spendNotInAnyDepartment": 1250.0,
        }
        text = _text(await alert_mgmt._handle_reset_budget(mock_client, {"anomaly_id": "a1"}))
        lines = [ln for ln in text.splitlines() if "outside every department" in ln]
        assert lines == [
            "**Department gap**: 1250 outside every department (not covered by this budget)"
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("missing", [{"spendNotInAnyDepartment": None}, {}])
    async def test_reset_without_the_figure_prints_no_such_line(
        self, alert_mgmt, mock_client, missing
    ):
        mock_client.reset_anomaly_budget.return_value = {"anomalyId": "a1", **missing}
        text = _text(await alert_mgmt._handle_reset_budget(mock_client, {"anomaly_id": "a1"}))
        assert "Department gap" not in text

    @pytest.mark.asyncio
    async def test_reset_budget_missing_id_raises(self, alert_mgmt, mock_client):
        with pytest.raises(ToolError):
            await alert_mgmt._handle_reset_budget(mock_client, {})

    @pytest.mark.asyncio
    async def test_reset_budget_404_translates_to_not_found(self, alert_mgmt, mock_client):
        from src.revenium_mcp_server.client import ReveniumAPIError

        mock_client.reset_anomaly_budget.side_effect = ReveniumAPIError(
            "not found", status_code=404
        )
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_reset_budget(mock_client, {"anomaly_id": "missing"})
        assert "missing" in str(exc_info.value.message)

    @pytest.mark.asyncio
    async def test_reset_budget_422_explains_cumulative_usage_requirement(
        self, alert_mgmt, mock_client
    ):
        """422 means the anomaly is not a CUMULATIVE_USAGE budget alert."""
        from src.revenium_mcp_server.client import ReveniumAPIError

        mock_client.reset_anomaly_budget.side_effect = ReveniumAPIError(
            "not cumulative", status_code=422
        )
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_reset_budget(mock_client, {"anomaly_id": "a1"})
        assert "CUMULATIVE_USAGE" in str(exc_info.value.message) or any(
            "CUMULATIVE_USAGE" in s for s in exc_info.value.suggestions
        )

    @pytest.mark.asyncio
    async def test_reset_budget_routed_via_handle_action_with_alert_id_alias(
        self, alert_mgmt, mock_client
    ):
        """handle_action routes reset_budget and honors the alert_id alias."""
        mock_client.reset_anomaly_budget.return_value = {"anomalyId": "a9"}
        result = await alert_mgmt.handle_action("reset_budget", {"alert_id": "a9"})
        text = _text(result)
        assert "a9" in text
        mock_client.reset_anomaly_budget.assert_awaited_once_with("a9")

    @pytest.mark.asyncio
    async def test_reset_budget_in_supported_actions(self, alert_mgmt):
        actions = await alert_mgmt._get_supported_actions()
        assert "reset_budget" in actions


# ---------------------------------------------------------------------------
# BACK-3944: get_budget_portfolio group_limit -> groupLimit (1 to 100)
# ---------------------------------------------------------------------------

class TestBudgetPortfolioGroupLimit:
    @staticmethod
    def _empty_portfolio(mock_client):
        mock_client.get_budget_portfolio = AsyncMock(return_value={"_embedded": {}})
        mock_client._extract_embedded_data = MagicMock(return_value=[])
        mock_client._extract_pagination_info = MagicMock(return_value={})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("group_limit, sent", [(1, 1), (100, 100), ("10", 10)])
    async def test_forwards_group_limit_as_group_limit_param(
        self, alert_mgmt, mock_client, group_limit, sent
    ):
        self._empty_portfolio(mock_client)
        await alert_mgmt._handle_get_budget_portfolio(mock_client, {"group_limit": group_limit})
        assert mock_client.get_budget_portfolio.call_args.kwargs["groupLimit"] == sent

    @pytest.mark.asyncio
    async def test_omits_group_limit_when_unset(self, alert_mgmt, mock_client):
        self._empty_portfolio(mock_client)
        await alert_mgmt._handle_get_budget_portfolio(mock_client, {})
        assert "groupLimit" not in mock_client.get_budget_portfolio.call_args.kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize("group_limit", [0, 101, -1, True, 2.5, "ten"])
    async def test_rejects_group_limit_outside_1_to_100_before_the_call(
        self, alert_mgmt, mock_client, group_limit
    ):
        self._empty_portfolio(mock_client)
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_get_budget_portfolio(mock_client, {"group_limit": group_limit})
        assert exc_info.value.field == "group_limit"
        assert "1 to 100" in exc_info.value.message
        mock_client.get_budget_portfolio.assert_not_called()

    def test_progress_reads_never_carry_group_limit(self):
        assert AlertManagement._budget_progress_filters({"group_limit": 5}) == {}

    @pytest.mark.asyncio
    async def test_group_limit_is_in_the_input_schema(self, alert_mgmt):
        schema = (await alert_mgmt._get_input_schema())["properties"]["group_limit"]
        assert (schema["minimum"], schema["maximum"]) == (1, 100)

    @pytest.mark.asyncio
    async def test_the_input_schema_and_the_help_say_group_limit_names_the_nearest_groups(self, alert_mgmt):
        schema = (await alert_mgmt._get_input_schema())["properties"]["group_limit"]
        examples = _text(await alert_mgmt._handle_get_examples({"alert_type": "cumulative_usage"}))
        help_text = " ".join(examples.replace("\n# ", " ").split())

        for text in (schema["description"], help_text):
            assert "the groups nearest the limit that are still under it" in text
            assert "at most 10 and never more than group_limit" in text
        assert "get_budget_portfolio(page=0, group_limit=10)" in examples


# ---------------------------------------------------------------------------
# BACK-7509: get_budget_portfolio period_totals -> periodTotals, answered on page 0
# ---------------------------------------------------------------------------

MONTHLY_TOTALS = {
    "period": "MONTHLY",
    "budgetCount": 9,
    "ungroupedDollar": {
        "budgetCount": 4, "spendTotal": 1234.5, "limitTotal": 5000.0,
        "atRiskCount": 1, "limitReachedCount": 2,
    },
    "groupedDollar": {"budgetCount": 2, "spendTotal": 300.0, "atRiskCount": 0, "limitReachedCount": 1},
    "otherMetricCounts": {"COST_PER_TRANSACTION": 1},
    "notInTotals": {"DEPARTMENT_DELETED": 1, "INVALID_LIMIT": 1},
}
DAILY_TOTALS = {
    "period": "DAILY",
    "budgetCount": 1,
    "ungroupedDollar": {
        "budgetCount": 1, "spendTotal": 12.0, "limitTotal": 50.0,
        "atRiskCount": 0, "limitReachedCount": 0,
    },
    "groupedDollar": {"budgetCount": 0, "spendTotal": 0.0, "atRiskCount": 0, "limitReachedCount": 0},
    "otherMetricCounts": {},
    "notInTotals": {},
}
EMPTY_TEAM_TEXT = (
    "**Budget Progress Portfolio**\n\n"
    "No budget alerts you can read on the team your credentials resolve to (other teams you can read may have "
    "some). Create one with `create_cumulative_usage_alert(...)` to start tracking period spend."
)
PORTFOLIO_ROW = {
    "alertId": "a1", "name": "Eng", "metricType": "TOTAL_COST",
    "currentValue": 10.0, "threshold": 100.0, "percentUsed": 0.1,
}


class TestBudgetPortfolioPeriodTotals:
    @staticmethod
    def _portfolio(mock_client, rows=(PORTFOLIO_ROW,), **answer):
        mock_client.get_budget_portfolio = AsyncMock(return_value={"_embedded": {}, **answer})
        mock_client._extract_embedded_data = MagicMock(return_value=list(rows))
        mock_client._extract_pagination_info = MagicMock(
            return_value={"number": 0, "totalPages": 3, "totalElements": 41}
        )

    async def _text_for(self, alert_mgmt, mock_client, arguments, **answer):
        self._portfolio(mock_client, **answer)
        return _text(await alert_mgmt._handle_get_budget_portfolio(mock_client, arguments))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("arguments", [{"period_totals": True}, {"period_totals": True, "page": 0}])
    async def test_page_0_sends_period_totals_true(self, alert_mgmt, mock_client, arguments):
        self._portfolio(mock_client)
        await alert_mgmt._handle_get_budget_portfolio(mock_client, arguments)
        kwargs = mock_client.get_budget_portfolio.call_args.kwargs
        assert kwargs["periodTotals"] is True
        assert kwargs["page"] == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("arguments", [{}, {"period_totals": False}, {"page": 2}])
    async def test_period_totals_is_not_sent_unless_asked(self, alert_mgmt, mock_client, arguments):
        text = await self._text_for(alert_mgmt, mock_client, arguments)
        assert "periodTotals" not in mock_client.get_budget_portfolio.call_args.kwargs
        assert "Totals per budget period" not in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("page", [1, "2"])
    async def test_refused_off_page_0_before_the_call(self, alert_mgmt, mock_client, page):
        self._portfolio(mock_client)
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_get_budget_portfolio(
                mock_client, {"period_totals": True, "page": page}
            )
        assert exc_info.value.field == "period_totals"
        assert "page 0 only" in exc_info.value.message
        assert "ignores it on every other page" in exc_info.value.message
        assert any("page=0" in s for s in exc_info.value.suggestions)
        mock_client.get_budget_portfolio.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", ["maybe", 1, "true"])
    async def test_refuses_a_value_that_is_not_true_or_false(self, alert_mgmt, mock_client, value):
        self._portfolio(mock_client)
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_get_budget_portfolio(mock_client, {"period_totals": value})
        assert exc_info.value.field == "period_totals"
        mock_client.get_budget_portfolio.assert_not_called()

    def test_progress_reads_never_carry_period_totals(self):
        assert AlertManagement._budget_progress_filters({"period_totals": True}) == {}
        assert AlertManagement._single_budget_progress_filters({"period_totals": True}) == {}

    @pytest.mark.asyncio
    async def test_renders_each_period_with_both_dollar_lines_apart(self, alert_mgmt, mock_client):
        text = await self._text_for(
            alert_mgmt, mock_client, {"period_totals": True},
            periodTotals=[MONTHLY_TOTALS, DAILY_TOTALS],
        )

        assert "- Eng (`a1`)" in text
        assert "Page 0 of 3 · 41 total" in text
        totals = text.split("**Totals per budget period**", 1)[1]
        assert "A dollar covered by two budgets counts in both, so these totals can double count" in totals
        assert "never added to the one-limit line" in totals
        assert "- MONTHLY · 9 budgets\n" in totals
        assert (
            "  - One limit per budget: $1,234.50 spent of $5,000.00 budgeted · 4 budgets, switched-off "
            "ones included · 1 enabled at risk (70% to 100% used) · 2 enabled over the limit "
            "(more than 100% used)\n"
        ) in totals
        assert (
            "  - Split per group (no limit total: each group has its own limit): $300.00 spent · "
            "2 budgets, switched-off ones included · 0 enabled with the highest group at risk "
            "(70% to 100% used) · 1 enabled with the highest group over the limit (more than 100% used)\n"
        ) in totals
        assert (
            "  - Budgets on other metrics, not in the totals above (those cover TOTAL_COST and TOOL_COST "
            "budgets only): COST_PER_TRANSACTION 1\n"
        ) in totals
        assert "not a dollar metric" not in totals.lower()
        assert (
            "  - Left out of both dollar lines: DEPARTMENT_DELETED 1 (the budget's department was "
            "deleted), INVALID_LIMIT 1 (the limit is zero or negative)\n"
        ) in totals
        assert "- DAILY · 1 budget\n" in totals
        assert "$12.00 spent of $50.00 budgeted · 1 budget, switched-off ones included" in totals
        assert "$12.00 spent of $50.00 budgeted" in totals
        assert "$1,534.50" not in totals

    @pytest.mark.asyncio
    async def test_a_period_without_other_metrics_or_left_out_budgets_has_no_such_lines(
        self, alert_mgmt, mock_client
    ):
        text = await self._text_for(
            alert_mgmt, mock_client, {"period_totals": True}, periodTotals=[DAILY_TOTALS]
        )
        assert "Budgets on other metrics" not in text
        assert "Left out of both dollar lines" not in text

    @pytest.mark.asyncio
    async def test_absent_figures_read_n_a_never_zero(self, alert_mgmt, mock_client):
        sparse = {
            "period": "WEEKLY",
            "ungroupedDollar": {"budgetCount": 1, "spendTotal": None, "atRiskCount": 0, "limitReachedCount": 0},
            "groupedDollar": None,
        }
        text = await self._text_for(
            alert_mgmt, mock_client, {"period_totals": True}, periodTotals=[sparse]
        )
        assert "- WEEKLY · n/a budgets" in text
        assert "One limit per budget: n/a spent of n/a budgeted" in text
        assert "Split per group (no limit total: each group has its own limit): not in the platform's answer" in text
        assert "$0.00" not in text

    @pytest.mark.asyncio
    async def test_says_so_when_the_answer_carries_no_totals(self, alert_mgmt, mock_client):
        text = await self._text_for(alert_mgmt, mock_client, {"period_totals": True})
        assert text.endswith(
            "**Totals per budget period**: period_totals was asked for, but the platform's answer "
            "carries no periodTotals."
        )

    @pytest.mark.asyncio
    async def test_totals_show_on_a_page_with_no_listed_budget(self, alert_mgmt, mock_client):
        not_calculated = {
            **DAILY_TOTALS,
            "budgetCount": 2,
            "ungroupedDollar": {**DAILY_TOTALS["ungroupedDollar"], "budgetCount": 0, "spendTotal": 0.0, "limitTotal": 0.0},
            "notInTotals": {"NOT_CALCULATED": 2},
        }
        text = await self._text_for(
            alert_mgmt, mock_client, {"period_totals": True}, rows=(), periodTotals=[not_calculated]
        )
        assert "No budget on this page." in text
        assert "NOT_CALCULATED 2 (the budget cannot be calculated; the items leave it out)" in text
        assert "No budget alerts you can read" not in text

    @pytest.mark.asyncio
    async def test_an_empty_page_past_the_first_is_not_read_as_no_budget_alerts(self, alert_mgmt, mock_client):
        text = await self._text_for(alert_mgmt, mock_client, {"page": 3}, rows=())

        assert "No budget alert on page 3" in text
        assert "page=0" in text
        assert "No budget alerts you can read" not in text

    @pytest.mark.asyncio
    async def test_a_later_page_of_an_empty_portfolio_does_not_point_at_page_0(self, alert_mgmt, mock_client):
        self._portfolio(mock_client, rows=())
        mock_client._extract_pagination_info = MagicMock(
            return_value={"number": 3, "totalPages": 0, "totalElements": 0}
        )

        text = _text(await alert_mgmt._handle_get_budget_portfolio(mock_client, {"page": 3}))

        assert "No budget alerts you can read" in text
        assert "page=0" not in text

    @pytest.mark.asyncio
    async def test_an_empty_totals_list_says_there_is_nothing_to_total(self, alert_mgmt, mock_client):
        text = await self._text_for(alert_mgmt, mock_client, {"period_totals": True}, periodTotals=[])
        assert text.endswith("**Totals per budget period**\n\nNo budget to total.")

    @pytest.mark.asyncio
    async def test_a_team_with_no_budget_and_an_empty_totals_list_reads_as_an_empty_team(
        self, alert_mgmt, mock_client
    ):
        text = await self._text_for(
            alert_mgmt, mock_client, {"period_totals": True}, rows=(), periodTotals=[]
        )
        assert text == EMPTY_TEAM_TEXT

    @pytest.mark.asyncio
    async def test_a_team_with_no_budget_and_no_totals_in_the_answer_reads_as_an_empty_team(
        self, alert_mgmt, mock_client
    ):
        text = await self._text_for(alert_mgmt, mock_client, {"period_totals": True}, rows=())
        assert text == (
            f"{EMPTY_TEAM_TEXT}\n\n**Totals per budget period**: period_totals was asked for, but the "
            "platform's answer carries no periodTotals."
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, arguments",
        [
            ("get_budget_progress", {"anomaly_id": "a1", "period_totals": True}),
            ("list", {"resource_type": "anomalies", "period_totals": True}),
            ("get", {"anomaly_id": "a1", "period_totals": False}),
        ],
    )
    async def test_every_other_action_refuses_period_totals(
        self, alert_mgmt, mock_client, action, arguments
    ):
        mock_client.get_anomaly_budget_progress = AsyncMock()
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt.handle_action(action, arguments)
        assert exc_info.value.field == "period_totals"
        assert exc_info.value.message == (
            f"{action} does not read period_totals; it is read only by get_budget_portfolio. "
            "For totals per budget period over every budget on the team, call get_budget_portfolio "
            "with page=0 and period_totals=true."
        )
        mock_client.get_anomaly_budget_progress.assert_not_called()
        mock_client.get_anomalies.assert_not_called()
        mock_client.get_anomaly_by_id.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_budget_portfolio_takes_period_totals_through_handle_action(
        self, alert_mgmt, mock_client
    ):
        self._portfolio(mock_client)
        result = await alert_mgmt.handle_action("get_budget_portfolio", {"period_totals": True})
        assert mock_client.get_budget_portfolio.call_args.kwargs["periodTotals"] is True
        assert _text(result).endswith(
            "**Totals per budget period**: period_totals was asked for, but the platform's answer "
            "carries no periodTotals."
        )

    def test_fixtures_match_the_platform_contract(self):
        from src.revenium_mcp_server.generated.hypercurrent_models import BudgetPeriodTotalsResource

        for fixture in (MONTHLY_TOTALS, DAILY_TOTALS):
            BudgetPeriodTotalsResource.model_validate(fixture)

    @pytest.mark.asyncio
    async def test_period_totals_is_in_the_input_schema(self, alert_mgmt):
        schema = (await alert_mgmt._get_input_schema())["properties"]["period_totals"]
        assert "page 0 only" in schema["description"]
        assert "counts in both" in schema["description"]


# ---------------------------------------------------------------------------
# BACK-6891: one per-group budget's groups, a page at a time, with totals over all of them
# ---------------------------------------------------------------------------

class TestSingleBudgetGroupPages:
    @staticmethod
    def _paged_progress(summary=None, group_page=None):
        """GroupedBudgetProgressResource as release/v2.29.0 answers a request with a group argument."""
        payload = {
            "anomalyId": 178302,
            "metricType": "TOTAL_COST",
            "threshold": 500.0,
            "groups": [
                {"groupValue": "eng@acme.com", "groupDisplayName": "Eng", "currentValue": 600.0,
                 "remaining": -100.0, "percentUsed": 1.2},
            ],
        }
        if summary is not None:
            payload["summary"] = summary
        if group_page is not None:
            payload["groupPage"] = group_page
        return payload

    SUMMARY = {
        "groupCount": 1200,
        "groupsOverLimit": 37,
        "checkedGroupCount": 1198,
        "worstPercentUsed": 1.2,
        "totalCurrentValue": 48210.5,
    }
    FIRST_OF_48 = {"size": 25, "totalElements": 1200, "totalPages": 48, "number": 0}
    OUTSIDE_THE_BMP = "\U0001D400"

    async def _single(self, alert_mgmt, mock_client, payload, **arguments):
        mock_client.get_anomaly_budget_progress = AsyncMock(return_value=payload)
        return _text(
            await alert_mgmt._handle_get_budget_progress(
                mock_client, {"anomaly_id": "5jgQQ7", **arguments}
            )
        )

    @staticmethod
    def _entry_line(text):
        return next(ln for ln in text.splitlines() if ln.startswith("- "))

    @pytest.mark.asyncio
    async def test_summary_gives_the_totals_over_every_group_instead_of_state_unavailable(
        self, alert_mgmt, mock_client
    ):
        text = await self._single(
            alert_mgmt, mock_client, self._paged_progress(self.SUMMARY, self.FIRST_OF_48), group_size=25
        )
        assert "state unavailable" not in text
        assert self._entry_line(text) == (
            "- `178302` · metric TOTAL_COST · $48,210.50/$500.00 summed across groups"
            " · highest group 120% used (the figure the per-group alert uses)"
            " · 37 of 1198 checked groups at or over the threshold"
            " · 1200 groups, 2 of them deleted departments' groups that are never checked"
        )

    @pytest.mark.asyncio
    async def test_every_group_checked_says_only_how_many_are_over(self, alert_mgmt, mock_client):
        summary = {**self.SUMMARY, "groupCount": 1198}
        text = await self._single(alert_mgmt, mock_client, self._paged_progress(summary), group_size=25)
        assert self._entry_line(text).endswith(" · 37 of 1198 checked groups at or over the threshold")

    @pytest.mark.asyncio
    async def test_a_summary_without_a_highest_group_share_prints_no_share(
        self, alert_mgmt, mock_client
    ):
        summary = {**self.SUMMARY, "worstPercentUsed": None}
        text = await self._single(alert_mgmt, mock_client, self._paged_progress(summary), group_size=25)
        assert self._entry_line(text) == (
            "- `178302` · metric TOTAL_COST · $48,210.50/$500.00 summed across groups"
            " · 37 of 1198 checked groups at or over the threshold"
            " · 1200 groups, 2 of them deleted departments' groups that are never checked"
        )
        assert "highest group" not in text

    @pytest.mark.asyncio
    async def test_the_page_line_says_which_page_and_how_many_groups_match(
        self, alert_mgmt, mock_client
    ):
        text = await self._single(
            alert_mgmt, mock_client, self._paged_progress(self.SUMMARY, self.FIRST_OF_48),
            group_search="eng",
        )
        assert "Groups: page 1 of 48 (group_page=0) · 1200 matching" in text
        assert (
            "More groups exist: pass group_page=1 with the same group_size and group_search "
            "for the next page." in text
        )

    @pytest.mark.asyncio
    async def test_the_last_page_offers_no_next_page(self, alert_mgmt, mock_client):
        last = {**self.FIRST_OF_48, "number": 47}
        text = await self._single(
            alert_mgmt, mock_client, self._paged_progress(self.SUMMARY, last), group_page=47
        )
        assert "Groups: page 48 of 48 (group_page=47) · 1200 matching" in text
        assert "More groups exist" not in text

    @pytest.mark.asyncio
    async def test_a_search_no_group_matches_says_so(self, alert_mgmt, mock_client):
        empty = {"size": 25, "totalElements": 0, "totalPages": 0, "number": 0}
        text = await self._single(
            alert_mgmt, mock_client, self._paged_progress(self.SUMMARY, empty), group_search="zzz"
        )
        assert "Groups: no group matches · 0 matching" in text
        assert "page 1 of 0" not in text
        assert "More groups exist" not in text

    @pytest.mark.asyncio
    async def test_a_page_past_the_last_names_the_last_page(self, alert_mgmt, mock_client):
        past = {**self.FIRST_OF_48, "number": 50}
        text = await self._single(
            alert_mgmt, mock_client, self._paged_progress(self.SUMMARY, past), group_page=50
        )
        assert (
            "Groups: group_page=50 is past the last page, group_page=47 · 1200 matching" in text
        )
        assert "More groups exist" not in text

    @pytest.mark.asyncio
    async def test_group_page_above_the_platforms_int_range_is_refused_before_the_call(
        self, alert_mgmt, mock_client
    ):
        with pytest.raises(ToolError) as exc_info:
            await self._single(alert_mgmt, mock_client, self._paged_progress(), group_page=2**31)
        assert exc_info.value.field == "group_page"
        assert str(2**31 - 1) in exc_info.value.message
        mock_client.get_anomaly_budget_progress.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_highest_group_page_the_platform_reads_is_sent(self, alert_mgmt, mock_client):
        await self._single(alert_mgmt, mock_client, self._paged_progress(), group_page=2**31 - 1)
        assert mock_client.get_anomaly_budget_progress.call_args.kwargs["groupPage"] == 2**31 - 1

    @pytest.mark.asyncio
    async def test_group_search_is_measured_in_the_platforms_utf16_units(
        self, alert_mgmt, mock_client
    ):
        with pytest.raises(ToolError) as exc_info:
            await self._single(alert_mgmt, mock_client, self._paged_progress(), group_search=self.OUTSIDE_THE_BMP * 51)
        assert exc_info.value.field == "group_search"
        assert "it has 102" in exc_info.value.message
        assert "100 UTF-16 units" in exc_info.value.message
        assert "counts as 2" in exc_info.value.message
        mock_client.get_anomaly_budget_progress.assert_not_called()

    @pytest.mark.asyncio
    async def test_fifty_characters_of_two_utf16_units_each_are_sent(self, alert_mgmt, mock_client):
        await self._single(alert_mgmt, mock_client, self._paged_progress(), group_search=self.OUTSIDE_THE_BMP * 50)
        assert mock_client.get_anomaly_budget_progress.call_args.kwargs["groupSearch"] == self.OUTSIDE_THE_BMP * 50

    @pytest.mark.asyncio
    async def test_group_search_is_measured_after_the_platform_trims_it(self, alert_mgmt, mock_client):
        search = "  " + "x" * 100 + "  "
        await self._single(alert_mgmt, mock_client, self._paged_progress(), group_search=search)
        assert mock_client.get_anomaly_budget_progress.call_args.kwargs["groupSearch"] == search

    @pytest.mark.asyncio
    async def test_a_400_with_a_group_argument_is_not_reported_as_a_missing_alert(
        self, alert_mgmt, mock_client
    ):
        mock_client.get_anomaly_budget_progress = AsyncMock(
            side_effect=ReveniumAPIError(
                "HTTP 400: Invalid request",
                status_code=400,
                platform_text="Invalid request - groupSize must be between 1 and 100. Received 0.",
            )
        )
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_get_budget_progress(
                mock_client, {"anomaly_id": "5jgQQ7", "group_size": 25}
            )
        assert exc_info.value.message == (
            "The platform refused the budget progress of '5jgQQ7' (Invalid request - groupSize must be "
            "between 1 and 100. Received 0.). It answers 400 for a group_page, group_size or "
            "group_search it does not accept, and for an alert that is not a CUMULATIVE_USAGE budget "
            "with a tracking period."
        )
        assert exc_info.value.suggestions == [
            "Send group_page from 0, group_size from 1 to 100 and group_search of at most 100 UTF-16 "
            "units after trimming (a character outside the Basic Multilingual Plane, such as an emoji, "
            "counts as 2)",
            "Use get(anomaly_id=...) to check the alert's alertType",
        ]

    @pytest.mark.asyncio
    async def test_a_400_without_a_group_argument_says_the_alert_is_not_a_budget(
        self, alert_mgmt, mock_client
    ):
        mock_client.get_anomaly_budget_progress = AsyncMock(
            side_effect=ReveniumAPIError(
                "HTTP 400: Invalid request",
                status_code=400,
                platform_text="Anomaly with id 5jgQQ7 is not a CUMULATIVE_USAGE type anomaly",
            )
        )
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_id": "5jgQQ7"})
        assert exc_info.value.message == (
            "The platform refused the budget progress of '5jgQQ7' (Anomaly with id 5jgQQ7 is not a "
            "CUMULATIVE_USAGE type anomaly). It answers 400 for an alert that is not a "
            "CUMULATIVE_USAGE budget with a tracking period."
        )
        assert exc_info.value.suggestions == [
            "Use get(anomaly_id=...) to check the alert's alertType",
            "Budget progress applies to alerts created via create_cumulative_usage_alert",
        ]

    @pytest.mark.asyncio
    async def test_a_400_that_cannot_decode_the_id_is_still_a_missing_alert_with_group_arguments(
        self, alert_mgmt, mock_client
    ):
        mock_client.get_anomaly_budget_progress = AsyncMock(
            side_effect=ReveniumAPIError(
                "HTTP 400: Failed to decode hashed id", status_code=400,
                response_data={"error_data": {"message": "Failed to decode hashed id"}},
            )
        )
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_get_budget_progress(
                mock_client, {"anomaly_id": "zZzBogus9", "group_size": 25}
            )
        assert exc_info.value.message == "Alert not found for id: 'zZzBogus9'"

    @pytest.mark.asyncio
    async def test_an_answer_without_a_group_page_prints_no_page_line(self, alert_mgmt, mock_client):
        text = await self._single(alert_mgmt, mock_client, self._paged_progress())
        assert "Groups: page" not in text
        assert self._entry_line(text) == (
            "- `178302` · metric TOTAL_COST · $600.00/$500.00 summed across groups"
            " · highest group 120% used (the figure the per-group alert uses)"
            " · 1 of 1 checked groups at or over the threshold"
        )

    @pytest.mark.asyncio
    async def test_group_arguments_reach_the_single_read_in_the_platform_spelling(
        self, alert_mgmt, mock_client
    ):
        await self._single(
            alert_mgmt, mock_client, self._paged_progress(),
            group_page="2", group_size=10, group_search="eng",
        )
        kwargs = mock_client.get_anomaly_budget_progress.call_args.kwargs
        assert (kwargs["groupPage"], kwargs["groupSize"], kwargs["groupSearch"]) == (2, 10, "eng")

    @pytest.mark.asyncio
    async def test_no_group_argument_sends_no_group_parameter(self, alert_mgmt, mock_client):
        await self._single(alert_mgmt, mock_client, self._paged_progress())
        kwargs = mock_client.get_anomaly_budget_progress.call_args.kwargs
        assert not {"groupPage", "groupSize", "groupSearch"} & kwargs.keys()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "argument", [{"group_page": 0}, {"group_size": 10}, {"group_search": "eng"}]
    )
    async def test_group_arguments_are_refused_with_anomaly_ids(
        self, alert_mgmt, mock_client, argument
    ):
        mock_client.get_budget_progress_bulk = AsyncMock(return_value={"items": []})
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_get_budget_progress(
                mock_client, {"anomaly_ids": ["a1", "a2"], **argument}
            )
        assert next(iter(argument)) in exc_info.value.message
        assert "anomaly_id" in exc_info.value.message
        mock_client.get_budget_progress_bulk.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("group_size", [0, 101, True, 2.5, "ten"])
    async def test_group_size_outside_1_to_100_is_refused_before_the_call(
        self, alert_mgmt, mock_client, group_size
    ):
        with pytest.raises(ToolError) as exc_info:
            await self._single(alert_mgmt, mock_client, self._paged_progress(), group_size=group_size)
        assert exc_info.value.field == "group_size"
        assert "1 to 100" in exc_info.value.message
        mock_client.get_anomaly_budget_progress.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("group_page", [-1, True, "first"])
    async def test_group_page_below_zero_or_not_whole_is_refused_before_the_call(
        self, alert_mgmt, mock_client, group_page
    ):
        with pytest.raises(ToolError) as exc_info:
            await self._single(alert_mgmt, mock_client, self._paged_progress(), group_page=group_page)
        assert exc_info.value.field == "group_page"
        mock_client.get_anomaly_budget_progress.assert_not_called()

    @pytest.mark.asyncio
    async def test_group_search_over_100_characters_is_refused_before_the_call(
        self, alert_mgmt, mock_client
    ):
        with pytest.raises(ToolError) as exc_info:
            await self._single(alert_mgmt, mock_client, self._paged_progress(), group_search="x" * 101)
        assert exc_info.value.field == "group_search"
        assert "100 UTF-16 units" in exc_info.value.message
        mock_client.get_anomaly_budget_progress.assert_not_called()

    @pytest.mark.asyncio
    async def test_group_search_of_100_characters_is_sent(self, alert_mgmt, mock_client):
        await self._single(alert_mgmt, mock_client, self._paged_progress(), group_search="x" * 100)
        assert mock_client.get_anomaly_budget_progress.call_args.kwargs["groupSearch"] == "x" * 100

    @pytest.mark.asyncio
    async def test_the_portfolio_refuses_the_group_page_arguments(self, alert_mgmt, mock_client):
        mock_client.get_budget_portfolio = AsyncMock(return_value={"_embedded": {}})
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt.handle_action("get_budget_portfolio", {"group_size": 10})
        assert "group_size" in exc_info.value.message
        mock_client.get_budget_portfolio.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_group_page_arguments_are_in_the_input_schema(self, alert_mgmt):
        properties = (await alert_mgmt._get_input_schema())["properties"]
        assert (properties["group_size"]["minimum"], properties["group_size"]["maximum"]) == (1, 100)
        assert (properties["group_page"]["minimum"], properties["group_page"]["maximum"]) == (0, 2**31 - 1)

    @pytest.mark.asyncio
    async def test_the_group_search_schema_states_the_limit_the_tool_and_platform_apply(self, alert_mgmt):
        group_search = (await alert_mgmt._get_input_schema())["properties"]["group_search"]
        assert group_search["description"].endswith(
            "The totals still cover every group. The text may be at most 100 UTF-16 units after trimming (a character "
            "outside the Basic Multilingual Plane, such as an emoji, counts as 2)"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "search", ["  " + "x" * 100 + "  ", "\U0001D400" * 50, "x" * 100], ids=["padded", "astral", "plain"]
    )
    async def test_the_group_search_schema_admits_every_search_the_tool_sends(
        self, alert_mgmt, mock_client, search
    ):
        group_search = (await alert_mgmt._get_input_schema())["properties"]["group_search"]
        await self._single(alert_mgmt, mock_client, self._paged_progress(), group_search=search)
        jsonschema.validate(search, group_search)
        assert mock_client.get_anomaly_budget_progress.call_args.kwargs["groupSearch"] == search


# ---------------------------------------------------------------------------
# BACK-2374 Part D: get_budget_portfolio (budget-progress read scoped to the resolved team)
# ---------------------------------------------------------------------------

class TestHandleGetBudgetPortfolio:
    """Tests for _handle_get_budget_portfolio."""

    @staticmethod
    def _entry(**over):
        # Real dev payload shape: portfolio/bulk items carry the hashed id
        # under alertId (anomalyId only exists on the single per-anomaly
        # endpoint, as the numeric internal id).
        base = {
            "alertId": "a1",
            "name": "Monthly Budget",
            "metricType": "TOTAL_COST",
            "threshold": 1000,
            "currentValue": 250,
            "percentUsed": 0.25,
            "aheadBehindVsLinear": {"status": "ON_TRACK"},
        }
        base.update(over)
        return base

    @pytest.mark.asyncio
    async def test_portfolio_renders_entry_fields(self, alert_mgmt, mock_client):
        mock_client.get_budget_portfolio = AsyncMock(return_value={
            "_embedded": {"budgetProgressList": [self._entry()]},
            "page": {"number": 0, "size": 20, "totalElements": 1, "totalPages": 1},
        })
        mock_client._extract_embedded_data = MagicMock(return_value=[self._entry()])
        mock_client._extract_pagination_info = MagicMock(
            return_value={"number": 0, "size": 20, "totalElements": 1, "totalPages": 1}
        )
        result = await alert_mgmt._handle_get_budget_portfolio(mock_client, {})
        text = _text(result)
        assert "Monthly Budget" in text
        assert "a1" in text
        assert "TOTAL_COST" in text
        assert "ON_TRACK" in text
        assert "25% used" in text

    @staticmethod
    def _grouped_entry(**over):
        # Live dev shape of a groupBy=MODEL budget in the portfolio
        # (2026-10-07): the totals add every group; the grouped fields are
        # fractions of the per-group threshold.
        base = {
            "alertId": "g1",
            "name": "Multi-Model Budget",
            "metricType": "TOTAL_COST",
            "threshold": 500.0,
            "currentValue": 460.0,
            "percentUsed": 0.92,
            "worstPercentUsed": 0.6,
            "groupCount": 2,
            "groupsOverLimit": 0,
            "risk": "LOW",
            "groups": [
                {"groupValue": "gpt-4", "currentValue": 300.0, "percentUsed": 0.6},
                {"groupValue": "claude-3", "currentValue": 160.0, "percentUsed": 0.32},
            ],
        }
        base.update(over)
        return base

    async def _render_portfolio(self, alert_mgmt, mock_client, entries):
        mock_client.get_budget_portfolio = AsyncMock(return_value={"_embedded": {}})
        mock_client._extract_embedded_data = MagicMock(return_value=entries)
        mock_client._extract_pagination_info = MagicMock(return_value={})
        return _text(await alert_mgmt._handle_get_budget_portfolio(mock_client, {}))

    @pytest.mark.asyncio
    async def test_portfolio_grouped_entry_leads_with_the_highest_group(
        self, alert_mgmt, mock_client
    ):
        """BACK-3944: a grouped budget's totals add every group, so the line
        names them as sums and shows the highest group, risk and the groups
        over the threshold, which is what the per-group alert acts on."""
        text = await self._render_portfolio(alert_mgmt, mock_client, [self._grouped_entry()])
        line = next(ln for ln in text.splitlines() if "`g1`" in ln)
        assert "$460.00/$500.00 summed across groups" in line
        assert "92% used summed across groups" in line
        assert "highest group 60% used (the figure the per-group alert uses)" in line
        assert "risk LOW (from the highest group)" in line
        assert "0 of 2 groups at or over the threshold" in line

    @pytest.mark.asyncio
    async def test_portfolio_grouped_entry_over_the_limit(self, alert_mgmt, mock_client):
        entry = self._grouped_entry(
            worstPercentUsed=1.2, groupsOverLimit=1, groupCount=3, risk="CRITICAL"
        )
        text = await self._render_portfolio(alert_mgmt, mock_client, [entry])
        assert "highest group 120% used" in text
        assert "risk CRITICAL" in text
        assert "1 of 3 groups at or over the threshold" in text

    @pytest.mark.asyncio
    async def test_portfolio_grouped_entry_with_zero_threshold_omits_the_highest_group(
        self, alert_mgmt, mock_client
    ):
        """worstPercentUsed is null for a zero threshold; it is omitted, never
        printed as None."""
        entry = self._grouped_entry(
            threshold=0.0, percentUsed=None, worstPercentUsed=None, groupsOverLimit=0
        )
        text = await self._render_portfolio(alert_mgmt, mock_client, [entry])
        assert "the figure the per-group alert uses" not in text
        assert "None" not in text
        assert "0 of 2 groups at or over the threshold" in text

    _GROUPED_ENTRY_LINE = (
        "- Multi-Model Budget (`g1`) · metric TOTAL_COST · $460.00/$500.00 summed across groups"
        " · 92% used summed across groups"
        " · highest group 60% used (the figure the per-group alert uses)"
        " · risk LOW (from the highest group) · 0 of 2 groups at or over the threshold"
    )

    async def _grouped_entry_line(self, alert_mgmt, mock_client, **over):
        text = await self._render_portfolio(alert_mgmt, mock_client, [self._grouped_entry(**over)])
        return next(ln for ln in text.splitlines() if "`g1`" in ln)

    @pytest.mark.asyncio
    async def test_portfolio_grouped_entry_shows_the_groups_close_to_the_limit(
        self, alert_mgmt, mock_client
    ):
        """BACK-8430: the count covers 80% up to 100%; the named groups are the nearest
        ones under the limit, in the platform's order, whether or not they reached 80%."""
        line = await self._grouped_entry_line(
            alert_mgmt, mock_client,
            groupsCloseToLimit=1,
            closestGroups=[
                {"groupValue": "acme-corp", "groupDisplayName": "Acme *Corp*\nLtd",
                 "currentValue": 450.25, "percentUsed": 0.9005},
                {"groupValue": "beta", "groupDisplayName": "", "currentValue": 160.0, "percentUsed": 0.32},
            ],
        )
        assert line == (
            f"{self._GROUPED_ENTRY_LINE}"
            " · groups at 80% or more of the threshold and under 100%: 1 (the unattributed group and deleted departments' groups are not counted)"
            " · groups nearest the threshold and still under it: Acme \\*Corp\\* Ltd $450.25, beta $160.00"
        )

    @pytest.mark.asyncio
    async def test_portfolio_grouped_entry_shows_the_close_count_without_named_groups(
        self, alert_mgmt, mock_client
    ):
        """Without group_limit the platform sends the count alone, and a measured zero is a figure."""
        line = await self._grouped_entry_line(alert_mgmt, mock_client, groupsCloseToLimit=0)
        assert line == (
            f"{self._GROUPED_ENTRY_LINE} · groups at 80% or more of the threshold and under 100%: 0 (the unattributed group and deleted departments' groups are not counted)"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "fields",
        [{}, {"groupsCloseToLimit": None, "closestGroups": None}, {"closestGroups": []}],
        ids=["absent", "null", "no-group-under-the-limit"],
    )
    async def test_portfolio_grouped_entry_without_close_groups_renders_as_before(
        self, alert_mgmt, mock_client, fields
    ):
        line = await self._grouped_entry_line(alert_mgmt, mock_client, **fields)
        assert line == self._GROUPED_ENTRY_LINE

    @pytest.mark.asyncio
    async def test_portfolio_ungrouped_entry_renders_as_before(self, alert_mgmt, mock_client):
        """A null groupCount is an ungrouped budget: no group wording at all."""
        entry = self._entry(
            groupCount=None, worstPercentUsed=None, groupsOverLimit=None, groupsCloseToLimit=None, risk="LOW"
        )
        text = await self._render_portfolio(alert_mgmt, mock_client, [entry])
        line = next(ln for ln in text.splitlines() if "`a1`" in ln)
        assert line == (
            "- Monthly Budget (`a1`) · metric TOTAL_COST · $250.00/$1,000.00 · 25% used"
            " · vs-linear ON_TRACK"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("current", "threshold", "share", "expected"),
        [
            (
                1988.0135082699,
                20000.0,
                0.0994006754,
                "$1,988.01/$20,000.00 · 9.9% used · vs-linear ON_TRACK",
            ),
            (
                638.2451313514,
                250.0,
                2.5529805254,
                "$638.25/$250.00 · 255.3% used (over budget) · vs-linear ON_TRACK",
            ),
            (250.0, 250.0, 1.0, "$250.00/$250.00 · 100% used · vs-linear ON_TRACK"),
            (0.0042, 0.5, 0.0084, "$0.0042/$0.50 · 0.8% used · vs-linear ON_TRACK"),
            (0, 1000, 0.0, "$0.00/$1,000.00 · 0% used · vs-linear ON_TRACK"),
        ],
        ids=["below-limit", "over-limit", "at-limit", "sub-cent-spend", "no-spend"],
    )
    async def test_portfolio_renders_the_fraction_as_a_percentage(
        self, alert_mgmt, mock_client, current, threshold, share, expected
    ):
        """BACK-5439: percentUsed is a fraction (0.75 means 75%). Prod showed
        638.25 of 250 as "2.5529805254% used"."""
        entry = self._entry(currentValue=current, threshold=threshold, percentUsed=share)
        text = await self._render_portfolio(alert_mgmt, mock_client, [entry])
        line = next(ln for ln in text.splitlines() if "`a1`" in ln)
        assert line == f"- Monthly Budget (`a1`) · metric TOTAL_COST · {expected}"

    _OUTSIDE_EVERY_DEPARTMENT = "outside every department (not covered by this budget)"

    def _department_grouped_entry(self, **over):
        return self._grouped_entry(
            alertId="d1",
            name="Department Budget",
            groups=[
                {"groupValue": "Engineering", "currentValue": 300.0, "percentUsed": 0.6},
                {"groupValue": "Sales", "currentValue": 160.0, "percentUsed": 0.32},
            ],
            **over,
        )

    @pytest.mark.asyncio
    async def test_portfolio_department_grouped_entry_prints_the_spend_outside_every_department(
        self, alert_mgmt, mock_client
    ):
        """BACK-5954: the platform reports the spend no department covers; it is
        printed once and never added to the summed spend or percent."""
        entry = self._department_grouped_entry(spendNotInAnyDepartment=1250.0)
        text = await self._render_portfolio(alert_mgmt, mock_client, [entry])
        line = next(ln for ln in text.splitlines() if "`d1`" in ln)
        assert line.count(self._OUTSIDE_EVERY_DEPARTMENT) == 1
        assert f"$1,250.00 {self._OUTSIDE_EVERY_DEPARTMENT}" in line
        assert "$460.00/$500.00 summed across groups" in line
        assert "92% used summed across groups" in line

    @pytest.mark.asyncio
    async def test_portfolio_spend_outside_departments_prints_two_decimals(
        self, alert_mgmt, mock_client
    ):
        entry = self._department_grouped_entry(spendNotInAnyDepartment=12.3456)
        text = await self._render_portfolio(alert_mgmt, mock_client, [entry])
        assert f"12.35 {self._OUTSIDE_EVERY_DEPARTMENT}" in text

    @pytest.mark.asyncio
    async def test_portfolio_zero_spend_outside_departments_is_printed(
        self, alert_mgmt, mock_client
    ):
        """A measured zero is a figure; only a null means not measured."""
        entry = self._department_grouped_entry(spendNotInAnyDepartment=0)
        text = await self._render_portfolio(alert_mgmt, mock_client, [entry])
        assert f"0 {self._OUTSIDE_EVERY_DEPARTMENT}" in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("missing", [{"spendNotInAnyDepartment": None}, {}])
    async def test_portfolio_without_a_spend_outside_departments_figure_prints_no_such_part(
        self, alert_mgmt, mock_client, missing
    ):
        entry = self._department_grouped_entry(**missing)
        text = await self._render_portfolio(alert_mgmt, mock_client, [entry])
        assert "outside every department" not in text
        assert "None" not in text

    @pytest.mark.asyncio
    async def test_portfolio_ungrouped_entry_is_unchanged_by_the_department_gap(
        self, alert_mgmt, mock_client
    ):
        entry = self._entry(groupCount=None, worstPercentUsed=None, groupsOverLimit=None)
        text = await self._render_portfolio(alert_mgmt, mock_client, [entry])
        line = next(ln for ln in text.splitlines() if "`a1`" in ln)
        assert line == (
            "- Monthly Budget (`a1`) · metric TOTAL_COST · $250.00/$1,000.00 · 25% used"
            " · vs-linear ON_TRACK"
        )

    @pytest.mark.asyncio
    async def test_portfolio_grouped_totals_print_two_decimals(self, alert_mgmt, mock_client):
        entry = self._grouped_entry(currentValue=460.123456, threshold=500.0)
        text = await self._render_portfolio(alert_mgmt, mock_client, [entry])
        assert "$460.12/$500.00 summed across groups" in text

    @pytest.mark.asyncio
    async def test_portfolio_empty_state(self, alert_mgmt, mock_client):
        mock_client.get_budget_portfolio = AsyncMock(return_value={"_embedded": {}})
        mock_client._extract_embedded_data = MagicMock(return_value=[])
        mock_client._extract_pagination_info = MagicMock(return_value={})
        result = await alert_mgmt._handle_get_budget_portfolio(mock_client, {})
        text = _text(result)
        assert "no budget alerts" in text.lower()
        assert "the team your credentials resolve to" in text
        assert "tenant" not in text.lower()

    @pytest.mark.asyncio
    async def test_portfolio_forwards_pagination_and_filters(self, alert_mgmt, mock_client):
        mock_client.get_budget_portfolio = AsyncMock(return_value={"_embedded": {}})
        mock_client._extract_embedded_data = MagicMock(return_value=[])
        mock_client._extract_pagination_info = MagicMock(return_value={})
        await alert_mgmt._handle_get_budget_portfolio(
            mock_client, {"page": 2, "size": 5, "include_trend": True, "now": "2026-07-01T00:00:00Z"}
        )
        kwargs = mock_client.get_budget_portfolio.call_args.kwargs
        assert kwargs["page"] == 2
        assert kwargs["size"] == 5
        assert kwargs["includeTrend"] is True
        assert kwargs["now"] == "2026-07-01T00:00:00Z"

    @pytest.mark.asyncio
    async def test_portfolio_degrades_entry_without_numeric_fields(self, alert_mgmt, mock_client):
        """An entry missing numeric currentValue/threshold renders 'state
        unavailable', never zeros or a Python None (BACK-2354 precedent)."""
        entry = self._entry(currentValue=None, threshold=None, percentUsed=None)
        mock_client.get_budget_portfolio = AsyncMock(return_value={"_embedded": {}})
        mock_client._extract_embedded_data = MagicMock(return_value=[entry])
        mock_client._extract_pagination_info = MagicMock(return_value={})
        result = await alert_mgmt._handle_get_budget_portfolio(mock_client, {})
        text = _text(result)
        assert "state unavailable" in text.lower()
        assert "None" not in text

    @pytest.mark.asyncio
    async def test_portfolio_routed_via_handle_action(self, alert_mgmt, mock_client):
        mock_client.get_budget_portfolio = AsyncMock(return_value={"_embedded": {}})
        mock_client._extract_embedded_data = MagicMock(return_value=[])
        mock_client._extract_pagination_info = MagicMock(return_value={})
        result = await alert_mgmt.handle_action("get_budget_portfolio", {})
        assert isinstance(result[0], TextContent)

    @pytest.mark.asyncio
    async def test_portfolio_in_supported_actions(self, alert_mgmt):
        actions = await alert_mgmt._get_supported_actions()
        assert "get_budget_portfolio" in actions


# ---------------------------------------------------------------------------
# BACK-2374 Part E: get_budget_progress (single per-anomaly OR bulk read)
# ---------------------------------------------------------------------------

class TestHandleGetBudgetProgress:
    """Tests for _handle_get_budget_progress (single + bulk paths)."""

    @staticmethod
    def _progress_bulk(**over):
        """Real bulk/portfolio item shape: hashed id under alertId."""
        base = {
            "alertId": "a1",
            "metricType": "TOTAL_COST",
            "threshold": 1000,
            "currentValue": 400,
            "remaining": 600,
            "percentUsed": 0.4,
            "aheadBehindVsLinear": {"status": "ON_TRACK"},
        }
        base.update(over)
        return base

    @staticmethod
    def _progress(**over):
        base = {
            "anomalyId": "a1",
            "metricType": "TOTAL_COST",
            "threshold": 1000,
            "currentValue": 400,
            "remaining": 600,
            "percentUsed": 0.4,
            "window": {"start": "2026-07-01", "now": "2026-07-10", "endExpected": "2026-07-31"},
            "aheadBehindVsLinear": {"expectedByNow": 300, "delta": 100, "status": "AHEAD"},
        }
        base.update(over)
        return base

    @pytest.mark.asyncio
    async def test_single_success_uses_per_anomaly_endpoint(self, alert_mgmt, mock_client):
        mock_client.get_anomaly_budget_progress = AsyncMock(return_value=self._progress())
        result = await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_id": "a1"})
        text = _text(result)
        assert "a1" in text
        assert "TOTAL_COST" in text
        assert "AHEAD" in text
        mock_client.get_anomaly_budget_progress.assert_awaited_once()
        assert mock_client.get_anomaly_budget_progress.call_args[0][0] == "a1"

    @pytest.mark.asyncio
    async def test_single_labels_with_requested_hashed_id(self, alert_mgmt, mock_client):
        """The per-anomaly payload carries the numeric internal anomalyId
        (live dev evidence: 178302 for hashed id 5jgQQ7); the rendered entry
        must be identifiable by the id the caller passed."""
        mock_client.get_anomaly_budget_progress = AsyncMock(
            return_value=self._progress(anomalyId=178302)
        )
        result = await alert_mgmt._handle_get_budget_progress(
            mock_client, {"anomaly_id": "5jgQQ7"}
        )
        text = _text(result)
        assert "5jgQQ7" in text

    @pytest.mark.asyncio
    async def test_bulk_entries_render_hashed_alert_id(self, alert_mgmt, mock_client):
        """Bulk items carry the hashed id under alertId (not anomalyId) —
        the renderer must not print None (live dev evidence)."""
        mock_client.get_budget_progress_bulk = AsyncMock(
            return_value={"items": [self._progress_bulk(alertId="5jgQQ7")]}
        )
        result = await alert_mgmt._handle_get_budget_progress(
            mock_client, {"anomaly_ids": ["5jgQQ7"]}
        )
        text = _text(result)
        assert "5jgQQ7" in text
        assert "None" not in text

    @staticmethod
    def _grouped_progress(**over):
        """GroupedBudgetProgressResource: per-group results, no summed currentValue."""
        base = {
            "anomalyId": 178302,
            "metricType": "TOTAL_COST",
            "threshold": 500.0,
            "groups": [{"groupValue": "Engineering", "currentValue": 300.0, "percentUsed": 0.6}],
        }
        base.update(over)
        return base

    @pytest.mark.asyncio
    async def test_single_grouped_progress_line_prints_the_spend_outside_every_department(
        self, alert_mgmt, mock_client
    ):
        """BACK-5954: the single read of a budget grouped by department carries
        spendNotInAnyDepartment; the compact line names it, not only the raw payload."""
        mock_client.get_anomaly_budget_progress = AsyncMock(
            return_value=self._grouped_progress(spendNotInAnyDepartment=1250.0)
        )
        text = _text(
            await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_id": "5jgQQ7"})
        )
        line = next(ln for ln in text.splitlines() if ln.startswith("- "))
        assert line.endswith("· $1,250.00 outside every department (not covered by this budget)")

    @pytest.mark.asyncio
    async def test_single_grouped_progress_without_the_figure_reads_its_groups(
        self, alert_mgmt, mock_client
    ):
        mock_client.get_anomaly_budget_progress = AsyncMock(
            return_value=self._grouped_progress(spendNotInAnyDepartment=None)
        )
        text = _text(
            await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_id": "5jgQQ7"})
        )
        line = next(ln for ln in text.splitlines() if ln.startswith("- "))
        assert line == (
            "- `178302` · metric TOTAL_COST · $300.00/$500.00 summed across groups"
            " · highest group 60% used (the figure the per-group alert uses)"
            " · 0 of 1 checked groups at or over the threshold"
        )

    @pytest.mark.asyncio
    async def test_single_forwards_filters(self, alert_mgmt, mock_client):
        mock_client.get_anomaly_budget_progress = AsyncMock(return_value=self._progress())
        await alert_mgmt._handle_get_budget_progress(
            mock_client, {"anomaly_id": "a1", "include_trend": True, "now": "2026-07-10T00:00:00Z"}
        )
        kwargs = mock_client.get_anomaly_budget_progress.call_args.kwargs
        assert kwargs["includeTrend"] is True
        assert kwargs["now"] == "2026-07-10T00:00:00Z"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "refusal",
        [
            ReveniumAPIError(
                "HTTP 400: Failed to decode hashed id", status_code=400,
                response_data={"error_data": {"details": {"Decoding error": "Failed to decode hashed Id: [zZzBogus9]"}}},
            ),
            ReveniumAPIError("boom", status_code=403),
        ],
        ids=["undecodable id 400", "deleted id 403"],
    )
    async def test_single_undecodable_400_and_403_translate_to_not_found(self, alert_mgmt, mock_client, refusal):
        """Live dev evidence: bogus ids 400 (the id does not decode), deleted ids 403."""
        mock_client.get_anomaly_budget_progress = AsyncMock(side_effect=refusal)
        with pytest.raises(ToolError) as exc_info:
            await alert_mgmt._handle_get_budget_progress(
                mock_client, {"anomaly_id": "zZzBogus9"}
            )
        assert exc_info.value.message == "Alert not found for id: 'zZzBogus9'"

    async def test_single_404_translates_to_not_found(self, alert_mgmt, mock_client):
        from src.revenium_mcp_server.client import ReveniumAPIError
        mock_client.get_anomaly_budget_progress = AsyncMock(
            side_effect=ReveniumAPIError("not found", status_code=404)
        )
        with pytest.raises(ToolError) as exc:
            await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_id": "missing"})
        assert "missing" in str(exc.value.message)

    @pytest.mark.asyncio
    async def test_single_uncoded_422_names_what_the_platform_answers_422_for(self, alert_mgmt, mock_client):
        mock_client.get_anomaly_budget_progress = AsyncMock(
            side_effect=ReveniumAPIError(
                "HTTP 422: Unprocessable",
                status_code=422,
                platform_text="Invalid ISO-8601 timestamp format for 'now' parameter: yesterday",
            )
        )
        with pytest.raises(ToolError) as exc:
            await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_id": "a1", "now": "yesterday"})
        assert exc.value.message == (
            "The platform could not calculate the budget progress of 'a1' (Invalid ISO-8601 timestamp "
            "format for 'now' parameter: yesterday). It answers 422 for a now that is not an ISO-8601 "
            "timestamp, and for a budget whose settings it cannot calculate."
        )
        assert exc.value.suggestions == [
            "Send now as an ISO-8601 timestamp with an offset, such as 2026-07-10T00:00:00Z, or omit it",
            "Use get(anomaly_id=...) to review the budget's filters, grouping and period",
        ]

    @pytest.mark.asyncio
    async def test_single_5xx_propagates(self, alert_mgmt, mock_client):
        from src.revenium_mcp_server.client import ReveniumAPIError
        mock_client.get_anomaly_budget_progress = AsyncMock(
            side_effect=ReveniumAPIError("boom", status_code=500)
        )
        with pytest.raises(ReveniumAPIError):
            await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_id": "a1"})

    @pytest.mark.asyncio
    async def test_single_via_handle_action_alert_id_alias(self, alert_mgmt, mock_client):
        """alert_id is mapped to anomaly_id by handle_action, so the single
        per-anomaly path is reachable via the alias."""
        mock_client.get_anomaly_budget_progress = AsyncMock(return_value=self._progress(anomalyId=178302))
        result = await alert_mgmt.handle_action("get_budget_progress", {"alert_id": "a9"})
        text = _text(result)
        assert "a9" in text
        assert mock_client.get_anomaly_budget_progress.call_args[0][0] == "a9"

    @pytest.mark.asyncio
    async def test_single_shows_the_same_percentage_as_the_portfolio_row(
        self, alert_mgmt, mock_client
    ):
        """BACK-5439: both reads render the same budget-progress fraction."""
        figures = {"currentValue": 638.2451313514, "threshold": 250.0, "percentUsed": 2.5529805254}
        mock_client.get_anomaly_budget_progress = AsyncMock(
            return_value=self._progress(anomalyId=178302, **figures)
        )
        single = _text(
            await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_id": "a1"})
        )
        mock_client.get_budget_portfolio = AsyncMock(return_value={"_embedded": {}})
        mock_client._extract_embedded_data = MagicMock(
            return_value=[self._progress_bulk(name="Daily", **figures)]
        )
        mock_client._extract_pagination_info = MagicMock(return_value={})
        portfolio = _text(await alert_mgmt._handle_get_budget_portfolio(mock_client, {}))
        usage = "$638.25/$250.00 · 255.3% used (over budget)"
        assert usage in single
        assert usage in portfolio

    @pytest.mark.asyncio
    async def test_bulk_forwards_ids_and_renders_each(self, alert_mgmt, mock_client):
        mock_client.get_budget_progress_bulk = AsyncMock(return_value={
            "items": [self._progress_bulk(alertId="a1"), self._progress_bulk(alertId="a2")]
        })
        result = await alert_mgmt._handle_get_budget_progress(
            mock_client, {"anomaly_ids": ["a1", "a2"]}
        )
        text = _text(result)
        assert "a1" in text
        assert "a2" in text
        assert mock_client.get_budget_progress_bulk.call_args[0][0] == ["a1", "a2"]

    @pytest.mark.asyncio
    async def test_bulk_grouped_item_has_no_per_group_summary_to_render(
        self, alert_mgmt, mock_client
    ):
        """BACK-3944: bulk items carry groups but not groupCount,
        worstPercentUsed, groupsOverLimit or risk (preview contract and live
        dev, 2026-10-07), so a grouped bulk item keeps the plain line."""
        item = self._progress_bulk(
            groups=[{"groupValue": "gpt-4", "currentValue": 300.0, "percentUsed": 0.3}]
        )
        mock_client.get_budget_progress_bulk = AsyncMock(return_value={"items": [item]})
        result = await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_ids": ["a1"]})
        text = _text(result)
        assert "$400.00/$1,000.00 · 40% used" in text
        assert "summed across groups" not in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("group_shares", "over"),
        [([0.6, 0.6], False), ([1.1, 0.1], True)],
        ids=["summed-over-no-group-over", "one-group-over"],
    )
    async def test_bulk_grouped_item_is_over_budget_only_when_a_group_is(
        self, alert_mgmt, mock_client, group_shares, over
    ):
        """BACK-5439: the threshold applies per group, so a summed share above 1
        with every group under its limit is not over budget."""
        item = self._progress_bulk(
            threshold=500.0,
            currentValue=600.0,
            percentUsed=1.2,
            groups=[
                {"groupValue": f"g{i}", "currentValue": share * 500, "percentUsed": share}
                for i, share in enumerate(group_shares)
            ],
        )
        mock_client.get_budget_progress_bulk = AsyncMock(return_value={"items": [item]})
        text = _text(
            await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_ids": ["a1"]})
        )
        assert "120% used" in text
        assert ("over budget" in text) is over

    @staticmethod
    def _department_grouped_bulk_item(**over):
        """BudgetProgressItemSuccess for a grouped alert (hypercurrent origin/develop,
        AIAnomalyProgressController): summed currentValue, groups, no groupCount."""
        base = {
            "ok": True,
            "alertId": "jR2kmLs",
            "metricType": "TOTAL_COST",
            "cumulativePeriod": "MONTHLY",
            "threshold": 1000.0,
            "currentValue": 460.0,
            "remaining": 540.0,
            "percentUsed": 0.46,
            "window": {"start": "2026-11-01", "now": "2026-11-17", "endExpected": "2026-11-30"},
            "aheadBehindVsLinear": {"expectedByNow": 500.0, "delta": -40.0, "status": "ON_TRACK"},
            "groups": [
                {
                    "groupValue": "dep_eng",
                    "groupDisplayName": "Engineering",
                    "currentValue": 300.0,
                    "remaining": 700.0,
                    "percentUsed": 0.3,
                },
                {
                    "groupValue": "dep_sales",
                    "groupDisplayName": "Sales",
                    "currentValue": 160.0,
                    "remaining": 840.0,
                    "percentUsed": 0.16,
                },
            ],
            "spendNotInAnyDepartment": 1250.0,
        }
        base.update(over)
        return base

    @pytest.mark.asyncio
    async def test_bulk_department_grouped_item_prints_the_spend_outside_every_department(
        self, alert_mgmt, mock_client
    ):
        """BACK-5954: the bulk read prints only the compact lines, so the figure has to be on them."""
        mock_client.get_budget_progress_bulk = AsyncMock(
            return_value={"items": [self._department_grouped_bulk_item()]}
        )
        text = _text(
            await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_ids": ["jR2kmLs"]})
        )
        line = next(ln for ln in text.splitlines() if "`jR2kmLs`" in ln)
        assert line == (
            "- `jR2kmLs` · metric TOTAL_COST · $460.00/$1,000.00 · 46% used"
            " · $1,250.00 outside every department (not covered by this budget)"
            " · vs-linear ON_TRACK"
        )

    @pytest.mark.asyncio
    async def test_bulk_department_grouped_item_without_the_figure_keeps_its_line(
        self, alert_mgmt, mock_client
    ):
        mock_client.get_budget_progress_bulk = AsyncMock(
            return_value={"items": [self._department_grouped_bulk_item(spendNotInAnyDepartment=None)]}
        )
        text = _text(
            await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_ids": ["jR2kmLs"]})
        )
        line = next(ln for ln in text.splitlines() if "`jR2kmLs`" in ln)
        assert line == "- `jR2kmLs` · metric TOTAL_COST · $460.00/$1,000.00 · 46% used · vs-linear ON_TRACK"

    @pytest.mark.asyncio
    async def test_bulk_degrades_entry_without_numeric_fields(self, alert_mgmt, mock_client):
        good = self._progress(anomalyId="a1")
        bad = self._progress(anomalyId="a2", currentValue=None, threshold=None, percentUsed=None)
        mock_client.get_budget_progress_bulk = AsyncMock(return_value={"items": [good, bad]})
        result = await alert_mgmt._handle_get_budget_progress(
            mock_client, {"anomaly_ids": ["a1", "a2"]}
        )
        text = _text(result)
        assert "a1" in text
        assert "a2" in text
        assert "state unavailable" in text.lower()
        assert "None" not in text

    @pytest.mark.asyncio
    async def test_requires_exactly_one_of_id_or_ids(self, alert_mgmt, mock_client):
        """Neither anomaly_id nor anomaly_ids -> structured validation error."""
        with pytest.raises(ToolError):
            await alert_mgmt._handle_get_budget_progress(mock_client, {})

    @pytest.mark.asyncio
    async def test_rejects_both_id_and_ids(self, alert_mgmt, mock_client):
        """Both anomaly_id and anomaly_ids -> structured validation error
        (exactly one is required)."""
        with pytest.raises(ToolError):
            await alert_mgmt._handle_get_budget_progress(
                mock_client, {"anomaly_id": "a1", "anomaly_ids": ["a2"]}
            )

    @pytest.mark.asyncio
    async def test_rejects_empty_ids_list(self, alert_mgmt, mock_client):
        """anomaly_ids=[] selects nothing -> structured validation error;
        the bulk endpoint must not be called with an empty ids param."""
        with pytest.raises(ToolError):
            await alert_mgmt._handle_get_budget_progress(mock_client, {"anomaly_ids": []})
        mock_client.get_budget_progress_bulk.assert_not_called()

    @pytest.mark.asyncio
    async def test_progress_in_supported_actions(self, alert_mgmt):
        actions = await alert_mgmt._get_supported_actions()
        assert "get_budget_progress" in actions


VALIDATE_EXAMPLE = {
    "name": "Validation Test",
    "metricType": "TOTAL_COST",
    "threshold": 100,
    "alertType": "THRESHOLD",
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("alert_owner_email")
class TestValidateChecksWhatCreateChecks:
    """validate answers what create would answer, without creating anything."""

    @staticmethod
    def _tools(platform):
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=platform)
        return tools

    async def test_validate_answers_valid_for_the_tools_own_example(self):
        platform = FakeAnomalyPlatform([])
        flagged, text = await answer(
            self._tools(platform).handle_action("validate", {"anomaly_data": dict(VALIDATE_EXAMPLE)})
        )

        assert flagged is False
        assert '"valid": true' in text
        assert "test_ucm_integration" not in text
        assert platform.created_bodies == []

    async def test_validate_refuses_a_blocked_operator_with_the_reason_create_gives(self):
        platform = FakeAnomalyPlatform([])
        tools = self._tools(platform)
        alert = {**VALIDATE_EXAMPLE, "operatorType": "EQUAL_TO"}

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))

        assert rejected_operator_message("EQUAL_TO") in validated[1]
        assert rejected_operator_message("EQUAL_TO") in created[1]
        assert validated[0] == created[0]
        assert '"valid": true' not in validated[1]
        assert platform.created_bodies == []

    async def test_validate_refuses_detection_rules_create_cannot_convert(self):
        platform = FakeAnomalyPlatform([])
        tools = self._tools(platform)
        rule = {"rule_type": "THRESHOLD", "metric": "total_cost", "operator": "contains",
                "value": "openai", "time_window": "15m"}
        alert = {"name": "Validation Test", "detection_rules": [rule]}

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))

        for answered in (validated[1], created[1]):
            assert "Invalid operator" in answered
            assert "field: operator" in answered
            assert "Failed to convert to API format" not in answered
        assert validated[0] == created[0]
        assert '"valid": true' not in validated[1]
        assert platform.created_bodies == []

    async def test_validate_refuses_detection_rules_that_convert_to_a_short_period(self):
        platform = FakeAnomalyPlatform([])
        tools = self._tools(platform)
        rule = {"rule_type": "THRESHOLD", "metric": "total_cost", "operator": ">", "value": 100,
                "time_window": "5m"}
        alert = {"name": "Validation Test", "detection_rules": [rule]}

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))

        assert validated == created
        assert validated[0] is True
        assert "FIFTEEN_MINUTES" in validated[1]
        assert platform.created_bodies == []

    async def test_validate_and_create_accept_a_detection_rule_with_no_window_at_fifteen_minutes(self):
        platform = FakeAnomalyPlatform([])
        tools = self._tools(platform)
        rule = {"rule_type": "THRESHOLD", "metric": "total_cost", "operator": ">", "value": 100}
        alert = {"name": "Validation Test", "detection_rules": [rule]}

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        await tools.handle_action("create", {"anomaly_data": dict(alert)})

        assert validated[0] is False
        assert '"periodDuration": "FIFTEEN_MINUTES"' in validated[1]
        assert platform.created_bodies[-1]["periodDuration"] == "FIFTEEN_MINUTES"

    async def test_validate_refuses_a_period_create_refuses(self):
        platform = FakeAnomalyPlatform([])
        tools = self._tools(platform)
        alert = {**VALIDATE_EXAMPLE, "periodDuration": "FIVE_MINUTES"}

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))

        assert validated == created
        assert validated[0] is True
        assert platform.created_bodies == []

    async def test_validate_without_an_alert_carries_the_error_flag(self):
        tools = self._tools(FakeAnomalyPlatform([]))

        with pytest.raises(ToolError) as refusal:
            await tools.handle_action("validate", {})

        assert refusal.value.field == "anomaly_data"


class TestPrepareCreateRefusesEveryShortPeriod:
    """prepare_create applies the short-period rule to every input shape it accepts."""

    def test_a_direct_format_body_with_a_five_minute_period_is_refused(self):
        alert = {**VALIDATE_EXAMPLE, "operatorType": "GREATER_THAN", "periodDuration": "FIVE_MINUTES"}

        with pytest.raises(ToolError) as refusal:
            AnomalyManager().prepare_create(alert, "team")

        assert refusal.value.field == "periodDuration"

    def test_a_budget_body_with_a_five_minute_period_is_refused_too(self):
        alert = {
            **VALIDATE_EXAMPLE,
            "alertType": "CUMULATIVE_USAGE",
            "operatorType": "GREATER_THAN",
            "periodDuration": "FIVE_MINUTES",
        }

        with pytest.raises(ToolError) as refusal:
            AnomalyManager().prepare_create(alert, "team")

        assert refusal.value.field == "periodDuration"


@pytest.mark.parametrize(
    "notification_fields, expected_slack",
    [
        ({"slackConfigurations": ["slack_1"]}, ["slack_1"]),
        ({"slack_configurations": ["slack_1"]}, ["slack_1"]),
        ({"slackConfigId": "slack_1"}, ["slack_1"]),
    ],
    ids=["slackConfigurations", "slack_configurations", "slackConfigId"],
)
def test_detection_rules_create_sends_the_recipients_and_slack_it_was_given(
    notification_fields, expected_slack
):
    """BACK-4799: a detection_rules create keeps the recipients and Slack channel it names."""
    alert = {
        "name": "alert-create-recipients-and-text-rules",
        "detection_rules": [
            {"rule_type": "THRESHOLD", "metric": "total_cost", "operator": ">",
             "value": 5, "time_window": "15m"}
        ],
        "notificationAddresses": ["a@b.test"],
        **notification_fields,
    }

    api_data = AnomalyManager().prepare_create(alert, "team")

    assert api_data["notificationAddresses"] == ["a@b.test"]
    assert api_data["slackConfigurations"] == expected_slack


ALERT_TOOL_SOURCES = (
    "src/revenium_mcp_server/tools_decomposed/alert_management.py",
    "src/revenium_mcp_server/alerts/anomaly_manager.py",
)
# Calls the alert tool's text may name that are not its own actions: other MCP tools.
OTHER_TOOL_CALLS = frozenset({"manage_slack", "get_slack"})
ACTION_CALL = re.compile(r"\b([a-z][a-z_]*)\(")


class _RefusingPlatform(FakeAnomalyPlatform):
    async def create_anomaly(self, body):
        raise ReveniumAPIError("platform said no", status_code=500)


@pytest.mark.asyncio
class TestBudgetAlertErrorNamesRealActions:
    async def test_a_failed_budget_alert_suggests_only_listed_actions_and_arguments(self):
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=_RefusingPlatform([]))

        _, text = await answer(
            tools.handle_action(
                "create_cumulative_usage_alert",
                {"name": "Budget", "threshold": 1000, "period": "monthly", "email": "ops@example.com"},
            )
        )

        assert "platform said no" in text
        supported = set(await tools._get_supported_actions())
        assert set(ACTION_CALL.findall(text)) <= supported
        assert "alert_data" not in text


@pytest.mark.asyncio
class TestNoPublishedStringNamesAMissingAction:
    async def test_no_published_string_names_an_action_the_tool_lacks(self):
        supported = set(await AlertManagement()._get_supported_actions())
        named = set()
        for path in ALERT_TOOL_SOURCES:
            with open(path, encoding="utf-8") as source:
                tree = ast.parse(source.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    named.update(ACTION_CALL.findall(node.value))

        assert named - OTHER_TOOL_CALLS - supported == set()


@pytest.mark.asyncio
@pytest.mark.usefixtures("alert_owner_email")
class TestBudgetAlertsKeepTheFifteenMinuteFloor:
    """The platform refuses a check period under 15 minutes on budget alerts too."""

    BUDGET = {
        "name": "Budget check",
        "metricType": "TOTAL_COST",
        "threshold": 1000,
        "alertType": "CUMULATIVE_USAGE",
        "periodDuration": "FIVE_MINUTES",
    }

    async def test_validate_and_create_refuse_a_five_minute_budget_alert_alike(self):
        platform = FakeAnomalyPlatform([])
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=platform)

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(self.BUDGET)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(self.BUDGET)}))

        assert validated == created
        assert validated[0] is True
        assert "DAILY, WEEKLY, MONTHLY, QUARTERLY" in validated[1]
        assert "FIFTEEN_MINUTES or longer" not in validated[1]
        assert platform.created_bodies == []

    async def test_a_create_that_skips_the_tool_assembly_is_refused_too(self):
        platform = FakeAnomalyPlatform([])
        tools = AlertManagement()

        with pytest.raises(ToolError) as refusal:
            await tools.anomaly_manager.create_anomaly(platform, dict(self.BUDGET))

        assert refusal.value.field == "periodDuration"
        assert platform.created_bodies == []

    @pytest.mark.parametrize("period", ["FIFTEEN_MINUTES", "THIRTY_MINUTES", "ONE_HOUR"])
    async def test_validate_and_create_refuse_a_budget_period_shorter_than_a_day_alike(self, period):
        platform = FakeAnomalyPlatform([])
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=platform)
        alert = {**self.BUDGET, "periodDuration": period}

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))

        assert validated == created
        assert validated[0] is True
        assert "DAILY, WEEKLY, MONTHLY, QUARTERLY" in validated[1]
        assert platform.created_bodies == []

    async def test_a_daily_budget_alert_is_valid(self):
        platform = FakeAnomalyPlatform([])
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=platform)
        alert = {**self.BUDGET, "periodDuration": "DAILY"}

        flagged, text = await answer(tools.handle_action("validate", {"anomaly_data": alert}))

        assert flagged is False
        assert '"valid": true' in text


@pytest.mark.asyncio
@pytest.mark.usefixtures("alert_owner_email")
class TestTwentyFourHoursIsNotAPeriod:
    """The platform has no TWENTY_FOUR_HOURS tracking period; a day is DAILY."""

    async def test_validate_and_create_refuse_twenty_four_hours_alike(self):
        platform = FakeAnomalyPlatform([])
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=platform)
        alert = {**VALIDATE_EXAMPLE, "periodDuration": "TWENTY_FOUR_HOURS"}

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))

        assert validated == created
        assert validated[0] is True
        assert "DAILY" in validated[1]
        assert '"valid": true' not in validated[1]
        assert platform.created_bodies == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("alert_owner_email")
class TestValidateRefusesPeriodsThePlatformHasNot:
    """validate and create agree with the platform on every converted or sent period."""

    @staticmethod
    def _tools(platform):
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=platform)
        return tools

    @staticmethod
    def _rule_alert(time_window):
        rule = {"rule_type": "THRESHOLD", "metric": "total_cost", "operator": ">",
                "value": 100, "time_window": time_window}
        return {"name": "Validation Test", "detection_rules": [rule]}

    async def test_a_one_day_time_window_becomes_daily(self):
        platform = FakeAnomalyPlatform([])
        tools = self._tools(platform)

        validated = await answer(
            tools.handle_action("validate", {"anomaly_data": self._rule_alert("1d")})
        )
        await tools.handle_action("create", {"anomaly_data": self._rule_alert("1d")})

        assert validated[0] is False
        assert '"periodDuration": "DAILY"' in validated[1]
        assert platform.created_bodies[-1]["periodDuration"] == "DAILY"

    @pytest.mark.parametrize("time_window", ["2h", "4h", "8h"])
    async def test_a_time_window_with_no_platform_period_is_refused_by_validate_and_create(
        self, time_window
    ):
        platform = FakeAnomalyPlatform([])
        tools = self._tools(platform)

        validated = await answer(
            tools.handle_action("validate", {"anomaly_data": self._rule_alert(time_window)})
        )
        created = await answer(
            tools.handle_action("create", {"anomaly_data": self._rule_alert(time_window)})
        )

        assert validated == created
        assert validated[0] is True
        assert '"valid": true' not in validated[1]
        assert "15m" in validated[1] and "1d" in validated[1]
        assert platform.created_bodies == []

    async def test_a_provider_threshold_alert_under_a_day_is_refused_by_validate_and_create(self):
        platform = FakeAnomalyPlatform([])
        tools = self._tools(platform)
        alert = {**VALIDATE_EXAMPLE, "dataSource": "PROVIDER", "periodDuration": "FIFTEEN_MINUTES"}

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))

        assert validated == created
        assert validated[0] is True
        assert "DAILY, WEEKLY, MONTHLY" in validated[1]
        assert platform.created_bodies == []

    async def test_a_provider_threshold_alert_at_daily_is_valid(self):
        platform = FakeAnomalyPlatform([])
        alert = {**VALIDATE_EXAMPLE, "dataSource": "PROVIDER", "periodDuration": "DAILY"}

        validated = await answer(
            self._tools(platform).handle_action("validate", {"anomaly_data": dict(alert)})
        )

        assert validated[0] is False
        assert '"valid": true' in validated[1]

    @pytest.mark.parametrize("period", ["daily", "ONE_DAY", "TWO_HOURS"])
    async def test_a_period_the_platform_has_no_name_for_is_refused_by_validate_and_create(
        self, period
    ):
        platform = FakeAnomalyPlatform([])
        tools = self._tools(platform)
        alert = {**VALIDATE_EXAMPLE, "periodDuration": period}

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))

        assert validated == created
        assert validated[0] is True
        assert platform.created_bodies == []


class TestAPeriodRefusalSuggestsOnlyPeriodsCreateAccepts:
    def test_every_period_the_five_minute_refusal_names_is_one_create_accepts(self):
        alert = {**VALIDATE_EXAMPLE, "operatorType": "GREATER_THAN", "periodDuration": "FIVE_MINUTES"}
        with pytest.raises(ToolError) as refusal:
            AnomalyManager().prepare_create(alert, "team")
        suggested = re.findall(r"\b[A-Z]+(?:_[A-Z]+)+\b|\b(?:DAILY|WEEKLY|MONTHLY|QUARTERLY)\b",
                               " ".join(refusal.value.suggestions or []))

        assert suggested
        for period in set(suggested) - {"FIVE_MINUTES"}:
            AnomalyManager().prepare_create({**alert, "periodDuration": period}, "team")


@pytest.mark.asyncio
async def test_the_period_help_names_the_provider_periods_and_no_period_create_refuses():
    schema = await AlertManagement()._get_input_schema()
    help_text = schema["properties"]["periodDuration"]["description"]

    assert "dataSource PROVIDER takes DAILY, WEEKLY, MONTHLY only" in help_text
    listed = re.search(r"\(([A-Z_, ]+)\)", help_text).group(1).split(", ")
    assert "THIRTY_DAYS" in listed
    for period in listed:
        AnomalyManager().prepare_create(
            {**VALIDATE_EXAMPLE, "operatorType": "GREATER_THAN", "periodDuration": period}, "team"
        )


PROVIDER_TYPE_RULE = "a provider-sourced alert takes THRESHOLD or CUMULATIVE_USAGE only"


@pytest.mark.asyncio
@pytest.mark.usefixtures("alert_owner_email")
class TestValidateAgreesWithCreateOnTheDataSource:
    """validate refuses the data source create refuses, before anything reaches the platform."""

    @staticmethod
    def _tools(platform):
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=platform)
        return tools

    @pytest.mark.parametrize("period", ["DAILY", "WEEKLY", "MONTHLY", "FIFTEEN_MINUTES"])
    async def test_a_provider_relative_change_alert_is_refused_by_validate_and_create(self, period):
        platform = FakeAnomalyPlatform([])
        tools = self._tools(platform)
        alert = {
            **VALIDATE_EXAMPLE,
            "alertType": "RELATIVE_CHANGE",
            "dataSource": "PROVIDER",
            "periodDuration": period,
        }

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))

        assert validated == created
        assert validated[0] is True
        assert PROVIDER_TYPE_RULE in validated[1]
        assert "DAILY, WEEKLY, MONTHLY" not in validated[1]
        assert '"valid": true' not in validated[1]
        assert platform.created_bodies == []

    @pytest.mark.parametrize("data_source", ["provider", "sdk", "Provider", "API"])
    async def test_a_data_source_other_than_sdk_or_provider_is_refused_by_validate_and_create(
        self, data_source
    ):
        platform = FakeAnomalyPlatform([])
        tools = self._tools(platform)
        alert = {**VALIDATE_EXAMPLE, "dataSource": data_source, "periodDuration": "DAILY"}

        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))

        assert validated == created
        assert validated[0] is True
        assert "SDK" in validated[1] and "PROVIDER" in validated[1]
        assert '"valid": true' not in validated[1]
        assert platform.created_bodies == []

    @pytest.mark.parametrize("data_source", ["SDK", "PROVIDER"])
    async def test_an_exact_data_source_is_valid(self, data_source):
        platform = FakeAnomalyPlatform([])
        alert = {**VALIDATE_EXAMPLE, "dataSource": data_source, "periodDuration": "DAILY"}

        validated = await answer(
            self._tools(platform).handle_action("validate", {"anomaly_data": dict(alert)})
        )

        assert validated[0] is False
        assert '"valid": true' in validated[1]


class TestATimeWindowRefusalSuggestsOnlyWindowsTheRuleAccepts:
    @staticmethod
    def _rule(time_window):
        return {"rule_type": "THRESHOLD", "metric": "total_cost", "operator": ">",
                "value": 100, "time_window": time_window}

    def test_every_window_the_threshold_refusal_names_passes_the_rule_check(self):
        with pytest.raises(ToolError) as refusal:
            AnomalyManager().prepare_create(
                {"name": "Validation Test", "detection_rules": [self._rule("2h")]}, "team"
            )
        suggested = refusal.value.suggestions[0].split(": ", 1)[1].split(", ")

        assert suggested
        for window in suggested:
            InputValidator.validate_detection_rule(self._rule(window))


RELATIVE_CHANGE_ALERT = {
    "name": "Provider change",
    "metricType": "TOTAL_COST",
    "threshold": 20,
    "alertType": "RELATIVE_CHANGE",
    "operatorType": "INCREASES_BY",
    "dataSource": "PROVIDER",
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("alert_owner_email")
class TestPlatformPeriodRulesForDataSources:
    """The platform has no period for a relative-change alert on a provider source, and takes dataSource in upper case."""

    @staticmethod
    async def _validate_and_create(alert):
        platform = FakeAnomalyPlatform([])
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=platform)
        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))
        return validated, created, platform

    @pytest.mark.parametrize("period", [None, "DAILY", "WEEKLY", "MONTHLY"])
    async def test_a_provider_relative_change_alert_is_refused_with_the_platform_rule(self, period):
        alert = dict(RELATIVE_CHANGE_ALERT)
        if period:
            alert["periodDuration"] = period

        validated, created, platform = await self._validate_and_create(alert)

        assert validated == created
        assert validated[0] is True
        assert "RELATIVE_CHANGE" in validated[1] and "PROVIDER" in validated[1]
        assert '"valid": true' not in validated[1]
        assert platform.created_bodies == []

    async def test_a_relative_change_alert_without_a_provider_source_is_valid(self):
        alert = {key: value for key, value in RELATIVE_CHANGE_ALERT.items() if key != "dataSource"}

        flagged, text = (await self._validate_and_create(alert))[0]

        assert flagged is False
        assert '"valid": true' in text

    async def test_a_lower_case_data_source_is_refused_naming_the_upper_case_one(self):
        alert = {**VALIDATE_EXAMPLE, "operatorType": "GREATER_THAN", "dataSource": "provider",
                 "periodDuration": "DAILY"}

        validated, created, platform = await self._validate_and_create(alert)

        assert validated == created
        assert validated[0] is True
        assert "PROVIDER" in validated[1]
        assert platform.created_bodies == []

    async def test_a_threshold_window_refusal_suggests_only_windows_a_threshold_rule_takes(self):
        rule = {"rule_type": "THRESHOLD", "metric": "total_cost", "operator": ">", "value": 100,
                "time_window": "2h"}

        validated, created, _ = await self._validate_and_create(
            {"name": "Validation Test", "detection_rules": [rule]}
        )

        assert validated[0] == created[0]
        assert "time_window 2h" in validated[1]
        assert "1h" in validated[1]
        for calendar_name in ("daily", "weekly", "monthly", "quarterly"):
            assert calendar_name not in validated[1]


PROVIDER_THRESHOLD_ALERT = {
    **VALIDATE_EXAMPLE,
    "operatorType": "GREATER_THAN",
    "dataSource": "PROVIDER",
    "periodDuration": "DAILY",
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("alert_owner_email")
class TestValidateAgreesWithCreateOnTheProviderMetricAndFilters:
    """A provider alert takes only the platform's provider metrics and filter dimensions."""

    @staticmethod
    async def _validate_and_create(alert):
        platform = FakeAnomalyPlatform([])
        tools = AlertManagement()
        tools.get_client = AsyncMock(return_value=platform)
        validated = await answer(tools.handle_action("validate", {"anomaly_data": dict(alert)}))
        created = await answer(tools.handle_action("create", {"anomaly_data": dict(alert)}))
        return validated, created, platform

    @pytest.mark.parametrize(
        "alert_type, metric",
        [
            ("THRESHOLD", "ERROR_RATE"),
            ("THRESHOLD", "COST_PER_TRANSACTION"),
            ("THRESHOLD", "CACHED_TOKEN_COUNT"),
            ("CUMULATIVE_USAGE", "ERROR_RATE"),
        ],
    )
    async def test_a_provider_alert_on_a_metric_the_platform_refuses_is_refused_by_validate_and_create(
        self, alert_type, metric
    ):
        alert = {**PROVIDER_THRESHOLD_ALERT, "alertType": alert_type, "metricType": metric}

        validated, created, platform = await self._validate_and_create(alert)

        assert validated == created
        assert validated[0] is True
        assert f"metricType {metric} is not supported for provider alerts" in validated[1]
        assert '"valid": true' not in validated[1]
        assert platform.created_bodies == []

    @pytest.mark.parametrize("dimension", ["ORGANIZATION", "AGENT"])
    async def test_a_provider_alert_on_a_filter_dimension_the_platform_refuses_is_refused_by_validate_and_create(
        self, dimension
    ):
        alert = {
            **PROVIDER_THRESHOLD_ALERT,
            "filters": [{"dimension": dimension, "operator": "IS", "value": "x"}],
        }

        validated, created, platform = await self._validate_and_create(alert)

        assert validated == created
        assert validated[0] is True
        assert f"filter dimension {dimension} is not supported for provider alerts" in validated[1]
        assert "WORKSPACE, API_KEY, MODEL or PROVIDER" in validated[1]
        assert '"valid": true' not in validated[1]
        assert platform.created_bodies == []

    @pytest.mark.parametrize(
        "metric", ["TOTAL_COST", "TOKEN_COUNT", "INPUT_TOKEN_COUNT", "OUTPUT_TOKEN_COUNT"]
    )
    async def test_a_provider_alert_on_every_provider_metric_is_valid(self, metric):
        alert = {**PROVIDER_THRESHOLD_ALERT, "metricType": metric}

        flagged, text = (await self._validate_and_create(alert))[0]

        assert flagged is False
        assert '"valid": true' in text

    @pytest.mark.parametrize("dimension", ["WORKSPACE", "API_KEY", "MODEL", "PROVIDER"])
    async def test_a_provider_alert_on_every_provider_filter_dimension_is_valid(self, dimension):
        alert = {
            **PROVIDER_THRESHOLD_ALERT,
            "filters": [{"dimension": dimension, "operator": "IS", "value": "x"}],
        }

        flagged, text = (await self._validate_and_create(alert))[0]

        assert flagged is False
        assert '"valid": true' in text

    async def test_an_sdk_alert_on_a_metric_providers_refuse_is_still_valid(self):
        alert = {**PROVIDER_THRESHOLD_ALERT, "dataSource": "SDK", "metricType": "ERROR_RATE",
                 "periodDuration": "ONE_HOUR"}

        flagged, text = (await self._validate_and_create(alert))[0]

        assert flagged is False
        assert '"valid": true' in text

    async def test_a_null_data_source_is_accepted_by_validate_and_create(self):
        alert = {**PROVIDER_THRESHOLD_ALERT, "dataSource": None, "periodDuration": "ONE_HOUR"}

        validated, created, platform = await self._validate_and_create(alert)

        assert validated[0] is False
        assert '"valid": true' in validated[1]
        assert created[0] is False
        assert len(platform.created_bodies) == 1


def test_the_api_key_filter_guidance_names_exactly_the_provider_lists():
    from src.revenium_mcp_server.alerts.update_fidelity import (
        PROVIDER_FILTER_DIMENSIONS,
        PROVIDER_METRICS,
    )
    from src.revenium_mcp_server.tools_decomposed.alert_management import (
        API_KEY_FILTER_GUIDANCE,
    )

    for name in (*PROVIDER_METRICS, *PROVIDER_FILTER_DIMENSIONS):
        assert name in API_KEY_FILTER_GUIDANCE
    assert "a token metric" not in API_KEY_FILTER_GUIDANCE


@pytest.mark.asyncio
class TestAlertsSelfTest:
    @staticmethod
    async def _self_test(ucm_helper=None):
        tools = AlertManagement(ucm_helper)
        tools.get_client = AsyncMock()
        return _text(await tools.handle_action("test_ucm_integration", {}))

    @pytest.mark.parametrize("auth_mode", ["clerk", "api_key"])
    async def test_a_hosted_server_says_the_built_in_lists_are_expected(
        self, monkeypatch, auth_mode
    ):
        monkeypatch.setenv("AUTH_MODE", auth_mode)

        text = await self._self_test()

        assert text == (
            "**Alerts self-test**\n"
            "\n"
            "**Result**: Alerts use the built-in lists of alert types, metrics and operators. "
            "This is expected on a server where each caller signs in or sends their own "
            "API key. There is nothing you need to do.\n"
        )

    async def test_an_own_server_whose_service_did_not_start_says_what_to_check(self, monkeypatch):
        monkeypatch.setenv("AUTH_MODE", "env")

        assert await self._self_test() == (
            "**Alerts self-test**\n"
            "\n"
            "**Result**: The capability service did not start on this server, so alerts use the "
            "built-in lists of alert types, metrics and operators.\n"
            "\n"
            "**What to check**:\n"
            "- `REVENIUM_API_KEY` is set to your full Revenium API key.\n"
            "- `REVENIUM_TEAM_ID` is set to your team's ID. Without it, the server looks the team "
            "up with your API key, and that can fail.\n"
            "- If both are right, look in the server's log for an error written when it started.\n"
            "\n"
            "Then restart the server.\n"
        )

    async def test_a_running_service_answers_as_before(self, monkeypatch):
        monkeypatch.setenv("AUTH_MODE", "env")
        helper = MagicMock()
        helper.get_capabilities = AsyncMock(
            return_value={
                "alert_types": ["THRESHOLD", "CUMULATIVE_USAGE"],
                "metrics": {"cost": ["TOTAL_COST", "A", "B", "C"], "tokens": ["TOKEN_COUNT"]},
                "operators": ["GREATER_THAN"],
            }
        )

        assert await self._self_test(helper) == (
            "**UCM Integration Test Results**\n"
            "\n"
            "**UCM Helper**: Available\n"
            "**UCM Capabilities**: Successfully retrieved\n"
            "**Alert Types**: 2 types\n"
            "**Metrics**: 2 categories\n"
            "**Operators**: 1 operators\n"
            "\n"
            "**Sample UCM Metrics**:\n"
            "- **cost**: TOTAL_COST, A, B...\n"
            "- **tokens**: TOKEN_COUNT\n"
            "\n"
            "**Diagnosis**:\n"
            "- UCM integration is working correctly\n"
            "- Enhanced metrics should be available in get_capabilities()\n"
        )
