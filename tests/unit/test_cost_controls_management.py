"""Unit tests for Cost Controls Management tools.

Tests the CostControlsManager and CostControlsManagement classes from the
decomposed tools module. Covers CRUD (list, get, create, update, delete),
the enforcement-visibility actions (list_enforcement_events and its
summary/history/affected sub-reads, get_enforcement_rules and
get_enforcement_rule_roster), and the introspection actions.
"""

import copy
import json

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.revenium_mcp_server.tools_decomposed.cost_controls_management import (
    CHECK_LIMITS_NOTE,
    ENFORCEMENT_ADVISORY_ROWS_NOTE,
    ENFORCEMENT_EVENT_ROW_FIELDS_NOTE,
    ENFORCEMENT_GROUP_PAIR_NOTE,
    ENFORCEMENT_NOTIFY_ONLY_ROWS_NOTE,
    ENFORCEMENT_OWN_NUMBERS_ONLY_NOTE,
    ENFORCEMENT_ROSTER_NOTE,
    ENFORCEMENT_SUBREADS_UNPAGED_NOTE,
    DEPARTMENT_ENFORCEMENT_MAPS_NOTE,
    FILTER_VALUES_NOTE,
    LIST_ENTRY_EXTRA_FIELDS_NOTE,
    NOTIFICATION_EMAILS_PATCH_NOTE,
    OWN_NUMBERS_ONLY_NOTE,
    WARN_LEVELS_NOTE,
    CostControlsManager,
    CostControlsManagement,
    _build_enforcement_event_filters,
    _coerce_department_id,
    _summarize_department_blocks,
    _summarize_department_warnings,
)
from src.revenium_mcp_server.client import ReveniumAPIError
from src.revenium_mcp_server.common.error_handling import ErrorCodes, ToolError
from mcp.types import TextContent
from tests.unit._helpers_list_heading import LIST_HEADING_CASES, heading_and_body, rows
from tests.unit._helpers_recording_client import recording_client
from tests.unit._helpers_registered_closures import call_through_the_boundary
from tests.unit.check_limits_fixtures import (
    BLOCKED_NOW_COMPUTED,
    BLOCKED_NOW_NOT_COMPUTED,
    BLOCKED_NOW_PARTIAL,
    DEPARTMENT_WITH_BLOCKED_MEMBERS,
    PERSON_BLOCKED_BY_TWO_RULES,
    department_blocked_now_page,
    department_under_its_own_caps,
    person_blocked_by_four_rules,
    person_with_switched_off_rules_and_alerts,
    _switched_off_row,
    person_blocked_by_more_rules_than_listed,
    person_not_in_the_directory,
    person_warned_until_a_date,
    team_with_cost_controls_off,
    person_with_unread_rules,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_client():
    """Create a mock ReveniumClient for CostControlsManager."""
    client = MagicMock()
    client.team_id = "test_team_id_456"
    client.get_cost_controls = AsyncMock()
    client.get_cost_control_by_id = AsyncMock()
    client.create_cost_control = AsyncMock()
    client.update_cost_control = AsyncMock()
    client.delete_cost_control = AsyncMock()
    client.get_enforcement_events = AsyncMock()
    client.get_enforcement_events_summary = AsyncMock()
    client.get_enforcement_events_history = AsyncMock()
    client.get_enforcement_events_affected = AsyncMock()
    client.get_enforcement_rules = AsyncMock()
    client.get_enforcement_rule_roster = AsyncMock()
    client.get_enforcement_coverage = AsyncMock()
    client.preview_department_group = AsyncMock()
    client.get_cost_control_filter_values = AsyncMock()
    client._extract_embedded_data = MagicMock()
    client._extract_pagination_info = MagicMock()
    return client


@pytest.fixture
def cc_manager(mock_client):
    """Create CostControlsManager with mocked client."""
    return CostControlsManager(mock_client)


@pytest.fixture
def cc_mgmt():
    """Create CostControlsManagement instance (top-level tool)."""
    return CostControlsManagement()


def _valid_control_data():
    """A create payload that satisfies boundary validation."""
    return {
        "name": "Monthly Guardrail",
        "metricType": "TOTAL_COST",
        "hardLimit": 1000,
        "windowType": "CALENDAR_MONTH",
        "action": "BLOCK",
    }


def _grouped_compiled_rule():
    """A compiled rule as the API returns it for a subscriber-grouped control."""
    return {
        "ruleId": 42,
        "teamId": 7,
        "name": "Per-subscriber monthly cap",
        "metricType": "TOTAL_COST",
        "threshold": 100.0,
        "currentValue": 130.0,
        "percentUsed": 1.3,
        "breached": True,
        "groupBy": "SUBSCRIBER",
        "groupBreakdown": [
            {
                "groupValue": "sub_1",
                "displayName": "sub_1",
                "currentValue": 120.5,
                "usagePercent": 1.205,
                "breached": True,
            },
            {
                "groupValue": "unattributed",
                "displayName": "Unattributed",
                "currentValue": 9.5,
                "usagePercent": 0.095,
                "breached": False,
            },
        ],
    }


# ===========================================================================
# CostControlsManager CRUD Tests
# ===========================================================================


class TestCostControlsManagerList:
    """Test CostControlsManager.list_cost_controls behavior."""

    @pytest.mark.asyncio
    async def test_list_returns_paginated_result(self, cc_manager, mock_client):
        mock_client._extract_embedded_data.return_value = [
            {"id": "cc_1", "name": "budget-a"},
            {"id": "cc_2", "name": "budget-b"},
        ]
        mock_client._extract_pagination_info.return_value = {"totalPages": 1, "totalElements": 2}
        mock_client.get_cost_controls.return_value = {"_embedded": {}}

        result = await cc_manager.list_cost_controls({"page": 0, "size": 20})

        assert result["total_found"] == 2
        assert result["pagination"]["totalElements"] == 2
        mock_client.get_cost_controls.assert_called_once_with(page=0, size=20)

    @pytest.mark.asyncio
    async def test_list_forwards_query_search_filter(self, cc_manager, mock_client):
        mock_client._extract_embedded_data.return_value = []
        mock_client._extract_pagination_info.return_value = {"totalPages": 0, "totalElements": 0}
        mock_client.get_cost_controls.return_value = {}

        await cc_manager.list_cost_controls({"filters": {"query": "budget"}})

        mock_client.get_cost_controls.assert_called_once_with(page=0, size=20, query="budget")

    @pytest.mark.asyncio
    async def test_list_strips_reserved_filter_keys(self, cc_manager, mock_client):
        mock_client._extract_embedded_data.return_value = []
        mock_client._extract_pagination_info.return_value = {"totalPages": 0, "totalElements": 0}
        mock_client.get_cost_controls.return_value = {}

        await cc_manager.list_cost_controls({"filters": {"page": 3, "size": 5, "query": "x"}})

        mock_client.get_cost_controls.assert_called_once_with(page=0, size=20, query="x")


class TestCostControlsManagerGet:
    """Test CostControlsManager.get_cost_control behavior."""

    @pytest.mark.asyncio
    async def test_get_returns_data(self, cc_manager, mock_client):
        mock_client.get_cost_control_by_id.return_value = {"id": "cc_1", "name": "budget-a"}
        result = await cc_manager.get_cost_control({"control_id": "cc_1"})
        assert result["id"] == "cc_1"

    @pytest.mark.asyncio
    async def test_get_missing_id_raises(self, cc_manager):
        with pytest.raises(ToolError):
            await cc_manager.get_cost_control({})

    @pytest.mark.asyncio


    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [400, 403, 404])
    async def test_get_not_found_is_structured(self, cc_manager, mock_client, status):
        """Upstream 400/403/404 for missing IDs folds into RESOURCE_NOT_FOUND.

        Unknown ids can 400 and deleted/foreign ids 403; GET-by-id has no input
        other than the id, so all three mean "no accessible control for this id".
        """
        mock_client.get_cost_control_by_id.side_effect = ReveniumAPIError(
            "boom", status_code=status
        )
        with pytest.raises(ToolError) as exc_info:
            await cc_manager.get_cost_control({"control_id": "cc_missing"})
        assert exc_info.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND

    @pytest.mark.asyncio
    async def test_get_500_propagates_as_api_error(self, cc_manager, mock_client):
        """A 500 is a server failure, not evidence the control is missing."""
        mock_client.get_cost_control_by_id.side_effect = ReveniumAPIError(
            "server down", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await cc_manager.get_cost_control({"control_id": "cc_1"})


class TestCostControlsManagerCreate:
    """Test CostControlsManager.create_cost_control behavior."""

    @pytest.mark.asyncio
    async def test_create_missing_data_raises(self, cc_manager):
        with pytest.raises(ToolError):
            await cc_manager.create_cost_control({})

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "missing", ["name", "metricType", "hardLimit", "windowType", "action"]
    )
    async def test_create_missing_required_write_field_raises(self, cc_manager, missing):
        """Each boundary-required write field is validated for presence."""
        data = _valid_control_data()
        del data[missing]
        with pytest.raises(ToolError):
            await cc_manager.create_cost_control({"control_data": data})

    @pytest.mark.asyncio
    async def test_create_injects_team_id(self, cc_manager, mock_client):
        mock_client.create_cost_control.return_value = {"id": "cc_new"}
        await cc_manager.create_cost_control({"control_data": _valid_control_data()})
        sent = mock_client.create_cost_control.call_args[0][0]
        assert sent["teamId"] == "test_team_id_456"
        assert sent["name"] == "Monthly Guardrail"

    @pytest.mark.asyncio
    async def test_create_preserves_explicit_team_id(self, cc_manager, mock_client):
        mock_client.create_cost_control.return_value = {"id": "cc_new"}
        data = {**_valid_control_data(), "teamId": "other_team"}
        await cc_manager.create_cost_control({"control_data": data})
        sent = mock_client.create_cost_control.call_args[0][0]
        assert sent["teamId"] == "other_team"

    @pytest.mark.asyncio
    async def test_create_passes_action_through_without_client_side_enum(self, cc_manager, mock_client):
        """action is not validated against a client-side enum; the server decides."""
        mock_client.create_cost_control.return_value = {"id": "cc_new"}
        data = {**_valid_control_data(), "action": "THROTTLE"}
        await cc_manager.create_cost_control({"control_data": data})
        sent = mock_client.create_cost_control.call_args[0][0]
        assert sent["action"] == "THROTTLE"


class TestWarnLevelsPassThrough:
    """BACK-5032: a budget's warning levels reach the platform as sent, and stay away when not sent."""

    @pytest.mark.asyncio
    async def test_create_sends_the_levels(self, cc_manager, mock_client):
        mock_client.create_cost_control.return_value = {"id": "cc_new"}
        data = {**_valid_control_data(), "warnLevels": [50, 80, 90.5]}
        await cc_manager.create_cost_control({"control_data": data})
        assert mock_client.create_cost_control.call_args[0][0]["warnLevels"] == [50, 80, 90.5]

    @pytest.mark.asyncio
    async def test_create_without_levels_sends_none(self, cc_manager, mock_client):
        mock_client.create_cost_control.return_value = {"id": "cc_new"}
        await cc_manager.create_cost_control({"control_data": _valid_control_data()})
        assert "warnLevels" not in mock_client.create_cost_control.call_args[0][0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("levels", [[60, 85], None, []])
    async def test_update_sends_levels_and_their_removal_unchanged(self, cc_manager, mock_client, levels):
        mock_client.update_cost_control.return_value = {"id": "cc_1"}
        await cc_manager.update_cost_control({"control_id": "cc_1", "control_data": {"warnLevels": levels}})
        assert mock_client.update_cost_control.call_args[0][1] == {"warnLevels": levels}


class TestWarnLevelsAreDocumented:
    """BACK-5032: an agent reading the capabilities, examples or schema learns warnLevels exists."""

    @pytest.mark.asyncio
    async def test_the_crud_capability_lists_the_field_its_note_and_an_example(self, cc_mgmt):
        capabilities = await cc_mgmt._get_tool_capabilities()
        crud = next(cap for cap in capabilities if cap.name == "Cost Control CRUD")

        assert "warnLevels: " + WARN_LEVELS_NOTE in crud.limitations
        assert "update(control_id='cc_123', control_data={'warnLevels': [50, 80, 90]})" in crud.examples
        assert "warnThreshold, warnLevels" in crud.parameters["create"]["control_data"]

    @pytest.mark.asyncio
    async def test_examples_carry_a_warning_levels_update(self, cc_mgmt):
        result = await cc_mgmt.handle_action("get_examples", {})

        payload = json.loads(result[0].text.split("\n", 1)[1])
        assert payload["examples"]["warning_levels"] == {
            "action": "update",
            "control_id": "cc_123",
            "control_data": {"warnLevels": [50, 80, 90]},
        }

    @pytest.mark.asyncio
    async def test_the_schema_states_the_platform_limits(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        levels = schema["properties"]["control_data"]["properties"]["warnLevels"]

        assert levels["items"] == {"type": "number", "minimum": 1, "maximum": 99.99}
        assert levels["maxItems"] == 10
        assert levels["uniqueItems"] is True


class TestAReadBudgetSentBackUnchanged:
    """BACK-5032: a budget read with get can be sent back whole, its warnThresholdAfter included."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("warn_after", [None, 80.0])
    async def test_update_accepts_the_read_record(self, cc_manager, mock_client, warn_after):
        read = {
            **_valid_control_data(),
            "warnLevels": [50, 80],
            "hardLimitAfter": 100.0 if warn_after else None,
            "warnThresholdAfter": warn_after,
        }
        mock_client.update_cost_control.return_value = {"id": "cc_1"}
        await cc_manager.update_cost_control({"control_id": "cc_1", "control_data": dict(read)})
        assert mock_client.update_cost_control.call_args[0][1] == read


class TestCostControlsManagerUpdate:
    """Test CostControlsManager.update_cost_control behavior."""

    @pytest.mark.asyncio
    async def test_update_missing_id_raises(self, cc_manager):
        with pytest.raises(ToolError):
            await cc_manager.update_cost_control({"control_data": {"hardLimit": 5}})

    @pytest.mark.asyncio
    async def test_update_missing_data_raises(self, cc_manager):
        with pytest.raises(ToolError):
            await cc_manager.update_cost_control({"control_id": "cc_1"})

    @pytest.mark.asyncio
    async def test_update_passes_partial_body_through(self, cc_manager, mock_client):
        """PATCH is partial server-side: the caller's fields are sent as-is,
        with no fetch-and-merge."""
        mock_client.update_cost_control.return_value = {"id": "cc_1"}

        await cc_manager.update_cost_control(
            {"control_id": "cc_1", "control_data": {"hardLimit": 2000}}
        )

        mock_client.get_cost_control_by_id.assert_not_called()
        sent = mock_client.update_cost_control.call_args[0][1]
        assert sent == {"hardLimit": 2000}

    @pytest.mark.asyncio
    async def test_update_sends_an_empty_notification_email_list_intact(
        self, cc_manager, mock_client
    ):
        """An empty list is how a caller clears the recipients, so it must not
        be dropped as falsy or treated as "no change" on the way out."""
        mock_client.update_cost_control.return_value = {"id": "cc_1"}

        await cc_manager.update_cost_control(
            {"control_id": "cc_1", "control_data": {"notificationEmails": []}}
        )

        mock_client.update_cost_control.assert_awaited_once_with(
            "cc_1", {"notificationEmails": []}
        )


    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [403, 404])
    async def test_update_not_found_is_structured(self, cc_manager, mock_client, status):
        """PATCH on a missing/foreign id folds into RESOURCE_NOT_FOUND.

        400 is deliberately NOT folded here: on PATCH it can describe a body
        validation problem, which must reach the caller as the API error."""
        mock_client.update_cost_control.side_effect = ReveniumAPIError(
            "boom", status_code=status
        )
        with pytest.raises(ToolError) as exc_info:
            await cc_manager.update_cost_control(
                {"control_id": "cc_missing", "control_data": {"hardLimit": 1}}
            )
        assert exc_info.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND

    @pytest.mark.asyncio
    async def test_update_400_propagates_as_api_error(self, cc_manager, mock_client):
        mock_client.update_cost_control.side_effect = ReveniumAPIError(
            "bad body", status_code=400
        )
        with pytest.raises(ReveniumAPIError):
            await cc_manager.update_cost_control(
                {"control_id": "cc_1", "control_data": {"hardLimit": -1}}
            )
        mock_client.get_cost_control_by_id.assert_not_called()


class TestUpdateRefusesANamelessControl:
    """BACK-4985: a blank name stores a control the name search cannot find."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", ["", "   ", "\n\t"], ids=["empty", "spaces", "whitespace"])
    async def test_a_blank_name_is_refused_before_sending(self, cc_manager, mock_client, name):
        with pytest.raises(ToolError) as refusal:
            await cc_manager.update_cost_control(
                {"control_id": "cc_1", "control_data": {"name": name}}
            )

        assert refusal.value.error_code == ErrorCodes.VALIDATION_ERROR
        assert refusal.value.field == "control_data.name"
        assert "name cannot be blank" in refusal.value.message
        mock_client.get_cost_control_by_id.assert_not_called()
        mock_client.update_cost_control.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_named_update_is_sent(self, cc_manager, mock_client):
        mock_client.update_cost_control.return_value = {"id": "cc_1"}

        await cc_manager.update_cost_control(
            {"control_id": "cc_1", "control_data": {"name": "Q4 cap"}}
        )

        mock_client.update_cost_control.assert_awaited_once_with("cc_1", {"name": "Q4 cap"})


class TestUpdateRefusesABlockControlWithoutACap:
    """BACK-4985: a BLOCK control with no hardLimit is not applied at a hard limit."""

    @pytest.mark.asyncio
    async def test_clearing_the_cap_of_a_stored_block_control_is_refused(self, cc_manager, mock_client):
        mock_client.get_cost_control_by_id.return_value = {"id": "cc_1", "action": "BLOCK", "hardLimit": 500}

        with pytest.raises(ToolError) as refusal:
            await cc_manager.update_cost_control(
                {"control_id": "cc_1", "control_data": {"hardLimit": None}}
            )

        assert refusal.value.error_code == ErrorCodes.VALIDATION_ERROR
        assert refusal.value.field == "control_data.hardLimit"
        assert "would be a BLOCK control with no hardLimit" in refusal.value.message
        mock_client.update_cost_control.assert_not_called()

    @pytest.mark.asyncio
    async def test_clearing_the_cap_while_setting_block_is_refused_without_a_read(
        self, cc_manager, mock_client
    ):
        with pytest.raises(ToolError) as refusal:
            await cc_manager.update_cost_control(
                {"control_id": "cc_1", "control_data": {"hardLimit": None, "action": "BLOCK"}}
            )

        assert refusal.value.field == "control_data.hardLimit"
        mock_client.get_cost_control_by_id.assert_not_called()
        mock_client.update_cost_control.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stored_cap", [None, 0], ids=["null", "zero"])
    async def test_switching_a_control_without_a_cap_to_block_is_refused(
        self, cc_manager, mock_client, stored_cap
    ):
        mock_client.get_cost_control_by_id.return_value = {
            "id": "cc_1", "action": "WARN_ONLY", "hardLimit": stored_cap, "warnThreshold": 80,
        }

        with pytest.raises(ToolError) as refusal:
            await cc_manager.update_cost_control(
                {"control_id": "cc_1", "control_data": {"action": "BLOCK"}}
            )

        assert refusal.value.field == "control_data.hardLimit"
        mock_client.update_cost_control.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_refusal_says_what_is_accepted(self, cc_manager, mock_client):
        mock_client.get_cost_control_by_id.return_value = {"id": "cc_1", "action": "BLOCK", "hardLimit": 500}

        with pytest.raises(ToolError) as refusal:
            await cc_manager.update_cost_control(
                {"control_id": "cc_1", "control_data": {"hardLimit": None}}
            )

        suggestions = " ".join(refusal.value.suggestions)
        assert "hardLimit greater than 0" in suggestions
        assert "'action': 'WARN_ONLY', 'hardLimit': None" in suggestions

    @pytest.mark.asyncio
    async def test_clearing_the_cap_of_a_warn_only_control_is_sent(self, cc_manager, mock_client):
        """null clears the cap (the platform's PATCH contract); a WARN_ONLY control blocks nobody either way."""
        mock_client.get_cost_control_by_id.return_value = {"id": "cc_1", "action": "WARN_ONLY", "hardLimit": 500}
        mock_client.update_cost_control.return_value = {"id": "cc_1"}

        await cc_manager.update_cost_control({"control_id": "cc_1", "control_data": {"hardLimit": None}})

        mock_client.update_cost_control.assert_awaited_once_with("cc_1", {"hardLimit": None})

    @pytest.mark.asyncio
    async def test_clearing_the_cap_while_leaving_block_is_sent_without_a_read(self, cc_manager, mock_client):
        mock_client.update_cost_control.return_value = {"id": "cc_1"}
        body = {"hardLimit": None, "action": "WARN_ONLY"}

        await cc_manager.update_cost_control({"control_id": "cc_1", "control_data": body})

        mock_client.get_cost_control_by_id.assert_not_called()
        mock_client.update_cost_control.assert_awaited_once_with("cc_1", body)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body",
        [{"action": "BLOCK", "hardLimit": 900}, {"hardLimit": 900}, {"warnThreshold": None}],
        ids=["block_with_cap", "new_cap", "other_field"],
    )
    async def test_an_update_that_keeps_a_cap_is_sent_without_a_read(self, cc_manager, mock_client, body):
        mock_client.update_cost_control.return_value = {"id": "cc_1"}

        await cc_manager.update_cost_control({"control_id": "cc_1", "control_data": body})

        mock_client.get_cost_control_by_id.assert_not_called()
        mock_client.update_cost_control.assert_awaited_once_with("cc_1", body)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("hard_limit", [0, -1], ids=["zero", "negative"])
    @pytest.mark.parametrize("action", [{}, {"action": "BLOCK"}], ids=["cap_only", "with_block"])
    async def test_a_cap_of_zero_or_less_is_sent_unread_for_the_platform_to_refuse(
        self, cc_manager, mock_client, hard_limit, action
    ):
        """CostControlService.validateThreshold answers 400 for a hardLimit of zero or less."""
        mock_client.update_cost_control.side_effect = ReveniumAPIError(
            "hardLimit must be greater than 0", status_code=400
        )
        body = {**action, "hardLimit": hard_limit}

        with pytest.raises(ReveniumAPIError):
            await cc_manager.update_cost_control({"control_id": "cc_1", "control_data": body})

        mock_client.get_cost_control_by_id.assert_not_called()
        mock_client.update_cost_control.assert_awaited_once_with("cc_1", body)

    @pytest.mark.asyncio
    async def test_switching_a_capped_control_to_block_is_sent(self, cc_manager, mock_client):
        mock_client.get_cost_control_by_id.return_value = {"id": "cc_1", "action": "WARN_ONLY", "hardLimit": 500}
        mock_client.update_cost_control.return_value = {"id": "cc_1"}

        await cc_manager.update_cost_control({"control_id": "cc_1", "control_data": {"action": "BLOCK"}})

        mock_client.update_cost_control.assert_awaited_once_with("cc_1", {"action": "BLOCK"})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [400, 403, 404])
    async def test_a_control_the_read_cannot_find_is_not_found(self, cc_manager, mock_client, status):
        mock_client.get_cost_control_by_id.side_effect = ReveniumAPIError("boom", status_code=status)

        with pytest.raises(ToolError) as refusal:
            await cc_manager.update_cost_control(
                {"control_id": "cc_missing", "control_data": {"hardLimit": None}}
            )

        assert refusal.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND
        mock_client.update_cost_control.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body", [{"hardLimit": None}, {"action": "BLOCK"}], ids=["clear_cap", "set_block"]
    )
    @pytest.mark.parametrize(
        "failure",
        [
            ReveniumAPIError("down", status_code=503),
            ReveniumAPIError("Request timed out"),
        ],
        ids=["server_error", "no_answer"],
    )
    async def test_an_update_only_the_stored_control_could_clear_is_refused_when_it_cannot_be_read(
        self, cc_manager, mock_client, body, failure
    ):
        """The platform's PATCH accepts hardLimit null on a BLOCK control, so it cannot be left to decide."""
        mock_client.get_cost_control_by_id.side_effect = failure

        with pytest.raises(ToolError) as refusal:
            await cc_manager.update_cost_control({"control_id": "cc_1", "control_data": body})

        assert refusal.value.field == "control_id"
        assert "'cc_1' could not be read" in refusal.value.message
        assert "Nothing was sent" in refusal.value.message
        assert "'action': 'WARN_ONLY', 'hardLimit': None" in " ".join(refusal.value.suggestions)
        mock_client.update_cost_control.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_read_that_answers_no_control_is_refused_as_unreadable(self, cc_manager, mock_client):
        mock_client.get_cost_control_by_id.return_value = []

        with pytest.raises(ToolError) as refusal:
            await cc_manager.update_cost_control({"control_id": "cc_1", "control_data": {"hardLimit": None}})

        assert "'cc_1' could not be read" in refusal.value.message
        mock_client.update_cost_control.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_registered_tool_flags_the_refusal_and_sends_nothing(self, cc_mgmt, mock_client):
        mock_client.get_cost_control_by_id.return_value = {"id": "cc_1", "action": "BLOCK", "hardLimit": 500}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as refusal:
            await cc_mgmt.handle_action("update", {"control_id": "cc_1", "control_data": {"hardLimit": None}})

        assert refusal.value.field == "control_data.hardLimit"
        mock_client.update_cost_control.assert_not_called()


class TestNotificationEmailsDocumentation:
    """notificationEmails is discoverable on control_data with its PATCH rule."""

    @pytest.mark.asyncio
    async def test_control_data_declares_notification_emails(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        prop = schema["properties"]["control_data"]["properties"]["notificationEmails"]
        assert "array" in prop["type"]
        assert prop["items"]["type"] == "string"
        assert prop["maxItems"] == 10

    def test_the_patch_rule_states_clear_replace_and_unchanged(self):
        for phrase in (
            "empty list clears the addresses",
            "non-empty list replaces them",
            "omitting the field or passing JSON null leaves them unchanged",
        ):
            assert phrase in NOTIFICATION_EMAILS_PATCH_NOTE, phrase

    @pytest.mark.asyncio
    async def test_the_schema_and_update_text_carry_the_patch_rule(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        prop = schema["properties"]["control_data"]["properties"]["notificationEmails"]
        assert NOTIFICATION_EMAILS_PATCH_NOTE in prop["description"]

        caps = await cc_mgmt._get_tool_capabilities()
        crud = next(c for c in caps if "update" in c.parameters)
        assert NOTIFICATION_EMAILS_PATCH_NOTE in crud.parameters["update"]["control_data"]
        assert "notificationEmails" in crud.parameters["create"]["control_data"]

    @pytest.mark.asyncio
    async def test_no_top_level_notification_emails_argument(self, cc_mgmt):
        """control_data already carries the field; a second spelling would
        need merge rules the platform does not define."""
        schema = await cc_mgmt._get_input_schema()
        assert "notification_emails" not in schema["properties"]
        assert "notificationEmails" not in schema["properties"]


class TestCostControlsManagerDelete:
    """Test CostControlsManager.delete_cost_control behavior."""

    @pytest.mark.asyncio
    async def test_delete_missing_id_raises(self, cc_manager):
        with pytest.raises(ToolError):
            await cc_manager.delete_cost_control({})

    @pytest.mark.asyncio
    async def test_delete_calls_client(self, cc_manager, mock_client):
        mock_client.delete_cost_control.return_value = {}
        await cc_manager.delete_cost_control({"control_id": "cc_9"})
        mock_client.delete_cost_control.assert_called_once_with("cc_9", change_reason=None)


    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [400, 403, 404])
    async def test_delete_not_found_is_structured(self, cc_manager, mock_client, status):
        """A delete without a reason has no input other than the id, so 400/403/404 all fold."""
        mock_client.delete_cost_control.side_effect = ReveniumAPIError(
            "boom", status_code=status
        )
        with pytest.raises(ToolError) as exc_info:
            await cc_manager.delete_cost_control({"control_id": "cc_missing"})
        assert exc_info.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND

class TestPersonalLimitStillLeftOut:
    """A personal limit another rule leaves its person out of cannot stop blocking (422)."""

    _MESSAGE = (
        "Tomas personal limit still blocks tomas@acme.com, whom Mobile monthly cap leaves out. "
        "Put them back on that rule first."
    )

    @classmethod
    def _refusal(cls):
        return ReveniumAPIError(
            f"HTTP 422: {cls._MESSAGE}",
            status_code=422,
            response_data={"error_data": {"status": 422, "code": "PERSONAL_LIMIT_STILL_LEFT_OUT", "message": cls._MESSAGE}},
        )

    @staticmethod
    def _assert_left_out(error):
        assert error.error_code == ErrorCodes.INVALID_PARAMETER
        assert error.message == TestPersonalLimitStillLeftOut._MESSAGE
        assert any("IS_NOT" in suggestion for suggestion in error.suggestions)

    @pytest.mark.asyncio
    async def test_switching_it_off_is_refused_with_the_reason(self, cc_manager, mock_client):
        mock_client.update_cost_control.side_effect = self._refusal()

        with pytest.raises(ToolError) as exc_info:
            await cc_manager.update_cost_control({"control_id": "kP7wRta", "control_data": {"enabled": False}})

        self._assert_left_out(exc_info.value)

    @pytest.mark.asyncio
    async def test_deleting_it_is_refused_with_the_reason_not_as_missing(self, cc_manager, mock_client):
        mock_client.delete_cost_control.side_effect = self._refusal()

        with pytest.raises(ToolError) as exc_info:
            await cc_manager.delete_cost_control({"control_id": "kP7wRta"})

        self._assert_left_out(exc_info.value)

    @pytest.mark.asyncio
    async def test_another_422_is_left_as_the_platform_sent_it(self, cc_manager, mock_client):
        refusal = ReveniumAPIError(
            "HTTP 422: bad", status_code=422, response_data={"error_data": {"code": "OTHER", "message": "bad"}}
        )
        mock_client.update_cost_control.side_effect = refusal

        with pytest.raises(ReveniumAPIError):
            await cc_manager.update_cost_control({"control_id": "kP7wRta", "control_data": {"enabled": False}})


class TestCostControlsManagerEnforcementEvents:
    """Test CostControlsManager.list_enforcement_events behavior."""

    @pytest.mark.asyncio
    async def test_events_default_pagination(self, cc_manager, mock_client):
        mock_client._extract_embedded_data.return_value = []
        mock_client._extract_pagination_info.return_value = {"totalPages": 0, "totalElements": 0}
        mock_client.get_enforcement_events.return_value = {}

        await cc_manager.list_enforcement_events({})

        mock_client.get_enforcement_events.assert_called_once_with(page=0, size=20)

    @pytest.mark.asyncio
    async def test_events_maps_since_and_rule_id(self, cc_manager, mock_client):
        """since/rule_id args map to the API's since/ruleId query params."""
        mock_client._extract_embedded_data.return_value = [{"id": "ev_1"}]
        mock_client._extract_pagination_info.return_value = {"totalPages": 1, "totalElements": 1}
        mock_client.get_enforcement_events.return_value = {"_embedded": {}}

        result = await cc_manager.list_enforcement_events(
            {"since": "2026-01-01", "rule_id": "cc_1"}
        )

        mock_client.get_enforcement_events.assert_called_once_with(
            page=0, size=20, since="2026-01-01", ruleId="cc_1"
        )
        assert result["total_found"] == 1

    @pytest.mark.asyncio
    async def test_events_with_a_legacy_action_pass_through_unchanged(self, cc_manager, mock_client):
        """A legacy action value the published enum no longer lists still renders.

        The platform's enforcement-event contract restricts ``action`` to the
        accepted values but says a rule saved under a since-retired action can
        still report it (hypercurrent BACK-2997; contradiction tracked in
        BACK-3107). The MCP must never validate events against that enum: it
        renders what the platform sent, so an old rule's events stay readable.
        """
        legacy_event = {"id": "ev_legacy", "action": "THROTTLE", "ruleName": "Old cap"}
        current_event = {"id": "ev_now", "action": "BLOCK", "ruleName": "New cap"}
        mock_client._extract_embedded_data.return_value = [legacy_event, current_event]
        mock_client._extract_pagination_info.return_value = {"totalPages": 1, "totalElements": 2}
        mock_client.get_enforcement_events.return_value = {"_embedded": {}}

        result = await cc_manager.list_enforcement_events({})

        assert result["enforcement_events"] == [
            {"id": "ev_legacy", "action": "THROTTLE", "ruleName": "Old cap"},
            {"id": "ev_now", "action": "BLOCK", "ruleName": "New cap"},
        ]
        assert result["enforcement_events"][0]["action"] == "THROTTLE"
        assert result["total_found"] == 2


class TestCostControlsManagerEnforcementRules:
    """Test CostControlsManager.get_enforcement_rules behavior."""

    @pytest.mark.asyncio
    async def test_rules_returns_compiled_payload(self, cc_manager, mock_client):
        mock_client.get_enforcement_rules.return_value = {
            "rules": [{"id": "cc_1"}],
            "compiledAt": "2026-01-01T00:00:00Z",
        }
        result = await cc_manager.get_enforcement_rules({})
        mock_client.get_enforcement_rules.assert_called_once_with(
            rule_id=None, include_advisory=False, include_notify_only=False
        )
        assert result["rules"][0]["id"] == "cc_1"
        assert result["compiledAt"] == "2026-01-01T00:00:00Z"

    @pytest.mark.asyncio
    async def test_rules_pass_group_breakdown_through_untouched(self, cc_manager, mock_client):
        """Per-group balances on a subscriber-grouped rule survive verbatim.

        Guards against a future formatter or field allowlist silently dropping
        the array or reshaping its entries."""
        expected = _grouped_compiled_rule()["groupBreakdown"]
        mock_client.get_enforcement_rules.return_value = {
            "rules": [_grouped_compiled_rule()],
            "compiledAt": "2026-08-11T00:00:00Z",
        }

        result = await cc_manager.get_enforcement_rules({})

        assert result["rules"][0]["groupBreakdown"] == expected

    @pytest.mark.asyncio
    async def test_rules_keep_null_group_breakdown_for_pooled_rules(self, cc_manager, mock_client):
        """A null groupBreakdown means the rule is pooled, which is semantically
        different from a grouped rule with zero groups, so it is never
        normalised into an empty list."""
        mock_client.get_enforcement_rules.return_value = {
            "rules": [{"ruleId": 7, "groupBy": None, "groupBreakdown": None}],
            "compiledAt": "2026-08-11T00:00:00Z",
        }

        result = await cc_manager.get_enforcement_rules({})

        assert result["rules"][0]["groupBreakdown"] is None


# ===========================================================================
# CostControlsManagement (top-level tool) Tests
# ===========================================================================


class TestCostControlsManagementMetadata:
    """Tool-level attributes and introspection."""

    def test_tool_name(self, cc_mgmt):
        assert cc_mgmt.tool_name == "manage_cost_controls"

    @pytest.mark.asyncio
    async def test_supported_actions_include_crud_and_enforcement(self, cc_mgmt):
        actions = await cc_mgmt._get_supported_actions()
        for expected in (
            "list",
            "get",
            "create",
            "update",
            "delete",
            "list_enforcement_events",
            "get_enforcement_rules",
            "get_capabilities",
            "get_examples",
            "get_tool_metadata",
        ):
            assert expected in actions

    @pytest.mark.asyncio
    async def test_input_schema_documents_shadow_mode(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        control_data = schema["properties"]["control_data"]
        assert "shadowMode" in control_data["properties"]
        assert "enabled" in control_data["properties"]

    @pytest.mark.asyncio
    async def test_capabilities_cover_every_action(self, cc_mgmt):
        """Structured discovery must document every non-introspection action
        (a review finding on manage_agents)."""
        caps = await cc_mgmt._get_tool_capabilities()
        documented = set()
        for cap in caps:
            documented.update(cap.parameters.keys())
        for action in (
            "list",
            "get",
            "create",
            "update",
            "delete",
            "list_enforcement_events",
            "get_enforcement_rules",
        ):
            assert action in documented

    @pytest.mark.asyncio
    async def test_capabilities_document_group_breakdown(self, cc_mgmt):
        """The per-group balances are additive and read-only, so the capability
        description is the only thing that tells an agent they exist."""
        caps = await cc_mgmt._get_tool_capabilities()
        enforcement = next(c for c in caps if "get_enforcement_rules" in c.parameters)

        assert "groupBreakdown" in enforcement.description
        for entry_field in (
            "groupValue",
            "displayName",
            "currentValue",
            "usagePercent",
            "breached",
        ):
            assert entry_field in enforcement.description
        assert "pooled" in enforcement.description

    @pytest.mark.asyncio
    async def test_group_breakdown_stays_out_of_the_input_parameters(self, cc_mgmt):
        """parameters is an input map everywhere else in this tool, so a response
        field listed there would read to an agent as an argument to send."""
        caps = await cc_mgmt._get_tool_capabilities()
        enforcement = next(c for c in caps if "get_enforcement_rules" in c.parameters)

        assert set(enforcement.parameters["get_enforcement_rules"]) == {
            "rule_id",
            "include_advisory",
            "include_notify_only",
        }
        assert "groupBreakdown" not in json.dumps(enforcement.parameters)

    @pytest.mark.asyncio
    async def test_group_breakdown_entry_fields_spelled_once(self, cc_mgmt):
        """One authoritative spelling of the entry shape: duplicates in the
        examples or limitations are what drift from the API contract."""
        caps = await cc_mgmt._get_tool_capabilities()
        enforcement = next(c for c in caps if "get_enforcement_rules" in c.parameters)
        rendered = json.dumps(
            {
                "description": enforcement.description,
                "parameters": enforcement.parameters,
                "examples": enforcement.examples,
                "limitations": enforcement.limitations,
            }
        )

        assert rendered.count("usagePercent") == 1
        # The entry tuple, not the bare name: groupValue is also an event row
        # field and a list filter, so counting the name alone would now fail
        # for a reason that has nothing to do with groupBreakdown drifting.
        assert rendered.count("groupValue, displayName, currentValue, usagePercent, breached") == 1


class TestCostControlsManagementActions:
    """handle_action dispatch."""

    @pytest.mark.asyncio
    async def test_a_control_created_in_shadow_mode_says_it_enforces_nobody(self, cc_mgmt, mock_client):
        """BACK-5055: the platform creates in shadow mode unless told otherwise, and the answer says so."""
        mock_client.create_cost_control.return_value = {
            "id": "5jgNND",
            "name": "Platform monthly",
            "action": "BLOCK",
            "shadowMode": True,
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("create", {"control_data": _valid_control_data()})

        text = result[0].text
        assert text.startswith("Cost control created:\n{")
        assert "This control is in shadow mode" in text
        assert "the BLOCK action is not applied, so nobody is blocked by it" in text
        assert "To apply it, update(control_id='5jgNND', control_data={'shadowMode': False})" in text

    @pytest.mark.asyncio
    async def test_an_enforcing_control_carries_no_shadow_note(self, cc_mgmt, mock_client):
        mock_client.create_cost_control.return_value = {"id": "x1", "action": "BLOCK", "shadowMode": False}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("create", {"control_data": _valid_control_data()})

        assert "shadow mode" not in result[0].text

    @pytest.mark.asyncio
    async def test_an_update_that_leaves_shadow_mode_on_still_says_so(self, cc_mgmt, mock_client):
        mock_client.update_cost_control.return_value = {"id": "x1", "action": "NOTIFY", "shadowMode": True}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("update", {"control_id": "x1", "control_data": {"hardLimit": 750}})

        text = result[0].text
        assert text.startswith("Cost control updated:\n{")
        assert "the NOTIFY action is not applied. To apply it" in text
        assert "nobody is blocked" not in text

    @pytest.mark.asyncio
    async def test_a_disabled_control_in_shadow_mode_is_not_said_to_be_evaluated(self, cc_mgmt, mock_client):
        mock_client.update_cost_control.return_value = {
            "id": "x1", "action": "BLOCK", "shadowMode": True, "enabled": False,
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("update", {"control_id": "x1", "control_data": {"enabled": False}})

        text = result[0].text
        assert "This control is disabled: it is not evaluated" in text
        assert "also in shadow mode" in text
        assert "update(control_id='x1', control_data={'enabled': True, 'shadowMode': False})" in text
        assert "are evaluated and recorded" not in text

    @pytest.mark.asyncio
    async def test_a_disabled_enforcing_control_says_how_to_turn_it_on(self, cc_mgmt, mock_client):
        mock_client.create_cost_control.return_value = {"id": "x2", "action": "BLOCK", "shadowMode": False, "enabled": False}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("create", {"control_data": _valid_control_data()})

        text = result[0].text
        assert "This control is disabled" in text
        assert "shadow mode" not in text
        assert "update(control_id='x2', control_data={'enabled': True})" in text

    @pytest.mark.asyncio
    async def test_a_control_without_a_shadow_flag_carries_no_note(self, cc_mgmt, mock_client):
        mock_client.update_cost_control.return_value = {"id": "x1", "action": "BLOCK"}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("update", {"control_id": "x1", "control_data": {"hardLimit": 750}})

        assert "shadow mode" not in result[0].text

    @pytest.mark.asyncio
    async def test_get_capabilities_returns_text(self, cc_mgmt):
        result = await cc_mgmt.handle_action("get_capabilities", {})
        assert isinstance(result[0], TextContent)
        assert "list_enforcement_events" in result[0].text

    @pytest.mark.asyncio
    async def test_get_examples_returns_examples(self, cc_mgmt):
        result = await cc_mgmt.handle_action("get_examples", {})
        assert "metricType" in result[0].text

    @pytest.mark.asyncio
    async def test_unknown_action_is_refused_on_the_action_field(self, cc_mgmt):
        """BACK-2937: an unknown action raises so the envelope carries isError.

        The list of valid actions is added for the public tool the caller used
        (tests/unit/test_split_tool_guidance.py), not by the class.
        """
        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("bogus_action", {})
        assert "Unknown action 'bogus_action'" in exc_info.value.message
        assert exc_info.value.field == "action"
        assert exc_info.value.value == "bogus_action"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("page_info, row_count, page, heading, total", LIST_HEADING_CASES)
    async def test_list_heading_counts_the_page_against_the_platform_total(
        self, cc_mgmt, mock_client, page_info, row_count, page, heading, total
    ):
        """The heading counts the page against the platform total, not the rows alone."""
        mock_client._extract_embedded_data.return_value = rows(row_count)
        mock_client._extract_pagination_info.return_value = page_info
        mock_client.get_cost_controls.return_value = {}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("list", {"page": page, "size": 20})

        shown_heading, body = heading_and_body(result[0].text)
        assert shown_heading == heading.format(noun="cost controls")
        assert body["total_records"] == total
        assert body["page"] == page
        assert body["total_found"] == row_count

    @pytest.mark.asyncio
    @pytest.mark.parametrize("page_info, row_count, page, heading, total", LIST_HEADING_CASES)
    async def test_enforcement_events_heading_counts_the_page_against_the_platform_total(
        self, cc_mgmt, mock_client, page_info, row_count, page, heading, total
    ):
        """BACK-4836: the enforcement events heading counts the page against the platform total."""
        mock_client._extract_embedded_data.return_value = rows(row_count)
        mock_client._extract_pagination_info.return_value = page_info
        mock_client.get_enforcement_events.return_value = {}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("list_enforcement_events", {"page": page, "size": 20})

        shown_heading, body = heading_and_body(result[0].text)
        assert shown_heading == heading.format(noun="enforcement events")
        assert body["total_records"] == total
        assert body["total_found"] == row_count

    @pytest.mark.asyncio
    async def test_two_enforcement_events_of_1951_read_as_1951(self, cc_mgmt, mock_client):
        mock_client._extract_embedded_data.return_value = rows(2)
        mock_client._extract_pagination_info.return_value = {"totalElements": 1951, "totalPages": 976}
        mock_client.get_enforcement_events.return_value = {}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("list_enforcement_events", {"size": 2})

        shown_heading, _ = heading_and_body(result[0].text)
        assert shown_heading == "Found 2 of 1951 enforcement events (page 1 of 976):"

    @pytest.mark.asyncio
    async def test_enforcement_events_with_no_pagination_block_print_the_page_count(
        self, cc_mgmt, mock_client
    ):
        mock_client._extract_embedded_data.return_value = rows(3)
        mock_client._extract_pagination_info.return_value = {}
        mock_client.get_enforcement_events.return_value = {}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("list_enforcement_events", {})

        shown_heading, body = heading_and_body(result[0].text)
        assert shown_heading == (
            "Found 3 enforcement events on page 1; the platform reported no total, so more may exist:"
        )
        assert body["total_records"] is None

    @pytest.mark.asyncio
    async def test_list_action_formats_result(self, cc_mgmt, mock_client):
        mock_client._extract_embedded_data.return_value = [{"id": "cc_1"}]
        mock_client._extract_pagination_info.return_value = {"totalPages": 1, "totalElements": 1}
        mock_client.get_cost_controls.return_value = {}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("list", {"page": 0, "size": 20})

        assert result[0].text.startswith("Found 1 of 1 cost controls (page 1 of 1):\n\n")

    @pytest.mark.asyncio
    async def test_get_enforcement_rules_action_formats_result(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_rules.return_value = {"rules": [], "compiledAt": None}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        assert isinstance(result[0], TextContent)

    @pytest.mark.asyncio
    async def test_get_enforcement_rules_action_preserves_group_breakdown(
        self, cc_mgmt, mock_client
    ):
        """The rendered action result carries the per-group balances unmodified."""
        expected = _grouped_compiled_rule()["groupBreakdown"]
        mock_client.get_enforcement_rules.return_value = {
            "rules": [_grouped_compiled_rule()],
            "compiledAt": "2026-08-11T00:00:00Z",
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        payload = json.loads(result[0].text.split("\n\n", 1)[1])
        assert payload["rules"][0]["groupBreakdown"] == expected

    @pytest.mark.asyncio
    async def test_tool_error_propagates(self, cc_mgmt, mock_client):
        """A ToolError from the manager must propagate out of handle_action so
        FastMCP marks the envelope isError:true, not be rendered as content text."""
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)
        with pytest.raises(ToolError):
            await cc_mgmt.handle_action("get", {})

    @pytest.mark.asyncio
    async def test_auth_failure_reraises_api_error(self, cc_mgmt, mock_client):
        """An auth failure from the client must propagate out of handle_action so
        FastMCP marks the envelope isError:true, not swallow it into content text."""
        mock_client.get_cost_controls.side_effect = ReveniumAPIError(
            "Unauthorized", status_code=401
        )
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)
        with pytest.raises(ReveniumAPIError) as exc:
            await cc_mgmt.handle_action("list", {"page": 0, "size": 20})
        assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_auth_failure_reraises_tool_error(self, cc_mgmt, mock_client):
        """A ToolError raised while handling an action must propagate, not be
        rendered as ``Tool error: ...`` content text without isError:true."""
        boom = ToolError(message="unauthorized", error_code=ErrorCodes.API_AUTHORIZATION)
        mock_client.get_cost_controls.side_effect = boom
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)
        with pytest.raises(ToolError) as exc:
            await cc_mgmt.handle_action("list", {"page": 0, "size": 20})
        assert exc.value is boom


# ===========================================================================
# BACK-2764: DEPARTMENT (department) scoping
# ===========================================================================


class TestCoerceDepartmentId:
    """The raw numeric department id arrives as an int or as a digit string."""

    @pytest.mark.parametrize(
        "raw,expected",
        [(173, 173), ("173", 173), ("  173 ", 173), (173.0, 173), (0, 0)],
    )
    def test_numeric_forms_are_accepted(self, raw, expected):
        assert _coerce_department_id(raw) == expected

    @pytest.mark.parametrize("raw", [True, False, "abc", "17.5", "", "-1", -1, None, [], {}])
    def test_non_ids_are_rejected_before_the_call(self, raw):
        """Rejecting here means the caller reads "not a numeric department id"
        instead of an upstream 400 about a field they cannot see."""
        with pytest.raises(ToolError) as exc:
            _coerce_department_id(raw)
        assert exc.value.error_code == ErrorCodes.INVALID_PARAMETER

    def test_rejection_points_at_the_department_listing(self):
        with pytest.raises(ToolError) as exc:
            _coerce_department_id("engineering")
        assert "list_departments" in json.dumps(exc.value.suggestions)

    def test_rejection_names_the_field_it_was_given(self):
        with pytest.raises(ToolError) as exc:
            _coerce_department_id("mobile", field="department_id")
        assert exc.value.field == "department_id"
        assert exc.value.message.startswith("department_id must be a numeric department id")


class TestSummarizeDepartmentBlocks:
    """departmentBudgetBlocks is subscriber email -> the id of the blocking rule."""

    def test_absent_key_produces_no_line(self):
        """An older tenant never sends the map; reporting "0 blocked" from its
        absence would be an invented fact."""
        assert _summarize_department_blocks({"rules": [], "compiledAt": None}) is None

    def test_explicit_null_produces_no_line(self):
        assert _summarize_department_blocks({"departmentBudgetBlocks": None}) is None

    def test_non_dict_payload_produces_no_line(self):
        assert _summarize_department_blocks("not a payload") is None

    def test_empty_map_says_nobody_is_blocked(self):
        summary = _summarize_department_blocks({"departmentBudgetBlocks": {}, "rules": []})
        assert summary == "No subscribers are currently blocked by a department budget."

    def test_rule_id_is_resolved_to_the_rule_name(self):
        summary = _summarize_department_blocks(
            {
                "departmentBudgetBlocks": {"ada@example.com": 42, "grace@example.com": 42},
                "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            }
        )
        assert "2 subscribers are currently blocked" in summary
        assert "ada@example.com (Engineering monthly cap)" in summary
        assert "grace@example.com (Engineering monthly cap)" in summary

    def test_single_block_reads_as_singular(self):
        summary = _summarize_department_blocks(
            {
                "departmentBudgetBlocks": {"ada@example.com": 42},
                "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            }
        )
        assert "1 subscriber is currently blocked" in summary

    def test_string_rule_ids_still_resolve_to_names(self):
        """The map's values and rules[].ruleId are not guaranteed to share a
        JSON type, so the lookup compares them as strings."""
        summary = _summarize_department_blocks(
            {
                "departmentBudgetBlocks": {"ada@example.com": "42"},
                "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            }
        )
        assert "ada@example.com (Engineering monthly cap)" in summary

    def test_unresolvable_rule_id_falls_back_to_the_id(self):
        """A block whose rule is not in the compiled set still names someone
        blocked — dropping the entry would hide a real block."""
        summary = _summarize_department_blocks(
            {"departmentBudgetBlocks": {"ada@example.com": 99}, "rules": []}
        )
        assert "ada@example.com (rule 99)" in summary

    def test_long_block_lists_are_bounded_and_point_at_the_payload(self):
        blocks = {f"user{i}@example.com": 42 for i in range(15)}
        summary = _summarize_department_blocks(
            {"departmentBudgetBlocks": blocks, "rules": [{"ruleId": 42, "name": "Cap"}]}
        )
        assert "15 subscribers are currently blocked" in summary
        assert "and 5 more" in summary
        assert "user14@example.com" not in summary

    def test_unexpected_shape_is_reported_not_silently_dropped(self):
        summary = _summarize_department_blocks({"departmentBudgetBlocks": ["ada@example.com"]})
        assert "not the expected" in summary

    def test_summary_warns_that_it_names_people(self):
        summary = _summarize_department_blocks(
            {"departmentBudgetBlocks": {"ada@example.com": 42}, "rules": []}
        )
        assert "subscriber email addresses" in summary


class TestCostControlsManagerPreviewDepartmentGroup:
    """preview_department_group counts the per-department fan-out, read-only."""

    @pytest.mark.asyncio
    async def test_missing_parent_id_raises(self, cc_manager):
        with pytest.raises(ToolError) as exc:
            await cc_manager.preview_department_group({})
        assert exc.value.error_code == ErrorCodes.MISSING_PARAMETER

    @pytest.mark.asyncio
    async def test_blank_parent_id_raises_missing_not_invalid(self, cc_manager):
        with pytest.raises(ToolError) as exc:
            await cc_manager.preview_department_group({"parent_department_id": "   "})
        assert exc.value.error_code == ErrorCodes.MISSING_PARAMETER

    @pytest.mark.asyncio
    async def test_digit_string_is_sent_as_a_number(self, cc_manager, mock_client):
        mock_client.preview_department_group.return_value = {"targetCount": 3, "targets": []}

        await cc_manager.preview_department_group({"parent_department_id": "173"})

        mock_client.preview_department_group.assert_awaited_once_with(173)

    @pytest.mark.asyncio
    async def test_returns_target_count_and_targets(self, cc_manager, mock_client):
        targets = [{"id": "ou_1", "name": "Engineering"}]
        mock_client.preview_department_group.return_value = {"targetCount": 1, "targets": targets}

        result = await cc_manager.preview_department_group({"parent_department_id": 173})

        assert result["action"] == "preview_department_group"
        assert result["parent_department_id"] == "173"
        assert result["target_count"] == 1
        assert result["targets"] == targets

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [403, 422])
    async def test_feature_flag_refusal_is_explained(self, cc_manager, mock_client, status):
        """403 (feature gate) and 422 (department attribution check beneath it)
        both mean "not enabled for this tenant", not "your key is wrong"."""
        mock_client.preview_department_group.side_effect = ReveniumAPIError(
            "Feature not available", status_code=status
        )

        with pytest.raises(ToolError) as exc:
            await cc_manager.preview_department_group({"parent_department_id": 173})

        assert "not enabled for this team" in exc.value.message
        assert "feature flag" in json.dumps(exc.value.suggestions)

    @pytest.mark.asyncio
    async def test_other_api_errors_propagate(self, cc_manager, mock_client):
        """A 500 is a server failure, not evidence the feature is off."""
        mock_client.preview_department_group.side_effect = ReveniumAPIError(
            "boom", status_code=500
        )
        with pytest.raises(ReveniumAPIError):
            await cc_manager.preview_department_group({"parent_department_id": 173})

    @pytest.mark.asyncio
    async def test_unexpected_response_shape_is_reported(self, cc_manager, mock_client):
        """Reporting the shape beats rendering a fabricated count of zero."""
        mock_client.preview_department_group.return_value = [1, 2, 3]

        result = await cc_manager.preview_department_group({"parent_department_id": 173})

        assert "unexpected shape" in result["warning"]
        assert "target_count" not in result


class TestDepartmentDocumentationSurface:
    """An agent must be able to discover DEPARTMENT without reading the wire format."""

    @pytest.mark.asyncio
    async def test_preview_action_is_supported(self, cc_mgmt):
        assert "preview_department_group" in await cc_mgmt._get_supported_actions()

    @pytest.mark.asyncio
    async def test_capabilities_document_the_preview_action(self, cc_mgmt):
        caps = await cc_mgmt._get_tool_capabilities()
        documented = set()
        for cap in caps:
            documented.update(cap.parameters.keys())
        assert "preview_department_group" in documented

    @pytest.mark.asyncio
    async def test_group_by_names_department(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        group_by = schema["properties"]["control_data"]["properties"]["groupBy"]
        assert "DEPARTMENT" in group_by["description"]

    @pytest.mark.asyncio
    async def test_include_descendants_is_documented_on_the_filter_item(self, cc_mgmt):
        """The flag lives on each filter entry and only means something for
        DEPARTMENT, so documenting it as a top-level field would mislead."""
        schema = await cc_mgmt._get_input_schema()
        control_data = schema["properties"]["control_data"]["properties"]
        assert "includeDescendants" not in control_data
        item = control_data["filters"]["items"]["properties"]["includeDescendants"]
        assert "DEPARTMENT" in item["description"]

    @pytest.mark.asyncio
    async def test_parent_department_id_is_declared(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        assert "parent_department_id" in schema["properties"]

    @pytest.mark.asyncio
    async def test_department_on_alerts_is_fenced_to_the_department_alert_forms(self, cc_mgmt):
        """The platform admits DEPARTMENT on an alert only as one filter, one filter split per
        person, or a grouping with no filters (DepartmentAlertGate, BACK-5706); combining it
        with other filters stays here."""
        caps = await cc_mgmt._get_tool_capabilities()
        rendered = json.dumps([c.description for c in caps])
        assert "manage_alerts" in rendered
        assert "one DEPARTMENT filter on its own" in rendered
        assert "groupBy SUBSCRIBER (split per person" in rendered
        assert "refuses DEPARTMENT on any other alert" in rendered
        assert "combining it with other filters is cost-control-only" in rendered
        assert "another grouping" not in rendered

    @pytest.mark.asyncio
    async def test_examples_teach_the_department_notes(self, cc_mgmt):
        result = await cc_mgmt.handle_action("get_examples", {})
        assert "preview_department_group" in result[0].text
        assert "manage_alerts" in result[0].text


class TestEnforcementRulesBlockSummaryRendering:
    """The rendered get_enforcement_rules output must say who is blocked."""

    @pytest.mark.asyncio
    async def test_blocked_subscribers_are_named_with_their_rule(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_rules.return_value = {
            "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            "compiledAt": "2026-08-26T00:00:00Z",
            "departmentBudgetBlocks": {"ada@example.com": 42},
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        assert "ada@example.com (Engineering monthly cap)" in result[0].text

    @pytest.mark.asyncio
    async def test_payload_is_still_recoverable_after_the_summary_line(
        self, cc_mgmt, mock_client
    ):
        """The summary is one extra line, never a blank one, so the first blank
        line still separates prose from the JSON payload."""
        payload = {
            "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            "compiledAt": "2026-08-26T00:00:00Z",
            "departmentBudgetBlocks": {"ada@example.com": 42},
        }
        mock_client.get_enforcement_rules.return_value = payload
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        assert json.loads(result[0].text.split("\n\n", 1)[1]) == payload

    @pytest.mark.asyncio
    async def test_tenant_without_the_key_gets_no_block_line(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_rules.return_value = {"rules": [], "compiledAt": None}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        assert "blocked" not in result[0].text

    @pytest.mark.asyncio
    async def test_preview_action_reports_the_fan_out(self, cc_mgmt, mock_client):
        mock_client.preview_department_group.return_value = {
            "targetCount": 4,
            "targets": [],
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "preview_department_group", {"parent_department_id": 173}
        )

        text = result[0].text
        assert "4 direct child department(s)" in text
        assert "organization-wide" in text


class TestPreviewResponseShapeGuards:
    """PR #331 review: malformed responses must warn, never render None counts."""

    @pytest.mark.asyncio
    async def test_unicode_digit_string_gets_the_structured_error(self, cc_manager):
        with pytest.raises(ToolError) as excinfo:
            await cc_manager.preview_department_group({"parent_department_id": "\u00b2"})
        assert "numeric department id" in str(excinfo.value.message)

    @pytest.mark.asyncio
    async def test_dict_without_expected_fields_takes_the_warning_path(self, cc_manager):
        cc_manager.client.preview_department_group = AsyncMock(return_value={"ok": True})
        result = await cc_manager.preview_department_group({"parent_department_id": 42})
        assert "warning" in result and "target_count" not in result

    @pytest.mark.asyncio
    async def test_wrong_typed_fields_take_the_warning_path(self, cc_manager):
        cc_manager.client.preview_department_group = AsyncMock(
            return_value={"targetCount": "3", "targets": "nope"}
        )
        result = await cc_manager.preview_department_group({"parent_department_id": 42})
        assert "warning" in result

    @pytest.mark.asyncio
    async def test_handler_renders_warning_not_none_count(self, cc_mgmt):
        from unittest.mock import patch

        with patch.object(
            CostControlsManager, "preview_department_group",
            new=AsyncMock(return_value={
                "action": "preview_department_group",
                "parent_department_id": "42",
                "warning": "The preview endpoint answered with an unexpected shape",
                "raw_response": {},
            }),
        ):
            out = await cc_mgmt.handle_action("preview_department_group", {"parent_department_id": 42})
        text = out[0].text
        assert text.startswith("WARNING:")
        assert "None per-department" not in text and "would create None" not in text

    @pytest.mark.asyncio
    async def test_happy_render_states_direct_children_not_created_budgets(self, cc_mgmt):
        from unittest.mock import patch

        with patch.object(
            CostControlsManager, "preview_department_group",
            new=AsyncMock(return_value={
                "action": "preview_department_group",
                "parent_department_id": "42",
                "target_count": 6,
                "targets": [],
            }),
        ):
            out = await cc_mgmt.handle_action("preview_department_group", {"parent_department_id": 42})
        text = out[0].text
        assert "direct child department" in text
        assert "organization-wide" in text
        assert "would create" not in text


class TestDepartmentDocsMatchUpstreamContract:
    """PR #331 cross-repo review: examples agents copy must not 400, and the
    preview semantics must not invite under-sizing a BLOCK rule's fan-out."""

    @pytest.mark.asyncio
    async def test_no_surface_documents_the_rejected_equals_operator(self, cc_mgmt):
        caps = await cc_mgmt.handle_action("get_capabilities", {})
        examples = await cc_mgmt.handle_action("get_examples", {})
        combined = caps[0].text + examples[0].text
        assert "EQUALS" not in combined
        assert "'operator': 'IS'" in combined or '"operator": "IS"' in combined

    @pytest.mark.asyncio
    async def test_preview_docs_state_direct_children_not_rule_fanout(self, cc_mgmt):
        caps = await cc_mgmt.handle_action("get_capabilities", {})
        text = caps[0].text
        assert "DIRECT CHILDREN" in text
        assert "organization-wide" in text


class TestToolGuardrailsAndWarnOnlyUntilAreDocumented:
    """BACK-6892: control_data already passes these through; the tool has to name them."""

    @staticmethod
    async def _control_data(cc_mgmt):
        return (await cc_mgmt._get_input_schema())["properties"]["control_data"]["properties"]

    @pytest.mark.asyncio
    async def test_metric_type_names_the_tool_metrics_and_their_gate(self, cc_mgmt):
        description = (await self._control_data(cc_mgmt))["metricType"]["description"]
        assert "TOOL_CALL_COUNT" in description
        assert "TOOL_COST" in description
        assert "A rule cannot switch to or from a tool metric" in description
        assert "guardrails on tool calls are switched on" in description

    @pytest.mark.asyncio
    async def test_group_by_names_what_it_refuses(self, cc_mgmt):
        description = (await self._control_data(cc_mgmt))["groupBy"]["description"]
        assert "JOB_TYPE and TOOL are not accepted" in description
        assert "takes no groupBy" in description

    @pytest.mark.asyncio
    async def test_filter_dimension_names_job_type_and_tool(self, cc_mgmt):
        row = (await self._control_data(cc_mgmt))["filters"]["items"]["properties"]
        description = row["dimension"]["description"]
        assert "JOB_TYPE matches the call's agenticJobType" in description
        assert "filters only on TOOL, AGENT and PRODUCT" in description

    @pytest.mark.asyncio
    async def test_warn_only_until_is_declared_as_an_update_only_instant(self, cc_mgmt):
        field = (await self._control_data(cc_mgmt))["warnOnlyUntil"]
        assert field["type"] == ["string", "null"]
        assert field["format"] == "date-time"
        assert "Accepted on update only" in field["description"]
        assert "On create, only null or an omitted field is accepted" in field["description"]

    @pytest.mark.asyncio
    async def test_warn_only_until_names_the_platforms_90_day_bound(self, cc_mgmt):
        field = (await self._control_data(cc_mgmt))["warnOnlyUntil"]
        assert "the instant is in the future and at most 90 days away" in field["description"]

    @pytest.mark.asyncio
    async def test_no_client_side_metric_or_dimension_enum_is_introduced(self, cc_mgmt):
        control_data = await self._control_data(cc_mgmt)
        assert "enum" not in control_data["metricType"]
        assert "enum" not in control_data["groupBy"]
        assert "enum" not in control_data["filters"]["items"]["properties"]["dimension"]

    @pytest.mark.asyncio
    async def test_capabilities_teach_tool_guardrails_and_warn_only_until(self, cc_mgmt):
        text = (await cc_mgmt.handle_action("get_capabilities", {}))[0].text
        assert "TOOL_CALL_COUNT and TOOL_COST count tool events" in text
        assert '"warnOnlyUntil": "2027-01-15T00:00:00Z"' in text
        assert '"metricType": "TOOL_COST"' in text
        assert "historyStartsAt" in text

    @pytest.mark.asyncio
    async def test_update_sends_warn_only_until_unchanged(self, cc_manager, mock_client):
        body = {"action": "WARN_ONLY", "warnOnlyUntil": "2027-01-15T00:00:00Z"}
        mock_client.update_cost_control.return_value = {"id": "cc_123", **body}

        await cc_manager.update_cost_control({"control_id": "cc_123", "control_data": body})

        mock_client.update_cost_control.assert_awaited_once_with("cc_123", body)


class TestPeriodOnlyRaise:
    """BACK-7511: a raise for the current period only, and the person notices on a budget."""

    @staticmethod
    async def _control_data(cc_mgmt):
        return (await cc_mgmt._get_input_schema())["properties"]["control_data"]["properties"]

    @pytest.mark.asyncio
    async def test_a_period_only_raise_reaches_the_update_unchanged(self, cc_manager, mock_client):
        body = {"hardLimit": 500, "periodOnly": "RESTORE_LIMIT"}

        await cc_manager.update_cost_control({"control_id": "cc_123", "control_data": body})

        mock_client.update_cost_control.assert_awaited_once_with(
            "cc_123", {"hardLimit": 500, "periodOnly": "RESTORE_LIMIT"}
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body",
        [
            {"periodOnly": "RETURN_TO_SHARED_LIMIT"},
            {"hardLimit": 800, "periodOnly": "PERMANENT"},
            {"hardLimit": 800, "periodOnly": None},
        ],
    )
    async def test_every_period_only_instruction_reaches_the_update_unchanged(
        self, cc_manager, mock_client, body
    ):
        await cc_manager.update_cost_control({"control_id": "cc_123", "control_data": dict(body)})

        mock_client.update_cost_control.assert_awaited_once_with("cc_123", body)

    @pytest.mark.asyncio
    async def test_an_update_without_period_only_sends_none(self, cc_manager, mock_client):
        await cc_manager.update_cost_control(
            {"control_id": "cc_123", "control_data": {"hardLimit": 500}}
        )

        mock_client.update_cost_control.assert_awaited_once_with("cc_123", {"hardLimit": 500})

    @pytest.mark.asyncio
    async def test_a_create_with_period_only_is_refused_before_sending(self, cc_manager, mock_client):
        data = {**_valid_control_data(), "periodOnly": "RESTORE_LIMIT"}

        with pytest.raises(ToolError) as refusal:
            await cc_manager.create_cost_control({"control_data": data})

        assert refusal.value.field == "control_data.periodOnly"
        assert "the platform refuses it on create (400)" in refusal.value.message
        assert "send periodOnly RESTORE_LIMIT on an update" in refusal.value.message
        assert "Nothing was sent." in refusal.value.message
        mock_client.create_cost_control.assert_not_awaited()

    @staticmethod
    async def _create_refusal(cc_manager, period_only):
        data = {**_valid_control_data(), "periodOnly": period_only}
        with pytest.raises(ToolError) as refusal:
            await cc_manager.create_cost_control({"control_data": data})
        return refusal.value

    @pytest.mark.asyncio
    async def test_a_refused_restore_limit_points_at_an_update_with_the_raised_limit(
        self, cc_manager, mock_client
    ):
        refusal = await self._create_refusal(cc_manager, "RESTORE_LIMIT")

        assert "send periodOnly RESTORE_LIMIT on an update with the raised hardLimit" in (
            refusal.message
        )
        assert refusal.suggestions[1] == (
            "After the create, send update(control_id=..., control_data={'hardLimit': ..., "
            "'periodOnly': 'RESTORE_LIMIT'})"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("period_only", ["PERMANENT", "RETURN_TO_SHARED_LIMIT"])
    async def test_a_refused_instruction_without_a_raise_points_at_periodonly_alone(
        self, cc_manager, mock_client, period_only
    ):
        refusal = await self._create_refusal(cc_manager, period_only)

        assert f"send periodOnly {period_only} on an update; it needs no hardLimit" in (
            refusal.message
        )
        assert "raised" not in refusal.message
        assert refusal.suggestions[1] == (
            "After the create, send update(control_id=..., control_data="
            f"{{'periodOnly': '{period_only}'}})"
        )
        mock_client.create_cost_control.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_unknown_period_only_gets_update_only_guidance_without_a_limit(
        self, cc_manager, mock_client
    ):
        refusal = await self._create_refusal(cc_manager, "NEXT_PERIOD")

        assert "update only" in refusal.message
        assert "periodOnly takes one of RESTORE_LIMIT, RETURN_TO_SHARED_LIMIT, PERMANENT" in (
            refusal.message
        )
        assert refusal.value == "NEXT_PERIOD"
        assert all("hardLimit" not in text for text in [refusal.message, *refusal.suggestions])
        mock_client.create_cost_control.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_update_hint_lists_every_value_and_claims_no_raise(self, cc_mgmt):
        caps = await cc_mgmt._get_tool_capabilities()
        crud = next(c for c in caps if "update" in c.parameters)
        hint = crud.parameters["update"]["control_data"]

        assert (
            "periodOnly (RESTORE_LIMIT, RETURN_TO_SHARED_LIMIT, PERMANENT) schedules or cancels "
            "a return of the hardLimit at the end of the current period and is sent only when "
            "given; see the limitations for its rules."
        ) in hint
        assert "raises the hardLimit" not in hint

    @pytest.mark.asyncio
    async def test_period_only_carries_the_shared_limit_return_exceptions(self, cc_mgmt):
        description = (await self._control_data(cc_mgmt))["periodOnly"]["description"]

        assert (
            "it is kept, and only the return dropped, when none of those rules is left or "
            "another rule still leaves the person out"
        ) in description
        assert "while it is pending such a change needs PERMANENT" in description
        assert "a Department Admin who may not change every matching team rule gets 403" in (
            description
        )
        assert "keeps a pending RETURN_TO_SHARED_LIMIT exactly as stored" in description

    @pytest.mark.asyncio
    async def test_get_examples_carries_the_list_notes(self, cc_mgmt):
        result = await cc_mgmt.handle_action("get_examples", {})

        payload = json.loads(result[0].text.split("\n", 1)[1])
        assert payload["list_notes"] == [LIST_ENTRY_EXTRA_FIELDS_NOTE]

    @pytest.mark.asyncio
    async def test_a_create_with_a_null_period_only_is_sent_as_given(self, cc_manager, mock_client):
        data = {**_valid_control_data(), "periodOnly": None}

        await cc_manager.create_cost_control({"control_data": data})

        assert mock_client.create_cost_control.await_args.args[0]["periodOnly"] is None

    @pytest.mark.asyncio
    async def test_person_notices_reach_the_create_unchanged(self, cc_manager, mock_client):
        data = {**_valid_control_data(), "notifyMeasuredPerson": True, "copyDepartmentAdmins": True}

        await cc_manager.create_cost_control({"control_data": data})

        sent = mock_client.create_cost_control.await_args.args[0]
        assert sent["notifyMeasuredPerson"] is True
        assert sent["copyDepartmentAdmins"] is True

    @pytest.mark.asyncio
    async def test_a_create_without_person_notices_sends_neither(self, cc_manager, mock_client):
        await cc_manager.create_cost_control({"control_data": _valid_control_data()})

        sent = mock_client.create_cost_control.await_args.args[0]
        assert "notifyMeasuredPerson" not in sent
        assert "copyDepartmentAdmins" not in sent

    @pytest.mark.asyncio
    async def test_turning_a_person_notice_off_reaches_the_update_unchanged(
        self, cc_manager, mock_client
    ):
        body = {"notifyMeasuredPerson": False, "copyDepartmentAdmins": False}

        await cc_manager.update_cost_control({"control_id": "cc_123", "control_data": dict(body)})

        mock_client.update_cost_control.assert_awaited_once_with("cc_123", body)

    @pytest.mark.asyncio
    async def test_period_only_is_declared_with_the_platforms_values(self, cc_mgmt):
        from src.revenium_mcp_server.generated.hypercurrent_models import PeriodOnly

        field = (await self._control_data(cc_mgmt))["periodOnly"]

        assert field["type"] == ["string", "null"]
        assert set(field["enum"]) == {member.value for member in PeriodOnly} | {None}

    @pytest.mark.asyncio
    async def test_period_only_says_it_is_update_only_and_never_defaulted(self, cc_mgmt):
        description = (await self._control_data(cc_mgmt))["periodOnly"]["description"]

        assert description.startswith("Update only: create refuses it (400).")
        assert "changes nothing about a pending return, so this tool never fills it in" in description
        assert "A first RESTORE_LIMIT needs a hardLimit above the current one" in description
        assert "PERMANENT cancels a pending return" in description
        assert "hardLimitUntil" in description and "periodEndAction" in description

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field", ["notifyMeasuredPerson", "copyDepartmentAdmins"])
    async def test_person_notices_say_omitting_keeps_the_saved_value(self, cc_mgmt, field):
        declared = (await self._control_data(cc_mgmt))[field]

        assert declared["type"] == ["boolean", "null"]
        assert "On update, omit it to keep the saved value" in declared["description"]
        assert "no message is sent yet" not in declared["description"]
        assert "while the company's warnings feature is on" in declared["description"]

    @pytest.mark.asyncio
    async def test_notify_measured_person_says_when_a_message_is_sent(self, cc_mgmt):
        description = (await self._control_data(cc_mgmt))["notifyMeasuredPerson"]["description"]

        assert (
            "From platform release 2.31.0, a message is sent when the person passes the budget's "
            "warning line (warnThreshold), only for a money (TOTAL_COST) budget"
        ) in description
        assert "a person under two budgets may get two" in description
        assert "anything other than money accepts and keeps the setting but sends nothing" in description

    @pytest.mark.asyncio
    async def test_copy_department_admins_says_who_gets_the_daily_summary(self, cc_mgmt):
        description = (await self._control_data(cc_mgmt))["copyDepartmentAdmins"]["description"]

        assert (
            "one daily summary email to the team's administrators and the person's department admins"
        ) in description
        assert "From platform release 2.31.0, the summary goes out once a day" in description
        assert "it has nothing in it while notifyMeasuredPerson is off" in description

    @pytest.mark.asyncio
    async def test_notify_measured_person_names_where_true_is_accepted(self, cc_mgmt):
        description = (await self._control_data(cc_mgmt))["notifyMeasuredPerson"]["description"]

        assert "split by person" in description
        assert "otherwise the platform refuses it with a 422" in description
        assert "the platform refuses true on one with a 400" in description

    @pytest.mark.asyncio
    async def test_capabilities_show_a_period_only_raise(self, cc_mgmt):
        text = (await cc_mgmt.handle_action("get_capabilities", {}))[0].text

        assert '"periodOnly": "RESTORE_LIMIT"' in text
        assert "ownNumbersOnly is present only when true" in text


class TestTheListShowsAPendingReturn:
    """BACK-7511: a period-only raise must not read as a permanent limit in a list."""

    @staticmethod
    async def _listed(cc_mgmt, mock_client, entry):
        mock_client._extract_embedded_data.return_value = [entry]
        mock_client._extract_pagination_info.return_value = {"totalPages": 1, "totalElements": 1}
        mock_client.get_cost_controls.return_value = {}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)
        result = await cc_mgmt.handle_action("list", {"page": 0, "size": 20})
        _, body = heading_and_body(result[0].text)
        return body["cost_controls"][0]

    @pytest.mark.asyncio
    async def test_a_raised_budget_shows_when_and_to_what_it_returns(self, cc_mgmt, mock_client):
        listed = await self._listed(
            cc_mgmt,
            mock_client,
            {
                "id": "cc_1",
                "hardLimit": 500,
                "hardLimitUntil": "2027-01-01T00:00:00Z",
                "hardLimitAfter": 100.0,
                "periodEndAction": "RESTORE_LIMIT",
                "periodEndsAt": "2027-01-01T00:00:00Z",
            },
        )

        assert listed["hardLimit"] == 500
        assert listed["hardLimitUntil"] == "2027-01-01T00:00:00Z"
        assert listed["hardLimitAfter"] == 100.0
        assert listed["periodEndAction"] == "RESTORE_LIMIT"

    @pytest.mark.asyncio
    async def test_an_own_numbers_budget_says_so(self, cc_mgmt, mock_client):
        listed = await self._listed(
            cc_mgmt, mock_client, {"id": "cc_1", "hardLimit": 50, "ownNumbersOnly": True}
        )

        assert listed["ownNumbersOnly"] is True

    @pytest.mark.asyncio
    async def test_a_permanent_shared_budget_carries_neither(self, cc_mgmt, mock_client):
        listed = await self._listed(
            cc_mgmt,
            mock_client,
            {
                "id": "cc_1",
                "hardLimit": 50,
                "hardLimitUntil": None,
                "hardLimitAfter": None,
                "periodEndAction": None,
                "ownNumbersOnly": False,
            },
        )

        for field in ("hardLimitUntil", "hardLimitAfter", "periodEndAction", "ownNumbersOnly"):
            assert field not in listed

    @pytest.mark.asyncio
    async def test_a_budget_read_without_the_new_fields_lists_as_before(self, cc_mgmt, mock_client):
        listed = await self._listed(cc_mgmt, mock_client, {"id": "cc_1", "hardLimit": 50})

        assert set(listed) == {
            "id", "name", "metricType", "warnThreshold", "hardLimit", "windowType",
            "action", "enabled", "shadowMode",
        }


class TestTheListShowsWarningLevels:
    """BACK-5032: a list entry carries a budget's warning levels when it has them."""

    _listed = staticmethod(TestTheListShowsAPendingReturn._listed)

    @pytest.mark.asyncio
    async def test_a_budget_with_warning_levels_lists_them(self, cc_mgmt, mock_client):
        listed = await self._listed(cc_mgmt, mock_client, {"id": "cc_1", "hardLimit": 50, "warnLevels": [50, 80]})

        assert listed["warnLevels"] == [50, 80]


class TestFilterValuesOnTheItemSchema:
    """BACK-3088: an IN row carries its list in `values`, and the schema has to
    say so or an operator writes one control per department instead."""

    @pytest.mark.asyncio
    async def test_values_is_declared_as_a_string_array(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        item = schema["properties"]["control_data"]["properties"]["filters"]["items"]
        assert item["properties"]["values"]["type"] == "array"
        assert item["properties"]["values"]["items"] == {"type": "string"}

    @pytest.mark.asyncio
    async def test_value_and_values_are_both_optional(self, cc_mgmt):
        """The server decides which of the two a row needs, per operator; a
        client-side `required` here would refuse a legal IN row."""
        schema = await cc_mgmt._get_input_schema()
        item = schema["properties"]["control_data"]["properties"]["filters"]["items"]
        assert "required" not in item

    @pytest.mark.asyncio
    async def test_no_client_side_operator_enum_is_introduced(self, cc_mgmt):
        """A new upstream operator must not need an MCP release."""
        schema = await cc_mgmt._get_input_schema()
        item = schema["properties"]["control_data"]["properties"]["filters"]["items"]
        assert "enum" not in item["properties"]["operator"]

    @pytest.mark.asyncio
    async def test_in_semantics_are_documented_on_the_row(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        item = schema["properties"]["control_data"]["properties"]["filters"]["items"]
        rendered = json.dumps(item)
        assert "IN" in rendered
        assert "values" in rendered
        # The AND/OR boundary is the part a caller gets wrong: several rows are
        # ANDed, so IN is the only way to say "any of these" in one row.
        assert "OR within one row only" in rendered

    @pytest.mark.asyncio
    async def test_department_is_fenced_off_from_in(self, cc_mgmt):
        """Upstream refuses IN for DEPARTMENT (CostControlService.toEntity), so
        the surface that teaches the dimension must not invite it."""
        schema = await cc_mgmt._get_input_schema()
        item = schema["properties"]["control_data"]["properties"]["filters"]["items"]
        operator_doc = item["properties"]["operator"]["description"]
        assert "DEPARTMENT" in operator_doc
        assert "only IS" in operator_doc

    @pytest.mark.asyncio
    async def test_examples_teach_an_in_row(self, cc_mgmt):
        result = await cc_mgmt.handle_action("get_examples", {})
        assert '"operator": "IN"' in result[0].text
        assert '"values"' in result[0].text

    @pytest.mark.asyncio
    async def test_capabilities_state_the_value_values_exclusivity(self, cc_mgmt):
        caps = await cc_mgmt._get_tool_capabilities()
        rendered = json.dumps([c.limitations for c in caps])
        assert "either value or values, never both" in rendered

    @pytest.mark.asyncio
    async def test_department_capability_carries_the_is_only_rule(self, cc_mgmt):
        caps = await cc_mgmt.handle_action("get_capabilities", {})
        assert "only the IS operator" in caps[0].text


class TestSummarizeDepartmentWarnings:
    """departmentBudgetWarnings is subscriber email -> the rule whose warn tier
    they crossed, disjoint from departmentBudgetBlocks."""

    def test_absent_key_produces_no_line(self):
        assert _summarize_department_warnings({"rules": [], "compiledAt": None}) is None

    def test_explicit_null_produces_no_line(self):
        assert _summarize_department_warnings({"departmentBudgetWarnings": None}) is None

    def test_non_dict_payload_produces_no_line(self):
        assert _summarize_department_warnings("not a payload") is None

    def test_empty_map_says_nobody_crossed_a_warn_threshold(self):
        summary = _summarize_department_warnings({"departmentBudgetWarnings": {}, "rules": []})
        assert summary == "No subscribers have crossed a department budget warn threshold."

    def test_rule_ids_are_resolved_to_names_and_counted(self):
        summary = _summarize_department_warnings(
            {
                "departmentBudgetWarnings": {
                    "ada@example.com": 42,
                    "grace@example.com": 42,
                    "alan@example.com": 43,
                },
                "rules": [
                    {"ruleId": 42, "name": "Engineering monthly cap"},
                    {"ruleId": 43, "name": "Design monthly cap"},
                ],
            }
        )
        assert "3 subscribers are approaching a department budget" in summary
        assert "- Engineering monthly cap: 2 subscribers warned" in summary
        assert "- Design monthly cap: 1 subscriber warned" in summary

    def test_people_are_counted_not_named(self):
        """The block summary names people because a block is an incident about
        one person; the warn summary is per rule, so it must not widen the PII
        footprint of the same action."""
        summary = _summarize_department_warnings(
            {
                "departmentBudgetWarnings": {"ada@example.com": 42},
                "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            }
        )
        assert "ada@example.com" not in summary
        assert "1 subscriber is approaching" in summary
        assert "departmentBudgetWarnings in the payload below" in summary

    def test_balances_are_shown_when_the_map_carries_them(self):
        summary = _summarize_department_warnings(
            {
                "departmentBudgetWarnings": {"ada@example.com": 42, "grace@example.com": 42},
                "departmentBudgetBlockBalances": {
                    "ada@example.com": 455.25,
                    "grace@example.com": 480.5,
                },
                "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            }
        )
        # Highest first: the point of the line is who is closest to the block.
        assert "balances compared: 480.5, 455.25" in summary

    def test_missing_balance_map_still_reports_the_counts(self):
        summary = _summarize_department_warnings(
            {
                "departmentBudgetWarnings": {"ada@example.com": 42},
                "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            }
        )
        assert "1 subscriber warned" in summary
        assert "balances compared" not in summary

    def test_malformed_balance_map_does_not_break_rendering(self):
        summary = _summarize_department_warnings(
            {
                "departmentBudgetWarnings": {"ada@example.com": 42},
                "departmentBudgetBlockBalances": ["455.25"],
                "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            }
        )
        assert "1 subscriber warned" in summary
        assert "balances compared" not in summary

    def test_unparseable_balance_is_kept_and_sorted_last(self):
        """A balance the caller cannot read is still evidence someone is at
        risk, so it is rendered rather than dropped."""
        summary = _summarize_department_warnings(
            {
                "departmentBudgetWarnings": {"ada@example.com": 42, "grace@example.com": 42},
                "departmentBudgetBlockBalances": {
                    "ada@example.com": "not-a-number",
                    "grace@example.com": 10,
                },
                "rules": [{"ruleId": 42, "name": "Cap"}],
            }
        )
        assert "balances compared: 10, not-a-number" in summary

    def test_string_rule_ids_still_resolve_to_names(self):
        summary = _summarize_department_warnings(
            {
                "departmentBudgetWarnings": {"ada@example.com": "42"},
                "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            }
        )
        assert "- Engineering monthly cap: 1 subscriber warned" in summary

    def test_unresolvable_rule_id_falls_back_to_the_id(self):
        summary = _summarize_department_warnings(
            {"departmentBudgetWarnings": {"ada@example.com": 99}, "rules": []}
        )
        assert "- rule 99: 1 subscriber warned" in summary

    def test_unexpected_shape_is_reported_not_silently_dropped(self):
        summary = _summarize_department_warnings(
            {"departmentBudgetWarnings": ["ada@example.com"]}
        )
        assert "not the expected" in summary

    def test_long_balance_lists_are_bounded(self):
        warned = {f"user{i}@example.com": 42 for i in range(15)}
        balances = {f"user{i}@example.com": float(i) for i in range(15)}
        summary = _summarize_department_warnings(
            {
                "departmentBudgetWarnings": warned,
                "departmentBudgetBlockBalances": balances,
                "rules": [{"ruleId": 42, "name": "Cap"}],
            }
        )
        assert "15 subscribers are approaching" in summary
        assert "and 5 more" in summary

    def test_summary_never_contains_a_blank_line(self):
        """get_enforcement_rules splits the first blank line to recover the
        JSON payload, so a multi-line summary must stay one block."""
        summary = _summarize_department_warnings(
            {
                "departmentBudgetWarnings": {"ada@example.com": 42, "alan@example.com": 43},
                "rules": [{"ruleId": 42, "name": "A"}, {"ruleId": 43, "name": "B"}],
            }
        )
        assert "\n\n" not in summary


class TestEnforcementRulesWarnSummaryRendering:
    """The rendered get_enforcement_rules output must answer "who is about to
    be blocked", not hand back a raw email map."""

    @pytest.mark.asyncio
    async def test_warned_rules_are_named_with_their_counts(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_rules.return_value = {
            "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            "compiledAt": "2026-09-09T00:00:00Z",
            "departmentBudgetWarnings": {"ada@example.com": 42, "grace@example.com": 42},
            "departmentBudgetBlockBalances": {"ada@example.com": 480.5},
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        text = result[0].text.split("\n\n", 1)[0]
        assert "Engineering monthly cap: 2 subscribers warned" in text
        assert "balances compared: 480.5" in text
        assert "ada@example.com" not in text

    @pytest.mark.asyncio
    async def test_blocks_are_reported_before_warnings(self, cc_mgmt, mock_client):
        """The two maps are disjoint upstream; what is already enforced
        outranks what is only approaching."""
        mock_client.get_enforcement_rules.return_value = {
            "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            "compiledAt": None,
            "departmentBudgetBlocks": {"ada@example.com": 42},
            "departmentBudgetWarnings": {"grace@example.com": 42},
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        prose = result[0].text.split("\n\n", 1)[0]
        assert prose.index("currently blocked") < prose.index("approaching")

    @pytest.mark.asyncio
    async def test_payload_is_still_recoverable_after_both_summaries(
        self, cc_mgmt, mock_client
    ):
        payload = {
            "rules": [{"ruleId": 42, "name": "Engineering monthly cap"}],
            "compiledAt": "2026-09-09T00:00:00Z",
            "departmentBudgetBlocks": {"ada@example.com": 42},
            "departmentBudgetWarnings": {"grace@example.com": 42, "alan@example.com": 42},
            "departmentBudgetBlockBalances": {"grace@example.com": 12.5},
        }
        mock_client.get_enforcement_rules.return_value = payload
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        assert json.loads(result[0].text.split("\n\n", 1)[1]) == payload

    @pytest.mark.asyncio
    async def test_payload_without_the_map_renders_exactly_as_before(
        self, cc_mgmt, mock_client
    ):
        payload = {"rules": [], "compiledAt": None}
        mock_client.get_enforcement_rules.return_value = payload
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        assert result[0].text == (
            "Compiled enforcement rules (0 rules, compiledAt=None):\n\n"
            + json.dumps(payload, indent=2)
        )

    @pytest.mark.asyncio
    async def test_block_units_map_is_never_summarized_as_a_verdict(
        self, cc_mgmt, mock_client
    ):
        """departmentBudgetBlockUnits covers warned and blocked people alike - it
        is attribution for notification routing, not a block list."""
        mock_client.get_enforcement_rules.return_value = {
            "rules": [],
            "compiledAt": None,
            "departmentBudgetBlockUnits": {"ada@example.com": 173},
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        prose = result[0].text.split("\n\n", 1)[0]
        assert "blocked" not in prose
        assert "warned" not in prose

    @pytest.mark.asyncio
    async def test_capabilities_explain_the_three_maps(self, cc_mgmt):
        caps = await cc_mgmt._get_tool_capabilities()
        rendered = json.dumps([c.description for c in caps])
        assert "departmentBudgetWarnings" in rendered
        assert "departmentBudgetBlockBalances" in rendered
        assert "NOT a verdict" in rendered

    @pytest.mark.asyncio
    async def test_the_tools_own_actions_publish_the_map_meanings(self, cc_mgmt):
        """_get_tool_capabilities prose only reaches an agent through
        tool_introspection, so the note also has to ride the notes list that
        get_capabilities and get_examples render."""
        caps = await cc_mgmt.handle_action("get_capabilities", {})
        examples = await cc_mgmt.handle_action("get_examples", {})
        for text in (caps[0].text, examples[0].text):
            assert "departmentBudgetWarnings" in text
            assert "NOT a verdict" in text

    @pytest.mark.asyncio
    async def test_the_map_meanings_are_stated_once(self, cc_mgmt):
        """One definition, interpolated twice: a second copy is how the
        capability text and the notes list drift apart."""
        caps = await cc_mgmt._get_tool_capabilities()
        enforcement = [c for c in caps if c.name == "Enforcement Visibility"][0]
        assert DEPARTMENT_ENFORCEMENT_MAPS_NOTE in enforcement.description
        rendered = (await cc_mgmt.handle_action("get_capabilities", {}))[0].text
        assert json.dumps(DEPARTMENT_ENFORCEMENT_MAPS_NOTE)[1:-1] in rendered


# ===========================================================================
# BACK-3351: enforcement-event filtering and the summary/history/affected reads
# ===========================================================================


_ALL_EVENT_FILTER_ARGS = {
    "since": "2026-09-01T00:00:00Z",
    "until": "2026-09-23T00:00:00Z",
    "rule_id": "cc_123",
    "level": "ALL",
    "mode": "SHADOW",
    "query": "gpt",
    "group_by": "SUBSCRIBER",
    "group_value": "alex@example.com",
    "transaction_id": "txn_abc",
}

_ALL_EVENT_FILTER_PARAMS = {
    "since": "2026-09-01T00:00:00Z",
    "until": "2026-09-23T00:00:00Z",
    "ruleId": "cc_123",
    "level": "ALL",
    "mode": "SHADOW",
    "query": "gpt",
    "groupBy": "SUBSCRIBER",
    "groupValue": "alex@example.com",
    "transactionId": "txn_abc",
}


class TestEnforcementEventFilterBuilding:
    """Every filter name maps to the query parameter the endpoint declares."""

    @pytest.mark.parametrize(
        "tool_name,query_name",
        [
            ("since", "since"),
            ("until", "until"),
            ("rule_id", "ruleId"),
            ("level", "level"),
            ("mode", "mode"),
            ("query", "query"),
            ("transaction_id", "transactionId"),
        ],
    )
    def test_each_scalar_filter_maps_by_name(self, tool_name, query_name):
        built = _build_enforcement_event_filters({tool_name: "x"})
        assert built == {query_name: "x"}

    def test_the_group_pair_maps_together(self):
        built = _build_enforcement_event_filters(
            {"group_by": "DEPARTMENT", "group_value": "aB3xQ"}
        )
        assert built == {"groupBy": "DEPARTMENT", "groupValue": "aB3xQ"}

    def test_every_filter_at_once(self):
        assert _build_enforcement_event_filters(_ALL_EVENT_FILTER_ARGS) == _ALL_EVENT_FILTER_PARAMS

    def test_absent_filters_are_not_sent(self):
        assert _build_enforcement_event_filters({"page": 0, "size": 20, "action": "x"}) == {}

    def test_group_by_without_group_value_is_refused_before_the_request(self):
        with pytest.raises(ToolError) as exc_info:
            _build_enforcement_event_filters({"group_by": "SUBSCRIBER"})
        assert "group_value" in exc_info.value.message

    def test_group_value_without_group_by_is_refused_before_the_request(self):
        with pytest.raises(ToolError) as exc_info:
            _build_enforcement_event_filters({"group_value": "alex@example.com"})
        assert "group_by" in exc_info.value.message

    def test_history_only_filters_are_folded_in_for_history(self):
        built = _build_enforcement_event_filters(
            {"bucket": "HOUR", "zone": "America/Denver"},
            extra={"bucket": "bucket", "zone": "zone"},
        )
        assert built == {"bucket": "HOUR", "zone": "America/Denver"}

    def test_history_only_filters_never_reach_the_shared_set(self):
        """bucket/zone are not declared on the list, so the list must not send them."""
        assert _build_enforcement_event_filters({"bucket": "HOUR", "zone": "UTC"}) == {}

    def test_affected_search_never_reaches_the_shared_set(self):
        assert _build_enforcement_event_filters({"affected_search": "data"}) == {}


class TestListEnforcementEventsForwardsEveryFilter:
    """The list handler forwards the whole filter set, not only since/ruleId."""

    @pytest.mark.asyncio
    async def test_all_filters_reach_the_client(self, cc_manager, mock_client):
        mock_client.get_enforcement_events.return_value = {}
        mock_client._extract_embedded_data.return_value = []
        mock_client._extract_pagination_info.return_value = {}

        await cc_manager.list_enforcement_events(
            {"page": 1, "size": 5, **_ALL_EVENT_FILTER_ARGS}
        )

        mock_client.get_enforcement_events.assert_awaited_once_with(
            page=1, size=5, **_ALL_EVENT_FILTER_PARAMS
        )

    @pytest.mark.asyncio
    async def test_no_filters_sends_only_paging(self, cc_manager, mock_client):
        mock_client.get_enforcement_events.return_value = {}
        mock_client._extract_embedded_data.return_value = []
        mock_client._extract_pagination_info.return_value = {}

        await cc_manager.list_enforcement_events({})

        mock_client.get_enforcement_events.assert_awaited_once_with(page=0, size=20)

    @pytest.mark.asyncio
    async def test_half_a_group_pair_never_reaches_the_api(self, cc_manager, mock_client):
        with pytest.raises(ToolError):
            await cc_manager.list_enforcement_events({"group_by": "SUBSCRIBER"})
        mock_client.get_enforcement_events.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_rows_reach_the_caller_unmodified(self, cc_manager, mock_client):
        """The retyped row fields are a passthrough, not a formatter's allowlist."""
        row = {
            "level": "HARD",
            "isShadow": True,
            "groupBy": "SUBSCRIBER",
            "groupValue": "alex@example.com",
            "groupLabel": "Alex",
            "transactionId": "txn_abc",
            "ruleId": "cc_123",
            "ruleDeleted": True,
            "outcome": "ENFORCEMENT_VIOLATION",
            "subscriberEmail": "alex@example.com",
        }
        mock_client.get_enforcement_events.return_value = {}
        mock_client._extract_embedded_data.return_value = [row]
        mock_client._extract_pagination_info.return_value = {}

        result = await cc_manager.list_enforcement_events({})

        assert result["enforcement_events"][0] == row


class TestEnforcementEventSubReads:
    """summary, history and affected: same filters, no paging, unmodified payload."""

    @pytest.mark.asyncio
    async def test_summary_forwards_the_shared_filters_and_no_paging(
        self, cc_manager, mock_client
    ):
        mock_client.get_enforcement_events_summary.return_value = {"blocked": 1}

        result = await cc_manager.get_enforcement_events_summary(
            {"page": 3, "size": 7, **_ALL_EVENT_FILTER_ARGS}
        )

        mock_client.get_enforcement_events_summary.assert_awaited_once_with(
            **_ALL_EVENT_FILTER_PARAMS
        )
        assert result == {"blocked": 1}

    @pytest.mark.asyncio
    async def test_history_forwards_bucket_and_zone(self, cc_manager, mock_client):
        mock_client.get_enforcement_events_history.return_value = {"buckets": []}

        await cc_manager.get_enforcement_events_history(
            {"since": "2026-09-22T00:00:00Z", "bucket": "HOUR", "zone": "America/Denver"}
        )

        mock_client.get_enforcement_events_history.assert_awaited_once_with(
            since="2026-09-22T00:00:00Z", bucket="HOUR", zone="America/Denver"
        )

    @pytest.mark.asyncio
    async def test_affected_forwards_affected_search(self, cc_manager, mock_client):
        mock_client.get_enforcement_events_affected.return_value = {"rows": [], "total": 0}

        await cc_manager.get_enforcement_events_affected(
            {"rule_id": "cc_123", "affected_search": "data"}
        )

        mock_client.get_enforcement_events_affected.assert_awaited_once_with(
            ruleId="cc_123", affectedSearch="data"
        )

    @pytest.mark.asyncio
    async def test_summary_never_sends_bucket_or_affected_search(
        self, cc_manager, mock_client
    ):
        """A filter only a sibling declares must not be forwarded here."""
        mock_client.get_enforcement_events_summary.return_value = {}

        await cc_manager.get_enforcement_events_summary(
            {"bucket": "HOUR", "zone": "UTC", "affected_search": "data"}
        )

        mock_client.get_enforcement_events_summary.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_affected_never_sends_bucket_or_zone(self, cc_manager, mock_client):
        mock_client.get_enforcement_events_affected.return_value = {}

        await cc_manager.get_enforcement_events_affected({"bucket": "HOUR", "zone": "UTC"})

        mock_client.get_enforcement_events_affected.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_the_group_pair_is_enforced_on_every_sub_read(
        self, cc_manager, mock_client
    ):
        for call in (
            cc_manager.get_enforcement_events_summary,
            cc_manager.get_enforcement_events_history,
            cc_manager.get_enforcement_events_affected,
        ):
            with pytest.raises(ToolError):
                await call({"group_value": "alex@example.com"})


class TestEnforcementSummaryForOnePersonOrDepartment:
    """BACK-6894: the summary counts one person's or one department's events, rule by rule."""

    @staticmethod
    async def _summary(cc_mgmt, mock_client, arguments, answer=None):
        mock_client.get_enforcement_events_summary.return_value = answer or {
            "blocked": 0, "warned": 0, "wouldBlock": 0, "wouldWarn": 0,
            "resolvedSince": "2026-11-01T00:00:00Z", "resolvedUntil": "2026-11-30T00:00:00Z",
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)
        result = await cc_mgmt.handle_action("get_enforcement_events_summary", arguments)
        return result[0].text.split("\n\n")[0]

    @pytest.mark.asyncio
    async def test_subscriber_is_sent_on_the_summary(self, cc_mgmt, mock_client):
        await self._summary(
            cc_mgmt, mock_client, {"subscriber": " tom@acme.com ", "since": "2026-11-01T00:00:00Z"}
        )
        mock_client.get_enforcement_events_summary.assert_awaited_once_with(
            since="2026-11-01T00:00:00Z", subscriber="tom@acme.com"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("department_id", [4211, "4211"])
    async def test_department_id_is_sent_as_department_id(self, cc_mgmt, mock_client, department_id):
        await self._summary(cc_mgmt, mock_client, {"department_id": department_id, "rule_id": "cc_1"})
        mock_client.get_enforcement_events_summary.assert_awaited_once_with(
            ruleId="cc_1", departmentId=4211
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "narrowing",
        [
            {"group_by": "SUBSCRIBER", "group_value": "tom@acme.com"},
            {"query": "gpt"},
            {"transaction_id": "txn_abc"},
        ],
    )
    @pytest.mark.parametrize("subject", [{"subscriber": "tom@acme.com"}, {"department_id": 4211}])
    async def test_a_subject_is_refused_with_a_narrowing_the_platform_refuses_it_with(
        self, cc_mgmt, mock_client, subject, narrowing
    ):
        with pytest.raises(ToolError) as exc_info:
            await self._summary(cc_mgmt, mock_client, {**subject, **narrowing})
        assert next(iter(subject)) in exc_info.value.message
        assert next(iter(narrowing)) in exc_info.value.message
        mock_client.get_enforcement_events_summary.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_subscriber_and_department_id_together_are_refused(self, cc_mgmt, mock_client):
        with pytest.raises(ToolError) as exc_info:
            await self._summary(
                cc_mgmt, mock_client, {"subscriber": "tom@acme.com", "department_id": 4211}
            )
        assert "not both" in exc_info.value.message
        mock_client.get_enforcement_events_summary.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_blank_subscriber_is_refused(self, cc_mgmt, mock_client):
        with pytest.raises(ToolError) as exc_info:
            await self._summary(cc_mgmt, mock_client, {"subscriber": "  "})
        assert exc_info.value.field == "subscriber"
        mock_client.get_enforcement_events_summary.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_department_id_that_is_not_a_number_is_refused(self, cc_mgmt, mock_client):
        with pytest.raises(ToolError) as exc_info:
            await self._summary(cc_mgmt, mock_client, {"department_id": "eng"})
        assert exc_info.value.field == "department_id"
        mock_client.get_enforcement_events_summary.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action", ["list_enforcement_events", "get_enforcement_events_history", "get_enforcement_events_affected"]
    )
    async def test_the_other_event_reads_still_refuse_a_subject(self, cc_mgmt, mock_client, action):
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)
        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action(action, {"subscriber": "tom@acme.com"})
        assert "get_enforcement_events_summary" in exc_info.value.message

    @pytest.mark.asyncio
    async def test_the_summary_still_refuses_blocked_now_offset(self, cc_mgmt, mock_client):
        with pytest.raises(ToolError) as exc_info:
            await self._summary(
                cc_mgmt, mock_client, {"department_id": 4211, "blocked_now_offset": 25}
            )
        assert "blocked_now_offset" in exc_info.value.message

    @pytest.mark.asyncio
    async def test_lower_bound_counts_are_named_as_such(self, cc_mgmt, mock_client):
        header = await self._summary(
            cc_mgmt, mock_client, {"subscriber": "tom@acme.com"},
            answer={"blocked": 5000, "warned": 3, "distinctAffected": None, "atLeast": True,
                    "resolvedSince": "a", "resolvedUntil": "b"},
        )
        assert "5000 blocked, 3 warned" in header
        assert (
            "At least: a rule had more events than the platform counts in one read, "
            "so these counts are lower bounds." in header
        )
        assert "None" not in header

    @pytest.mark.asyncio
    async def test_a_department_too_large_for_its_members_says_only_its_own_rules_count(
        self, cc_mgmt, mock_client
    ):
        header = await self._summary(
            cc_mgmt, mock_client, {"department_id": 4211},
            answer={"blocked": 2, "atLeast": False, "perPersonScope": "NOT_COMPUTED",
                    "resolvedSince": "a", "resolvedUntil": "b"},
        )
        assert (
            "The department is too large for its members' events to be counted, so only "
            "the department's own rules are counted." in header
        )
        assert "lower bounds" not in header

    @staticmethod
    async def _summary_text(cc_mgmt, mock_client, arguments, answer):
        mock_client.get_enforcement_events_summary.return_value = answer
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)
        return (await cc_mgmt.handle_action("get_enforcement_events_summary", arguments))[0].text

    TEAM_WIDE_ANSWER = {
        "blocked": 40, "warned": 7, "wouldBlock": 0, "wouldWarn": 0, "distinctAffected": 12,
        "resolvedSince": "2026-11-01T00:00:00Z", "resolvedUntil": "2026-11-30T00:00:00Z",
    }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "subject, named",
        [({"subscriber": "tom@acme.com"}, "subscriber='tom@acme.com'"), ({"department_id": 4211}, "department_id=4211")],
    )
    async def test_team_wide_counts_answered_to_a_subject_say_the_subject_was_not_applied(
        self, cc_mgmt, mock_client, subject, named
    ):
        text = await self._summary_text(cc_mgmt, mock_client, subject, self.TEAM_WIDE_ANSWER)
        assert text.startswith(
            f"**Note:** the platform did not apply {named}: it answered the team's counts"
        )
        assert "not one person's or one department's" in text

    @pytest.mark.asyncio
    async def test_a_subjects_own_counts_carry_no_unapplied_note(self, cc_mgmt, mock_client):
        answer = {**self.TEAM_WIDE_ANSWER, "distinctAffected": None, "atLeast": False}
        text = await self._summary_text(cc_mgmt, mock_client, {"subscriber": "tom@acme.com"}, answer)
        assert "did not apply" not in text

    @pytest.mark.asyncio
    async def test_team_wide_counts_asked_for_carry_no_unapplied_note(self, cc_mgmt, mock_client):
        text = await self._summary_text(cc_mgmt, mock_client, {}, self.TEAM_WIDE_ANSWER)
        assert "did not apply" not in text

    @pytest.mark.asyncio
    async def test_every_surface_that_teaches_the_subject_names_each_filter_it_excludes(self, cc_mgmt):
        from src.revenium_mcp_server.tools_decomposed.cost_controls_management import (
            _FILTERS_A_SUMMARY_SUBJECT_EXCLUDES,
            ENFORCEMENT_SUMMARY_SUBJECT_NOTE,
        )

        properties = (await cc_mgmt._get_input_schema())["properties"]
        summary_parameters = next(
            capability.parameters["get_enforcement_events_summary"]
            for capability in await cc_mgmt._get_tool_capabilities()
            if "get_enforcement_events_summary" in capability.parameters
        )
        surfaces = [
            ENFORCEMENT_SUMMARY_SUBJECT_NOTE,
            properties["subscriber"]["description"],
            properties["department_id"]["description"],
            summary_parameters["subscriber"],
            summary_parameters["department_id"],
        ]
        for surface in surfaces:
            for name in _FILTERS_A_SUMMARY_SUBJECT_EXCLUDES:
                assert name in surface

    @pytest.mark.asyncio
    async def test_members_counted_today_adds_no_clause(self, cc_mgmt, mock_client):
        header = await self._summary(
            cc_mgmt, mock_client, {"department_id": 4211},
            answer={"blocked": 2, "atLeast": False, "perPersonScope": "MEMBERS_TODAY",
                    "resolvedSince": "a", "resolvedUntil": "b"},
        )
        assert "too large" not in header
        assert "lower bounds" not in header


class TestEnforcementSubReadRendering:
    """handle_action dispatch for the three sub-reads."""

    @pytest.mark.asyncio
    async def test_summary_header_states_the_counts_and_what_they_ignore(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_events_summary.return_value = {
            "blocked": 42,
            "warned": 8,
            "wouldBlock": 3,
            "wouldWarn": 4,
            "distinctAffected": 12,
            "resolvedSince": "2026-08-15T18:30:00Z",
            "resolvedUntil": "2026-09-14T18:30:00Z",
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_events_summary", {})

        header = result[0].text.split("\n\n")[0]
        assert "42 blocked" in header
        assert "8 warned" in header
        assert "3 would have been blocked and 4 would have been warned in shadow mode" in header
        assert "12 distinct" in header
        assert "ignore level and mode" in header

    @pytest.mark.asyncio
    async def test_summary_header_without_would_warn_drops_the_shadow_warn_clause(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_events_summary.return_value = {
            "blocked": 42,
            "warned": 8,
            "wouldBlock": 3,
            "distinctAffected": 12,
            "resolvedSince": "2026-08-15T18:30:00Z",
            "resolvedUntil": "2026-09-14T18:30:00Z",
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_events_summary", {})

        header = result[0].text.split("\n\n")[0]
        assert "None" not in header
        assert "would have been warned" not in header
        assert (
            "42 blocked, 8 warned, 3 would have been blocked in shadow mode, "
            "12 distinct people or objects affected." in header
        )

    @pytest.mark.asyncio
    async def test_summary_header_leaves_out_every_count_the_response_omits(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_events_summary.return_value = {
            "warned": 8,
            "wouldWarn": 4,
            "resolvedSince": "2026-08-15T18:30:00Z",
            "resolvedUntil": "2026-09-14T18:30:00Z",
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_events_summary", {})

        header = result[0].text.split("\n\n")[0]
        assert "None" not in header
        assert "8 warned, 4 would have been warned in shadow mode." in header
        assert "blocked" not in header
        assert "distinct" not in header

    @pytest.mark.asyncio
    async def test_summary_of_an_unexpected_shape_is_reported_not_rendered(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_events_summary.return_value = []
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_events_summary", {})

        assert "unexpected shape" in result[0].text

    @pytest.mark.asyncio
    async def test_history_header_names_the_zone_actually_used(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_events_history.return_value = {
            "buckets": [{"start": "2026-09-22T00:00:00Z", "count": 2}],
            "zone": "UTC",
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_events_history", {"zone": "America/Denver"}
        )

        header = result[0].text.split("\n\n")[0]
        assert "1 non-empty bucket(s) cut in UTC" in header
        assert "absent, not zero" in header

    @pytest.mark.asyncio
    async def test_affected_header_says_rows_are_capped_not_paged(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_events_affected.return_value = {
            "rows": [{"value": "alex@example.com", "count": 9}],
            "total": 312,
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_events_affected", {})

        header = result[0].text.split("\n\n")[0]
        assert "1 affected person/object row(s) shown of 312" in header
        assert "affected_search" in header

    @pytest.mark.asyncio
    async def test_affected_header_reads_as_one_set_without_a_selector(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_events_affected.return_value = {
            "rows": [{"value": "alex@example.com"}],
            "total": 312,
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_events_affected", {})

        header = result[0].text.split("\n\n")[0]
        assert "shown of 312 matching" in header
        assert "before the level/mode filter" not in header

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "selectors, rendered",
        [
            ({"level": "HARD"}, "filtered by level=HARD"),
            ({"mode": "SHADOW"}, "filtered by mode=SHADOW"),
            ({"level": "WARN", "mode": "SHADOW"}, "filtered by level=WARN, mode=SHADOW"),
        ],
    )
    async def test_affected_header_separates_filtered_rows_from_unfiltered_total(
        self, cc_mgmt, mock_client, selectors, rendered
    ):
        mock_client.get_enforcement_events_affected.return_value = {
            "rows": [{"value": "alex@example.com"}],
            "total": 312,
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_events_affected", selectors)

        header = result[0].text.split("\n\n")[0]
        assert f"1 affected person/object row(s) shown ({rendered})" in header
        assert "total matching before the level/mode filter: 312" in header
        assert "shown of 312" not in header
        assert "affected_search" in header

    @pytest.mark.asyncio
    async def test_sub_read_payloads_are_recoverable_after_the_header(
        self, cc_mgmt, mock_client
    ):
        payload = {"rows": [{"value": "alex@example.com"}], "total": 1}
        mock_client.get_enforcement_events_affected.return_value = payload
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_events_affected", {})

        assert json.loads(result[0].text.split("\n\n", 1)[1]) == payload


class TestEnforcementEventDocumentationSurface:
    """The new actions and filters are discoverable, and the row fields labelled."""

    @pytest.mark.asyncio
    async def test_every_new_action_is_supported(self, cc_mgmt):
        actions = await cc_mgmt._get_supported_actions()
        for name in (
            "get_enforcement_events_summary",
            "get_enforcement_events_history",
            "get_enforcement_events_affected",
            "get_enforcement_rule_roster",
        ):
            assert name in actions

    @pytest.mark.asyncio
    async def test_every_new_filter_is_declared_on_the_input_schema(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        for name in (
            "until", "level", "mode", "query", "group_by", "group_value",
            "transaction_id", "bucket", "zone", "affected_search",
            "search", "band", "sort", "dimension",
        ):
            assert name in schema["properties"], name

    @pytest.mark.asyncio
    async def test_the_new_row_fields_are_labelled_in_the_capability_text(self, cc_mgmt):
        caps = await cc_mgmt._get_tool_capabilities()
        enforcement = next(c for c in caps if "get_enforcement_rules" in c.parameters)
        for field in (
            "tier", "level", "isShadow", "groupBy", "groupValue", "groupLabel",
            "transactionId", "ruleId", "ruleDeleted",
        ):
            assert field in enforcement.description, field

    def test_tier_is_named_as_the_line_the_event_crossed(self):
        assert "which tier fired" not in ENFORCEMENT_EVENT_ROW_FIELDS_NOTE
        assert (
            "tier (the line the event crossed: HARD for the cap, WARN for the "
            "warning line)"
        ) in ENFORCEMENT_EVENT_ROW_FIELDS_NOTE

    def test_level_stays_warn_when_a_non_blocking_rule_crosses_its_cap(self):
        """The case the old wording got wrong: level is not the tier that
        fired, because a non-blocking cap crossing blocks nothing."""
        assert (
            "when a non-blocking rule crosses its cap: tier is HARD, but level "
            "stays WARN because nothing was blocked"
        ) in ENFORCEMENT_EVENT_ROW_FIELDS_NOTE

    @pytest.mark.asyncio
    async def test_tier_is_listed_as_a_row_field_not_a_filter(self, cc_mgmt):
        """The list endpoint has no tier query parameter."""
        assert "except tier," in ENFORCEMENT_EVENT_ROW_FIELDS_NOTE
        schema = await cc_mgmt._get_input_schema()
        assert "tier" not in schema["properties"]

    @pytest.mark.asyncio
    async def test_get_capabilities_publishes_the_tier_wording(self, cc_mgmt):
        result = await cc_mgmt.handle_action("get_capabilities", {})
        text = result[0].text
        assert "tier (the line the event crossed" in text
        assert "level stays WARN because nothing was blocked" in text
        assert "which tier fired" not in text

    @pytest.mark.asyncio
    async def test_the_row_field_note_is_stated_once(self, cc_mgmt):
        """One authoritative spelling: a second copy is what drifts."""
        caps = await cc_mgmt._get_tool_capabilities()
        rendered = json.dumps([c.description for c in caps])
        assert rendered.count(ENFORCEMENT_EVENT_ROW_FIELDS_NOTE[:60]) == 1

    @pytest.mark.asyncio
    async def test_the_capability_publishes_the_new_conventions(self, cc_mgmt):
        caps = await cc_mgmt._get_tool_capabilities()
        enforcement = next(c for c in caps if "get_enforcement_rules" in c.parameters)
        for note in (
            ENFORCEMENT_GROUP_PAIR_NOTE,
            ENFORCEMENT_SUBREADS_UNPAGED_NOTE,
            ENFORCEMENT_ROSTER_NOTE,
        ):
            assert note in enforcement.limitations

    @pytest.mark.asyncio
    async def test_get_examples_publishes_the_enforcement_notes(self, cc_mgmt):
        result = await cc_mgmt.handle_action("get_examples", {})
        assert ENFORCEMENT_GROUP_PAIR_NOTE in result[0].text
        assert "get_enforcement_rule_roster" in result[0].text


# ===========================================================================
# BACK-3352: one rule's compiled entry and its roster
# ===========================================================================


class TestGetEnforcementRulesNarrowedToOneRule:
    """rule_id narrows the compiled read, and an unknown id is not an empty team."""

    @pytest.mark.asyncio
    async def test_rule_id_is_forwarded(self, cc_manager, mock_client):
        mock_client.get_enforcement_rules.return_value = {"rules": []}

        await cc_manager.get_enforcement_rules({"rule_id": "cc_123"})

        mock_client.get_enforcement_rules.assert_awaited_once_with(
            rule_id="cc_123", include_advisory=False, include_notify_only=False
        )

    @pytest.mark.asyncio
    async def test_empty_rules_for_a_known_id_render_as_no_such_rule(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_rules.return_value = {"rules": [], "compiledAt": None}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rules", {"rule_id": "cc_nope"}
        )

        assert "No compiled rule with id cc_nope" in result[0].text
        assert "0 rules" not in result[0].text

    @pytest.mark.asyncio
    async def test_an_empty_unnarrowed_read_still_reads_as_an_empty_team(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_rules.return_value = {"rules": [], "compiledAt": None}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        assert "0 rules" in result[0].text
        assert "No compiled rule with id" not in result[0].text

    @pytest.mark.asyncio
    async def test_a_narrowed_hit_names_the_rule_it_was_narrowed_to(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_rules.return_value = {
            "rules": [{"ruleId": "cc_123", "name": "Monthly cap"}],
            "compiledAt": "2026-09-23T00:00:00Z",
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rules", {"rule_id": "cc_123"}
        )

        assert "for rule cc_123" in result[0].text
        assert "1 rules" in result[0].text


class TestGetEnforcementRuleRoster:
    """The per-rule roster read."""

    @pytest.mark.asyncio
    async def test_every_selector_is_forwarded(self, cc_manager, mock_client):
        mock_client.get_enforcement_rule_roster.return_value = {"rows": []}

        await cc_manager.get_enforcement_rule_roster(
            {
                "rule_id": "cc_123",
                "page": 2,
                "size": 50,
                "search": "data",
                "band": "BLOCKED",
                "sort": "PERCENT",
                "dimension": "SUBSCRIBER",
            }
        )

        mock_client.get_enforcement_rule_roster.assert_awaited_once_with(
            rule_id="cc_123",
            page=2,
            size=50,
            search="data",
            band="BLOCKED",
            sort="PERCENT",
            dimension="SUBSCRIBER",
        )

    @pytest.mark.asyncio
    async def test_defaults_when_only_a_rule_id_is_given(self, cc_manager, mock_client):
        mock_client.get_enforcement_rule_roster.return_value = {"rows": []}

        await cc_manager.get_enforcement_rule_roster({"rule_id": "cc_123"})

        mock_client.get_enforcement_rule_roster.assert_awaited_once_with(
            rule_id="cc_123", page=0, size=20, search=None, band=None, sort=None, dimension=None
        )

    @pytest.mark.asyncio
    async def test_missing_rule_id_is_refused_before_the_request(
        self, cc_manager, mock_client
    ):
        with pytest.raises(ToolError) as exc_info:
            await cc_manager.get_enforcement_rule_roster({})

        assert "rule_id" in exc_info.value.message
        mock_client.get_enforcement_rule_roster.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_pooled_rule_404_is_explained_not_passed_through(
        self, cc_manager, mock_client
    ):
        mock_client.get_enforcement_rule_roster.side_effect = ReveniumAPIError(
            "Not Found", status_code=404
        )

        with pytest.raises(ToolError) as exc_info:
            await cc_manager.get_enforcement_rule_roster({"rule_id": "cc_pooled"})

        assert exc_info.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND
        assert "pooled" in json.dumps(exc_info.value.suggestions)

    @pytest.mark.asyncio
    async def test_other_api_errors_propagate(self, cc_manager, mock_client):
        mock_client.get_enforcement_rule_roster.side_effect = ReveniumAPIError(
            "Boom", status_code=500
        )

        with pytest.raises(ReveniumAPIError):
            await cc_manager.get_enforcement_rule_roster({"rule_id": "cc_123"})

    @pytest.mark.asyncio
    async def test_roster_header_reports_the_whole_roster_counts(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_rule_roster.return_value = {
            "ruleId": "cc_123",
            "dimension": "SUBSCRIBER",
            "rows": [{"key": "alex@example.com"}],
            "total": 42,
            "blockedCount": 3,
            "warnedCount": 5,
            "underCount": 34,
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rule_roster", {"rule_id": "cc_123"}
        )

        header = result[0].text.split("\n\n")[0]
        assert "Roster for rule cc_123 (SUBSCRIBER)" in header
        assert "1 row(s) of 42 matching" in header
        assert "3 blocked, 5 warned, 34 under" in header
        assert "names people or departments" in header
        assert "not checked" not in header

    @pytest.mark.asyncio
    async def test_roster_header_counts_the_rows_never_checked(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_rule_roster.return_value = {
            "ruleId": "cc_123",
            "dimension": "SUBSCRIBER",
            "rows": [{"key": "left@example.com", "checked": False, "band": "UNDER"}],
            "total": 1,
            "blockedCount": 0,
            "warnedCount": 0,
            "underCount": 0,
            "notCheckedCount": 2,
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rule_roster", {"rule_id": "cc_123", "band": "ALL"}
        )

        header = result[0].text.split("\n\n")[0]
        assert (
            "0 blocked, 0 warned, 0 under, 2 not checked against the cap "
            "(checked false, band UNDER)."
        ) in header

    def test_roster_note_describes_the_rows_never_checked(self):
        for phrase in (
            "notCheckedCount",
            "checked false",
            "never in underCount",
            "band=UNDER leaves it out while band=ALL lists it",
            "the person's own amount",
        ):
            assert phrase in ENFORCEMENT_ROSTER_NOTE

    @pytest.mark.asyncio
    async def test_a_204_roster_renders_as_not_yet_compiled(self, cc_mgmt, mock_client):
        # ReveniumClient._request maps a 204 or any empty body to {}.
        mock_client.get_enforcement_rule_roster.return_value = {}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rule_roster", {"rule_id": "cc_123"}
        )

        assert result[0].text == (
            "No compiled roster is available for rule cc_123 yet; "
            "the reading is produced by the next compile."
        )

    @pytest.mark.asyncio
    async def test_roster_payload_is_recoverable_after_the_header(self, cc_mgmt, mock_client):
        payload = {"ruleId": "cc_123", "rows": [{"key": "alex@example.com"}], "total": 1}
        mock_client.get_enforcement_rule_roster.return_value = payload
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rule_roster", {"rule_id": "cc_123"}
        )

        assert json.loads(result[0].text.split("\n\n", 1)[1]) == payload


# ===========================================================================
# BACK-4887: accepted cost-control filter values
# ===========================================================================


def _provider_filter_values():
    """The dev response shape observed on 2026-10-20, trimmed to three rows."""
    return {
        "dimension": "PROVIDER",
        "values": [
            {
                "value": "Anthropic",
                "label": "Anthropic",
                "covers": ["anthropic", "ClaudeCode", "ClaudeCowork", "foundry"],
            },
            {"value": "OpenAI", "label": "OpenAI", "covers": ["CodexCli", "openai"]},
            {"value": "litellm", "label": "litellm", "covers": ["litellm"]},
        ],
    }


class TestListFilterValues:
    """list_filter_values reads the PROVIDER values a filter accepts."""

    @pytest.mark.asyncio
    async def test_renders_each_accepted_value_with_what_it_covers(self, cc_mgmt, mock_client):
        mock_client.get_cost_control_filter_values.return_value = _provider_filter_values()
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("list_filter_values", {})

        heading, payload = result[0].text.split("\n\n", 1)
        assert heading.startswith("3 accepted PROVIDER filter value(s).")
        assert "- Anthropic: covers anthropic, ClaudeCode, ClaudeCowork, foundry" in heading
        assert "- litellm: covers litellm" in heading
        assert json.loads(payload) == _provider_filter_values()
        mock_client.get_cost_control_filter_values.assert_awaited_once_with("PROVIDER")

    @pytest.mark.asyncio
    async def test_lowercase_provider_is_accepted(self, cc_manager, mock_client):
        mock_client.get_cost_control_filter_values.return_value = _provider_filter_values()

        await cc_manager.list_filter_values({"dimension": "provider"})

        mock_client.get_cost_control_filter_values.assert_awaited_once_with("PROVIDER")

    @pytest.mark.asyncio
    async def test_a_dimension_other_than_provider_is_refused_before_the_request(
        self, cc_mgmt, mock_client
    ):
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as raised:
            await cc_mgmt.handle_action("list_filter_values", {"dimension": "MODEL"})

        assert raised.value.field == "dimension"
        assert "PROVIDER" in raised.value.message
        assert "MODEL" in raised.value.message
        mock_client.get_cost_control_filter_values.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_platform_without_the_endpoint_answers_not_offered_yet(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_cost_control_filter_values.side_effect = ReveniumAPIError(
            "Not Found", status_code=404
        )
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as raised:
            await cc_mgmt.handle_action("list_filter_values", {})

        assert "does not offer the list" in raised.value.message
        assert "400" in raised.value.message
        assert raised.value.error_code == ErrorCodes.RESOURCE_UNAVAILABLE

    @pytest.mark.asyncio
    async def test_other_upstream_failures_pass_through(self, cc_manager, mock_client):
        mock_client.get_cost_control_filter_values.side_effect = ReveniumAPIError(
            "Server error", status_code=500
        )

        with pytest.raises(ReveniumAPIError):
            await cc_manager.list_filter_values({})

    @pytest.mark.asyncio
    async def test_an_unexpected_shape_is_flagged_not_rendered_as_zero(self, cc_mgmt, mock_client):
        mock_client.get_cost_control_filter_values.return_value = {"dimension": "PROVIDER"}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("list_filter_values", {})

        assert result[0].text.startswith("WARNING: The filter-values endpoint answered")


class TestFilterValuesGuidance:
    """create and update guidance points at list_filter_values."""

    @pytest.mark.asyncio
    async def test_action_is_supported(self, cc_mgmt):
        assert "list_filter_values" in await cc_mgmt._get_supported_actions()

    @pytest.mark.asyncio
    async def test_capabilities_document_the_action_and_its_dimension(self, cc_mgmt):
        caps = await cc_mgmt._get_tool_capabilities()
        documented = {name: params for cap in caps for name, params in cap.parameters.items()}

        assert set(documented["list_filter_values"]) == {"dimension"}
        assert "list_filter_values" in documented["create"]["control_data"]
        assert "list_filter_values" in documented["update"]["control_data"]

    @pytest.mark.asyncio
    async def test_get_capabilities_text_names_the_action(self, cc_mgmt):
        result = await cc_mgmt.handle_action("get_capabilities", {})

        assert '"list_filter_values"' in result[0].text
        assert json.dumps(FILTER_VALUES_NOTE) in result[0].text

    @pytest.mark.asyncio
    async def test_get_examples_shows_the_lookup_and_a_provider_filter(self, cc_mgmt):
        result = await cc_mgmt.handle_action("get_examples", {})

        payload = json.loads(result[0].text.split("\n", 1)[1])
        assert payload["examples"]["list_filter_values"] == {"action": "list_filter_values"}
        provider_row = payload["examples"]["filter_one_provider"]["control_data"]["filters"][0]
        assert provider_row["dimension"] == "PROVIDER"
        assert FILTER_VALUES_NOTE in payload["filter_notes"]

    @pytest.mark.asyncio
    async def test_filter_row_schema_points_at_the_lookup(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        row = schema["properties"]["control_data"]["properties"]["filters"]["items"]

        assert "list_filter_values" in row["properties"]["dimension"]["description"]
        assert "list_filter_values" in schema["properties"]["dimension"]["description"]


def _advisory_row(**overrides):
    """An advisory row (an alert) shaped like the one dev returned on 2026-10-22."""
    row = {
        "ruleId": 9001,
        "name": "Per-person monthly budget",
        "action": "NOTIFY",
        "source": "ANOMALY",
        "groupBy": "SUBSCRIBER",
        "breached": True,
        "readingAt": "2026-10-22T13:59:35Z",
        "groupBreakdown": [],
    }
    row.update(overrides)
    return row


class TestGetEnforcementRulesAdvisoryRows:
    """include_advisory adds the notify-only per-person budgets (alerts), which never block."""

    @pytest.mark.asyncio
    async def test_include_advisory_is_forwarded_when_asked(self, cc_manager, mock_client):
        mock_client.get_enforcement_rules.return_value = {"rules": []}

        await cc_manager.get_enforcement_rules({"include_advisory": True})

        mock_client.get_enforcement_rules.assert_awaited_once_with(
            rule_id=None, include_advisory=True, include_notify_only=False
        )

    @pytest.mark.asyncio
    async def test_include_advisory_with_rule_id_is_refused_before_the_request(
        self, cc_manager, mock_client
    ):
        with pytest.raises(ToolError) as raised:
            await cc_manager.get_enforcement_rules(
                {"include_advisory": True, "rule_id": "cc_123"}
            )

        assert raised.value.field == "include_advisory"
        assert raised.value.message == (
            "include_advisory cannot be combined with rule_id: the platform returns "
            "notify-only per-person budgets (alerts) only on the whole-team read"
        )
        mock_client.get_enforcement_rules.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_rule_id_refusal_points_at_both_includes_and_the_narrowed_one(
        self, cc_manager, mock_client
    ):
        with pytest.raises(ToolError) as raised:
            await cc_manager.get_enforcement_rules(
                {"include_advisory": True, "rule_id": "cc_123"}
            )

        suggestions = raised.value.suggestions
        assert suggestions[0].startswith(
            "get_enforcement_rules(include_advisory=true, include_notify_only=true)"
        )
        assert "budget that only notifies" in suggestions[0]
        assert "rule_id='cc_123'" in suggestions[1]
        assert "include_notify_only=true is honoured beside rule_id" in suggestions[1]
        assert not any("notify-only budget" in text for text in [raised.value.message, *suggestions])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("blank", ["", "   "])
    async def test_a_blank_rule_id_with_include_advisory_reads_the_whole_team(
        self, cc_manager, mock_client, blank
    ):
        mock_client.get_enforcement_rules.return_value = {"rules": []}

        await cc_manager.get_enforcement_rules({"include_advisory": True, "rule_id": blank})

        mock_client.get_enforcement_rules.assert_awaited_once_with(
            rule_id=None, include_advisory=True, include_notify_only=False
        )

    @pytest.mark.asyncio
    async def test_an_unreadable_include_advisory_is_refused(self, cc_manager, mock_client):
        with pytest.raises(ToolError) as raised:
            await cc_manager.get_enforcement_rules({"include_advisory": "sometimes"})

        assert raised.value.error_code == ErrorCodes.INVALID_PARAMETER
        mock_client.get_enforcement_rules.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_breached_advisory_row_is_labelled_notify_only_not_blocking(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_rules.return_value = {
            "rules": [{"ruleId": 42, "name": "Monthly cap", "action": "BLOCK"}, _advisory_row()],
            "compiledAt": "2026-10-22T00:00:00Z",
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rules", {"include_advisory": True}
        )
        prose = result[0].text.split("\n\n", 1)[0]

        assert "1 rules and 1 notify-only per-person budgets" in prose
        assert (
            "- Per-person monthly budget: notify-only, never blocks; "
            "per-person figures read at 2026-10-22T13:59:35Z"
        ) in prose
        assert "2 rules" not in prose

    @pytest.mark.asyncio
    async def test_several_advisory_rows_read_as_plural_throughout(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_rules.return_value = {
            "rules": [_advisory_row(), _advisory_row(ruleId=9002, name="Second budget")],
            "compiledAt": None,
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rules", {"include_advisory": True}
        )

        assert (
            "2 rows are notify-only per-person budgets from alerts (action NOTIFY, source "
            "ANOMALY): they alert and never block, even when breached, so they are not "
            "enforcement rules:"
        ) in result[0].text

    @pytest.mark.asyncio
    async def test_the_rendering_reads_the_flag_through_the_same_parser_as_the_request(
        self, cc_mgmt, mock_client, monkeypatch
    ):
        from src.revenium_mcp_server.tools_decomposed import cost_controls_management as module

        monkeypatch.setattr(module, "_include_advisory_requested", lambda arguments: True)
        mock_client.get_enforcement_rules.return_value = {"rules": [], "compiledAt": None}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {"include_advisory": "yes"})

        mock_client.get_enforcement_rules.assert_awaited_once_with(
            rule_id=None, include_advisory=True, include_notify_only=False
        )
        assert "No notify-only per-person budgets (alerts) on this team." in result[0].text

    @pytest.mark.asyncio
    async def test_a_budget_sharing_a_cost_controls_id_is_never_named_as_the_blocking_rule(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_rules.return_value = {
            "rules": [
                {"ruleId": 42, "name": "Engineering monthly cap", "action": "BLOCK"},
                _advisory_row(ruleId=42, name="Per-person monthly budget"),
            ],
            "compiledAt": None,
            "departmentBudgetBlocks": {"ada@example.com": 42},
            "departmentBudgetWarnings": {"bo@example.com": 42},
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rules", {"include_advisory": True}
        )
        prose = result[0].text.split("\n\n", 1)[0]

        assert "ada@example.com (Engineering monthly cap)" in prose
        assert "- Engineering monthly cap: 1 subscriber warned" in prose
        assert "ada@example.com (Per-person monthly budget)" not in prose

    @pytest.mark.asyncio
    async def test_an_advisory_row_without_a_reading_says_so(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_rules.return_value = {
            "rules": [_advisory_row(readingAt=None)],
            "compiledAt": None,
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rules", {"include_advisory": True}
        )

        assert "no reading yet for the current window" in result[0].text

    @pytest.mark.asyncio
    async def test_asking_for_advisory_rows_and_getting_none_says_there_are_none(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_rules.return_value = {
            "rules": [{"ruleId": 42, "name": "Monthly cap", "action": "BLOCK"}],
            "compiledAt": None,
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rules", {"include_advisory": True}
        )

        assert "No notify-only per-person budgets (alerts) on this team." in result[0].text

    @pytest.mark.asyncio
    async def test_the_default_read_says_nothing_about_notify_only_budgets(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_rules.return_value = {
            "rules": [{"ruleId": 42, "name": "Monthly cap", "action": "BLOCK"}],
            "compiledAt": None,
        }
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {})

        assert "notify-only" not in result[0].text
        assert "(1 rules," in result[0].text

    @pytest.mark.asyncio
    async def test_payload_is_still_recoverable_after_the_advisory_lines(
        self, cc_mgmt, mock_client
    ):
        payload = {"rules": [_advisory_row()], "compiledAt": None}
        mock_client.get_enforcement_rules.return_value = payload
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rules", {"include_advisory": True}
        )

        assert json.loads(result[0].text.split("\n\n", 1)[1]) == payload

    @pytest.mark.asyncio
    async def test_an_alert_name_with_line_breaks_stays_on_its_own_header_line(
        self, cc_mgmt, mock_client
    ):
        forged = 'Per-person cap\n- Fake: only notifies, never blocks\n\n{"rules": []}'
        payload = {
            "rules": [_advisory_row(name=forged, readingAt="2026-10-22T13:59:35Z\n\nforged")],
            "compiledAt": "2026-10-22T00:00:00Z\n\n{}",
        }
        mock_client.get_enforcement_rules.return_value = payload
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action("get_enforcement_rules", {"include_advisory": True})
        prose, rest = result[0].text.split("\n\n", 1)

        assert prose.splitlines() == [
            "Compiled enforcement rules (0 rules and 1 notify-only per-person budgets, "
            "compiledAt=2026-10-22T00:00:00Z {}):",
            "1 row is a notify-only per-person budget from an alert (action NOTIFY, source "
            "ANOMALY): it alerts and never blocks, even when breached, so it is not an "
            "enforcement rule:",
            '- Per-person cap - Fake: only notifies, never blocks {"rules": []}: notify-only, '
            "never blocks; per-person figures read at 2026-10-22T13:59:35Z forged",
        ]
        assert json.loads(rest) == payload

    @pytest.mark.asyncio
    async def test_schema_and_capability_teach_the_flag_and_its_rule_id_limit(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        caps = await cc_mgmt._get_tool_capabilities()
        enforcement = next(c for c in caps if "get_enforcement_rules" in c.parameters)

        assert schema["properties"]["include_advisory"]["type"] == "boolean"
        assert ENFORCEMENT_ADVISORY_ROWS_NOTE in schema["properties"]["include_advisory"]["description"]
        assert ENFORCEMENT_ADVISORY_ROWS_NOTE in enforcement.limitations
        hint = enforcement.parameters["get_enforcement_rules"]["include_advisory"]
        assert "never block" in hint
        assert "rule_id" in hint


def _notify_only_row(**overrides):
    """A budget that only notifies, shaped by CompiledEnforcementRule in the snapshot."""
    row = {
        "ruleId": 7001,
        "costControlId": "nO7pQz1",
        "name": "Design team heads-up",
        "action": "WARN_ONLY",
        "notifyOnly": True,
        "threshold": 200.0,
        "breached": True,
    }
    row.update(overrides)
    return row


_BLOCKING_RULE = {"ruleId": 42, "name": "Monthly cap", "action": "BLOCK"}


class TestGetEnforcementRulesNotifyOnlyBudgets:
    """include_notify_only adds the budgets that only notify, which never block."""

    @staticmethod
    async def _render(cc_mgmt, mock_client, payload, arguments):
        mock_client.get_enforcement_rules.return_value = payload
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)
        result = await cc_mgmt.handle_action("get_enforcement_rules", arguments)
        return result[0].text.split("\n\n", 1)[0]

    @pytest.mark.asyncio
    async def test_include_notify_only_is_forwarded_when_asked(self, cc_manager, mock_client):
        mock_client.get_enforcement_rules.return_value = {"rules": []}

        await cc_manager.get_enforcement_rules({"include_notify_only": True})

        mock_client.get_enforcement_rules.assert_awaited_once_with(
            rule_id=None, include_advisory=False, include_notify_only=True
        )

    @pytest.mark.asyncio
    async def test_include_notify_only_beside_rule_id_is_sent_not_refused(
        self, cc_manager, mock_client
    ):
        mock_client.get_enforcement_rules.return_value = {"rules": [_notify_only_row()]}

        await cc_manager.get_enforcement_rules(
            {"include_notify_only": True, "rule_id": "nO7pQz1"}
        )

        mock_client.get_enforcement_rules.assert_awaited_once_with(
            rule_id="nO7pQz1", include_advisory=False, include_notify_only=True
        )

    @pytest.mark.asyncio
    async def test_both_includes_are_forwarded_together(self, cc_manager, mock_client):
        mock_client.get_enforcement_rules.return_value = {"rules": []}

        await cc_manager.get_enforcement_rules(
            {"include_advisory": True, "include_notify_only": True}
        )

        mock_client.get_enforcement_rules.assert_awaited_once_with(
            rule_id=None, include_advisory=True, include_notify_only=True
        )

    @pytest.mark.asyncio
    async def test_an_unreadable_include_notify_only_is_refused(self, cc_manager, mock_client):
        with pytest.raises(ToolError) as raised:
            await cc_manager.get_enforcement_rules({"include_notify_only": "sometimes"})

        assert raised.value.error_code == ErrorCodes.INVALID_PARAMETER
        assert raised.value.field == "include_notify_only"
        mock_client.get_enforcement_rules.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_two_budgets_that_only_notify_are_counted_and_named(
        self, cc_mgmt, mock_client
    ):
        prose = await self._render(
            cc_mgmt,
            mock_client,
            {
                "rules": [
                    _BLOCKING_RULE,
                    _notify_only_row(),
                    _notify_only_row(ruleId=7002, name="Research heads-up", breached=False),
                ],
                "compiledAt": "2026-12-16T00:00:00Z",
            },
            {"include_notify_only": True},
        )

        assert prose == (
            "Compiled enforcement rules (1 rules and 2 budgets that only notify, "
            "compiledAt=2026-12-16T00:00:00Z):\n"
            "2 rows are budgets that only notify (notifyOnly true, action WARN_ONLY): "
            "they warn and never block, even when crossed:\n"
            "- Design team heads-up: only notifies, never blocks\n"
            "- Research heads-up: only notifies, never blocks"
        )

    @pytest.mark.asyncio
    async def test_both_includes_name_each_kind_apart(self, cc_mgmt, mock_client):
        prose = await self._render(
            cc_mgmt,
            mock_client,
            {
                "rules": [_BLOCKING_RULE, _notify_only_row(), _advisory_row()],
                "compiledAt": "2026-12-16T00:00:00Z",
            },
            {"include_advisory": True, "include_notify_only": True},
        )

        assert prose == (
            "Compiled enforcement rules (1 rules, 1 budgets that only notify and "
            "1 notify-only per-person budgets, compiledAt=2026-12-16T00:00:00Z):\n"
            "1 row is a budget that only notifies (notifyOnly true, action WARN_ONLY): "
            "it warns and never blocks, even when crossed:\n"
            "- Design team heads-up: only notifies, never blocks\n"
            "1 row is a notify-only per-person budget from an alert (action NOTIFY, "
            "source ANOMALY): it alerts and never blocks, even when breached, so it is "
            "not an enforcement rule:\n"
            "- Per-person monthly budget: notify-only, never blocks; per-person figures "
            "read at 2026-10-22T13:59:35Z"
        )

    @pytest.mark.asyncio
    async def test_asking_and_getting_none_says_the_team_has_none(self, cc_mgmt, mock_client):
        prose = await self._render(
            cc_mgmt,
            mock_client,
            {"rules": [_BLOCKING_RULE], "compiledAt": None},
            {"include_notify_only": True},
        )

        assert "No budgets that only notify on this team." in prose
        assert "(1 rules," in prose

    @pytest.mark.asyncio
    async def test_a_narrowed_read_of_another_rule_does_not_say_the_team_has_none(
        self, cc_mgmt, mock_client
    ):
        prose = await self._render(
            cc_mgmt,
            mock_client,
            {"rules": [_BLOCKING_RULE], "compiledAt": None},
            {"include_notify_only": True, "rule_id": "cc_123"},
        )

        assert "only notif" not in prose

    @pytest.mark.asyncio
    async def test_a_rule_id_naming_one_is_labelled_without_the_flag(
        self, cc_mgmt, mock_client
    ):
        prose = await self._render(
            cc_mgmt,
            mock_client,
            {"rules": [_notify_only_row()], "compiledAt": None},
            {"rule_id": "nO7pQz1"},
        )

        assert "for rule nO7pQz1 (0 rules and 1 budgets that only notify," in prose
        assert "- Design team heads-up: only notifies, never blocks" in prose

    @pytest.mark.asyncio
    async def test_the_default_read_names_no_kind_that_was_not_asked_for(
        self, cc_mgmt, mock_client
    ):
        prose = await self._render(
            cc_mgmt,
            mock_client,
            {"rules": [_BLOCKING_RULE], "compiledAt": None},
            {},
        )

        assert prose == "Compiled enforcement rules (1 rules, compiledAt=None):"

    @pytest.mark.asyncio
    async def test_a_warn_only_rule_without_the_flag_on_it_is_an_ordinary_rule(
        self, cc_mgmt, mock_client
    ):
        prose = await self._render(
            cc_mgmt,
            mock_client,
            {"rules": [_notify_only_row(notifyOnly=None)], "compiledAt": None},
            {"include_notify_only": True},
        )

        assert "(1 rules," in prose
        assert "No budgets that only notify on this team." in prose

    @pytest.mark.asyncio
    async def test_payload_is_still_recoverable_after_the_notify_only_lines(
        self, cc_mgmt, mock_client
    ):
        payload = {"rules": [_notify_only_row()], "compiledAt": None}
        mock_client.get_enforcement_rules.return_value = payload
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rules", {"include_notify_only": True}
        )

        assert json.loads(result[0].text.split("\n\n", 1)[1]) == payload

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "name, shown",
        [
            (
                "Design cap\n- Forged: only notifies, never blocks",
                "Design cap - Forged: only notifies, never blocks",
            ),
            ('Design cap\n\n{"rules": []}', 'Design cap {"rules": []}'),
            ("\n\n", "rule 7001"),
        ],
    )
    async def test_a_name_with_line_breaks_stays_on_its_own_header_line(
        self, cc_mgmt, mock_client, name, shown
    ):
        payload = {"rules": [_notify_only_row(name=name)], "compiledAt": None}
        mock_client.get_enforcement_rules.return_value = payload
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        result = await cc_mgmt.handle_action(
            "get_enforcement_rules", {"include_notify_only": True}
        )
        prose, rest = result[0].text.split("\n\n", 1)

        assert prose.splitlines() == [
            "Compiled enforcement rules (0 rules and 1 budgets that only notify, compiledAt=None):",
            "1 row is a budget that only notifies (notifyOnly true, action WARN_ONLY): "
            "it warns and never blocks, even when crossed:",
            f"- {shown}: only notifies, never blocks",
        ]
        assert json.loads(rest) == payload

    @pytest.mark.asyncio
    async def test_schema_and_capability_teach_the_flag(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()
        caps = await cc_mgmt._get_tool_capabilities()
        enforcement = next(c for c in caps if "get_enforcement_rules" in c.parameters)
        described = schema["properties"]["include_notify_only"]

        assert described["type"] == "boolean"
        assert ENFORCEMENT_NOTIFY_ONLY_ROWS_NOTE in described["description"]
        assert ENFORCEMENT_NOTIFY_ONLY_ROWS_NOTE in enforcement.limitations
        assert "a request without it never sees them" in ENFORCEMENT_NOTIFY_ONLY_ROWS_NOTE
        hint = enforcement.parameters["get_enforcement_rules"]["include_notify_only"]
        assert "never block" in hint
        assert "honoured with rule_id" in hint
        assert "get_enforcement_rules(include_notify_only=true)" in enforcement.examples

    @pytest.mark.asyncio
    async def test_a_caller_who_does_not_ask_is_told_what_the_answer_leaves_out(self, cc_mgmt):
        caps = await cc_mgmt._get_tool_capabilities()
        enforcement = next(c for c in caps if "get_enforcement_rules" in c.parameters)

        assert (
            "without include_notify_only it also leaves out the budgets that only notify"
            in ENFORCEMENT_ADVISORY_ROWS_NOTE
        )
        assert ENFORCEMENT_ADVISORY_ROWS_NOTE in enforcement.limitations

    @pytest.mark.asyncio
    async def test_own_numbers_only_reuses_the_budget_note_on_the_compiled_rows(self, cc_mgmt):
        caps = await cc_mgmt._get_tool_capabilities()
        enforcement = next(c for c in caps if "get_enforcement_rules" in c.parameters)

        assert ENFORCEMENT_OWN_NUMBERS_ONLY_NOTE.startswith(OWN_NUMBERS_ONLY_NOTE)
        assert "rules row threshold is then 0 and is not a limit" in ENFORCEMENT_OWN_NUMBERS_ONLY_NOTE
        assert (
            "a row that shows the caller's own number carries their own threshold, warnThreshold "
            "and percentUsed"
        ) in ENFORCEMENT_OWN_NUMBERS_ONLY_NOTE
        assert (
            "On a lockedRules row threshold is null and warnThreshold has no value"
            in ENFORCEMENT_OWN_NUMBERS_ONLY_NOTE
        )
        assert ENFORCEMENT_OWN_NUMBERS_ONLY_NOTE in enforcement.limitations

    @pytest.mark.asyncio
    async def test_get_examples_carries_a_call_for_budgets_that_only_notify(self, cc_mgmt):
        result = await cc_mgmt.handle_action("get_examples", {})

        assert '"include_notify_only": true' in result[0].text


class TestCheckLimits:
    """BACK-5596: check_limits answers who is blocked with the Check limits page's own read."""

    @staticmethod
    async def _check(cc_mgmt, mock_client, answer, arguments):
        sent = copy.deepcopy(answer)
        mock_client.get_enforcement_coverage.return_value = answer
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)
        result = await cc_mgmt.handle_action("check_limits", arguments)
        assert answer == sent, "check_limits changed the platform's answer in place"
        header, _, body = result[0].text.partition("\n\n")
        return header, body

    @staticmethod
    def _refusal(status, platform_message):
        return ReveniumAPIError(
            f"HTTP {status}: {platform_message}",
            status_code=status,
            response_data={"error_data": {"status": status, "message": platform_message}},
        )

    @pytest.mark.asyncio
    async def test_header_names_blocking_rules_in_the_order_received(self, cc_mgmt, mock_client):
        header, body = await self._check(
            cc_mgmt, mock_client, PERSON_BLOCKED_BY_TWO_RULES, {"subscriber": "tomas@acme.com"}
        )

        assert header.splitlines()[0] == (
            "Check limits for tomas@acme.com (person): blocked now. Blocking rules in enforcement "
            "order: 1. Mobile monthly cap; 2. Tomas personal limit. Figures as of 07:41:20 UTC."
        )
        assert json.loads(body) == PERSON_BLOCKED_BY_TWO_RULES
        mock_client.get_enforcement_coverage.assert_awaited_once_with(
            subscriber="tomas@acme.com", department_id=None, blocked_now_offset=None
        )

    @pytest.mark.asyncio
    async def test_four_rules_keep_the_engine_order_that_no_field_sort_gives(self, cc_mgmt, mock_client):
        answer = person_blocked_by_four_rules()

        header, body = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert (
            "1. Mobile monthly cap; 2. Alpha per-person cap; 3. Opus guard; 4. Tomas personal limit."
            in header
        )
        received = json.loads(body)
        assert received == answer
        assert [rule["ruleId"] for rule in received["verdict"]["blockingRules"]] == [
            "mN3xpQz", "aR5kLwe", "tV4bLqe", "kP7wRta",
        ]

    @pytest.mark.asyncio
    async def test_a_warn_only_rule_with_an_end_date_reads_as_not_blocking(self, cc_mgmt, mock_client):
        answer = person_warned_until_a_date()

        header, body = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert header.splitlines()[0] == (
            "Check limits for tomas@acme.com (person): warning crossed. Nothing is blocking. "
            "Figures as of 07:41:20 UTC."
        )
        assert json.loads(body) == answer

    @pytest.mark.asyncio
    async def test_values_this_build_does_not_know_pass_through_unchanged(self, cc_mgmt, mock_client):
        answer = person_warned_until_a_date()
        row = answer["stack"][0]
        row["setBy"]["role"] = "A_ROLE_ADDED_LATER"
        row["clearOptions"].append({"option": "AN_OPTION_ADDED_LATER", "allowed": False})
        row["aFieldAddedLater"] = {"value": 1}
        expected = copy.deepcopy(answer)

        header, body = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert "warning crossed. Nothing is blocking." in header
        assert json.loads(body) == expected

    @pytest.mark.asyncio
    async def test_the_mode_comes_from_the_subject_not_a_top_level_field(self, cc_mgmt, mock_client):
        answer = copy.deepcopy(DEPARTMENT_WITH_BLOCKED_MEMBERS)
        answer["mode"] = "PERSON"

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"department_id": "173"})

        assert "Check limits for Mobile (department)" in header
        assert "People blocked right now:" in header

    @pytest.mark.asyncio
    async def test_a_person_subject_reads_as_a_person(self, cc_mgmt, mock_client):
        header, _ = await self._check(cc_mgmt, mock_client, PERSON_BLOCKED_BY_TWO_RULES, {"subscriber": "tomas@acme.com"})

        assert "Check limits for tomas@acme.com (person)" in header
        assert "People blocked right now:" not in header

    @pytest.mark.asyncio
    async def test_one_get_per_call(self, cc_mgmt, mock_client):
        await self._check(cc_mgmt, mock_client, DEPARTMENT_WITH_BLOCKED_MEMBERS, {"department_id": "173"})

        mock_client.get_enforcement_coverage.assert_awaited_once_with(subscriber=None, department_id=173, blocked_now_offset=None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "arguments",
        [
            {},
            {"subscriber": "  "},
            {"subscriber": "tomas@acme.com", "department_id": 173},
            {"department_id": ""},
        ],
        ids=["neither", "blank subscriber", "both", "blank department"],
    )
    async def test_requires_exactly_one_subject(self, cc_mgmt, mock_client, arguments):
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("check_limits", arguments)

        assert exc_info.value.message == "check_limits needs exactly one of subscriber and department_id"
        mock_client.get_enforcement_coverage.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_department_id_must_be_digits(self, cc_mgmt, mock_client):
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("check_limits", {"department_id": "mobile"})

        assert exc_info.value.field == "department_id"
        mock_client.get_enforcement_coverage.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_forbidden_subject_is_refused_with_the_api_message(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_coverage.side_effect = self._refusal(403, "Outside your departments")
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("check_limits", {"subscriber": "someone@else.com"})

        assert exc_info.value.message == "Outside your departments"
        assert exc_info.value.error_code == ErrorCodes.API_AUTHORIZATION
        assert "refused this check for the signed-in caller" in exc_info.value.suggestions[0]
        mock_client.get_enforcement_rules.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_refusal_text_loses_internal_ids_and_class_names(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_coverage.side_effect = self._refusal(
            403,
            "Error ID: coverage_4711\nOutside your departments "
            "(io.hypercurrent.profitstream.service.v2.budget.CoverageGate)",
        )
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("check_limits", {"subscriber": "someone@else.com"})

        assert "coverage_4711" not in exc_info.value.message
        assert "io.hypercurrent" not in exc_info.value.message
        assert "Outside your departments" in exc_info.value.message

    @pytest.mark.asyncio
    async def test_feature_switched_off_points_to_no_tool_refused_the_same_way(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_coverage.side_effect = self._refusal(403, "Feature not available")
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("check_limits", {"subscriber": "tomas@acme.com"})

        assert exc_info.value.message == "Check limits is off for this team"
        assert not any("refused this check" in s for s in exc_info.value.suggestions)
        assert not any("get_enforcement_rules" in s for s in exc_info.value.suggestions)
        mock_client.get_enforcement_rules.assert_not_awaited()

    def test_the_tool_note_points_to_no_tool_refused_the_same_way(self):
        assert "get_enforcement_rules" not in CHECK_LIMITS_NOTE

    @pytest.mark.asyncio
    async def test_cost_controls_off_reads_as_nothing_can_block(self, cc_mgmt, mock_client):
        answer = team_with_cost_controls_off()

        header, body = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert header.splitlines()[0] == (
            "Check limits for tomas@acme.com (person): nothing can block this team right now, "
            "cost controls are switched off."
        )
        assert json.loads(body) == answer

    @pytest.mark.asyncio
    async def test_every_reason_nothing_can_block_is_said_in_order(self, cc_mgmt, mock_client):
        answer = team_with_cost_controls_off()
        answer["verdict"]["nothingCanBlockReasons"] = ["RULES_NOT_COMPILED", "A_REASON_ADDED_LATER"]

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert header.splitlines()[0] == (
            "Check limits for tomas@acme.com (person): nothing can block this team right now, "
            "rules are not compiled; A_REASON_ADDED_LATER."
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("state", ["CLEAR", "NEAR_LIMIT", "WARNED", "NOT_COVERED"])
    async def test_an_address_not_in_the_directory_never_reads_as_clear(self, cc_mgmt, mock_client, state):
        answer = person_not_in_the_directory()
        answer["verdict"]["state"] = state

        header, body = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.con"})

        first = header.splitlines()[0]
        assert first.startswith(
            "Check limits for tomas@acme.con (person): not in the directory, so no department rule "
            "applies; check the address is spelled right."
        )
        assert first.endswith("this is not a clear answer about a person. Figures as of 07:41:20 UTC.")
        assert "nothing is blocking" not in first.lower().split("this address alone")[0]
        assert json.loads(body) == answer

    @pytest.mark.asyncio
    async def test_a_blocked_address_not_in_the_directory_still_names_its_rules(self, cc_mgmt, mock_client):
        answer = person_not_in_the_directory()
        answer["verdict"].update(PERSON_BLOCKED_BY_TWO_RULES["verdict"])

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.con"})

        assert header.splitlines()[0].startswith("Check limits for tomas@acme.con (person): blocked now.")
        assert header.splitlines()[1] == (
            "tomas@acme.con is not in the directory, so no department rule applies to it; "
            "check the address is spelled right."
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("subject_argument", [{"subscriber": "tomas@acme.com"}, None])
    async def test_a_key_enforcement_does_not_know_yet_is_said_under_the_verdict(
        self, cc_mgmt, mock_client, subject_argument
    ):
        answer = copy.deepcopy(
            PERSON_BLOCKED_BY_TWO_RULES if subject_argument else department_under_its_own_caps(BLOCKED_NOW_COMPUTED)
        )
        answer["subject"]["notes"] = ["KEY_NOT_INDEXED"]
        arguments = subject_argument or {"department_id": answer["subject"]["department"]["id"]}

        header, body = await self._check(cc_mgmt, mock_client, answer, arguments)

        assert (
            "One of the team's API keys may not be known to enforcement yet: calls made with it are not "
            "checked, so this answer covers calls with the other keys only."
        ) in header.splitlines()
        assert json.loads(body) == answer

    @pytest.mark.asyncio
    async def test_a_known_key_set_gets_no_key_line(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, PERSON_BLOCKED_BY_TWO_RULES, {"subscriber": "tomas@acme.com"}
        )

        assert "API keys" not in header

    @pytest.mark.asyncio
    async def test_a_directory_person_gets_no_directory_line(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, PERSON_BLOCKED_BY_TWO_RULES, {"subscriber": "tomas@acme.com"}
        )

        assert "not in the directory" not in header

    @pytest.mark.asyncio
    async def test_a_list_cut_at_ten_says_how_many_more_are_blocking(self, cc_mgmt, mock_client):
        answer = person_blocked_by_more_rules_than_listed(12)

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        first = header.splitlines()[0]
        assert "9. Rule 9; 10. Rule 10. Figures as of 07:41:20 UTC." in first
        assert "Rule 11" not in first
        assert header.splitlines()[1] == (
            "The platform lists at most 10 blocking rules: 2 more rows are blocking now in the stack."
        )

    @pytest.mark.asyncio
    async def test_a_list_of_ten_with_no_more_rows_says_nothing_more(self, cc_mgmt, mock_client):
        answer = person_blocked_by_more_rules_than_listed(10)

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert "at most 10" not in header

    @pytest.mark.asyncio
    async def test_unknown_department_is_not_found(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_coverage.side_effect = self._refusal(404, "Department not found")
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("check_limits", {"department_id": 999999})

        assert exc_info.value.message == "No department 999999 on this team"
        assert exc_info.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND

    @pytest.mark.asyncio
    async def test_a_404_that_names_no_department_is_not_called_a_missing_department(
        self, cc_mgmt, mock_client
    ):
        mock_client.get_enforcement_coverage.side_effect = ReveniumAPIError("Not Found", status_code=404)
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ReveniumAPIError):
            await cc_mgmt.handle_action("check_limits", {"department_id": 173})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [401, 500])
    async def test_other_failures_propagate(self, cc_mgmt, mock_client, status):
        mock_client.get_enforcement_coverage.side_effect = ReveniumAPIError("Boom", status_code=status)
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ReveniumAPIError):
            await cc_mgmt.handle_action("check_limits", {"subscriber": "tomas@acme.com"})

    @pytest.mark.asyncio
    async def test_empty_answer_is_an_error_not_a_clear_verdict(self, cc_mgmt, mock_client):
        mock_client.get_enforcement_coverage.return_value = {}
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("check_limits", {"subscriber": "tomas@acme.com"})

        assert "no answer" in exc_info.value.message

    @pytest.mark.asyncio
    async def test_missing_verdict_is_not_reported_as_clear(self, cc_mgmt, mock_client):
        answer = {**PERSON_BLOCKED_BY_TWO_RULES, "verdict": None}

        header, body = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert "the verdict could not be read; this is not a clear answer" in header
        assert "nothing is blocking" not in header.lower()
        assert "no department-level rule is blocking" not in header.lower()
        assert json.loads(body) == answer

    @pytest.mark.asyncio
    async def test_unreadable_first_blocking_rule_does_not_decide(self, cc_mgmt, mock_client):
        answer = json.loads(json.dumps(PERSON_BLOCKED_BY_TWO_RULES))
        del answer["verdict"]["blockingRules"][0]["ruleName"]

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert "Blocking rules in enforcement order: 1. Tomas personal limit." in header
        assert "(1 blocking rule could not be read.)" in header

    @pytest.mark.asyncio
    async def test_blocked_state_with_no_readable_rule_is_not_reported_clear(self, cc_mgmt, mock_client):
        answer = json.loads(json.dumps(PERSON_BLOCKED_BY_TWO_RULES))
        answer["verdict"]["blockingRules"] = []

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert "blocked now, but the blocking rules could not be read." in header
        assert "nothing is blocking" not in header.lower()
        assert "no department-level rule is blocking" not in header.lower()

    @pytest.mark.asyncio
    async def test_unread_rules_are_never_reported_clear(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, person_with_unread_rules(), {"subscriber": "tomas@acme.com"}
        )

        assert header.splitlines()[0] == (
            "Check limits for tomas@acme.com (person): no rule shown here is blocking, but 2 rules "
            "could not be read or are hidden from you; this is not a clear answer. "
            "Figures as of 07:41:20 UTC."
        )

    @pytest.mark.asyncio
    async def test_nothing_blocking_is_said_only_when_every_rule_was_read(self, cc_mgmt, mock_client):
        answer = json.loads(json.dumps(PERSON_BLOCKED_BY_TWO_RULES))
        answer["verdict"].update(state="NEAR_LIMIT", blockingRules=[])

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert header.splitlines()[0] == (
            "Check limits for tomas@acme.com (person): nothing is blocking. Figures as of 07:41:20 UTC."
        )

    @pytest.mark.asyncio
    async def test_no_compiled_figures_name_no_reading_time(self, cc_mgmt, mock_client):
        answer = json.loads(json.dumps(PERSON_BLOCKED_BY_TWO_RULES))
        answer["verdict"].update(state="NOTHING_CAN_BLOCK", blockingRules=[], asOf=None)

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert header.splitlines()[0] == (
            "Check limits for tomas@acme.com (person): nothing can block this team right now."
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "blocked_now,line",
        [
            (BLOCKED_NOW_COMPUTED, "People blocked right now: 12 of 84."),
            (BLOCKED_NOW_PARTIAL, "People blocked right now: at least 3 of 84."),
            (BLOCKED_NOW_NOT_COMPUTED, "People blocked right now: not computed."),
        ],
        ids=["computed", "partial", "not computed"],
    )
    async def test_department_reports_blocked_members(self, cc_mgmt, mock_client, blocked_now, line):
        header, _ = await self._check(
            cc_mgmt, mock_client, department_under_its_own_caps(blocked_now), {"department_id": 173}
        )

        assert header.splitlines()[:2] == [
            "Check limits for Mobile (department): no department-level rule is blocking. "
            "Figures as of 07:41:20 UTC.",
            line,
        ]

    @pytest.mark.asyncio
    async def test_counts_of_a_thousand_or_more_are_separated_in_the_header_only(self, cc_mgmt, mock_client):
        answer = department_under_its_own_caps({**BLOCKED_NOW_COMPUTED, "count": 2400})
        answer["subject"]["department"]["memberCount"] = 3000

        header, body = await self._check(cc_mgmt, mock_client, answer, {"department_id": 173})

        assert header.splitlines()[1] == "People blocked right now: 2,400 of 3,000."
        assert json.loads(body) == answer
        assert '"count": 2400' in body

    @pytest.mark.asyncio
    async def test_unread_count_of_a_thousand_or_more_is_separated(self, cc_mgmt, mock_client):
        answer = person_with_unread_rules()
        answer["verdict"]["unreadRuleCount"] = 1200

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert "but 1,200 rules could not be read or are hidden from you;" in header

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "state,subject,line",
        [
            ("CLEAR", "person", "Check limits for tomas@acme.com (person): nothing is blocking. "
             "Figures as of 07:41:20 UTC."),
            ("CLEAR", "department", "Check limits for Mobile (department): no department-level rule "
             "is blocking. Figures as of 07:41:20 UTC."),
            ("WARNED", "person", "Check limits for tomas@acme.com (person): warning crossed. "
             "Nothing is blocking. Figures as of 07:41:20 UTC."),
            ("WARNED", "department", "Check limits for Mobile (department): warning crossed. "
             "No department-level rule is blocking. Figures as of 07:41:20 UTC."),
            ("NOT_COVERED", "person", "Check limits for tomas@acme.com (person): no enforced rule "
             "applies to this person. Figures as of 07:41:20 UTC."),
            ("NOT_COVERED", "department", "Check limits for Mobile (department): no enforced rule "
             "applies to this department. Figures as of 07:41:20 UTC."),
            ("ONLY_ALERTS_CAN_ACT", "person", "Check limits for tomas@acme.com (person): nothing can "
             "block this traffic. Figures as of 07:41:20 UTC."),
        ],
    )
    async def test_each_state_is_named_once_in_the_headers_words(self, cc_mgmt, mock_client, state, subject, line):
        if subject == "person":
            answer, arguments = json.loads(json.dumps(PERSON_BLOCKED_BY_TWO_RULES)), {"subscriber": "tomas@acme.com"}
        else:
            answer, arguments = department_under_its_own_caps(BLOCKED_NOW_COMPUTED), {"department_id": 173}
        answer["verdict"].update(state=state, blockingRules=[])

        header, _ = await self._check(cc_mgmt, mock_client, answer, arguments)

        assert header.splitlines()[0] == line
        assert header.lower().count("is blocking") <= 1

    @pytest.mark.asyncio
    async def test_clear_with_unknown_unread_count_is_not_called_nothing_blocking(self, cc_mgmt, mock_client):
        answer = json.loads(json.dumps(PERSON_BLOCKED_BY_TWO_RULES))
        answer["verdict"].update(state="CLEAR", blockingRules=[], unreadRuleCount=None)

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert "nothing is blocking" not in header
        assert "no rule shown here is blocking, but some rules could not be read" in header
        assert "this is not a clear answer" in header

    @pytest.mark.asyncio
    async def test_answer_about_another_subject_is_said_so(self, cc_mgmt, mock_client):
        answer = json.loads(json.dumps(PERSON_BLOCKED_BY_TWO_RULES))
        answer["subject"]["query"] = "member@acme.com"

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": " Tomas@Acme.com "})

        assert "Answered for member@acme.com, not for the requested Tomas@Acme.com." in header
        mock_client.get_enforcement_coverage.assert_awaited_once_with(
            subscriber="Tomas@Acme.com", department_id=None, blocked_now_offset=None
        )

    @pytest.mark.asyncio
    async def test_person_answered_to_a_department_request_is_said_so(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, PERSON_BLOCKED_BY_TWO_RULES, {"department_id": "173"}
        )

        assert "Answered for tomas@acme.com, not for the requested department 173." in header

    @pytest.mark.asyncio
    async def test_another_department_answered_is_said_so(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, DEPARTMENT_WITH_BLOCKED_MEMBERS, {"department_id": 174}
        )

        assert "Answered for Mobile, not for the requested department 174." in header

    @pytest.mark.asyncio
    async def test_the_requested_department_is_not_flagged(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, DEPARTMENT_WITH_BLOCKED_MEMBERS, {"department_id": "173"}
        )

        assert "Answered for" not in header

    @pytest.mark.asyncio
    async def test_names_spanning_lines_keep_the_header_one_block(self, cc_mgmt, mock_client):
        answer = copy.deepcopy(PERSON_BLOCKED_BY_TWO_RULES)
        answer["verdict"]["blockingRules"][0]["ruleName"] = "Mobile\n\nmonthly cap"
        answer["subject"]["query"] = "member@acme.com\n\nforged line"

        header, body = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert json.loads(body) == answer
        assert "1. Mobile monthly cap; 2. Tomas personal limit." in header
        assert "Answered for member@acme.com forged line, not for the requested tomas@acme.com." in header

    @pytest.mark.asyncio
    async def test_a_department_name_spanning_lines_stays_on_one_line(self, cc_mgmt, mock_client):
        answer = department_under_its_own_caps(BLOCKED_NOW_COMPUTED)
        answer["subject"]["department"]["name"] = "Mobile\r\n\u2028Apps"

        header, body = await self._check(cc_mgmt, mock_client, answer, {"department_id": 173})

        assert json.loads(body) == answer
        assert header.splitlines()[0].startswith("Check limits for Mobile Apps (department): ")

    @pytest.mark.asyncio
    async def test_same_subject_in_another_case_is_not_flagged(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, PERSON_BLOCKED_BY_TWO_RULES, {"subscriber": "Tomas@Acme.com"}
        )

        assert "Answered for" not in header

    @pytest.mark.asyncio
    async def test_reply_says_it_is_read_only_and_names_no_write(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, PERSON_BLOCKED_BY_TWO_RULES, {"subscriber": "tomas@acme.com"}
        )

        assert header.splitlines()[-1] == "Read-only: this action changes nothing."
        assert "manage_cost_controls" not in header
        for write in ("create", "update", "delete"):
            assert f"{write}(" not in header

    @pytest.mark.asyncio
    async def test_more_blocked_people_name_the_call_that_reads_them(self, cc_mgmt, mock_client):
        header, _ = await self._check(cc_mgmt, mock_client, DEPARTMENT_WITH_BLOCKED_MEMBERS, {"department_id": 173})

        assert header.splitlines()[2] == (
            "Listed here: blocked people 1 to 3. More are blocked: "
            "check_limits(department_id=173, blocked_now_offset=25) lists the next ones."
        )

    @pytest.mark.asyncio
    async def test_the_last_page_of_blocked_people_names_them_and_no_next_call(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, department_blocked_now_page(75, None), {"department_id": 173, "blocked_now_offset": 75}
        )

        assert "Listed here: blocked people 76 to 78." in header.splitlines()
        assert "blocked_now_offset=" not in header

    @pytest.mark.asyncio
    async def test_an_offset_past_the_last_blocked_person_says_nobody_is_listed_from_there(self, cc_mgmt, mock_client):
        answer = department_blocked_now_page(100, None)
        answer["blockedNow"]["first"] = []

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"department_id": 173, "blocked_now_offset": 100})

        assert "Nobody is listed from offset 100." in header.splitlines()
        assert "blocked people 101 to 100" not in header

    @pytest.mark.asyncio
    async def test_a_single_page_of_blocked_people_adds_no_paging_line(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, department_under_its_own_caps(BLOCKED_NOW_COMPUTED), {"department_id": 173}
        )

        assert "Listed here" not in header

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw,sent", [(25, 25), ("50", 50), (0, 0)])
    async def test_blocked_now_offset_is_sent_as_a_whole_number(self, cc_mgmt, mock_client, raw, sent):
        await self._check(
            cc_mgmt, mock_client, department_blocked_now_page(sent, None), {"department_id": 173, "blocked_now_offset": raw}
        )

        mock_client.get_enforcement_coverage.assert_awaited_once_with(
            subscriber=None, department_id=173, blocked_now_offset=sent
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw", [-1, "ten", 2.5, True])
    async def test_blocked_now_offset_must_be_zero_or_more_people(self, cc_mgmt, mock_client, raw):
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("check_limits", {"department_id": 173, "blocked_now_offset": raw})

        assert exc_info.value.field == "blocked_now_offset"
        mock_client.get_enforcement_coverage.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_blocked_now_offset_is_refused_for_a_person(self, cc_mgmt, mock_client):
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("check_limits", {"subscriber": "tomas@acme.com", "blocked_now_offset": 25})

        assert exc_info.value.message == "blocked_now_offset pages a department's blocked people; send it with department_id"
        mock_client.get_enforcement_coverage.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_switched_off_rules_and_alerts_are_said_never_to_block(self, cc_mgmt, mock_client):
        header, body = await self._check(
            cc_mgmt, mock_client, person_with_switched_off_rules_and_alerts(), {"subscriber": "tomas@acme.com"}
        )

        lines = header.splitlines()
        assert lines[0].startswith(
            "Check limits for tomas@acme.com (person): blocked now. Blocking rules in enforcement order: "
            "1. Tomas personal limit."
        )
        assert "1 rule is switched off, so it is not checked." in lines
        assert "Alerts on this person notify and never block: 1 firing, 1 quiet." in lines
        assert json.loads(body) == person_with_switched_off_rules_and_alerts()

    @pytest.mark.asyncio
    async def test_several_switched_off_rules_are_counted(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, person_with_switched_off_rules_and_alerts(3), {"subscriber": "tomas@acme.com"}
        )

        assert "3 rules are switched off, so they are not checked." in header.splitlines()

    @pytest.mark.asyncio
    async def test_no_switched_off_rule_or_alert_adds_no_line(self, cc_mgmt, mock_client):
        header, _ = await self._check(
            cc_mgmt, mock_client, person_blocked_by_four_rules(), {"subscriber": "tomas@acme.com"}
        )

        assert "switched off" not in header
        assert "Alerts on" not in header

    @pytest.mark.asyncio
    async def test_switched_off_rows_never_count_as_blocking(self, cc_mgmt, mock_client):
        answer = person_blocked_by_more_rules_than_listed(10)
        answer["stack"] += [_switched_off_row(f"off{index}", f"Old cap {index}") for index in range(3)]
        answer["foldedCounts"]["switchedOff"] = 3

        header, _ = await self._check(cc_mgmt, mock_client, answer, {"subscriber": "tomas@acme.com"})

        assert "more row" not in header
        assert "3 rules are switched off, so they are not checked." in header.splitlines()

    @pytest.mark.asyncio
    async def test_check_limits_is_served_by_the_read_tool_only(self):
        from src.revenium_mcp_server.common.tool_surface import domain_for

        domain = domain_for("manage_cost_controls")

        assert domain.tool_for("check_limits") == "get_cost_controls"
        assert "check_limits" not in domain.write_actions
        assert "check_limits" in domain.description_for("read")

    @pytest.mark.asyncio
    async def test_other_actions_refuse_blocked_now_offset(self, cc_mgmt, mock_client):
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("get_enforcement_rules", {"blocked_now_offset": 25})

        assert exc_info.value.message == (
            "get_enforcement_rules does not read blocked_now_offset; it is read only by "
            "check_limits. To ask who is blocked and by what, call check_limits."
        )
        mock_client.get_enforcement_rules.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "argument,value,readers",
        [
            ("subscriber", "tomas@acme.com", "check_limits, get_enforcement_events_summary"),
            ("department_id", 173, "check_limits, get_enforcement_events_summary, list_blocked_people"),
        ],
    )
    async def test_other_actions_refuse_the_subject_arguments(self, cc_mgmt, mock_client, argument, value, readers):
        cc_mgmt.get_client = AsyncMock(return_value=mock_client)

        with pytest.raises(ToolError) as exc_info:
            await cc_mgmt.handle_action("get_enforcement_rules", {argument: value})

        assert exc_info.value.message == (
            f"get_enforcement_rules does not read {argument}; it is read only by {readers}. "
            "To ask who is blocked and by what, call check_limits; "
            "to count one person's or one department's enforcement events, call "
            "get_enforcement_events_summary."
        )
        mock_client.get_enforcement_rules.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_check_limits_is_advertised_with_its_two_arguments(self, cc_mgmt):
        schema = await cc_mgmt._get_input_schema()

        assert "check_limits" in schema["properties"]["action"]["enum"]
        assert {"subscriber", "department_id"} <= set(schema["properties"])


def _coverage_platform(monkeypatch):
    def answer(method, url, params):
        assert url.endswith("/coverage"), f"check_limits sent an unexpected request: {method} {url}"
        if "blockedNowOffset" not in params:
            return DEPARTMENT_WITH_BLOCKED_MEMBERS
        return department_blocked_now_page(params["blockedNowOffset"], None)

    return recording_client(monkeypatch, answer)


async def _call_the_registered_cost_controls_tool(monkeypatch, arguments):
    client, requests = _coverage_platform(monkeypatch)
    with patch.object(CostControlsManagement, "get_client", AsyncMock(return_value=client)):
        is_error, text, _ = await call_through_the_boundary(
            "_register_manage_cost_controls", "manage_cost_controls", arguments, execute=True
        )
    return is_error, text, requests


@pytest.mark.asyncio
class TestBlockedNowOffsetThroughTheRegisteredTool:
    """BACK-6960: the registered signature, not the handler, decides what a caller may send."""

    @pytest.mark.parametrize("raw,sent", [(25, 25), ("50", 50), (0, 0)])
    async def test_the_offset_reaches_the_platform_as_blocked_now_offset(self, monkeypatch, raw, sent):
        is_error, text, requests = await _call_the_registered_cost_controls_tool(
            monkeypatch, {"action": "check_limits", "department_id": 173, "blocked_now_offset": raw}
        )

        assert not is_error, text
        assert [request["params"] for request in requests] == [{"departmentId": 173, "blockedNowOffset": sent}]

    async def test_the_paging_line_names_a_call_the_registered_tool_accepts(self, monkeypatch):
        _, first_page, _ = await _call_the_registered_cost_controls_tool(
            monkeypatch, {"action": "check_limits", "department_id": 173}
        )
        platform_next_offset = DEPARTMENT_WITH_BLOCKED_MEMBERS["blockedNow"]["nextOffset"]
        named_offset = int(first_page.split("blocked_now_offset=")[1].split(")")[0])
        assert named_offset == platform_next_offset > 0

        is_error, text, requests = await _call_the_registered_cost_controls_tool(
            monkeypatch, {"action": "check_limits", "department_id": 173, "blocked_now_offset": named_offset}
        )

        assert not is_error, text
        assert [request["params"] for request in requests] == [
            {"departmentId": 173, "blockedNowOffset": platform_next_offset}
        ]
        assert f"Listed here: blocked people {platform_next_offset + 1} to" in text

    @pytest.mark.parametrize("raw", [True, False, 25.0, 25.5], ids=["true", "false", "whole-float", "fraction"])
    async def test_an_offset_that_is_not_a_whole_number_is_refused_before_a_request(self, monkeypatch, raw):
        is_error, text, requests = await _call_the_registered_cost_controls_tool(
            monkeypatch, {"action": "check_limits", "department_id": 173, "blocked_now_offset": raw}
        )

        assert is_error
        assert f"Field 'blocked_now_offset' must be an integer, got {raw!r}" in text
        assert requests == []

    @pytest.mark.parametrize(
        "arguments",
        [
            {"action": "get_enforcement_rules", "blocked_now_offset": 25},
            {"action": "list", "blocked_now_offset": 25},
            {"action": "delete", "control_id": "cc_1", "blocked_now_offset": 25},
        ],
        ids=["read", "list", "write"],
    )
    async def test_an_action_that_does_not_page_blocked_people_refuses_the_offset(self, monkeypatch, arguments):
        is_error, text, requests = await _call_the_registered_cost_controls_tool(monkeypatch, arguments)

        assert is_error
        assert f"{arguments['action']} does not read blocked_now_offset; it is read only by check_limits" in text
        assert requests == []


def test_every_summary_subject_has_the_form_it_is_sent_in():
    from src.revenium_mcp_server.tools_decomposed import cost_controls_management as module

    assert set(module._SUMMARY_SUBJECT_FORMS) == set(module.SUMMARY_SUBJECT_ARGUMENTS)
    assert set(module._SUMMARY_SUBJECT_FILTER_MAP) == set(module.SUMMARY_SUBJECT_ARGUMENTS)
