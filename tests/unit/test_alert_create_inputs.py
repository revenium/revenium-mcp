"""BACK-4707: alert windows, the persist wait, refusal wording and a zero threshold."""

import copy
from enum import Enum
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.revenium_mcp_server.alerts.alert_periods import (
    PLATFORM_REFUSED_PERIODS,
    accepted_period_durations,
)
from src.revenium_mcp_server.alerts.update_fidelity import ordered_periods_for
from src.revenium_mcp_server.auth import AuthConfig
from src.revenium_mcp_server.capability_manager.static_capabilities import static_capabilities
from src.revenium_mcp_server.client import ReveniumAPIError, ReveniumClient
from src.revenium_mcp_server.common.error_handling import ToolError
from src.revenium_mcp_server.generated import hypercurrent_models
from src.revenium_mcp_server.generated.hypercurrent_models import PeriodDuration
from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement
from tests.unit.anomaly_platform_fake import FakeAnomalyPlatform, answer, threshold_alert

ADDRESS = "ops@example.com"


def _tools_over(platform: FakeAnomalyPlatform) -> AlertManagement:
    tools = AlertManagement()
    tools.get_client = AsyncMock(return_value=platform)
    tools._post_alert_creation_prompting = AsyncMock(return_value="")
    return tools


def _alert_with_window(period_duration: str, alert_type: str = "THRESHOLD"):
    return {
        "anomaly_data": {
            "name": f"Spend over {period_duration}",
            "alertType": alert_type,
            "metricType": "TOTAL_COST",
            "operatorType": "GREATER_THAN",
            "threshold": 1000000,
            "periodDuration": period_duration,
            "notificationAddresses": [ADDRESS],
        }
    }


def _alert_of_kind(alert_type: str, data_source: str, period_duration: str):
    request = _alert_with_window(period_duration, alert_type)
    request["anomaly_data"]["dataSource"] = data_source
    if alert_type == "RELATIVE_CHANGE":
        request["anomaly_data"]["operatorType"] = "INCREASES_BY"
    return request


async def _windows_listed_for(alert_type: str, data_source: str):
    capabilities = await static_capabilities("alerts")
    by_kind = capabilities["period_durations_by_alert_type_and_data_source"]
    return by_kind[alert_type].get(data_source, [])


@pytest.fixture
def contract_periods(monkeypatch):
    """Replace the contract's PeriodDuration values for one test."""

    def replace(names):
        contract = Enum("PeriodDuration", {name: name for name in names})
        monkeypatch.setattr(hypercurrent_models, "PeriodDuration", contract)
        accepted_period_durations.cache_clear()

    yield replace
    accepted_period_durations.cache_clear()


@pytest.mark.asyncio
class TestAlertWindows:
    @pytest.mark.parametrize(
        "period_duration", [*(member.value for member in PeriodDuration), "TEN_MINUTES", "ONE_DAY"]
    )
    @pytest.mark.parametrize("data_source", ["SDK", "PROVIDER"])
    @pytest.mark.parametrize("alert_type", ["THRESHOLD", "CUMULATIVE_USAGE", "RELATIVE_CHANGE"])
    async def test_create_accepts_exactly_the_windows_listed_for_the_kind(
        self, alert_type, data_source, period_duration
    ):
        listed = await _windows_listed_for(alert_type, data_source)
        platform = FakeAnomalyPlatform()
        create = _tools_over(platform).handle_action(
            "create", _alert_of_kind(alert_type, data_source, period_duration)
        )

        if period_duration in listed:
            await create
            assert [body["periodDuration"] for body in platform.created_bodies] == [period_duration]
        else:
            with pytest.raises(ToolError):
                await create
            assert platform.created_bodies == []

    async def test_a_thirty_day_window_is_created(self):
        platform = FakeAnomalyPlatform()

        await _tools_over(platform).handle_action("create", _alert_with_window("THIRTY_DAYS"))

        assert platform.created_bodies, "the 30-day alert was not created"
        assert platform.created_bodies[-1]["periodDuration"] == "THIRTY_DAYS"

    async def test_seven_days_is_refused_naming_weekly(self):
        platform = FakeAnomalyPlatform()

        with pytest.raises(ToolError) as refusal:
            await _tools_over(platform).handle_action("create", _alert_with_window("SEVEN_DAYS"))

        assert "WEEKLY" in refusal.value.message
        assert platform.created_bodies == []

    async def test_twenty_four_hours_is_refused_naming_daily(self):
        platform = FakeAnomalyPlatform()

        with pytest.raises(ToolError) as refusal:
            await _tools_over(platform).handle_action(
                "create", _alert_with_window("TWENTY_FOUR_HOURS")
            )

        assert "DAILY" in refusal.value.message
        assert platform.created_bodies == []


def test_accepted_periods_are_the_platform_tracking_periods():
    assert set(accepted_period_durations()) == {
        "FIFTEEN_MINUTES",
        "THIRTY_MINUTES",
        "ONE_HOUR",
        "TWELVE_HOURS",
        "DAILY",
        "WEEKLY",
        "MONTHLY",
        "QUARTERLY",
        "THIRTY_DAYS",
    }
    contract = {member.value for member in PeriodDuration}
    assert set(PLATFORM_REFUSED_PERIODS) <= contract
    assert set(PLATFORM_REFUSED_PERIODS.values()) <= contract


@pytest.mark.asyncio
async def test_the_capability_list_offers_the_accepted_periods():
    capabilities = await static_capabilities("alerts")

    assert capabilities["period_durations"] == [
        "FIFTEEN_MINUTES",
        "THIRTY_MINUTES",
        "ONE_HOUR",
        "TWELVE_HOURS",
        "THIRTY_DAYS",
        "DAILY",
        "WEEKLY",
        "MONTHLY",
        "QUARTERLY",
    ]


@pytest.mark.asyncio
async def test_a_window_added_to_the_contract_is_listed_and_accepted(contract_periods):
    contract_periods(
        ["FIFTEEN_MINUTES", "ONE_HOUR", "SIX_HOURS", "THIRTY_DAYS", "DAILY", "WEEKLY", "MONTHLY"]
    )
    platform = FakeAnomalyPlatform()

    await _tools_over(platform).handle_action("create", _alert_with_window("SIX_HOURS"))
    with pytest.raises(ToolError):
        await _tools_over(platform).handle_action(
            "create", _alert_with_window("SIX_HOURS", "CUMULATIVE_USAGE")
        )

    assert [body["periodDuration"] for body in platform.created_bodies] == ["SIX_HOURS"]
    assert "SIX_HOURS" in (await static_capabilities("alerts"))["period_durations"]
    assert await _windows_listed_for("THRESHOLD", "SDK") == [
        "FIFTEEN_MINUTES",
        "ONE_HOUR",
        "SIX_HOURS",
        "DAILY",
        "WEEKLY",
        "MONTHLY",
        "THIRTY_DAYS",
    ]


def test_windows_are_still_listed_when_the_contract_has_no_monthly(contract_periods):
    contract_periods(["ONE_HOUR", "THIRTY_DAYS", "DAILY", "WEEKLY", "QUARTERLY"])

    assert ordered_periods_for("THRESHOLD", "SDK") == [
        "ONE_HOUR",
        "THIRTY_DAYS",
        "DAILY",
        "WEEKLY",
        "QUARTERLY",
    ]


def _alert_waiting_fifteen_minutes() -> FakeAnomalyPlatform:
    return FakeAnomalyPlatform(
        [threshold_alert("a1", triggerAfterPersistsDuration="FIFTEEN_MINUTES")]
    )


def _sent_body(platform: FakeAnomalyPlatform):
    assert platform.updated_bodies, "nothing was sent to the platform"
    return platform.updated_bodies[-1][1]


@pytest.mark.asyncio
class TestClearingThePersistWait:
    async def _clear_with(self, platform, field_name, cleared_value):
        return await _tools_over(platform).handle_action(
            "update",
            {"anomaly_id": "a1", "anomaly_data": {field_name: cleared_value}},
        )

    async def test_clearing_the_wait_by_its_short_name_sends_null(self):
        platform = _alert_waiting_fifteen_minutes()

        result = await self._clear_with(platform, "trigger_after_persists_duration", None)

        assert _sent_body(platform)["triggerAfterPersistsDuration"] is None
        assert platform.store["a1"]["triggerAfterPersistsDuration"] is None
        assert "Updated Successfully" in result[0].text

    async def test_clearing_the_wait_with_an_empty_string_sends_null(self):
        platform = _alert_waiting_fifteen_minutes()

        await self._clear_with(platform, "trigger_after_persists_duration", "")

        assert _sent_body(platform)["triggerAfterPersistsDuration"] is None
        assert platform.store["a1"]["triggerAfterPersistsDuration"] is None

    async def test_clearing_the_wait_by_its_platform_name_sends_null(self):
        """Control: the platform field name already cleared the wait before the fix."""
        platform = _alert_waiting_fifteen_minutes()

        result = await self._clear_with(platform, "triggerAfterPersistsDuration", None)

        assert _sent_body(platform)["triggerAfterPersistsDuration"] is None
        assert "Updated Successfully" in result[0].text

    @pytest.mark.parametrize(
        "required_field", ["tracking_period", "alert_type", "metric_type", "operator_type"]
    )
    async def test_clearing_a_required_field_is_refused(self, required_field):
        platform = _alert_waiting_fifteen_minutes()

        with pytest.raises(ToolError) as refusal:
            await self._clear_with(platform, required_field, None)

        assert required_field in refusal.value.message
        assert REQUIRED_UPDATE_REFUSAL in refusal.value.message
        assert platform.updated_bodies == []



@pytest.mark.asyncio
class TestClearingTheSlackLink:
    @pytest.mark.parametrize("field_name", ["slack_config_id", "slackConfigId"])
    async def test_a_null_slack_id_clears_the_link_with_an_empty_list(self, field_name):
        platform = FakeAnomalyPlatform([threshold_alert("a1", slackConfigurations=["slack-1"])])

        result = await _tools_over(platform).handle_action(
            "update", {"anomaly_id": "a1", "anomaly_data": {field_name: None}}
        )

        sent = _sent_body(platform)["slackConfigurations"]
        assert sent == []
        assert "None" not in sent
        assert platform.store["a1"]["slackConfigurations"] == []
        assert "Updated Successfully" in result[0].text


def _platform_answer(status_code: int, message: str) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.reason_phrase = "Bad Request"
    response.headers = {}
    response.text = f'{{"message": "{message}"}}'
    response.content = response.text.encode()
    response.json.return_value = {"message": message}
    return response


@pytest.mark.asyncio
async def test_a_refused_alert_value_does_not_blame_json_or_missing_fields():
    client = ReveniumClient(
        auth_config=AuthConfig(
            api_key="test-key-xyz",
            team_id="team_abc",
            base_url="https://api.test.revenium.ai",
            timeout=5.0,
            max_retries=0,
        )
    )
    refused = _platform_answer(400, "Invalid JSON format")

    with patch.object(client.client, "request", new_callable=AsyncMock, return_value=refused):
        with pytest.raises(ReveniumAPIError) as refusal:
            await client._request(
                "PUT",
                "/profitstream/v2/api/sources/ai/anomaly/abc",
                json_data={"triggerAfterPersistsDuration": "None"},
            )

    assert "JSON Format Issue" not in refusal.value.message
    assert "Ensure all required fields" not in refusal.value.message
    assert "Required fields are missing" not in refusal.value.message
    assert "Invalid JSON format" in refusal.value.message


@pytest.mark.asyncio
async def test_relative_change_examples_do_not_promise_clamping():
    result = await _tools_over(FakeAnomalyPlatform()).handle_action(
        "get_examples", {"alert_type": "relative_change"}
    )

    examples = result[0].text
    assert "RELATIVE_CHANGE" in examples or "INCREASES_BY" in examples
    assert "clamped to DAILY" not in examples


@pytest.fixture
def no_default_slack_channel():
    with patch("src.revenium_mcp_server.config_store.get_config_value", return_value=None):
        yield


def _threshold_alert_at(threshold):
    return {"name": "Any error", "metric": "ERROR_RATE", "threshold": threshold, "email": ADDRESS}


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_default_slack_channel")
class TestZeroThreshold:
    async def test_a_zero_threshold_creates_a_threshold_alert(self):
        platform = FakeAnomalyPlatform()

        await _tools_over(platform).handle_action(
            "create_threshold_alert", _threshold_alert_at(0)
        )

        assert platform.created_bodies, "the zero-threshold alert was not created"
        assert platform.created_bodies[-1]["threshold"] == 0.0

    async def test_a_zero_string_threshold_creates_a_threshold_alert(self):
        platform = FakeAnomalyPlatform()

        await _tools_over(platform).handle_action(
            "create_threshold_alert", _threshold_alert_at("0")
        )

        assert platform.created_bodies, "the zero-threshold alert was not created"
        assert platform.created_bodies[-1]["threshold"] == 0.0

    async def test_a_negative_threshold_is_refused_as_negative(self):
        platform = FakeAnomalyPlatform()

        with pytest.raises(ToolError) as refusal:
            await _tools_over(platform).handle_action(
                "create_threshold_alert", _threshold_alert_at(-5)
            )

        assert "missing" not in refusal.value.message.lower()
        assert "zero or more" in refusal.value.message
        assert platform.created_bodies == []

    async def test_a_boolean_threshold_is_refused(self):
        platform = FakeAnomalyPlatform()

        with pytest.raises(ToolError):
            await _tools_over(platform).handle_action(
                "create_threshold_alert", _threshold_alert_at(True)
            )

        assert platform.created_bodies == []

    async def test_a_zero_threshold_creates_a_budget_alert(self):
        platform = FakeAnomalyPlatform()

        await _tools_over(platform).handle_action(
            "create_cumulative_usage_alert",
            {"name": "Zero budget", "threshold": 0, "period": "monthly", "email": ADDRESS},
        )

        assert platform.created_bodies, "the zero-threshold budget alert was not created"
        assert platform.created_bodies[-1]["threshold"] == 0.0

    async def test_a_boolean_budget_threshold_is_refused(self):
        platform = FakeAnomalyPlatform()

        with pytest.raises(ToolError):
            await _tools_over(platform).handle_action(
                "create_cumulative_usage_alert",
                {"name": "Bool budget", "threshold": True, "period": "monthly", "email": ADDRESS},
            )

        assert platform.created_bodies == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_default_slack_channel")
class TestBooleanThresholdThroughTheRegisteredTool:
    """The registered signature must not turn a boolean into 1.0 before the handler sees it."""

    @staticmethod
    async def _call_registered(platform, arguments):
        from fastmcp import Client, FastMCP

        from src.revenium_mcp_server.tool_configuration.config import ToolConfig
        from src.revenium_mcp_server.tool_configuration.registry import (
            ToolConfigurationRegistry,
        )

        mcp = FastMCP("alert-bool-threshold")
        registry = ToolConfigurationRegistry(
            tool_config=ToolConfig.create_for_testing(profile="business")
        )
        await registry._register_manage_alerts(mcp)
        with patch.object(
            AlertManagement, "get_client", new=AsyncMock(return_value=platform)
        ), patch.object(
            AlertManagement, "_post_alert_creation_prompting", new=AsyncMock(return_value="")
        ):
            async with Client(mcp) as client:
                return await client.call_tool(
                    "manage_alerts", arguments, raise_on_error=False
                )

    @pytest.mark.parametrize("flag", [True, False], ids=["true", "false"])
    async def test_a_boolean_threshold_is_refused_for_a_threshold_alert(self, flag):
        platform = FakeAnomalyPlatform()

        result = await self._call_registered(
            platform, {"action": "create_threshold_alert", **_threshold_alert_at(flag)}
        )

        assert result.is_error
        assert platform.created_bodies == []

    @pytest.mark.parametrize("flag", [True, False], ids=["true", "false"])
    async def test_a_boolean_threshold_is_refused_for_a_simple_alert(self, flag):
        platform = FakeAnomalyPlatform()

        result = await self._call_registered(
            platform, {"action": "create_simple", **_threshold_alert_at(flag)}
        )

        assert result.is_error
        assert "threshold must be a number" in result.content[0].text
        assert platform.created_bodies == []

    @pytest.mark.parametrize("flag", [True, False], ids=["true", "false"])
    async def test_a_boolean_threshold_is_refused_for_a_budget_alert(self, flag):
        platform = FakeAnomalyPlatform()

        result = await self._call_registered(
            platform,
            {
                "action": "create_cumulative_usage_alert",
                "name": "Bool budget",
                "threshold": flag,
                "period": "monthly",
                "email": ADDRESS,
            },
        )

        assert result.is_error
        assert platform.created_bodies == []


REQUIRED_UPDATE_REFUSAL ="is required; send a value, or leave it out to keep the stored one"


@pytest.mark.asyncio
class TestNullAndEmptyUpdateInputs:
    """An empty required field is refused; a null or blank webhook list or percent flag changes nothing."""

    @staticmethod
    async def _preview_and_update(platform, anomaly_data):
        tools = _tools_over(platform)
        update = {"anomaly_id": "a1", "anomaly_data": anomaly_data}
        dry = await answer(tools.handle_action("update", {**update, "dry_run": True}))
        live = await answer(tools.handle_action("update", update))
        return dry, live

    @pytest.mark.parametrize("blank", ["", "  "], ids=["empty", "spaces"])
    @pytest.mark.parametrize(
        "field_name",
        ["alert_type", "metric_type", "operator_type", "tracking_period", "name", "periodDuration"],
    )
    async def test_an_empty_required_field_is_refused_alike_by_preview_and_update(
        self, field_name, blank
    ):
        platform = FakeAnomalyPlatform([threshold_alert("a1")])

        dry, live = await self._preview_and_update(platform, {field_name: blank})

        assert dry == live
        assert live[0] is True
        assert f"{field_name} {REQUIRED_UPDATE_REFUSAL}" in live[1]
        assert platform.updated_bodies == []

    @pytest.mark.parametrize("cleared", [None, ""], ids=["null", "blank"])
    @pytest.mark.parametrize("spelling", ["webhook_configurations", "webhookConfigurations"])
    async def test_a_null_webhook_list_changes_nothing(self, spelling, cleared):
        platform = FakeAnomalyPlatform([threshold_alert("a1", webhookConfigurations=["wh-1"])])

        dry, live = await self._preview_and_update(platform, {spelling: cleared})

        assert dry[0] is False
        assert "webhookConfigurations" not in dry[1]
        assert live[0] is False
        assert "Updated Successfully" in live[1]
        assert _sent_body(platform)["webhookConfigurations"] == ["wh-1"]
        assert platform.store["a1"]["webhookConfigurations"] == ["wh-1"]

    @pytest.mark.parametrize("cleared", [None, ""], ids=["null", "blank"])
    @pytest.mark.parametrize("stored_flag", [True, False])
    @pytest.mark.parametrize("spelling", ["is_percentage", "isPercentage"])
    async def test_a_null_percent_flag_keeps_the_stored_flag(self, spelling, stored_flag, cleared):
        platform = FakeAnomalyPlatform(
            [threshold_alert("a1", metricType="ERROR_RATE", isPercentage=stored_flag)]
        )

        dry, live = await self._preview_and_update(platform, {spelling: cleared})

        assert dry[0] is False
        assert "isPercentage" not in dry[1]
        assert live[0] is False
        assert _sent_body(platform)["isPercentage"] is stored_flag
        assert platform.store["a1"]["isPercentage"] is stored_flag


DEFAULT_ADDRESS = "default.recipient@example.com"
NOT_AN_ADDRESS_REFUSAL = "is not an email address; nothing was sent"
SPEND_ALERT = {
    "name": "Spend over budget",
    "alertType": "CUMULATIVE_USAGE",
    "metricType": "TOTAL_COST",
    "operatorType": "GREATER_THAN",
    "threshold": 1000000,
}


@pytest.fixture
def default_recipient():
    with patch(
        "src.revenium_mcp_server.tools_decomposed.alert_management.default_notification_email",
        return_value=DEFAULT_ADDRESS,
    ):
        yield


def _generic_create(**recipients):
    return {"anomaly_data": {**SPEND_ALERT, **recipients.pop("nested", {})}, **recipients}


GENERIC_CALLS = {
    "validate": ("validate", {}),
    "create": ("create", {}),
    "create dry run": ("create", {"dry_run": True}),
}
CONVENIENCE_CALLS = {
    "create_threshold_alert": {"name": "Spend spike", "threshold": 100},
    "create_cumulative_usage_alert": {"name": "Monthly spend", "threshold": 1000},
}
BAD_GENERIC_RECIPIENTS = {
    "workflow placeholder in email": ({"email": "<email to notify>"}, "email", "<email to notify>"),
    "nested notificationAddresses": (
        {"nested": {"notificationAddresses": ["not-an-email"]}},
        "notificationAddresses",
        "not-an-email",
    ),
    "flat list with one good and one bad": (
        {"notificationAddresses": [ADDRESS, "ops at example dot com"]},
        "notificationAddresses",
        "ops at example dot com",
    ),
}
BAD_CONVENIENCE_RECIPIENTS = {
    "workflow placeholder in email": ({"email": "<email to notify>"}, "email", "<email to notify>"),
    "notificationAddresses": (
        {"notificationAddresses": ["not-an-email"]},
        "notificationAddresses",
        "not-an-email",
    ),
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_default_slack_channel", "default_recipient")
class TestARecipientThatIsNotAnEmailAddress:
    """BACK-7685: a recipient that is not an address is refused before anything is sent."""

    @pytest.mark.parametrize("call", GENERIC_CALLS, ids=list(GENERIC_CALLS))
    @pytest.mark.parametrize("bad", BAD_GENERIC_RECIPIENTS, ids=list(BAD_GENERIC_RECIPIENTS))
    async def test_validate_create_and_its_dry_run_refuse_it_by_name(self, call, bad):
        action, extra = GENERIC_CALLS[call]
        recipients, field, value = BAD_GENERIC_RECIPIENTS[bad]
        platform = FakeAnomalyPlatform()

        failed, text = await answer(
            _tools_over(platform).handle_action(action, {**_generic_create(**dict(recipients)), **extra})
        )

        assert failed is True
        assert f"{field} '{value}' {NOT_AN_ADDRESS_REFUSAL}" in text
        assert "for example ops@example.com" in text
        assert "Validation passed" not in text
        assert platform.created_bodies == []

    @pytest.mark.parametrize("action", CONVENIENCE_CALLS, ids=list(CONVENIENCE_CALLS))
    @pytest.mark.parametrize("bad", BAD_CONVENIENCE_RECIPIENTS, ids=list(BAD_CONVENIENCE_RECIPIENTS))
    async def test_the_convenience_creates_refuse_it_by_name(self, action, bad):
        recipients, field, value = BAD_CONVENIENCE_RECIPIENTS[bad]
        platform = FakeAnomalyPlatform()

        failed, text = await answer(
            _tools_over(platform).handle_action(action, {**CONVENIENCE_CALLS[action], **recipients})
        )

        assert failed is True
        assert f"{field} '{value}' {NOT_AN_ADDRESS_REFUSAL}" in text
        assert platform.created_bodies == []

    async def test_a_real_address_is_sent_as_given(self):
        platform = FakeAnomalyPlatform()
        tools = _tools_over(platform)

        validated = await answer(tools.handle_action("validate", _generic_create(email=ADDRESS)))
        created = await answer(tools.handle_action("create", _generic_create(email=ADDRESS)))

        assert validated[0] is False and "Validation passed" in validated[1]
        assert created[0] is False
        assert platform.created_bodies[-1]["notificationAddresses"] == [ADDRESS]

    async def test_without_an_address_validate_passes_and_create_notifies_the_default(self):
        platform = FakeAnomalyPlatform()
        tools = _tools_over(platform)

        validated = await answer(tools.handle_action("validate", _generic_create()))
        created = await answer(tools.handle_action("create", _generic_create()))

        assert validated[0] is False and "Validation passed" in validated[1]
        assert created[0] is False
        assert platform.created_bodies[-1]["notificationAddresses"] == [DEFAULT_ADDRESS]

    @pytest.mark.parametrize("action", CONVENIENCE_CALLS, ids=list(CONVENIENCE_CALLS))
    async def test_a_convenience_create_without_an_address_notifies_the_default(self, action):
        platform = FakeAnomalyPlatform()

        failed, _ = await answer(_tools_over(platform).handle_action(action, CONVENIENCE_CALLS[action]))

        assert failed is False
        assert platform.created_bodies[-1]["notificationAddresses"] == [DEFAULT_ADDRESS]


MALFORMED_ADDRESSES = [
    "ops..team@example.com",
    ".ops@example.com",
    "ops.@example.com",
    "ops@-example.com",
    "ops@example-.com",
    "ops@example..com",
    "ops@exa_mple.com",
    "ops@example",
    "ops@10.0.0.1",
    "ops@example.c0m",
    "ops@example.c",
    "jos\u00e9@example.com",
    "ops@ex\u00e4mple.com",
    "ops@example.\u0661\u0662\u0663",
]
DELIVERABLE_ADDRESSES = [
    "ops+alerts@example.com",
    "jane.doe@example.com",
    "ops@mail.eu.example.com",
    "ops@my-company.example.com",
    "ops@example.technology",
    "o'brien@example.ie",
    "ops_team@example.co.uk",
    "ops@123.example.com",
    "ops@xn--bcher-kva.example.com",
]


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_default_slack_channel", "default_recipient")
class TestAnAddressThatOnlyLooksLikeOne:
    """BACK-7685: a recipient must be a mailbox address, not just text with an @ in it."""

    @pytest.mark.parametrize("address", MALFORMED_ADDRESSES)
    async def test_validate_refuses_it_by_name(self, address):
        platform = FakeAnomalyPlatform()

        failed, text = await answer(_tools_over(platform).handle_action("validate", _generic_create(email=address)))

        assert failed is True
        assert f"email '{address}' {NOT_AN_ADDRESS_REFUSAL}" in text

    @pytest.mark.parametrize("address", DELIVERABLE_ADDRESSES)
    async def test_a_deliverable_address_is_created_as_given(self, address):
        platform = FakeAnomalyPlatform()

        failed, _ = await answer(
            _tools_over(platform).handle_action("create", _generic_create(notificationAddresses=[address]))
        )

        assert failed is False
        assert platform.created_bodies[-1]["notificationAddresses"] == [address]


def _address_of_length(local_octets, label_octets=10, total_octets=None):
    """An ASCII address whose local part, first domain label and whole length are as asked."""
    local_part = "a" * local_octets
    domain = "b" * label_octets + ".example.com"
    while total_octets is not None and len(local_part) + 1 + len(domain) < total_octets:
        missing = total_octets - len(local_part) - 1 - len(domain)
        domain = "c" * min(missing - 1, 63) + "." + domain
    return f"{local_part}@{domain}"


OVERLONG_ADDRESSES = {
    "local part of 65 octets": _address_of_length(65),
    "domain label of 64 octets": _address_of_length(10, label_octets=64),
    "address of 255 octets": _address_of_length(64, label_octets=63, total_octets=255),
}
LONGEST_DELIVERABLE_ADDRESSES = {
    "local part of 64 octets": _address_of_length(64),
    "domain label of 63 octets": _address_of_length(10, label_octets=63),
    "address of 254 octets": _address_of_length(64, label_octets=63, total_octets=254),
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_default_slack_channel", "default_recipient")
class TestAnAddressLongerThanMailAllows:
    """BACK-7685: an address over the SMTP or DNS length limits cannot be delivered to."""

    @pytest.mark.parametrize("case", OVERLONG_ADDRESSES, ids=list(OVERLONG_ADDRESSES))
    async def test_validate_refuses_it_by_name(self, case):
        address = OVERLONG_ADDRESSES[case]
        platform = FakeAnomalyPlatform()

        failed, text = await answer(_tools_over(platform).handle_action("validate", _generic_create(email=address)))

        assert failed is True
        assert f"email '{address}' {NOT_AN_ADDRESS_REFUSAL}" in text

    @pytest.mark.parametrize("case", LONGEST_DELIVERABLE_ADDRESSES, ids=list(LONGEST_DELIVERABLE_ADDRESSES))
    async def test_the_longest_deliverable_address_is_created_as_given(self, case):
        address = LONGEST_DELIVERABLE_ADDRESSES[case]
        platform = FakeAnomalyPlatform()

        failed, _ = await answer(
            _tools_over(platform).handle_action("create", _generic_create(notificationAddresses=[address]))
        )

        assert failed is False
        assert platform.created_bodies[-1]["notificationAddresses"] == [address]


def _direct_create(alert_type="CUMULATIVE_USAGE", **fields):
    return {
        "email": ADDRESS,
        "anomaly_data": {
            "name": "Spend",
            "alertType": alert_type,
            "metricType": "TOTAL_COST",
            "threshold": 1000,
            **fields,
        },
    }


def _rules_create(rule_type="CUMULATIVE_USAGE", time_window=None, **fields):
    rule = {"rule_type": rule_type, "metric": "total_cost", "operator": ">", "value": 1000}
    if time_window is not None:
        rule["time_window"] = time_window
    return {
        "email": ADDRESS,
        "anomaly_data": {"name": "Spend", "detection_rules": [rule], **fields},
    }


async def _created(request):
    platform = FakeAnomalyPlatform()
    await _tools_over(platform).handle_action("create", copy.deepcopy(request))
    return platform.created_bodies[-1]


async def _refusals(request):
    platform = FakeAnomalyPlatform()
    texts = []
    for action in ("validate", "create"):
        refused, text = await answer(
            _tools_over(platform).handle_action(action, copy.deepcopy(request))
        )
        assert refused is True
        texts.append(text)
    assert platform.created_bodies == []
    return texts


@pytest.mark.asyncio
class TestThePeriodACreateNames:
    @pytest.mark.parametrize("build", [_direct_create, _rules_create], ids=["direct", "rules"])
    @pytest.mark.parametrize(
        "period, stored",
        [("daily", "DAILY"), ("weekly", "WEEKLY"), ("monthly", "MONTHLY"), ("quarterly", "QUARTERLY")],
    )
    async def test_a_budget_is_stored_with_the_period_asked_for(self, build, period, stored):
        platform = FakeAnomalyPlatform()
        request = {**build(), "period": period}

        preview = await answer(_tools_over(platform).handle_action("validate", copy.deepcopy(request)))
        await _tools_over(platform).handle_action("create", copy.deepcopy(request))

        assert f'"periodDuration": "{stored}"' in preview[1]
        assert platform.created_bodies[-1]["periodDuration"] == stored
        assert "period" not in platform.created_bodies[-1]

    @pytest.mark.parametrize(
        "request_body, first, second",
        [
            (_direct_create(period="monthly", periodDuration="WEEKLY"), "period 'monthly'", "periodDuration 'WEEKLY'"),
            (_rules_create(period="monthly", periodDuration="WEEKLY"), "period 'monthly'", "periodDuration 'WEEKLY'"),
            (_rules_create(time_window="weekly", period="monthly"), "period 'monthly'", "time_window 'weekly'"),
            (
                _direct_create(trackingPeriod="weekly", periodDuration="MONTHLY"),
                "trackingPeriod 'weekly'",
                "periodDuration 'MONTHLY'",
            ),
        ],
        ids=["direct", "rules", "rule-window", "tracking-period"],
    )
    async def test_two_periods_that_disagree_are_refused(self, request_body, first, second):
        for text in await _refusals(request_body):
            assert f"{first} and {second} disagree; send one of them. Nothing was created." in text

    @pytest.mark.parametrize(
        "request_body, stored",
        [
            (_rules_create(time_window="monthly", periodDuration="monthly"), "MONTHLY"),
            (_rules_create(period="monthly", periodDuration="monthly"), "MONTHLY"),
            (_rules_create("THRESHOLD", "24h", periodDuration="24h"), "DAILY"),
            (_rules_create("THRESHOLD", "24h", periodDuration="TWENTY_FOUR_HOURS"), "DAILY"),
            (_rules_create("THRESHOLD", "7d", periodDuration="SEVEN_DAYS"), "WEEKLY"),
            (_rules_create("THRESHOLD", "1h", periodDuration="one_hour"), "ONE_HOUR"),
            (_rules_create("THRESHOLD", "24h", periodDuration="twenty-four-hours"), "DAILY"),
            (_rules_create("THRESHOLD", "7d", periodDuration="seven days"), "WEEKLY"),
        ],
    )
    async def test_one_period_spelled_two_ways_is_created(self, request_body, stored):
        assert (await _created(request_body))["periodDuration"] == stored

    @pytest.mark.parametrize(
        "request_body, stored",
        [
            (_rules_create(trackingPeriod="monthly"), "MONTHLY"),
            (_direct_create(trackingPeriod="Monthly"), "MONTHLY"),
            (_direct_create("THRESHOLD", trackingPeriod="ONE_HOUR"), "ONE_HOUR"),
            (_direct_create("THRESHOLD", period="weekly"), "WEEKLY"),
            (_direct_create(tracking_period="monthly"), "MONTHLY"),
            (_rules_create(tracking_period="monthly"), "MONTHLY"),
            (_rules_create("THRESHOLD", period="7d"), "WEEKLY"),
            (_rules_create("THRESHOLD", periodDuration="TWENTY_FOUR_HOURS"), "DAILY"),
            (_rules_create(time_window="  ", period="monthly"), "MONTHLY"),
        ],
    )
    async def test_every_period_field_is_stored(self, request_body, stored):
        assert (await _created(request_body))["periodDuration"] == stored

    @pytest.mark.parametrize("build", [_direct_create, _rules_create], ids=["direct", "rules"])
    @pytest.mark.parametrize("fields", [{}, {"period": ""}, {"period": "  "}, {"trackingPeriod": 0}])
    async def test_a_budget_with_no_period_is_still_daily(self, build, fields):
        assert (await _created(build(**fields)))["periodDuration"] == "DAILY"

    @pytest.mark.parametrize("alert_type", ["CUMULATIVE_USAGE", "THRESHOLD"])
    async def test_a_period_the_alert_cannot_take_is_refused(self, alert_type):
        for text in await _refusals(_direct_create(alert_type, period="hourly")):
            assert f"period 'hourly' is not valid for a {alert_type} alert" in text
            assert "Nothing was created." in text

    @pytest.mark.parametrize("period", ["5m", "one_minute"])
    async def test_a_refused_rule_period_is_quoted_as_sent(self, period):
        for text in await _refusals(_rules_create("THRESHOLD", period=period)):
            assert f"period '{period}' is not valid" in text


@pytest.mark.asyncio
class TestTheWebhookADirectCreateNames:
    async def test_a_named_webhook_reaches_the_platform(self):
        body = await _created(_direct_create(webhookConfigurations=["wh-1"]))
        assert body["webhookConfigurations"] == ["wh-1"]

    async def test_a_null_webhook_is_created_without_one(self):
        assert "webhookConfigurations" not in await _created(_direct_create(webhookConfigurations=None))
