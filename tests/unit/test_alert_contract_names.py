"""BACK-4704: alert metric and window names are ones the platform's alert contract accepts."""

import inspect
import json
import re
import time
from pathlib import Path
from typing import Optional, Set
from unittest.mock import AsyncMock, patch

import pytest

from src.revenium_mcp_server.alerts import anomaly_manager
from src.revenium_mcp_server.common.error_handling import ToolError
from src.revenium_mcp_server.tools_decomposed import alert_management
from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement
from src.revenium_mcp_server.validators import InputValidator
from tests.unit.anomaly_platform_fake import FakeAnomalyPlatform
from tests.unit._helpers_registered_closures import call_through_the_boundary
from tests.unit._server_skills import skill_call

REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = REPO_ROOT / "specs" / "openapi" / "hypercurrent.json"
OWNER = "owner@example.com"

METRICS_KNOWN_BEFORE_THE_FIX = [
    "total_cost",
    "cost_per_transaction",
    "tokens_per_second",
    "requests_per_second",
    "token_count",
    "input_token_count",
    "output_token_count",
    "cached_token_count",
    "error_rate",
    "error_count",
    "tokens_per_minute",
    "requests_per_minute",
]
WINDOWS_KNOWN_BEFORE_THE_FIX = [
    "1m", "5m", "10m", "15m", "30m", "1h", "2h", "4h", "8h", "12h", "1d",
    "daily", "weekly", "monthly", "quarterly", "24h", "7d", "30d", None,
]
REFUSED_FOR_A_THRESHOLD_RULE = {"ONE_MINUTE", "FIVE_MINUTES", "TEN_MINUTES"}
# The published contract also lists TWENTY_FOUR_HOURS and SEVEN_DAYS, yet the platform's
# tracking-period check in AIAnomalyService refuses both with HTTP 404 (seen live on dev).
PERIODS_THE_PLATFORM_ACCEPTS = {
    "FIFTEEN_MINUTES", "THIRTY_MINUTES", "ONE_HOUR", "TWELVE_HOURS",
    "DAILY", "WEEKLY", "MONTHLY", "QUARTERLY", "THIRTY_DAYS",
}
ACCEPTED_THRESHOLD_WINDOWS = ["15m", "30m", "1h", "12h", "24h", "1d", "7d", "30d"]
PERIOD_MINUTES_THE_THRESHOLD_ACTION_ACCEPTS = {15, 30, 60, 720, 1440}
PERIOD_MINUTES_EXAMPLE = re.compile(r"period_minutes\s*=\s*(\d+)")
# Left as it is until the sibling pull request for BACK-4701 merges: it edits the line above it.
DEFERRED_EXAMPLE_LINES = frozenset(
    {'create_threshold_alert(name="Cost Spike", threshold=100, period_minutes=5)'}
)


def _contract_enum(field: str, snapshot: Path = SNAPSHOT) -> Set[str]:
    """The ``AIAnomalyResource_Write`` enum for ``field`` as the committed snapshot declares it."""
    if snapshot == SNAPSHOT and not snapshot.exists():
        pytest.skip(
            "specs/openapi/ is internal-only and not part of the public export "
            "(see public-allowlist-mcp.txt); the contract checks run in the internal repo"
        )
    spec = json.loads(snapshot.read_text())
    write_schema = spec["components"]["schemas"]["AIAnomalyResource_Write"]
    return set(write_schema["properties"][field]["enum"])


def _rule(metric: str = "total_cost", window: Optional[str] = "15m", **extra):
    rule = {"rule_type": "THRESHOLD", "metric": metric, "operator": ">", "value": 5}
    if window is not None:
        rule["time_window"] = window
    rule.update(extra)
    return {"name": "Contract check", "detection_rules": [rule]}


@pytest.fixture(autouse=True)
def no_default_slack_channel():
    with patch("src.revenium_mcp_server.config_store.get_config_value", return_value=None):
        yield


@pytest.fixture
def owner_email():
    with patch(
        "src.revenium_mcp_server.tools_decomposed.alert_management.default_notification_email",
        return_value=OWNER,
    ), patch(
        "src.revenium_mcp_server.alerts.semantic_processor.default_notification_email",
        return_value=OWNER,
    ):
        yield OWNER


@pytest.fixture
def platform():
    return FakeAnomalyPlatform()


@pytest.fixture
def tools(platform):
    alert_tools = AlertManagement()
    alert_tools.get_client = AsyncMock(return_value=platform)
    alert_tools._post_alert_creation_prompting = AsyncMock(return_value="")
    return alert_tools


class TestDetectionRulesConvertToContractNames:
    @pytest.mark.parametrize(
        "metric, window",
        [(metric, "15m") for metric in METRICS_KNOWN_BEFORE_THE_FIX]
        + [("total_cost", window) for window in WINDOWS_KNOWN_BEFORE_THE_FIX],
    )
    def test_every_converted_name_is_one_the_platform_contract_lists(self, metric, window):
        metrics = _contract_enum("metricType")
        periods = _contract_enum("periodDuration")

        try:
            converted = InputValidator.convert_to_api_format(_rule(metric, window))
        except ToolError:
            return

        assert converted["metricType"] in metrics
        assert converted["periodDuration"] in periods
        assert converted["periodDuration"] in PERIODS_THE_PLATFORM_ACCEPTS
        assert converted["periodDuration"] not in REFUSED_FOR_A_THRESHOLD_RULE

    @pytest.mark.parametrize(
        "window, expected", [("24h", "DAILY"), ("1d", "DAILY"), ("7d", "WEEKLY"), ("30d", "THIRTY_DAYS")]
    )
    def test_day_and_week_windows_convert_to_periods_the_platform_accepts(self, window, expected):
        converted = InputValidator.convert_to_api_format(_rule(window=window))

        assert converted["periodDuration"] == expected

    def test_the_unknown_window_refusal_message_names_every_accepted_window(self):
        with pytest.raises(ToolError) as refusal:
            InputValidator.convert_to_api_format(_rule(window="2h"))

        assert f"accepted: {', '.join(ACCEPTED_THRESHOLD_WINDOWS)}" in str(refusal.value)

    @pytest.mark.parametrize(
        "metric, expected",
        [("tokens_per_minute", "TOKENS_PER_MINUTE"), ("requests_per_minute", "REQUESTS_PER_MINUTE")],
    )
    def test_per_minute_throughput_metrics_convert(self, metric, expected):
        converted = InputValidator.convert_to_api_format(_rule(metric))

        assert converted["metricType"] == expected

    def test_a_threshold_rule_without_a_window_gets_fifteen_minutes(self):
        converted = InputValidator.convert_to_api_format(_rule(window=None))

        assert converted["periodDuration"] == "FIFTEEN_MINUTES"

    @pytest.mark.parametrize("window", ["1m", "5m", "10m"])
    def test_a_window_under_fifteen_minutes_is_refused_for_a_threshold_rule(self, window):
        with pytest.raises(ToolError) as refusal:
            InputValidator.convert_to_api_format(_rule(window=window))

        assert "FIFTEEN_MINUTES" in str(refusal.value)

    @pytest.mark.parametrize(
        "metric, per_minute",
        [("tokens_per_second", "tokens_per_minute"), ("requests_per_second", "requests_per_minute")],
    )
    def test_a_per_second_metric_is_refused_naming_the_per_minute_one(self, metric, per_minute):
        with pytest.raises(ToolError) as refusal:
            InputValidator.convert_to_api_format(_rule(metric))

        assert per_minute in str(refusal.value)


VERY_LONG_FILLERS = {
    "failed_requests": "failed requests ",
    "not_failed_requests": "not failed requests ",
    "calls_retrying_failed_requests": "calls retrying failed requests ",
    "requests": "requests ",
    "slow_model": "slow model ",
    "cost_per_request": "cost per request ",
    "error": "error ",
    "one_word": "x",
    "spaces": " ",
    "digits": "1",
    "dashes": "-",
    "underscores": "_",
    "line_breaks": "\n",
}


def very_long_text(filler: str) -> str:
    filling = (filler * 16_000)[:16_000]
    return f"Alert when {filling} exceed 100 {filling} per hour"


@pytest.mark.asyncio
@pytest.mark.usefixtures("owner_email")
class TestTheCreateActionSendsOnlyContractNames:
    async def test_detection_rules_with_a_five_minute_window_create_nothing(self, tools, platform):
        with pytest.raises(ToolError) as refusal:
            await tools.handle_action("create", {"anomaly_data": _rule(window="5m")})

        assert "FIFTEEN_MINUTES" in str(refusal.value)
        assert platform.created_bodies == []

    async def test_an_unknown_window_is_refused_and_nothing_is_created(self, tools, platform):
        with pytest.raises(ToolError) as refusal:
            await tools.handle_action("create", {"anomaly_data": _rule(window="2h")})

        assert "2h" in str(refusal.value)
        assert platform.created_bodies == []

    async def test_a_detection_rules_dry_run_refuses_what_the_live_create_refuses(
        self, tools, platform
    ):
        with pytest.raises(ToolError) as previewed:
            await tools.handle_action(
                "create", {"anomaly_data": _rule(window="2h"), "dry_run": True}
            )
        with pytest.raises(ToolError) as created:
            await tools.handle_action("create", {"anomaly_data": _rule(window="2h")})

        assert previewed.value.message == created.value.message
        assert "2h" in previewed.value.message
        assert platform.created_bodies == []

    async def test_a_plain_text_threshold_alert_without_a_window_is_sent_with_fifteen_minutes(
        self, tools, platform, owner_email
    ):
        await tools.handle_action(
            "create_from_text", {"text": "alert when cost per transaction exceeds 5"}
        )

        body = platform.created_bodies[-1]
        assert body["metricType"] == "COST_PER_TRANSACTION"
        assert body["periodDuration"] == "FIFTEEN_MINUTES"

    @pytest.mark.parametrize(
        "text, metric",
        [
            ("monthly tool calls budget of 1000", "TOOL_CALL_COUNT"),
            ("monthly tool cost budget of $50", "TOOL_COST"),
            ("monthly cost budget of $50", "TOTAL_COST"),
        ],
    )
    async def test_a_plain_text_budget_without_a_comparison_word_keeps_its_metric(
        self, tools, platform, owner_email, text, metric
    ):
        await tools.handle_action("create_from_text", {"text": text})

        body = platform.created_bodies[-1]
        assert body["metricType"] == metric
        assert body["alertType"] == "CUMULATIVE_USAGE"

    async def test_plain_text_tokens_per_minute_is_sent_as_tokens_per_minute(
        self, tools, platform, owner_email
    ):
        await tools.handle_action(
            "create_from_text", {"text": "Alert when tokens per minute exceed 1000"}
        )

        body = platform.created_bodies[-1]
        assert body["metricType"] == "TOKENS_PER_MINUTE"
        assert body["periodDuration"] == "FIFTEEN_MINUTES"

    async def test_a_rate_per_second_in_plain_text_is_refused_not_read_as_per_minute(
        self, tools, platform, owner_email
    ):
        with pytest.raises(ToolError) as refusal:
            await tools.handle_action(
                "create_from_text", {"text": "Alert when token rate exceeds 100 per second"}
            )

        assert "tokens_per_minute" in str(refusal.value)
        assert platform.created_bodies == []

    async def test_a_request_rate_per_second_in_plain_text_is_refused(
        self, tools, platform, owner_email
    ):
        with pytest.raises(ToolError) as refusal:
            await tools.handle_action(
                "create_from_text", {"text": "Alert when request rate exceeds 50 per second"}
            )

        assert "requests_per_minute" in str(refusal.value)
        assert platform.created_bodies == []

    async def test_a_second_alert_in_plain_text_creates_the_per_minute_alert(
        self, tools, platform, owner_email
    ):
        """BACK-4800: "a second alert" names a second alert, not a per-second rate."""
        await tools.handle_action(
            "create_from_text", {"text": "Add a second alert when token rate exceeds 900000"}
        )

        body = platform.created_bodies[-1]
        assert body["metricType"] == "TOKENS_PER_MINUTE"
        assert body["threshold"] == 900000
        assert body["alertType"] == "THRESHOLD"
        assert body["periodDuration"] == "FIFTEEN_MINUTES"

    async def test_a_rate_without_a_unit_in_plain_text_is_per_minute(
        self, tools, platform, owner_email
    ):
        await tools.handle_action(
            "create_from_text", {"text": "Alert when token rate exceeds 100"}
        )

        assert platform.created_bodies[-1]["metricType"] == "TOKENS_PER_MINUTE"

    @pytest.mark.parametrize(
        "text, metric, threshold, period",
        [
            ("Alert when daily API calls exceed 5000", "REQUEST_COUNT", 5000, "DAILY"),
            ("Alert when requests exceed 1000 per hour", "REQUEST_COUNT", 1000, "ONE_HOUR"),
            ("Alert when requests exceed 1000 per 15 minutes", "REQUEST_COUNT", 1000, "FIFTEEN_MINUTES"),
            ("Alert when request count exceeds 1000 per day", "REQUEST_COUNT", 1000, "DAILY"),
            ("Alert when request_count exceeds 1000 per day", "REQUEST_COUNT", 1000, "DAILY"),
            ("Check every minute whether daily API calls exceed 5000", "REQUEST_COUNT", 5000, "DAILY"),
            (
                "Alert when daily API calls exceed 5000 so we stay under our rate limit",
                "REQUEST_COUNT",
                5000,
                "DAILY",
            ),
            ("Alert when API calls drop below a min of 5000 per day", "REQUEST_COUNT", 5000, "DAILY"),
            ("Alert when requests exceed 100 per minute", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when API calls exceed 100 a minute", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when API calls exceed 100/min", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when the rate of API calls exceeds 100", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests_per_minute exceeds 100", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when REQUESTS_PER_MINUTE is above 100", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests-per-minute exceed 100", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 rpm", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 in one minute", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 per 1 min", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 in 1 min", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 per 1min", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requestsPerMinute exceeds 100", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 every min", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 in the last minute", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 within 1 min", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 in the last 1 mins", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 per 60 seconds", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100/m", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 minutely", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Check every min whether daily API calls exceed 5000", "REQUEST_COUNT", 5000, "DAILY"),
            ("Alert when requests exceed 1000 per 15 min", "REQUEST_COUNT", 1000, "FIFTEEN_MINUTES"),
            ("Alert when API calls drop below a min of 5000", "REQUEST_COUNT", 5000, "FIFTEEN_MINUTES"),
            ("Alert when daily requestsPerMinute exceeds 100", "REQUESTS_PER_MINUTE", 100, "DAILY"),
            ("Alert when requests exceed 100 per 1min over the last hour", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when daily calls from Amin exceed 5000", "REQUEST_COUNT", 5000, "DAILY"),
            ("Check every min whether biweekly requests exceed 1000", "REQUEST_COUNT", 1000, "WEEKLY"),
            (
                "Alert when requests from upper-secondary schools exceed 100 per minute",
                "REQUESTS_PER_MINUTE",
                100,
                "FIFTEEN_MINUTES",
            ),
            (
                "Alert when requests exceed 100 per minute for the paper_secondary app",
                "REQUESTS_PER_MINUTE",
                100,
                "FIFTEEN_MINUTES",
            ),
            ("Alert when requestsRate exceeds 100", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when callsRate exceeds 100", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when requests exceed 100 RPMs", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            (
                "Alert when requests exceed 100 per minute for the rps app",
                "REQUESTS_PER_MINUTE",
                100,
                "FIFTEEN_MINUTES",
            ),
            (
                "Alert when requests exceed 100 per minute for the paper_sec app",
                "REQUESTS_PER_MINUTE",
                100,
                "FIFTEEN_MINUTES",
            ),
            (
                "Alert when requests exceed 100 per minute per 10 second-year students",
                "REQUESTS_PER_MINUTE",
                100,
                "FIFTEEN_MINUTES",
            ),
            (
                "Alert when requests from v2 rps exceed 100 per minute",
                "REQUESTS_PER_MINUTE",
                100,
                "FIFTEEN_MINUTES",
            ),
            (
                "Alert when requests from 10 rps-gateway clients exceed 100 per minute",
                "REQUESTS_PER_MINUTE",
                100,
                "FIFTEEN_MINUTES",
            ),
            (
                "Alert when requests exceed 100 per 60seconds",
                "REQUESTS_PER_MINUTE",
                100,
                "FIFTEEN_MINUTES",
            ),
            ("Alert when request count exceeds 5000", "REQUEST_COUNT", 5000, "FIFTEEN_MINUTES"),
            ("Alert when request count exceeds 1 billion", "REQUEST_COUNT", 1_000_000_000, "FIFTEEN_MINUTES"),
            ("Alert when billable request count exceeds 5000", "REQUEST_COUNT", 5000, "FIFTEEN_MINUTES"),
        ],
    )
    async def test_calls_in_plain_text_are_a_count_unless_the_text_asks_for_a_rate(
        self, tools, platform, owner_email, text, metric, threshold, period
    ):
        await tools.handle_action("create_from_text", {"text": text})

        body = platform.created_bodies[-1]
        assert (body["metricType"], body["threshold"], body["periodDuration"]) == (
            metric,
            threshold,
            period,
        )

    @pytest.mark.parametrize(
        "text, metric, threshold",
        [
            ("Alert when costs exceed $50 regardless of request count", "TOTAL_COST", 50),
            ("Alert when cost exceeds $50 regardless of request count", "TOTAL_COST", 50),
            ("Alert when error count exceeds 10 regardless of request_count", "ERROR_COUNT", 10),
            ("Alert when token count exceeds 1000 regardless of requests_per_second", "TOKEN_COUNT", 1000),
            ("Alert when token count exceeds 1000 regardless of requests_per_sec", "TOKEN_COUNT", 1000),
            ("Alert when the budget exceeds 50 whatever the request count", "TOTAL_COST", 50),
            ("Alert when we exceed 50 dollars whatever the request count", "TOTAL_COST", 50),
            ("Alert when we exceed 50 USD whatever the request count", "TOTAL_COST", 50),
            ("Alert when our bill exceeds 50 whatever the request count", "TOTAL_COST", 50),
            ("Alert when our bills exceed 50 whatever the request count", "TOTAL_COST", 50),
            ("Alert when billing exceeds 50 whatever the request count", "TOTAL_COST", 50),
            ("Alert when tool cost exceeds $50 regardless of request count", "TOOL_COST", 50),
        ],
    )
    async def test_a_request_count_named_beside_another_measure_does_not_replace_it(
        self, tools, platform, owner_email, text, metric, threshold
    ):
        await tools.handle_action("create_from_text", {"text": text})

        body = platform.created_bodies[-1]
        assert (body["metricType"], body["threshold"]) == (metric, threshold)

    @pytest.mark.parametrize(
        "text",
        [
            "Alert when requests exceed 50 per second",
            "Alert when requests_per_second exceeds 50",
            "Alert when requests-per-second exceed 50",
            "Alert when requestsPerSecond exceeds 50",
            "Alert when requests exceed 50 rps",
            "Alert when API calls exceed 50rps",
            "Alert when requests_per_sec exceeds 50",
            "Alert when requests-per-sec exceed 50",
            "Alert when requests exceed 50 per 1 second",
            "Alert when requests exceed 50 per 10 seconds",
            "Alert when the rate of requests exceeds 50 rps",
            "Alert when requests exceed 50 thousand rps",
            "Alert when requests exceed 50 per 1,000 seconds",
            "Alert when requests rps exceeds 50",
            "Alert when requests exceed an rps of 50",
            "Alert when requests exceed 50 qps",
            "Alert when requests exceed 50 per 1 sec",
            "Alert when requests exceed 50 per 10 sec",
            "Alert when requests exceed 50 per 10s",
            "Alert when requests exceed 50 in 1 second",
            "Alert when requests_per_10_seconds exceeds 50",
            "Alert when requestsPerSec exceeds 50",
            "Alert when rps for API calls exceeds 50",
            "Alert when daily requests per second exceed 50",
        ],
    )
    async def test_calls_per_second_in_plain_text_are_refused(
        self, tools, platform, owner_email, text
    ):
        with pytest.raises(ToolError) as refusal:
            await tools.handle_action("create_from_text", {"text": text})

        assert "requests_per_minute" in str(refusal.value)
        assert platform.created_bodies == []

    @pytest.mark.parametrize(
        "text, metric, threshold, period",
        [
            ("Failed requests exceed 100 per hour", "ERROR_COUNT", 100, "ONE_HOUR"),
            ("Alert when errors in API calls exceed 10 per hour", "ERROR_COUNT", 10, "ONE_HOUR"),
            ("Alert when API call failures exceed 10 per hour", "ERROR_COUNT", 10, "ONE_HOUR"),
            ("Alert when requests that fail exceed 100 per hour", "ERROR_COUNT", 100, "ONE_HOUR"),
            ("Alert when more than 100 requests fail per hour", "ERROR_COUNT", 100, "ONE_HOUR"),
            ("Alert when failed requests hit 100 per hour", "ERROR_COUNT", 100, "ONE_HOUR"),
            ("Notify me if failed requests, per customer, exceed 100 per hour", "ERROR_COUNT", 100, "ONE_HOUR"),
            ("Check each minute whether failed API calls exceed 50 per day", "ERROR_COUNT", 50, "DAILY"),
            ("Alert when over 100 API calls per hour fail", "ERROR_COUNT", 100, "ONE_HOUR"),
            ("Alert when 100 API calls to OpenAI fail per hour", "ERROR_COUNT", 100, "ONE_HOUR"),
            ("Alert when errors exceed 10 per hour for API calls", "ERROR_COUNT", 10, "ONE_HOUR"),
            ("Alert when more than 5% of requests fail", "ERROR_RATE", 5, "FIFTEEN_MINUTES"),
            ("Cost per API call exceeds $1", "COST_PER_TRANSACTION", 1, "FIFTEEN_MINUTES"),
            ("Alert when API calls cost more than $1 each", "COST_PER_TRANSACTION", 1, "FIFTEEN_MINUTES"),
            ("Cost of API calls exceeds $500", "TOTAL_COST", 500, "FIFTEEN_MINUTES"),
            ("Alert when API call costs exceed $500 per day", "TOTAL_COST", 500, "DAILY"),
            ("Alert when requests for the error-tracker app exceed 100 per hour", "REQUEST_COUNT", 100, "ONE_HOUR"),
            ("Alert when requests that failed over to Azure exceed 100 per hour", "REQUEST_COUNT", 100, "ONE_HOUR"),
            ("Alert when more than 100 requests from Fast Fail per day", "REQUEST_COUNT", 100, "DAILY"),
            ("Alert when failed and successful requests exceed 1000 per hour", "REQUEST_COUNT", 1000, "ONE_HOUR"),
            ("Alert when requests other than failed requests exceed 1000 per hour", "REQUEST_COUNT", 1000, "ONE_HOUR"),
            ("Alert when calls to customers that failed KYC exceed 100 per day", "REQUEST_COUNT", 100, "DAILY"),
            ("Alert when requests that return error pages exceed 100 per hour", "REQUEST_COUNT", 100, "ONE_HOUR"),
            ("Alert when requests that fail a check exceed 60 per day", "REQUEST_COUNT", 60, "DAILY"),
            ("Alert when failed jobs make requests exceed 100 per hour", "REQUEST_COUNT", 100, "ONE_HOUR"),
            ("Alert when 100 errors-app calls exceed the hourly norm", "REQUEST_COUNT", 100, "ONE_HOUR"),
            ("Alert when slow tier API calls exceed 500 per day", "REQUEST_COUNT", 500, "DAILY"),
            ("Alert when Slow Food API calls exceed 1000 per day", "REQUEST_COUNT", 1000, "DAILY"),
            ("Alert when Failed Payments Inc requests exceed 100 per day", "REQUEST_COUNT", 100, "DAILY"),
            ("Alert when timed-out requests exceed 30 per day", "REQUEST_COUNT", 30, "DAILY"),
            ("Alert when API calls to the cost per call page exceed 100 per day", "REQUEST_COUNT", 100, "DAILY"),
            ("Alert when requests exceed 1000 per hour so failed requests do not pile up", "REQUEST_COUNT", 1000, "ONE_HOUR"),
            ("Alert when successful and failed requests exceed 1000 per hour", "REQUEST_COUNT", 1000, "ONE_HOUR"),
            ("Alert when API calls exceed 5000 per day, whatever the cost per call", "REQUEST_COUNT", 5000, "DAILY"),
            ("Alert when requests exceed 1000 per hour, about 0.3 qps", "REQUEST_COUNT", 1000, "ONE_HOUR"),
            ("Alert when requests from RPS exceed 5000 per day", "REQUEST_COUNT", 5000, "DAILY"),
            ("Check once per 30 sec whether daily API calls exceed 5000", "REQUEST_COUNT", 5000, "DAILY"),
            ("Alert when request count for the invoices app exceeds 5000", "REQUEST_COUNT", 5000, "FIFTEEN_MINUTES"),
            ("Daily API calls exceed 5000 so we stay under our request rate limit", "REQUEST_COUNT", 5000, "DAILY"),
            ("Alert when API calls exceed our request rate limit of 100", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when invoices exceed 50 whatever the request count", "TOTAL_COST", 50, "FIFTEEN_MINUTES"),
            ("Alert when the billed amount exceeds 50 whatever the request count", "TOTAL_COST", 50, "FIFTEEN_MINUTES"),
            ("Alert when we exceed 50 euros whatever the request count", "TOTAL_COST", 50, "FIFTEEN_MINUTES"),
            ("Alert when Failed API calls exceed 100 per hour", "ERROR_COUNT", 100, "ONE_HOUR"),
            ("Alert when Failed LLM calls exceed 90 per day", "ERROR_COUNT", 90, "DAILY"),
            ("Alert when Failed HTTP requests exceed 90 per day", "ERROR_COUNT", 90, "DAILY"),
            ("Alert when errors per hour on API calls exceed 30", "ERROR_COUNT", 30, "ONE_HOUR"),
            ("Alert when requests returning 500 errors exceed 30 per hour", "ERROR_COUNT", 30, "ONE_HOUR"),
            ("Alert when more than 30 requests per hour return 500 errors", "ERROR_COUNT", 30, "ONE_HOUR"),
            ("Alert when requests with error codes exceed 30 per hour", "ERROR_COUNT", 30, "ONE_HOUR"),
            ("Alert when requests with status failed exceed 30 per hour", "ERROR_COUNT", 30, "ONE_HOUR"),
            ("Alert when requests marked as failed exceed 30 per hour", "ERROR_COUNT", 30, "ONE_HOUR"),
            ("Alert when requests with 404 error pages exceed 30 per hour", "REQUEST_COUNT", 30, "ONE_HOUR"),
            ("Alert when requests marked failed by QA exceed 30 per hour", "REQUEST_COUNT", 30, "ONE_HOUR"),
            ("Alert when Slow AI Labs requests exceed 90 per day", "REQUEST_COUNT", 90, "DAILY"),
            ("Alert when cost per day for API calls exceeds $300", "TOTAL_COST", 300, "DAILY"),
            ("Alert when cost per hour of API calls exceeds $300", "TOTAL_COST", 300, "ONE_HOUR"),
            ("Alert when invoices exceed 60 per day whatever the request count", "TOTAL_COST", 60, "DAILY"),
            ("Alert when cost per tool call exceeds $1", "TOTAL_COST", 1, "FIFTEEN_MINUTES"),
            ("Alert when the pull request reviewer exceeds $25", "TOTAL_COST", 25, "FIFTEEN_MINUTES"),
            ("Alert when the call center bot exceeds $500", "TOTAL_COST", 500, "FIFTEEN_MINUTES"),
            ("Alert when a call center bot exceeds $500", "TOTAL_COST", 500, "FIFTEEN_MINUTES"),
            ("Alert when each request handler exceeds $31", "TOTAL_COST", 31, "FIFTEEN_MINUTES"),
            ("Alert when one call center exceeds $310", "TOTAL_COST", 310, "FIFTEEN_MINUTES"),
            ("Alert when we go over $7 per pull request", "TOTAL_COST", 7, "FIFTEEN_MINUTES"),
            ("Alert when we go over $7 per call center", "TOTAL_COST", 7, "FIFTEEN_MINUTES"),
            ("Alert when failed requests retry more than 410 times per hour", "ERROR_COUNT", 410, "ONE_HOUR"),
            ("Alert when API calls triggering failed requests exceed 410 per hour", "ERROR_COUNT", 410, "ONE_HOUR"),
            ("Alert when requests for failed call retries exceed 410 per hour", "REQUEST_COUNT", 410, "ONE_HOUR"),
            ("Monitor API calls for failed requests above 310 per hour", "ERROR_COUNT", 310, "ONE_HOUR"),
            ("Alert when API calls resulting in failed requests exceed 310 per hour", "ERROR_COUNT", 310, "ONE_HOUR"),
            ("Alert when API calls returning failed requests exceed 310 per hour", "ERROR_COUNT", 310, "ONE_HOUR"),
            ("Alert when requests to resend failed calls exceed 310 per hour", "REQUEST_COUNT", 310, "ONE_HOUR"),
            ("Alert when API calls handling failed requests exceed 310 per hour", "REQUEST_COUNT", 310, "ONE_HOUR"),
            ("Alert when API calls for failed request recovery exceed 310 per hour", "REQUEST_COUNT", 310, "ONE_HOUR"),
            ("Alert when API calls that retry failed requests exceed 240 per hour", "REQUEST_COUNT", 240, "ONE_HOUR"),
            ("Alert when calls by the failed request handler exceed 240 per hour", "REQUEST_COUNT", 240, "ONE_HOUR"),
            ("Alert when requests to the slow requests endpoint exceed 240 per hour", "REQUEST_COUNT", 240, "ONE_HOUR"),
            ("Alert when requests that are failed calls exceed 240 per hour", "ERROR_COUNT", 240, "ONE_HOUR"),
            ("Alert when API calls cost per request exceeds $1", "COST_PER_TRANSACTION", 1, "FIFTEEN_MINUTES"),
            ("Alert when failed payments create API calls above 230 per hour", "REQUEST_COUNT", 230, "ONE_HOUR"),
            ("Alert when a failed job creates requests above 230 per hour", "REQUEST_COUNT", 230, "ONE_HOUR"),
            ("Alert when slow pages generate requests above 230 per hour", "REQUEST_COUNT", 230, "ONE_HOUR"),
            ("Alert when failed jobs get requests above 230 per hour", "REQUEST_COUNT", 230, "ONE_HOUR"),
            ("Alert when cost per pull request exceeds $12", "TOTAL_COST", 12, "FIFTEEN_MINUTES"),
            ("Alert when the cost of a pull request exceeds $12", "TOTAL_COST", 12, "FIFTEEN_MINUTES"),
            ("Alert when cost per support call exceeds $12", "TOTAL_COST", 12, "FIFTEEN_MINUTES"),
            ("Alert when cost per call center exceeds $12", "TOTAL_COST", 12, "FIFTEEN_MINUTES"),
            ("Alert when API calls that retry a failed request exceed 280 per hour", "REQUEST_COUNT", 280, "ONE_HOUR"),
            ("Alert when failed requests exceed 100 per hour regardless of the failure rate", "ERROR_COUNT", 100, "ONE_HOUR"),
            ("Alert when failed API calls exceed 40 per day whatever the failure rate", "ERROR_COUNT", 40, "DAILY"),
            ("Regardless of the failure rate, alert when failed requests exceed 100 per hour", "ERROR_COUNT", 100, "ONE_HOUR"),
            ("Alert when failed requests exceed 5, as a share of all requests", "ERROR_RATE", 5, "FIFTEEN_MINUTES"),
            ("Alert when the failure rate of API calls exceeds 5 regardless of volume", "ERROR_RATE", 5, "FIFTEEN_MINUTES"),
            ("Alert when API calls exceed our request rate limit of 100 during the last hour", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when API calls exceed the request rate limit (100) during the last hour", "REQUESTS_PER_MINUTE", 100, "FIFTEEN_MINUTES"),
            ("Alert when API calls go over the request rate limit of 100 per hour", "REQUEST_COUNT", 100, "ONE_HOUR"),
            ("Alert when daily API calls exceed 5000, under our request rate limit of 100", "REQUEST_COUNT", 5000, "DAILY"),
            ("Alert when API calls cost more than $1 each per day", "COST_PER_TRANSACTION", 1, "DAILY"),
            ("Alert when failed requests from the cost team exceed 50 per day", "ERROR_COUNT", 50, "DAILY"),
            ("Alert when failed requests exceed 50 per day regardless of the cost of requests", "ERROR_COUNT", 50, "DAILY"),
        ],
    )
    async def test_calls_are_stored_as_the_measure_the_text_names(
        self, tools, platform, owner_email, text, metric, threshold, period
    ):
        await tools.handle_action("create_from_text", {"text": text})

        body = platform.created_bodies[-1]
        assert (body["metricType"], body["threshold"], body["periodDuration"]) == (metric, threshold, period)

    @pytest.mark.parametrize(
        "text, advice",
        [
            ("Slow requests exceed 20 per hour", "'metricType': 'DURATION'"),
            ("Alert when more than 20 requests per hour are slow", "'metricType': 'DURATION'"),
            ("Alert when slow login requests exceed 20 per hour", "'metricType': 'DURATION'"),
            ("Alert when failed login requests exceed 100 per hour", "'metricType': 'ERROR_COUNT'"),
            ("Alert when failed checkout-bot requests exceed 100 per hour", "'metricType': 'ERROR_COUNT'"),
            ("Alert when failed OpenAI requests exceed 100 per hour", "'metricType': 'ERROR_COUNT'"),
            ("Alert when expensive requests exceed 20 per hour", "cost per request exceeds"),
            ("Alert when more than 20 expensive requests per day", "cost per request exceeds"),
            ("Alert when costs of failed requests exceed $50", "cost per request exceeds"),
            ("Alert when API call cost exceeds 1", "cost per request exceeds"),
            ("Alert when requests cost more than $50", "cost per request exceeds"),
            ("Alert when cost per API call exceeds 50 cents", "exceeds $0.50"),
            ("Alert when failed requests exceed 10 per minute", "failed requests exceed 100 per hour"),
            ("Alert when failed requests exceed 10 rps", "failed requests exceed 100 per hour"),
            ("Alert when Slow LLM requests exceed 90 per day", "'metricType': 'DURATION'"),
            ("Alert when cost per agent on API calls exceeds $300", "cost per request exceeds"),
            ("Alert when API calls exceed 1000 per day at $0.01 per call", "API calls exceed 1000 per day"),
            ("Alert when cost of API calls exceeds 5000 cents per day", "total cost exceeds $50 per day"),
            ("Alert when any request exceeds $4", "cost per request exceeds"),
            ("Alert when a single call goes over $5", "cost per request exceeds"),
            ("Alert when any LLM call exceeds $6", "cost per request exceeds"),
            ("Alert when any request that exceeds $6 comes in", "cost per request exceeds"),
            ("Alert when we go over $6 per request", "cost per request exceeds"),
            ("Alert when more than $7 per request is used", "cost per request exceeds"),
            ("Alert when we go over $7 per LLM call", "cost per request exceeds"),
            ("Alert when we go over $7 for each request", "cost per request exceeds"),
            ("Alert when we go over $7 a request", "cost per request exceeds"),
            ("Monitor API calls for slow requests above 31 per hour", "'metricType': 'DURATION'"),
            ("Alert when API calls exceed $500", "cost per request exceeds"),
            ("Alert when failed create requests exceed 100 per hour", "'metricType': 'ERROR_COUNT'"),
            ("Alert when failed push requests exceed 100 per hour", "'metricType': 'ERROR_COUNT'"),
            ("Alert when failed SMS push requests exceed 100 per hour", "'metricType': 'ERROR_COUNT'"),
            ("Alert when failed GET requests exceed 100 per hour", "'metricType': 'ERROR_COUNT'"),
            ("Alert when slow GET requests exceed 20 per hour", "'metricType': 'DURATION'"),
            ("Alert when API calls cost more than $50 each day", "cost per request exceeds"),
            ("Alert when API calls cost more than $50 every day", "cost per request exceeds"),
            ("Alert when API calls cost more than $50 each hour", "cost per request exceeds"),
            ("Alert when requests cost over $50 each month", "cost per request exceeds"),
            ("Alert when API calls cost more than $50 each calendar week", "cost per request exceeds"),
            ("Alert when cost per million requests exceeds $20", "cost per request exceeds"),
            ("Alert when cost per thousand requests exceeds $20", "cost per request exceeds"),
            ("Alert when cost per 1 million requests exceeds 20", "cost per request exceeds"),
            ("Alert when cost per 1M requests exceeds 20", "cost per request exceeds"),
            ("Alert when cost per 1k requests exceeds 20", "cost per request exceeds"),
            ("Alert when cost for every million requests exceeds $20", "cost per request exceeds"),
            ("Alert when cost of failed requests exceeds 50", "cost per request exceeds"),
            ("Alert when cost per failed request exceeds 50", "cost per request exceeds"),
            ("Alert when failed requests cost more than 50", "cost per request exceeds"),
            ("Alert when the cost of requests that fail exceeds 50", "cost per request exceeds"),
            ("Alert when cost of failed requests exceeds 50 cents", "exceeds $0.50"),
        ],
    )
    async def test_calls_the_platform_cannot_measure_as_asked_are_refused(
        self, tools, platform, owner_email, text, advice
    ):
        with pytest.raises(ToolError) as refusal:
            await tools.handle_action("create_from_text", {"text": text})

        assert advice in " ".join(refusal.value.suggestions)
        assert platform.created_bodies == []

    @pytest.mark.parametrize(
        "text, as_advised, threshold, period",
        [
            (
                "Check once per 30 seconds whether daily API calls exceed 5000",
                "Check whether daily API calls exceed 5000",
                5000,
                "DAILY",
            ),
            (
                "Alert when requests exceed 1000 per hour, about 0.3 rps",
                "Alert when requests exceed 1000 per hour",
                1000,
                "ONE_HOUR",
            ),
        ],
    )
    async def test_a_count_refused_for_a_per_second_aside_is_stored_once_the_aside_is_left_out(
        self, tools, platform, owner_email, text, as_advised, threshold, period
    ):
        with pytest.raises(ToolError) as refusal:
            await tools.handle_action("create_from_text", {"text": text})
        assert "per_minute" not in str(refusal.value) + " ".join(refusal.value.suggestions)
        assert platform.created_bodies == []

        await tools.handle_action("create_from_text", {"text": as_advised})

        body = platform.created_bodies[-1]
        assert (body["metricType"], body["threshold"], body["periodDuration"]) == (
            "REQUEST_COUNT",
            threshold,
            period,
        )

    @pytest.mark.parametrize(
        "text, metric, operator, threshold, period",
        [
            ("Alert when fewer than 5 requests fail per day", "ERROR_COUNT", "LESS_THAN", 5, "DAILY"),
            ("Alert when fewer than 5 API calls per hour fail", "ERROR_COUNT", "LESS_THAN", 5, "ONE_HOUR"),
            ("Alert when failed requests number fewer than 5 per day", "ERROR_COUNT", "LESS_THAN", 5, "DAILY"),
            ("Alert when fewer than 5% of requests fail", "ERROR_RATE", "LESS_THAN", 5, "FIFTEEN_MINUTES"),
            ("Alert when 5 or fewer requests fail per day", "ERROR_COUNT", "LESS_THAN_OR_EQUAL_TO", 5, "DAILY"),
            ("Alert when failed requests are 5% or less", "ERROR_RATE", "LESS_THAN_OR_EQUAL_TO", 5, "FIFTEEN_MINUTES"),
            ("Alert when failed requests are 5 per cent or less", "ERROR_RATE", "LESS_THAN_OR_EQUAL_TO", 5, "FIFTEEN_MINUTES"),
            ("Alert when failed requests are 5 percent or fewer", "ERROR_RATE", "LESS_THAN_OR_EQUAL_TO", 5, "FIFTEEN_MINUTES"),
            ("Alert when failed requests exceed 5 per day, not fewer than 5", "ERROR_COUNT", "GREATER_THAN", 5, "DAILY"),
        ],
    )
    async def test_an_alert_for_few_failed_calls_fires_below_the_number(
        self, tools, platform, owner_email, text, metric, operator, threshold, period
    ):
        await tools.handle_action("create_from_text", {"text": text})

        body = platform.created_bodies[-1]
        assert (body["metricType"], body["operatorType"], body["threshold"], body["periodDuration"]) == (
            metric, operator, threshold, period,
        )

    async def test_a_money_alert_beside_a_request_count_keeps_its_direction_and_period(
        self, tools, platform, owner_email
    ):
        text = "Alert when invoices drop below 60 per day whatever the request count"

        await tools.handle_action("create_from_text", {"text": text})

        body = platform.created_bodies[-1]
        assert (body["metricType"], body["operatorType"], body["threshold"], body["periodDuration"]) == (
            "TOTAL_COST", "LESS_THAN", 60, "DAILY",
        )

    @pytest.mark.parametrize(
        "text",
        [
            "Alert when failed" + "-" * 200 + " and exceed 100 calls",
            "Alert when failed" + "_" * 200 + " and exceed 100 calls",
            "Alert when slow" + "-" * 200 + " and exceed 100 calls",
            "Alert when requests exceed 100" + " " * 1000 + "soon",
            "Alert when requests exceed 100" + "\n" * 1000 + "soon",
        ],
        ids=["failed_dashes", "failed_underscores", "slow_dashes", "spaces", "line_breaks"],
    )
    async def test_a_long_run_of_separators_in_plain_text_is_read_in_under_two_seconds(
        self, tools, platform, owner_email, text
    ):
        started = time.perf_counter()
        await tools.handle_action("create_from_text", {"text": text})

        assert time.perf_counter() - started < 2
        body = platform.created_bodies[-1]
        assert (body["metricType"], body["threshold"]) == ("REQUEST_COUNT", 100)

    @pytest.mark.parametrize("filler", VERY_LONG_FILLERS.values(), ids=VERY_LONG_FILLERS)
    async def test_a_very_long_text_is_refused_with_a_plain_message(
        self, tools, platform, owner_email, filler
    ):
        text = very_long_text(filler)
        started = time.perf_counter()

        with pytest.raises(ToolError) as refusal:
            await tools.handle_action("create_from_text", {"text": text})

        assert time.perf_counter() - started < 1
        assert f"{len(text):,} characters long" in refusal.value.message
        assert "at most 2,000. Nothing was created." in refusal.value.message
        assert text not in str(refusal.value) + str(refusal.value.value)
        assert platform.created_bodies == []

    @pytest.mark.parametrize("filler", VERY_LONG_FILLERS.values(), ids=VERY_LONG_FILLERS)
    async def test_the_reader_itself_is_prompt_on_a_very_long_text(self, tools, owner_email, filler):
        text = very_long_text(filler)
        started = time.perf_counter()

        try:
            tools.semantic_processor.parse_alert_request(text)
        except ToolError:
            pass

        assert time.perf_counter() - started < 1

    async def test_a_text_of_the_longest_length_is_still_read(self, tools, platform, owner_email):
        text = "Alert when failed requests exceed 100 per hour".ljust(2_000, ".")

        await tools.handle_action("create_from_text", {"text": text})

        assert platform.created_bodies[-1]["metricType"] == "ERROR_COUNT"

    async def test_the_unknown_window_refusal_lists_only_windows_a_threshold_rule_accepts(
        self, tools, platform
    ):
        with pytest.raises(ToolError) as refusal:
            await tools.handle_action("create", {"anomaly_data": _rule(window="2h")})

        accepted = refusal.value.examples["accepted_time_windows"]
        for calendar_window in ("daily", "weekly", "monthly", "quarterly"):
            assert calendar_window not in accepted
        assert "15m" in accepted
        for window in accepted:
            InputValidator.validate_detection_rule(
                {"rule_type": "THRESHOLD", "metric": "total_cost", "operator": ">",
                 "value": 5, "time_window": window}
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.usefixtures("owner_email")
async def test_the_unknown_window_refusal_on_the_wire_names_the_accepted_windows(dry_run, platform):
    arguments = {"action": "create", "anomaly_data": _rule(window="2h")}
    if dry_run:
        arguments["dry_run"] = True

    with patch.object(AlertManagement, "get_client", AsyncMock(return_value=platform)):
        _, text, _ = await call_through_the_boundary(
            "_register_manage_alerts", "manage_alerts", arguments, execute=True
        )

    assert "'2h' is not a window the platform accepts" in text
    assert ", ".join(ACCEPTED_THRESHOLD_WINDOWS) in text
    assert platform.created_bodies == []


def _refused_period_examples(text: str):
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() not in DEFERRED_EXAMPLE_LINES
        for minutes in PERIOD_MINUTES_EXAMPLE.findall(line)
        if int(minutes) not in PERIOD_MINUTES_THE_THRESHOLD_ACTION_ACCEPTS
    ]


@pytest.mark.asyncio
async def test_every_threshold_example_uses_a_period_the_action_accepts(tools):
    texts = [inspect.getsource(alert_management), inspect.getsource(anomaly_manager)]
    for action, arguments in [
        ("get_capabilities", {}),
        ("get_examples", {}),
        ("get_examples", {"alert_type": "threshold"}),
        ("get_examples", {"alert_type": "cumulative_usage"}),
    ]:
        texts.extend(part.text for part in await tools.handle_action(action, arguments))
    for capability in await tools._get_tool_capabilities():
        texts.extend(capability.examples)
    with pytest.raises(ToolError) as missing_data:
        await tools.handle_action("create", {})
    texts.append(str(missing_data.value))
    texts.append(json.dumps(missing_data.value.examples))

    refused = [line for text in texts for line in _refused_period_examples(text)]

    assert refused == []


@pytest.mark.asyncio
async def test_the_help_text_states_the_fifteen_minute_default(tools):
    period_minutes = (await tools._get_input_schema())["properties"]["period_minutes"]
    source = inspect.getsource(alert_management)

    assert "(default: 15)" in period_minutes["description"]
    assert "every 5 minutes" not in source


async def _create_as_the_skill_says(tools, action: str) -> str:
    """Send the set-spend-alert call for ``action``, with an amount of 5, through the tool."""
    arguments = skill_call("set-spend-alert", action, amount=5).arguments

    is_error, text, captured = await call_through_the_boundary(
        "_register_manage_alerts", "manage_alerts", arguments
    )
    assert not is_error, text
    result = await tools.handle_action(arguments["action"], captured)
    return result[0].text


@pytest.mark.asyncio
async def test_the_set_spend_alert_skill_creates_a_cost_per_transaction_alert_that_notifies_someone(
    tools, platform, owner_email
):
    assert "Created" in await _create_as_the_skill_says(tools, "create_threshold_alert")

    body = platform.created_bodies[-1]
    assert body["alertType"] == "THRESHOLD"
    assert body["metricType"] == "COST_PER_TRANSACTION"
    assert body["operatorType"] == "GREATER_THAN"
    assert body["threshold"] == 5.0
    assert body["periodDuration"] == "FIFTEEN_MINUTES"
    assert body["notificationAddresses"] == [owner_email]


@pytest.mark.asyncio
async def test_the_set_spend_alert_skill_creates_a_daily_budget_that_notifies_someone(
    tools, platform, owner_email
):
    assert "Created" in await _create_as_the_skill_says(tools, "create_cumulative_usage_alert")

    body = platform.created_bodies[-1]
    assert body["alertType"] == "CUMULATIVE_USAGE"
    assert body["metricType"] == "TOTAL_COST"
    assert body["threshold"] == 5.0
    assert body["periodDuration"] == "DAILY"
    assert body["notificationAddresses"] == [owner_email]


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [None, "", "  "], ids=repr)
async def test_a_threshold_rule_with_a_blank_window_gets_fifteen_minutes(tools, platform, window):
    """BACK-4801: a blank time_window is a window nobody sent, so it gets the 15 minute default."""
    rule = _rule()
    rule["detection_rules"][0]["time_window"] = window
    rule["notificationAddresses"] = [OWNER]

    validated = await tools.handle_action("validate", {"anomaly_data": rule})

    assert "Validation passed" in validated[0].text
    assert '"periodDuration": "FIFTEEN_MINUTES"' in validated[0].text
    assert platform.created_bodies == []


@pytest.mark.parametrize("window", [None, "", "  "], ids=repr)
def test_a_budget_rule_with_a_blank_window_takes_the_period_it_was_given(window):
    """BACK-4801: a blank time_window on a budget rule falls back to the given period."""
    without_window = _rule(window=None, rule_type="CUMULATIVE_USAGE")
    without_window["period"] = "weekly"
    blank_window = _rule(window=None, rule_type="CUMULATIVE_USAGE")
    blank_window["detection_rules"][0]["time_window"] = window
    blank_window["period"] = "weekly"

    omitted = InputValidator.convert_to_api_format(without_window)
    converted = InputValidator.convert_to_api_format(blank_window)

    assert omitted["periodDuration"] == "WEEKLY"
    assert converted["periodDuration"] == "WEEKLY"
