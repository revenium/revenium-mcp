"""Every spelling of the percent setting is read one way, on create and on update."""

from unittest.mock import AsyncMock, patch

import pytest
from fastmcp import Client, FastMCP

from src.revenium_mcp_server.tool_configuration.config import ToolConfig
from src.revenium_mcp_server.tool_configuration.registry import ToolConfigurationRegistry
from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement
from tests.unit.anomaly_platform_fake import FakeAnomalyPlatform, answer, threshold_alert

EMAIL = "b@example.com"
ON = (True, " true ", "TRUE")
OFF = (False, "false", " False ")
BLANK = (None, "", "  ")
UNREADABLE = ("on", "yes", "1", 1, 1.0, 0, ["true"], {"on": True})
VALUES = (True, False, "", "on", " true ", "false")
METRICS = ("TOTAL_COST", "ERROR_RATE")
AMOUNT_REFUSAL = "not a percentage"
UNREADABLE_REFUSAL = "must be true or false"


@pytest.fixture(autouse=True)
def no_default_slack_channel():
    with patch("src.revenium_mcp_server.config_store.get_config_value", return_value=None):
        yield


def _tools_over(platform):
    tools = AlertManagement()
    tools.get_client = AsyncMock(return_value=platform)
    tools._post_alert_creation_prompting = AsyncMock(return_value="")
    return tools


def _limit(metric, **extra):
    return {
        "name": "Limit",
        "alertType": "THRESHOLD",
        "metricType": metric,
        "operatorType": "GREATER_THAN",
        "threshold": 5,
        "periodDuration": "DAILY",
        "notificationAddresses": [EMAIL],
        **extra,
    }


def _rule(metric, row=None, **top):
    rule = {
        "rule_type": "THRESHOLD",
        "metric": metric.lower(),
        "operator": ">",
        "value": 5,
        "time_window": "1h",
    }
    return {
        "name": "Rule",
        "detection_rules": [{**rule, **(row or {})}],
        "notificationAddresses": [EMAIL],
        **top,
    }


def _quick(metric, value, **extra):
    return {
        "name": "Quick",
        "metric": metric,
        "threshold": 5,
        "isPercentage": value,
        "email": EMAIL,
        **extra,
    }


def _create(data, **flat):
    return "create", {"anomaly_data": data, **flat}


CREATE_SPELLINGS = {
    "flat": lambda metric, value: _create(_limit(metric), isPercentage=value),
    "isPercentage": lambda metric, value: _create(_limit(metric, isPercentage=value)),
    "is_percentage": lambda metric, value: _create(_limit(metric, is_percentage=value)),
    "rules isPercentage": lambda metric, value: _create(_rule(metric, isPercentage=value)),
    "rules is_percentage": lambda metric, value: _create(_rule(metric, is_percentage=value)),
    "row isPercentage": lambda metric, value: _create(_rule(metric, {"isPercentage": value})),
    "row is_percentage": lambda metric, value: _create(_rule(metric, {"is_percentage": value})),
    "threshold quick route": lambda metric, value: (
        "create_threshold_alert",
        _quick(metric, value),
    ),
    "budget quick route": lambda metric, value: (
        "create_cumulative_usage_alert",
        _quick(metric, value, period="monthly"),
    ),
    "simple quick route": lambda metric, value: ("create_simple", _quick(metric, value)),
}

UPDATE_SPELLINGS = {
    "flat": lambda value: {"isPercentage": value, "threshold": 5},
    "isPercentage": lambda value: {"anomaly_data": {"isPercentage": value, "threshold": 5}},
    "is_percentage": lambda value: {"anomaly_data": {"is_percentage": value, "threshold": 5}},
}


def _expected(metric, value):
    """(refusal the caller reads, percent setting sent) for one value on one metric."""
    if value == "on":
        return UNREADABLE_REFUSAL, None
    asked_for_percent = value in (True, " true ")
    if asked_for_percent and metric == "TOTAL_COST":
        return AMOUNT_REFUSAL, None
    return None, asked_for_percent


@pytest.mark.asyncio
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("value", VALUES, ids=repr)
@pytest.mark.parametrize("spelling", CREATE_SPELLINGS)
async def test_create_reads_every_spelling_alike(spelling, value, metric):
    platform = FakeAnomalyPlatform()
    action, arguments = CREATE_SPELLINGS[spelling](metric, value)

    flagged, said = await answer(_tools_over(platform).handle_action(action, arguments))

    refusal, sent = _expected(metric, value)
    if refusal:
        assert flagged is True
        assert refusal in said
        assert platform.created_bodies == []
    else:
        assert flagged is False, said
        assert [body["isPercentage"] for body in platform.created_bodies] == [sent]


@pytest.mark.asyncio
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("value", VALUES, ids=repr)
@pytest.mark.parametrize("spelling", UPDATE_SPELLINGS)
async def test_update_reads_every_spelling_alike(spelling, value, metric):
    platform = FakeAnomalyPlatform([threshold_alert("a1", metricType=metric)])
    arguments = {"anomaly_id": "a1", **UPDATE_SPELLINGS[spelling](value)}

    flagged, said = await answer(_tools_over(platform).handle_action("update", arguments))

    refusal, sent = _expected(metric, value)
    if refusal:
        assert flagged is True
        assert refusal in said
        assert platform.updated_bodies == []
    else:
        assert flagged is False, said
        assert [body["isPercentage"] for _, body in platform.updated_bodies] == [sent]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", UNREADABLE, ids=repr)
@pytest.mark.parametrize("spelling", UPDATE_SPELLINGS)
async def test_an_unreadable_value_names_the_field_and_the_accepted_values(spelling, value):
    platform = FakeAnomalyPlatform([threshold_alert("a1")])
    arguments = {"anomaly_id": "a1", **UPDATE_SPELLINGS[spelling](value)}

    flagged, said = await answer(_tools_over(platform).handle_action("update", arguments))

    assert flagged is True
    field = "isPercentage" if spelling == "flat" else spelling
    assert f"{field} {UNREADABLE_REFUSAL}" in said
    assert platform.updated_bodies == []


@pytest.mark.asyncio
async def test_a_stored_setting_of_false_as_text_is_not_reported_as_turned_off():
    platform = FakeAnomalyPlatform([threshold_alert("a1", isPercentage="false")])
    arguments = {"anomaly_id": "a1", "name": "Renamed"}

    flagged, said = await answer(_tools_over(platform).handle_action("update", arguments))

    assert flagged is False, said
    assert "percent setting was turned off" not in said


@pytest.mark.asyncio
async def test_a_stored_setting_of_true_as_text_is_reported_as_turned_off():
    platform = FakeAnomalyPlatform([threshold_alert("a1", isPercentage="true")])
    arguments = {"anomaly_id": "a1", "name": "Renamed"}

    flagged, said = await answer(_tools_over(platform).handle_action("update", arguments))

    assert flagged is False, said
    assert "percent setting was turned off" in said
    assert [body["isPercentage"] for _, body in platform.updated_bodies] == [False]


async def _from_text(text):
    platform = FakeAnomalyPlatform()
    arguments = {"text": text, "email": EMAIL}
    flagged, said = await answer(_tools_over(platform).handle_action("create_from_text", arguments))
    return flagged, said, platform.created_bodies


PERCENT_SPELLINGS = (
    "%",
    "\uff05",
    "percent",
    "PERCENT",
    "per cent",
    "Per Cent",
    "per-cent",
    "pct",
    "PCT",
    "percentage",
    "Percentage points",
)
NUMBER_FORMS = (
    "5{}",
    "5 {}",
    "5-{}",
    "5.5 {}",
    "1,000{}",
    "five (5) {}",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("form", NUMBER_FORMS)
@pytest.mark.parametrize("spelling", PERCENT_SPELLINGS)
async def test_free_text_never_saves_a_percentage_as_a_cost_limit(spelling, form):
    text = f"Alert when total cost exceeds {form.format(spelling)}"

    flagged, said, created = await _from_text(text)

    assert flagged is True, said
    assert AMOUNT_REFUSAL in said
    assert created == []


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", PERCENT_SPELLINGS)
async def test_free_text_saves_an_error_rate_in_every_spelling_as_a_percentage(spelling):
    flagged, said, created = await _from_text(f"Alert when error rate exceeds 5 {spelling}")

    assert flagged is False, said
    assert [(body["threshold"], body["isPercentage"]) for body in created] == [(5, True)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sentence",
    [
        "Alert when failed requests exceed 5 {}",
        "Alert when failed requests exceed 5-{}",
        "Alert when more than 5 {} of requests fail",
    ],
)
@pytest.mark.parametrize("spelling", PERCENT_SPELLINGS)
async def test_free_text_reads_failed_requests_in_every_spelling_as_an_error_rate(
    spelling, sentence
):
    flagged, said, created = await _from_text(sentence.format(spelling))

    assert flagged is False, said
    assert [
        (body["metricType"], body["operatorType"], body["threshold"], body["isPercentage"])
        for body in created
    ] == [("ERROR_RATE", "GREATER_THAN", 5, True)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sentence",
    ["Alert when API calls exceed 5 {}", "Alert when failed requests increase by 5 {}"],
)
@pytest.mark.parametrize("spelling", PERCENT_SPELLINGS)
async def test_free_text_never_saves_a_percentage_as_a_number_of_calls(spelling, sentence):
    flagged, said, created = await _from_text(sentence.format(spelling))

    assert flagged is True, said
    assert AMOUNT_REFUSAL in said
    assert created == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Alert me at 80% of a $1000 monthly budget",
        "Alert me when total cost reaches 80 per cent of $1,000",
        "Alert when spending passes 80 percent of 1000 dollars",
        "Alert at eighty percent of a $1000 budget",
        "Alert at 80 percentages of a $1000 budget",
        "Alert when total cost exceeds $500 or 10 pct",
        "Alert when total cost exceeds $5%",
        "Alert when the percentage of a 2000 USD budget used is high",
    ],
)
async def test_free_text_with_a_percentage_and_a_money_amount_asks_for_one(text):
    flagged, said, created = await _from_text(text)

    assert flagged is True, said
    assert "both a percentage and a money amount" in said
    assert "Ask for one of them" in said
    assert created == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Alert when total cost exceeds $500",
        "Alert when the percentile cost exceeds $500",
    ],
)
async def test_free_text_with_only_a_money_amount_is_saved_as_that_amount(text):
    flagged, said, created = await _from_text(text)

    assert flagged is False, said
    assert [(body["threshold"], body["isPercentage"]) for body in created] == [(500, False)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Alert when total cost exceeds 5-10%",
        "Alert when total cost exceeds 5-10 percent",
        "Alert when the percentage of budget used exceeds 80",
        "Alert when percent of budget used is above 80",
        "Alert when % of budget spent reaches 80",
        "Alert when cost as a percentage of budget exceeds 80",
        "Alert when cost percentage increase exceeds 20",
        "Alert when token usage percentage exceeds 80",
        "Alert when total cost exceeds 5 (%)",
        "Alert when total cost exceeds 5 (per cent)",
        "Alert when total cost exceeds 5+ percent",
        "Alert when total cost exceeds 5 or more percent",
        "Alert when total cost exceeds **5** percent",
        "Alert at eighty percent of a USD 1000 budget",
        "Alert at eighty percent of a EUR 1000 budget",
        "Alert by PCT when total cost exceeds 80",
        "Alert when total cost exceeds 80, counted over the whole month and every team, in percent",
        "Alert when total cost exceeds 80 in percentages",
        "Alert when total cost exceeds 80 per cents",
        "Alert when total cost exceeds five per cent",
        "Percent of budget: 80",
    ],
)
async def test_free_text_with_percent_wording_anywhere_never_saves_an_amount(text):
    flagged, said, created = await _from_text(text)

    assert flagged is True, said
    assert "The limit is an amount, such as dollars, not a percentage" in said
    assert created == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text, threshold, is_percentage",
    [
        ("Alert when error rate exceeds 5%", 5, True),
        ("Alert when the error percentage exceeds 5", 5, False),
        ("Alert when error rate exceeds 5-10%", 5, False),
    ],
)
async def test_free_text_with_percent_wording_saves_a_metric_that_is_a_percentage(
    text, threshold, is_percentage
):
    flagged, said, created = await _from_text(text)

    assert flagged is False, said
    assert [(body["metricType"], body["threshold"], body["isPercentage"]) for body in created] == [
        ("ERROR_RATE", threshold, is_percentage)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text, metric, threshold",
    [
        ("Alert when total cost exceeds 500", "TOTAL_COST", 500),
        ("Alert when token usage exceeds 1,000,000", "TOKEN_COUNT", 1_000_000),
        ("Alert when the cost per center exceeds $500", "TOTAL_COST", 500),
        ("Alert when the cost per century exceeds $500", "TOTAL_COST", 500),
        ("Alert when the 95th percentile cost exceeds $500", "TOTAL_COST", 500),
    ],
)
async def test_free_text_without_percent_wording_is_saved_unchanged(text, metric, threshold):
    flagged, said, created = await _from_text(text)

    assert flagged is False, said
    assert [(body["metricType"], body["threshold"], body["isPercentage"]) for body in created] == [
        (metric, threshold, False)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Alert when budgetPercentage exceeds 80",
        "Alert when costPercent exceeds 80",
        "Alert when percentUsed exceeds 80",
        "Alert when pctUsed of budget exceeds 80",
        "Alert when budget usagePct is over 80",
        "Alert when total cost exceeds 5 pcts",
        "Alert when total cost exceeds 5pcts",
        "Alert when total cost exceeds 5 Pcts",
        "Alert when total cost exceeds 5 percentwise",
        "Alert when total cost exceeds 5 percentagewise",
        "Alert when BUDGETPERCENTAGE exceeds 80",
        "Alert when budgetPercentage exceeds $80",
        "Alert when the 95th percentile costPercent exceeds 80",
    ],
)
async def test_free_text_with_a_percent_word_joined_to_other_letters_never_saves_an_amount(text):
    flagged, said, created = await _from_text(text)

    assert flagged is True, said
    assert "The limit is an amount, such as dollars, not a percentage" in said
    assert created == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "error rate: 5, in percent",
        "Error rate (%): 5",
        "Error rate limit: 5 (%)",
        "Error rate threshold of 5 (percent)",
        "Watch the error rate, 5 in percentage",
        "Tell me when error rate hits 5 in percent",
        "Alert if error rate goes past 5 when counted in percent",
        "Error rate, errorPct: 5",
    ],
)
async def test_free_text_with_percent_wording_saves_an_error_rate_without_a_comparison_word(text):
    flagged, said, created = await _from_text(text)

    assert flagged is False, said
    assert [(body["metricType"], body["threshold"], body["isPercentage"]) for body in created] == [
        ("ERROR_RATE", 5, False)
    ]


@pytest.mark.asyncio
async def test_an_error_rate_text_with_no_number_is_asked_for_one_not_for_an_amount():
    flagged, said, created = await _from_text("Watch the error rate in percent")

    assert flagged is True, said
    assert "The limit is an amount" not in said
    assert created == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Error percentage 5",
        "Token error rate: 5, in percent",
        "Error rate of tool calls: 5, in percent",
        "Request rate and error rate: 5, in percent",
        "Error rate on requests per minute: 5, in percent",
    ],
)
async def test_free_text_that_would_save_an_amount_beside_an_error_rate_word_is_refused(text):
    flagged, said, created = await _from_text(text)

    assert flagged is True, said
    assert "The limit is an amount, such as dollars, not a percentage" in said
    assert created == []


NESTED_ON = {
    "is_percentage true": {"is_percentage": True},
    "isPercentage true": {"isPercentage": True},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run", [False, True], ids=["live", "preview"])
@pytest.mark.parametrize("blank", BLANK, ids=repr)
@pytest.mark.parametrize("nested", NESTED_ON)
async def test_a_blank_flat_setting_never_hides_the_nested_one_on_a_cost_limit(
    nested, blank, dry_run
):
    platform = FakeAnomalyPlatform([threshold_alert("a1")])
    change = {**NESTED_ON[nested], "threshold": 5}
    arguments = {"anomaly_id": "a1", "isPercentage": blank, "anomaly_data": change, "dry_run": dry_run}

    flagged, said = await answer(_tools_over(platform).handle_action("update", arguments))

    assert flagged is True
    assert AMOUNT_REFUSAL in said
    assert platform.updated_bodies == []


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", BLANK, ids=repr)
@pytest.mark.parametrize("nested", NESTED_ON)
async def test_a_blank_flat_setting_never_hides_the_nested_one_on_an_error_rate(nested, blank):
    platform = FakeAnomalyPlatform([threshold_alert("a1", metricType="ERROR_RATE")])
    change = {**NESTED_ON[nested], "threshold": 5}
    arguments = {"anomaly_id": "a1", "isPercentage": blank, "anomaly_data": change}

    flagged, said = await answer(_tools_over(platform).handle_action("update", arguments))

    assert flagged is False, said
    assert [body["isPercentage"] for _, body in platform.updated_bodies] == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("flat", [True, False])
async def test_an_explicit_flat_setting_wins_but_an_unreadable_nested_one_is_still_refused(flat):
    platform = FakeAnomalyPlatform([threshold_alert("a1", metricType="ERROR_RATE")])
    arguments = {"anomaly_id": "a1", "isPercentage": flat, "anomaly_data": {"is_percentage": "on"}}

    flagged, said = await answer(_tools_over(platform).handle_action("update", arguments))

    assert flagged is True
    assert UNREADABLE_REFUSAL in said
    assert platform.updated_bodies == []


async def _through_the_server(arguments):
    platform = FakeAnomalyPlatform([threshold_alert("a1")])
    server = FastMCP("percent-setting")
    registry = ToolConfigurationRegistry(tool_config=ToolConfig.create_for_testing())
    await registry._register_manage_alerts(server)
    with patch.object(AlertManagement, "get_client", AsyncMock(return_value=platform)):
        async with Client(server) as client:
            result = await client.call_tool("manage_alerts", arguments, raise_on_error=False)
    said = " ".join(getattr(part, "text", "") for part in result.content)
    return result.is_error, said, platform


SERVER_UPDATE = {"action": "update", "anomaly_id": "a1", "threshold": 5}


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["on", "yes", "1", "enabled", "off", 1, 0, 1.0, ["true"]], ids=repr)
@pytest.mark.parametrize("bagged", [False, True], ids=["flat", "params"])
async def test_the_server_refuses_an_unreadable_flat_setting(bagged, value):
    setting = {"isPercentage": value}
    arguments = {**SERVER_UPDATE, **({"params": setting} if bagged else setting)}

    flagged, said, platform = await _through_the_server(arguments)

    assert flagged is True
    assert "isPercentage must be true or false" in said
    assert platform.updated_bodies == []


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ON, ids=repr)
async def test_the_server_reads_true_as_text_as_on(value):
    flagged, said, platform = await _through_the_server({**SERVER_UPDATE, "isPercentage": value})

    assert flagged is True
    assert AMOUNT_REFUSAL in said
    assert platform.updated_bodies == []


@pytest.mark.asyncio
@pytest.mark.parametrize("value", OFF, ids=repr)
async def test_the_server_reads_false_as_text_as_off(value):
    flagged, said, platform = await _through_the_server({**SERVER_UPDATE, "isPercentage": value})

    assert flagged is False, said
    assert [body["isPercentage"] for _, body in platform.updated_bodies] == [False]


@pytest.mark.asyncio
async def test_a_blank_flat_setting_does_not_hide_the_one_in_params():
    arguments = {**SERVER_UPDATE, "isPercentage": "", "params": {"isPercentage": True}}

    flagged, said, platform = await _through_the_server(arguments)

    assert flagged is True
    assert AMOUNT_REFUSAL in said
    assert platform.updated_bodies == []
