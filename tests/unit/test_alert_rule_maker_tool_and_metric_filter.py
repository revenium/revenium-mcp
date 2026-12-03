"""BACK-6890: alert rules group or filter by MODEL_MAKER and TOOL, and the rule list filters by metric.

The platform's Dimension enum gained MODEL_MAKER and TOOL; alerts take both and still
refuse JOB_TYPE. How a TOOL row fits the rule's metric is in
test_alert_tool_scope_needs_a_tool_metric.py (BACK-6961). The rule list's metricType
parameter is new in the same release; an older platform ignores it.
"""

from unittest.mock import AsyncMock

import pytest

from src.revenium_mcp_server.alert_operators import normalize_filter_operator
from src.revenium_mcp_server.alerts.anomaly_manager import AnomalyManager
from src.revenium_mcp_server.alerts.rule_metric_filter import RULE_LIST_NARROWING
from src.revenium_mcp_server.alerts.update_fidelity import (
    ALERT_FILTER_DIMENSIONS,
    MODEL_MAKER_KEYS,
    MODEL_MAKER_OPERATORS,
    TOOL_DIMENSION_METRICS,
    platform_metric_types,
)
from src.revenium_mcp_server.common.creator_filter import NAME_SEARCH_NARROWING, no_rule_by_creator
from src.revenium_mcp_server.schema.alert_schema import AlertSchemaDiscovery
from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement
from tests.unit.anomaly_platform_fake import FakeAnomalyPlatform, answer, threshold_alert

# Accepted on a rule but not yet described in the published filter_dimensions; the
# test below fails when either side moves, so a new dimension cannot go unpublished.
DIMENSIONS_NOT_YET_DESCRIBED = frozenset({"TASK_TYPE", "WORKSPACE", "API_KEY"})

NEW_RULE = {
    "name": "Maker spend",
    "alertType": "THRESHOLD",
    "metricType": "TOTAL_COST",
    "operatorType": "GREATER_THAN",
    "threshold": 100,
    "periodDuration": "DAILY",
}


def _row(dimension, value, operator="IS"):
    return [{"dimension": dimension, "operator": operator, "value": value}]


def _tools(platform):
    tools = AlertManagement()
    tools.get_client = AsyncMock(return_value=platform)
    return tools


@pytest.mark.usefixtures("alert_owner_email")
class TestMakerAndToolDimensions:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "shape",
        [{"groupBy": "MODEL_MAKER"}, {"filters": _row("MODEL_MAKER", "anthropic")}],
        ids=["grouped", "filtered"],
    )
    async def test_a_rule_by_model_maker_is_created(self, shape):
        platform = FakeAnomalyPlatform()

        flagged, text = await answer(
            _tools(platform).handle_action("create", {"anomaly_data": {**NEW_RULE, **shape}})
        )

        assert not flagged, text
        (body,) = platform.created_bodies
        for field, value in shape.items():
            assert body[field] == value

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "row",
        [
            _row("MODEL_MAKER", "openai", operator="EQUALS"),
            _row("MODEL_MAKER", "openai", operator="NOT_EQUALS"),
            [{"dimension": "MODEL_MAKER", "operator": "IN", "values": ["anthropic", "google"]}],
        ],
        ids=["equals", "not-equals", "in"],
    )
    async def test_a_model_maker_row_with_an_operator_the_platform_takes_is_created(self, row):
        platform = FakeAnomalyPlatform()

        flagged, text = await answer(
            _tools(platform).handle_action("create", {"anomaly_data": {**NEW_RULE, "filters": row}})
        )

        assert not flagged, text
        assert len(platform.created_bodies) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("operator", ["CONTAINS", "STARTS_WITH", "ENDS_WITH"])
    async def test_a_model_maker_row_with_a_text_operator_is_refused_before_the_request(self, operator):
        platform = FakeAnomalyPlatform()

        flagged, text = await answer(
            _tools(platform).handle_action(
                "create",
                {"anomaly_data": {**NEW_RULE, "filters": _row("MODEL_MAKER", "anthro", operator=operator)}},
            )
        )

        assert flagged
        assert f"MODEL_MAKER accepts only IS, IS_NOT or IN; got {operator}" in text
        assert platform.created_bodies == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "row, unlisted",
        [
            (_row("MODEL_MAKER", "Anthropic"), "Anthropic"),
            (_row("MODEL_MAKER", "claude"), "claude"),
            ([{"dimension": "MODEL_MAKER", "operator": "IN", "values": ["openai", "gpt"]}], "gpt"),
        ],
        ids=["capitalised", "not-a-maker", "one-in-the-list"],
    )
    async def test_a_model_maker_value_that_is_not_a_listed_key_is_refused_naming_the_keys(
        self, row, unlisted
    ):
        platform = FakeAnomalyPlatform()

        flagged, text = await answer(
            _tools(platform).handle_action("create", {"anomaly_data": {**NEW_RULE, "filters": row}})
        )

        assert flagged
        assert f"{unlisted!r} is not a MODEL_MAKER value" in text
        assert ", ".join(MODEL_MAKER_KEYS) in text
        assert platform.created_bodies == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("metric", TOOL_DIMENSION_METRICS)
    async def test_a_tool_rule_is_refused_before_the_request_while_its_metric_is_not_accepted(
        self, metric
    ):
        platform = FakeAnomalyPlatform()

        flagged, text = await answer(
            _tools(platform).handle_action(
                "create", {"anomaly_data": {**NEW_RULE, "metricType": metric, "groupBy": "TOOL"}}
            )
        )

        assert flagged
        assert f"metricType {metric} is not a metric the platform has" in text
        assert platform.created_bodies == []

    @pytest.mark.asyncio
    async def test_capabilities_teach_the_model_maker_operators_and_keys(self):
        text = "\n".join(
            block.text
            for block in await _tools(FakeAnomalyPlatform()).handle_action("get_capabilities", {})
        )

        assert "A MODEL_MAKER filter takes only IS, IS_NOT or IN" in text
        assert ", ".join(MODEL_MAKER_KEYS) in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "shape",
        [{"groupBy": "JOB_TYPE"}, {"filters": _row("JOB_TYPE", "support")}],
        ids=["grouped", "filtered"],
    )
    async def test_job_type_is_still_refused_before_any_write(self, shape):
        platform = FakeAnomalyPlatform()

        flagged, text = await answer(
            _tools(platform).handle_action("create", {"anomaly_data": {**NEW_RULE, **shape}})
        )

        assert flagged
        assert "JOB_TYPE" in text
        assert "MODEL_MAKER" in text and "TOOL" in text
        assert platform.created_bodies == []


def test_the_tool_note_holds_only_while_no_tool_metric_is_accepted():
    assert not set(TOOL_DIMENSION_METRICS) & set(platform_metric_types()), (
        "TOOL_COST or TOOL_CALL_COUNT reached the metric list: TOOL rules can now be "
        "created, so rewrite the CHANGELOG entry that says they cannot"
    )


class TestPublishedFilterDimensions:
    @staticmethod
    def _dimensions():
        return AlertSchemaDiscovery().get_capabilities()["filter_dimensions"]

    @pytest.mark.parametrize("dimension", ["MODEL_MAKER", "TOOL"])
    def test_the_new_dimensions_are_described_like_the_others(self, dimension):
        entry = self._dimensions()[dimension]

        assert entry["description"]
        assert entry["operators"]
        assert entry["example"]

    def test_model_maker_publishes_only_the_operators_the_platform_takes(self):
        published = self._dimensions()["MODEL_MAKER"]["operators"]

        assert published == ["EQUALS", "NOT_EQUALS", "IN"]
        assert tuple(normalize_filter_operator(operator) for operator in published) == MODEL_MAKER_OPERATORS

    def test_model_maker_names_every_key_the_platform_takes(self):
        entry = self._dimensions()["MODEL_MAKER"]

        assert ", ".join(MODEL_MAKER_KEYS) in entry["description"]
        assert entry["example"] in MODEL_MAKER_KEYS

    def test_the_tool_dimension_says_it_matches_the_tool_id(self):
        assert "toolId" in self._dimensions()["TOOL"]["description"]

    def test_the_tool_dimension_names_the_only_metrics_it_fits(self):
        description = self._dimensions()["TOOL"]["description"]

        assert "only on a TOOL_COST or TOOL_CALL_COUNT rule" in description

    def test_the_published_dimensions_follow_the_accepted_ones(self):
        assert set(self._dimensions()) == set(ALERT_FILTER_DIMENSIONS) - DIMENSIONS_NOT_YET_DESCRIBED

    def test_the_agent_summary_lists_the_new_dimensions(self):
        summary = AlertSchemaDiscovery().get_agent_friendly_summary()

        assert {"MODEL_MAKER", "TOOL"} <= set(summary["quick_reference"]["filter_dimensions"])


def _rule_platform():
    return FakeAnomalyPlatform(
        [
            threshold_alert("a1", metricType="TOTAL_COST"),
            threshold_alert("a2", metricType="TOOL_COST"),
        ]
    )


class TestRuleListByMetric:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["list", "query"])
    async def test_metric_type_is_sent_upper_cased(self, action):
        platform = _rule_platform()

        await _tools(platform).handle_action(
            action, {"resource_type": "anomalies", "filters": {"metric_type": " tool_cost "}}
        )

        assert platform.list_filters[-1]["metricType"] == "TOOL_COST"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("metric", ["", "   ", 7, ["TOTAL_COST"]], ids=["empty", "blank", "number", "list"])
    async def test_a_metric_that_is_not_one_name_is_refused_before_any_read(self, metric):
        platform = _rule_platform()

        flagged, text = await answer(
            _tools(platform).handle_action(
                "list", {"resource_type": "anomalies", "filters": {"metric_type": metric}}
            )
        )

        assert flagged
        assert "filters.metric_type" in text
        assert platform.list_calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["list", "query"])
    @pytest.mark.parametrize(
        "filters",
        [{"metric_type": None}, {"metricType": None}, {"metricType": "  "}],
        ids=["null", "null-camel-case", "blank-camel-case"],
    )
    async def test_a_metric_sent_as_null_or_blank_under_either_spelling_is_refused(
        self, action, filters
    ):
        platform = _rule_platform()

        flagged, text = await answer(
            _tools(platform).handle_action(action, {"resource_type": "anomalies", "filters": filters})
        )

        assert flagged
        assert "filters.metric_type takes one metric name, such as TOTAL_COST" in text
        assert platform.list_calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "filters",
        [
            {"metric_type": "TOTAL_COST", "metricType": "TOOL_COST"},
            {"metric_type": "TOTAL_COST", "metricType": None},
        ],
        ids=["two-names", "name-and-null"],
    )
    async def test_two_different_metrics_under_the_two_spellings_are_refused(self, filters):
        platform = _rule_platform()

        flagged, text = await answer(
            _tools(platform).handle_action("list", {"resource_type": "anomalies", "filters": filters})
        )

        assert flagged
        assert "filters.metric_type was sent twice" in text
        assert platform.list_calls == []

    @pytest.mark.asyncio
    async def test_one_metric_written_two_ways_under_the_two_spellings_is_sent_once(self):
        platform = _rule_platform()

        flagged, text = await answer(
            _tools(platform).handle_action(
                "list",
                {"resource_type": "anomalies", "filters": {"metric_type": " tool_cost ", "metricType": "TOOL_COST"}},
            )
        )

        assert not flagged
        assert "sent twice" not in text
        assert [sent["metricType"] for sent in platform.list_filters] == ["TOOL_COST"]

    @pytest.mark.asyncio
    async def test_a_lower_case_metric_the_platform_applied_carries_no_warning(self):
        platform = FakeAnomalyPlatform([threshold_alert("a2", metricType="TOOL_COST")])

        result = await AnomalyManager().list_anomalies(platform, 0, 20, {"metricType": "tool_cost"})

        assert "did not apply" not in result[0].text

    @pytest.mark.asyncio
    async def test_a_list_the_platform_did_not_narrow_by_metric_says_so(self):
        platform = _rule_platform()

        flagged, text = await answer(
            _tools(platform).handle_action(
                "list", {"resource_type": "anomalies", "filters": {"metric_type": "TOOL_COST"}}
            )
        )

        assert not flagged
        assert "did not apply filters.metric_type='TOOL_COST'" in text
        assert "not narrowed" in text

    @pytest.mark.asyncio
    async def test_a_list_the_platform_narrowed_by_metric_carries_no_warning(self):
        platform = FakeAnomalyPlatform([threshold_alert("a2", metricType="TOOL_COST")])

        flagged, text = await answer(
            _tools(platform).handle_action(
                "list", {"resource_type": "anomalies", "filters": {"metric_type": "tool_cost"}}
            )
        )

        assert not flagged
        assert "did not apply" not in text

    @pytest.mark.asyncio
    async def test_an_empty_page_by_creator_and_metric_does_not_blame_the_creator(self):
        platform = FakeAnomalyPlatform()

        _, text = await answer(
            _tools(platform).handle_action(
                "list",
                {
                    "resource_type": "anomalies",
                    "filters": {"created_by_id": "jR2kmLs", "metric_type": "TOOL_COST"},
                },
            )
        )

        assert "together with the other filters (metric_type); drop those" in text
        assert "metricType" not in text
        assert "names no user" not in text

    @pytest.mark.asyncio
    async def test_an_empty_page_by_creator_metric_and_name_lists_both_filters_as_the_caller_wrote_them(
        self,
    ):
        platform = FakeAnomalyPlatform()

        _, text = await answer(
            _tools(platform).handle_action(
                "list",
                {
                    "resource_type": "anomalies",
                    "filters": {
                        "created_by_id": "jR2kmLs",
                        "metric_type": "TOOL_COST",
                        "query": "spend",
                    },
                },
            )
        )

        assert "together with the other filters (metric_type, query); drop those" in text

    @pytest.mark.asyncio
    async def test_capabilities_name_the_metric_filter(self):
        text = "\n".join(
            block.text
            for block in await _tools(_rule_platform()).handle_action("get_capabilities", {})
        )

        assert "accepted keys: created_by_id, metric_type, query, sort;" in text
        assert "metric_type lists only the rules on one metric" in text


class TestEachListNamesItsOwnNarrowingFilters:
    PARAMETERS = {"createdById": "jR2kmLs", "metricType": "TOOL_COST"}

    def test_the_rule_list_counts_its_metric_as_narrowing(self):
        note = no_rule_by_creator(self.PARAMETERS, "alert rule", narrowing=RULE_LIST_NARROWING)

        assert "together with the other filters (metric_type)" in note

    def test_a_list_without_the_metric_filter_does_not_count_it(self):
        note = no_rule_by_creator(self.PARAMETERS, "cost control", narrowing=NAME_SEARCH_NARROWING)

        assert "other filters" not in note
        assert "names no user" in note
