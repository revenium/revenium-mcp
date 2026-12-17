"""The groupBy rule reaches every surface an agent reads, from one constant."""

from src.revenium_mcp_server.tools_decomposed.cost_controls_management import (
    COST_CONTROL_GROUP_BY_NOTE,
    CostControlsManagement,
)


async def test_the_group_by_schema_carries_the_note():
    schema = await CostControlsManagement()._get_input_schema()

    group_by = schema["properties"]["control_data"]["properties"]["groupBy"]

    assert COST_CONTROL_GROUP_BY_NOTE in group_by["description"]


def test_the_tool_description_carries_the_note_rather_than_a_copy():
    assert COST_CONTROL_GROUP_BY_NOTE in CostControlsManagement.tool_description


async def test_the_crud_capability_lists_the_note_as_a_limitation():
    capabilities = await CostControlsManagement()._get_tool_capabilities()
    crud = next(cap for cap in capabilities if cap.name == "Cost Control CRUD")

    assert "groupBy: " + COST_CONTROL_GROUP_BY_NOTE in crud.limitations


def test_the_note_says_what_a_pooled_grouping_does_before_and_after_the_refusal_ships():
    assert "one shared budget that blocks every value at once" in COST_CONTROL_GROUP_BY_NOTE
    assert "once that check is deployed" in COST_CONTROL_GROUP_BY_NOTE
