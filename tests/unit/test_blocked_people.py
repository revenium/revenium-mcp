"""BACK-7540: list_blocked_people reads everyone a budget is blocking right now.

The read is the platform's blocked-people list (operationId list_blocked_people).
The answer is the platform's, unchanged, under a header that states the count,
what the list covers, every caveat the operation's own description gives, in
its words, and the call for the next page. A figure the platform does not send
is never shown as 0.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.revenium_mcp_server.client import ReveniumAPIError
from src.revenium_mcp_server.common.error_handling import ToolError
from src.revenium_mcp_server.tools_decomposed.cost_controls_management import CostControlsManagement
from tests.unit._helpers_recording_client import recording_client
from tests.unit._helpers_registered_closures import call_through_the_boundary

ACTION = "list_blocked_people"

EVERYONE_QUOTE = (
    "one that names nobody blocks everyone it lets through (one blockingEveryone entry, not repeated per person)"
)
UNCOUNTED_QUOTE = (
    "A budget whose people cannot be listed one by one (a shared budget that matches people by pattern, "
    "exclusion or department, a budget on a tool metric, or a per-person budget compiled without a window) "
    "is named in uncountedBudgets and makes the answer PARTIAL."
)
HIDDEN_QUOTE = "Counted in count but left out of people: only budgets hidden from the viewer block them."
SNAPSHOT_QUOTE = (
    "The list is a picture the rule compiler takes every 30 seconds and keeps 2 minutes, while metering "
    "judges per-person budgets on live spend, so for up to about 2 minutes it can disagree with the person "
    "page; asOf says how old it is."
)
NOT_COMPUTED_QUOTE = "NOT_COMPUTED: nothing could be said."
STARTING_UP_QUOTE = (
    "For up to 5 minutes after Check limits is switched on, per-person blocks may be missing and the answer is PARTIAL."
)
AMOUNT_SORT_QUOTE = (
    "used and limit sort by unit first (dollars, then other metrics by name) in both directions, then by amount; "
    "used ranks a row with no figure above every amount, in name order, so first when descending and last when "
    "ascending"
)


def _budget(name: str, kind: str = "DEPARTMENT", used: Any = 5210.4, scope: str = "ALL_CALLS") -> Dict[str, Any]:
    return {
        "ruleId": f"r_{name.split()[0].lower()}",
        "name": name,
        "kind": kind,
        "metricType": "TOTAL_COST",
        "limit": 5000,
        "used": used,
        "periodType": "MONTHLY",
        "windowEnd": "2026-12-01T00:00:00Z",
        "callCondition": {"scope": scope, "filters": []},
    }


def _person(label: str, email: str, *budgets: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "key": email,
        "label": label,
        "email": email,
        "inDirectory": True,
        "department": {"id": 173, "name": "Mobile", "path": [{"id": 12, "name": "Engineering"}, {"id": 173, "name": "Mobile"}]},
        "blockedBy": list(budgets),
    }


TEAM_PAGE: Dict[str, Any] = {
    "status": "COMPUTED",
    "notComputed": [],
    "notComputedReason": None,
    "asOf": "2026-11-12T07:41:20Z",
    "covers": "TEAM",
    "department": None,
    "peopleInView": 300,
    "blockingEveryone": [],
    "uncountedBudgets": [],
    "count": 60,
    "hiddenCount": 0,
    "limit": 25,
    "offset": 0,
    "nextOffset": 25,
    "people": [
        _person("Ana Ruiz", "ana@acme.com", _budget("Mobile monthly cap"), _budget("Ana own cap", "PER_PERSON", None)),
        _person("Bo Chen", "bo@acme.com", _budget("Shared pool", "POOLED", 900.0, "SOME_CALLS")),
    ],
}


def _answer(**changes: Any) -> Dict[str, Any]:
    answer = copy.deepcopy(TEAM_PAGE)
    answer.update(changes)
    return answer


@pytest.fixture
def platform():
    client = MagicMock()
    client.team_id = "team_1"
    client.get_blocked_people = AsyncMock(return_value=TEAM_PAGE)
    tool = CostControlsManagement()
    tool.get_client = AsyncMock(return_value=client)
    return tool, client


async def _list(platform, answer: Dict[str, Any], **arguments: Any) -> Tuple[str, Dict[str, Any]]:
    tool, client = platform
    sent = copy.deepcopy(answer)
    client.get_blocked_people.return_value = answer
    result = await tool.handle_action(ACTION, arguments)
    header, body = result[0].text.split("\n\n", 1)
    assert answer == sent, "the header changed the platform's answer in place"
    return header, json.loads(body)


@pytest.mark.asyncio
async def test_the_answer_is_the_platforms_unchanged_under_a_header(platform):
    sent = copy.deepcopy(TEAM_PAGE)

    header, body = await _list(platform, TEAM_PAGE)

    assert body == sent
    assert header.splitlines()[0] == (
        "Blocked right now across the team: 60 people counted one by one, as of 2026-11-12T07:41:20Z. "
        "The list covers 300 people in the directory."
    )
    assert header.splitlines()[-1] == "Read-only: this action changes nothing."


@pytest.mark.asyncio
async def test_each_person_is_named_with_the_budgets_blocking_them_strongest_first(platform):
    header, _ = await _list(platform, TEAM_PAGE)

    assert '- "Ana Ruiz" (ana@acme.com), department "Mobile": "Mobile monthly cap"; "Ana own cap"' in header.splitlines()
    assert '- "Bo Chen" (bo@acme.com), department "Mobile": "Shared pool" (some calls only)' in header.splitlines()


@pytest.mark.asyncio
async def test_a_name_holding_a_separator_reads_as_one_name(platform):
    ana = _person("Ruiz, Ana: Mobile", "ana@acme.com", _budget("Mobile cap; Team cap"))
    ana["department"]["name"] = "Mobile, iOS"
    uncounted = [{"ruleId": "r_1", "name": "Pool; Other pool"}]

    header, _ = await _list(platform, _answer(people=[ana], uncountedBudgets=uncounted, status="PARTIAL"))

    assert '- "Ruiz, Ana: Mobile" (ana@acme.com), department "Mobile, iOS": "Mobile cap; Team cap"' in header.splitlines()
    assert 'Not counted person by person: "Pool; Other pool".' in header.splitlines()


@pytest.mark.asyncio
async def test_a_quote_inside_a_name_cannot_close_it(platform):
    header, _ = await _list(platform, _answer(people=[_person('Ana "the" Ruiz', "ana@acme.com", _budget("Cap"))]))

    assert '- "Ana \'the\' Ruiz" (ana@acme.com), department "Mobile": "Cap"' in header.splitlines()


@pytest.mark.asyncio
async def test_a_spent_figure_the_platform_does_not_send_is_never_shown_as_zero(platform):
    header, body = await _list(platform, TEAM_PAGE)

    assert body["people"][0]["blockedBy"][1]["used"] is None
    assert " 0 " not in header and "$0" not in header and "0.00" not in header


@pytest.mark.asyncio
async def test_more_people_name_the_call_that_lists_them_with_the_same_narrowing(platform):
    header, _ = await _list(platform, TEAM_PAGE, department_id=173, sort="used", direction="desc")

    assert (
        "Listed here: blocked people 1 to 2. More are blocked: list_blocked_people(offset=25, "
        "department_id=173, sort='used', direction='desc') lists the next ones."
    ) in header.splitlines()


@pytest.mark.asyncio
async def test_the_last_page_names_its_people_and_no_next_call(platform):
    header, _ = await _list(platform, _answer(offset=50, nextOffset=None), offset=50)

    assert "Listed here: blocked people 51 to 52." in header.splitlines()
    assert "offset=" not in header


@pytest.mark.asyncio
async def test_an_offset_past_the_last_blocked_person_says_nobody_is_listed_from_there(platform):
    header, _ = await _list(platform, _answer(offset=100, people=[], nextOffset=None), offset=100, sort="used")

    assert "Nobody is listed from offset 100." in header.splitlines()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"status": "NOT_COMPUTED", "notComputedReason": "NOT_COMPILED", "count": None},
        {"count": 30, "hiddenCount": 5},
    ],
    ids=["not-computed", "hidden-only"],
)
async def test_an_empty_later_page_never_claims_the_list_has_ended(platform, changes):
    header, _ = await _list(platform, _answer(offset=25, people=[], nextOffset=None, **changes), offset=25)

    assert "Nobody is listed from offset 25." in header.splitlines()
    assert "past the last" not in header


@pytest.mark.asyncio
async def test_an_empty_page_with_more_to_read_keeps_the_call_for_the_next_page(platform):
    header, _ = await _list(platform, _answer(offset=25, people=[], nextOffset=50), offset=25)

    assert (
        "Nobody is listed on this page. More are blocked: list_blocked_people(offset=50) lists the next ones."
    ) in header.splitlines()


@pytest.mark.asyncio
async def test_a_single_page_adds_no_paging_line(platform):
    header, _ = await _list(platform, _answer(count=2, nextOffset=None))

    assert "Listed here" not in header


@pytest.mark.asyncio
async def test_the_snapshot_caveat_is_quoted_from_the_operation(platform):
    header, _ = await _list(platform, TEAM_PAGE)

    assert f'Revenium: "{SNAPSHOT_QUOTE}"' in header


@pytest.mark.asyncio
async def test_a_shared_budget_blocking_everyone_is_stated_once_in_the_operations_words(platform):
    everyone = [{"budget": _budget("eng-shared-pool", "POOLED", 12000.0), "peopleCount": 300}]

    header, _ = await _list(platform, _answer(blockingEveryone=everyone))

    assert header.splitlines()[0].startswith(
        "Blocked right now across the team: everyone 1 shared budget lets through (named below), "
        "and 60 people counted one by one, who may be among them"
    )
    assert '"eng-shared-pool" blocks everyone it lets through: 300 people in view.' in header.splitlines()
    assert f'Revenium: "{EVERYONE_QUOTE}."' in header


@pytest.mark.asyncio
async def test_a_shared_budget_blocking_everyone_is_never_headed_as_nobody_blocked(platform):
    everyone = [
        {"budget": _budget("Org-wide pool", "POOLED", 12000.0), "peopleCount": 300},
        {"budget": None, "peopleCount": 40},
    ]

    header, _ = await _list(platform, _answer(blockingEveryone=everyone, count=0, people=[], nextOffset=None))

    assert header.splitlines()[0] == (
        "Blocked right now across the team: everyone 2 shared budgets let through (named below); "
        "nobody else is counted one by one, as of 2026-11-12T07:41:20Z. The list covers 300 people in the directory."
    )
    assert not re.search(r"\b0 people", header)


@pytest.mark.asyncio
async def test_a_shared_budget_counting_only_some_calls_says_so_where_it_blocks_everyone(platform):
    everyone = [{"budget": _budget("Opus pool", "POOLED", 900.0, "SOME_CALLS"), "peopleCount": 300}]

    header, _ = await _list(platform, _answer(blockingEveryone=everyone))

    assert '"Opus pool" (some calls only) blocks everyone it lets through: 300 people in view.' in header.splitlines()


@pytest.mark.asyncio
async def test_a_hidden_budget_blocking_everyone_is_named_as_hidden(platform):
    header, _ = await _list(platform, _answer(blockingEveryone=[{"budget": None, "peopleCount": 300}]))

    assert "A budget hidden from you blocks everyone it lets through: 300 people in view." in header.splitlines()


@pytest.mark.asyncio
async def test_per_person_budgets_not_yet_read_are_explained_in_the_operations_words(platform):
    header, _ = await _list(platform, _answer(status="PARTIAL", notComputed=["PER_PERSON_RULES"]))

    assert f'Revenium: "{STARTING_UP_QUOTE}"' in header


@pytest.mark.asyncio
async def test_a_complete_answer_does_not_carry_the_start_up_caveat(platform):
    header, _ = await _list(platform, TEAM_PAGE)

    assert STARTING_UP_QUOTE not in header


@pytest.mark.asyncio
@pytest.mark.parametrize("sort", ["used", "limit"])
async def test_a_list_sorted_by_an_amount_says_where_rows_with_no_figure_go(platform, sort):
    header, _ = await _list(platform, TEAM_PAGE, sort=sort, direction="desc")

    assert f'Revenium: "{AMOUNT_SORT_QUOTE}."' in header


@pytest.mark.asyncio
async def test_a_list_sorted_by_person_carries_no_amount_caveat(platform):
    header, _ = await _list(platform, TEAM_PAGE, sort="person")

    assert "no figure" not in header


@pytest.mark.asyncio
async def test_an_empty_answer_is_an_error_not_nobody_blocked(platform):
    tool, client = platform
    client.get_blocked_people.return_value = {}

    with pytest.raises(ToolError) as refused:
        await tool.handle_action(ACTION, {})

    assert refused.value.message == (
        "list_blocked_people returned no answer, so nothing can be said about who is blocked. Try again."
    )


@pytest.mark.asyncio
async def test_budgets_that_cannot_be_counted_make_a_partial_answer_in_the_operations_words(platform):
    uncounted = [{"ruleId": "r8Kq2Lm", "name": "Ben pattern pool"}, {"ruleId": None, "name": None}]

    header, _ = await _list(platform, _answer(status="PARTIAL", uncountedBudgets=uncounted))

    assert header.splitlines()[0].startswith("Blocked right now across the team: at least 60 people counted one by one")
    assert 'Not counted person by person: "Ben pattern pool"; a budget hidden from you.' in header.splitlines()
    assert f'Revenium: "{UNCOUNTED_QUOTE}"' in header


@pytest.mark.asyncio
async def test_sources_not_read_are_named(platform):
    header, _ = await _list(platform, _answer(status="PARTIAL", notComputed=["PER_PERSON_RULES"]))

    assert "Not read: per-person budgets." in header.splitlines()


@pytest.mark.asyncio
async def test_people_blocked_only_by_hidden_budgets_are_counted_and_said_so(platform):
    header, _ = await _list(platform, _answer(hiddenCount=4))

    assert f'4 of them are not listed. Revenium: "{HIDDEN_QUOTE}"' in header.splitlines()


@pytest.mark.asyncio
async def test_people_blocked_only_by_hidden_budgets_are_never_headed_as_listed(platform):
    header, _ = await _list(platform, _answer(count=1, hiddenCount=1, people=[], nextOffset=None))

    assert header.splitlines()[0].startswith("Blocked right now across the team: 1 person counted one by one")
    assert "listed one by one" not in header
    assert f'1 of them are not listed. Revenium: "{HIDDEN_QUOTE}"' in header.splitlines()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason, words",
    [
        ("NOT_COMPILED", "the budgets have not been compiled yet"),
        ("SOURCES_MISSING", "no source of blocks could be read"),
        ("TOO_LARGE", "the team is too large for this list"),
    ],
)
async def test_an_answer_that_could_not_be_computed_is_never_a_count(platform, reason, words):
    answer = _answer(
        status="NOT_COMPUTED", notComputedReason=reason, count=None, peopleInView=None, people=[], nextOffset=None
    )

    header, body = await _list(platform, answer)

    assert body == answer
    assert header.splitlines()[0] == (
        f"Who is blocked right now across the team could not be computed: {words} ({reason}). "
        f'This does not mean nobody is blocked. Revenium: "{NOT_COMPUTED_QUOTE}"'
    )
    assert "0 people" not in header and "None" not in header


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "covers, department, where",
    [
        ("YOUR_DEPARTMENTS", None, "across your departments"),
        ("DEPARTMENT", {"id": 173, "name": "Mobile", "path": []}, 'in "Mobile" (department 173) and its sub-departments'),
    ],
)
async def test_the_header_says_what_the_list_covers(platform, covers, department, where):
    header, _ = await _list(platform, _answer(covers=covers, department=department))

    assert header.splitlines()[0].startswith(f"Blocked right now {where}: 60 people counted one by one")


@pytest.mark.asyncio
async def test_a_team_with_check_limits_off_is_told_so(platform):
    tool, client = platform
    client.get_blocked_people.side_effect = ReveniumAPIError(
        "Forbidden", status_code=403, platform_text="Feature not available"
    )

    with pytest.raises(ToolError) as refused:
        await tool.handle_action(ACTION, {})

    assert refused.value.message == "Check limits is off for this team"


@pytest.mark.asyncio
async def test_a_department_the_team_does_not_have_is_named(platform):
    tool, client = platform
    client.get_blocked_people.side_effect = ReveniumAPIError(
        "Not found", status_code=404, platform_text="Department not found: 999"
    )

    with pytest.raises(ToolError) as refused:
        await tool.handle_action(ACTION, {"department_id": 999})

    assert refused.value.message == "No department 999 on this team"


@pytest.mark.asyncio
async def test_a_refusal_outside_the_callers_departments_carries_the_platforms_reason(platform):
    tool, client = platform
    client.get_blocked_people.side_effect = ReveniumAPIError(
        "Forbidden", status_code=403, platform_text="Outside your departments"
    )

    with pytest.raises(ToolError) as refused:
        await tool.handle_action(ACTION, {"department_id": 12})

    assert refused.value.message == "Outside your departments"


def _blocked_people_platform(monkeypatch) -> Tuple[Any, List[Dict[str, Any]]]:
    def answer(method: str, url: str, params: Any) -> Dict[str, Any]:
        assert url.endswith("/v2/api/ai/enforcement-rules/team_1/blocked-people"), f"unexpected {method} {url}"
        return TEAM_PAGE

    return recording_client(monkeypatch, answer)


async def _call_the_registered_tool(monkeypatch, arguments: Dict[str, Any]) -> Tuple[bool, str, List[Dict[str, Any]]]:
    client, requests = _blocked_people_platform(monkeypatch)
    with patch.object(CostControlsManagement, "get_client", AsyncMock(return_value=client)):
        is_error, text, _ = await call_through_the_boundary(
            "_register_manage_cost_controls", "manage_cost_controls", {"action": ACTION, **arguments}, execute=True
        )
    return is_error, text, requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments, sent",
    [
        ({}, {}),
        ({"offset": 25}, {"offset": 25}),
        ({"offset": "50"}, {"offset": 50}),
        ({"department_id": "173"}, {"departmentId": 173}),
        ({"sort": "used", "direction": "desc"}, {"sort": "used", "direction": "desc"}),
        ({"sort": " Resets ", "direction": "ASC"}, {"sort": "resets", "direction": "asc"}),
    ],
)
async def test_each_argument_is_sent_only_when_given(monkeypatch, arguments, sent):
    is_error, text, requests = await _call_the_registered_tool(monkeypatch, arguments)

    assert not is_error, text
    assert [(request["method"], request["params"]) for request in requests] == [("GET", sent)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments, refusal",
    [
        ({"offset": -1}, "offset must be a whole number of people, 0 or more, got -1"),
        ({"offset": "next"}, "offset must be a whole number of people, 0 or more, got 'next'"),
        ({"department_id": "mobile"}, "department_id must be a numeric department id, got 'mobile'"),
        ({"sort": "percent"}, "sort for list_blocked_people must be one of person, department, budget, used, limit, resets, got 'percent'"),
        ({"direction": "up"}, "direction must be asc or desc, got 'up'"),
        ({"department_id": "  "}, "department_id must be a numeric department id, got '  '"),
        ({"page": 1}, "list_blocked_people pages by offset, 25 people a page, and does not read page or size"),
        ({"size": 1}, "list_blocked_people pages by offset, 25 people a page, and does not read page or size"),
    ],
)
async def test_a_value_the_platform_refuses_is_refused_before_sending(monkeypatch, arguments, refusal):
    is_error, text, requests = await _call_the_registered_tool(monkeypatch, arguments)

    assert is_error
    assert refusal in text
    assert requests == []


@pytest.mark.asyncio
async def test_a_boolean_department_id_is_refused_and_not_read_as_department_1(monkeypatch):
    is_error, text, requests = await _call_the_registered_tool(monkeypatch, {"department_id": True})

    assert is_error
    assert "department_id" in text
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [True, 25.5], ids=["boolean", "fraction"])
async def test_an_offset_that_is_not_a_whole_number_is_refused_by_the_tools_signature(monkeypatch, raw):
    is_error, text, requests = await _call_the_registered_tool(monkeypatch, {"offset": raw})

    assert is_error
    assert f"Field 'offset' must be an integer, got {raw!r}" in text
    assert requests == []


@pytest.mark.asyncio
async def test_a_person_is_refused_because_the_list_is_not_for_one_person(platform):
    tool, client = platform

    with pytest.raises(ToolError) as refused:
        await tool.handle_action(ACTION, {"subscriber": "ana@acme.com"})

    assert refused.value.message.startswith("list_blocked_people does not read subscriber")
    client.get_blocked_people.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_budget_is_refused_with_the_roster_that_lists_who_one_budget_blocks(platform):
    tool, client = platform

    with pytest.raises(ToolError) as refused:
        await tool.handle_action(ACTION, {"rule_id": "cc_1"})

    assert refused.value.message.startswith("list_blocked_people does not read rule_id.")
    assert "get_enforcement_rule_roster(rule_id=..., band='BLOCKED')" in refused.value.message
    client.get_blocked_people.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments, refused_names",
    [
        ({"search": "ana"}, "search"),
        ({"band": "BLOCKED", "dimension": "SUBSCRIBER"}, "band, dimension"),
        ({"filters": {"query": "ana"}}, "filters"),
        ({"control_id": "cc_1"}, "control_id"),
    ],
)
async def test_every_other_narrowing_is_refused_not_dropped(platform, arguments, refused_names):
    tool, client = platform

    with pytest.raises(ToolError) as refused:
        await tool.handle_action(ACTION, arguments)

    assert refused.value.message.startswith(f"list_blocked_people does not read {refused_names}.")
    client.get_blocked_people.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_page_and_size_every_call_carries_are_not_refused(monkeypatch):
    is_error, text, requests = await _call_the_registered_tool(monkeypatch, {"page": 0, "size": 20})

    assert not is_error, text
    assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("argument", ["offset", "direction"])
async def test_other_actions_refuse_the_list_paging_and_direction(platform, argument):
    tool, client = platform
    client.get_enforcement_rules = AsyncMock()

    with pytest.raises(ToolError) as refused:
        await tool.handle_action("get_enforcement_rules", {argument: 25 if argument == "offset" else "desc"})

    assert refused.value.message.startswith(
        f"get_enforcement_rules does not read {argument}; it is read only by list_blocked_people."
    )
    client.get_enforcement_rules.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_list_is_served_by_the_read_tool_and_advertised_with_its_arguments():
    from src.revenium_mcp_server.common.tool_surface import domain_for

    domain = domain_for("manage_cost_controls")
    schema = await CostControlsManagement()._get_input_schema()

    assert domain.tool_for(ACTION) == "get_cost_controls"
    assert ACTION not in domain.write_actions
    assert ACTION in schema["properties"]["action"]["enum"]
    assert {"offset", "direction", "sort", "department_id"} <= set(schema["properties"])


@pytest.mark.asyncio
async def test_a_person_sent_to_the_list_is_not_pointed_back_at_the_list(platform):
    tool, _ = platform

    with pytest.raises(ToolError) as refused:
        await tool.handle_action(ACTION, {"subscriber": "ana@acme.com"})

    assert "call list_blocked_people" not in refused.value.message
    assert "call check_limits" in refused.value.message


@pytest.mark.asyncio
async def test_the_values_advertised_are_the_values_accepted():
    from src.revenium_mcp_server.tools_decomposed.blocked_people import (
        BLOCKED_PEOPLE_DIRECTIONS,
        BLOCKED_PEOPLE_SORTS,
    )

    tool = CostControlsManagement()
    schema = await tool._get_input_schema()
    capabilities = await tool._get_tool_capabilities()
    parameters = next(c.parameters[ACTION] for c in capabilities if ACTION in c.parameters)

    assert schema["properties"]["direction"]["enum"] == list(BLOCKED_PEOPLE_DIRECTIONS)
    assert ", ".join(BLOCKED_PEOPLE_SORTS) in schema["properties"]["sort"]["description"]
    assert "|".join(BLOCKED_PEOPLE_SORTS) in parameters["sort"]
    assert "|".join(BLOCKED_PEOPLE_DIRECTIONS) in parameters["direction"]


def test_the_tools_own_description_names_the_list():
    description = CostControlsManagement.tool_description

    assert "list_blocked_people lists everyone a budget is blocking right now" in description
    assert "check_limits, list_blocked_people, list_changes" in description
