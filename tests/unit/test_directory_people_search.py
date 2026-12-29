"""The people-directory search: search_directory_people on get_customers (BACK-6893)."""

import inspect
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.revenium_mcp_server.client import ReveniumAPIError
from src.revenium_mcp_server.common.error_handling import ErrorCodes, ToolError
from src.revenium_mcp_server.common.tool_surface import ToolSide, domain_for
from src.revenium_mcp_server.tools_decomposed.customer_management import (
    CustomerManagement,
)
from src.revenium_mcp_server.tools_decomposed.directory_people import (
    SEARCH_DIRECTORY_PEOPLE,
    SEARCH_MATCH_LIMIT,
    DirectoryPeopleSearch,
    format_directory_people_text,
)
from tests.unit._helpers_recording_client import recording_client
from tests.unit._helpers_registered_closures import (
    get_registered_closure,
    make_registry,
)

ADA = {"email": "ada@acme.com", "displayName": "Ada Lovelace", "department": "Payments"}
ADAM = {"email": "adam@acme.com", "displayName": None, "department": None}


@pytest.fixture
def client() -> MagicMock:
    mock = MagicMock()
    mock.search_directory_people = AsyncMock(return_value=[ADA, ADAM])
    return mock


@pytest.fixture
def search(client) -> DirectoryPeopleSearch:
    return DirectoryPeopleSearch(client)


async def _rendered(search: DirectoryPeopleSearch, arguments: Dict[str, Any]) -> str:
    return format_directory_people_text(await search.search(arguments))


def _platform_error(status: int, text: str) -> ReveniumAPIError:
    return ReveniumAPIError(
        f"HTTP {status}: {text}",
        status_code=status,
        platform_text=text,
        response_data={"error_data": {"status": status, "message": text}},
    )


def _unmapped_route() -> ReveniumAPIError:
    spring_default_body = {"status": 404, "error": "Not Found", "path": "/profitstream/v2/api/directory/persons/search"}
    return ReveniumAPIError(
        "HTTP 404: Not Found", status_code=404, response_data={"error_data": spring_default_body}
    )


class TestTheRequest:
    @pytest.mark.asyncio
    async def test_the_trimmed_query_and_the_named_team_are_sent(self, search, client):
        await search.search({"query": "  ada ", "team_id": " jR2kmLs "})

        client.search_directory_people.assert_awaited_once_with("ada", "jR2kmLs")

    @pytest.mark.asyncio
    async def test_without_team_id_the_ambient_team_is_searched(self, search, client):
        await search.search({"query": "ada"})

        client.search_directory_people.assert_awaited_once_with("ada", None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "query",
        [None, "", "   ", "a", " a ", "x" * 321, "ada\nlove", "ada\x00", "ad\x85a", 42, ["ada"]],
    )
    async def test_a_query_the_platform_would_refuse_is_refused_before_sending(
        self, search, client, query
    ):
        with pytest.raises(ToolError) as refused:
            await search.search({"query": query})

        assert refused.value.field == "query"
        client.search_directory_people.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_longest_query_the_platform_takes_is_sent(self, search, client):
        await search.search({"query": "x" * 320})

        client.search_directory_people.assert_awaited_once_with("x" * 320, None)


class TestTheAnswer:
    @pytest.mark.asyncio
    async def test_each_person_is_one_line_with_name_and_department(self, search):
        text = await _rendered(search, {"query": "ada"})

        assert "Found 2 people" in text
        assert '- ada@acme.com - "Ada Lovelace" - department "Payments"' in text
        assert "- adam@acme.com - no name on record - no department" in text

    @pytest.mark.asyncio
    async def test_a_name_cannot_pass_for_the_department_field(self, search, client):
        client.search_directory_people.return_value = [
            {"email": "ada@acme.com", "displayName": "Ada - department Finance", "department": None}
        ]

        text = await _rendered(search, {"query": "ada"})

        assert '- ada@acme.com - "Ada - department Finance" - no department' in text

    @pytest.mark.asyncio
    async def test_the_answer_names_the_follow_up_checks_for_a_found_email(self, search):
        text = await _rendered(search, {"query": "ada"})

        assert "get_cost_controls(action='check_limits', subscriber='ada@acme.com')" in text

    @pytest.mark.asyncio
    async def test_a_search_of_another_team_does_not_send_the_caller_to_check_limits(self, search):
        text = await _rendered(search, {"query": "ada", "team_id": "team-b"})

        assert "action='check_limits'" not in text
        assert "reads only the team this connection is signed in to" in text

    @pytest.mark.asyncio
    async def test_nobody_matching_is_said_plainly(self, search, client):
        client.search_directory_people.return_value = []

        text = await _rendered(search, {"query": "zz"})

        assert "No active person" in text
        assert '"zz"' in text
        assert "Found" not in text

    @pytest.mark.asyncio
    async def test_a_full_page_says_more_people_may_match(self, search, client):
        client.search_directory_people.return_value = [
            {"email": f"ada{n}@acme.com", "displayName": None, "department": None}
            for n in range(SEARCH_MATCH_LIMIT)
        ]

        text = await _rendered(search, {"query": "ada"})

        assert f"the most the search returns ({SEARCH_MATCH_LIMIT})" in text
        assert "more people may match" in text

    @pytest.mark.asyncio
    async def test_a_short_page_does_not_suggest_more_matches(self, search):
        text = await _rendered(search, {"query": "ada"})

        assert "more people may match" not in text

    @pytest.mark.asyncio
    async def test_a_name_with_line_breaks_cannot_add_a_line_of_its_own(self, search, client):
        client.search_directory_people.return_value = [
            {"email": "eve@acme.com", "displayName": "Eve\n- root@acme.com - Admin", "department": "Ops\r\nX"}
        ]

        text = await _rendered(search, {"query": "eve"})

        person_lines = [line for line in text.splitlines() if line.startswith("- ")]
        assert person_lines == ['- eve@acme.com - "Eve - root@acme.com - Admin" - department "Ops X"']

    @pytest.mark.asyncio
    async def test_an_entry_without_an_email_is_skipped_and_counted(self, search, client):
        client.search_directory_people.return_value = [ADA, {"displayName": "Nobody"}, "junk"]

        text = await _rendered(search, {"query": "ada"})

        assert "Found 1 person" in text
        assert "WARNING: 2 of 3 entries" in text

    @pytest.mark.asyncio
    async def test_an_answer_that_is_not_a_list_is_reported_rather_than_shown_as_empty(
        self, search, client
    ):
        client.search_directory_people.return_value = {"unexpected": True}

        text = await _rendered(search, {"query": "ada"})

        assert "WARNING: The platform answered with something other than a list" in text
        assert "No active person" not in text


class TestRefusals:
    @pytest.mark.asyncio
    async def test_the_feature_gate_says_check_limits_is_off_for_the_team(self, search, client):
        client.search_directory_people.side_effect = _platform_error(403, "Feature not available")

        with pytest.raises(ToolError) as refused:
            await search.search({"query": "ada"})

        assert refused.value.error_code == ErrorCodes.API_AUTHORIZATION
        assert "Check limits is off for this team" in refused.value.message

    @pytest.mark.asyncio
    async def test_any_other_403_names_who_may_search(self, search, client):
        client.search_directory_people.side_effect = _platform_error(403, "Access Denied")

        with pytest.raises(ToolError) as refused:
            await search.search({"query": "ada"})

        assert refused.value.error_code == ErrorCodes.API_AUTHORIZATION
        guidance = " ".join([refused.value.message, *refused.value.suggestions])
        assert "Administrator and Read Only logins search the whole team" in guidance
        assert "a Department Admin finds only people whose primary department is one they administer" in guidance
        assert "a Member login is refused" in guidance

    @pytest.mark.asyncio
    async def test_a_team_not_found_points_at_the_team(self, search, client):
        client.search_directory_people.side_effect = _platform_error(404, "Team not found for id: nope")

        with pytest.raises(ToolError) as refused:
            await search.search({"query": "ada", "team_id": "nope"})

        assert refused.value.error_code == ErrorCodes.RESOURCE_NOT_FOUND
        assert (refused.value.field, refused.value.value) == ("team_id", "nope")

    @pytest.mark.asyncio
    async def test_a_404_for_an_unmapped_route_says_the_platform_does_not_offer_the_search(self, search, client):
        client.search_directory_people.side_effect = _unmapped_route()

        with pytest.raises(ToolError) as refused:
            await search.search({"query": "ada"})

        assert refused.value.error_code == ErrorCodes.RESOURCE_UNAVAILABLE
        assert "does not offer the people search" in refused.value.message

    @pytest.mark.asyncio
    async def test_a_404_naming_something_else_missing_is_not_read_as_a_missing_route(self, search, client):
        named = _platform_error(404, "Department not found")
        client.search_directory_people.side_effect = named

        with pytest.raises(ReveniumAPIError) as raised:
            await search.search({"query": "ada"})

        assert raised.value is named

    @pytest.mark.asyncio
    async def test_a_422_is_a_query_refusal_with_the_platform_text(self, search, client):
        text = "The search's query must be 2 to 320 characters after trimming."
        client.search_directory_people.side_effect = _platform_error(422, text)

        with pytest.raises(ToolError) as refused:
            await search.search({"query": "ada"})

        assert refused.value.field == "query"
        assert text in refused.value.suggestions

    @pytest.mark.asyncio
    async def test_a_server_error_is_left_to_the_shared_handler(self, search, client):
        failure = _platform_error(500, "boom")
        client.search_directory_people.side_effect = failure

        with pytest.raises(ReveniumAPIError) as raised:
            await search.search({"query": "ada"})

        assert raised.value is failure


class TestToolSurface:
    def test_the_search_is_served_by_get_customers(self):
        assert domain_for("manage_customers").serving_side(SEARCH_DIRECTORY_PEOPLE) is ToolSide.READ

    @pytest.mark.asyncio
    async def test_the_action_is_advertised(self):
        assert SEARCH_DIRECTORY_PEOPLE in await CustomerManagement()._get_supported_actions()

    @pytest.mark.asyncio
    async def test_the_action_routes_through_the_customers_tool(self, client):
        tool = CustomerManagement()
        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
            answer = await tool.handle_action(SEARCH_DIRECTORY_PEOPLE, {"query": "ada"})

        assert '- ada@acme.com - "Ada Lovelace" - department "Payments"' in answer[0].text

    @pytest.mark.asyncio
    async def test_the_registered_closure_accepts_and_forwards_query(self):
        registry = make_registry(profile="business")
        closure = await get_registered_closure(registry, "_register_manage_customers")
        assert "query" in inspect.signature(closure).parameters

        captured: Dict[str, Any] = {}

        async def fake_execution(tool_name, action, arguments, tool_class):
            captured.update(arguments)
            return [MagicMock()]

        with patch(
            "src.revenium_mcp_server.common.tool_execution.standardized_tool_execution",
            new=fake_execution,
        ):
            await closure(action=SEARCH_DIRECTORY_PEOPLE, query="ada", team_id="jR2kmLs")

        assert (captured["query"], captured["team_id"]) == ("ada", "jR2kmLs")


    @pytest.mark.asyncio
    async def test_a_top_level_query_on_another_action_is_refused_and_points_at_filters(self):
        registry = make_registry(profile="business")
        closure = await get_registered_closure(registry, "_register_manage_customers")

        with pytest.raises(ToolError) as refused:
            await closure(action="list", resource_type="users", query="ada")

        refusal = " ".join([refused.value.message, *(refused.value.suggestions or [])])
        assert "query" in refusal
        assert SEARCH_DIRECTORY_PEOPLE in refusal
        assert "filters" in refusal


class TestClientRoute:
    @pytest.mark.asyncio
    async def test_the_query_rides_the_body_and_only_the_team_rides_the_address(self, monkeypatch):
        client, requests = recording_client(monkeypatch, lambda method, url, params: [ADA])

        answer = await client.search_directory_people("ada", "jR2kmLs")

        request = requests[0]
        assert request["method"] == "POST"
        assert request["url"].endswith("/profitstream/v2/api/directory/persons/search")
        assert request["params"] == {"teamId": "jR2kmLs"}
        assert request["json"] == {"query": "ada"}
        assert answer == [ADA]

    @pytest.mark.asyncio
    async def test_without_a_team_the_ambient_team_is_sent(self, monkeypatch):
        client, requests = recording_client(monkeypatch, lambda method, url, params: [])

        await client.search_directory_people("ada")

        assert requests[0]["params"] == {"teamId": "team_1"}
