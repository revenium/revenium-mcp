"""The server serves its cost skills through the MCP Skills extension (BACK-6592)."""

from __future__ import annotations

import re
import tomllib
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp import Client
from fastmcp.skills.client import SkillsClientExtension
from fastmcp.utilities.tests import asgi_server

from src.revenium_mcp_server import enhanced_server
from src.revenium_mcp_server.analytics.validation import AnalyticsValidator
from src.revenium_mcp_server.analytics_window import CalendarRange
from src.revenium_mcp_server.auth.api_key_middleware import ApiKeyTokenVerifier
from src.revenium_mcp_server.common.tool_surface import (
    ALL_PUBLIC_TOOL_NAMES,
    ToolSide,
    public_tool_for,
    side_of_tool,
)
from src.revenium_mcp_server.tools_decomposed.alert_management import AlertManagement
from src.revenium_mcp_server.tools_decomposed.business_analytics_management import (
    BusinessAnalyticsManagement,
)
from tests.unit._helpers_registered_closures import call_through_the_boundary
from tests.unit._hosted_callers import identity
from tests.unit._server_skills import (
    AMOUNT_PLACEHOLDER,
    COST_SKILLS,
    PACKAGE_DIR,
    REPO_ROOT,
    SKILLS_DIR,
    json_blocks,
    json_lines_examples,
    skill_call,
    skill_calls,
    skill_text,
)

REGISTER_METHOD = {
    "get_business_analytics": "_register_business_analytics_management",
    "manage_alerts": "_register_manage_alerts",
}
TOOL_CLASS = {
    "get_business_analytics": BusinessAnalyticsManagement,
    "manage_alerts": AlertManagement,
}
ALL_CALLS = [call for skill in COST_SKILLS for call in skill_calls(skill)]
SIGNED_IN = identity("user-1", "team-1", "tenant-1", "owner@example.com")
API_KEY = "rev_sk_user-1_0123456789"
SPEND_SUMMARY_MD = "skill://spend-summary/SKILL.md"
FEED_KEYS = {"period", "breakdown", "name", "cost", "previous_cost"}
SPEND_REPORT_ACTIONS = {
    "get_cost_summary",
    "get_model_costs",
    "get_provider_costs",
    "get_department_costs",
    "get_agent_costs",
}


def _call_id(call) -> str:
    return f"{call.skill}:{call.tool}:{call.arguments['action']}"


@pytest.fixture(autouse=True)
def _no_dotenv_file(monkeypatch):
    """A developer's `.env` must not decide how the server is built."""
    monkeypatch.setattr(enhanced_server, "load_dotenv", lambda **_: None)


async def _listed_skills(client: Client) -> dict[str, str]:
    return {
        skill.frontmatter.root["name"]: skill.frontmatter.root["description"]
        for skill in await client.list_skills()
    }


async def _skills_listed_in_process(server) -> dict[str, str]:
    async with Client(server, extensions=[SkillsClientExtension()]) as client:
        return await _listed_skills(client)


def _write_skill(root, folder: str, name: str) -> None:
    (root / folder).mkdir()
    (root / folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Summarize AI spend.\n---\nCall the tool.\n"
    )


class TestTheServerListsItsSkills:
    async def test_a_client_that_speaks_the_skills_extension_lists_every_cost_skill(self):
        listed = await _skills_listed_in_process(enhanced_server.create_enhanced_server())

        assert sorted(listed) == list(COST_SKILLS)
        assert all(description.strip() for description in listed.values())

    async def test_the_skills_are_found_in_the_package_whatever_folder_the_server_starts_in(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "skills").mkdir()
        monkeypatch.chdir(tmp_path)

        listed = await _skills_listed_in_process(enhanced_server.create_enhanced_server())

        assert sorted(listed) == list(COST_SKILLS)


class TestABrokenSkillStopsTheServer:
    async def test_a_skill_whose_name_matches_its_folder_is_served(self, tmp_path, monkeypatch):
        _write_skill(tmp_path, "spend-summary", "spend-summary")
        monkeypatch.setattr(enhanced_server, "SKILLS_DIR", tmp_path)

        listed = await _skills_listed_in_process(enhanced_server.create_enhanced_server())

        assert list(listed) == ["spend-summary"]

    def test_a_skill_whose_name_does_not_match_its_folder_stops_the_server(
        self, tmp_path, monkeypatch
    ):
        _write_skill(tmp_path, "spend-summary", "spend-report")
        monkeypatch.setattr(enhanced_server, "SKILLS_DIR", tmp_path)

        with pytest.raises(ValueError, match="spend-summary"):
            enhanced_server.create_enhanced_server()


class TestTheHostedServerAsksForTheSameSignInAsTools:
    """In api_key mode the skills and their files sit behind the bearer check tools use."""

    @pytest.fixture
    def hosted_server(self):
        validator = MagicMock()
        validator.validate = AsyncMock(return_value=SIGNED_IN)
        server = enhanced_server.create_enhanced_server(
            auth=ApiKeyTokenVerifier(validator=validator, base_url="https://mcp.test.io")
        )
        enhanced_server._register_tenant_middleware(server, "api_key", validator=validator)
        return server

    @pytest.mark.parametrize("method", ["skills/list", "resources/list", "resources/read"])
    async def test_a_request_without_a_key_is_refused_before_it_reaches_the_server(
        self, hosted_server, method
    ):
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": {"uri": SPEND_SUMMARY_MD} if method == "resources/read" else {},
        }
        async with asgi_server(hosted_server) as running, running.http_client() as http:
            response = await http.post(
                running.url,
                json=request,
                headers={"Accept": "application/json, text/event-stream"},
            )

        assert response.status_code == 401

    async def test_a_signed_in_client_lists_the_skills_and_reads_their_files(self, hosted_server):
        async with asgi_server(hosted_server) as running, running.client(
            auth=API_KEY, extensions=[SkillsClientExtension()]
        ) as client:
            listed = await _listed_skills(client)
            contents = await client.read_resource(SPEND_SUMMARY_MD)

        assert sorted(listed) == list(COST_SKILLS)
        assert "name: spend-summary" in contents[0].text


class TestTheSkillsShipInThePackage:
    def test_every_file_of_every_skill_is_covered_by_the_package_data_patterns(self):
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        patterns = pyproject["tool"]["setuptools"]["package-data"]["revenium_mcp_server"]
        shipped = {path for pattern in patterns for path in PACKAGE_DIR.glob(pattern)}
        skill_files = {path for path in SKILLS_DIR.rglob("*") if path.is_file()}

        assert {path.parent.name for path in skill_files} == set(COST_SKILLS)
        assert skill_files - shipped == set()


class TestTheSkillsCallToolsAsTheyAreToday:
    @pytest.mark.parametrize("skill", COST_SKILLS)
    def test_every_json_block_in_a_skill_is_a_call_naming_its_tool(self, skill):
        assert len(skill_calls(skill)) == len(json_blocks(skill)) > 0

    @pytest.mark.parametrize("call", ALL_CALLS, ids=_call_id)
    def test_each_call_names_the_tool_that_serves_its_action(self, call):
        assert public_tool_for(call.tool, call.arguments["action"]) == call.tool

    @pytest.mark.parametrize("call", ALL_CALLS, ids=_call_id)
    async def test_each_call_uses_an_action_the_tool_serves(self, call):
        served = await TOOL_CLASS[call.tool]()._get_supported_actions()

        assert call.arguments["action"] in served

    @pytest.mark.parametrize("call", ALL_CALLS, ids=_call_id)
    async def test_each_call_reaches_the_tool_with_the_arguments_as_written(self, call):
        is_error, text, captured = await call_through_the_boundary(
            REGISTER_METHOD[call.tool], call.tool, call.arguments
        )

        assert not is_error, text
        assert {name: captured.get(name) for name in call.arguments} == call.arguments

    @pytest.mark.parametrize(
        ("action", "optional"),
        [
            ("create_cumulative_usage_alert", {"email": "finance@example.com"}),
            ("create_threshold_alert", {"email": "finance@example.com"}),
            ("create_threshold_alert", {"triggerAfterPersistsDuration": "THIRTY_MINUTES"}),
        ],
    )
    async def test_an_argument_the_alert_skill_offers_in_prose_reaches_the_tool(self, action, optional):
        text = skill_text("set-spend-alert")
        call = skill_call("set-spend-alert", action)
        arguments = {**call.arguments, **optional}

        is_error, answer, captured = await call_through_the_boundary(
            REGISTER_METHOD[call.tool], call.tool, arguments
        )

        for name, value in optional.items():
            assert f"`{name}`" in text or f'"{name}": "{value}"' in text
        assert not is_error, answer
        assert {name: captured.get(name) for name in optional} == optional


class TestSpendReportReadsBothPeriodsAndWritesTheFeed:
    def test_each_line_of_the_feed_sample_has_exactly_the_five_keys(self):
        lines = json_lines_examples("spend-report")

        assert lines
        assert all(set(line) == FEED_KEYS for line in lines)

    def test_it_names_only_read_tools(self):
        named = set(re.findall(r"`([a-z_]+)`", skill_text("spend-report"))) & set(ALL_PUBLIC_TOOL_NAMES)
        called = {call.tool for call in skill_calls("spend-report")}

        assert called <= named
        assert {tool: side_of_tool(tool) for tool in named} == dict.fromkeys(named, ToolSide.READ)

    def test_it_reads_the_total_and_the_four_breakdowns(self):
        actions = {call.arguments["action"] for call in skill_calls("spend-report")}

        assert actions == SPEND_REPORT_ACTIONS

    @pytest.mark.parametrize("call", skill_calls("spend-report"), ids=_call_id)
    def test_each_call_reads_a_calendar_range_the_tools_own_checks_accept(self, call):
        action = call.arguments["action"]
        validate = getattr(AnalyticsValidator(), f"validate_{action.removeprefix('get_')}_params")

        validated = validate(call.arguments)

        assert isinstance(validated["period"], CalendarRange)

    async def test_the_next_department_page_it_offers_in_prose_reaches_the_tool(self):
        call = skill_call("spend-report", "get_department_costs")

        is_error, answer, captured = await call_through_the_boundary(
            REGISTER_METHOD[call.tool], call.tool, {**call.arguments, "page": 1}
        )

        assert "`page`" in skill_text("spend-report")
        assert not is_error, answer
        assert captured.get("page") == 1

    async def test_the_next_agent_page_it_offers_in_prose_reaches_the_tool(self):
        call = skill_call("spend-report", "get_agent_costs")

        is_error, text, captured = await call_through_the_boundary(
            REGISTER_METHOD[call.tool], call.tool, {**call.arguments, "page": 1}
        )

        assert "agents a page" in skill_text("spend-report")
        assert not is_error, text
        assert captured.get("page") == 1

    def test_it_names_no_dollar_amount(self):
        assert re.search(r"\$\s?\d", skill_text("spend-report")) is None


class TestSetSpendAlertNeverPicksTheAmount:
    def test_the_skill_names_no_dollar_amount(self):
        assert re.search(r"\$\s?\d", skill_text("set-spend-alert")) is None

    def test_every_alert_it_creates_takes_the_amount_the_user_gave(self):
        blocks = json_blocks("set-spend-alert")

        assert blocks
        assert all(f'"threshold": {AMOUNT_PLACEHOLDER}' in block for block in blocks)
