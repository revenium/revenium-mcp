"""An API key with a character no header can carry never leaves the server's settings.

The platform is a loopback server and the HTTP library is the real one, because
the library's own refusal of the header is what quotes the key.
"""

from __future__ import annotations

import pytest
from loguru import logger

from src.revenium_mcp_server.auth import ConfigManager
from src.revenium_mcp_server.capability_manager.factory import UCMFactory
from src.revenium_mcp_server.client import ReveniumClient
from src.revenium_mcp_server.common.auth_response_envelope import UnauthorizedToolError
from src.revenium_mcp_server.config_store import get_config_store
from src.revenium_mcp_server.onboarding.env_validation import EnvironmentVariableValidator
from src.revenium_mcp_server.tools_decomposed.debug_auto_discovery import DebugAutoDiscovery
from tests.unit._helpers_malformed_api_key import (
    PADDINGS,
    clean_key,
    every_log_recorded,
    full_text,
    key_broken_by,
    padded_key,
)
from tests.unit._registered_tool_harness import (
    answer_text,
    build_registered_tools,
    isolate_server_settings,
    platform_url,
)

CALLER_PROFILE = {
    "id": "owner-1",
    "label": "owner@example.test",
    "tenant": {"id": "tenant-1", "label": "Example"},
    "teams": [{"id": "team-1", "label": "Example team"}],
}
FORMAT_REFUSAL = "Invalid Revenium API key format"


@pytest.fixture
def platform(monkeypatch, httpserver):
    """A loopback platform that answers every read, and a server that has discovered nothing yet."""
    httpserver.expect_request("/profitstream/v2/api/users/me").respond_with_json(CALLER_PROFILE)
    monkeypatch.setenv("REVENIUM_BASE_URL", platform_url(httpserver))
    get_config_store().clear_cache()
    yield httpserver
    get_config_store().clear_cache()


async def _discovery() -> str:
    return repr(await get_config_store().get_configuration())


async def _debug_answer() -> str:
    [answer] = await DebugAutoDiscovery().handle_action("debug", {})
    return answer.text


async def _connection_probe() -> str:
    return str(await EnvironmentVariableValidator().test_api_connectivity_debug_auto_discovery())


async def _main_client() -> str:
    return str(await ReveniumClient().get_data_connected_sources())


async def _capability_factory() -> str:
    client = await UCMFactory._create_default_client()
    return "no client" if client is None else str(await client.get_data_connected_sources())


OWN_KEY_READERS = [
    pytest.param(_discovery, id="discovery"),
    pytest.param(_debug_answer, id="debug_answer"),
    pytest.param(_connection_probe, id="connection_probe"),
]
EVERY_READER = [
    *OWN_KEY_READERS,
    pytest.param(_main_client, id="main_client"),
    pytest.param(_capability_factory, id="capability_factory"),
]


async def _outward_text(reader) -> str:
    try:
        return await reader()
    except Exception as error:
        return full_text(error)


def _keys_received(platform) -> list:
    return [request.headers.get("x-api-key") for request, _response in platform.log]


@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("reader", OWN_KEY_READERS)
async def test_white_space_around_the_key_is_not_sent(reader, padding, platform, monkeypatch):
    monkeypatch.setenv("REVENIUM_API_KEY", padded_key(padding))

    with every_log_recorded() as logs:
        logs.add("answer", await _outward_text(reader))

    leaks = logs.leaks()
    received_the_clean_key = [key == clean_key() for key in _keys_received(platform)]
    assert leaks == {}
    assert received_the_clean_key == [True]


@pytest.mark.parametrize("reader", EVERY_READER)
async def test_a_line_break_inside_the_key_reaches_no_answer_and_no_log(
    reader, platform, monkeypatch
):
    monkeypatch.setenv("REVENIUM_API_KEY", key_broken_by("line_feed"))

    with every_log_recorded() as logs:
        logs.add("answer", await _outward_text(reader))

    leaks = logs.leaks()
    requests_received = len(platform.log)
    assert leaks == {}
    assert requests_received == 0


async def test_a_malformed_key_is_named_as_the_problem_when_the_team_is_unknown(
    platform, monkeypatch
):
    monkeypatch.setenv("REVENIUM_API_KEY", key_broken_by("line_feed"))
    monkeypatch.delenv("REVENIUM_TEAM_ID")

    with every_log_recorded() as logs:
        try:
            ConfigManager().load_from_env()
            reason = "nothing was refused"
        except Exception as error:
            reason = str(error)

    logs.add("reason", reason)
    leaks = logs.leaks()
    assert leaks == {}
    assert FORMAT_REFUSAL in reason
    assert "REVENIUM_TEAM_ID" not in reason


async def test_a_refused_key_is_answered_as_unauthorized(platform, monkeypatch):
    monkeypatch.setenv("REVENIUM_API_KEY", key_broken_by("line_feed"))
    refusal = None

    with every_log_recorded() as logs:
        try:
            _ = ReveniumClient().auth_config
        except Exception as error:
            refusal = error
            logs.add("answer", full_text(error))

    leaks = logs.leaks()
    assert leaks == {}
    assert isinstance(refusal, UnauthorizedToolError)
    assert FORMAT_REFUSAL in refusal.message


async def test_a_malformed_key_is_not_logged_as_missing(platform, monkeypatch):
    monkeypatch.setenv("REVENIUM_API_KEY", key_broken_by("line_feed"))
    messages = []

    with every_log_recorded() as logs:
        logger.add(lambda message: messages.append(message.record["message"]), level="DEBUG")
        logs.add("answer", await _outward_text(_discovery))

    leaks = logs.leaks()
    named_as_unusable = "No usable API key for auto-discovery" in messages
    named_as_missing = "No API key available for auto-discovery" in messages
    assert leaks == {}
    assert named_as_unusable
    assert not named_as_missing


async def test_the_checklist_names_the_format_of_a_malformed_key(platform, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    isolate_server_settings(monkeypatch, "env")
    monkeypatch.setenv("REVENIUM_API_KEY", key_broken_by("line_feed"))
    tools = await build_registered_tools()

    with every_log_recorded() as logs:
        status = answer_text(
            await tools.call("manage_system_setup", {"action": "check_system_status"})
        )

    logs.add("answer", status)
    leaks = logs.leaks()
    assert leaks == {}
    assert FORMAT_REFUSAL in status
    assert "No API key available" not in status


@pytest.mark.parametrize(
    ("reader", "no_key_answer"),
    [
        pytest.param(_debug_answer, "SKIPPED (no API key)", id="debug_answer"),
        pytest.param(_connection_probe, "No API key available", id="connection_probe"),
    ],
)
async def test_a_key_of_only_white_space_counts_as_no_key(
    reader, no_key_answer, platform, monkeypatch
):
    monkeypatch.setenv("REVENIUM_API_KEY", "  \n")

    answer = await _outward_text(reader)

    assert no_key_answer in answer
    assert len(platform.log) == 0
