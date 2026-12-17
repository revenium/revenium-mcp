"""The server offers `subscriptions/listen` only when the operator asks for it (BACK-7157)."""

from __future__ import annotations

import fastmcp
import pytest
from fastmcp import Client
from mcp.shared.exceptions import MCPError
from mcp_types import METHOD_NOT_FOUND

from src.revenium_mcp_server import enhanced_server
from src.revenium_mcp_server.enhanced_server import SUBSCRIPTIONS_LISTEN_ENV

ALL_OFF = {
    "tools.list_changed": False,
    "prompts.list_changed": False,
    "resources.list_changed": False,
    "resources.subscribe": False,
}
ALL_ON = dict.fromkeys(ALL_OFF, True)


@pytest.fixture(autouse=True)
def _no_dotenv_file(monkeypatch):
    """A developer's `.env` must not decide whether the switch is set."""
    monkeypatch.setattr(enhanced_server, "load_dotenv", lambda **_: None)


def _fastmcp_parsed_its_settings_as(monkeypatch, enabled: bool) -> None:
    """What FastMCP holds from import time, before the server loads its `.env`."""
    monkeypatch.setattr(fastmcp.settings, "enable_subscriptions_listen", enabled)


async def _advertised_change_flags() -> dict[str, bool | None]:
    async with Client(enhanced_server.create_enhanced_server()) as client:
        capabilities = client.server_capabilities
    return {
        "tools.list_changed": capabilities.tools.list_changed,
        "prompts.list_changed": capabilities.prompts.list_changed,
        "resources.list_changed": capabilities.resources.list_changed,
        "resources.subscribe": capabilities.resources.subscribe,
    }


async def test_with_the_switch_unset_no_change_notification_is_advertised(monkeypatch):
    monkeypatch.delenv(SUBSCRIPTIONS_LISTEN_ENV, raising=False)
    _fastmcp_parsed_its_settings_as(monkeypatch, True)

    assert await _advertised_change_flags() == ALL_OFF


@pytest.mark.parametrize("value", ["true", "1", "TRUE"])
async def test_a_switch_set_after_fastmcp_was_imported_turns_it_on(monkeypatch, value):
    _fastmcp_parsed_its_settings_as(monkeypatch, False)
    monkeypatch.setenv(SUBSCRIPTIONS_LISTEN_ENV, value)

    assert await _advertised_change_flags() == ALL_ON


@pytest.mark.parametrize("value", ["false", "0"])
async def test_a_switch_set_to_false_after_fastmcp_was_imported_keeps_it_off(monkeypatch, value):
    _fastmcp_parsed_its_settings_as(monkeypatch, True)
    monkeypatch.setenv(SUBSCRIPTIONS_LISTEN_ENV, value)

    assert await _advertised_change_flags() == ALL_OFF


async def test_with_the_switch_unset_a_listen_request_is_refused(monkeypatch):
    monkeypatch.delenv(SUBSCRIPTIONS_LISTEN_ENV, raising=False)
    _fastmcp_parsed_its_settings_as(monkeypatch, True)

    async with Client(enhanced_server.create_enhanced_server()) as client:
        with pytest.raises(MCPError) as refusal:
            async with client.listen(tools_list_changed=True):
                pass

    assert refusal.value.error.code == METHOD_NOT_FOUND


async def test_with_the_switch_on_a_listen_request_is_accepted(monkeypatch):
    _fastmcp_parsed_its_settings_as(monkeypatch, False)
    monkeypatch.setenv(SUBSCRIPTIONS_LISTEN_ENV, "true")

    async with Client(enhanced_server.create_enhanced_server()) as client:
        async with client.listen(tools_list_changed=True) as subscription:
            assert subscription.honored.tools_list_changed is True


def test_a_value_that_is_not_a_boolean_stops_startup_and_names_the_variable(monkeypatch):
    monkeypatch.setenv(SUBSCRIPTIONS_LISTEN_ENV, "sometimes")

    with pytest.raises(ValueError, match=SUBSCRIPTIONS_LISTEN_ENV):
        enhanced_server.create_enhanced_server()


@pytest.mark.parametrize("held_by_fastmcp", [True, False])
def test_building_the_server_leaves_fastmcp_settings_as_it_found_them(monkeypatch, held_by_fastmcp):
    monkeypatch.delenv(SUBSCRIPTIONS_LISTEN_ENV, raising=False)
    _fastmcp_parsed_its_settings_as(monkeypatch, held_by_fastmcp)

    enhanced_server.create_enhanced_server()

    assert fastmcp.settings.enable_subscriptions_listen is held_by_fastmcp
