"""BACK-7244, BACK-7676: a server signed in with Clerk neither offers nor sends a usage submission.

The metering endpoint accepts only an API key in x-api-key. A clerk-mode server
has none and forwards the caller's Clerk token as a bearer, which that endpoint
answers with 403, so the submission is refused before any platform call and is
left out of what the metering tools advertise. Its dry run gets the same
refusal, so a preview never promises what the call refuses; validate sends
nothing to the metering endpoint and keeps working. The get_metering answers
that pointed at the submission say where usage is sent from instead. env and
api_key mode keep submitting, previewing and reading as before.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp import Client, FastMCP

from src.revenium_mcp_server.auth import auth_mode
from src.revenium_mcp_server.auth.tenant_context import TenantContext
from src.revenium_mcp_server.common.dry_run_guard import refuse_unsupported_dry_run
from src.revenium_mcp_server.common.error_handling import ErrorCodes, ToolError
from src.revenium_mcp_server.common.tool_surface import TOOL_DOMAINS, ToolDomain, domain_for
from src.revenium_mcp_server.common.usage_submission import (
    nothing_runs_sentence,
    refuse_metering_write_without_metering_key,
    without_refused_metering_writes,
)
from src.revenium_mcp_server.middleware.framework_leak_guard import FrameworkLeakGuardMiddleware
from src.revenium_mcp_server.tool_configuration.config import ToolConfig
from src.revenium_mcp_server.tool_configuration.registry import ToolConfigurationRegistry
from src.revenium_mcp_server.tools_decomposed import metering_management as mm
from src.revenium_mcp_server.tools_decomposed.metering_management import MeteringManagement
from src.revenium_mcp_server.tools_decomposed.tool_registry import get_tool_class
from tests.unit._registered_tool_harness import (
    CALLER_API_KEY,
    CALLER_JWT,
    CALLER_TEAM_ID,
    CallerContextMiddleware,
    RegisteredTools,
    answer_text,
    caller_context,
    isolate_server_settings,
    platform_url,
)

SUBMISSION: Dict[str, Any] = {
    "action": "submit_ai_transaction",
    "model": "gpt-4o",
    "provider": "openai",
    "input_tokens": 1500,
    "output_tokens": 800,
    "duration_ms": 2500,
}
PAYLOAD = {name: value for name, value in SUBMISSION.items() if name != "action"}
SUBMITTED = {
    "transaction_id": "tx_0123456789ab",
    "model": "gpt-4o",
    "provider": "openai",
    "tokens": 2300,
    "duration_ms": 2500,
    "status": "submitted",
}
CLERK_CALLER = TenantContext(team_id=CALLER_TEAM_ID, clerk_jwt=CALLER_JWT)
API_KEY_CALLER = TenantContext(team_id=CALLER_TEAM_ID, api_key=CALLER_API_KEY)
CALLER_BY_MODE = {"env": None, "api_key": API_KEY_CALLER, "clerk": CLERK_CALLER}
HELP_ACTIONS = ("get_capabilities", "get_examples", "get_agent_summary", "get_submission_capabilities")


def _metering_tool(monkeypatch, auth_mode: str) -> MeteringManagement:
    """A metering tool whose platform client and submit are fakes the test can inspect."""
    monkeypatch.setenv("AUTH_MODE", auth_mode)
    tool = MeteringManagement()
    monkeypatch.setattr(tool, "get_client", AsyncMock(return_value=MagicMock()))
    monkeypatch.setattr(tool.transaction_manager, "submit_transaction", AsyncMock(return_value=SUBMITTED))
    monkeypatch.setattr(tool, "_bounded_catalog_advisory", AsyncMock(return_value=""))
    monkeypatch.setattr(tool, "_catalog_advisory", AsyncMock(return_value=""))
    monkeypatch.setattr(mm, "_prime_provider_validation", AsyncMock())
    cache = MagicMock()
    cache.get_cached_response = AsyncMock(return_value=None)
    cache.set_cached_response = AsyncMock()
    monkeypatch.setattr(mm, "response_cache", cache)
    return tool


async def _registered_metering_tools() -> RegisteredTools:
    mcp = FastMCP("back-7244")
    registry = ToolConfigurationRegistry(tool_config=ToolConfig.create_for_testing(profile="business"))
    await registry._register_domain(mcp, domain_for("manage_metering"))
    middleware = CallerContextMiddleware()
    mcp.add_middleware(middleware)
    return RegisteredTools(mcp, middleware)


async def _published_descriptions(tools: RegisteredTools) -> Dict[str, str]:
    async with Client(tools._mcp) as client:
        listed = await client.list_tools()
    return {tool.name: tool.description or "" for tool in listed}


class TestSubmissionUnderAClerkSignIn:
    @pytest.mark.asyncio
    async def test_the_submission_is_refused_before_the_platform_client_is_built(self, monkeypatch):
        tool = _metering_tool(monkeypatch, "clerk")

        with pytest.raises(ToolError) as refused:
            await tool.handle_action("submit_ai_transaction", dict(PAYLOAD), ctx=CLERK_CALLER)

        tool.get_client.assert_not_awaited()
        tool.transaction_manager.submit_transaction.assert_not_awaited()
        mm._prime_provider_validation.assert_not_awaited()
        assert refused.value.error_code == ErrorCodes.BUSINESS_RULE_VIOLATION
        assert refused.value.field == "action"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("not_a_preview", ["", 0, False, None])
    async def test_a_dry_run_value_the_handler_would_submit_is_refused(self, monkeypatch, not_a_preview):
        tool = _metering_tool(monkeypatch, "clerk")

        with pytest.raises(ToolError):
            await tool.handle_action(
                "submit_ai_transaction", {**PAYLOAD, "dry_run": not_a_preview}, ctx=CLERK_CALLER
            )

        tool.transaction_manager.submit_transaction.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_refusal_says_why_and_where_to_send_usage_instead(self, monkeypatch):
        tool = _metering_tool(monkeypatch, "clerk")

        with pytest.raises(ToolError) as refused:
            await tool.handle_action("submit_ai_transaction", dict(PAYLOAD), ctx=CLERK_CALLER)

        message = refused.value.message
        assert "metering API key" in message
        assert "sign-in" in message
        assert "Nothing was sent" in message
        assert "SDK or middleware" in message
        assert any("get_metering(action='validate')" in s for s in refused.value.suggestions)

    @pytest.mark.asyncio
    async def test_a_registered_call_answers_an_error_and_sends_nothing_to_the_platform(
        self, monkeypatch, httpserver
    ):
        isolate_server_settings(monkeypatch, "clerk")
        tools = await _registered_metering_tools()

        result = await tools.call(
            "manage_metering",
            dict(SUBMISSION),
            tenant=caller_context(platform_url(httpserver), clerk_jwt=CALLER_JWT),
        )

        assert result.is_error is True
        assert "metering API key" in answer_text(result)
        assert httpserver.log == []

    @pytest.mark.asyncio
    async def test_a_dry_run_gets_the_refusal_of_the_submission(self, monkeypatch):
        tool = _metering_tool(monkeypatch, "clerk")

        with pytest.raises(ToolError) as refused:
            await tool.handle_action(
                "submit_ai_transaction", {**PAYLOAD, "dry_run": True}, ctx=CLERK_CALLER
            )

        assert "metering API key" in refused.value.message
        assert "ready for submission" not in refused.value.message
        tool.get_client.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_registered_dry_run_answers_the_same_text_as_the_submission(
        self, monkeypatch, httpserver
    ):
        isolate_server_settings(monkeypatch, "clerk")
        tools = await _registered_metering_tools()
        tenant = caller_context(platform_url(httpserver), clerk_jwt=CALLER_JWT)

        submitted = await tools.call("manage_metering", dict(SUBMISSION), tenant=tenant)
        previewed = await tools.call(
            "manage_metering", {**SUBMISSION, "dry_run": True}, tenant=tenant
        )

        assert previewed.is_error is True
        assert answer_text(previewed) == answer_text(submitted)
        assert "Nothing was sent" in answer_text(previewed)
        assert httpserver.log == []

    @pytest.mark.asyncio
    async def test_validate_still_checks_the_payload(self, monkeypatch):
        tool = _metering_tool(monkeypatch, "clerk")

        answer = await tool.handle_action("validate", dict(PAYLOAD), ctx=CLERK_CALLER)

        assert "Validation Successful" in answer[0].text
        tool.transaction_manager.submit_transaction.assert_not_awaited()


class TestSubmissionWithAnApiKey:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("auth_mode", ["env", "api_key"])
    async def test_the_submission_reaches_the_platform(self, monkeypatch, auth_mode):
        tool = _metering_tool(monkeypatch, auth_mode)

        answer = await tool.handle_action(
            "submit_ai_transaction", dict(PAYLOAD), ctx=CALLER_BY_MODE[auth_mode]
        )

        tool.transaction_manager.submit_transaction.assert_awaited_once()
        assert SUBMITTED["transaction_id"] in answer[0].text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auth_mode", ["env", "api_key"])
    async def test_a_dry_run_previews_without_submitting(self, monkeypatch, auth_mode):
        tool = _metering_tool(monkeypatch, auth_mode)

        answer = await tool.handle_action(
            "submit_ai_transaction", {**PAYLOAD, "dry_run": True}, ctx=CALLER_BY_MODE[auth_mode]
        )

        assert "DRY RUN MODE" in answer[0].text
        assert "Validation Successful: Transaction data is valid and ready for submission" in (
            answer[0].text.replace("**", "").replace("✅ ", "")
        )
        tool.transaction_manager.submit_transaction.assert_not_awaited()


class TestWhatTheMeteringToolsAdvertise:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "advertised"), [("clerk", False), ("env", True), ("api_key", True)])
    async def test_the_action_list_names_the_submission_only_with_an_api_key(
        self, monkeypatch, auth_mode, advertised
    ):
        tool = _metering_tool(monkeypatch, auth_mode)

        actions = await tool._get_supported_actions()
        schema_actions = (await tool._get_input_schema())["properties"]["action"]

        assert ("submit_ai_transaction" in actions) is advertised
        assert ("submit_ai_transaction" in schema_actions["enum"]) is advertised
        assert ("submit_ai_transaction" in schema_actions["description"]) is advertised
        assert "validate" in actions

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "advertised"), [("clerk", False), ("env", True)])
    async def test_the_capability_metadata_names_the_submission_only_with_an_api_key(
        self, monkeypatch, auth_mode, advertised
    ):
        tool = _metering_tool(monkeypatch, auth_mode)

        capabilities = await tool._get_tool_capabilities()
        examples = " ".join(example for capability in capabilities for example in capability.examples)

        assert ("submit_ai_transaction" in examples) is advertised

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", HELP_ACTIONS)
    @pytest.mark.parametrize(("auth_mode", "advertised"), [("clerk", False), ("env", True)])
    async def test_the_help_text_names_the_submission_only_with_an_api_key(
        self, monkeypatch, action, auth_mode, advertised
    ):
        tool = _metering_tool(monkeypatch, auth_mode)

        answer = await tool.handle_action(action, {}, ctx=CALLER_BY_MODE[auth_mode])

        assert ("submit_ai_transaction" in answer[0].text) is advertised
        assert ("metering API key" in answer[0].text) is not advertised

    @pytest.mark.asyncio
    async def test_the_published_tool_descriptions_do_not_offer_a_submission_under_a_clerk_sign_in(
        self, monkeypatch
    ):
        isolate_server_settings(monkeypatch, "clerk")

        descriptions = await _published_descriptions(await _registered_metering_tools())

        assert set(descriptions) == {"get_metering", "manage_metering"}
        for description in descriptions.values():
            assert "Submits" not in description
            assert "metering API key" in description

    @pytest.mark.asyncio
    async def test_the_published_tool_descriptions_are_unchanged_with_an_api_key(self, monkeypatch):
        isolate_server_settings(monkeypatch, "env")
        domain = domain_for("manage_metering")

        descriptions = await _published_descriptions(await _registered_metering_tools())

        assert descriptions == {
            "get_metering": domain.read_description,
            "manage_metering": domain.write_description,
        }


async def _registered_metering_and_introspection() -> RegisteredTools:
    mcp = FastMCP("back-7244-introspection")
    registry = ToolConfigurationRegistry(tool_config=ToolConfig.create_for_testing(profile="business"))
    await registry._register_domain(mcp, domain_for("manage_metering"))
    await registry._register_domain(mcp, domain_for("tool_introspection"))
    middleware = CallerContextMiddleware()
    mcp.add_middleware(middleware)
    return RegisteredTools(mcp, middleware)


def _decide_submission(monkeypatch, available: bool) -> None:
    monkeypatch.setattr(auth_mode, "usage_submission_available", lambda: available)


class TestTheOnePredicateDecidesWhatIsOffered:
    """Refusal, descriptions, metadata and summary follow usage_submission_available alone, never the mode."""

    @pytest.mark.asyncio
    async def test_a_server_that_cannot_submit_refuses_in_any_mode(self, monkeypatch):
        tool = _metering_tool(monkeypatch, "env")
        _decide_submission(monkeypatch, False)

        with pytest.raises(ToolError):
            await tool.handle_action("submit_ai_transaction", dict(PAYLOAD), ctx=None)

        tool.transaction_manager.submit_transaction.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_server_that_can_submit_submits_even_in_clerk_mode(self, monkeypatch):
        tool = _metering_tool(monkeypatch, "clerk")
        _decide_submission(monkeypatch, True)

        await tool.handle_action("submit_ai_transaction", dict(PAYLOAD), ctx=CLERK_CALLER)

        tool.transaction_manager.submit_transaction.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_the_published_descriptions_follow_the_predicate_in_env_mode(self, monkeypatch):
        isolate_server_settings(monkeypatch, "env")
        domain = domain_for("manage_metering")
        _decide_submission(monkeypatch, False)

        descriptions = await _published_descriptions(await _registered_metering_tools())

        assert descriptions == {
            "get_metering": domain.without_submission_read_description,
            "manage_metering": domain.without_submission_write_description,
        }

    @pytest.mark.asyncio
    async def test_the_published_descriptions_follow_the_predicate_in_clerk_mode(self, monkeypatch):
        isolate_server_settings(monkeypatch, "clerk")
        domain = domain_for("manage_metering")
        _decide_submission(monkeypatch, True)

        descriptions = await _published_descriptions(await _registered_metering_tools())

        assert descriptions == {
            "get_metering": domain.read_description,
            "manage_metering": domain.write_description,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("available", "offers"), [(False, False), (True, True)])
    async def test_the_tool_metadata_and_agent_summary_follow_the_predicate(
        self, monkeypatch, available, offers
    ):
        tool = _metering_tool(monkeypatch, "clerk" if available else "env")
        _decide_submission(monkeypatch, available)

        metadata = await tool.get_tool_metadata()

        assert ("submit_ai_transaction" in metadata.description) is offers
        assert ("submit_ai_transaction" in metadata.agent_summary) is offers
        assert ("metering API key" in metadata.description) is not offers

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("available", "offers"), [(False, False), (True, True)])
    async def test_get_tool_metadata_through_introspection_follows_the_predicate(
        self, monkeypatch, available, offers
    ):
        isolate_server_settings(monkeypatch, "clerk" if available else "env")
        _decide_submission(monkeypatch, available)
        tools = await _registered_metering_and_introspection()

        for tool_name in ("manage_metering", "get_metering"):
            result = await tools.call(
                "tool_introspection", {"action": "get_tool_metadata", "tool_name": tool_name}
            )
            text = answer_text(result)

            assert result.is_error is False
            assert ("submit_ai_transaction" in text) is offers, tool_name


HOSTED_AND_LOCAL = [("clerk", True), ("env", False), ("api_key", False)]
CATALOG_MODEL = {
    "id": "model_gpt4o",
    "name": "gpt-4o",
    "provider": "OPENAI",
    "inputCostPerToken": 0.0000025,
    "outputCostPerToken": 0.00001,
}


async def _answer(tool: MeteringManagement, auth_mode: str, action: str, arguments: Dict[str, Any]) -> str:
    result = await tool.handle_action(action, arguments, ctx=CALLER_BY_MODE[auth_mode])
    return result[0].text


class TestGetMeteringAnswersSayWhereUsageIsSentFrom:
    """BACK-7676: no get_metering answer sends a signed-in caller to the refused submission."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_a_valid_payload(self, monkeypatch, auth_mode, hosted):
        tool = _metering_tool(monkeypatch, auth_mode)

        text = await _answer(tool, auth_mode, "validate", dict(PAYLOAD))

        expected = (
            "All transaction data is valid. Send usage from your application through a "
            "Revenium SDK or middleware set up with a metering API key."
            if hosted
            else "All transaction data is valid and ready for submission."
        )
        assert text.endswith(expected), text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_a_payload_that_fails_validation(self, monkeypatch, auth_mode, hosted):
        tool = _metering_tool(monkeypatch, auth_mode)

        text = await _answer(tool, auth_mode, "validate", {**PAYLOAD, "input_tokens": -5})

        assert "Validation Failed" in text
        if hosted:
            assert "submit_ai_transaction" not in text
            assert text.endswith(
                "• Check field compatibility with validate() before sending usage from a "
                "Revenium SDK or middleware"
            ), text
        else:
            assert text.endswith(
                "• Check field compatibility with validate() before submit_ai_transaction()"
            ), text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_a_cost_estimate(self, monkeypatch, auth_mode, hosted):
        from tests.unit.test_metering_management import make_model_catalog_client

        tool = _metering_tool(monkeypatch, auth_mode)
        tool.get_client.return_value = make_model_catalog_client([CATALOG_MODEL])

        text = await _answer(
            tool,
            auth_mode,
            "estimate_transaction_cost",
            {"model": "gpt-4o", "provider": "OPENAI", "input_tokens": 1500, "output_tokens": 800},
        )

        assert "**Total Cost**" in text
        expected = (
            "**To meter this usage**: Send usage from your application through a Revenium "
            "SDK or middleware set up with a metering API key."
            if hosted
            else "**💡 Ready to submit**: Use `submit_ai_transaction()` with these parameters"
        )
        assert text.endswith(expected), text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_an_empty_recent_transaction_analysis(self, monkeypatch, auth_mode, hosted):
        from tests.unit.test_metering_management import make_client

        tool = _metering_tool(monkeypatch, auth_mode)
        client = make_client()
        client.tenant_id = None
        tool.get_client.return_value = client

        text = await _answer(tool, auth_mode, "analyze_recent_transactions", {})

        assert "No Recent Transactions" in text
        expected = (
            "filter set. Send usage from your application through a Revenium SDK or "
            "middleware set up with a metering API key."
            if hosted
            else "filter set. Submit some test transactions first using `submit_ai_transaction()`."
        )
        assert text.endswith(expected), text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_the_timestamp_guidance_names_an_action_the_caller_can_run(
        self, monkeypatch, auth_mode, hosted
    ):
        tool = _metering_tool(monkeypatch, auth_mode)

        text = await _answer(tool, auth_mode, "parse_natural_language", {"text": "timestamp format"})

        named = "validate" if hosted else "submit_ai_transaction"
        assert text.count(f'"action": "{named}"') == 2
        assert ("submit_ai_transaction" in text) is not hosted

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_a_transaction_status_not_in_this_session(self, monkeypatch, auth_mode, hosted):
        tool = _metering_tool(monkeypatch, auth_mode)

        text = await _answer(tool, auth_mode, "get_transaction_status", {"transaction_id": "tx_0123456789ab"})

        expected = (
            "Transaction not found in this session. get_transaction_status reads only the "
            "transactions this server submitted, and with your Revenium sign-in this server "
            "submits none; get_metering(action='lookup_transactions', "
            "transaction_ids=['tx_0123456789ab']) finds a transaction sent from a Revenium SDK "
            "or middleware."
            if hosted
            else "**Found:** No\n\nTransaction not found in this session"
        )
        assert text.endswith(expected), text


METERING_NOTHING_RUNS = (
    "manage_metering has no action to run. Submitting AI usage is not available here: it needs "
    "a Revenium metering API key, and this server acts with your Revenium sign-in, which cannot "
    "submit usage. Send usage from your application through a Revenium SDK or middleware set up "
    "with a metering API key."
)


class TestManageMeteringWithNothingToRun:
    """BACK-7676: where manage_metering runs nothing, the answers say so in a sentence."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ("get_capabilities", "get_examples", "get_agent_summary"))
    @pytest.mark.parametrize(("auth_mode", "hosted"), [("clerk", True), ("env", False)])
    async def test_get_metering_help_names_where_usage_is_sent_from(
        self, monkeypatch, httpserver, action, auth_mode, hosted
    ):
        isolate_server_settings(monkeypatch, auth_mode)
        tools = await _registered_metering_tools()
        tenant = caller_context(platform_url(httpserver), clerk_jwt=CALLER_JWT) if hosted else None

        result = await tools.call("get_metering", {"action": action}, tenant=tenant)
        text = answer_text(result)

        assert result.is_error is False
        assert "serves the actions that change data: ." not in text
        if hosted:
            assert METERING_NOTHING_RUNS in text
        else:
            assert "manage_metering serves the actions that change data: submit_ai_transaction." in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), [("clerk", True), ("env", False)])
    async def test_the_tool_metadata_lists_no_empty_actions(self, monkeypatch, auth_mode, hosted):
        isolate_server_settings(monkeypatch, auth_mode)
        tools = await _registered_metering_and_introspection()

        result = await tools.call(
            "tool_introspection", {"action": "get_tool_metadata", "tool_name": "manage_metering"}
        )
        text = answer_text(result)

        assert result.is_error is False
        if hosted:
            assert f"**Supported Actions**: {METERING_NOTHING_RUNS}\n" in text
            assert "**Supported Actions**: None" not in text
            assert f"1. {METERING_NOTHING_RUNS}\n" in text
            assert "perform various operations" not in text
        else:
            assert "**Supported Actions**: submit_ai_transaction\n" in text
            assert "1. Use manage_metering to perform various operations." in text


def _refused_without_metering_key(tool_name: str, action: str) -> bool:
    try:
        refuse_metering_write_without_metering_key(tool_name, action)
    except ToolError:
        return True
    return False


async def _served_by(domain: ToolDomain, public_name: str) -> List[str]:
    tool = get_tool_class(domain.key)(ucm_helper=None)
    return domain.actions_served_by(public_name, await tool._get_supported_actions())


class TestWhatIsLeftOutIsDecidedPerTool:
    """Review round 1 of BACK-7676 / BACK-7677: hiding, refusing and explaining an action ask the same per-tool question."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("domain", TOOL_DOMAINS, ids=lambda domain: domain.key)
    async def test_a_tool_lists_no_action_only_where_every_action_it_runs_is_a_refused_metering_write(
        self, monkeypatch, domain
    ):
        for public_name in domain.public_names:
            monkeypatch.setenv("AUTH_MODE", "env")
            local = await _served_by(domain, public_name)
            monkeypatch.setenv("AUTH_MODE", "clerk")
            hosted = await _served_by(domain, public_name)

            assert local, public_name
            if not hosted:
                assert all(_refused_without_metering_key(public_name, action) for action in local), public_name
                assert nothing_runs_sentence(public_name) != f"{public_name} has no action to run."

    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    def test_an_action_of_another_tool_with_a_metering_write_name_is_kept(self, monkeypatch, auth_mode, hosted):
        monkeypatch.setenv("AUTH_MODE", auth_mode)
        names = ["list", "record_event", "meter_event", "submit_ai_transaction"]

        assert without_refused_metering_writes("manage_customers", names) == names
        assert without_refused_metering_writes("manage_metering", names) == (
            ["list", "record_event", "meter_event"] if hosted else names
        )
        assert without_refused_metering_writes("manage_tools", names) == (
            ["list", "submit_ai_transaction"] if hosted else names
        )

    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    def test_the_empty_list_sentence_gives_each_tool_its_own_reason(self, monkeypatch, auth_mode, hosted):
        monkeypatch.setenv("AUTH_MODE", auth_mode)

        tools_sentence = nothing_runs_sentence("manage_tools")

        if hosted:
            assert tools_sentence.startswith("manage_tools has no action to run. Recording tool events")
            assert "meter_tool or report_tool_call in the Python SDK" in tools_sentence
            assert "AI usage" not in tools_sentence
        else:
            assert tools_sentence == "manage_tools has no action to run."
        assert nothing_runs_sentence("manage_customers") == "manage_customers has no action to run."
        assert ("metering API key" in nothing_runs_sentence("get_metering")) is hosted


async def _call_without_action(monkeypatch, auth_mode: str, tool_name: str) -> str:
    isolate_server_settings(monkeypatch, auth_mode)
    mcp = FastMCP("missing-action")
    mcp.add_middleware(FrameworkLeakGuardMiddleware())
    registry = ToolConfigurationRegistry(tool_config=ToolConfig.create_for_testing(profile="business"))
    await registry._register_domain(mcp, domain_for(tool_name))
    async with Client(mcp) as client:
        result = await client.call_tool(tool_name, {}, raise_on_error=False)
    assert result.is_error is True
    return answer_text(result)


class TestTheMissingActionHintListsWhatTheToolRuns:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_manage_tools(self, monkeypatch, auth_mode, hosted):
        text = await _call_without_action(monkeypatch, auth_mode, "manage_tools")

        runs = (
            "manage_tools runs: create, create_simple, delete, replace, update."
            if hosted
            else "manage_tools runs: create, create_simple, delete, meter_event, record_event, replace, update."
        )
        assert f"Field 'action' is required by manage_tools and was not sent. {runs}" in text, text
        assert "manage_tools(action='create', ...)" in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_manage_metering(self, monkeypatch, auth_mode, hosted):
        text = await _call_without_action(monkeypatch, auth_mode, "manage_metering")

        head = "Field 'action' is required by manage_metering and was not sent."
        sibling = "Actions that only read, get_capabilities included, are served by get_metering."
        if hosted:
            assert text.endswith(f"{head} {METERING_NOTHING_RUNS} {sibling}"), text
            assert "submit_ai_transaction" not in text
        else:
            assert (
                f"{head} manage_metering runs: submit_ai_transaction. "
                f"For example manage_metering(action='submit_ai_transaction', ...). {sibling}"
            ) in text, text


async def _refusal_from(tool_name: str, action: str, tenant: Any) -> str:
    """The refusal of the tool the test names, not of the one the harness would route the action to."""
    mcp = FastMCP("wrong-tool")
    registry = ToolConfigurationRegistry(tool_config=ToolConfig.create_for_testing(profile="business"))
    await registry._register_domain(mcp, domain_for(tool_name))
    middleware = CallerContextMiddleware()
    middleware.tenant = tenant
    mcp.add_middleware(middleware)
    async with Client(mcp) as client:
        result = await client.call_tool(tool_name, {"action": action}, raise_on_error=False)
    assert result.is_error is True
    return answer_text(result).removeprefix(f"Error calling tool '{tool_name}': ")


class TestAMeteringWriteSentToTheReadToolIsNotRedirectedToARefusal:
    """Review round 2 of BACK-7676 / BACK-7677: the read tool answers a refused metering write itself."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("read_tool", "write_tool", "action"),
        [
            ("get_metering", "manage_metering", "submit_ai_transaction"),
            ("get_tools", "manage_tools", "record_event"),
            ("get_tools", "manage_tools", "meter_event"),
        ],
    )
    @pytest.mark.parametrize(("auth_mode", "hosted"), [("clerk", True), ("env", False)])
    async def test_the_read_tool_answers(
        self, monkeypatch, httpserver, read_tool, write_tool, action, auth_mode, hosted
    ):
        isolate_server_settings(monkeypatch, auth_mode)
        tenant = caller_context(platform_url(httpserver), clerk_jwt=CALLER_JWT) if hosted else None

        refusal = await _refusal_from(read_tool, action, tenant)

        if hosted:
            assert refusal == await _refusal_from(write_tool, action, tenant)
            assert "metering API key" in refusal
            assert f"Call {write_tool}(" not in refusal
        else:
            assert refusal == (
                f"{read_tool} does not run '{action}': that action changes data, so it is served by "
                f"{write_tool}. Call {write_tool}(action='{action}') with the same arguments. "
                "Nothing was sent or changed."
            )
        assert httpserver.log == []


class TestTheDryRunGuidanceOffersOnlyAPreviewTheCallerCanRun:
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    @pytest.mark.parametrize("tool_name", ["get_metering", "manage_metering"])
    def test_a_refused_dry_run_on_the_metering_tools(self, monkeypatch, auth_mode, hosted, tool_name):
        monkeypatch.setenv("AUTH_MODE", auth_mode)

        with pytest.raises(ToolError) as refused:
            refuse_unsupported_dry_run(tool_name, "lookup_transactions", {"dry_run": True})

        message = refused.value.message
        assert "Actions of get_metering that preview with dry_run: validate." in message
        assert ("Actions of manage_metering that preview with dry_run: submit_ai_transaction." in message) is not hosted
        assert ("submit_ai_transaction" in message) is not hosted


class TestTheTimestampGuideSaysWhatItsExamplesDo:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_the_examples_are_labelled_for_what_the_caller_can_run(self, monkeypatch, auth_mode, hosted):
        tool = _metering_tool(monkeypatch, auth_mode)

        text = await _answer(tool, auth_mode, "parse_natural_language", {"text": "timestamp format"})

        payload_check = (
            "## **Two Usage Patterns**\n\nBoth examples are payload checks: validate records nothing. "
            "Send usage from your application through a Revenium SDK or middleware set up with a "
            "metering API key.\n\n"
        )
        if hosted:
            assert payload_check in text, text
            assert "**Checks a payload for**: Real-time AI usage tracking, most common scenarios\n" in text
            assert "**Checks a payload for**: External system integration, historical data import, testing\n" in text
            assert "**When to use**" not in text
        else:
            assert "## **Two Usage Patterns**\n\n### **Auto-Population (Recommended)**\n" in text
            assert "**When to use**: Real-time AI usage tracking, most common scenarios\n" in text
            assert "**When to use**: External system integration, historical data import, testing\n" in text
            assert "payload check" not in text.lower()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_the_example_without_timestamps_promises_generation_only_where_it_submits(
        self, monkeypatch, auth_mode, hosted
    ):
        tool = _metering_tool(monkeypatch, auth_mode)

        text = await _answer(tool, auth_mode, "parse_natural_language", {"text": "timestamp format"})
        examples = text.split("## **Available Timestamp Fields**", 1)[0]

        generated = (
            "### **Auto-Population (Recommended)**\n",
            "**How**: Don't provide any timestamp fields - system auto-generates them\n",
            "  // All timestamps auto-generated with current UTC time\n",
        )
        checked = (
            "### **Timestamps Left Out**\n",
            "**How**: Leave out every timestamp field - validate checks the rest of the payload "
            "and generates no timestamps\n",
        )
        shown, absent = (checked, generated) if hosted else (generated, checked)
        for line in shown:
            assert line in examples, examples
        for line in absent:
            assert line not in examples
        assert ("auto-generat" in examples.lower()) is not hosted

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_the_payload_check_without_timestamps_can_be_copied_as_json(self, monkeypatch, auth_mode, hosted):
        tool = _metering_tool(monkeypatch, auth_mode)

        text = await _answer(tool, auth_mode, "parse_natural_language", {"text": "timestamp format"})
        first_example = text.split("```json\n", 1)[1].split("```", 1)[0]

        if hosted:
            payload = json.loads(first_example)
            assert payload["action"] == "validate"
            assert not TIMESTAMP_FIELDS & payload.keys()
        else:
            assert "  // All timestamps auto-generated with current UTC time\n" in first_example

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_the_field_and_format_notes_promise_generation_only_where_it_submits(
        self, monkeypatch, auth_mode, hosted
    ):
        tool = _metering_tool(monkeypatch, auth_mode)

        text = await _answer(tool, auth_mode, "parse_natural_language", {"text": "timestamp format"})
        notes = text.split("## **Available Timestamp Fields**\n", 1)[1]

        if hosted:
            assert notes.startswith(PAYLOAD_CHECK_TIMESTAMP_NOTES), notes
            for promise in ("auto-populat", "auto-generat", "auto-calculat", "fall back", "fallback", "logs show"):
                assert promise not in notes.lower()
        else:
            assert notes.startswith(SUBMISSION_TIMESTAMP_NOTES), notes

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_each_caller_gets_its_whole_guide(self, monkeypatch, auth_mode, hosted):
        tool = _metering_tool(monkeypatch, auth_mode)

        text = await _answer(tool, auth_mode, "parse_natural_language", {"text": "timestamp format"})

        assert text == (PAYLOAD_CHECK_TIMESTAMP_GUIDE if hosted else SUBMISSION_TIMESTAMP_GUIDE)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("auth_mode", "hosted"), HOSTED_AND_LOCAL)
    async def test_the_closing_line_points_at_an_action_with_timestamp_help(self, monkeypatch, auth_mode, hosted):
        tool = _metering_tool(monkeypatch, auth_mode)

        text = await _answer(tool, auth_mode, "parse_natural_language", {"text": "timestamp format"})
        closing_line = text.rsplit("\n", 1)[1]

        if hosted:
            assert closing_line == PAYLOAD_CHECK_CLOSING_LINE
            assert "get_examples" not in text
        else:
            assert closing_line == SUBMISSION_CLOSING_LINE


TIMESTAMP_FIELDS = {"request_time", "response_time", "completion_start_time", "time_to_first_token"}

SUBMISSION_TIMESTAMP_NOTES = (
    "- `request_time` - When AI request was made (auto-populated if not provided)\n"
    "- `response_time` - When AI response was generated (auto-populated if not provided)\n"
    "- `completion_start_time` - Streaming start time (auto-populated if not provided)\n"
    "- `time_to_first_token` - Time to first token in ms (auto-calculated if not provided)\n\n"
    "## **\u26a0\ufe0f Format Requirements**\n"
    "- **Format**: ISO UTC with milliseconds\n"
    '- **Example**: `"2025-03-02T15:30:45.123Z"`\n'
    "- **Must end with 'Z'** for UTC timezone\n"
    "- **Invalid formats** automatically fall back to auto-generation\n\n"
    "## **Smart Validation**\n"
    "- System validates provided timestamps\n"
    "- Invalid formats trigger auto-population fallback\n"
    "- Mix explicit and auto-populated fields as needed\n"
    "- Logs show which timestamps were provided vs auto-generated\n\n"
)

PAYLOAD_CHECK_TIMESTAMP_NOTES = (
    "- `request_time` - When AI request was made\n"
    "- `response_time` - When AI response was generated\n"
    "- `completion_start_time` - Streaming start time\n"
    "- `time_to_first_token` - Time to first token in ms\n\n"
    "## **\u26a0\ufe0f Format Requirements**\n"
    "- **Format**: ISO UTC with milliseconds\n"
    '- **Example**: `"2025-03-02T15:30:45.123Z"`\n'
    "- **Must end with 'Z'** for UTC timezone\n"
    "- **Invalid formats** are reported as validation errors\n\n"
    "## **What validate Checks**\n"
    "- Each timestamp field you provide must be an ISO UTC string ending in 'Z'\n"
    "- `time_to_first_token`, when provided, must be a whole number of milliseconds from 0 to 60,000\n"
    "- A timestamp field you leave out is neither checked nor filled in\n\n"
)

SUBMISSION_CLOSING_LINE = "**Use `get_examples()` to see complete timestamp usage patterns!**"

PAYLOAD_CHECK_CLOSING_LINE = (
    "**Check your own payload, timestamp fields included, with `get_metering(action='validate')` "
    "before you send it from a Revenium SDK or middleware.**"
)

EXPLICIT_TIMESTAMPS_PAYLOAD = (
    '  "model": "claude-3-sonnet-20240229",\n'
    '  "provider": "ANTHROPIC",\n'
    '  "input_tokens": 2000,\n'
    '  "output_tokens": 1200,\n'
    '  "duration_ms": 3500,\n'
    '  "request_time": "2025-03-02T15:30:45.123Z",\n'
    '  "response_time": "2025-03-02T15:30:48.623Z",\n'
    '  "completion_start_time": "2025-03-02T15:30:45.623Z",\n'
    '  "time_to_first_token": 500\n'
)

SUBMISSION_TIMESTAMP_GUIDE = (
    "**TIMESTAMP FIELD GUIDANCE**\n\n"
    "I detected you're asking about timestamp handling in AI metering transactions!\n\n"
    "## **Two Usage Patterns**\n\n"
    "### **Auto-Population (Recommended)**\n"
    "**When to use**: Real-time AI usage tracking, most common scenarios\n"
    "**How**: Don't provide any timestamp fields - system auto-generates them\n"
    "```json\n"
    "{\n"
    '  "action": "submit_ai_transaction",\n'
    '  "model": "gpt-4",\n'
    '  "provider": "OPENAI",\n'
    '  "input_tokens": 1500,\n'
    '  "output_tokens": 800,\n'
    '  "duration_ms": 2500\n'
    "  // All timestamps auto-generated with current UTC time\n"
    "}\n"
    "```\n\n"
    "### **Explicit Control (External Integration)**\n"
    "**When to use**: External system integration, historical data import, testing\n"
    "**How**: Provide timestamp fields in ISO UTC format\n"
    "```json\n"
    "{\n"
    '  "action": "submit_ai_transaction",\n'
    f"{EXPLICIT_TIMESTAMPS_PAYLOAD}"
    "}\n"
    "```\n\n"
    "## **Available Timestamp Fields**\n"
    f"{SUBMISSION_TIMESTAMP_NOTES}"
    f"{SUBMISSION_CLOSING_LINE}"
)

PAYLOAD_CHECK_TIMESTAMP_GUIDE = (
    "**TIMESTAMP FIELD GUIDANCE**\n\n"
    "I detected you're asking about timestamp handling in AI metering transactions!\n\n"
    "## **Two Usage Patterns**\n\n"
    "Both examples are payload checks: validate records nothing. Send usage from your application "
    "through a Revenium SDK or middleware set up with a metering API key.\n\n"
    "### **Timestamps Left Out**\n"
    "**Checks a payload for**: Real-time AI usage tracking, most common scenarios\n"
    "**How**: Leave out every timestamp field - validate checks the rest of the payload "
    "and generates no timestamps\n"
    "```json\n"
    "{\n"
    '  "action": "validate",\n'
    '  "model": "gpt-4",\n'
    '  "provider": "OPENAI",\n'
    '  "input_tokens": 1500,\n'
    '  "output_tokens": 800,\n'
    '  "duration_ms": 2500\n'
    "}\n"
    "```\n\n"
    "### **Explicit Control (External Integration)**\n"
    "**Checks a payload for**: External system integration, historical data import, testing\n"
    "**How**: Provide timestamp fields in ISO UTC format\n"
    "```json\n"
    "{\n"
    '  "action": "validate",\n'
    f"{EXPLICIT_TIMESTAMPS_PAYLOAD}"
    "}\n"
    "```\n\n"
    "## **Available Timestamp Fields**\n"
    f"{PAYLOAD_CHECK_TIMESTAMP_NOTES}"
    f"{PAYLOAD_CHECK_CLOSING_LINE}"
)
