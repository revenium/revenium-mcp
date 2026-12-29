"""Extended unit tests for MeteringManagement — deep CRUD coverage.

Covers handle_action routing for submit, lookup, batch_lookup, field_coverage,
and various discovery/integration actions that were previously uncovered.
Mocks self.get_client() to avoid real API calls.
"""

import ast
import json

import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

from mcp.types import TextContent

from src.revenium_mcp_server.auth.tenant_scope import LOCAL_TENANT_SCOPE
from src.revenium_mcp_server.client import ReveniumAPIError
from src.revenium_mcp_server.common.auth_response_envelope import (
    auth_scope_unresolved_to_tool_error,
)
from src.revenium_mcp_server.common.error_handling import ErrorCodes, ToolError
from src.revenium_mcp_server.tools_decomposed.metering_management import (
    _LOOKUP_DEFAULT_PAGE_SIZE,
    MeteringManagement,
    MeteringTransactionManager,
)

from tests.unit._helpers_hal import wire_embedded_reader


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

VALID_TX = {
    "model": "gpt-4",
    "provider": "OPENAI",
    "input_tokens": 1500,
    "output_tokens": 800,
    "duration_ms": 2500,
}


def _make_client():
    client = MagicMock()
    client.team_id = "team_test"
    client.post = AsyncMock(return_value={"status": "ok", "id": "api_tx_001"})
    client.get = AsyncMock(return_value={})
    return client


def _make_mgmt_with_client():
    """Return (MeteringManagement, mock_client) with get_client patched."""
    mgmt = MeteringManagement()
    client = _make_client()
    mgmt.get_client = AsyncMock(return_value=client)
    return mgmt, client


# ===========================================================================
# handle_action — submit_ai_transaction (non-dry-run real path)
# ===========================================================================


class TestHandleActionSubmitTransaction:
    """Cover the submit_ai_transaction action through handle_action."""

    @pytest.mark.asyncio
    async def test_submit_real_calls_post_and_returns_submitted(self):
        mgmt, client = _make_mgmt_with_client()
        with patch.object(
            mgmt.transaction_manager,
            "_validate_transaction_inputs_async",
            new_callable=AsyncMock,
            return_value={"valid": True, "message": "ok"},
        ):
            with patch(
                "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
            ) as rc:
                rc.clear_request_cache = MagicMock()
                rc.get_cached_response = AsyncMock(return_value=None)
                rc.set_cached_response = AsyncMock()
                result = await mgmt.handle_action("submit_ai_transaction", VALID_TX.copy())

        assert isinstance(result[0], TextContent)
        assert "submitted" in result[0].text.lower() or "Transaction Submitted" in result[0].text
        client.post.assert_called_once()

    @pytest.mark.asyncio
    async def test_submit_with_optional_fields(self):
        """Submit with subscriber, organization_name, and other optional fields."""
        mgmt, client = _make_mgmt_with_client()
        args = {
            **VALID_TX,
            "organization_name": "org_abc",
            "product_name": "prod_123",
            "task_type": "analysis",
            "agent": "TestAgent",
            "trace_id": "trace_001",
            "subscriber": {
                "id": "sub_001",
                "email": "test@example.com",
                "credential": {"name": "api_key", "value": "secret"},
            },
            "response_quality_score": 0.95,
            "subscription_id": "sub_plan_001",
        }
        with patch.object(
            mgmt.transaction_manager,
            "_validate_transaction_inputs_async",
            new_callable=AsyncMock,
            return_value={"valid": True, "message": "ok"},
        ):
            with patch(
                "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
            ) as rc:
                rc.clear_request_cache = MagicMock()
                rc.get_cached_response = AsyncMock(return_value=None)
                rc.set_cached_response = AsyncMock()
                result = await mgmt.handle_action("submit_ai_transaction", args)

        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "submitted" in result[0].text.lower() or "Transaction Submitted" in result[0].text
        # Verify the payload sent to API includes optional fields
        call_args = client.post.call_args
        payload = call_args[1]["data"] if "data" in (call_args[1] or {}) else call_args[0][1] if len(call_args[0]) > 1 else None
        if payload:
            assert "organizationName" in payload
            assert "subscriber" in payload

    @pytest.mark.asyncio
    async def test_submit_dry_run_valid_shows_optional_fields(self):
        """Dry run with optional fields shows them in preview text."""
        mgmt, _ = _make_mgmt_with_client()
        args = {
            **VALID_TX,
            "dry_run": True,
            "organization_name": "org_abc",
            "subscriber": {"id": "sub_1", "email": "a@b.com", "credential": {"name": "key"}},
        }
        with patch.object(
            mgmt.validator,
            "validate_transaction",
            new_callable=AsyncMock,
            return_value={"valid": True, "errors": [], "warnings": [], "message": "ok"},
        ):
            result = await mgmt.handle_action("submit_ai_transaction", args)

        text = result[0].text
        assert "DRY RUN" in text
        assert "org_abc" in text
        assert "sub_1" in text
        assert "a@b.com" in text
        assert "key" in text

    @pytest.mark.asyncio
    async def test_submit_validation_failure_raises(self):
        """Submit with invalid data raises after validation failure."""
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt.transaction_manager,
            "_validate_transaction_inputs_async",
            new_callable=AsyncMock,
            return_value={"valid": False, "message": "Missing model field"},
        ):
            with patch(
                "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
            ) as rc:
                rc.clear_request_cache = MagicMock()
                with pytest.raises(Exception) as exc_info:
                    await mgmt.handle_action("submit_ai_transaction", {})
            assert "validation" in str(exc_info.value).lower() or "model" in str(exc_info.value).lower()


# ===========================================================================
# handle_action — submit_ai_transaction: ticket + skill attribution
# ===========================================================================


class TestSubmitTicketAndSkillAttribution:
    """The seven ticket/skill attribution fields ride the payload opt-in only."""

    SKILL_ARGS = {
        "ticket_id": "JIRA-1234",
        "skill_name": "portfolio-analyzer",
        "skill_source": "plugin",
        "skill_kind": "workflow",
        "skill_plugin_name": "quant-tools",
        "skill_marketplace_name": "internal-catalog",
        "skill_invocation_trigger": "user-slash",
    }
    PAYLOAD_KEYS = [
        "ticketId",
        "skillName",
        "skillSource",
        "skillKind",
        "skillPluginName",
        "skillMarketplaceName",
        "skillInvocationTrigger",
    ]

    @staticmethod
    def _payload_from(client):
        call_args = client.post.call_args
        return call_args[1]["data"] if "data" in (call_args[1] or {}) else call_args[0][1]

    @pytest.mark.asyncio
    async def test_submit_carries_ticket_and_skill_fields(self):
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, **self.SKILL_ARGS}
        await self._submit(mgmt, args)
        payload = self._payload_from(client)
        assert payload["ticketId"] == "JIRA-1234"
        assert payload["skillName"] == "portfolio-analyzer"
        assert payload["skillSource"] == "plugin"
        assert payload["skillKind"] == "workflow"
        assert payload["skillPluginName"] == "quant-tools"
        assert payload["skillMarketplaceName"] == "internal-catalog"
        assert payload["skillInvocationTrigger"] == "user-slash"

    @pytest.mark.asyncio
    async def test_submit_omits_absent_ticket_and_skill_fields(self):
        """No new keys appear when the arguments are absent — existing
        submissions keep byte-identical payloads."""
        mgmt, client = _make_mgmt_with_client()
        await self._submit(mgmt, VALID_TX.copy())
        payload = self._payload_from(client)
        for key in self.PAYLOAD_KEYS:
            assert key not in payload

    @pytest.mark.asyncio
    async def test_submit_rejects_overlong_ticket_id(self):
        """ticketId is capped at 256 chars by the API — pre-flight rejection."""
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, "ticket_id": "T" * 257}
        with pytest.raises(Exception) as exc_info:
            await self._submit(mgmt, args)
        assert "ticket_id" in str(exc_info.value).lower()
        client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_submit_accepts_256_char_ticket_id(self):
        """Boundary: exactly 256 characters is valid."""
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, "ticket_id": "T" * 256}
        await self._submit(mgmt, args)
        assert self._payload_from(client)["ticketId"] == "T" * 256

    async def _submit(self, mgmt, args):
        with patch(
            "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
        ) as rc:
            rc.clear_request_cache = MagicMock()
            rc.get_cached_response = AsyncMock(return_value=None)
            rc.set_cached_response = AsyncMock()
            return await mgmt.handle_action("submit_ai_transaction", args)

    @pytest.mark.asyncio
    async def test_submit_rejects_overlong_invocation_trigger(self):
        """The trigger is persisted in a 32-character column upstream; an
        overlong value fails the whole metric there, so it is rejected here."""
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, "skill_invocation_trigger": "t" * 33}
        with pytest.raises(Exception) as exc_info:
            await self._submit(mgmt, args)
        assert "skill_invocation_trigger" in str(exc_info.value).lower()
        client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_submit_accepts_32_char_invocation_trigger(self):
        """Boundary: exactly 32 characters is valid."""
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, "skill_invocation_trigger": "t" * 32}
        await self._submit(mgmt, args)
        assert self._payload_from(client)["skillInvocationTrigger"] == "t" * 32

    @pytest.mark.parametrize(
        "field, payload_key",
        [
            ("skill_name", "skillName"),
            ("skill_plugin_name", "skillPluginName"),
            ("skill_marketplace_name", "skillMarketplaceName"),
        ],
    )
    @pytest.mark.asyncio
    async def test_submit_rejects_overlong_skill_catalog_field(self, field, payload_key):
        """These land in 256-character skill-catalog columns upstream, behind a
        fail-open persistence step — an overlong value silently loses the
        transaction's skill attribution, so it must be rejected client-side."""
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, field: "s" * 257}
        with pytest.raises(Exception) as exc_info:
            await self._submit(mgmt, args)
        message = str(exc_info.value)
        assert field in message
        assert "256" in message
        client.post.assert_not_called()

    @pytest.mark.parametrize(
        "field, payload_key",
        [
            ("skill_name", "skillName"),
            ("skill_plugin_name", "skillPluginName"),
            ("skill_marketplace_name", "skillMarketplaceName"),
        ],
    )
    @pytest.mark.asyncio
    async def test_submit_accepts_256_char_skill_catalog_field(self, field, payload_key):
        """Boundary: exactly 256 characters is valid."""
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, field: "s" * 256}
        await self._submit(mgmt, args)
        assert self._payload_from(client)[payload_key] == "s" * 256

    @pytest.mark.asyncio
    async def test_submit_rejects_unlisted_skill_source(self):
        """skill_source is a closed vocabulary and the error names all of it."""
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, "skill_source": "marketplace"}
        with pytest.raises(Exception) as exc_info:
            await self._submit(mgmt, args)
        message = str(exc_info.value)
        assert "skill_source" in message
        for accepted in ("bundled", "projectSettings", "userSettings", "plugin"):
            assert accepted in message
        client.post.assert_not_called()

    @pytest.mark.parametrize(
        "skill_source", ["bundled", "projectSettings", "userSettings", "plugin"]
    )
    @pytest.mark.asyncio
    async def test_submit_accepts_every_listed_skill_source(self, skill_source):
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, "skill_source": skill_source}
        await self._submit(mgmt, args)
        assert self._payload_from(client)["skillSource"] == skill_source

    @pytest.mark.asyncio
    async def test_submit_rejects_unlisted_skill_kind(self):
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, "skill_kind": "analysis"}
        with pytest.raises(Exception) as exc_info:
            await self._submit(mgmt, args)
        message = str(exc_info.value)
        assert "skill_kind" in message
        assert "workflow" in message
        client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_submit_accepts_workflow_skill_kind(self):
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, "skill_kind": "workflow"}
        await self._submit(mgmt, args)
        assert self._payload_from(client)["skillKind"] == "workflow"

    @pytest.mark.asyncio
    async def test_input_schema_declares_ticket_and_skill_fields(self):
        """Agents only discover the fields if the schema advertises them."""
        mgmt, _ = _make_mgmt_with_client()
        schema = await mgmt._get_input_schema()
        properties = schema["properties"]
        for field in [
            "ticket_id",
            "skill_name",
            "skill_source",
            "skill_kind",
            "skill_plugin_name",
            "skill_marketplace_name",
            "skill_invocation_trigger",
        ]:
            assert properties[field]["type"] == "string"
            assert properties[field]["description"]
        assert "256" in properties["ticket_id"]["description"]
        assert "32" in properties["skill_invocation_trigger"]["description"]
        for accepted in ("bundled", "projectSettings", "userSettings", "plugin"):
            assert accepted in properties["skill_source"]["description"]
        assert "workflow" in properties["skill_kind"]["description"]


# ===========================================================================
# validate action — the standalone pipeline agrees with the submit path
# ===========================================================================


class TestValidateActionTicketAndSkillFields:
    """The validate action must reach the same verdict as submit_ai_transaction,
    otherwise agents get a green light on payloads the submit path rejects."""

    @staticmethod
    async def _validate(args):
        mgmt, _ = _make_mgmt_with_client()
        with patch(
            "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
        ) as rc:
            rc.clear_request_cache = MagicMock()
            rc.get_cached_response = AsyncMock(return_value=None)
            rc.set_cached_response = AsyncMock()
            result = await mgmt.handle_action("validate", args)
        return result[0].text

    @pytest.mark.asyncio
    async def test_validate_rejects_overlong_ticket_id(self):
        text = await self._validate({**VALID_TX, "ticket_id": "T" * 257})
        assert "Validation Failed" in text
        assert "ticket_id" in text
        assert "256" in text

    @pytest.mark.asyncio
    async def test_validate_accepts_256_char_ticket_id(self):
        text = await self._validate({**VALID_TX, "ticket_id": "T" * 256})
        assert "Validation Successful" in text

    @pytest.mark.asyncio
    async def test_validate_rejects_overlong_invocation_trigger(self):
        text = await self._validate({**VALID_TX, "skill_invocation_trigger": "t" * 33})
        assert "Validation Failed" in text
        assert "skill_invocation_trigger" in text
        assert "32" in text

    @pytest.mark.parametrize(
        "field", ["skill_name", "skill_plugin_name", "skill_marketplace_name"]
    )
    @pytest.mark.asyncio
    async def test_validate_rejects_overlong_skill_catalog_field(self, field):
        text = await self._validate({**VALID_TX, field: "s" * 257})
        assert "Validation Failed" in text
        assert field in text
        assert "256" in text

    @pytest.mark.parametrize(
        "field", ["skill_name", "skill_plugin_name", "skill_marketplace_name"]
    )
    @pytest.mark.asyncio
    async def test_validate_accepts_256_char_skill_catalog_field(self, field):
        text = await self._validate({**VALID_TX, field: "s" * 256})
        assert "Validation Successful" in text

    @pytest.mark.asyncio
    async def test_validate_rejects_unlisted_skill_source(self):
        text = await self._validate({**VALID_TX, "skill_source": "marketplace"})
        assert "Validation Failed" in text
        assert "skill_source" in text


# ===========================================================================
# handle_action — submit_ai_transaction: completion provenance fields
# ===========================================================================


class TestSubmitCompletionProvenanceFields:
    """effort, model_host and subscriber_email_source ride the payload opt-in only.

    They are the write-side provenance fields the OTLP path already carries;
    without them an agent-metered transaction lands in the unattributed-host
    bucket while an OTLP-ingested one for the same tenant does not.
    """

    PROVENANCE_ARGS = {
        "effort": "high",
        "model_host": "bedrock",
        "subscriber_email_source": "jwt",
    }
    PAYLOAD_KEYS = ["effort", "modelHost", "subscriberEmailSource"]

    @staticmethod
    def _payload_from(client):
        call_args = client.post.call_args
        return call_args[1]["data"] if "data" in (call_args[1] or {}) else call_args[0][1]

    async def _submit(self, mgmt, args):
        with patch(
            "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
        ) as rc:
            rc.clear_request_cache = MagicMock()
            rc.get_cached_response = AsyncMock(return_value=None)
            rc.set_cached_response = AsyncMock()
            return await mgmt.handle_action("submit_ai_transaction", args)

    @pytest.mark.asyncio
    async def test_submit_carries_provenance_fields(self):
        mgmt, client = _make_mgmt_with_client()
        await self._submit(mgmt, {**VALID_TX, **self.PROVENANCE_ARGS})
        payload = self._payload_from(client)
        assert payload["effort"] == "high"
        assert payload["modelHost"] == "bedrock"
        assert payload["subscriberEmailSource"] == "jwt"

    @pytest.mark.asyncio
    async def test_submit_omits_absent_provenance_fields(self):
        """An unset field is absent from the payload, never null — existing
        submissions keep byte-identical payloads."""
        mgmt, client = _make_mgmt_with_client()
        await self._submit(mgmt, VALID_TX.copy())
        payload = self._payload_from(client)
        for key in self.PAYLOAD_KEYS:
            assert key not in payload

    @pytest.mark.parametrize(
        "field, payload_key, max_length",
        [
            ("effort", "effort", 16),
            ("model_host", "modelHost", 50),
            ("subscriber_email_source", "subscriberEmailSource", 20),
        ],
    )
    @pytest.mark.asyncio
    async def test_submit_rejects_overlong_provenance_field(self, field, payload_key, max_length):
        """Each cap is the spec's maxLength — over it the API 400s, so the
        rejection happens here with a structured, actionable error."""
        mgmt, client = _make_mgmt_with_client()
        args = {**VALID_TX, field: "a" * (max_length + 1)}
        with pytest.raises(Exception) as exc_info:
            await self._submit(mgmt, args)
        message = str(exc_info.value)
        assert field in message
        assert str(max_length) in message
        client.post.assert_not_called()

    @pytest.mark.parametrize(
        "field, payload_key, max_length",
        [
            ("effort", "effort", 16),
            ("model_host", "modelHost", 50),
            ("subscriber_email_source", "subscriberEmailSource", 20),
        ],
    )
    @pytest.mark.asyncio
    async def test_submit_accepts_provenance_field_at_the_cap(self, field, payload_key, max_length):
        """Boundary: exactly maxLength characters is valid."""
        mgmt, client = _make_mgmt_with_client()
        await self._submit(mgmt, {**VALID_TX, field: "a" * max_length})
        assert self._payload_from(client)[payload_key] == "a" * max_length

    @pytest.mark.parametrize("effort", ["high", "very_high", "low-ish", "Effort2", "ULTRA9"])
    @pytest.mark.asyncio
    async def test_submit_accepts_any_well_formed_effort(self, effort):
        """The effort vocabulary is deliberately open: vendor levels differ and
        evolve, and an unrecognised but well-formed value is stored verbatim.
        Underscore and hyphen are inside the accepted character class."""
        mgmt, client = _make_mgmt_with_client()
        await self._submit(mgmt, {**VALID_TX, "effort": effort})
        assert self._payload_from(client)["effort"] == effort

    @pytest.mark.parametrize("effort", ["very high", "high!", "high.effort", "high/low", ""])
    @pytest.mark.asyncio
    async def test_submit_rejects_malformed_effort(self, effort):
        """Shape is enforced even though the vocabulary is not."""
        mgmt, client = _make_mgmt_with_client()
        with pytest.raises(Exception) as exc_info:
            await self._submit(mgmt, {**VALID_TX, "effort": effort})
        assert "effort" in str(exc_info.value)
        client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_model_host_is_not_the_model_source_filter(self):
        """model_host is a NEW write-side field: the billing infrastructure
        (bedrock, vertex, anthropic). It must not be conflated with the
        read-side model_source filter (the routing layer: LITELLM, OPENROUTER),
        which stays out of the submission payload."""
        from src.revenium_mcp_server.tools_decomposed.metering_management import (
            _COMPLETIONS_FILTER_PARAM_MAP,
        )

        assert "model_source" in _COMPLETIONS_FILTER_PARAM_MAP
        assert "model_host" not in _COMPLETIONS_FILTER_PARAM_MAP

        mgmt, client = _make_mgmt_with_client()
        await self._submit(mgmt, {**VALID_TX, "model_host": "vertex"})
        payload = self._payload_from(client)
        assert payload["modelHost"] == "vertex"
        assert "modelSource" not in payload

    @pytest.mark.asyncio
    async def test_input_schema_declares_provenance_fields(self):
        """Agents only discover the fields if the schema advertises them."""
        mgmt, _ = _make_mgmt_with_client()
        schema = await mgmt._get_input_schema()
        properties = schema["properties"]
        for field in ["effort", "model_host", "subscriber_email_source"]:
            assert properties[field]["type"] == "string"
            assert properties[field]["description"]
        assert "16" in properties["effort"]["description"]
        assert "50" in properties["model_host"]["description"]
        assert "20" in properties["subscriber_email_source"]["description"]


class TestValidateActionCompletionProvenanceFields:
    """The validate action must reach the same verdict as submit_ai_transaction."""

    @staticmethod
    async def _validate(args):
        mgmt, _ = _make_mgmt_with_client()
        with patch(
            "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
        ) as rc:
            rc.clear_request_cache = MagicMock()
            rc.get_cached_response = AsyncMock(return_value=None)
            rc.set_cached_response = AsyncMock()
            result = await mgmt.handle_action("validate", args)
        return result[0].text

    @pytest.mark.parametrize(
        "field, max_length",
        [("effort", 16), ("model_host", 50), ("subscriber_email_source", 20)],
    )
    @pytest.mark.asyncio
    async def test_validate_rejects_overlong_provenance_field(self, field, max_length):
        text = await self._validate({**VALID_TX, field: "a" * (max_length + 1)})
        assert "Validation Failed" in text
        assert field in text
        assert str(max_length) in text

    @pytest.mark.parametrize(
        "field, max_length",
        [("effort", 16), ("model_host", 50), ("subscriber_email_source", 20)],
    )
    @pytest.mark.asyncio
    async def test_validate_accepts_provenance_field_at_the_cap(self, field, max_length):
        text = await self._validate({**VALID_TX, field: "a" * max_length})
        assert "Validation Successful" in text

    @pytest.mark.asyncio
    async def test_validate_rejects_malformed_effort(self):
        text = await self._validate({**VALID_TX, "effort": "very high"})
        assert "Validation Failed" in text
        assert "effort" in text

    @pytest.mark.asyncio
    async def test_validate_accepts_unrecognised_well_formed_effort(self):
        text = await self._validate({**VALID_TX, "effort": "ultra_9"})
        assert "Validation Successful" in text

    @pytest.mark.parametrize(
        "args, expected",
        [
            ({"effort": "ultra_9"}, True),
            ({"effort": "very high"}, False),
            ({"effort": "e" * 17}, False),
            ({"model_host": "h" * 50}, True),
            ({"model_host": "h" * 51}, False),
            ({"subscriber_email_source": "s" * 20}, True),
            ({"subscriber_email_source": "s" * 21}, False),
        ],
    )
    @pytest.mark.usefixtures("bypass_response_cache")
    @pytest.mark.asyncio
    async def test_live_validator_verdict_on_provenance_fields(self, args, expected):
        """The validator behind submit, validate and a dry run judges each variant."""
        mgmt, _ = _make_mgmt_with_client()
        result = await mgmt.transaction_manager._validate_transaction_inputs_async(
            {**VALID_TX, **args}
        )
        assert result["valid"] is expected


# ===========================================================================
# handle_action — get_transaction_status (found path)
# ===========================================================================


class TestHandleActionTransactionStatusFound:
    """Cover the get_transaction_status action — found in session store."""

    @pytest.mark.asyncio
    async def test_found_transaction_shows_status(self):
        from datetime import datetime, timezone

        mgmt, _ = _make_mgmt_with_client()
        # Pre-populate the transaction store
        mgmt.transaction_manager.transaction_store.put(LOCAL_TENANT_SCOPE, "tx_found", {
            "payload": {"model": "gpt-4", "provider": "OPENAI"},
            "timestamp": datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
            "verified": True,
            "submitted": True,
        })
        result = await mgmt.handle_action("get_transaction_status", {"transaction_id": "tx_found"})
        text = result[0].text
        assert "Found" in text or "found" in text.lower()
        assert "gpt-4" in text
        assert "OPENAI" in text


# ===========================================================================
# handle_action — lookup_transactions
# ===========================================================================


class TestHandleActionLookupTransactions:
    """Cover the lookup_transactions action path."""

    @pytest.mark.asyncio
    async def test_lookup_returns_formatted_results(self):
        mgmt, client = _make_mgmt_with_client()
        # Mock the transaction_manager.lookup_transactions
        lookup_result = {
            "summary": {
                "total_requested": 2,
                "found_count": 1,
                "missing_count": 1,
                "sources": {"session": 1, "api": 0},
            },
            "results": [
                {
                    "transaction_id": "tx_001",
                    "found": True,
                    "source": "session",
                    "transaction_data": {"model": "gpt-4", "inputTokenCount": 1500},
                },
                {
                    "transaction_id": "tx_002",
                    "found": False,
                    "source": "api",
                    "message": "Not found in 5000 transactions",
                },
            ],
            "configuration": {},
        }
        with patch.object(
            mgmt.transaction_manager,
            "lookup_transactions",
            new_callable=AsyncMock,
            return_value=lookup_result,
        ):
            result = await mgmt.handle_action(
                "lookup_transactions",
                {"transaction_ids": ["tx_001", "tx_002"]},
            )
        text = result[0].text
        assert "Lookup Results" in text
        assert "1/2" in text
        assert "tx_001" in text
        assert "Not Found" in text or "not found" in text.lower()

    @pytest.mark.asyncio
    async def test_lookup_with_return_transaction_data_summary(self):
        mgmt, _ = _make_mgmt_with_client()
        lookup_result = {
            "summary": {
                "total_requested": 1,
                "found_count": 1,
                "missing_count": 0,
                "sources": {"session": 1, "api": 0},
            },
            "results": [
                {
                    "transaction_id": "tx_s1",
                    "found": True,
                    "source": "session",
                    "transaction_data": {
                        "model": "claude-3",
                        "provider": "ANTHROPIC",
                        "inputTokenCount": 500,
                        "outputTokenCount": 200,
                    },
                },
            ],
            "configuration": {},
        }
        with patch.object(
            mgmt.transaction_manager,
            "lookup_transactions",
            new_callable=AsyncMock,
            return_value=lookup_result,
        ):
            result = await mgmt.handle_action(
                "lookup_transactions",
                {"transaction_ids": ["tx_s1"], "return_transaction_data": "summary"},
            )
        text = result[0].text
        assert "claude-3" in text or "Model" in text

    @pytest.mark.asyncio
    async def test_lookup_with_return_transaction_data_full(self):
        mgmt, _ = _make_mgmt_with_client()
        lookup_result = {
            "summary": {
                "total_requested": 1,
                "found_count": 1,
                "missing_count": 0,
                "sources": {"session": 0, "api": 1},
            },
            "results": [
                {
                    "transaction_id": "tx_full",
                    "found": True,
                    "source": "api",
                    "transaction_data": {
                        "model": "gpt-4o",
                        "provider": "OPENAI",
                        "inputTokenCount": 1000,
                        "outputTokenCount": 500,
                        "requestDuration": 3000,
                        "totalCost": 0.05,
                    },
                },
            ],
            "configuration": {},
        }
        with patch.object(
            mgmt.transaction_manager,
            "lookup_transactions",
            new_callable=AsyncMock,
            return_value=lookup_result,
        ):
            result = await mgmt.handle_action(
                "lookup_transactions",
                {"transaction_ids": ["tx_full"], "return_transaction_data": "full"},
            )
        text = result[0].text
        assert "Found" in text or "found" in text.lower()

    @pytest.mark.asyncio
    async def test_lookup_with_boolean_true_renders_full_details(self):
        """BACK-3222: `true` returns the record, trace grouping included."""
        mgmt, _ = _make_mgmt_with_client()
        lookup_result = {
            "summary": {
                "total_requested": 1,
                "found_count": 1,
                "missing_count": 0,
                "sources": {"session": 0, "api": 1},
            },
            "results": [
                {
                    "transaction_id": "tx_trace",
                    "found": True,
                    "source": "api",
                    "transaction_data": {
                        "model": "gpt-4o",
                        "provider": "OPENAI",
                        "inputTokenCount": 1000,
                        "outputTokenCount": 500,
                        "totalCost": 0.05,
                        "traceId": "trace_abc123",
                        "traceType": "document_analysis",
                        "traceName": "Customer Onboarding - Acme Corp",
                        "parentTransactionId": "tx_parent_9",
                        "operationType": "completion",
                        "operationSubtype": "summarize",
                        "agenticJobId": "job-abc-123",
                    },
                },
            ],
            "configuration": {},
        }
        with patch.object(
            mgmt.transaction_manager,
            "lookup_transactions",
            new_callable=AsyncMock,
            return_value=lookup_result,
        ):
            result = await mgmt.handle_action(
                "lookup_transactions",
                {"transaction_ids": ["tx_trace"], "return_transaction_data": True},
            )
        text = result[0].text
        assert "Cost Breakdown" in text
        assert "Session Tracking" in text
        assert text.count("**Trace Type**: document_analysis") == 1
        assert "**Trace Name**: Customer Onboarding - Acme Corp" in text
        assert "**Parent Transaction ID**: tx_parent_9" in text
        assert "**Operation Subtype**: summarize" in text
        assert "**Agentic Job ID**: job-abc-123" in text

    @pytest.mark.asyncio
    async def test_adjusted_settings_are_named_in_the_answer(self):
        mgmt, client = _make_mgmt_with_client()
        client.get = AsyncMock(return_value={"_embedded": {"aICompletionMetricResourceList": []}})
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await mgmt.handle_action(
                "lookup_transactions",
                {"transaction_ids": ["tx_late"], "max_retries": 50},
            )
        text = result[0].text
        assert "**Adjusted**: max_retries 50 is above the limit of 10; used 10" in text
        assert text.index("**Adjusted**") > text.index("Transaction tx_late")

    @pytest.mark.asyncio
    async def test_full_lookup_shows_the_reasoning_token_count(self):
        """BACK-4794: the count a submit stores is read back."""
        mgmt, _ = _make_mgmt_with_client()
        lookup_result = {
            "summary": {
                "total_requested": 1,
                "found_count": 1,
                "missing_count": 0,
                "sources": {"session": 0, "api": 1},
            },
            "results": [
                {
                    "transaction_id": "tx_full",
                    "found": True,
                    "source": "api",
                    "transaction_data": {
                        "model": "gpt-4o",
                        "provider": "OPENAI",
                        "inputTokenCount": 1000,
                        "outputTokenCount": 500,
                        "requestDuration": 3000,
                        "totalCost": 0.05,
                        "cacheReadTokenCount": 40,
                        "reasoningTokenCount": 100,
                    },
                },
            ],
            "configuration": {},
        }
        with patch.object(
            mgmt.transaction_manager,
            "lookup_transactions",
            new_callable=AsyncMock,
            return_value=lookup_result,
        ):
            result = await mgmt.handle_action(
                "lookup_transactions",
                {"transaction_ids": ["tx_full"], "return_transaction_data": "full"},
            )
        text = result[0].text
        assert "\n- **Reasoning Tokens**: 100\n" in text
        # A top-level bullet, not a line inside the Cache Tokens section.
        cache_start = text.index("- **Cache Tokens**:")
        cache_end = text.index("\n- **", cache_start + 1)
        assert "Reasoning Tokens" not in text[cache_start:cache_end]

    @pytest.mark.asyncio
    async def test_full_recent_lookup_shows_the_reasoning_token_count(self):
        mgmt, client = _make_mgmt_with_client()
        client.get = AsyncMock(
            return_value=_completions_page(
                [
                    {
                        "transactionId": "tx_recent",
                        "model": "gpt-4o",
                        "provider": "OPENAI",
                        "reasoningTokenCount": 7,
                    }
                ]
            )
        )
        text = await mgmt._handle_lookup_recent_transactions(
            client, {"page": 0, "page_size": 5, "return_transaction_data": "full"}
        )
        assert "\n- **Reasoning Tokens**: 7\n" in text



def _completions_page(transactions, total_pages=1):
    return {
        "_embedded": {"aICompletionMetricResourceList": transactions},
        "page": {"totalPages": total_pages},
    }


class TestLookupPlatformFailureIsAnError:
    """A platform error, refused access or timeout during a lookup answers as
    an error naming it, never as "Not Found": a developer told a transaction
    does not exist may resubmit one that does."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure,cause",
        [
            (ReveniumAPIError("HTTP 503: Service Unavailable", status_code=503), "HTTP 503"),
            (ReveniumAPIError("HTTP 403: Forbidden", status_code=403), "HTTP 403"),
            (ReveniumAPIError("Request failed: Request timed out after 30s"), "timed out"),
        ],
        ids=["503", "403", "timeout"],
    )
    async def test_platform_failure_is_not_reported_as_not_found(self, failure, cause):
        mgmt, client = _make_mgmt_with_client()
        client.get = AsyncMock(side_effect=failure)

        with pytest.raises(ToolError) as raised:
            await mgmt.handle_action(
                "lookup_transactions", {"transaction_ids": ["tx_fs_verify_1"]}
            )

        error = raised.value
        assert error.error_code == ErrorCodes.API_ERROR
        assert error.field == "transaction_ids"
        lines = error.message.splitlines()
        failed_lines = [line for line in lines if line.startswith("- tx_fs_verify_1: ")]
        assert len(failed_lines) == 1 and cause in failed_lines[0]
        not_found_line = next(line for line in lines if line.startswith("Not found:"))
        assert "tx_fs_verify_1" not in not_found_line
        assert any("403" in s for s in error.suggestions)

    @pytest.mark.asyncio
    async def test_failure_after_a_searched_page_says_incomplete(self):
        mgmt, client = _make_mgmt_with_client()
        client.get = AsyncMock(
            side_effect=[
                _completions_page([{"transactionId": "tx_other"}], total_pages=5),
                ReveniumAPIError("HTTP 502: Bad Gateway", status_code=502),
            ]
        )

        with pytest.raises(ToolError) as raised:
            await mgmt.handle_action("lookup_transactions", {"transaction_ids": ["tx_deep"]})

        failed_line = next(
            line for line in raised.value.message.splitlines() if line.startswith("- tx_deep: ")
        )
        assert "HTTP 502" in failed_line
        assert "incomplete" in failed_line
        assert "1 page" in failed_line

    @pytest.mark.asyncio
    async def test_found_ids_survive_a_failure_beside_them(self):
        mgmt, client = _make_mgmt_with_client()
        mgmt.transaction_manager.transaction_store.put(
            LOCAL_TENANT_SCOPE, "tx_session", {"payload": {"model": "gpt-4"}, "verified": False}
        )

        async def platform(endpoint, params=None, **kwargs):
            if params["transactionId"] == "tx_bad":
                raise ReveniumAPIError("HTTP 503: Service Unavailable", status_code=503)
            return _completions_page([{"transactionId": params["transactionId"]}])

        client.get = AsyncMock(side_effect=platform)

        with pytest.raises(ToolError) as raised:
            await mgmt.handle_action(
                "lookup_transactions",
                {"transaction_ids": ["tx_session", "tx_ok", "tx_bad"]},
            )

        lines = raised.value.message.splitlines()
        assert lines[0] == "Transaction lookup failed for 1 of 3: the platform did not answer."
        found_line = next(line for line in lines if line.startswith("Found:"))
        assert "tx_session" in found_line and "tx_ok" in found_line
        assert "tx_bad" not in found_line
        assert raised.value.value == ["tx_bad"]

    @pytest.mark.asyncio
    async def test_ids_still_polling_when_a_failure_stops_are_unfinished_not_missing(self):
        mgmt, client = _make_mgmt_with_client()
        searched = []

        async def platform(endpoint, params=None, **kwargs):
            searched.append(params["transactionId"])
            if params["transactionId"] == "tx_bad":
                raise ReveniumAPIError("HTTP 503: Service Unavailable", status_code=503)
            return _completions_page([])

        client.get = AsyncMock(side_effect=platform)

        with patch("asyncio.sleep", new_callable=AsyncMock) as sleep, pytest.raises(
            ToolError
        ) as raised:
            await mgmt.handle_action(
                "lookup_transactions",
                {"transaction_ids": ["tx_late", "tx_bad"], "max_retries": 3},
            )

        sleep.assert_not_called()
        lines = raised.value.message.splitlines()
        not_found_line = next(line for line in lines if line.startswith("Not found:"))
        assert "tx_late" not in not_found_line
        unfinished_line = next(line for line in lines if line.startswith("Not found yet"))
        assert "tx_late" in unfinished_line
        assert any("not found yet" in s for s in raised.value.suggestions)

    @pytest.mark.asyncio
    async def test_unreadable_answer_is_not_called_a_platform_outage(self):
        mgmt, client = _make_mgmt_with_client()
        client.get = AsyncMock(
            return_value={"_embedded": {"aICompletionMetricResourceList": ["not-a-record"]}}
        )

        with pytest.raises(ToolError) as raised:
            await mgmt.handle_action("lookup_transactions", {"transaction_ids": ["tx_odd"]})

        lines = raised.value.message.splitlines()
        assert lines[0] == "Transaction lookup failed for 1 of 1: the search did not complete."
        assert "the platform did not answer" not in raised.value.message
        failed_line = next(line for line in lines if line.startswith("- tx_odd: "))
        assert "could not read the answer" in failed_line

    @pytest.mark.asyncio
    async def test_auth_error_in_search_is_not_relabelled(self):
        mgmt, client = _make_mgmt_with_client()
        type(client).team_id = PropertyMock(side_effect=auth_scope_unresolved_to_tool_error())

        with pytest.raises(ToolError) as raised:
            await mgmt.handle_action("lookup_transactions", {"transaction_ids": ["tx_1"]})

        assert raised.value.error_code == ErrorCodes.AUTH_SCOPE_UNRESOLVED

    @pytest.mark.asyncio
    async def test_real_empty_search_still_says_not_found(self):
        mgmt, client = _make_mgmt_with_client()
        client.get = AsyncMock(return_value=_completions_page([]))

        result = await mgmt.handle_action("lookup_transactions", {"transaction_ids": ["tx_gone"]})

        text = result[0].text
        assert "❌ **Not Found**" in text
        assert "**Summary**: 0/1 transactions found" in text


# ===========================================================================
# handle_action — lookup_recent_transactions
# ===========================================================================


class TestHandleActionLookupRecent:
    """Cover lookup_recent_transactions action path."""

    @pytest.mark.asyncio
    async def test_lookup_recent_returns_text(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt,
            "_handle_lookup_recent_transactions",
            new_callable=AsyncMock,
            return_value="Recent transactions summary here",
        ):
            result = await mgmt.handle_action("lookup_recent_transactions", {"page": 0})
        assert isinstance(result[0], TextContent)
        assert "Recent transactions" in result[0].text


# ===========================================================================
# handle_action — discovery actions
# ===========================================================================


class TestHandleActionDiscovery:
    """Cover discovery/integration actions routing."""

    @pytest.mark.asyncio
    async def test_list_ai_models(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_list_ai_models", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="AI models list")],
        ):
            result = await mgmt.handle_action("list_ai_models", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "AI models list" in result[0].text

    @pytest.mark.asyncio
    async def test_search_ai_models(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_search_ai_models", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Search results")],
        ):
            result = await mgmt.handle_action("search_ai_models", {"query": "gpt"})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Search results" in result[0].text

    @pytest.mark.asyncio
    async def test_get_supported_providers(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_supported_providers", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Providers")],
        ):
            result = await mgmt.handle_action("get_supported_providers", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Providers" in result[0].text

    @pytest.mark.asyncio
    async def test_validate_model_provider(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_validate_model_provider", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Valid")],
        ):
            result = await mgmt.handle_action("validate_model_provider", {"model": "gpt-4", "provider": "openai"})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Valid" in result[0].text


    @pytest.mark.asyncio
    async def test_estimate_transaction_cost(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_estimate_transaction_cost", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Estimated cost: $0.05")],
        ):
            result = await mgmt.handle_action("estimate_transaction_cost", {"model": "gpt-4"})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Estimated cost" in result[0].text

    @pytest.mark.asyncio
    async def test_get_agent_summary(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_agent_summary", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Agent summary")],
        ):
            result = await mgmt.handle_action("get_agent_summary", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Agent summary" in result[0].text

    @pytest.mark.asyncio
    async def test_parse_natural_language(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_parse_natural_language", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Parsed")],
        ):
            result = await mgmt.handle_action("parse_natural_language", {"text": "submit gpt-4 transaction"})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Parsed" in result[0].text


class TestListAiModelsTotalCount:
    """list_ai_models must report totalElements from the API, not page size."""

    @pytest.mark.asyncio
    async def test_total_models_uses_total_elements_not_page_length(self):
        mgmt = MeteringManagement()
        page_size = 10
        catalog_total = 437

        models = [
            {"name": f"model-{i}", "provider": "OPENAI",
             "inputCostPerToken": 0.0, "outputCostPerToken": 0.0}
            for i in range(page_size)
        ]
        api_response = {
            "_embedded": {"aIModelResourceList": models},
            "page": {"totalElements": catalog_total, "totalPages": 44, "size": page_size, "number": 0},
        }
        fake_client = wire_embedded_reader(MagicMock())
        fake_client.get_ai_models = AsyncMock(return_value=api_response)

        with patch.object(mgmt, "get_client", new_callable=AsyncMock) as mock_gc:
            mock_gc.return_value = fake_client
            result = await mgmt._handle_list_ai_models({"page": 0, "size": page_size})

        text = result[0].text
        assert f"**Total Models Found**: {catalog_total}" in text, (
            f"Expected '**Total Models Found**: {catalog_total}' (totalElements), "
            f"got text:\n{text}"
        )


# ===========================================================================
# handle_action — integration support actions
# ===========================================================================


class TestGetApiEndpointsContent:
    """The self-doc must describe the real wire contract of the completions
    read endpoints: teamId required on the list, real param names, the
    MCP-injected vs REST-caller distinction, and per-endpoint auth headers.
    The old text documented phantom params (transaction_ids/since/limit)
    and omitted teamId entirely.
    """

    @pytest.mark.asyncio
    async def test_completions_list_documents_real_params(self):
        mgmt, _ = _make_mgmt_with_client()
        result = await mgmt._handle_get_api_endpoints()
        text = result[0].text
        assert "`teamId` (required" in text
        assert "`page`" in text and "`size`" in text and "`sort`" in text
        assert "transaction_ids" not in text
        assert "`since`" not in text
        assert "`limit`" not in text

    @pytest.mark.asyncio
    async def test_distinguishes_mcp_injected_from_rest_supplied(self):
        mgmt, _ = _make_mgmt_with_client()
        result = await mgmt._handle_get_api_endpoints()
        assert "MCP injects" in result[0].text

    @pytest.mark.asyncio
    async def test_by_id_endpoint_documents_spec_path_param(self):
        mgmt, _ = _make_mgmt_with_client()
        text = (await mgmt._handle_get_api_endpoints())[0].text
        assert "completions/{id}" in text

    @pytest.mark.asyncio
    async def test_headers_are_per_endpoint_not_blanket_required(self):
        mgmt, _ = _make_mgmt_with_client()
        text = (await mgmt._handle_get_api_endpoints())[0].text
        assert "each endpoint reads the one it requires" in text
        assert "Request Headers (All Endpoints)" not in text


class TestHandleActionIntegration:
    """Cover integration support actions routing."""

    @pytest.mark.asyncio
    async def test_get_api_endpoints(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_api_endpoints", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="API endpoints")],
        ):
            result = await mgmt.handle_action("get_api_endpoints", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "API endpoints" in result[0].text

    @pytest.mark.asyncio
    async def test_get_authentication_details(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_authentication_details", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Auth details")],
        ):
            result = await mgmt.handle_action("get_authentication_details", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Auth details" in result[0].text

    @pytest.mark.asyncio
    async def test_get_response_formats(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_response_formats", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Response formats")],
        ):
            result = await mgmt.handle_action("get_response_formats", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Response formats" in result[0].text

    @pytest.mark.asyncio
    async def test_get_integration_config(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_integration_config", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Config")],
        ):
            result = await mgmt.handle_action("get_integration_config", {"language": "python"})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Config" in result[0].text

    @pytest.mark.asyncio
    async def test_get_rate_limits(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_rate_limits", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Rate limits")],
        ):
            result = await mgmt.handle_action("get_rate_limits", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Rate limits" in result[0].text

    @pytest.mark.asyncio
    async def test_get_integration_guide(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_integration_guide", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Guide")],
        ):
            result = await mgmt.handle_action("get_integration_guide", {"language": "python"})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Guide" in result[0].text


# ===========================================================================
# handle_action — tiered capability actions
# ===========================================================================


class TestHandleActionTieredCapabilities:
    """Cover tiered capability action routing."""

    @pytest.mark.asyncio
    async def test_get_submission_capabilities(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_submission_capabilities", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Submission caps")],
        ):
            result = await mgmt.handle_action("get_submission_capabilities", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Submission caps" in result[0].text

    @pytest.mark.asyncio
    async def test_get_lookup_capabilities(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_lookup_capabilities", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Lookup caps")],
        ):
            result = await mgmt.handle_action("get_lookup_capabilities", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Lookup caps" in result[0].text

    @pytest.mark.asyncio
    async def test_get_integration_capabilities(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_integration_capabilities", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Integration caps")],
        ):
            result = await mgmt.handle_action("get_integration_capabilities", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Integration caps" in result[0].text

    @pytest.mark.asyncio
    async def test_get_validation_capabilities(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_validation_capabilities", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Validation caps")],
        ):
            result = await mgmt.handle_action("get_validation_capabilities", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Validation caps" in result[0].text

    @pytest.mark.asyncio
    async def test_get_field_documentation(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_field_documentation", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Field docs")],
        ):
            result = await mgmt.handle_action("get_field_documentation", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Field docs" in result[0].text

    @pytest.mark.asyncio
    async def test_get_business_rules(self):
        mgmt, _ = _make_mgmt_with_client()
        with patch.object(
            mgmt, "_handle_get_business_rules", new_callable=AsyncMock,
            return_value=[TextContent(type="text", text="Business rules")],
        ):
            result = await mgmt.handle_action("get_business_rules", {})
        assert isinstance(result[0], TextContent)
        assert result[0].text
        assert "Business rules" in result[0].text


# ===========================================================================
# MeteringTransactionManager — submit_transaction internals
# ===========================================================================


class TestSubmitTransactionInternals:
    """Cover submit_transaction method on MeteringTransactionManager directly."""

    @pytest.mark.asyncio
    async def test_submit_stores_transaction_in_session(self):
        mgr = MeteringTransactionManager()
        client = _make_client()
        with patch.object(
            mgr, "_validate_transaction_inputs_async",
            new_callable=AsyncMock,
            return_value={"valid": True, "message": "ok"},
        ):
            with patch(
                "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
            ) as rc:
                rc.get_cached_response = AsyncMock(return_value=None)
                rc.set_cached_response = AsyncMock()
                result = await mgr.submit_transaction(client, VALID_TX.copy(), LOCAL_TENANT_SCOPE)

        assert result["status"] == "submitted"
        stored = mgr.transaction_store.get(LOCAL_TENANT_SCOPE, result["transaction_id"])
        assert stored is not None
        assert stored["submitted"] is True
        assert stored["verified"] is False

    @pytest.mark.asyncio
    async def test_submit_uses_cached_response_on_retry(self):
        mgr = MeteringTransactionManager()
        client = _make_client()
        cached_resp = {"status": "ok", "cached": True}
        with patch.object(
            mgr, "_validate_transaction_inputs_async",
            new_callable=AsyncMock,
            return_value={"valid": True, "message": "ok"},
        ):
            with patch(
                "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
            ) as rc:
                rc.get_cached_response = AsyncMock(return_value=cached_resp)
                rc.set_cached_response = AsyncMock()
                result = await mgr.submit_transaction(client, VALID_TX.copy(), LOCAL_TENANT_SCOPE)

        # API should NOT have been called since cache hit
        client.post.assert_not_called()
        assert result["status"] == "submitted"

    @pytest.mark.asyncio
    async def test_submit_with_time_to_first_token_provided(self):
        mgr = MeteringTransactionManager()
        client = _make_client()
        args = {**VALID_TX, "time_to_first_token": 200}
        with patch.object(
            mgr, "_validate_transaction_inputs_async",
            new_callable=AsyncMock,
            return_value={"valid": True, "message": "ok"},
        ):
            with patch(
                "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
            ) as rc:
                rc.get_cached_response = AsyncMock(return_value=None)
                rc.set_cached_response = AsyncMock()
                result = await mgr.submit_transaction(client, args, LOCAL_TENANT_SCOPE)

        call_data = client.post.call_args
        payload = call_data[1].get("data") if call_data[1] else call_data[0][1]
        assert payload["timeToFirstToken"] == 200

    @pytest.mark.usefixtures("bypass_response_cache")
    @pytest.mark.asyncio
    async def test_submit_negative_ttft_raises(self):
        """The live validator converts a string without a range check, so submit refuses it."""
        client = _make_client()
        args = {**VALID_TX, "time_to_first_token": "-5"}
        with pytest.raises(ToolError) as exc_info:
            await MeteringTransactionManager().submit_transaction(client, args, LOCAL_TENANT_SCOPE)
        assert "Invalid time_to_first_token: Must be non-negative" in exc_info.value.message
        client.post.assert_not_called()

    @pytest.mark.usefixtures("bypass_response_cache")
    @pytest.mark.asyncio
    async def test_submit_non_numeric_ttft_raises(self):
        client = _make_client()
        args = {**VALID_TX, "time_to_first_token": "abc"}
        with pytest.raises(ToolError) as exc_info:
            await MeteringTransactionManager().submit_transaction(client, args, LOCAL_TENANT_SCOPE)
        assert "• time_to_first_token: Cannot convert 'abc' to integer" in exc_info.value.message
        client.post.assert_not_called()


# ===========================================================================
# MeteringTransactionManager — lookup / search internals
# ===========================================================================


class TestLookupTransactionsInternals:
    """Cover lookup_transactions and _search_transaction_pages."""

    @pytest.mark.asyncio
    async def test_extract_lookup_parameters_defaults(self):
        mgr = MeteringTransactionManager()
        params = mgr._extract_lookup_parameters({"transaction_ids": ["tx_1"]})
        assert params["transaction_ids"] == ["tx_1"]
        assert params["max_retries"] == 3
        assert params["page_size"] == _LOOKUP_DEFAULT_PAGE_SIZE

    @pytest.mark.asyncio
    async def test_build_configuration_object(self):
        mgr = MeteringTransactionManager()
        params = {
            "wait_seconds": 30,
            "max_retries": 3,
            "retry_interval": 15,
            "search_page_range": 10,
            "page_size": 1000,
            "early_termination": True,
            "adjustments": ["page_size 5000 is above the limit of 1000; used 1000"],
        }
        config = mgr._build_configuration_object(params)
        assert config["max_retries"] == 3
        assert config["page_size"] == 1000
        assert config["wait_seconds"] == 30
        assert config["adjustments"] == params["adjustments"]

    @pytest.mark.asyncio
    async def test_search_transaction_pages_finds_transaction(self):
        mgr = MeteringTransactionManager()
        client = _make_client()
        client.get = AsyncMock(
            return_value={
                "_embedded": {
                    "aICompletionMetricResourceList": [
                        {"transactionId": "tx_target", "model": "gpt-4"},
                        {"transactionId": "tx_other", "model": "claude-3"},
                    ]
                },
                "page": {"totalPages": 1},
            }
        )
        found, metadata = await mgr._search_transaction_pages(client, "tx_target", 1)
        assert found is not None
        assert found["transactionId"] == "tx_target"
        assert metadata["found"] is True

    @pytest.mark.asyncio
    async def test_search_transaction_pages_not_found(self):
        mgr = MeteringTransactionManager()
        client = _make_client()
        client.get = AsyncMock(
            return_value={
                "_embedded": {
                    "aICompletionMetricResourceList": [
                        {"transactionId": "tx_other", "model": "gpt-4"},
                    ]
                },
                "page": {"totalPages": 1},
            }
        )
        found, metadata = await mgr._search_transaction_pages(client, "tx_missing", 1)
        assert found is None
        assert metadata["found"] is False

    @pytest.mark.asyncio
    async def test_search_transaction_pages_empty_page_stops(self):
        mgr = MeteringTransactionManager()
        client = _make_client()
        client.get = AsyncMock(
            return_value={
                "_embedded": {"aICompletionMetricResourceList": []},
                "page": {"totalPages": 5},
            }
        )
        found, metadata = await mgr._search_transaction_pages(client, "tx_any", 3)
        assert found is None
        assert metadata["pages_searched"] == 0  # empty first page

    @pytest.mark.asyncio
    async def test_search_with_content_response_format(self):
        """Handles 'content' key response format (alternative API structure)."""
        mgr = MeteringTransactionManager()
        client = _make_client()
        client.get = AsyncMock(
            return_value={
                "content": [
                    {"transactionId": "tx_via_content", "model": "gpt-4"},
                ],
                "page": {"totalPages": 1},
            }
        )
        found, metadata = await mgr._search_transaction_pages(client, "tx_via_content", 1)
        assert found is not None
        assert found["transactionId"] == "tx_via_content"

    @pytest.mark.asyncio
    async def test_search_with_tuple_page_range(self):
        """Supports tuple page range (start, end)."""
        mgr = MeteringTransactionManager()
        client = _make_client()
        client.get = AsyncMock(
            return_value={
                "_embedded": {"aICompletionMetricResourceList": []},
                "page": {"totalPages": 10},
            }
        )
        found, metadata = await mgr._search_transaction_pages(client, "tx_any", (2, 4))
        assert found is None

    @pytest.mark.asyncio
    async def test_build_api_result_entry_found(self):
        mgr = MeteringTransactionManager()
        entry = mgr._build_api_result_entry(
            "tx_1", True, {"model": "gpt-4"}, {"pages_searched": 1, "transactions_examined": 100}, 3
        )
        assert entry["found"] is True
        assert entry["source"] == "api"

    @pytest.mark.asyncio
    async def test_build_api_result_entry_not_found(self):
        mgr = MeteringTransactionManager()
        entry = mgr._build_api_result_entry(
            "tx_missing", False, None, {"pages_searched": 5, "transactions_examined": 5000}, 3
        )
        assert entry["found"] is False
        assert "5,000" in entry["message"] or "5000" in entry["message"]

    @pytest.mark.asyncio
    async def test_process_session_results(self):
        mgr = MeteringTransactionManager()
        mgr.transaction_store.put(LOCAL_TENANT_SCOPE, "tx_session", {"payload": {"model": "gpt-4"}, "verified": False})
        results, remaining = await mgr._process_session_results(["tx_session", "tx_api"], LOCAL_TENANT_SCOPE)
        assert len(results) == 1
        assert results[0]["source"] == "session"
        assert remaining == ["tx_api"]


# ===========================================================================
# MeteringManagement — _format_transaction_summary
# ===========================================================================


class TestFormatTransactionSummary:
    """Cover the _format_transaction_summary helper."""

    def test_summary_without_timestamp(self):
        mgmt = MeteringManagement()
        data = {"model": "gpt-4", "provider": "OPENAI", "inputTokenCount": 1000, "outputTokenCount": 500}
        summary = mgmt._format_transaction_summary(data, include_timestamp=False)
        assert "gpt-4" in summary
        assert "OPENAI" in summary
        assert "Request Time" not in summary

    def test_summary_with_timestamp(self):
        mgmt = MeteringManagement()
        data = {
            "model": "claude-3",
            "provider": "ANTHROPIC",
            "inputTokenCount": 200,
            "outputTokenCount": 100,
            "requestTime": "2025-01-01T00:00:00Z",
        }
        summary = mgmt._format_transaction_summary(data, include_timestamp=True)
        assert "Request Time" in summary
        assert "claude-3" in summary


# ===========================================================================
# MeteringTransactionManager — async validation methods
# ===========================================================================


class TestAsyncValidation:
    """Cover _validate_transaction_inputs_async and related async validation."""

    @pytest.mark.asyncio
    async def test_validate_required_fields_missing_model(self):
        mgr = MeteringTransactionManager()
        errors = await mgr._validate_required_fields({"provider": "OPENAI"})
        assert any("model" in e.lower() for e in errors)

    @pytest.mark.asyncio
    async def test_validate_numeric_fields_negative_tokens(self):
        mgr = MeteringTransactionManager()
        errors = await mgr._validate_numeric_fields({**VALID_TX, "input_tokens": -1})
        assert len(errors) > 0

    @pytest.mark.asyncio
    async def test_validate_string_fields_empty_model(self):
        mgr = MeteringTransactionManager()
        errors = await mgr._validate_string_fields({**VALID_TX, "model": ""})
        assert len(errors) > 0

    @pytest.mark.asyncio
    async def test_validate_boolean_fields_invalid_streamed(self):
        mgr = MeteringTransactionManager()
        errors = await mgr._validate_boolean_fields({**VALID_TX, "is_streamed": "maybe"})
        assert len(errors) > 0

    @pytest.mark.asyncio
    async def test_validate_float_fields_invalid_quality_score(self):
        mgr = MeteringTransactionManager()
        errors = await mgr._validate_float_fields({**VALID_TX, "response_quality_score": "not_a_number"})
        assert len(errors) > 0

    @pytest.mark.asyncio
    async def test_validate_timestamp_fields_invalid(self):
        mgr = MeteringTransactionManager()
        errors = await mgr._validate_timestamp_fields({**VALID_TX, "request_time": "not-a-timestamp"})
        assert len(errors) > 0


# ===========================================================================
# MeteringTransactionManager — _sanitize_for_logging
# ===========================================================================


class TestSanitizeForLogging:
    """Cover _sanitize_for_logging method."""

    def test_sanitize_masks_nested_credential_value(self):
        mgr = MeteringTransactionManager()
        data = {
            "model": "gpt-4",
            "subscriber": {"id": "sub_1", "credential": {"value": "secret_key_123"}},
        }
        sanitized = mgr._sanitize_for_logging(data)
        assert sanitized["model"] == "gpt-4"
        # Credential value should be masked, not showing full secret
        cred_val = sanitized["subscriber"]["credential"]["value"]
        assert "secret_key_123" not in cred_val
        assert "***" in cred_val

    def test_sanitize_masks_top_level_sensitive_fields(self):
        mgr = MeteringTransactionManager()
        data = {
            "model": "gpt-4",
            "subscriberCredential": "my_secret_credential_value",
        }
        sanitized = mgr._sanitize_for_logging(data)
        assert "my_secret_credential_value" not in sanitized["subscriberCredential"]
        assert "***" in sanitized["subscriberCredential"]

    def test_sanitize_preserves_non_sensitive_fields(self):
        mgr = MeteringTransactionManager()
        data = {"model": "gpt-4", "provider": "OPENAI", "inputTokenCount": 1500}
        sanitized = mgr._sanitize_for_logging(data)
        assert sanitized == data


# ===========================================================================
# MeteringManagement — _normalize_return_data_parameter edge cases
# ===========================================================================


class TestNormalizeReturnDataEdgeCases:
    """Additional edge cases for _normalize_return_data_parameter."""

    def test_string_complete_maps_to_full(self):
        mgmt = MeteringManagement()
        assert mgmt._normalize_return_data_parameter({"return_transaction_data": "complete"}) == "full"

    def test_string_all_maps_to_full(self):
        mgmt = MeteringManagement()
        assert mgmt._normalize_return_data_parameter({"return_transaction_data": "all"}) == "full"

    def test_string_basic_maps_to_summary(self):
        mgmt = MeteringManagement()
        assert mgmt._normalize_return_data_parameter({"return_transaction_data": "basic"}) == "summary"

    def test_string_none_maps_to_no(self):
        mgmt = MeteringManagement()
        assert mgmt._normalize_return_data_parameter({"return_transaction_data": "none"}) == "no"

    def test_string_false_maps_to_no(self):
        mgmt = MeteringManagement()
        assert mgmt._normalize_return_data_parameter({"return_transaction_data": "false"}) == "no"

    def test_integer_maps_to_no(self):
        mgmt = MeteringManagement()
        assert mgmt._normalize_return_data_parameter({"return_transaction_data": 42}) == "no"


# ===========================================================================
# _build_integration_capabilities_content — regression for BACK-949
# ===========================================================================


class TestBuildIntegrationCapabilitiesContent:
    """Regression tests ensuring the integration guide content uses the correct
    endpoint, auth headers, and camelCase field names (BACK-949)."""

    @pytest_asyncio.fixture
    async def integration_content(self):
        return await MeteringManagement()._build_integration_capabilities_content(None)

    @pytest.mark.asyncio
    async def test_build_integration_capabilities_content_uses_correct_endpoint(self, integration_content):
        """The integration guide must reference the real metering endpoint."""
        # Correct endpoint must be present
        assert "/meter/v2/ai/completions" in integration_content, (
            "Integration guide should use /meter/v2/ai/completions"
        )

        # Legacy non-existent endpoint must NOT appear
        assert "/v1/ai-transactions" not in integration_content, (
            "Integration guide must not reference the non-existent /v1/ai-transactions endpoint"
        )

    @pytest.mark.asyncio
    async def test_build_integration_capabilities_content_includes_api_key_header(self, integration_content):
        """x-api-key header must appear in the guide (api.revenium.ai auth scheme)."""
        assert "x-api-key" in integration_content, "Integration guide should document x-api-key header"

    @pytest.mark.asyncio
    async def test_build_integration_capabilities_content_uses_camel_case_fields(self, integration_content):
        """Field names in the code examples must use camelCase, not snake_case."""
        assert "inputTokenCount" in integration_content, (
            "Integration guide should use camelCase field 'inputTokenCount'"
        )
        assert "outputTokenCount" in integration_content, (
            "Integration guide should use camelCase field 'outputTokenCount'"
        )
        assert "requestDuration" in integration_content, (
            "Integration guide should use camelCase field 'requestDuration'"
        )

    @pytest.mark.asyncio
    async def test_python_example_runs_outside_the_server_package(self, integration_content):
        """The pasted Python example must not import from the server's own package."""
        marker = "### **Python Integration Example**\n```python\n"
        block = integration_content.split(marker, 1)[1].split("```", 1)[0]
        tree = ast.parse(block)
        relative = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.level > 0
        ]
        assert not relative, "Python example uses a relative (server-internal) import"
        assert "DEFAULT_BASE_URL" not in block
        from src.revenium_mcp_server.endpoint_registry import configured_api_base_url

        assert f"os.getenv(\"REVENIUM_BASE_URL\", '{configured_api_base_url()}')" in block


# ===========================================================================
# Completion provenance — review follow-ups (BACK-2758)
# ===========================================================================


class TestEffortPatternFullMatch:
    """`^...$` + re.match is not a full-string gate.

    Two traps compound: re.match only anchors the start, and Python's `$`
    also matches immediately before a single trailing newline. "high\\n"
    therefore satisfied the old gate, sailed past the tool boundary and got
    a 400 back from the metering API.
    """

    @staticmethod
    async def _validate(args):
        mgmt, _ = _make_mgmt_with_client()
        with patch(
            "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
        ) as rc:
            rc.clear_request_cache = MagicMock()
            rc.get_cached_response = AsyncMock(return_value=None)
            rc.set_cached_response = AsyncMock()
            result = await mgmt.handle_action("validate", args)
        return result[0].text

    @pytest.mark.parametrize("effort", ["high\n", "high\nx", "\nhigh", "high\r\n"])
    def test_effort_format_errors_rejects_embedded_newlines(self, effort):
        from src.revenium_mcp_server.tools_decomposed.metering_management import (
            _effort_format_errors,
        )

        assert _effort_format_errors({"effort": effort}) != []

    @pytest.mark.parametrize("effort", ["high\n", "high\nx"])
    @pytest.mark.asyncio
    async def test_submit_rejects_effort_with_trailing_newline(self, effort):
        mgmt, client = _make_mgmt_with_client()
        with patch(
            "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
        ) as rc:
            rc.clear_request_cache = MagicMock()
            rc.get_cached_response = AsyncMock(return_value=None)
            rc.set_cached_response = AsyncMock()
            with pytest.raises(Exception) as exc_info:
                await mgmt.handle_action(
                    "submit_ai_transaction", {**VALID_TX, "effort": effort}
                )
        assert "effort" in str(exc_info.value)
        client.post.assert_not_called()

    @pytest.mark.parametrize("effort", ["high\n", "high\nx"])
    @pytest.mark.asyncio
    async def test_validate_rejects_effort_with_trailing_newline(self, effort):
        text = await self._validate({**VALID_TX, "effort": effort})
        assert "Validation Failed" in text
        assert "effort" in text

    @pytest.mark.parametrize("effort", ["high\n", "high\nx"])
    @pytest.mark.usefixtures("bypass_response_cache")
    @pytest.mark.asyncio
    async def test_live_validator_rejects_effort_with_trailing_newline(self, effort):
        mgmt, _ = _make_mgmt_with_client()
        result = await mgmt.transaction_manager._validate_transaction_inputs_async(
            {**VALID_TX, "effort": effort}
        )
        assert result["valid"] is False


@pytest.mark.usefixtures("bypass_response_cache")
class TestOptionalStringViolationLogsAreValueFree:
    """Over-long and injection-character refusals echo the value in neither message nor log.

    subscriber_email_source caps at 20 characters and wants a source label
    ('jwt', 'git'), so the normal misuse is passing the actual address: the
    field name, the reason and the length are enough to act on, and the
    value would put a subscriber's email in the logs.
    """

    @staticmethod
    async def _refusal_and_logs(arguments):
        from loguru import logger

        logged = []
        sink_id = logger.add(lambda msg: logged.append(msg.record["message"]), level=0)
        try:
            mgmt, _ = _make_mgmt_with_client()
            with pytest.raises(ToolError) as exc_info:
                await mgmt.handle_action("submit_ai_transaction", arguments)
        finally:
            logger.remove(sink_id)
        assert logged
        return str(exc_info.value), "\n".join(logged)

    @pytest.mark.asyncio
    async def test_overlong_subscriber_email_source_log_omits_the_value(self):
        email = "someone.private@example.com"
        assert len(email) > 20
        message, logged = await self._refusal_and_logs(
            {**VALID_TX, "subscriber_email_source": email}
        )

        for text in (message, logged):
            assert email not in text
            assert "someone.private" not in text
            assert "example.com" not in text
        # Still actionable without the value.
        assert "subscriber_email_source" in message
        assert "20" in message
        assert str(len(email)) in message

    @pytest.mark.asyncio
    async def test_injection_character_log_omits_the_value(self):
        value = "<script>alert('pii@example.com')</script>"
        message, logged = await self._refusal_and_logs({**VALID_TX, "agent": value})

        for text in (message, logged):
            assert "pii@example.com" not in text
            assert "<script>" not in text
        assert "agent" in message


class _DictResponseCache:
    """In-memory response cache that serialises keys the way the real one does."""

    def __init__(self):
        self.entries = {}
        self.hits = 0

    @staticmethod
    def _key(cache_type, key_data):
        return cache_type, json.dumps(key_data, sort_keys=True, default=str)

    async def get_cached_response(self, cache_type, key_data, ctx=None):
        cached = self.entries.get(self._key(cache_type, key_data))
        self.hits += cached is not None
        return cached

    async def set_cached_response(self, cache_type, key_data, value, ttl_seconds=None, ctx=None):
        self.entries[self._key(cache_type, key_data)] = value


class TestValidationCacheKeyCoversValidatedFields:
    """The live validator's verdicts are cached. A key that missed a validated
    field would hand one payload's 'valid' to a variant that must be refused."""

    @pytest.mark.asyncio
    async def test_same_manager_evaluates_provenance_variants_independently(self):
        mgmt, _ = _make_mgmt_with_client()
        cache = _DictResponseCache()

        async def verdict(**extra):
            result = await mgmt.transaction_manager._validate_transaction_inputs_async(
                {**VALID_TX, **extra}
            )
            return result["valid"]

        with patch(
            "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache", cache
        ):
            assert await verdict() is True
            assert cache.hits == 0

            assert await verdict(effort="very high") is False
            assert await verdict(effort="e" * 17) is False
            assert await verdict(effort="high\n") is False
            assert await verdict(model_host="h" * 51) is False
            assert await verdict(subscriber_email_source="s" * 21) is False
            assert await verdict(prompt_length=-1) is False
            assert await verdict(entrypoint="bad value") is False
            assert await verdict(effort="high", model_host="bedrock") is True
            assert cache.hits == 0

            assert await verdict() is True
            assert cache.hits == 1


class TestEmailAddressRejectedAsProvenance(TestSubmitCompletionProvenanceFields):
    """PR #326 round 2 (Greptile P1/security): a SHORT address fits the 20-char
    cap, so the cap cannot catch it — the '@' gate must, on every path, with
    the value withheld from the error (it IS the PII)."""

    @pytest.mark.asyncio
    async def test_submit_rejects_short_email_address_value_withheld(self):
        from src.revenium_mcp_server.common.error_handling import ToolError

        mgmt, client = _make_mgmt_with_client()
        with pytest.raises(ToolError) as excinfo:
            await self._submit(
                mgmt, {**VALID_TX, "subscriber_email_source": "a@b.co"}
            )
        err = excinfo.value
        text = str(getattr(err, "message", "")) + " ".join(getattr(err, "suggestions", None) or [])
        assert "a@b.co" not in text
        assert "never the address" in text
        client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_shared_validator_rejects_email_and_withholds_value(self):
        from src.revenium_mcp_server.tools_decomposed.metering_management import (
            _email_source_shape_errors,
        )
        errors = _email_source_shape_errors({"subscriber_email_source": "user@example.com"})
        assert len(errors) == 1
        assert "user@example.com" not in errors[0]
        assert "email address" in errors[0]

    @pytest.mark.asyncio
    async def test_source_labels_still_accepted_by_the_shared_validator(self):
        from src.revenium_mcp_server.tools_decomposed.metering_management import (
            _email_source_shape_errors,
        )
        for label in ("git", "env", "cli-flag", "custom-env"):
            assert _email_source_shape_errors({"subscriber_email_source": label}) == []


# ===========================================================================
# BACK-3087 (PR #375 review): a transaction found in the SESSION store renders
# its fields, cache tokens included.
#
# The session store keeps a bookkeeping wrapper (payload / timestamp /
# verified / submitted), not the record, and the renderers were handed the
# wrapper. Every field lookup missed, so the just-submitted verification path
# printed "Found" with nothing under it.
# ===========================================================================


class TestSessionStoredTransactionRendersItsFields:
    """A session hit renders the submitted payload, not the empty wrapper."""

    def _store(self, mgmt):
        from datetime import datetime, timezone

        mgmt.transaction_manager.transaction_store.put(LOCAL_TENANT_SCOPE, "tx_sess_cache", {
            "payload": {
                "transactionId": "tx_sess_cache",
                "model": "claude-sonnet-4",
                "provider": "ANTHROPIC",
                "inputTokenCount": 12,
                "outputTokenCount": 8,
                "requestDuration": 120,
                # Submitted as cache_creation_tokens / cache_read_tokens; the
                # payload carries the API's own request-body spellings, which
                # for these two are the response spellings as well.
                "cacheCreationTokenCount": 1300,
                "cacheReadTokenCount": 900,
            },
            "timestamp": datetime(2026, 9, 9, 12, 0, 0, tzinfo=timezone.utc),
            "verified": False,
            "submitted": True,
        })

    @pytest.mark.asyncio
    async def test_full_detail_shows_the_cache_section(self):
        mgmt, _ = _make_mgmt_with_client()
        self._store(mgmt)

        result = await mgmt.handle_action(
            "lookup_transactions",
            {
                "transaction_ids": ["tx_sess_cache"],
                "return_transaction_data": "full",
            },
        )
        text = result[0].text

        assert "(source: session)" in text
        assert "Cache Tokens" in text
        assert "**Cache Read Tokens**: 900" in text
        assert "**Cache Creation Tokens (total)**: 1300" in text
        # The platform derives the TTL split, so a just-submitted record has
        # none of it yet - and that must read unavailable, not 0.
        assert "**Cache Creation Tokens (5m TTL)**: unavailable" in text
        assert "**Cache TTL Split Source**: unavailable" in text

    @pytest.mark.asyncio
    async def test_summary_shows_the_submitted_core_fields(self):
        """The same wrapper hid model, provider and token counts too."""
        mgmt, _ = _make_mgmt_with_client()
        self._store(mgmt)

        result = await mgmt.handle_action(
            "lookup_transactions",
            {
                "transaction_ids": ["tx_sess_cache"],
                "return_transaction_data": "summary",
            },
        )
        text = result[0].text

        assert "claude-sonnet-4" in text
        assert "ANTHROPIC" in text
        # Summary stays summary: no cache section at this detail level.
        assert "Cache Tokens" not in text

    def test_unwrap_leaves_an_api_record_untouched(self):
        """An API record has no `submitted` marker and must pass through."""
        mgmt = MeteringManagement()
        api_record = {"model": "gpt-4", "cacheReadTokenCount": 5}
        assert mgmt._unwrap_session_transaction(api_record) is api_record

    def test_unwrap_ignores_a_non_dict_payload(self):
        mgmt = MeteringManagement()
        odd = {"submitted": True, "payload": "not-a-dict"}
        assert mgmt._unwrap_session_transaction(odd) is odd


class TestJavascriptGuideNamesThePackage:
    """The JavaScript guide has to name the package it tells the reader to install."""

    @pytest.mark.asyncio
    async def test_guide_names_the_npm_package_it_refers_to(self):
        text = (await MeteringManagement()._get_javascript_integration_guide("general"))[0].text
        assert "npm install @revenium/middleware" in text
        assert "npm packages above" not in text
        assert "Node.js Packages" not in text
        assert "REVENIUM_METERING_API_KEY" in text
        assert "REVENIUM_API_KEY=" not in text


class TestBlankProvenanceFieldRefusedOnEveryPath:
    """BACK-4968: a blank model_host or subscriber_email_source is refused
    before sending, by the validator that submit, validate and a dry run share;
    the metering API answers a blank with 400."""

    BLANK_FIELDS = ["model_host", "subscriber_email_source"]
    BLANK_VALUES = ["", "   "]

    @pytest.mark.parametrize("blank", BLANK_VALUES)
    @pytest.mark.parametrize("field", BLANK_FIELDS)
    @pytest.mark.asyncio
    async def test_pipeline_refuses_blank_field_before_sending(self, field, blank):
        mgmt, client = _make_mgmt_with_client()
        with patch(
            "src.revenium_mcp_server.tools_decomposed.metering_management.response_cache"
        ) as rc:
            rc.clear_request_cache = MagicMock()
            rc.get_cached_response = AsyncMock(return_value=None)
            rc.set_cached_response = AsyncMock()
            with pytest.raises(ToolError) as exc_info:
                await mgmt.handle_action("submit_ai_transaction", {**VALID_TX, field: blank})
        assert f"• {field}: Cannot be empty" in str(exc_info.value.message)
        client.post.assert_not_called()


class TestEffortRefusalOnlyForEffort:
    """BACK-4968: the effort refusal fires for an effort problem only, in the
    live validator's words."""

    _submit = TestSubmitCompletionProvenanceFields._submit

    @pytest.mark.asyncio
    async def test_malformed_effort_is_refused_with_the_live_text(self):
        mgmt, client = _make_mgmt_with_client()
        with pytest.raises(ToolError) as exc_info:
            await self._submit(mgmt, {**VALID_TX, "effort": "very high"})
        assert (
            "effort: Invalid format 'very high', must match ^[A-Za-z0-9_-]+$"
            in exc_info.value.message
        )
        client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_email_source_finding_is_never_reported_as_an_effort_refusal(self):
        mgmt, client = _make_mgmt_with_client()
        with pytest.raises(ToolError) as exc_info:
            await self._submit(
                mgmt, {**VALID_TX, "effort": "high", "subscriber_email_source": "a@b.co"}
            )
        assert "• subscriber_email_source: looks like an email address" in exc_info.value.message
        assert "• effort:" not in exc_info.value.message
        client.post.assert_not_called()


@pytest.mark.usefixtures("bypass_response_cache")
class TestSubmitRefusalComesFromTheLiveValidator:
    """Each capped or shaped field is refused before sending, in the live validator's words."""

    @pytest.mark.parametrize(
        "args, bullet",
        [
            ({"ticket_id": "T" * 257}, "• ticket_id: Too long (max 256 characters), got 257"),
            (
                {"skill_invocation_trigger": "t" * 33},
                "• skill_invocation_trigger: Too long (max 32 characters), got 33",
            ),
            ({"skill_name": "s" * 257}, "• skill_name: Too long (max 256 characters), got 257"),
            (
                {"skill_plugin_name": "s" * 257},
                "• skill_plugin_name: Too long (max 256 characters), got 257",
            ),
            (
                {"skill_marketplace_name": "s" * 257},
                "• skill_marketplace_name: Too long (max 256 characters), got 257",
            ),
            (
                {"skill_source": "Plugin"},
                "• skill_source: Invalid value 'Plugin', must be one of: bundled, projectSettings, userSettings, plugin",
            ),
            (
                {"skill_kind": "WORKFLOW"},
                "• skill_kind: Invalid value 'WORKFLOW', must be one of: workflow",
            ),
            (
                {"subscriber_email_source": "a@b.co"},
                "• subscriber_email_source: looks like an email address (contains '@'); "
                "this field records how the email was resolved — use a source label "
                "like 'git', 'env' or 'cli-flag', never the address itself",
            ),
            ({"effort": "e" * 17}, "• effort: Too long (max 16 characters), got 17"),
            ({"model_host": "h" * 51}, "• model_host: Too long (max 50 characters), got 51"),
            (
                {"subscriber_email_source": "s" * 21},
                "• subscriber_email_source: Too long (max 20 characters), got 21",
            ),
            ({"entrypoint": "e" * 65}, "• entrypoint: Too long (max 64 characters), got 65"),
            (
                {"effort": "very high"},
                "• effort: Invalid format 'very high', must match ^[A-Za-z0-9_-]+$ "
                "(letters, digits, underscore and hyphen only)",
            ),
            (
                {"entrypoint": "has space"},
                "• entrypoint: Invalid format 'has space', must match ^[A-Za-z0-9._-]+$ "
                "(letters, digits, dot, underscore and hyphen only)",
            ),
            ({"entrypoint": ""}, "• entrypoint: Cannot be empty"),
            (
                {"prompt_id": "bad value"},
                "• prompt_id: Invalid format 'bad value', must match ^[A-Za-z0-9_-]+$",
            ),
            (
                {"query_source": "main thread"},
                "• query_source: Invalid format 'main thread', must match ^[A-Za-z0-9._:-]+$",
            ),
            ({"speed": "s" * 17}, "• speed: Too long (max 16 characters), got 17"),
            ({"subagent_type": 7}, "• subagent_type: Expected string, got int"),
            (
                {"prompt_length": -1},
                "• prompt_length: Must be between 0 and 2147483647, got -1",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_refused_before_sending_with_the_live_message(self, args, bullet):
        mgmt, client = _make_mgmt_with_client()
        with pytest.raises(ToolError) as exc_info:
            await mgmt.handle_action("submit_ai_transaction", {**VALID_TX, **args})
        assert "Transaction validation failed" in exc_info.value.message
        assert bullet in exc_info.value.message.splitlines()
        client.post.assert_not_called()


@pytest.mark.usefixtures("bypass_response_cache")
class TestBadSubscriberIsRefusedOnEveryPath:
    """BACK-8135: bad subscriber details are refused, naming the field, before
    anything is sent; a valid subscriber is sent exactly as given."""

    @pytest.mark.parametrize("path", ["submit", "dry_run", "validate"])
    @pytest.mark.parametrize(
        "subscriber, bullets",
        [
            ("bad", ["• subscriber: Expected an object, got str"]),
            ("", ["• subscriber: Expected an object, got str"]),
            ([], ["• subscriber: Expected an object, got list"]),
            ({"id": ""}, ["• subscriber.id: Cannot be empty"]),
            ({"id": "   "}, ["• subscriber.id: Cannot be empty"]),
            ({"id": "i" * 256}, ["• subscriber.id: Too long (max 255 characters)"]),
            ({"id": 5}, ["• subscriber.id: Expected text, got int"]),
            ({"id": "u1", "email": ""}, ["• subscriber.email: Cannot be empty"]),
            ({"email": "e" * 256}, ["• subscriber.email: Too long (max 255 characters)"]),
            ({"email": "e" * 501}, ["• subscriber.email: Too long (max 255 characters)"]),
            ({"email": 5}, ["• subscriber.email: Expected text, got int"]),
            (
                {"credential": "not-a-real-credential"},
                ["• subscriber.credential: Expected an object with name and value, got str"],
            ),
            (
                {"credential": 5},
                ["• subscriber.credential: Expected an object with name and value, got int"],
            ),
            (
                {"id": "u1", "credential": ""},
                ["• subscriber.credential: Expected an object with name and value, got str"],
            ),
            (
                {"credential": []},
                ["• subscriber.credential: Expected an object with name and value, got list"],
            ),
            ({"credential": {"name": " "}}, ["• subscriber.credential.name: Cannot be empty"]),
            (
                {"credential": {"name": "n" * 256}},
                ["• subscriber.credential.name: Too long (max 255 characters)"],
            ),
            (
                {"credential": {"name": 5}},
                ["• subscriber.credential.name: Expected text, got int"],
            ),
            (
                {"credential": {"value": 5}},
                ["• subscriber.credential.value: Expected text, got int"],
            ),
            (
                {"id": " ", "email": 5},
                [
                    "• subscriber.id: Cannot be empty",
                    "• subscriber.email: Expected text, got int",
                ],
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_refused_before_sending_naming_the_field(self, path, subscriber, bullets):
        mgmt, client = _make_mgmt_with_client()
        arguments = {**VALID_TX, "subscriber": subscriber}
        if path == "validate":
            result = await mgmt.handle_action("validate", arguments)
            message = result[0].text
        else:
            if path == "dry_run":
                arguments["dry_run"] = True
            with pytest.raises(ToolError) as exc_info:
                await mgmt.handle_action("submit_ai_transaction", arguments)
            message = exc_info.value.message
        for bullet in bullets:
            assert bullet in message.splitlines()
        client.post.assert_not_called()

    @pytest.mark.parametrize(
        "subscriber, sent",
        [
            (
                {"id": "u1", "email": "a@b.co", "credential": {"name": "k", "value": "v"}},
                {"id": "u1", "email": "a@b.co", "credential": {"name": "k", "value": "v"}},
            ),
            ({"id": "i" * 255}, {"id": "i" * 255}),
            ({"id": "é" * 255}, {"id": "é" * 255}),
            ({"id": " u1 "}, {"id": " u1 "}),
            ({"email": "o'brien@b.co"}, {"email": "o'brien@b.co"}),
            ({"credential": {"name": "k"}}, {"credential": {"name": "k"}}),
            ({"credential": {"value": ""}}, {"credential": {"value": ""}}),
            ({"credential": {"value": "v" * 501}}, {"credential": {"value": "v" * 501}}),
            ({"id": None, "email": "a@b.co"}, {"email": "a@b.co"}),
            ({"id": "u1", "other": "x"}, {"id": "u1"}),
            ({}, None),
            ({"credential": {}}, None),
        ],
    )
    @pytest.mark.asyncio
    async def test_accepted_subscriber_is_sent_unchanged(self, subscriber, sent):
        mgmt, client = _make_mgmt_with_client()
        await mgmt.handle_action("submit_ai_transaction", {**VALID_TX, "subscriber": subscriber})
        client.post.assert_called_once()
        assert client.post.call_args.kwargs["data"].get("subscriber") == sent

    @pytest.mark.parametrize(
        "credential, secret",
        [
            ("not-a-real-credential", "not-a-real-credential"),
            ({"name": "k", "value": 918273645}, "918273645"),
        ],
    )
    @pytest.mark.asyncio
    async def test_refusal_never_shows_the_credential(self, credential, secret):
        message, logged = await TestOptionalStringViolationLogsAreValueFree._refusal_and_logs(
            {**VALID_TX, "subscriber": {"credential": credential}}
        )
        assert "subscriber.credential" in message
        for text in (message, logged):
            assert secret not in text


@pytest.mark.usefixtures("bypass_response_cache")
class TestSubscriberThatNamesNobodyIsWarnedAbout:
    """Accepted usage whose subscriber object leaves nothing to send gets a warning on submit, dry run and validate."""

    EMPTY = (
        "\n\n**Warning**: this usage names no subscriber. The `subscriber` details are empty. "
        "Accepted fields: `id`, `email`, and `credential` with `name` and `value`."
    )
    UNKNOWN = (
        "\n\n**Warning**: this usage names no subscriber. "
        "These `subscriber` fields are not known and are ignored: {names}. "
        "Accepted fields: `id`, `email`, and `credential` with `name` and `value`."
    )
    SUCCESS_HEADING = {
        "submit": "**Transaction Submitted Successfully**",
        "dry_run": "**Validation Successful**",
        "validate": "**Validation Successful**",
    }

    @staticmethod
    async def _answer(mgmt, path, extra):
        arguments = {**VALID_TX, **extra}
        if path == "validate":
            result = await mgmt.handle_action("validate", arguments)
        else:
            if path == "dry_run":
                arguments["dry_run"] = True
            result = await mgmt.handle_action("submit_ai_transaction", arguments)
        return result[0].text

    @pytest.mark.parametrize("path", ["submit", "dry_run", "validate"])
    @pytest.mark.parametrize(
        "subscriber, warning",
        [
            ({}, EMPTY),
            ({"credential": {}}, EMPTY),
            ({"id": None}, EMPTY),
            ({"user_id": "u1"}, UNKNOWN.format(names="`user_id`")),
            ({"user_id": "u1", "credential": {}}, UNKNOWN.format(names="`user_id`")),
            ({"credential": {"foo": "x"}}, UNKNOWN.format(names="`credential.foo`")),
        ],
    )
    @pytest.mark.asyncio
    async def test_warned_and_still_accepted(self, path, subscriber, warning):
        mgmt, client = _make_mgmt_with_client()
        text = await self._answer(mgmt, path, {"subscriber": subscriber})
        assert warning in text
        assert self.SUCCESS_HEADING[path] in text
        if path == "submit":
            client.post.assert_called_once()
            assert "subscriber" not in client.post.call_args.kwargs["data"]
        else:
            client.post.assert_not_called()

    @pytest.mark.parametrize("path", ["submit", "dry_run", "validate"])
    @pytest.mark.parametrize(
        "extra",
        [
            {"subscriber": {"id": "u1"}},
            {"subscriber": {"email": "a@b.co"}},
            {"subscriber": {"credential": {"name": "k"}}},
            {"subscriber": {"credential": {"value": "v"}}},
            {"subscriber": {"id": "u1", "credential": {}}},
            {"subscriber": {"id": "u1", "foo": "x"}},
            {"subscriber": None},
            {},
        ],
    )
    @pytest.mark.asyncio
    async def test_no_warning_when_somebody_is_named_or_nothing_was_given(self, path, extra):
        mgmt, _ = _make_mgmt_with_client()
        text = await self._answer(mgmt, path, extra)
        assert self.SUCCESS_HEADING[path] in text
        assert "names no subscriber" not in text

    @pytest.mark.parametrize(
        "names, shown",
        [
            (["f" * 60], "`" + "f" * 60 + "`"),
            (["f" * 61], "`" + "f" * 57 + "...`"),
            (["f1", "f2", "f3", "f4", "f5"], "`f1`, `f2`, `f3`, `f4`, `f5`"),
            (
                ["f1", "f2", "f3", "f4", "f5", "f6", "f7"],
                "`f1`, `f2`, `f3`, `f4`, `f5` and 2 more",
            ),
            (["a\nb"], "`a?b`"),
            (["`x`"], "`?x?`"),
            (["Tool execution failed"], "`Tool?execution?failed`"),
            ([""], "`?`"),
            ([5], "`5`"),
        ],
    )
    @pytest.mark.asyncio
    async def test_warning_shows_field_names_as_inert_text(self, names, shown):
        mgmt, _ = _make_mgmt_with_client()
        subscriber = dict.fromkeys(names, "secret-value")
        text = await self._answer(mgmt, "validate", {"subscriber": subscriber})
        assert self.UNKNOWN.format(names=shown) in text
        assert "secret-value" not in text

    @pytest.mark.parametrize("path", ["dry_run", "validate"])
    @pytest.mark.asyncio
    async def test_warning_is_added_to_an_incomplete_verdict(self, path):
        mgmt, _ = _make_mgmt_with_client()
        model_warning = "\n\n**Warning**: `gpt-4` is not in the AI model catalog."
        with patch.object(mgmt, "_catalog_advisory", AsyncMock(return_value=model_warning)):
            text = await self._answer(mgmt, path, {"subscriber": {"user_id": "u1"}})
        assert "**Validation Incomplete**" in text
        assert model_warning + self.UNKNOWN.format(names="`user_id`") in text
