"""BACK-6964: a write naming a field the resource does not have is refused before any request.

The platform ignores a body key it does not know and answers the write with
success, so a misspelled or snake_case field reached the caller as a change
that was never kept. manage_customers, manage_agents and manage_cost_controls
now refuse such a key on create and update, naming it and, for another casing
of a real field, the spelling the platform takes.
"""

import ast
import dataclasses
import enum
import inspect
import json
import re
import textwrap
import traceback
import typing
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.revenium_mcp_server import schema_discovery as schema_discovery_module
from src.revenium_mcp_server.capability_manager import discovery as capability_discovery_module
from src.revenium_mcp_server.capability_manager.discovery import CapabilityDiscovery
from src.revenium_mcp_server.common.customer_fields import (
    CUSTOMER_BUSINESS_RULES,
    CUSTOMER_OPTIONAL_FIELDS,
    CUSTOMER_REQUIRED_FIELD_CONDITIONS,
    CUSTOMER_REQUIRED_FIELDS,
    CUSTOMER_TYPES,
    DEFAULT_ORGANIZATION_CURRENCY,
    DEFAULT_ROLE,
    ORGANIZATION_TYPES,
    SUBSCRIBER_ROLES,
    USER_ROLE_NOTE,
    USER_ROLES,
    customer_create_schema,
)
from src.revenium_mcp_server.common.error_handling import ErrorCodes, ToolError
from src.revenium_mcp_server.common.resource_fields import UNKNOWN_FIELDS_NOTE, ResourceFields
from src.revenium_mcp_server.schema_discovery import CustomerSchemaDiscovery
from src.revenium_mcp_server.tools_decomposed import (
    agent_management,
    cost_controls_management,
    customer_management,
)
from src.revenium_mcp_server.tools_decomposed.agent_management import (
    AGENT_FIELDS,
    AgentManagement,
    AgentManager,
)
from src.revenium_mcp_server.tools_decomposed.cost_controls_management import (
    COST_CONTROL_FIELDS,
    HISTORY_FIELDS_NOTE,
    CostControlsManagement,
    CostControlsManager,
)
from src.revenium_mcp_server.tools_decomposed.customer_management import (
    CUSTOMER_DATA_ARGUMENTS,
    CUSTOMER_FIELDS,
    CUSTOMER_ID_ARGUMENTS,
    CustomerManagement,
    auto_generated_customer_data,
    refuse_unknown_customer_fields,
)

from tests.unit.platform_record_keys import PLATFORM_RECORD_KEYS

#: A snake_case spelling per customer type, with the field the platform takes.
CUSTOMER_CASING_VARIANTS = {
    "users": ("first_name", "firstName"),
    "subscribers": ("last_name", "lastName"),
    "organizations": ("billing_email", "billingEmail"),
    "teams": ("postal_code", "postalCode"),
}

#: Fields each customer type documents and must keep taking.
CUSTOMER_KNOWN_FIELDS = {
    "users": {"firstName": "Ada", "canAuthorReports": True, "roles": ["ROLE_API_CONSUMER"]},
    "subscribers": {"firstName": "Ada", "organizationIds": ["o1"], "roles": ["ROLE_API_CONSUMER"]},
    "organizations": {"billingEmail": "b@acme.example", "postalCode": "10001", "metadata": "a=b"},
    "teams": {"name": "Platform", "metadata": "a=b"},
}

#: What a create of each customer type needs, so the unknown field is the only fault.
CUSTOMER_CREATE_BASE = {
    "users": {"email": "ada.lovelace@acme.example"},
    "subscribers": {"email": "ada@acme.example", "organizationIds": ["o1"]},
    "organizations": {"name": "Acme"},
    "teams": {"name": "Platform"},
}



def _customer_client():
    client = MagicMock()
    client.team_id = "team_1"
    client.auth_config = MagicMock(tenant_id="tenant_1", team_id="team_1")
    for noun in ("user", "subscriber", "organization", "team"):
        stored = {"id": "r1", "name": "Old", "email": "old@acme.example"}
        setattr(client, f"get_{noun}_by_id", AsyncMock(return_value=stored))
        setattr(client, f"update_{noun}", AsyncMock(return_value={"id": "r1"}))
        setattr(client, f"create_{noun}", AsyncMock(return_value={"id": "r1"}))
    return client


def _customer_arguments(resource_type, data, **extra):
    """The arguments the registry hands the tool: resource_data copied to the per-type name."""
    return {
        "resource_type": resource_type,
        "resource_data": dict(data),
        CUSTOMER_DATA_ARGUMENTS[resource_type]: dict(data),
        CUSTOMER_ID_ARGUMENTS[resource_type]: "r1",
        **extra,
    }


async def _customer_refusal(action, resource_type, data, *, dry_run=False):
    tool = CustomerManagement()
    client = _customer_client()
    if action != "update":
        data = {**CUSTOMER_CREATE_BASE[resource_type], **data}
    arguments = _customer_arguments(resource_type, data, dry_run=dry_run)
    with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
        with pytest.raises(ToolError) as refusal:
            await tool.handle_action(action, arguments)
    return refusal.value, client


def _nothing_reached_the_platform(client):
    for noun in ("user", "subscriber", "organization", "team"):
        for verb in ("get", "update", "create"):
            name = f"{verb}_{noun}_by_id" if verb == "get" else f"{verb}_{noun}"
            getattr(client, name).assert_not_awaited()


class TestCustomerWritesRefuseFieldsTheResourceDoesNotHave:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    @pytest.mark.parametrize("action", ["update", "create"])
    async def test_a_snake_case_spelling_is_refused_naming_the_camel_case_field(
        self, resource_type, action
    ):
        snake, camel = CUSTOMER_CASING_VARIANTS[resource_type]
        refusal, client = await _customer_refusal(action, resource_type, {snake: "x"})

        assert f"'{snake}'" in refusal.message
        assert f"Did you mean: {camel}?" in refusal.message
        assert "Nothing was sent or changed." in refusal.message
        assert refusal.error_code == ErrorCodes.INVALID_PARAMETER
        assert refusal.field == snake
        _nothing_reached_the_platform(client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    async def test_a_field_no_customer_type_has_is_refused_on_update(self, resource_type):
        refusal, client = await _customer_refusal(
            "update", resource_type, {"notARealField": "x"}
        )

        assert "'notARealField'" in refusal.message
        assert "Did you mean" not in refusal.message
        _nothing_reached_the_platform(client)

    @pytest.mark.asyncio
    async def test_the_organization_case_from_the_audit_names_both_fields(self):
        refusal, client = await _customer_refusal(
            "update",
            "organizations",
            {"billing_email": "snake@example.com", "postal_code": "10001"},
        )

        assert "Did you mean: billingEmail?" in refusal.message
        assert "Did you mean: postalCode?" in refusal.message
        assert "is not a field of an organization" in refusal.message
        _nothing_reached_the_platform(client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    @pytest.mark.parametrize("action", ["update", "create"])
    async def test_dry_run_refuses_what_the_live_write_refuses(self, resource_type, action):
        snake, _ = CUSTOMER_CASING_VARIANTS[resource_type]
        live, _ = await _customer_refusal(action, resource_type, {snake: "x"})
        preview, client = await _customer_refusal(
            action, resource_type, {snake: "x"}, dry_run=True
        )

        assert preview.message == live.message
        assert preview.field == live.field
        _nothing_reached_the_platform(client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    async def test_validate_refuses_what_create_refuses(self, resource_type):
        snake, _ = CUSTOMER_CASING_VARIANTS[resource_type]
        created, _ = await _customer_refusal("create", resource_type, {snake: "x"})
        validated, _ = await _customer_refusal("validate", resource_type, {snake: "x"})

        assert validated.message == created.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    async def test_documented_fields_still_reach_the_update(self, resource_type):
        tool = CustomerManagement()
        client = _customer_client()
        noun = resource_type.rstrip("s")
        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
            await tool.handle_action(
                "update", _customer_arguments(resource_type, CUSTOMER_KNOWN_FIELDS[resource_type])
            )

        sent = getattr(client, f"update_{noun}").await_args.args[1]
        for field, value in CUSTOMER_KNOWN_FIELDS[resource_type].items():
            assert sent[field] == value

    def test_every_customer_type_has_one_field_definition(self):
        assert set(CUSTOMER_FIELDS) == set(CUSTOMER_TYPES)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, resource_type, data, misspelled, named, hidden",
        [
            ("create", "users", {"emial": "ada@acme.example"}, "emial", "email", "An email is required"),
            (
                "create",
                "subscribers",
                {"emial": "ada@acme.example", "organizationIds": ["o1"]},
                "emial",
                "email",
                "An email is required",
            ),
            (
                "create",
                "subscribers",
                {"email": "ada@acme.example", "organization_ids": ["o1"]},
                "organization_ids",
                "organizationIds",
                "must name the organization",
            ),
            ("create", "organizations", {"Name": "Acme"}, "Name", "name", "A name is required"),
            ("validate", "organizations", {"Name": "Acme"}, "Name", "name", "A name is required"),
        ],
        ids=["user-email", "subscriber-email", "subscriber-organizations", "organization", "validate"],
    )
    async def test_a_misspelled_required_field_is_named_before_it_is_missing(
        self, action, resource_type, data, misspelled, named, hidden
    ):
        tool = CustomerManagement()
        client = _customer_client()
        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
            with pytest.raises(ToolError) as refusal:
                await tool.handle_action(action, _customer_arguments(resource_type, data))

        assert refusal.value.field == misspelled
        assert f"Did you mean: {named}?" in refusal.value.message
        assert hidden not in refusal.value.message
        _nothing_reached_the_platform(client)


def _agent_client():
    client = MagicMock()
    client.team_id = "team_1"
    stored = {"id": "agt_1", "telemetryKey": "bot", "displayName": "Bot"}
    client.get_agent_by_id = AsyncMock(return_value=stored)
    client.update_agent = AsyncMock(return_value=stored)
    client.create_agent = AsyncMock(return_value=stored)
    return client


class TestAgentWritesRefuseFieldsAnAgentDoesNotHave:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "agent_data, named",
        [
            ({"display_name": "mcp-test-snake"}, "Did you mean: displayName?"),
            ({"notARealField": "x"}, "'notARealField'"),
        ],
        ids=["snake_case", "unknown"],
    )
    async def test_update_is_refused_before_the_agent_is_read(self, agent_data, named):
        client = _agent_client()

        with pytest.raises(ToolError) as refusal:
            await AgentManager(client).update_agent(
                {"agent_id": "agt_1", "agent_data": agent_data}
            )

        assert named in refusal.value.message
        assert "inside agent_data is not a field of an agent" in refusal.value.message
        client.get_agent_by_id.assert_not_awaited()
        client.update_agent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_is_refused_before_the_request(self):
        client = _agent_client()

        with pytest.raises(ToolError) as refusal:
            await AgentManager(client).create_agent(
                {"agent_data": {"telemetryKey": "bot", "display_name": "Bot"}}
            )

        assert "Did you mean: displayName?" in refusal.value.message
        client.create_agent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_documented_fields_still_reach_the_update(self):
        client = _agent_client()
        agent_data = {"displayName": "Renamed", "description": "", "metadata": None}

        await AgentManager(client).update_agent({"agent_id": "agt_1", "agent_data": agent_data})

        sent = client.update_agent.await_args.args[1]
        assert {field: sent[field] for field in agent_data} == agent_data

    @pytest.mark.asyncio
    async def test_every_field_the_schema_advertises_is_accepted(self):
        schema = await AgentManagement()._get_input_schema()

        advertised = schema["properties"]["agent_data"]["properties"]

        assert set(advertised) <= AGENT_FIELDS.known()


def _cost_control_client():
    client = MagicMock()
    client.team_id = "team_1"
    stored = {"id": "cc_1", "action": "BLOCK", "hardLimit": 999999.0}
    client.get_cost_control_by_id = AsyncMock(return_value=stored)
    client.update_cost_control = AsyncMock(return_value=stored)
    client.create_cost_control = AsyncMock(return_value=stored)
    return client


class TestCostControlWritesRefuseFieldsAControlDoesNotHave:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "control_data, named",
        [
            ({"hard_limit": 888888}, "Did you mean: hardLimit?"),
            ({"notARealField": "x"}, "'notARealField'"),
        ],
        ids=["snake_case", "unknown"],
    )
    async def test_update_is_refused_before_the_request(self, control_data, named):
        client = _cost_control_client()

        with pytest.raises(ToolError) as refusal:
            await CostControlsManager(client).update_cost_control(
                {"control_id": "cc_1", "control_data": control_data}
            )

        assert named in refusal.value.message
        assert "inside control_data is not a field of a cost control" in refusal.value.message
        client.get_cost_control_by_id.assert_not_awaited()
        client.update_cost_control.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_create_names_the_casing_variant_before_the_missing_field(self):
        client = _cost_control_client()
        control_data = {
            "name": "Cap",
            "metricType": "TOTAL_COST",
            "hard_limit": 1000,
            "windowType": "MONTHLY",
            "action": "BLOCK",
        }

        with pytest.raises(ToolError) as refusal:
            await CostControlsManager(client).create_cost_control({"control_data": control_data})

        assert "Did you mean: hardLimit?" in refusal.value.message
        client.create_cost_control.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_documented_fields_still_reach_the_update(self):
        client = _cost_control_client()
        control_data = {
            "hardLimit": 2000,
            "action": "WARN_ONLY",
            "warnOnlyUntil": "2027-01-15T00:00:00Z",
            "changeReason": "Raised for the Q4 launch",
            "aiAnomalyId": None,
            "notificationEmails": ["ops@acme.example"],
        }

        await CostControlsManager(client).update_cost_control(
            {"control_id": "cc_1", "control_data": control_data}
        )

        assert client.update_cost_control.await_args.args[1] == control_data

    @pytest.mark.asyncio
    async def test_every_field_the_schema_advertises_is_accepted(self):
        schema = await CostControlsManagement()._get_input_schema()

        advertised = schema["properties"]["control_data"]["properties"]

        assert set(advertised) <= COST_CONTROL_FIELDS.known()

    @pytest.mark.asyncio
    async def test_a_create_confirming_a_person_reaches_the_platform(self):
        client = _cost_control_client()
        control_data = {
            "name": "New hire",
            "metricType": "TOTAL_COST",
            "hardLimit": 50,
            "windowType": "MONTHLY",
            "action": "BLOCK",
            "confirmPerson": "newhire@acme.example",
        }

        await CostControlsManager(client).create_cost_control({"control_data": control_data})

        assert client.create_cost_control.await_args.args[0]["confirmPerson"] == "newhire@acme.example"

    @pytest.mark.asyncio
    async def test_an_update_confirming_a_person_reaches_the_platform(self):
        client = _cost_control_client()
        control_data = {"hardLimit": 60, "confirmPerson": "newhire@acme.example"}

        await CostControlsManager(client).update_cost_control(
            {"control_id": "cc_1", "control_data": control_data}
        )

        assert client.update_cost_control.await_args.args[1] == control_data

    @pytest.mark.asyncio
    async def test_a_create_answer_with_warnings_sent_back_whole_reaches_the_update(self):
        client = _cost_control_client()
        answer = {
            "id": "cc_1",
            "name": "New hire",
            "hardLimit": 50,
            "action": "BLOCK",
            "warnings": [{"code": "NO_SPEND_SEEN_FOR_PERSON", "message": "No spend yet"}],
        }

        await CostControlsManager(client).update_cost_control(
            {"control_id": "cc_1", "control_data": answer}
        )

        assert client.update_cost_control.await_args.args[1] == answer


#: The top-level properties of each hypercurrent resource class a guard checks, read from
#: service/src/main/kotlin/io/hypercurrent/profitstream/service/v2/resource/<Class>.kt at
#: the release tag v2.29.0 and at develop f922822b, as the union of the two; _links comes
#: from BaseResourceModel. A guard refusing any of them refuses what the platform takes.
PLATFORM_RESOURCE_CLASS_FIELDS = {
    "users": (
        "id", "resourceType", "label", "created", "updated", "email", "firstName", "lastName",
        "phoneNumber", "homepagePreference", "persona", "navCustomization", "roles", "tenant",
        "tenantId", "teams", "teamIds", "defaultTeamId", "primaryUser", "subscriberId",
        "redirectUrl", "scheduledForDeletionAt", "canViewPromptData", "access", "department",
        "canAuthorReports", "_links",
    ),
    "subscribers": (
        "id", "resourceType", "label", "created", "updated", "email", "firstName", "lastName",
        "phoneNumber", "tenant", "organizations", "organizationIds", "primaryUser",
        "subscriberId", "_links",
    ),
    "organizations": (
        "id", "resourceType", "label", "created", "updated", "name", "externalId", "logo",
        "address1", "address2", "city", "state", "country", "postalCode", "billingPhoneNumber",
        "phoneNumber", "emailAddress", "remittanceInstructions", "url", "currency", "metadata",
        "domainAliases", "types", "tenant", "tenantId", "parent", "parentId",
        "sourceAutoDiscoveryEnabled", "elementDefinitionAutoDiscoveryEnabled", "billingEmail",
        "callCountElementDefinition", "_links",
    ),
    "teams": (
        "id", "resourceType", "label", "created", "updated", "name", "externalId", "logo",
        "address1", "address2", "city", "state", "country", "postalCode", "billingPhoneNumber",
        "phoneNumber", "emailAddress", "remittanceInstructions", "url", "currency", "metadata",
        "domainAliases", "types", "tenant", "tenantId", "parent", "parentId",
        "sourceAutoDiscoveryEnabled", "promptCaptureEnabled",
        "elementDefinitionAutoDiscoveryEnabled", "billingEmail", "aiDataIngested", "isDemo",
        "callCountElementDefinition", "invoiceHoldingPeriod", "invoiceHoldingPeriodCount",
        "useV2InvoiceDataLoading", "accountConfiguration", "accountConfigurationId", "userCount",
        "warnings", "_links",
    ),
    "agents": (
        "id", "resourceType", "label", "created", "updated", "telemetryKey", "displayName",
        "description", "metadata", "source", "owner", "ownerId", "team", "teamId", "_links",
    ),
    "cost_controls": (
        "id", "resourceType", "label", "created", "updated", "createdBy", "modifiedBy",
        "createdAs", "modifiedAs", "name", "description", "denyMessage", "team", "teamId",
        "metricType", "warnThreshold", "hardLimit", "windowType", "action", "warnOnlyUntil",
        "shadowMode", "enabled", "groupBy", "filters", "notificationChannelIds",
        "notificationEmails", "aiAnomalyId", "aiAnomaly", "changeReason", "locked",
        "confirmPerson", "warnings", "_links",
    ),
}

GUARDED_RESOURCE_FIELDS = {
    **CUSTOMER_FIELDS,
    "agents": AGENT_FIELDS,
    "cost_controls": COST_CONTROL_FIELDS,
}


class TestEveryFieldThePlatformResourceHasIsAccepted:
    def test_every_guarded_resource_is_compared_with_its_platform_class(self):
        assert set(PLATFORM_RESOURCE_CLASS_FIELDS) == set(GUARDED_RESOURCE_FIELDS)

    @pytest.mark.parametrize(
        "resource, field",
        [
            pytest.param(resource, field, id=f"{resource}-{field}")
            for resource, fields in PLATFORM_RESOURCE_CLASS_FIELDS.items()
            for field in fields
        ],
    )
    def test_the_field_is_accepted(self, resource, field):
        assert field in GUARDED_RESOURCE_FIELDS[resource].known()


class TestResourceFields:
    def test_known_fields_are_the_contract_fields_plus_the_named_omissions(self):
        fields = ResourceFields("an agent", "AgentResource", contract_omits=("extra",))

        assert {"telemetryKey", "displayName", "_links", "extra"} <= fields.known()
        assert "field_links" not in fields.known()

    def test_a_non_object_is_left_to_the_caller_to_refuse(self):
        AGENT_FIELDS.refuse_unknown("not an object", container="agent_data")

    def test_every_unknown_field_is_named_in_one_refusal(self):
        with pytest.raises(ToolError) as refusal:
            AGENT_FIELDS.refuse_unknown(
                {"display_name": "a", "telemetry_key": "b", "displayName": "ok"},
                container="agent_data",
            )

        assert "Did you mean: displayName?" in refusal.value.message
        assert "Did you mean: telemetryKey?" in refusal.value.message
        assert refusal.value.field == "display_name"


def _read_back(resource, keys):
    return [pytest.param(resource, key_set, id=f"{resource}-{index}") for index, key_set in enumerate(keys)]


READ_BACK_RECORDS = [
    param for resource, keys in PLATFORM_RECORD_KEYS.items() for param in _read_back(resource, keys)
]


class TestARecordReadBackPassesTheCheck:
    """Every key set a real platform record came back with is accepted whole as update data."""

    @pytest.mark.parametrize("resource, keys", READ_BACK_RECORDS)
    def test_the_record_sent_back_whole_is_accepted(self, resource, keys):
        record = dict.fromkeys(keys, "unchanged")

        if resource == "agents":
            AGENT_FIELDS.refuse_unknown(record, container="agent_data")
        elif resource == "cost_controls":
            COST_CONTROL_FIELDS.refuse_unknown(record, container="control_data")
        else:
            refuse_unknown_customer_fields(resource, record)

    def test_every_resource_the_three_tools_write_has_a_captured_record(self):
        assert set(PLATFORM_RECORD_KEYS) == {*CUSTOMER_TYPES, "agents", "cost_controls"}

    @pytest.mark.asyncio
    async def test_a_team_read_back_with_a_new_name_reaches_the_update(self):
        (keys,) = PLATFORM_RECORD_KEYS["teams"]
        team = {**dict.fromkeys(keys), "name": "Renamed", "isDemo": False, "metadata": ""}
        tool = CustomerManagement()
        client = _customer_client()

        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
            await tool.handle_action("update", _customer_arguments("teams", team))

        assert client.update_team.await_args.args[1]["name"] == "Renamed"

    @pytest.mark.asyncio
    async def test_an_agent_read_back_with_a_new_display_name_reaches_the_update(self):
        (keys,) = PLATFORM_RECORD_KEYS["agents"]
        agent = {**dict.fromkeys(keys), "telemetryKey": "bot", "displayName": "Renamed"}
        client = _agent_client()

        await AgentManager(client).update_agent({"agent_id": "agt_1", "agent_data": agent})

        assert client.update_agent.await_args.args[1]["displayName"] == "Renamed"

    @pytest.mark.parametrize(
        "resource, field", [("users", "department"), ("teams", "accountConfigurationId")]
    )
    def test_a_field_the_contract_snapshot_lacks_is_accepted(self, resource, field):
        refuse_unknown_customer_fields(resource, {field: "unchanged"})

    @pytest.mark.parametrize(
        "resource, field",
        [("organizations", "isDemo"), ("users", "accountConfiguration"), ("agents", "isDemo")],
    )
    def test_a_field_read_back_from_another_resource_is_still_refused(self, resource, field):
        fields = AGENT_FIELDS if resource == "agents" else CUSTOMER_FIELDS[resource]

        with pytest.raises(ToolError):
            fields.refuse_unknown({field: False})


_WRITE_CALL = re.compile(r"\b(?:create|update|validate)\(")
_CUSTOMER_DATA_TYPES = {
    "user_data": "users",
    "subscriber_data": "subscribers",
    "organization_data": "organizations",
    "team_data": "teams",
}
_WRITE_DATA_FIELDS = {"agent_data": AGENT_FIELDS, "control_data": COST_CONTROL_FIELDS}


def _parsed_call(text, start):
    for end in (index + 1 for index in range(start, len(text)) if text[index] == ")"):
        try:
            node = ast.parse(text[start:end], mode="eval").body
        except SyntaxError:
            continue
        return node if isinstance(node, ast.Call) else None
    return None


def _call_writes(text):
    """(resource fields, data) for every create, update or validate call written out in ``text``."""
    for match in _WRITE_CALL.finditer(text):
        call = _parsed_call(text, match.start())
        if call is None:
            continue
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        resource_type = keywords.get("resource_type")
        for name, node in keywords.items():
            try:
                data = ast.literal_eval(node)
            except (ValueError, TypeError):
                continue
            if not isinstance(data, dict):
                continue
            if name in _WRITE_DATA_FIELDS:
                yield _WRITE_DATA_FIELDS[name], data
            elif name == "resource_data" or name in _CUSTOMER_DATA_TYPES:
                named_type = ast.literal_eval(resource_type) if resource_type else None
                yield CUSTOMER_FIELDS[named_type or _CUSTOMER_DATA_TYPES[name]], data


def _payload_writes(text):
    """(resource fields, data) for every JSON create, update or validate payload in ``text``."""
    decoder = json.JSONDecoder()
    for start in (index for index, char in enumerate(text) if char == "{"):
        try:
            payload, _ = decoder.raw_decode(text, start)
        except ValueError:
            continue
        if not isinstance(payload, dict) or payload.get("action") not in ("create", "update", "validate"):
            continue
        for name, data in payload.items():
            if isinstance(data, dict) and name in _WRITE_DATA_FIELDS:
                yield _WRITE_DATA_FIELDS[name], data
            elif isinstance(data, dict) and payload.get("resource_type") in CUSTOMER_FIELDS:
                if name == "resource_data" or name in _CUSTOMER_DATA_TYPES:
                    yield CUSTOMER_FIELDS[payload["resource_type"]], data


def _published_writes(text):
    yield from _call_writes(text)
    yield from _payload_writes(text)


def _string_constants(module):
    tree = ast.parse(inspect.getsource(module))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def _source_value(node):
    if isinstance(node, ast.Name):
        return getattr(customer_management, node.id)
    return ast.literal_eval(node)


def _update_hints():
    """(resource type, fields) for every updatable_fields list a customer manager's update publishes."""
    for resource_type, manager in CUSTOMER_MANAGERS.items():
        update = ast.parse(textwrap.dedent(inspect.getsource(manager.send_checked_update)))
        for node in ast.walk(update):
            if not isinstance(node, ast.Dict):
                continue
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "updatable_fields":
                    yield resource_type, [_source_value(element) for element in value.elts]


#: Every create field main offered per customer type before BACK-6964, as required or optional,
#: across CapabilityDiscovery._discover_customer_capabilities, CustomerSchemaDiscovery and the
#: tool's own fallback and subscriber override (origin/main 3831a735).
OFFERED_BEFORE_BACK_6964 = {
    "users": {
        "email", "firstName", "lastName", "phoneNumber", "homepagePreference", "roles",
        "primaryUser", "subscriberId", "canAuthorReports", "full_name", "status",
        "organization_id", "team_id", "permissions", "metadata", "organizationId", "teamId",
    },
    "subscribers": {
        "email", "firstName", "lastName", "organizationIds", "roles", "metadata",
        "organization_id", "user_id", "name", "status", "subscription_ids", "billing_address",
        "payment_method", "trial_end_date",
    },
    "organizations": {
        "name", "externalId", "logo", "address1", "address2", "city", "state", "country",
        "postalCode", "billingPhoneNumber", "phoneNumber", "emailAddress",
        "remittanceInstructions", "url", "currency", "metadata", "domainAliases", "types",
        "billingEmail", "sourceAutoDiscoveryEnabled", "elementDefinitionAutoDiscoveryEnabled",
        "display_name", "description", "type", "status", "parent_organization_id", "website",
        "industry", "size", "address", "contact_info", "billing_info", "tags",
    },
    "teams": {
        "name", "metadata", "organization_id", "organizationId", "display_name", "description",
        "status", "parent_team_id", "owner_id", "members", "permissions", "settings", "tags",
    },
}

#: The names main offered that neither the generated model nor a real record has; the only
#: ones a capability answer may stop offering.
NOT_A_FIELD_OFFERED_BEFORE = {
    "users": {
        "full_name", "status", "organization_id", "team_id", "permissions", "metadata",
        "organizationId", "teamId",
    },
    "subscribers": {
        "metadata", "organization_id", "user_id", "name", "status", "subscription_ids",
        "billing_address", "payment_method", "trial_end_date",
    },
    "organizations": {
        "display_name", "description", "type", "status", "parent_organization_id", "website",
        "industry", "size", "address", "contact_info", "billing_info", "tags",
    },
    "teams": {
        "organization_id", "organizationId", "display_name", "description", "status",
        "parent_team_id", "owner_id", "members", "permissions", "settings", "tags",
    },
}

CUSTOMER_CONTRACT_MODELS = {
    "users": "UserResource",
    "subscribers": "SubscriberResource",
    "organizations": "OrganizationResource",
    "teams": "TeamResource",
}


def _generated_model_fields(resource_type):
    """The wire names of the committed generated model of a customer type, read without the guard's helper."""
    from src.revenium_mcp_server.generated import hypercurrent_models

    model = getattr(hypercurrent_models, CUSTOMER_CONTRACT_MODELS[resource_type])
    return {field.alias or name for name, field in model.model_fields.items()}


class TestTheCustomerGuardAcceptsEveryFieldTheRepoKnowsOf:
    """The refusal takes every field the committed contract or main's capability answers name.

    A field the platform adds after the committed snapshot is in neither, so no test here
    can catch it; the read-back records in platform_record_keys.py catch it once captured.
    """

    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    def test_every_field_of_the_generated_model_is_accepted(self, resource_type):
        refuse_unknown_customer_fields(
            resource_type, dict.fromkeys(_generated_model_fields(resource_type), "x")
        )

    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    def test_every_field_main_offered_that_the_resource_has_is_accepted(self, resource_type):
        offered = OFFERED_BEFORE_BACK_6964[resource_type] - NOT_A_FIELD_OFFERED_BEFORE[resource_type]

        refuse_unknown_customer_fields(resource_type, dict.fromkeys(offered, "x"))


class TestCustomerHelpNamesOnlyFieldsTheResourceHas:
    """The customers tool's own examples and field lists pass the refusal they teach."""

    @staticmethod
    def _templates(examples):
        for example in examples["examples"]:
            template = example.get("template")
            resource_type = example.get("resource_type")
            if isinstance(template, dict) and resource_type in CUSTOMER_FIELDS:
                yield resource_type, template

    @pytest.mark.parametrize("schema_discovery", [True, False], ids=["discovered", "static"])
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    def test_every_example_template_is_accepted(self, resource_type, schema_discovery):
        validator = CustomerManagement().validator
        if not schema_discovery:
            validator.schema_discovery = None

        examples = validator.get_examples(resource_type)
        templates = list(self._templates(examples))
        for template_type, template in templates:
            CUSTOMER_FIELDS[template_type].refuse_unknown(template)
        if not schema_discovery:
            static = examples["examples"][0]["template"]
            CUSTOMER_FIELDS[resource_type].refuse_unknown(static)

    @pytest.mark.asyncio
    async def test_every_capability_field_is_one_the_resource_has(self):
        validator = CustomerManagement().validator
        validator.ucm_helper = None

        schemas = (await validator.get_capabilities())["schemas"]

        for resource_type, schema in schemas.items():
            named = set(schema.get("required", [])) | set(schema.get("optional", []))
            assert named <= CUSTOMER_FIELDS[resource_type].known(), resource_type

    @pytest.mark.asyncio
    async def test_every_field_the_capability_discovery_names_is_one_the_resource_has(self):
        discovery = CapabilityDiscovery.__new__(CapabilityDiscovery)

        schemas = (await discovery._discover_customer_capabilities())["schemas"]

        for resource_type, schema in schemas.items():
            named = set(schema.get("required", [])) | set(schema.get("optional", []))
            assert named <= CUSTOMER_FIELDS[resource_type].known(), resource_type

    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    def test_every_field_offered_before_that_the_resource_has_is_still_offered(self, resource_type):
        kept = OFFERED_BEFORE_BACK_6964[resource_type] - NOT_A_FIELD_OFFERED_BEFORE[resource_type]

        advertised = set(CUSTOMER_REQUIRED_FIELDS[resource_type]) | set(
            CUSTOMER_OPTIONAL_FIELDS[resource_type]
        )

        assert kept - advertised == set()

    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    def test_every_field_offered_before_and_no_longer_offered_is_one_the_resource_lacks(
        self, resource_type
    ):
        dropped = NOT_A_FIELD_OFFERED_BEFORE[resource_type]

        assert dropped <= OFFERED_BEFORE_BACK_6964[resource_type]
        assert dropped & CUSTOMER_FIELDS[resource_type].known() == set()
        assert dropped & _generated_model_fields(resource_type) == set()
        assert not any(dropped & set(keys) for keys in PLATFORM_RECORD_KEYS[resource_type])

    def test_every_update_hint_names_a_field_the_resource_has(self):
        hints = list(_update_hints())

        assert {resource_type for resource_type, _ in hints} == set(CUSTOMER_TYPES)
        for resource_type, fields in hints:
            assert set(fields) <= CUSTOMER_FIELDS[resource_type].known(), resource_type

    def test_every_optional_field_has_a_type(self):
        schemas = CustomerSchemaDiscovery().get_customer_capabilities()["schemas"]

        for resource_type, optional in CUSTOMER_OPTIONAL_FIELDS.items():
            assert set(optional) <= set(schemas[resource_type]["field_types"]), resource_type

    @pytest.mark.parametrize(
        "module", [customer_management, agent_management, cost_controls_management]
    )
    def test_every_write_example_in_the_tool_source_is_accepted(self, module):
        writes = [
            write for text in _string_constants(module) for write in _published_writes(text)
        ]

        assert writes
        for fields, data in writes:
            fields.refuse_unknown(data)

    @pytest.mark.asyncio
    async def test_every_write_example_in_the_agent_summary_and_capabilities_is_accepted(self):
        tool = CustomerManagement()
        summary = await tool._handle_get_agent_summary()
        capabilities = await tool._get_tool_capabilities()
        published = [content.text for content in summary] + [
            example for capability in capabilities for example in capability.examples
        ]

        writes = [write for text in published for write in _published_writes(text)]

        named = {(fields.resource, tuple(sorted(data))) for fields, data in writes}
        assert ("an organization", ("externalId", "name")) in named
        assert ("a team", ("name",)) in named
        assert ("a user", ("email", "firstName", "lastName")) in named
        for fields, data in writes:
            fields.refuse_unknown(data)


#: The smallest create of each customer type: its required fields and nothing else.
CUSTOMER_REQUIRED_CREATE = {
    "users": {
        "email": "solo@acme.example",
        "firstName": "Ada",
        "lastName": "Lovelace",
        "roles": [DEFAULT_ROLE],
    },
    "subscribers": {"email": "ada@acme.example", "organizationIds": ["o1"]},
    "organizations": {"name": "Acme"},
    "teams": {"name": "Platform"},
}

CUSTOMER_MANAGERS = {
    "users": customer_management.UserManager,
    "subscribers": customer_management.SubscriberManager,
    "organizations": customer_management.OrganizationManager,
    "teams": customer_management.TeamManager,
}

EVERY_REQUIRED_FIELD = [
    (resource_type, field)
    for resource_type, required in CUSTOMER_REQUIRED_FIELDS.items()
    for field in required
]


def _create_schemas_by_path():
    discovered = CustomerSchemaDiscovery()
    yield "schema_discovery", discovered.get_customer_capabilities()["schemas"]
    yield "validation_rules", discovered.validation_rules["customers"]


CAPABILITY_SOURCES = ["ucm", "schema_discovery", "fallback"]


async def _validator_capabilities(source):
    validator = CustomerManagement().validator
    validator.ucm_helper = None
    if source == "ucm":
        discovery = CapabilityDiscovery.__new__(CapabilityDiscovery)
        validator.ucm_helper = MagicMock()
        validator.ucm_helper.ucm.get_capabilities = AsyncMock(
            return_value=await discovery._discover_customer_capabilities()
        )
    if source == "fallback":
        validator.schema_discovery = None
    return await validator.get_capabilities()


async def _validator_schemas(source):
    return (await _validator_capabilities(source))["schemas"]


class TestEveryCustomerPathRequiresTheSameFields:
    """Every capability answer publishes the shared required and optional fields per type."""

    def test_the_tables_cover_every_type_and_never_overlap(self):
        assert (
            set(CUSTOMER_REQUIRED_FIELDS)
            == set(CUSTOMER_OPTIONAL_FIELDS)
            == set(CUSTOMER_REQUIRED_FIELD_CONDITIONS)
            == set(CUSTOMER_FIELDS)
            == set(CUSTOMER_DATA_ARGUMENTS)
            == set(CUSTOMER_TYPES)
        )
        for resource_type in CUSTOMER_TYPES:
            overlap = set(CUSTOMER_REQUIRED_FIELDS[resource_type]) & set(
                CUSTOMER_OPTIONAL_FIELDS[resource_type]
            )
            assert not overlap, resource_type

    @pytest.mark.asyncio
    async def test_the_capability_discovery_publishes_the_shared_schema_for_every_type(self):
        discovery = CapabilityDiscovery.__new__(CapabilityDiscovery)

        schemas = (await discovery._discover_customer_capabilities())["schemas"]

        assert set(schemas) == set(CUSTOMER_TYPES)
        for resource_type, schema in schemas.items():
            assert schema == customer_create_schema(resource_type), resource_type

    @pytest.mark.asyncio
    async def test_the_capability_discovery_states_the_roles_of_each_resource_type_that_takes_roles(self):
        discovery = CapabilityDiscovery.__new__(CapabilityDiscovery)

        capabilities = await discovery._discover_customer_capabilities()

        takes_roles = {
            resource_type
            for resource_type, schema in capabilities["schemas"].items()
            if "roles" in schema["required"] + schema["optional"]
        }
        assert capabilities["validation_rules"]["roles"] == {
            "enum_by_resource_type": {"users": list(USER_ROLES), "subscribers": list(SUBSCRIBER_ROLES)}
        }
        assert set(capabilities["validation_rules"]["roles"]["enum_by_resource_type"]) == takes_roles

    @pytest.mark.parametrize("path, schemas", list(_create_schemas_by_path()))
    def test_the_schema_discovery_publishes_the_shared_fields(self, path, schemas):
        for resource_type in CUSTOMER_TYPES:
            schema = schemas[resource_type]
            assert schema["required"] == list(CUSTOMER_REQUIRED_FIELDS[resource_type]), path
            assert (
                schema["required_field_conditions"] == CUSTOMER_REQUIRED_FIELD_CONDITIONS[resource_type]
            ), path
            assert schema["optional"] == list(CUSTOMER_OPTIONAL_FIELDS[resource_type]), path

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", CAPABILITY_SOURCES)
    async def test_the_tool_capabilities_publish_the_shared_fields(self, source):
        schemas = await _validator_schemas(source)

        for resource_type in CUSTOMER_TYPES:
            schema = schemas[resource_type]
            assert schema["required"] == list(CUSTOMER_REQUIRED_FIELDS[resource_type]), source
            assert (
                schema["required_field_conditions"] == CUSTOMER_REQUIRED_FIELD_CONDITIONS[resource_type]
            ), source
            assert schema["optional"] == list(CUSTOMER_OPTIONAL_FIELDS[resource_type]), source

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", CAPABILITY_SOURCES)
    async def test_every_capability_source_publishes_the_shared_business_rules(self, source):
        capabilities = await _validator_capabilities(source)

        assert capabilities["business_rules"] == list(CUSTOMER_BUSINESS_RULES)

    def test_auto_generate_fills_the_defaults_the_help_names(self):
        organization = auto_generated_customer_data({"name": "Acme"}, "organizations")
        subscriber = auto_generated_customer_data({"email": "a@acme.example"}, "subscribers")
        user = auto_generated_customer_data({"email": "a.b@acme.example"}, "users")

        assert organization["types"] == list(ORGANIZATION_TYPES)
        assert organization["currency"] == DEFAULT_ORGANIZATION_CURRENCY
        assert user["roles"] == [DEFAULT_ROLE]
        assert "roles" not in subscriber
        assert customer_management.with_default_subscriber_role(subscriber)["roles"] == list(SUBSCRIBER_ROLES)
        assert f"omitted roles is set to {DEFAULT_ROLE}" in USER_ROLE_NOTE
        assert any(
            f"gets {ORGANIZATION_TYPES[0]} and {DEFAULT_ORGANIZATION_CURRENCY}" in rule
            for rule in CUSTOMER_BUSINESS_RULES
        )

    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    def test_schema_discovery_describes_the_type_of_each_listed_field_and_no_other(self, resource_type):
        schema = CustomerSchemaDiscovery().get_customer_capabilities()["schemas"][resource_type]

        assert set(schema["field_types"]) == {*schema["required"], *schema["optional"]}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    async def test_a_create_without_data_names_the_shared_required_fields(self, resource_type):
        noun = resource_type.rstrip("s")
        manager = CUSTOMER_MANAGERS[resource_type](_customer_client())

        with pytest.raises(ToolError) as refusal:
            await getattr(manager, f"create_{noun}")({})

        examples = refusal.value.examples
        assert examples["required_fields"] == list(CUSTOMER_REQUIRED_FIELDS[resource_type])
        assert (
            examples.get("required_field_conditions", {})
            == CUSTOMER_REQUIRED_FIELD_CONDITIONS[resource_type]
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("dry_run", [False, True])
    @pytest.mark.parametrize("resource_type, field", EVERY_REQUIRED_FIELD)
    async def test_a_create_missing_a_required_field_is_refused(self, resource_type, field, dry_run):
        data = {k: v for k, v in CUSTOMER_REQUIRED_CREATE[resource_type].items() if k != field}
        data["phoneNumber"] = "555-0100"
        tool = CustomerManagement()
        client = _customer_client()

        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client), patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            with pytest.raises(ToolError) as refusal:
                await tool.handle_action(
                    "create",
                    _customer_arguments(resource_type, data, dry_run=dry_run, auto_generate=False),
                )

        assert refusal.value.field == field
        _nothing_reached_the_platform(client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    async def test_a_create_with_only_the_required_fields_is_sent(self, resource_type):
        tool = CustomerManagement()
        client = _customer_client()
        data = CUSTOMER_REQUIRED_CREATE[resource_type]

        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client), patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            await tool.handle_action(
                "create", _customer_arguments(resource_type, data, auto_generate=False)
            )

        sent = getattr(client, f"create_{resource_type.rstrip('s')}").await_args.args[0]
        assert {field: sent[field] for field in data} == data


#: (action, arguments) of every manage_customers call whose refusal lists the customer types.
CUSTOMER_TYPE_LIST_REFUSALS = [
    ("create", {"resource_type": "users"}),
    ("validate", {"resource_type": "users"}),
    ("list", {"resource_type": "widgets"}),
    ("get", {"resource_type": "widgets"}),
    ("delete", {"resource_type": "widgets"}),
    ("analyze", {"resource_type": "widgets"}),
    ("no_such_action", {"resource_type": "users"}),
]


async def _published_customer_type_lists():
    """(where, list) for every customer type list a capability answer or refusal publishes."""
    schema_capabilities = CustomerSchemaDiscovery().get_customer_capabilities()
    yield "schema_discovery resource_types", schema_capabilities["resource_types"]
    yield "schema_discovery schemas", list(schema_capabilities["schemas"])
    for source in CAPABILITY_SOURCES:
        capabilities = await _validator_capabilities(source)
        yield f"{source} resource_types", capabilities["resource_types"]
        yield f"{source} schemas", list(capabilities["schemas"])
    for action, arguments in CUSTOMER_TYPE_LIST_REFUSALS:
        tool = CustomerManagement()
        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=_customer_client()):
            with pytest.raises(ToolError) as refusal:
                await tool.handle_action(action, arguments)
        examples = refusal.value.examples
        yield action, examples.get("valid_resource_types", examples.get("resource_types"))


async def _unknown_type_refusal(action):
    tool = CustomerManagement()
    with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=_customer_client()):
        with pytest.raises(ToolError) as refusal:
            await tool.handle_action(action, {"resource_type": "widgets"})
    return refusal.value


#: The per-type tables whose keys are the customer types but which are not the list of them.
PER_TYPE_TABLES = frozenset(
    {"CUSTOMER_REQUIRED_FIELDS", "CUSTOMER_OPTIONAL_FIELDS", "CUSTOMER_REQUIRED_FIELD_CONDITIONS", "CUSTOMER_FIELDS"}
)


def _is_per_type_table(node):
    return isinstance(node, ast.Name) and node.id in PER_TYPE_TABLES


def _customer_type_sets_not_read_from_customer_types(module):
    """The line of every place in a module's source that spells out the customer types or reads them off another table."""
    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            values = [element.value for element in node.elts if isinstance(element, ast.Constant)]
            if len(values) == len(node.elts) and set(values) == set(CUSTOMER_TYPES):
                yield node.lineno
        elif isinstance(node, (ast.comprehension, ast.For, ast.AsyncFor)) and _is_per_type_table(node.iter):
            yield node.iter.lineno
        elif isinstance(node, ast.Compare) and any(
            isinstance(op, (ast.In, ast.NotIn)) and _is_per_type_table(comparator)
            for op, comparator in zip(node.ops, node.comparators)
        ):
            yield node.lineno


class TestEveryCustomerTypeListIsTheSharedOne:
    """Every answer that lists the customer types lists CUSTOMER_TYPES, in its order."""

    @pytest.mark.asyncio
    async def test_every_published_customer_type_list_is_customer_types(self):
        published = [item async for item in _published_customer_type_lists()]

        assert len(published) == 2 + 2 * len(CAPABILITY_SOURCES) + len(CUSTOMER_TYPE_LIST_REFUSALS)
        for where, resource_types in published:
            assert resource_types == list(CUSTOMER_TYPES), where

    @pytest.mark.parametrize(
        "module",
        [customer_management, schema_discovery_module, capability_discovery_module],
        ids=lambda module: module.__name__.rsplit(".", 1)[-1],
    )
    def test_no_customer_module_spells_the_types_out_or_reads_them_off_another_table(self, module):
        assert list(_customer_type_sets_not_read_from_customer_types(module)) == []


#: (case id, resource type, a create holding every required field). A user is checked with
#: an email auto_generate can take a lastName from and with one it cannot.
CREATE_VERDICT_BASES = [
    (
        "user first.last email",
        "users",
        {"email": "ada.lovelace@acme.example", "firstName": "Ada", "lastName": "Lovelace", "roles": [DEFAULT_ROLE]},
    ),
    (
        "user one-word email",
        "users",
        {"email": "solo@acme.example", "firstName": "Solo", "lastName": "Solo", "roles": [DEFAULT_ROLE]},
    ),
    ("subscriber", "subscribers", {"email": "ada@acme.example", "organizationIds": ["o1"]}),
    ("organization", "organizations", {"name": "Acme"}),
    ("team", "teams", {"name": "Platform"}),
]

#: (case id, missing field, auto_generate) of every create that leaves a required field out yet is sent.
CREATES_SENT_WITHOUT_A_REQUIRED_FIELD = {
    ("user first.last email", "firstName", True),
    ("user first.last email", "lastName", True),
    ("user first.last email", "roles", True),
    ("user one-word email", "firstName", True),
    ("user one-word email", "roles", True),
}

CREATE_VERDICT_CASES = [
    pytest.param(
        resource_type,
        {key: value for key, value in base.items() if key != missing},
        auto_generate,
        missing is None or (case, missing, auto_generate) in CREATES_SENT_WITHOUT_A_REQUIRED_FIELD,
        id=f"{case}-missing {missing or 'nothing'}-auto_generate {'on' if auto_generate else 'off'}",
    )
    for case, resource_type, base in CREATE_VERDICT_BASES
    for missing in (None, *CUSTOMER_REQUIRED_FIELDS[resource_type])
    for auto_generate in (True, False)
]


#: The checks checked_customer_create runs. _refuse_non_object_data is left out: the
#: person check calls it again by design, ahead of reading the person fields.
CUSTOMER_CREATE_CHECKS = (
    "_refuse_unknown_customer_type",
    "refuse_unknown_customer_fields",
    "_refuse_incomplete_person_create",
    "_refuse_malformed_roles",
    "_refuse_roles_a_subscriber_cannot_have",
    "_refuse_nameless_create",
    "refuse_invalid_organization_create",
    "auto_generated_customer_data",
    "with_default_subscriber_role",
    "_refuse_incomplete_user_create",
)

#: The checks a manage_customers update runs on its data before the dry run or the write.
CUSTOMER_UPDATE_CHECKS = (
    "_refuse_unknown_customer_type",
    "checked_customer_update",
    "refuse_unknown_customer_fields",
    "_refuse_roles_a_subscriber_cannot_have",
)

#: A create that leaves the roles key out, as distinct from sending it null.
ROLES_ABSENT = object()

#: The heading each manage_customers answer opens with when it accepts the data.
ACCEPTED_VALIDATE = "Validation Successful"
ACCEPTED_PREVIEW = "DRY RUN MODE - Customer Creation"
ACCEPTED_CREATE = "created successfully"


def _previewed_data(text):
    return json.loads(text.split("**Resource Data:** ", 1)[1].split("\n\n**Dry Run:**", 1)[0])


async def _create_verdict(action, resource_type, data, auto_generate, **extra):
    """(accepted, refusal) of one manage_customers call, read from its answer.

    A live create is accepted only once it is sent and answers that it was created.
    """
    tool = CustomerManagement()
    client = _customer_client()
    arguments = _customer_arguments(
        resource_type, {**data, "phoneNumber": "555-0100"}, auto_generate=auto_generate, **extra
    )
    with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client), patch(
        "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
        return_value=None,
    ):
        try:
            answer = await tool.handle_action(action, arguments)
        except ToolError as refusal:
            _nothing_reached_the_platform(client)
            return False, (refusal.message, refusal.field)
    text = answer[0].text
    if action == "validate":
        return ACCEPTED_VALIDATE in text, None
    if extra.get("dry_run"):
        return ACCEPTED_PREVIEW in text, None
    sent = getattr(client, f"create_{resource_type.rstrip('s')}").await_count == 1
    return sent and ACCEPTED_CREATE in text, None


class TestValidatePreviewAndCreateGiveOneVerdict:
    """validate, a create dry run and a live create accept and refuse the same customer data."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type, data, auto_generate, accepted", CREATE_VERDICT_CASES)
    async def test_a_create_missing_a_required_field_gets_one_verdict(
        self, resource_type, data, auto_generate, accepted
    ):
        validated = await _create_verdict("validate", resource_type, data, auto_generate)
        previewed = await _create_verdict("create", resource_type, data, auto_generate, dry_run=True)
        created = await _create_verdict("create", resource_type, data, auto_generate)

        assert validated == previewed == created
        assert created[0] is accepted

    @pytest.mark.asyncio
    async def test_a_validate_that_answers_with_a_formatted_error_disagrees_with_the_create(self):
        _, resource_type, data = CREATE_VERDICT_BASES[0]

        with patch.object(
            CustomerSchemaDiscovery, "customer_create_advice", side_effect=RuntimeError("down")
        ):
            validated = await _create_verdict("validate", resource_type, data, True)
        created = await _create_verdict("create", resource_type, data, True)

        assert validated != created

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auto_generate", [True, False], ids=["auto_generate on", "auto_generate off"])
    async def test_a_subscriber_preview_shows_the_roles_the_create_sends(self, auto_generate):
        _, resource_type, data = next(base for base in CREATE_VERDICT_BASES if base[0] == "subscriber")
        tool = CustomerManagement()
        client = _customer_client()

        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client), patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            preview = await tool.handle_action(
                "create",
                _customer_arguments(resource_type, data, auto_generate=auto_generate, dry_run=True),
            )
            await tool.handle_action(
                "create", _customer_arguments(resource_type, data, auto_generate=auto_generate)
            )

        sent = client.create_subscriber.await_args.args[0]
        assert _previewed_data(preview[0].text).get("roles") == sent["roles"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auto_generate", [True, False], ids=["auto_generate on", "auto_generate off"])
    async def test_a_subscriber_gets_its_role_from_the_subscriber_default_alone(self, auto_generate):
        _, resource_type, data = next(base for base in CREATE_VERDICT_BASES if base[0] == "subscriber")
        tool = CustomerManagement()

        def another_default(subscriber_data):
            return {**subscriber_data, "roles": ["ANOTHER_DEFAULT"]} if not subscriber_data.get("roles") else subscriber_data

        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=_customer_client()), patch.object(
            customer_management, "with_default_subscriber_role", side_effect=another_default
        ):
            preview = await tool.handle_action(
                "create",
                _customer_arguments(resource_type, data, auto_generate=auto_generate, dry_run=True),
            )

        assert _previewed_data(preview[0].text)["roles"] == ["ANOTHER_DEFAULT"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auto_generate", [True, False], ids=["auto_generate on", "auto_generate off"])
    @pytest.mark.parametrize("roles", [ROLES_ABSENT, None, []], ids=["absent", "null", "empty"])
    async def test_a_subscriber_sent_with_no_role_gets_the_default_in_the_preview_and_the_create(
        self, roles, auto_generate
    ):
        _, resource_type, base = next(base for base in CREATE_VERDICT_BASES if base[0] == "subscriber")
        data = dict(base) if roles is ROLES_ABSENT else {**base, "roles": roles}
        tool = CustomerManagement()
        client = _customer_client()

        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client), patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            preview = await tool.handle_action(
                "create",
                _customer_arguments(resource_type, data, auto_generate=auto_generate, dry_run=True),
            )
            await tool.handle_action(
                "create", _customer_arguments(resource_type, data, auto_generate=auto_generate)
            )

        sent = client.create_subscriber.await_args.args[0]
        assert _previewed_data(preview[0].text).get("roles") == sent["roles"] == [DEFAULT_ROLE]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auto_generate", [True, False], ids=["auto_generate on", "auto_generate off"])
    @pytest.mark.parametrize(
        "resource_type, data",
        [pytest.param(resource_type, data, id=case) for case, resource_type, data in CREATE_VERDICT_BASES],
    )
    async def test_a_create_runs_each_create_check_once(self, resource_type, data, auto_generate):
        spies = {
            name: MagicMock(wraps=getattr(customer_management, name)) for name in CUSTOMER_CREATE_CHECKS
        }

        with patch.multiple(customer_management, **spies):
            accepted, _ = await _create_verdict("create", resource_type, data, auto_generate)

        assert accepted
        assert {name for name, spy in spies.items() if spy.call_count > 1} == set()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    @pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "update"])
    async def test_an_update_runs_each_update_check_once(self, resource_type, dry_run):
        arguments = next(
            case[2] for case in TOOL_WRITES_ACCEPTED if case[:2] == ("update", resource_type)
        )
        spies = {name: MagicMock(wraps=getattr(customer_management, name)) for name in CUSTOMER_UPDATE_CHECKS}

        with patch.multiple(customer_management, **spies):
            await _tool_write("update", resource_type, {**arguments, "dry_run": dry_run})

        assert {name: spy.call_count for name, spy in spies.items()} == dict.fromkeys(CUSTOMER_UPDATE_CHECKS, 1)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auto_generate", [True, False], ids=["auto_generate on", "auto_generate off"])
    @pytest.mark.parametrize(
        "roles",
        [False, 0, "", {}, DEFAULT_ROLE, {"role": DEFAULT_ROLE}, [7]],
        ids=["false", "zero", "empty text", "empty object", "text", "object", "list of numbers"],
    )
    @pytest.mark.parametrize("case", ["user first.last email", "subscriber"])
    async def test_roles_that_are_not_a_list_of_role_names_get_one_refusal_naming_roles(
        self, case, roles, auto_generate
    ):
        resource_type, base = next((t, b) for c, t, b in CREATE_VERDICT_BASES if c == case)
        data = {**base, "roles": roles}

        validated = await _create_verdict("validate", resource_type, data, auto_generate)
        previewed = await _create_verdict("create", resource_type, data, auto_generate, dry_run=True)
        created = await _create_verdict("create", resource_type, data, auto_generate)

        assert validated == previewed == created
        accepted, (message, field) = created
        assert not accepted
        assert field == "roles"
        assert "resource_data.roles" in message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auto_generate", [True, False], ids=["auto_generate on", "auto_generate off"])
    @pytest.mark.parametrize("email", [123, ["ada@acme.example"], "   "], ids=["number", "list", "blank"])
    @pytest.mark.parametrize("case", ["user first.last email", "subscriber"])
    async def test_an_email_that_is_not_text_gets_one_refusal_naming_email(
        self, case, email, auto_generate
    ):
        resource_type, base = next((t, b) for c, t, b in CREATE_VERDICT_BASES if c == case)
        data = {**base, "email": email}

        validated = await _create_verdict("validate", resource_type, data, auto_generate)
        previewed = await _create_verdict("create", resource_type, data, auto_generate, dry_run=True)
        created = await _create_verdict("create", resource_type, data, auto_generate)

        assert validated == previewed == created
        accepted, (message, field) = created
        assert not accepted
        assert field == "email"
        assert "resource_data.email" in message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", [{"en": "Acme"}, ["Acme"], 7], ids=["object", "array", "number"])
    @pytest.mark.parametrize("resource_type", ["organizations", "teams"])
    async def test_a_name_that_is_not_text_gets_one_refusal_naming_name(self, resource_type, name):
        data = {"name": name}

        validated = await _create_verdict("validate", resource_type, data, True)
        previewed = await _create_verdict("create", resource_type, data, True, dry_run=True)
        created = await _create_verdict("create", resource_type, data, True)

        assert validated == previewed == created
        accepted, (message, field) = created
        assert not accepted
        assert field == "name"
        assert "resource_data.name" in message

    def test_the_field_guard_fails_closed_for_a_type_it_has_no_fields_for(self):
        with pytest.raises(KeyError):
            refuse_unknown_customer_fields("widgets", {"anything": 1})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("data", ["Acme", ["Acme"]], ids=["text", "list"])
    @pytest.mark.parametrize("action, dry_run", [("create", False), ("create", True), ("validate", True)])
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    async def test_data_that_is_not_an_object_is_refused_with_an_example_the_type_accepts(
        self, resource_type, action, dry_run, data
    ):
        arguments = {
            "resource_type": resource_type,
            "resource_data": data,
            CUSTOMER_DATA_ARGUMENTS[resource_type]: data,
            "dry_run": dry_run,
        }
        with pytest.raises(ToolError) as refusal:
            await CustomerManagement().handle_action(action, arguments)

        assert refusal.value.field == "resource_data"
        example = json.loads(refusal.value.message.split("for example ", 1)[1].rstrip("."))
        assert set(example) <= set(CUSTOMER_REQUIRED_FIELDS[resource_type])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["create", "update"])
    async def test_an_unknown_resource_type_is_refused_by_the_preview_as_by_the_write(self, action):
        arguments = {"resource_type": "widgets", "resource_data": {"name": "Acme"}}
        refusals = []
        for dry_run in (True, False):
            with pytest.raises(ToolError) as refusal:
                await CustomerManagement().handle_action(action, {**arguments, "dry_run": dry_run})
            refusals.append((refusal.value.message, refusal.value.field))

        assert refusals[0] == refusals[1] == ("Unknown resource type: widgets", "resource_type")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["list", "get", "delete"])
    async def test_a_read_or_delete_of_an_unknown_type_gets_the_refusal_a_write_gets(self, action):
        refusal = await _unknown_type_refusal(action)
        write = await _unknown_type_refusal("update")

        assert (refusal.message, refusal.field, refusal.suggestions) == (
            write.message,
            write.field,
            write.suggestions,
        )
        assert refusal.examples["billing_safety"] == write.examples["billing_safety"]
        assert refusal.examples["usage"] == refusal.examples["example_calls"][0]
        assert all(call.startswith(f"{action}(") for call in refusal.examples["example_calls"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, team_method, dispatch",
        [
            ("list", "list_teams", "list_resources"),
            ("get", "get_team", "get_resource"),
            ("delete", "delete_team", "delete_resource"),
        ],
    )
    async def test_a_type_the_dispatch_does_not_hold_never_reaches_the_team_manager(
        self, action, team_method, dispatch
    ):
        """Every table read ahead of the dispatch holds the type, so only the dispatch can refuse it."""
        tool = CustomerManagement()
        team_call = AsyncMock(return_value={"teams": [], "pagination": {}, "page": 0})
        with (
            patch.object(customer_management, "CUSTOMER_TYPES", (*CUSTOMER_TYPES, "partners")),
            patch.object(
                customer_management,
                "CUSTOMER_ID_ARGUMENTS",
                {**CUSTOMER_ID_ARGUMENTS, "partners": "team_id"},
            ),
            patch.object(customer_management.TeamManager, team_method, team_call),
            patch.object(tool, "get_client", new_callable=AsyncMock, return_value=_customer_client()),
            patch.object(tool, "format_error_response") as unexpected_error_answer,
        ):
            answer = await tool.handle_action(action, {"resource_type": "partners", "team_id": "t1"})

        team_call.assert_not_awaited()
        assert answer is unexpected_error_answer.return_value
        error = unexpected_error_answer.call_args.args[0]
        assert isinstance(error, KeyError) and error.args == ("partners",)
        raised_at = traceback.extract_tb(error.__traceback__)[-1]
        assert raised_at.name == "handle_action"
        assert raised_at.line.startswith(f"{dispatch} = {{")

    @pytest.mark.asyncio
    async def test_a_delete_preview_of_an_unknown_type_is_refused_as_the_delete_is(self):
        refusals = []
        for dry_run in (True, False):
            tool = CustomerManagement()
            with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=_customer_client()):
                with pytest.raises(ToolError) as refusal:
                    await tool.handle_action("delete", {"resource_type": "widgets", "dry_run": dry_run})
            refusals.append((refusal.value.message, refusal.value.field))

        assert refusals[0] == refusals[1] == ("Unknown resource type: widgets", "resource_type")

    @pytest.mark.asyncio
    async def test_a_list_of_an_unknown_type_still_points_to_the_department_actions(self):
        refusal = await _unknown_type_refusal("list")

        assert "list_departments()" in refusal.examples["departments"]

    def test_every_required_field_a_create_can_leave_out_is_published_with_its_condition(self):
        resource_types = {case: resource_type for case, resource_type, _ in CREATE_VERDICT_BASES}

        left_out = {
            (resource_types[case], field) for case, field, _ in CREATES_SENT_WITHOUT_A_REQUIRED_FIELD
        }

        assert left_out == {
            (resource_type, field)
            for resource_type, conditions in CUSTOMER_REQUIRED_FIELD_CONDITIONS.items()
            for field in conditions
        }

    @pytest.mark.asyncio
    async def test_every_example_validate_offers_without_data_passes_validate(self):
        with pytest.raises(ToolError) as refusal:
            await CustomerManagement().handle_action("validate", {"resource_type": "subscribers"})

        examples = refusal.value.examples["example_data"]

        assert examples
        for resource_type, data in examples.items():
            accepted, _ = await _create_verdict("validate", resource_type, data, True)
            assert accepted, resource_type


class TestAUserCreateCarriesWhatThePlatformRequires:
    """UserResource (hypercurrent v2.29.0) holds firstName @NotBlank and roles @NotEmpty on create."""

    USER = {"email": "ada.lovelace@acme.example", "firstName": "Ada", "lastName": "Lovelace", "roles": [DEFAULT_ROLE]}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("left_out", ["firstName", "roles"])
    async def test_a_field_nothing_fills_is_refused_by_validate_preview_and_create(self, left_out):
        data = {key: value for key, value in self.USER.items() if key != left_out}

        validated = await _create_verdict("validate", "users", data, False)
        previewed = await _create_verdict("create", "users", data, False, dry_run=True)
        created = await _create_verdict("create", "users", data, False)

        assert validated == previewed == created
        accepted, (message, field) = created
        assert not accepted
        assert field == left_out
        assert f"resource_data.{left_out}" in message
        assert "auto_generate" in message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auto_generate", [True, False], ids=["auto_generate on", "auto_generate off"])
    @pytest.mark.parametrize(
        "name",
        [{"en": "Ada"}, ["Ada"], 7, "   ", {}, [], 0, False],
        ids=["object", "list", "number", "blank", "empty object", "empty list", "zero", "false"],
    )
    @pytest.mark.parametrize("field", ["firstName", "lastName"])
    async def test_a_name_that_is_not_text_gets_one_refusal_naming_it(self, field, name, auto_generate):
        data = {**self.USER, field: name}

        validated = await _create_verdict("validate", "users", data, auto_generate)
        previewed = await _create_verdict("create", "users", data, auto_generate, dry_run=True)
        created = await _create_verdict("create", "users", data, auto_generate)

        assert validated == previewed == created
        accepted, (message, named) = created
        assert not accepted
        assert named == field
        assert f"A {field} is required to create a user, given as text." in message
        assert f"resource_data.{field}" in message

    @pytest.mark.asyncio
    async def test_auto_generation_fills_both_and_the_create_sends_them(self):
        data = {"email": "ada.lovelace@acme.example", "lastName": "Lovelace"}
        tool = CustomerManagement()
        client = _customer_client()

        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client), patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            await tool.handle_action("create", _customer_arguments("users", data, auto_generate=True))

        sent = client.create_user.await_args.args[0]
        assert sent["firstName"] == "Ada"
        assert sent["roles"] == [DEFAULT_ROLE]

    @pytest.mark.parametrize("field", ["firstName", "roles"])
    def test_the_published_schema_calls_the_field_required_unless_auto_generate_fills_it(self, field):
        schema = customer_create_schema("users")

        assert field in schema["required"]
        assert field not in schema["optional"]
        assert "auto_generate" in schema["required_field_conditions"][field]


def _validate_answer(noun, plural, warnings=""):
    return (
        "# **Customer Validation Results**\n\n"
        "✅ **Validation Successful**\n\n"
        "Your customer configuration is valid and ready for creation!\n\n"
        f"{warnings}"
        "**Suggestions**:\n"
        f"- **success**: {plural.title()} configuration is valid and ready for creation\n"
        f"  - Use 'create' action to create this {noun}\n"
        f"  - Consider adding optional fields for better {plural} management\n"
        f"  - Review {plural} permissions and access controls\n\n"
        "**Dry Run**: True\n"
    )


VALIDATE_ANSWERS = [
    pytest.param(
        "users",
        {"email": "ada.lovelace@acme.example", "lastName": "Lovelace"},
        _validate_answer("user", "users"),
        id="users",
    ),
    pytest.param(
        "subscribers",
        {"email": "ada@localhost", "organizationIds": ["o1"]},
        _validate_answer(
            "subscriber",
            "subscribers",
            "⚠️ **Warnings**:\n"
            "- Email 'ada@localhost' may not be valid - ensure it follows standard email format\n\n",
        ),
        id="subscribers with an email warning",
    ),
    pytest.param("organizations", {"name": "Acme"}, _validate_answer("organization", "organizations"), id="organizations"),
    pytest.param("teams", {"name": "Platform"}, _validate_answer("team", "teams"), id="teams"),
]


class TestTheValidateAnswerText:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type, data, answer", VALIDATE_ANSWERS)
    async def test_an_accepted_validate_answers_with_its_warnings_and_next_steps(
        self, resource_type, data, answer
    ):
        tool = CustomerManagement()

        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=_customer_client()):
            text = await tool.handle_action(
                "validate", {"resource_type": resource_type, "resource_data": data}
            )

        assert text[0].text == answer

    def test_schema_discovery_gives_no_verdict_on_data_it_does_not_check(self):
        public_methods = [name for name in dir(CustomerSchemaDiscovery) if not name.startswith("_")]

        advice = CustomerSchemaDiscovery().customer_create_advice({}, "organizations")

        assert "validate_customer_configuration" not in public_methods
        assert set(advice) == {"warnings", "next_steps"}
        assert "ready for creation" not in json.dumps(advice)

    @pytest.mark.asyncio
    async def test_the_validator_refuses_what_the_create_refuses(self):
        with pytest.raises(ToolError) as refusal:
            await customer_management.CustomerValidator().validate_configuration("organizations", {})

        assert refusal.value.field == "name"


#: (action, resource type, arguments, the body sent, the answer text) of a tool write each customer type accepts.
TOOL_WRITES_ACCEPTED = [
    (
        "create",
        "users",
        {"resource_data": {"email": "ada.lovelace@acme.example"}},
        ({"email": "ada.lovelace@acme.example", "firstName": "Ada", "lastName": "Lovelace", "roles": ["ROLE_API_CONSUMER"], "teamIds": ["team_1"]},),
        'Users created successfully:\n\n{\n  "id": "r1"\n}',
    ),
    (
        "create",
        "subscribers",
        {"resource_data": {"email": "ada@acme.example", "organizationIds": ["o1"]}},
        ({"email": "ada@acme.example", "organizationIds": ["o1"], "firstName": "Ada", "roles": ["ROLE_API_CONSUMER"], "teamId": "team_1"},),
        'Subscribers created successfully:\n\n{\n  "id": "r1"\n}',
    ),
    (
        "create",
        "organizations",
        {"resource_data": {"name": "Acme"}},
        ({"name": "Acme", "currency": "USD", "types": ["CONSUMER"], "elementDefinitionAutoDiscoveryEnabled": True, "tenantId": "tenant_1", "metadata": ""},),
        'Organizations created successfully:\n\n{\n  "id": "r1"\n}',
    ),
    (
        "create",
        "teams",
        {"resource_data": {"name": "Platform"}},
        ({"name": "Platform", "tenantId": "tenant_1", "teamId": "team_1"},),
        'Teams created successfully:\n\n{\n  "id": "r1"\n}',
    ),
    (
        "update",
        "users",
        {"user_id": "r1", "resource_data": {"firstName": "Ada"}},
        ("r1", {"name": "Old", "email": "old@acme.example", "firstName": "Ada", "teamId": "team_1"}),
        'Users r1 updated successfully:\n\n{\n  "id": "r1"\n}',
    ),
    (
        "update",
        "subscribers",
        {"subscriber_id": "r1", "resource_data": {"firstName": "Ada"}},
        ("r1", {"name": "Old", "email": "old@acme.example", "firstName": "Ada", "teamId": "team_1"}),
        'Subscribers r1 updated successfully:\n\n{\n  "id": "r1"\n}',
    ),
    (
        "update",
        "organizations",
        {"organization_id": "r1", "resource_data": {"billingEmail": "b@acme.example"}},
        ("r1", {"name": "Old", "email": "old@acme.example", "billingEmail": "b@acme.example", "tenantId": "tenant_1"}),
        'Organizations r1 updated successfully:\n\n{\n  "id": "r1"\n}',
    ),
    (
        "update",
        "teams",
        {"team_id": "r1", "resource_data": {"name": "Platform 2"}},
        ("r1", {"name": "Platform 2", "email": "old@acme.example", "tenantId": "tenant_1"}),
        'Teams r1 updated successfully:\n\n{\n  "id": "r1"\n}',
    ),
]

#: (action, resource type, arguments, the refusal message, the field it names) of a tool write each customer type refuses.
TOOL_WRITES_REFUSED = [
    (
        "create",
        "users",
        {"resource_data": {"email": "ada.lovelace@acme.example", "first_name": "Ada"}},
        "Field 'first_name' is not a field of a user. Did you mean: firstName?\n\nNothing was sent or changed.",
        "first_name",
    ),
    (
        "create",
        "subscribers",
        {"resource_data": {"email": "ada@acme.example"}},
        "A subscriber must name the organization it belongs to. Add resource_data.organizationIds "
        'with one or more organization ids, for example {"organizationIds": ["<organization id>"]}. '
        "To find the id, call get_customers with action='list' and resource_type='organizations'. "
        "The server does not pick an organization for you.",
        "organizationIds",
    ),
    (
        "create",
        "organizations",
        {"resource_data": {"name": "Acme", "billing_email": "b@acme.example"}},
        "Field 'billing_email' is not a field of an organization. Did you mean: billingEmail?\n\nNothing was sent or changed.",
        "billing_email",
    ),
    (
        "create",
        "teams",
        {"resource_data": {"name": "Platform", "organization_id": "o1"}},
        "Field 'organization_id' is not a field of a team.\n\nNothing was sent or changed.",
        "organization_id",
    ),
    (
        "update",
        "users",
        {"user_id": "r1", "resource_data": {"first_name": "Ada"}},
        "Field 'first_name' is not a field of a user. Did you mean: firstName?\n\nNothing was sent or changed.",
        "first_name",
    ),
    (
        "update",
        "subscribers",
        {"resource_data": {"firstName": "Ada"}},
        "Required parameter 'subscriber_id' is missing",
        "subscriber_id",
    ),
    (
        "update",
        "organizations",
        {"organization_id": "r1"},
        "Required parameter 'organization_data' is missing",
        "organization_data",
    ),
    (
        "update",
        "teams",
        {"team_id": "r1", "resource_data": {"billing_email": "b@acme.example"}},
        "Field 'billing_email' is not a field of a team. Did you mean: billingEmail?\n\nNothing was sent or changed.",
        "billing_email",
    ),
]


async def _tool_write(action, resource_type, arguments):
    """The answer text, or the refusal, of one manage_customers write, and the client it ran against."""
    arguments = {"resource_type": resource_type, **arguments}
    if "resource_data" in arguments:
        arguments[CUSTOMER_DATA_ARGUMENTS[resource_type]] = dict(arguments["resource_data"])
    tool = CustomerManagement()
    client = _customer_client()
    with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client), patch(
        "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
        return_value=None,
    ):
        answer = await tool.handle_action(action, arguments)
    return answer[0].text, client


class TestAToolWriteAnswersAsItDid:
    """The text and body of every manage_customers create and update, whichever manager method sends it."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, resource_type, arguments, sent, text",
        [pytest.param(*case, id=f"{case[0]} {case[1]}") for case in TOOL_WRITES_ACCEPTED],
    )
    async def test_an_accepted_write_sends_the_same_body_and_answers_the_same_text(
        self, action, resource_type, arguments, sent, text
    ):
        answer, client = await _tool_write(action, resource_type, arguments)

        assert answer == text
        assert getattr(client, f"{action}_{resource_type.rstrip('s')}").await_args.args == sent

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, resource_type, arguments, message, field",
        [pytest.param(*case, id=f"{case[0]} {case[1]}") for case in TOOL_WRITES_REFUSED],
    )
    async def test_a_refused_write_answers_the_same_refusal(
        self, action, resource_type, arguments, message, field
    ):
        with pytest.raises(ToolError) as refusal:
            await _tool_write(action, resource_type, arguments)

        assert (refusal.value.message, refusal.value.field) == (message, field)


#: (action, resource type, data, field) of a write only a direct manager call is checked for here.
DIRECT_WRITES_REFUSED = [
    ("create", "organizations", {"name": {"en": "Acme"}}, "name"),
    ("create", "organizations", {"name": "Acme", "metadata": {"tier": "gold"}}, "metadata"),
    ("create", "teams", {"metadata": "a=b"}, "name"),
    ("update", "subscribers", {"last_name": "Lovelace"}, "last_name"),
    ("update", "organizations", {"postal_code": "10001"}, "postal_code"),
    ("create", "subscribers", {"email": "ada@acme.example", "organizationIds": ["o1"], "roles": ["ROLE_TENANT_ADMIN"]}, "roles"),
    ("update", "subscribers", {"roles": ["ROLE_TENANT_ADMIN"]}, "roles"),
]


async def _direct_manager_write(client, action, resource_type, arguments):
    """Call the public create_<type> or update_<type> of the type's manager as a direct caller would."""
    arguments = dict(arguments)
    data = arguments.pop("resource_data", None)
    if data is not None:
        arguments[CUSTOMER_DATA_ARGUMENTS[resource_type]] = dict(data)
    manager = CUSTOMER_MANAGERS[resource_type](client)
    with patch(
        "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
        return_value=None,
    ):
        return await getattr(manager, f"{action}_{resource_type.rstrip('s')}")(arguments)


class TestADirectManagerWriteRunsTheToolChecks:
    """Every public create_<type> and update_<type> called directly refuses what the tool refuses."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, resource_type, arguments, message, field",
        [pytest.param(*case, id=f"{case[0]} {case[1]}") for case in TOOL_WRITES_REFUSED],
    )
    async def test_a_write_the_tool_refuses_gets_the_same_refusal(
        self, action, resource_type, arguments, message, field
    ):
        client = _customer_client()
        with pytest.raises(ToolError) as refusal:
            await _direct_manager_write(client, action, resource_type, arguments)

        assert (refusal.value.message, refusal.value.field) == (message, field)
        _nothing_reached_the_platform(client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, resource_type, data, field",
        [pytest.param(*case, id=f"{case[0]} {case[1]} {case[3]}") for case in DIRECT_WRITES_REFUSED],
    )
    async def test_a_write_the_tool_checks_is_refused_before_the_request(
        self, action, resource_type, data, field
    ):
        client = _customer_client()
        arguments = {"resource_data": data, CUSTOMER_ID_ARGUMENTS[resource_type]: "r1"}
        with pytest.raises(ToolError) as refusal:
            await _direct_manager_write(client, action, resource_type, arguments)

        assert refusal.value.field == field
        _nothing_reached_the_platform(client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, resource_type, arguments, sent, text",
        [pytest.param(*case, id=f"{case[0]} {case[1]}") for case in TOOL_WRITES_ACCEPTED],
    )
    async def test_a_write_the_tool_accepts_sends_the_body_the_tool_sends(
        self, action, resource_type, arguments, sent, text
    ):
        client = _customer_client()
        await _direct_manager_write(client, action, resource_type, arguments)

        assert getattr(client, f"{action}_{resource_type.rstrip('s')}").await_args.args == sent

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "action, resource_type, arguments, sent, text",
        [pytest.param(*case, id=f"{case[0]} {case[1]}") for case in TOOL_WRITES_ACCEPTED],
    )
    async def test_the_tool_sends_through_the_public_send_method_of_every_manager(
        self, action, resource_type, arguments, sent, text
    ):
        send = AsyncMock(return_value={"id": "r1"})
        with patch.object(CUSTOMER_MANAGERS[resource_type], f"send_checked_{action}", send):
            await _tool_write(action, resource_type, arguments)

        send.assert_awaited_once()

    @staticmethod
    async def _direct_create(resource_type, data, **extra):
        client = _customer_client()
        manager = CUSTOMER_MANAGERS[resource_type](client)
        noun = resource_type.rstrip("s")
        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ):
            await getattr(manager, f"create_{noun}")(
                {CUSTOMER_DATA_ARGUMENTS[resource_type]: data, **extra}
            )
        return getattr(client, f"create_{noun}").await_args.args[0]

    @pytest.mark.asyncio
    async def test_a_subscriber_without_roles_is_sent_with_the_default(self):
        sent = await self._direct_create(
            "subscribers", {"email": "ada@acme.example", "organizationIds": ["o1"]}
        )

        assert sent["roles"] == list(SUBSCRIBER_ROLES)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "resource_type, data, auto_generate, field",
        [
            ("subscribers", {"email": "ada@acme.example"}, True, "organizationIds"),
            ("users", {"email": "ada.lovelace@acme.example", "lastName": "Lovelace", "roles": [DEFAULT_ROLE]}, False, "firstName"),
            ("users", {"email": "ada.lovelace@acme.example", "first_name": "Ada"}, True, "first_name"),
        ],
        ids=["subscriber without organization", "user without firstName", "user with a snake_case field"],
    )
    async def test_what_the_tool_refuses_is_refused_before_the_request(
        self, resource_type, data, auto_generate, field
    ):
        client = _customer_client()
        manager = CUSTOMER_MANAGERS[resource_type](client)
        noun = resource_type.rstrip("s")

        with patch(
            "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
            return_value=None,
        ), pytest.raises(ToolError) as refusal:
            await getattr(manager, f"create_{noun}")(
                {CUSTOMER_DATA_ARGUMENTS[resource_type]: data, "auto_generate": auto_generate}
            )

        assert refusal.value.field == field
        _nothing_reached_the_platform(client)


#: The refusal a subscriber write naming a role a subscriber cannot have gets.
SUBSCRIBER_ROLE_REFUSAL = (
    "A subscriber has only the role ROLE_API_CONSUMER. The platform ignores any other role "
    "sent for a subscriber and stores the subscriber as an API consumer, so leave "
    'resource_data.roles out or send {"roles": ["ROLE_API_CONSUMER"]}. To give a person '
    "another role, create a user instead (resource_type='users')."
)

ROLES_A_SUBSCRIBER_CANNOT_HAVE = [
    pytest.param(["ROLE_TENANT_ADMIN"], id="tenant admin"),
    pytest.param([DEFAULT_ROLE, "ROLE_TENANT_ADMIN"], id="api consumer and tenant admin"),
]

ROLES_A_SUBSCRIBER_TAKES = [
    pytest.param(ROLES_ABSENT, id="absent"),
    pytest.param(None, id="null"),
    pytest.param([], id="empty"),
    pytest.param([DEFAULT_ROLE], id="api consumer"),
]

SUBSCRIBER_CREATE = {"email": "ada@acme.example", "organizationIds": ["o1"]}


def _with_roles(data, roles):
    return dict(data) if roles is ROLES_ABSENT else {**data, "roles": roles}


async def _subscriber_update(data, *, dry_run):
    """The answer text of a manage_customers subscriber update, or its refusal, and the client it ran against."""
    tool = CustomerManagement()
    client = _customer_client()
    arguments = _customer_arguments("subscribers", data, dry_run=dry_run)
    with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client), patch(
        "src.revenium_mcp_server.tools_decomposed.customer_management.get_config_value",
        return_value=None,
    ):
        try:
            answer = await tool.handle_action("update", arguments)
        except ToolError as refusal:
            return refusal, client
    return answer[0].text, client


class TestASubscriberWriteNamingARoleItCannotHaveIsRefused:
    """BACK-7314: the platform keeps every subscriber an API consumer and answers success whatever roles a write sends."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auto_generate", [True, False], ids=["auto_generate on", "auto_generate off"])
    @pytest.mark.parametrize("roles", ROLES_A_SUBSCRIBER_CANNOT_HAVE)
    async def test_validate_the_create_dry_run_and_the_create_give_one_refusal(self, roles, auto_generate):
        data = {**SUBSCRIBER_CREATE, "roles": roles}

        validated = await _create_verdict("validate", "subscribers", data, auto_generate)
        previewed = await _create_verdict("create", "subscribers", data, auto_generate, dry_run=True)
        created = await _create_verdict("create", "subscribers", data, auto_generate)

        assert validated == previewed == created == (False, (SUBSCRIBER_ROLE_REFUSAL, "roles"))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "update"])
    @pytest.mark.parametrize("roles", ROLES_A_SUBSCRIBER_CANNOT_HAVE)
    async def test_the_update_and_its_dry_run_are_refused_before_any_request(self, roles, dry_run):
        refusal, client = await _subscriber_update({"lastName": "Lovelace", "roles": roles}, dry_run=dry_run)

        assert isinstance(refusal, ToolError)
        assert (refusal.message, refusal.field) == (SUBSCRIBER_ROLE_REFUSAL, "roles")
        _nothing_reached_the_platform(client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["create", "update"])
    @pytest.mark.parametrize("roles", ROLES_A_SUBSCRIBER_CANNOT_HAVE)
    async def test_a_direct_manager_write_gets_the_refusal_the_tool_gives(self, action, roles):
        client = _customer_client()
        data = {**SUBSCRIBER_CREATE, "roles": roles} if action == "create" else {"roles": roles}

        with pytest.raises(ToolError) as refusal:
            await _direct_manager_write(
                client, action, "subscribers", {"resource_data": data, "subscriber_id": "r1"}
            )

        assert (refusal.value.message, refusal.value.field) == (SUBSCRIBER_ROLE_REFUSAL, "roles")
        _nothing_reached_the_platform(client)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auto_generate", [True, False], ids=["auto_generate on", "auto_generate off"])
    @pytest.mark.parametrize(
        "roles",
        [DEFAULT_ROLE, [7], ["ROLE_TENANT_ADMIN", 7]],
        ids=["text", "list of numbers", "tenant admin beside a number"],
    )
    async def test_roles_that_are_not_a_list_of_role_names_keep_their_own_refusal(self, roles, auto_generate):
        data = {**SUBSCRIBER_CREATE, "roles": roles}

        accepted, (message, field) = await _create_verdict("create", "subscribers", data, auto_generate)

        assert not accepted
        assert field == "roles"
        assert message.startswith("resource_data.roles must be a list of role names given as text")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auto_generate", [True, False], ids=["auto_generate on", "auto_generate off"])
    @pytest.mark.parametrize("roles", ROLES_A_SUBSCRIBER_TAKES)
    async def test_a_create_with_no_role_or_the_subscriber_role_is_sent_with_the_subscriber_role(
        self, roles, auto_generate
    ):
        data = _with_roles(SUBSCRIBER_CREATE, roles)

        validated = await _create_verdict("validate", "subscribers", data, auto_generate)
        previewed = await _create_verdict("create", "subscribers", data, auto_generate, dry_run=True)
        _, client = await _tool_write(
            "create", "subscribers", {"resource_data": data, "auto_generate": auto_generate}
        )

        assert validated == previewed == (True, None)
        assert client.create_subscriber.await_args.args[0]["roles"] == [DEFAULT_ROLE]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "dry_run, answer",
        [(True, "DRY RUN MODE - Customer Update"), (False, "updated successfully")],
        ids=["dry run", "update"],
    )
    @pytest.mark.parametrize("roles", ROLES_A_SUBSCRIBER_TAKES)
    async def test_an_update_with_no_role_or_the_subscriber_role_is_accepted(self, roles, dry_run, answer):
        text, client = await _subscriber_update(
            _with_roles({"lastName": "Lovelace"}, roles), dry_run=dry_run
        )

        assert answer in text
        assert client.update_subscriber.await_count == (0 if dry_run else 1)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "keys",
        [pytest.param(keys, id=f"subscribers-{index}") for index, keys in enumerate(PLATFORM_RECORD_KEYS["subscribers"])],
    )
    async def test_a_subscriber_the_tool_answered_with_sent_back_whole_reaches_the_update(self, keys):
        stored = {
            **dict.fromkeys(set(keys) - {"roles"}),
            "email": "ada@acme.example",
            "subscriberId": "crm-1",
        }
        answered = customer_management.SubscriberManager(_customer_client())._enhance_subscriber_response(stored)

        _, client = await _subscriber_update({**answered, "lastName": "Renamed"}, dry_run=False)

        assert answered["roles"] == [DEFAULT_ROLE]
        assert client.update_subscriber.await_args.args[1]["lastName"] == "Renamed"


class TestAPreviewNamesTheRecordTheWriteActsOn:
    """An update or delete preview names the id of its resource_type, as the write does, not a stray one."""

    @staticmethod
    def _arguments_with_stray_ids(resource_type, **extra):
        own = CUSTOMER_ID_ARGUMENTS[resource_type]
        stray_ids = {argument: f"stray-{argument}" for argument in CUSTOMER_ID_ARGUMENTS.values()}
        return {
            "resource_type": resource_type,
            **stray_ids,
            own: "own-id",
            CUSTOMER_DATA_ARGUMENTS[resource_type]: {"phoneNumber": "555-0100"},
            **extra,
        }

    async def _answer(self, action, resource_type, *, dry_run):
        tool = CustomerManagement()
        client = _customer_client()
        noun = resource_type.rstrip("s")
        setattr(client, f"delete_{noun}", AsyncMock(return_value={"deleted": True}))
        arguments = self._arguments_with_stray_ids(resource_type, dry_run=dry_run)
        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
            answer = await tool.handle_action(action, arguments)
        return answer[0].text, getattr(client, f"{action}_{noun}")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["update", "delete"])
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    async def test_the_preview_and_the_write_name_the_same_id(self, resource_type, action):
        previewed, _ = await self._answer(action, resource_type, dry_run=True)
        written, platform_call = await self._answer(action, resource_type, dry_run=False)

        assert "own-id" in previewed
        assert "stray-" not in previewed
        assert platform_call.await_args.args[0] == "own-id"
        assert "own-id" in written


#: Every field a customer create can name, the vocabulary a "required" claim is read in.
CUSTOMER_CREATE_FIELDS = frozenset(
    field
    for table in (CUSTOMER_REQUIRED_FIELDS, CUSTOMER_OPTIONAL_FIELDS)
    for fields in table.values()
    for field in fields
)
REQUIRED_ANYWHERE = frozenset(f for fields in CUSTOMER_REQUIRED_FIELDS.values() for f in fields)
_REQUIREMENT_WORDS = re.compile(r"\brequire[ds]?(?![a-z])|\brequirement\b|\bmust\b|\bneeds?\s+\w", re.IGNORECASE)
_SERVER_FILLED = re.compile(r"automatically|auto-populated", re.IGNORECASE)
_HELP_SEGMENT_BREAK = re.compile(r"\n|(?<=[.;])\s|\",\s*\"")
_VALUE_LIST_KEY = re.compile(r"^(user|subscriber|organization|team)_(\w+)$")
_THE_PLATFORM_ENFORCES_A_ROLE = re.compile(
    r"\brole[^\n]*\b(?:api|backend|platform)\b\W+(?:\w+\W+){0,2}?(?:reject|enforce|validate)"
    r"|\b(?:api|backend|platform)\b\W+(?:\w+\W+){0,2}?(?:reject|enforce|validate)\w*[^\n]*\brole",
    re.IGNORECASE,
)
#: What every subscriber role help says once another role is refused (BACK-7314).
SUBSCRIBER_OTHER_ROLE_CLAIMS = (
    "the platform ignores any other role sent for a subscriber",
    "is refused before anything is sent",
    "create a user (resource_type='users')",
)
_TEAM_INSIDE_AN_ORGANIZATION = re.compile(
    r"\bteams?\b[^.\n]*\bwithin an organization\b"
    r"|\bteams? must belong to\b"
    r"|\borganizations?\b[^.\n]*\bcontain\w*\b[^.\n]*\b(?:teams|users)\b",
    re.IGNORECASE,
)


def _fields_named(segment):
    named = {token for token in re.findall(r"[A-Za-z_]\w*", segment) if token in CUSTOMER_CREATE_FIELDS}
    if re.search(r"\bROLE_\w+", segment):
        named.add("roles")
    return named


def _model_enum_values(model_name, field):
    from src.revenium_mcp_server.generated import hypercurrent_models

    pending = [getattr(hypercurrent_models, model_name).model_fields[field].annotation]
    while pending:
        annotation = pending.pop()
        if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
            return [member.value for member in annotation]
        pending.extend(typing.get_args(annotation))
    raise AssertionError(f"{model_name}.{field} has no enum")


def _states_a_requirement(key):
    return "requir" in str(key).lower()


def _requirement_segments(entries):
    """Each entry that states a requirement by its key, as one sentence naming the fields.

    A list of names under such a key, ``required_fields: [...]``, reads
    "required_fields: email, roles" (a list of sentences is read sentence by
    sentence already), and
    ``roles: {"required": True}`` reads "roles: required". A create schema that
    carries ``required_field_conditions`` is held to the shared tables by its own
    tests, so its ``required`` list is not read as prose here.
    """
    for key, item in entries.items():
        if _states_a_requirement(key) and "required_field_conditions" not in entries:
            if isinstance(item, (list, tuple, set)) and all(
                isinstance(leaf, str) and " " not in leaf for leaf in item
            ):
                yield f"{key}: {', '.join(item)}"
        if isinstance(item, dict) and any(
            _states_a_requirement(inner) and value for inner, value in item.items()
        ):
            yield f"{key}: required"


def _string_leaves(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        yield from _requirement_segments(value)
        for item in value.values():
            yield from _string_leaves(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _string_leaves(item)


def _as_text(value):
    """Every string a published structure carries, one per line, so a claim is read in its own sentence."""
    return "\n".join(_string_leaves(value))


def _required_claims_no_create_makes(text):
    """(fields, sentence) for each sentence of ``text`` that calls a field required no create requires."""
    for segment in _HELP_SEGMENT_BREAK.split(text):
        if not _REQUIREMENT_WORDS.search(segment) or _SERVER_FILLED.search(segment):
            continue
        stray = _fields_named(segment) - REQUIRED_ANYWHERE
        if stray:
            yield sorted(stray), segment.strip()


async def _missing_data_refusals():
    for resource_type, manager_class in CUSTOMER_MANAGERS.items():
        manager = manager_class(_customer_client())
        noun = resource_type.rstrip("s")
        for method, arguments in (
            (f"create_{noun}", {}),
            (f"update_{noun}", {}),
            (f"update_{noun}", {CUSTOMER_ID_ARGUMENTS[resource_type]: "r1"}),
        ):
            with pytest.raises(ToolError) as refusal:
                await getattr(manager, method)(arguments)
            yield f"{refusal.value.message}\n{_as_text(refusal.value.examples)}"


async def _published_customer_help():
    """(surface, text) for every piece of help the customers tool publishes."""
    tool = CustomerManagement()
    for source in CAPABILITY_SOURCES:
        capabilities = await _validator_capabilities(source)
        yield f"capabilities[{source}]", tool._format_capabilities_response(capabilities)[0].text
        yield f"capabilities dict[{source}]", _as_text(capabilities)
    for schema_discovery in (True, False):
        validator = CustomerManagement().validator
        if not schema_discovery:
            validator.schema_discovery = None
        for resource_type in (None, *CUSTOMER_TYPES):
            examples = validator.get_examples(resource_type)
            yield f"examples[{schema_discovery}, {resource_type}]", (
                tool._format_examples_response(examples)[0].text
            )
    roles = tool.validator.get_roles()
    yield "roles", tool._format_roles_response(roles)[0].text
    yield "roles dict", _as_text(roles)
    yield "agent summary", "\n".join(c.text for c in await tool._handle_get_agent_summary())
    yield "agent summary text", await tool._get_agent_summary()
    yield "quick start", _as_text(await tool._get_quick_start_guide())
    yield "input schema", _as_text(await tool._get_input_schema())
    for name, provider in (
        ("tool capability", tool._get_tool_capabilities),
        ("usage pattern", tool._get_usage_patterns),
        ("resource relationship", tool._get_resource_relationships),
    ):
        for item in await provider():
            yield name, _as_text(item)
    validation_rules = CustomerSchemaDiscovery().validation_rules["customers"]
    yield "validation rules", _as_text(validation_rules)
    async for text in _missing_data_refusals():
        yield "missing-data refusal", text


class TestEveryPublishedCustomerHelpAgreesWithTheResource:
    """Every customer help surface, prose and value lists included, matches the fields and values enforced."""

    @pytest.mark.asyncio
    async def test_no_help_calls_a_field_required_that_no_create_requires(self):
        contradictions = [
            (surface, claim)
            async for surface, text in _published_customer_help()
            for claim in _required_claims_no_create_makes(text)
        ]

        assert not contradictions

    @pytest.mark.parametrize(
        "help_text",
        [
            "Users need email and phoneNumber",
            _as_text({"required_fields": ["email", "phoneNumber"]}),
            _as_text({"validation_rules": {"phoneNumber": {"required": True}}}),
            _as_text({"phoneNumber": {"required_for": ["users"]}}),
        ],
    )
    def test_a_required_claim_in_any_published_shape_is_caught(self, help_text):
        assert [fields for fields, _ in _required_claims_no_create_makes(help_text)] == [["phoneNumber"]]

    @pytest.mark.asyncio
    async def test_no_help_calls_a_conditional_field_required_without_its_condition(self):
        conditional = {field for conditions in CUSTOMER_REQUIRED_FIELD_CONDITIONS.values() for field in conditions}
        unconditional = [
            (surface, segment.strip())
            async for surface, text in _published_customer_help()
            for segment in _HELP_SEGMENT_BREAK.split(text)
            if _REQUIREMENT_WORDS.search(segment)
            and _fields_named(segment) & conditional
            and "auto_generate" not in segment
        ]

        assert not unconditional

    @pytest.mark.asyncio
    async def test_no_help_places_a_team_or_a_user_inside_an_organization(self):
        assert "organizationId" not in CUSTOMER_FIELDS["teams"].known()
        assert "organizationIds" not in CUSTOMER_FIELDS["users"].known()

        placed = [
            (surface, match.group(0))
            async for surface, text in _published_customer_help()
            for match in _TEAM_INSIDE_AN_ORGANIZATION.finditer(text)
        ]

        assert not placed

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", CAPABILITY_SOURCES)
    async def test_every_value_list_a_capability_answer_publishes_is_a_field_the_resource_has(
        self, source
    ):
        capabilities = await _validator_capabilities(source)

        for key in capabilities:
            match = _VALUE_LIST_KEY.match(key)
            if match:
                noun, field = match.groups()
                assert field in CUSTOMER_FIELDS[f"{noun}s"].known(), (source, key)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", CAPABILITY_SOURCES)
    async def test_the_published_values_are_the_ones_the_resource_takes(self, source):
        capabilities = await _validator_capabilities(source)

        assert capabilities["user_roles"] == list(USER_ROLES), source
        assert capabilities["organization_types"] == list(ORGANIZATION_TYPES), source
        assert list(ORGANIZATION_TYPES) == _model_enum_values("OrganizationResource", "types")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", CAPABILITY_SOURCES)
    async def test_the_rendered_capabilities_list_the_shared_fields(self, source):
        text = CustomerManagement()._format_capabilities_response(
            await _validator_capabilities(source)
        )[0].text

        for resource_type in CUSTOMER_TYPES:
            section = text.split(f"### {resource_type.title()}")[-1]
            conditions = CUSTOMER_REQUIRED_FIELD_CONDITIONS[resource_type]
            listed = "**Required Fields**:\n" + "".join(
                f"- `{field}` ({conditions[field]})\n" if field in conditions else f"- `{field}`\n"
                for field in CUSTOMER_REQUIRED_FIELDS[resource_type]
            ) + "**Optional Fields**:\n" + "".join(
                f"- `{field}`\n" for field in CUSTOMER_OPTIONAL_FIELDS[resource_type]
            )
            assert listed in section, (source, resource_type)

    @pytest.mark.asyncio
    async def test_no_help_says_the_platform_rejects_a_role_it_ignores(self):
        claims = [
            (surface, segment.strip())
            async for surface, text in _published_customer_help()
            for segment in _HELP_SEGMENT_BREAK.split(text)
            if _THE_PLATFORM_ENFORCES_A_ROLE.search(segment)
        ]

        assert not claims

    @pytest.mark.parametrize(
        "help_text",
        [
            "⚠️ BACKEND RULE: API will reject any roles other than ['ROLE_API_CONSUMER']",
            "roles field can be provided but backend enforces ROLE_API_CONSUMER only",
            "Subscriber role update requested (backend will validate)",
        ],
    )
    def test_a_claim_that_the_platform_enforces_a_role_is_caught(self, help_text):
        assert _THE_PLATFORM_ENFORCES_A_ROLE.search(help_text)

    @pytest.mark.asyncio
    async def test_every_subscriber_role_help_says_another_role_is_ignored_and_refused(self):
        tool = CustomerManagement()
        subscriber_role_help = {
            "roles": tool._format_roles_response(tool.validator.get_roles())[0].text,
            "business rules": "\n".join(CUSTOMER_BUSINESS_RULES),
        }
        for source in CAPABILITY_SOURCES:
            subscriber_role_help[f"capabilities[{source}]"] = tool._format_capabilities_response(
                await _validator_capabilities(source)
            )[0].text
        with pytest.raises(ToolError) as refusal:
            await customer_management.SubscriberManager(_customer_client()).update_subscriber(
                {"subscriber_id": "r1"}
            )
        subscriber_role_help["update without data"] = _as_text(refusal.value.examples)

        silent = {
            surface: [claim for claim in SUBSCRIBER_OTHER_ROLE_CLAIMS if claim not in text]
            for surface, text in subscriber_role_help.items()
        }

        assert silent == dict.fromkeys(subscriber_role_help, [])

    def test_the_role_help_names_the_roles_the_capabilities_publish(self):
        roles = CustomerManagement().validator.get_roles()["roles_by_resource_type"]

        named = {t: {role["name"] for role in roles[t]["available_roles"]} for t in roles}

        assert named == {"users": set(USER_ROLES), "subscribers": set(SUBSCRIBER_ROLES)}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resource_type", CUSTOMER_TYPES)
    async def test_a_create_preview_shows_only_fields_the_resource_has(self, resource_type):
        tool = CustomerManagement()
        arguments = _customer_arguments(
            resource_type, CUSTOMER_REQUIRED_CREATE[resource_type], dry_run=True
        )

        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=_customer_client()):
            text = (await tool.handle_action("create", arguments))[0].text

        preview = json.JSONDecoder().raw_decode(text.split("**Resource Data:** ")[1])[0]
        CUSTOMER_FIELDS[resource_type].refuse_unknown(preview)


class TestTheCostControlHelpNamesTheRefusal:
    @pytest.mark.asyncio
    async def test_control_data_says_an_unknown_field_is_refused(self):
        schema = await CostControlsManagement()._get_input_schema()

        description = schema["properties"]["control_data"]["description"]

        assert UNKNOWN_FIELDS_NOTE in description
        assert UNKNOWN_FIELDS_NOTE not in HISTORY_FIELDS_NOTE
