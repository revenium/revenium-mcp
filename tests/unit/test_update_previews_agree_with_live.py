"""BACK-6963: an update preview refuses what the live update refuses, and accepts what it accepts.

The functional audit of 2026-12-02 found three update previews that answered a
success for a change the live update then refused: a source version change (the
platform keeps the stored version on every PUT), a usage meter type outside
NUMBER and STRING, and a subscription expiration that is not an ISO 8601 date.
Each case below runs the same arguments once as a dry run and once live. A
subscription date is refused only when it is certainly not a date-time, since the
platform states its format only as ISO 8601; it may still refuse text that passes.
"""

import json
from typing import Any, Dict, List, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.revenium_mcp_server.auth import AuthConfig
from src.revenium_mcp_server.capability_manager.discovery import CapabilityDiscovery
from src.revenium_mcp_server.client import ReveniumAPIError, ReveniumClient
from src.revenium_mcp_server.common.error_handling import ToolError
from src.revenium_mcp_server.common.subscription_create_fields import (
    SUBSCRIPTION_CREATE_UNAPPLIED_DATES,
)
from src.revenium_mcp_server.common.subscription_dates import may_be_a_date_time
from src.revenium_mcp_server.common.update_configs import refuse_source_version_change
from src.revenium_mcp_server.tools_decomposed.metering_elements_management import (
    MeteringElementsManagement,
)
from src.revenium_mcp_server.tools_decomposed.source_management import SourceManagement
from src.revenium_mcp_server.tools_decomposed.subscription_management import (
    SubscriptionHierarchyManager,
    SubscriptionManagement,
)
from tests.unit._helpers_product_hierarchy import (
    GET_CONFIG,
    make_hierarchy_manager,
    product_client,
    valid_product_data,
    valid_subscription_data,
)
from tests.unit._helpers_subscription_list import serve_subscription_list

DRY_RUN_AND_LIVE = (True, False)


async def _outcomes(run, arguments: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """Run the arguments as a dry run and live; each outcome is ("accepted", text) or ("refused", error)."""
    outcomes = []
    for dry_run in DRY_RUN_AND_LIVE:
        try:
            result = await run({**json.loads(json.dumps(arguments)), "dry_run": dry_run})
        except ToolError as refusal:
            outcomes.append(("refused", refusal))
        else:
            outcomes.append(("accepted", "\n".join(part.text for part in result)))
    return outcomes


# ---------------------------------------------------------------------------
# manage_sources: version is fixed after creation
# ---------------------------------------------------------------------------

STORED_SOURCE = {
    "id": "qx1EPzw",
    "name": "mcp-test-src",
    "description": "mcp audit source",
    "version": "2.1.0",
    "type": "STREAM",
    "owner": {"id": "1kOky78", "label": "x"},
    "team": {"id": "JMwaj9y", "label": "x"},
    "tags": [],
}


def _source_platform() -> MagicMock:
    """A platform that keeps the stored version on every source PUT, as dev does."""
    client = MagicMock()
    client.team_id = "JMwaj9y"
    client.get_source_by_id = AsyncMock(return_value=dict(STORED_SOURCE))

    async def _put(source_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        return {**STORED_SOURCE, **body, "version": STORED_SOURCE["version"]}

    client.update_source = AsyncMock(side_effect=_put)
    return client


async def _source_outcomes(source_data: Dict[str, Any]) -> Tuple[List[Tuple[str, Any]], MagicMock]:
    client = _source_platform()
    tool = SourceManagement()
    with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client), patch(
        "src.revenium_mcp_server.tools_decomposed.source_management.get_config_value",
        return_value="1kOky78",
    ):
        outcomes = await _outcomes(
            lambda arguments: tool.handle_action("update", arguments),
            {"source_id": STORED_SOURCE["id"], "source_data": source_data},
        )
    return outcomes, client


class TestSourceVersion:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("version", ["1.0", "3.0.0"])
    async def test_a_version_change_is_refused_by_the_preview_and_the_update_alike(self, version):
        outcomes, client = await _source_outcomes({"version": version})

        assert [kind for kind, _ in outcomes] == ["refused", "refused"]
        for _, refusal in outcomes:
            assert refusal.field == "source_data.version"
            assert "fixed" in refusal.message
            assert f"'{version}'" in refusal.message
            assert "'2.1.0'" in refusal.message
        assert outcomes[0][1].message == outcomes[1][1].message
        client.update_source.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_stored_version_sent_back_is_accepted_by_the_preview_and_the_update(self):
        outcomes, client = await _source_outcomes({"version": "2.1.0", "description": "x"})

        assert [kind for kind, _ in outcomes] == ["accepted", "accepted"]
        assert "DRY RUN" in outcomes[0][1]
        assert "updated successfully" in outcomes[1][1]
        client.update_source.assert_awaited_once()

    def test_a_record_read_without_a_version_does_not_refuse_one(self):
        stored = {key: value for key, value in STORED_SOURCE.items() if key != "version"}

        refuse_source_version_change(stored, {"version": "1.0.0"}, {**stored, "version": "1.0.0"})

    @pytest.mark.asyncio
    async def test_the_capability_text_says_version_is_fixed_after_creation(self):
        result = await SourceManagement().handle_action("get_capabilities", {})

        version_lines = [
            line for line in result[0].text.splitlines() if line.startswith("- `version`")
        ]
        assert any("fixed after creation" in line for line in version_lines)

    @pytest.mark.asyncio
    async def test_the_business_rules_say_version_is_fixed_after_creation(self):
        capabilities = await CapabilityDiscovery().static_capabilities("sources")

        assert any(
            "Version is fixed after creation" in rule
            for rule in capabilities["business_rules"]
        )

    @pytest.mark.asyncio
    async def test_the_business_rules_do_not_say_type_cannot_change_after_creation(self):
        """The audit's update of an API source to STREAM was stored (dev, 2026-12-02)."""
        capabilities = await CapabilityDiscovery().static_capabilities("sources")

        assert not any("Type cannot be changed" in rule for rule in capabilities["business_rules"])


# ---------------------------------------------------------------------------
# manage_usage_meters: type must be one of the create path's values
# ---------------------------------------------------------------------------

STORED_ELEMENT = {
    "id": "Agk9K3W",
    "name": "mcp-test-meter",
    "description": "mcp audit meter",
    "type": "NUMBER",
    "label": "mcp-test-meter",
}


def _element_platform() -> ReveniumClient:
    """A platform that refuses a type outside STRING and NUMBER, as dev does."""
    client = ReveniumClient(
        auth_config=AuthConfig(
            api_key="test-key-xyz",
            team_id="JMwaj9y",
            base_url="https://api.test.revenium.ai",
            timeout=5.0,
            max_retries=0,
        )
    )
    client.get_metering_element_definition_by_id = AsyncMock(  # type: ignore[method-assign]
        return_value=dict(STORED_ELEMENT)
    )

    async def _put(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        body = kwargs["data"]
        if body.get("type") not in ("STRING", "NUMBER"):
            raise ReveniumAPIError(
                f"Value '{body.get('type')}' is not valid. Allowed values: [STRING, NUMBER]",
                status_code=400,
            )
        return {**STORED_ELEMENT, **body}

    client.put = AsyncMock(side_effect=_put)  # type: ignore[method-assign]
    return client


def _capability_ucm() -> MagicMock:
    """The capability service a single-key local server validates usage meters against."""
    ucm_helper = MagicMock()
    ucm_helper.ucm.get_capabilities = AsyncMock(
        side_effect=CapabilityDiscovery().static_capabilities
    )
    return ucm_helper


def _failing_ucm() -> MagicMock:
    """A capability service that is up but cannot answer."""
    ucm_helper = MagicMock()
    ucm_helper.ucm.get_capabilities = AsyncMock(side_effect=RuntimeError("UCM down"))
    return ucm_helper


def _incomplete_ucm() -> MagicMock:
    """A capability service that answers without the usage meter fields or types."""
    ucm_helper = MagicMock()
    ucm_helper.ucm.get_capabilities = AsyncMock(return_value={"schema": {}})
    return ucm_helper


def _hosted_ucm() -> None:
    """The hosted connector never starts the capability service, so tools get no helper."""
    return None


CAPABILITY_SOURCES = pytest.mark.parametrize(
    "capability_source",
    [_capability_ucm, _hosted_ucm, _failing_ucm, _incomplete_ucm],
    ids=["local_ucm", "hosted_no_ucm", "ucm_failing", "ucm_incomplete"],
)


async def _element_outcomes(
    element_data: Dict[str, Any], capability_source=_capability_ucm, action: str = "update"
) -> Tuple[List[Tuple[str, Any]], ReveniumClient]:
    arguments = (
        {"element_id": STORED_ELEMENT["id"], "element_data": element_data}
        if action == "update"
        else {"element_data": element_data}
    )
    return await _usage_meter_outcomes(action, arguments, capability_source)


async def _usage_meter_outcomes(
    action: str, arguments: Dict[str, Any], capability_source
) -> Tuple[List[Tuple[str, Any]], ReveniumClient]:
    client = _element_platform()
    client.get_metering_element_definitions = AsyncMock(  # type: ignore[method-assign]
        return_value={"page": {"totalElements": 0}}
    )
    client.post = AsyncMock(side_effect=AssertionError("nothing may be created"))  # type: ignore[method-assign]
    tool = MeteringElementsManagement(ucm_helper=capability_source())
    with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
        outcomes = await _outcomes(
            lambda arguments: tool.handle_action(action, arguments), arguments
        )
    return outcomes, client


class TestUsageMeterType:
    @pytest.mark.asyncio
    @CAPABILITY_SOURCES
    async def test_a_type_the_create_refuses_is_refused_by_the_preview_and_the_update_alike(
        self, capability_source
    ):
        """BACK-7691: on hosted the preview said "Would update" and the platform then refused."""
        outcomes, client = await _element_outcomes({"type": "BOGUS"}, capability_source)

        assert [kind for kind, _ in outcomes] == ["refused", "refused"]
        for _, refusal in outcomes:
            assert refusal.field == "element_data.type"
            assert "Invalid type 'BOGUS'" in refusal.message
            assert "NUMBER" in refusal.message and "STRING" in refusal.message
        assert outcomes[0][1].message == outcomes[1][1].message
        client.get_metering_element_definition_by_id.assert_not_awaited()  # type: ignore[attr-defined]
        client.put.assert_not_awaited()  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    @CAPABILITY_SOURCES
    @pytest.mark.parametrize("element_data", [{"type": "STRING"}, {"description": "x"}])
    async def test_a_change_the_platform_takes_is_accepted_by_the_preview_and_the_update(
        self, element_data, capability_source
    ):
        """The audit's update of a NUMBER usage meter to STRING was stored (dev, 2026-12-02)."""
        outcomes, client = await _element_outcomes(element_data, capability_source)

        assert [kind for kind, _ in outcomes] == ["accepted", "accepted"]
        assert "DRY RUN" in outcomes[0][1]
        assert "updated successfully" in outcomes[1][1]
        client.put.assert_awaited_once()  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    @CAPABILITY_SOURCES
    async def test_a_create_with_a_type_the_platform_refuses_is_refused_before_its_preview(
        self, capability_source
    ):
        """BACK-7691: on hosted the create preview answered "Validation Successful ... Type: BOGUS"."""
        outcomes, client = await _element_outcomes(
            {"name": "mcp-test-meter-new", "type": "BOGUS"}, capability_source, action="create"
        )

        assert [kind for kind, _ in outcomes] == ["refused", "refused"]
        for _, refusal in outcomes:
            assert "Invalid type 'BOGUS'" in refusal.message
            assert "NUMBER" in refusal.message and "STRING" in refusal.message
        client.post.assert_not_awaited()  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    @CAPABILITY_SOURCES
    async def test_a_template_type_override_the_platform_refuses_is_refused_before_its_preview(
        self, capability_source
    ):
        """PR #673 review: the override passed the preview and the real call sent type BOGUS."""
        outcomes, client = await _usage_meter_outcomes(
            "create_from_template",
            {
                "template_name": "shippingCost",
                "overrides": {"name": "mcp-test-meter-new", "type": "BOGUS"},
            },
            capability_source,
        )

        assert [kind for kind, _ in outcomes] == ["refused", "refused"]
        for _, refusal in outcomes:
            assert refusal.field == "overrides"
            assert "Invalid type 'BOGUS'" in refusal.message
            assert "NUMBER" in refusal.message and "STRING" in refusal.message
        client.get_metering_element_definitions.assert_not_awaited()  # type: ignore[attr-defined]
        client.post.assert_not_awaited()  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "capability_source",
        [_hosted_ucm, _failing_ucm, _incomplete_ucm],
        ids=["hosted_no_ucm", "ucm_failing", "ucm_incomplete"],
    )
    async def test_the_capabilities_name_the_fields_without_the_capability_service(
        self, capability_source
    ):
        """BACK-7691: hosted answered "UCM capabilities are currently unavailable"."""
        tool = MeteringElementsManagement(ucm_helper=capability_source())
        text = (await tool.handle_action("get_capabilities", {}))[0].text

        assert "currently unavailable" not in text
        assert "- `name` (required)" in text
        assert "- `type` (required)" in text

    @pytest.mark.asyncio
    async def test_no_capability_text_says_type_cannot_change_after_creation(self):
        """The audit's update of a NUMBER usage meter to STRING was stored (dev, 2026-12-02)."""
        tool = MeteringElementsManagement(ucm_helper=_capability_ucm())
        text = (await tool.handle_action("get_capabilities", {}))[0].text
        capabilities = await CapabilityDiscovery().static_capabilities("metering_elements")

        assert "Type cannot be changed" not in text
        assert not any("Type cannot be changed" in note for note in capabilities["api_notes"])


# ---------------------------------------------------------------------------
# manage_subscriptions: a date field must be text in an ISO 8601 layout
# ---------------------------------------------------------------------------

SUBSCRIPTION_DATE_FIELDS = ("expiration", "start", "periodStart", "periodEnd", "trialEnd")

STORED_SUBSCRIPTION = {
    "id": "3Byw9qQ",
    "name": "mcp-test-sub",
    "clientEmailAddress": "billing@example.com",
    "client": {"id": "1kOky78", "label": "billing@example.com"},
    "organization": {"id": "OQNBA6J", "label": "x"},
    "product": {"id": "jM7k9yK", "label": "x"},
    "credentials": [],
    "namedOrganizations": [],
    "expiration": None,
    "start": "2026-12-02T19:50:45.624Z",
    "periodStart": "2026-12-02T19:50:45.624Z",
    "periodEnd": "2027-01-02T20:00:00Z",
    "trialEnd": None,
}

NOT_A_DATE_TIME = ["not-a-date", "12/31/2027", "tomorrow", "2027/01/01", {}, ["2027-01-01"], True]

# Each is an ISO 8601 or RFC 3339 form the platform's parser was not observed to refuse.
ISO_8601_LAYOUTS = [
    "2027-01-01T00:00:00Z",
    "2027-01-01T00:00:00.000+02:00",
    "2027-01-01T00:00:00.123456789Z",
    "2027-01-01t00:00:00z",
    "2027-01-01 00:00:00Z",
    "20270101T000000Z",
    "2027-01-01",
    "2027-001",
    "2027-W01-1",
    "2027-12-31T23:59:60Z",
    " 2027-01-01T00:00:00Z ",
]


def _subscription_platform() -> MagicMock:
    """A platform that refuses a date it cannot read, as dev does, naming no field."""
    client = MagicMock()
    client.team_id = "JMwaj9y"
    client.get_subscription_by_id = AsyncMock(return_value=dict(STORED_SUBSCRIPTION))
    serve_subscription_list(client, [STORED_SUBSCRIPTION])
    client.create_subscription = AsyncMock(return_value={"id": "new"})
    client.get_product_by_id = AsyncMock(return_value={"id": "jM7k9yK"})

    async def _put(subscription_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        for field in SUBSCRIPTION_DATE_FIELDS:
            if body.get(field) == "not-a-date":
                raise ReveniumAPIError(
                    "Invalid date format: not-a-date - Expected ISO 8601 format "
                    "(e.g., 2025-01-01T00:00:00Z)",
                    status_code=400,
                )
        return {**STORED_SUBSCRIPTION, **body}

    client.update_subscription = AsyncMock(side_effect=_put)
    return client


async def _subscription_outcomes(
    subscription_data: Dict[str, Any],
) -> Tuple[List[Tuple[str, Any]], MagicMock]:
    client = _subscription_platform()
    tool = SubscriptionManagement()
    with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
        outcomes = await _outcomes(
            lambda arguments: tool.handle_action("update", arguments),
            {"subscription_id": STORED_SUBSCRIPTION["id"], "subscription_data": subscription_data},
        )
    return outcomes, client


def _assert_refused_alike_naming(outcomes: List[Tuple[str, Any]], field: str) -> None:
    assert [kind for kind, _ in outcomes] == ["refused", "refused"]
    for _, refusal in outcomes:
        assert refusal.field == field
        assert f"`{field}`" in refusal.message
        assert "ISO 8601" in refusal.message
    assert outcomes[0][1].message == outcomes[1][1].message


class TestTheDateCheckIsASupersetOfIso8601:
    @pytest.mark.parametrize(
        "text",
        ["2027-01-01Z", "2027-01-01+01:00", "20270101Z", "20270101+0100", "+0020270-01-01"],
    )
    def test_a_date_with_an_offset_and_no_time_or_an_expanded_year_passes(self, text):
        assert may_be_a_date_time(text)

    @pytest.mark.parametrize("text", ["1234", "999999999", "2027Z"])
    def test_any_run_of_four_or_more_digits_passes_with_or_without_an_offset(self, text):
        assert may_be_a_date_time(text)

    @pytest.mark.parametrize(
        "text", ["2027-01-01+01:00:30", "2027-01-01T10:00:00-05:30:15", "20270101T1000+013015"]
    )
    def test_an_offset_with_seconds_passes(self, text):
        assert may_be_a_date_time(text)


class TestSubscriptionUpdateDates:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("field", SUBSCRIPTION_DATE_FIELDS)
    async def test_a_date_that_is_not_a_date_is_refused_by_the_preview_and_the_update_alike(
        self, field
    ):
        outcomes, client = await _subscription_outcomes({field: "not-a-date"})

        _assert_refused_alike_naming(outcomes, field)
        assert "not-a-date" in outcomes[0][1].message
        client.get_subscription_by_id.assert_not_awaited()
        client.update_subscription.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", NOT_A_DATE_TIME)
    async def test_a_value_in_no_iso_8601_layout_is_refused_before_the_read(self, value):
        outcomes, client = await _subscription_outcomes({"expiration": value})

        _assert_refused_alike_naming(outcomes, "expiration")
        client.get_subscription_by_id.assert_not_awaited()
        client.update_subscription.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field", SUBSCRIPTION_DATE_FIELDS)
    @pytest.mark.parametrize("value", [*ISO_8601_LAYOUTS, None, "", "  ", 1798761600, 1.5])
    async def test_a_value_that_may_be_a_date_is_left_to_the_platform_by_the_preview_and_the_update(
        self, field, value
    ):
        outcomes, client = await _subscription_outcomes({field: value})

        assert [kind for kind, _ in outcomes] == ["accepted", "accepted"]
        assert "DRY RUN" in outcomes[0][1]
        assert "updated successfully" in outcomes[1][1]
        sent = client.update_subscription.await_args.args[1]
        assert sent[field] == value


CREATE_DATES_CHECKED_ONLY_FOR_FORMAT = tuple(
    field for field in SUBSCRIPTION_DATE_FIELDS if field not in SUBSCRIPTION_CREATE_UNAPPLIED_DATES
)


async def _create_with_subscription_refusal(
    subscription_fields: Dict[str, Any],
) -> Tuple[ToolError, MagicMock, Any]:
    client = product_client()
    manager = make_hierarchy_manager(client)
    with patch(GET_CONFIG, return_value="owner_123"), pytest.raises(ToolError) as refusal:
        await manager.create_with_subscription(
            {
                "product_data": valid_product_data(),
                "subscription_data": {**valid_subscription_data(), **subscription_fields},
            }
        )
    return refusal.value, client, manager


async def _subscription_create_refusal(subscription_fields: Dict[str, Any]) -> ToolError:
    tool = SubscriptionManagement()
    with patch.object(
        tool, "get_client", new_callable=AsyncMock, return_value=_subscription_platform()
    ), pytest.raises(ToolError) as refusal:
        await tool.handle_action(
            "create",
            {
                "subscription_data": {
                    "name": "mcp-test-sub",
                    "product_id": "jM7k9yK",
                    "clientEmailAddress": "billing@example.com",
                    **subscription_fields,
                },
                "dry_run": False,
            },
        )
    return refusal.value


def _assert_nothing_read_or_written(client: MagicMock, manager: Any) -> None:
    manager.validator.validate_hierarchy_operation.assert_not_awaited()
    client.get_sources.assert_not_awaited()
    client.get_metering_element_definitions.assert_not_awaited()
    client.get_organizations.assert_not_awaited()
    client.get_organization_by_id.assert_not_awaited()
    client.create_product.assert_not_awaited()
    client.create_subscription.assert_not_awaited()


class TestSubscriptionCreateDates:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("auto_generate", [True, False])
    @pytest.mark.parametrize("field", CREATE_DATES_CHECKED_ONLY_FOR_FORMAT)
    async def test_a_create_and_its_preview_refuse_a_date_that_is_not_a_date_alike(
        self, field, auto_generate
    ):
        client = _subscription_platform()
        tool = SubscriptionManagement()
        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
            outcomes = await _outcomes(
                lambda arguments: tool.handle_action("create", arguments),
                {
                    "subscription_data": {
                        "name": "mcp-test-sub",
                        "product_id": "jM7k9yK",
                        "clientEmailAddress": "billing@example.com",
                        field: "not-a-date",
                    },
                    "auto_generate": auto_generate,
                },
            )

        _assert_refused_alike_naming(outcomes, field)
        assert "nothing was created" in outcomes[0][1].message
        client.create_subscription.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_validate_refuses_a_date_that_is_not_a_date(self):
        client = _subscription_platform()
        tool = SubscriptionManagement()
        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
            with pytest.raises(ToolError) as refusal:
                await tool.handle_action(
                    "validate",
                    {
                        "subscription_data": {
                            "name": "mcp-test-sub",
                            "product_id": "jM7k9yK",
                            "clientEmailAddress": "billing@example.com",
                            "expiration": {},
                        }
                    },
                )

        assert refusal.value.field == "expiration"

    @pytest.mark.asyncio
    async def test_create_with_credentials_refuses_a_date_that_is_not_a_date(self):
        client = _subscription_platform()

        with pytest.raises(ToolError) as refusal:
            await SubscriptionHierarchyManager(client).create_with_credentials(
                {
                    "subscription_data": {
                        "name": "mcp-test-sub",
                        "product_id": "jM7k9yK",
                        "clientEmailAddress": "billing@example.com",
                        "expiration": "not-a-date",
                    },
                    "credentials_data": {"label": "k", "externalId": "x", "externalSecret": "y"},
                }
            )

        assert refusal.value.field == "expiration"
        client.create_subscription.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field", CREATE_DATES_CHECKED_ONLY_FOR_FORMAT)
    async def test_create_with_subscription_refuses_a_date_that_is_not_a_date_before_any_lookup(
        self, field
    ):
        refusal, client, manager = await _create_with_subscription_refusal({field: "12/31/2027"})

        assert refusal.field == field
        assert "nothing was created" in refusal.message
        _assert_nothing_read_or_written(client, manager)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field", SUBSCRIPTION_CREATE_UNAPPLIED_DATES)
    async def test_create_with_subscription_refuses_a_date_the_platform_ignores_as_the_create_does(
        self, field
    ):
        requested = {field: "2027-01-01T00:00:00Z"}
        refusal, client, manager = await _create_with_subscription_refusal(requested)
        create_refusal = await _subscription_create_refusal(requested)

        assert refusal.field == field
        assert "Requested date not applied" in refusal.message
        assert refusal.message == create_refusal.message
        _assert_nothing_read_or_written(client, manager)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("expiration", ["2027-01-01T00:00:00Z", "2027-01-01", None])
    async def test_a_create_preview_leaves_a_date_that_may_be_one_to_the_platform(self, expiration):
        client = _subscription_platform()
        tool = SubscriptionManagement()
        with patch.object(tool, "get_client", new_callable=AsyncMock, return_value=client):
            result = await tool.handle_action(
                "create",
                {
                    "subscription_data": {
                        "name": "mcp-test-sub",
                        "product_id": "jM7k9yK",
                        "clientEmailAddress": "billing@example.com",
                        "expiration": expiration,
                    },
                    "auto_generate": False,
                    "dry_run": True,
                },
            )

        assert "Dry Run Preview" in result[0].text
