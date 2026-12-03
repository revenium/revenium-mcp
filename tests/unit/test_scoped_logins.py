"""BACK-6120: what a Member or Department Admin gets through the hosted (clerk) server.

Each call runs the way a hosted tool call does: the Clerk claims go through
TenantContextMiddleware, the caller's /users/me answer gives their access, and
the tool runs through standardized_tool_execution. The platform is a recorder
of the requests sent on the wire, so every test also states what never left
the server; the sign-in's own /users/me lookup is not part of the call.
"""
from __future__ import annotations

import ast
import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import httpx
import pytest
from mcp.types import TextContent

from src.revenium_mcp_server.auth import AuthConfig
from src.revenium_mcp_server.auth.caller_profile import CallerProfileLookup
from src.revenium_mcp_server.auth.caller_scope import CallerScope, ScopedLogin, ScopeKind
from src.revenium_mcp_server.auth.claims_middleware import TenantContextMiddleware
from src.revenium_mcp_server.auth.credential_refusals import evicting_refused_keys
from src.revenium_mcp_server.auth import scoped_login_refusal as refusal_module
from src.revenium_mcp_server.auth.scoped_caller_policy import (
    ACTIONS_OPEN_TO,
    refuses_request,
)
from src.revenium_mcp_server.auth.scoped_login_refusal import ScopedLoginRefused
from src.revenium_mcp_server.auth.tenant_resolver import ClerkTenantResolver
from src.revenium_mcp_server.capability_manager.integration_service import (
    ucm_integration_service,
)
from src.revenium_mcp_server import client as client_module
from src.revenium_mcp_server import tool_error as tool_error_module
from src.revenium_mcp_server.client import ReveniumAPIError, ReveniumClient
from src.revenium_mcp_server.common.called_tool import serving_call_to
from src.revenium_mcp_server.common.error_handling import ToolError
from src.revenium_mcp_server.common.team_scope_error import TeamScopeForbiddenError
from src.revenium_mcp_server.common.tool_execution import standardized_tool_execution
from src.revenium_mcp_server.common.tool_surface import domain_for
from src.revenium_mcp_server.config_store import get_config_store
from src.revenium_mcp_server.tools_decomposed.tool_registry import _get_tool_class

TEAM = "a91XJp"
PLATFORM = "https://platform.test"
PLATFORM_HOST = httpx.URL(PLATFORM).host
APP = "https://app.scoped.test"
API = "/profitstream/v2/api"
USERS_ME = f"{API}/users/me"
ANALYTICS = "/api/v2/analytics"
USER_COSTS = f"{ANALYTICS}/cost-by-user-aggregated"
DEPARTMENT_COSTS = f"{ANALYTICS}/cost-by-department-aggregated"

MEMBER = ScopedLogin.MEMBER
DEPARTMENT_ADMIN = ScopedLogin.DEPARTMENT_ADMIN

Sent = List[Tuple[str, str]]
Answer = Tuple[int, Dict[str, Any]]

SLACK_CONFIGURATION = "slack_1"
SLACK_LOOKUP = ("GET", f"{API}/configurations/slack/{SLACK_CONFIGURATION}")


def _access(kind: str, departments: Tuple[int, ...] = ()) -> List[Dict[str, Any]]:
    return [
        {"teamId": TEAM, "kind": kind, "departmentIds": list(departments), "emails": ["ash@acme.test"]}
    ]


PROFILES: Dict[Optional[ScopedLogin], Dict[str, Any]] = {
    MEMBER: {"roles": ["ROLE_MEMBER"], "access": _access("SELF")},
    DEPARTMENT_ADMIN: {"roles": ["ROLE_MEMBER"], "access": _access("DEPARTMENTS", (253,))},
    None: {"roles": ["ROLE_TENANT_ADMIN"], "access": _access("TEAM")},
}

STORED_RECORD = {
    "id": "rec_1",
    "name": "Engineering budget",
    "metricType": "TOTAL_COST",
    "hardLimit": 1000,
    "windowType": "MONTHLY",
    "action": "WARN",
    "enabled": True,
    "content": [],
    "totalElements": 0,
    "totalPages": 0,
    "number": 0,
    "size": 20,
    "historyStartsAt": None,
    "slackConfigurations": [SLACK_CONFIGURATION],
}


def _closed_to(login: ScopedLogin, requests: List[Tuple[str, str, bool]]) -> Sent:
    return [
        (method, path)
        for method, path, sent_to_platform in requests
        if refuses_request(login, method, path, sent_to_platform=sent_to_platform)
    ]


class FakePlatform:
    """Answers every request of the test's own thread, and records it.

    Configuration discovery started at import runs on its own thread; it is not
    part of the call, so it goes to the real (socket-blocked) client.
    """

    def __init__(self) -> None:
        self.sent: Sent = []
        self.sent_to_hosts: List[Tuple[str, str, bool]] = []
        self.attempted: List[Tuple[str, str, bool]] = []
        self.profile: Dict[str, Any] = PROFILES[None]
        self.refused_paths: Dict[str, Dict[str, Any]] = {}
        self.answers_in_turn: Dict[str, List[Answer]] = {}
        self.authorizations: List[Optional[str]] = []

    def attempt(self, method: str, endpoint: str, sent_to_platform: bool) -> None:
        """Note a request the client is about to send or refuse; the platform never sees a refused one."""
        self.attempted.append((method.upper(), endpoint.split("?")[0], sent_to_platform))

    def closed_attempts(self, login: ScopedLogin) -> Sent:
        return _closed_to(login, self.attempted)

    def closed_sends(self, login: ScopedLogin) -> Sent:
        """The closed requests that reached the wire, whichever path sent them."""
        return _closed_to(login, self.sent_to_hosts)

    def forget_requests(self) -> None:
        self.sent.clear()
        self.sent_to_hosts.clear()
        self.attempted.clear()
        self.authorizations.clear()

    def answer(self, method: str, url: Any, headers: Optional[Dict[str, str]] = None) -> httpx.Response:
        wire = httpx.Request(method, url)
        path = wire.url.raw_path.decode().split("?")[0]
        self.sent.append((method.upper(), path))
        self.authorizations.append((headers or {}).get("Authorization"))
        self.sent_to_hosts.append((method.upper(), path, wire.url.host == PLATFORM_HOST))
        turns = self.answers_in_turn.get(path)
        if turns:
            status, body = turns.pop(0) if len(turns) > 1 else turns[0]
            if isinstance(body, dict) and "detail" in body:
                return httpx.Response(
                    status,
                    content=json.dumps(body),
                    headers={"content-type": "application/problem+json"},
                    request=wire,
                )
            return httpx.Response(status, json=body, request=wire)
        if path in self.refused_paths:
            return httpx.Response(403, json=self.refused_paths[path], request=wire)
        if path == USERS_ME:
            return httpx.Response(200, json={"id": "usr_1", "label": "ash@acme.test", **self.profile}, request=wire)
        return httpx.Response(200, json=STORED_RECORD, request=wire)


@pytest.fixture
def platform(monkeypatch) -> FakePlatform:
    for name in ("REVENIUM_API_KEY", "REVENIUM_TEAM_ID", "REVENIUM_TENANT_ID", "REVENIUM_OWNER_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AUTH_MODE", "clerk")
    monkeypatch.setenv("REVENIUM_BASE_URL", PLATFORM)
    monkeypatch.setenv("REVENIUM_APP_BASE_URL", APP)
    get_config_store().clear_cache()

    fake = FakePlatform()
    test_thread = threading.get_ident()
    real_request = httpx.AsyncClient.request

    async def record(self, method, url, *args, **kwargs):
        if threading.get_ident() != test_thread:
            return await real_request(self, method, url, *args, **kwargs)
        return fake.answer(method, url, kwargs.get("headers"))

    monkeypatch.setattr(httpx.AsyncClient, "request", record)

    def attempt(login, method, endpoint, *, sent_to_platform=True):
        if threading.get_ident() == test_thread:
            fake.attempt(method, endpoint, sent_to_platform)
        return refuses_request(login, method, endpoint, sent_to_platform=sent_to_platform)

    monkeypatch.setattr(client_module, "refuses_request", attempt)
    monkeypatch.setattr(ucm_integration_service, "_initialized", False)
    monkeypatch.setattr(ucm_integration_service, "ucm", None)
    yield fake
    get_config_store().clear_cache()


async def call_as(
    platform: FakePlatform,
    login: Optional[ScopedLogin],
    tool: str,
    action: str,
    **arguments: Any,
) -> str:
    """Run one hosted tool call signed in as ``login`` (None: a whole-team admin), returning its text."""
    platform.profile = PROFILES[login]
    domain = domain_for(tool)
    claims = {"sub": "user_clerk_sub", "revenium_team_id": TEAM, "tenant_id": "tenant_1"}
    access = MagicMock(claims=claims, token="clerk.jwt.value")

    async def run(_context: Any) -> Any:
        platform.forget_requests()
        with serving_call_to(tool):
            return await standardized_tool_execution(
                tool_name=domain.key,
                action=action,
                arguments={"action": action, **arguments},
                tool_class=_get_tool_class(domain.key),
            )

    middleware = TenantContextMiddleware(ClerkTenantResolver(), CallerProfileLookup())
    with patch(
        "src.revenium_mcp_server.auth.claims_middleware.get_access_token", return_value=access
    ):
        result = await middleware.on_call_tool(MagicMock(), run)
    return "\n".join(getattr(item, "text", "") for item in result)


async def refusal_as(
    platform: FakePlatform, login: Optional[ScopedLogin], tool: str, action: str, **arguments: Any
) -> str:
    with pytest.raises(ToolError) as refused:
        await call_as(platform, login, tool, action, **arguments)
    return refused.value.message


OPEN_ACTION_ARGUMENTS: Dict[Tuple[str, str], List[Dict[str, Any]]] = {
    ("get_cost_controls", "list"): [{}],
    ("get_cost_controls", "get"): [{"control_id": "cc_1"}],
    ("get_cost_controls", "get_changes_summary"): [{"control_id": "cc_1"}],
    ("get_cost_controls", "get_enforcement_rules"): [{}],
    ("get_cost_controls", "list_enforcement_events"): [{}],
    ("get_cost_controls", "get_enforcement_events_summary"): [{}],
    ("get_cost_controls", "get_enforcement_events_history"): [{}],
    ("get_cost_controls", "get_enforcement_events_affected"): [{}],
    ("get_customers", "get_coding_assistant_billing_settings"): [{"team_id": TEAM}],
    ("system_diagnostics", "get_usage_billing"): [{}],
    ("manage_cost_controls", "create"): [
        {
            "control_data": {
                "name": "Engineering budget",
                "metricType": "TOTAL_COST",
                "hardLimit": 1000,
                "windowType": "MONTHLY",
                "action": "WARN",
            }
        }
    ],
    ("manage_cost_controls", "update"): [
        {"control_id": "cc_1", "control_data": {"hardLimit": 2000}},
        {"control_id": "cc_1", "control_data": {"action": "BLOCK"}},
    ],
    ("manage_cost_controls", "delete"): [{"control_id": "cc_1"}],
    ("get_alerts", "list"): [{"resource_type": "anomalies"}, {"resource_type": "alerts"}],
    ("get_alerts", "get"): [
        {"resource_type": "anomalies", "anomaly_id": "an_1"},
        {"resource_type": "alerts", "alert_id": "al_1"},
    ],
    ("get_alerts", "query"): [{"resource_type": "anomalies"}, {"resource_type": "alerts"}],
    ("get_alerts", "get_status"): [{}],
    ("get_alerts", "get_changes_summary"): [{"anomaly_id": "an_1"}],
    ("get_business_analytics", "get_user_costs"): [
        {"period": "SEVEN_DAYS"},
        {
            "start_date": "2026-10-01",
            "end_date": "2026-10-31",
            "filters": {"users": ["ash@acme.test"], "providers": ["anthropic"]},
            "page": 1,
            "size": 10,
            "top_models_per_user": 3,
        },
    ],
    ("get_business_analytics", "get_department_costs"): [
        {"period": "THIRTY_DAYS"},
        {"period": "SEVEN_DAYS", "filters": {"models": ["claude-opus"]}, "page": 0, "size": 5},
    ],
}

OPEN_CALLS = [
    (login, tool, action, arguments)
    for login, tools in ACTIONS_OPEN_TO.items()
    for tool, actions in tools.items()
    for action in actions
    for arguments in OPEN_ACTION_ARGUMENTS.get((tool, action), [])
]


def closed_lookups_the_answer_states(tool: str, action: str, arguments: Dict[str, Any]) -> Sent:
    """The closed requests an open action attempts and names in its answer as not available.

    An anomaly's Slack channels are read from the Slack configurations, which the
    platform closes to a Department Admin; the anomaly itself is open to them.
    """
    if (tool, action, arguments.get("resource_type")) == ("get_alerts", "get", "anomalies"):
        return [SLACK_LOOKUP]
    return []


def test_every_action_declared_open_has_a_call_below():
    declared = {(tool, action) for tools in ACTIONS_OPEN_TO.values() for tool, actions in tools.items() for action in actions}

    assert declared == set(OPEN_ACTION_ARGUMENTS)


def test_a_department_admin_may_run_every_action_open_to_a_member():
    for tool, actions in ACTIONS_OPEN_TO[MEMBER].items():
        assert set(actions) <= set(ACTIONS_OPEN_TO[DEPARTMENT_ADMIN][tool])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "login, tool, action, arguments",
    OPEN_CALLS,
    ids=[f"{login.name}-{tool}-{action}-{index}" for index, (login, tool, action, _) in enumerate(OPEN_CALLS)],
)
async def test_an_action_declared_open_attempts_only_requests_the_platform_opens_to_that_login(
    platform, login, tool, action, arguments
):
    text = await call_as(platform, login, tool, action, **arguments)

    assert platform.sent, "an action declared open must read or write the platform"
    stated = closed_lookups_the_answer_states(tool, action, arguments)
    assert platform.closed_attempts(login) == stated
    assert platform.closed_sends(login) == []
    if stated:
        assert f"not available to a {login.value} login" in text


@pytest.mark.asyncio
async def test_a_closed_request_an_open_action_swallows_is_seen_and_stated(platform, monkeypatch):
    async def lookup_then_swallow(tool: Any, _action: str, _arguments: Any, ctx: Any = None) -> List[Any]:
        client = await tool.get_client(ctx=ctx)
        try:
            await client.get(f"{API}/products")
        except ToolError:
            pass
        return [TextContent(type="text", text="No budgets yet.")]

    monkeypatch.setattr(_get_tool_class("manage_cost_controls"), "handle_action", lookup_then_swallow)

    text = await call_as(platform, MEMBER, "get_cost_controls", "list")

    assert set(platform.closed_attempts(MEMBER)) == {("GET", f"{API}/products")}
    assert ("GET", f"{API}/products") not in platform.sent
    assert "No budgets yet." in text
    assert (
        f"This answer is incomplete. Part of get_cost_controls(action='list') needs GET {API}/products, "
        "which is not available to a Member login."
    ) in text


@pytest.mark.asyncio
async def test_an_open_action_that_fails_for_its_own_reason_after_a_swallowed_refusal_states_both(
    platform, monkeypatch
):
    async def swallow_then_fail(tool: Any, _action: str, _arguments: Any, ctx: Any = None) -> List[Any]:
        client = await tool.get_client(ctx=ctx)
        try:
            await client.get(f"{API}/products")
        except ToolError:
            pass
        raise ToolError("The budget list could not be built.")

    monkeypatch.setattr(_get_tool_class("manage_cost_controls"), "handle_action", swallow_then_fail)

    message = await refusal_as(platform, MEMBER, "get_cost_controls", "list")

    assert "The budget list could not be built." in message
    assert (
        f"Part of get_cost_controls(action='list') needs GET {API}/products, "
        "which is not available to a Member login."
    ) in message


@pytest.mark.asyncio
async def test_an_open_action_whose_failure_comes_from_a_refusal_answers_with_the_refusal(
    platform, monkeypatch
):
    async def fail_on_the_refusal(tool: Any, _action: str, _arguments: Any, ctx: Any = None) -> List[Any]:
        client = await tool.get_client(ctx=ctx)
        try:
            await client.get(f"{API}/products")
        except ToolError as refusal:
            raise ToolError("No products to price the budgets with.") from refusal
        return []

    monkeypatch.setattr(_get_tool_class("manage_cost_controls"), "handle_action", fail_on_the_refusal)

    message = await refusal_as(platform, MEMBER, "get_cost_controls", "list")

    assert message.startswith(
        f"Part of get_cost_controls(action='list') needs GET {API}/products, "
        "which is not available to a Member login."
    )


@pytest.mark.asyncio
async def test_a_mistyped_action_gets_the_tools_own_unknown_action_error_for_a_scoped_login(platform):
    message = await refusal_as(platform, MEMBER, "get_cost_controls", "lsit")

    assert message.startswith("Unknown action 'lsit'")
    assert "not available to a Member login" not in message
    assert "action='lsit'" not in message
    assert platform.sent == []


@pytest.mark.asyncio
async def test_a_department_admin_sees_an_anomaly_with_its_slack_channels_stated_as_not_available(
    platform,
):
    text = await call_as(
        platform, DEPARTMENT_ADMIN, "get_alerts", "get", resource_type="anomalies", anomaly_id="an_1"
    )

    assert "Engineering budget" in text
    assert (
        f"Configuration ID: {SLACK_CONFIGURATION} (channel details are not available "
        "to a Department Admin login)"
    ) in text
    assert "Details unavailable" not in text
    assert "incomplete" not in text
    assert SLACK_LOOKUP not in platform.sent


@pytest.mark.asyncio
async def test_a_refusal_on_a_later_page_of_an_open_read_is_stated_in_the_answer(platform):
    platform.answers_in_turn[f"{API}/sources/ai/anomaly"] = [
        (
            200,
            {
                "_embedded": {"anomalies": [{"id": "an_1", "name": "Spend spike", "enabled": True}]},
                "page": {"totalElements": 2, "totalPages": 2, "number": 0, "size": 50},
            },
        ),
        (403, {"status": 403, "error": "Forbidden"}),
    ]

    text = await call_as(platform, DEPARTMENT_ADMIN, "get_alerts", "get_status")

    assert "Spend spike" in text
    assert "Partial" in text
    assert "This answer is incomplete." in text
    assert "Revenium refused get_alerts(action='get_status') for your Department Admin login" in text
    assert f"{APP}/my-department" in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action, arguments",
    [
        ("create", OPEN_ACTION_ARGUMENTS[("manage_cost_controls", "create")][0]),
        ("update", {"control_id": "cc_1", "control_data": {"hardLimit": 2000}}),
        ("delete", {"control_id": "cc_1"}),
    ],
)
async def test_a_member_is_refused_the_department_admin_writes_before_anything_is_sent(
    platform, action, arguments
):
    message = await refusal_as(platform, MEMBER, "manage_cost_controls", action, **arguments)

    assert f"manage_cost_controls(action='{action}') is not available to a Member login" in message
    assert platform.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action, arguments",
    [
        ("list", {"resource_type": "anomalies"}),
        ("get", {"resource_type": "alerts", "alert_id": "al_1"}),
    ],
)
async def test_a_member_is_refused_the_department_admin_alert_reads_without_sending_a_closed_request(
    platform, action, arguments
):
    message = await refusal_as(platform, MEMBER, "get_alerts", action, **arguments)

    assert f"get_alerts(action='{action}') is not available to a Member login" in message
    assert [request for request in platform.sent if refuses_request(MEMBER, *request)] == []


USAGE_BY_USER = {
    "_embedded": {
        "items": [
            {
                "groupName": "ash@acme.test",
                "metrics": [
                    {"metricType": "COST_METRIC_BY_USER", "metricResult": 12.5},
                    {"metricType": "REQUEST_METRIC_BY_USER", "metricResult": 40},
                    {"metricType": "TOKEN_METRIC_BY_USER", "metricResult": 9000},
                ],
            }
        ]
    },
    "page": {"number": 0, "size": 100, "totalElements": 1, "totalPages": 1},
}

USAGE_BY_DEPARTMENT = {
    "_embedded": {
        "items": [
            {
                "departmentId": "k5jYw2",
                "groupName": "Engineering",
                "parentDepartmentId": None,
                "metrics": [
                    {"metricType": "COST_METRIC_BY_DEPARTMENT", "metricResult": 120.4},
                    {"metricType": "REQUEST_METRIC_BY_DEPARTMENT", "metricResult": 310},
                    {"metricType": "TOKEN_METRIC_BY_DEPARTMENT", "metricResult": 9100000},
                ],
            }
        ]
    },
    "departmentSetup": {"status": "READY", "message": None, "setupUrl": None},
    "period": {"start": "2026-10-25T00:00:00.000Z", "end": "2026-11-24T00:00:00.000Z"},
    "page": {"number": 0, "size": 20, "totalElements": 1, "totalPages": 1},
}

def oversized_reach_problem(path, detail):
    """The RFC 7807 body isotope answers when a Department Admin's departments are too large."""
    return {
        "type": "about:blank",
        "title": "Department Too Large",
        "status": 422,
        "detail": detail,
        "instance": f"{APP}{path}?teamId=team-1&users=bo%40corp.com",
        "code": "DEPARTMENT_TOO_LARGE",
    }


USAGE_READS = [
    ("get_user_costs", USER_COSTS, USAGE_BY_USER, "ash@acme.test"),
    ("get_department_costs", DEPARTMENT_COSTS, USAGE_BY_DEPARTMENT, "Engineering"),
]

USAGE_REACH = {
    MEMBER: "your own usage",
    DEPARTMENT_ADMIN: "the departments you are named on and your own usage",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("login", [MEMBER, DEPARTMENT_ADMIN])
@pytest.mark.parametrize("action, path, report, row", USAGE_READS)
async def test_a_scoped_login_reads_its_usage_with_one_request_to_the_analytics_host(
    platform, login, action, path, report, row
):
    platform.answers_in_turn[path] = [(200, report)]

    text = await call_as(platform, login, "get_business_analytics", action, period="THIRTY_DAYS")

    assert platform.sent_to_hosts == [("GET", path, False)]
    assert platform.authorizations == ["Bearer clerk.jwt.value"]
    assert row in text
    assert (
        f"These figures cover only {USAGE_REACH[login]}, the reach of your {login.value} login, "
        "not the whole team. A person outside it is answered with no rows, not an error."
    ) in text
    assert "not available" not in text
    assert "incomplete" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("action, path, report, row", USAGE_READS)
async def test_a_whole_team_caller_reads_usage_without_a_reach_note(platform, action, path, report, row):
    platform.answers_in_turn[path] = [(200, report)]

    text = await call_as(platform, None, "get_business_analytics", action, period="THIRTY_DAYS")

    assert platform.sent_to_hosts == [("GET", path, False)]
    assert row in text
    assert "These figures cover only" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("login", [MEMBER, DEPARTMENT_ADMIN])
@pytest.mark.parametrize("action", ["get_user_costs", "get_department_costs"])
async def test_a_usage_window_longer_than_the_analytics_host_answers_is_refused_before_sending(
    platform, login, action
):
    message = await refusal_as(
        platform, login, "get_business_analytics", action, start_date="2025-01-01", end_date="2026-06-30"
    )

    assert "at most 366" in message
    assert platform.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("action, path, report, row", USAGE_READS)
async def test_a_department_admin_whose_departments_are_too_large_is_told_so_and_where_to_look(
    platform, action, path, report, row
):
    reason = "The departments you administer hold too many people for this report."
    platform.answers_in_turn[path] = [(422, oversized_reach_problem(path, reason))]

    message = await refusal_as(
        platform, DEPARTMENT_ADMIN, "get_business_analytics", action, period="THIRTY_DAYS"
    )

    assert message.startswith(
        f"Revenium cannot cut get_business_analytics(action='{action}') to your Department Admin "
        "login: the departments you are named on are too large for it "
        f"(HTTP 422 DEPARTMENT_TOO_LARGE: {reason}). A shorter period or other filters do not change this."
    )
    assert f"{APP}/my-department" in message
    assert "instance" not in message
    assert "bo%40corp.com" not in message
    assert "get_filter_options" not in message
    assert "time period is valid" not in message
    assert platform.sent == [("GET", path)]


@pytest.mark.asyncio
async def test_the_oversized_code_on_another_status_keeps_the_tools_own_answer(platform):
    platform.answers_in_turn[USER_COSTS] = [(400, oversized_reach_problem(USER_COSTS, "Bad window."))]

    message = await refusal_as(
        platform, DEPARTMENT_ADMIN, "get_business_analytics", "get_user_costs", period="THIRTY_DAYS"
    )

    assert "Bad window." in message
    assert "Revenium cannot cut" not in message


@pytest.mark.asyncio
async def test_the_oversized_code_from_the_platform_keeps_the_tools_own_answer(platform):
    rules = f"{API}/ai/enforcement-rules/{TEAM}"
    platform.answers_in_turn[rules] = [(422, oversized_reach_problem(rules, "Not a reach."))]

    with pytest.raises(Exception) as failure:
        await call_as(platform, DEPARTMENT_ADMIN, "get_cost_controls", "get_enforcement_rules")

    assert platform.sent == [("GET", rules)]
    assert "Not a reach." in str(failure.value)
    assert "Revenium cannot cut" not in str(failure.value)


@pytest.mark.asyncio
async def test_a_whole_team_callers_422_keeps_the_tools_own_answer(platform):
    platform.answers_in_turn[USER_COSTS] = [(422, oversized_reach_problem(USER_COSTS, "Too large."))]

    message = await refusal_as(platform, None, "get_business_analytics", "get_user_costs", period="THIRTY_DAYS")

    assert "User costs analysis failed: Too large." in message
    assert "Revenium cannot cut" not in message


@pytest.mark.asyncio
async def test_a_closed_read_names_the_login_what_works_and_the_usage_page(platform):
    message = await refusal_as(
        platform, MEMBER, "get_business_analytics", "get_provider_costs", period="SEVEN_DAYS"
    )

    assert "signed in to Revenium as a Member" in message
    assert "get_business_analytics(action='get_provider_costs') is not available to a Member login" in message
    assert "get_cost_controls: list, get, get_changes_summary" in message
    assert "get_customers: get_coding_assistant_billing_settings" in message
    assert "manage_cost_controls" not in message
    assert f"{APP}/my-usage" in message
    assert "API key" not in message
    assert platform.sent == []


@pytest.mark.asyncio
async def test_a_department_admin_refusal_lists_their_writes_and_points_to_my_department(platform):
    message = await refusal_as(platform, DEPARTMENT_ADMIN, "get_customers", "list_departments")

    assert "signed in to Revenium as a Department Admin" in message
    assert "is not available to a Department Admin login" in message
    assert "manage_cost_controls: create, update, delete" in message
    assert "get_alerts: list, get, query, get_status, get_changes_summary" in message
    assert f"{APP}/my-department" in message
    assert platform.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, action, arguments",
    [
        ("get_cost_controls", "list_changes", {"control_id": "cc_1"}),
        ("get_cost_controls", "get_enforcement_rule_roster", {"rule_id": "rule_1"}),
        ("get_cost_controls", "preview_department_group", {"parent_department_id": 7}),
        ("get_alerts", "get_budget_portfolio", {}),
        ("get_business_analytics", "get_cost_summary", {"period": "SEVEN_DAYS"}),
        ("get_business_analytics", "list_skills", {}),
        ("get_customers", "get_pr_health_settings", {"team_id": TEAM}),
        ("get_slack", "list_configurations", {}),
        ("get_products", "list", {}),
    ],
)
async def test_an_action_with_no_scoped_answer_is_refused_with_the_scoped_message(
    platform, tool, action, arguments
):
    message = await refusal_as(platform, DEPARTMENT_ADMIN, tool, action, **arguments)

    assert f"{tool}(action='{action}') is not available to a Department Admin login" in message
    for mislabel in ("not found", "not enabled", "API key", "Not Enabled"):
        assert mislabel not in message
    assert [request for request in platform.sent if refuses_request(DEPARTMENT_ADMIN, *request)] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, action, arguments, path",
    [
        ("get_cost_controls", "get", {"control_id": "cc_9"}, f"{API}/ai/cost-controls/cc_9"),
        ("manage_cost_controls", "update", {"control_id": "cc_9", "control_data": {"hardLimit": 5}}, f"{API}/ai/cost-controls/cc_9"),
        ("manage_cost_controls", "delete", {"control_id": "cc_9"}, f"{API}/ai/cost-controls/cc_9"),
        ("get_alerts", "get", {"resource_type": "anomalies", "anomaly_id": "an_9"}, f"{API}/sources/ai/anomaly/an_9"),
        ("get_alerts", "get", {"resource_type": "alerts", "alert_id": "al_9"}, f"{API}/sources/ai/alert/al_9"),
    ],
)
async def test_a_platform_refusal_of_an_open_action_is_not_reported_as_a_missing_record(
    platform, tool, action, arguments, path
):
    platform.refused_paths[path] = {"status": 403, "error": "Forbidden"}

    message = await refusal_as(platform, DEPARTMENT_ADMIN, tool, action, **arguments)

    assert f"Revenium refused {tool}(action='{action}') for your Department Admin login" in message
    assert "HTTP 403: Forbidden" in message
    assert "not found" not in message.lower()
    assert "API key" not in message
    assert f"{APP}/my-department" in message


@pytest.mark.asyncio
async def test_the_platforms_own_reason_reaches_the_caller(platform):
    reason = "This endpoint is not available to Member or Department Admin logins"
    platform.refused_paths[f"{API}/ai/enforcement-events"] = {"status": 403, "message": reason}

    message = await refusal_as(platform, MEMBER, "get_cost_controls", "list_enforcement_events")

    assert reason in message


ENFORCEMENT_SUMMARY = f"{API}/ai/enforcement-events/summary"


@pytest.mark.asyncio
@pytest.mark.parametrize("login", [MEMBER, DEPARTMENT_ADMIN])
@pytest.mark.parametrize(
    "subject, name", [({"subscriber": "ash@acme.test"}, "subscriber"), ({"department_id": 253}, "department_id")]
)
async def test_a_scoped_login_is_refused_a_summary_subject_before_sending_and_not_told_the_record_may_be_missing(
    platform, login, subject, name
):
    platform.refused_paths[ENFORCEMENT_SUMMARY] = {
        "status": 403,
        "message": "A person or department filter is not available to Members or Department Admins.",
    }

    message = await refusal_as(platform, login, "get_cost_controls", "get_enforcement_events_summary", **subject)

    assert message.startswith(
        f"get_cost_controls(action='get_enforcement_events_summary') with {name} "
        f"is not available to a {login.value} login."
    )
    assert "may not exist" not in message
    assert ("GET", ENFORCEMENT_SUMMARY) not in platform.sent


@pytest.mark.asyncio
async def test_a_whole_team_caller_sends_a_summary_subject(platform):
    await call_as(platform, None, "get_cost_controls", "get_enforcement_events_summary", subscriber="ash@acme.test")

    assert ("GET", ENFORCEMENT_SUMMARY) in platform.sent


@pytest.mark.asyncio
async def test_scoped_calls_run_on_the_capability_service_a_hosted_server_has(platform):
    health = await ucm_integration_service.get_health_status()

    assert health["status"] == "static_capabilities"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, action",
    [
        ("get_cost_controls", "get_capabilities"),
        ("get_cost_controls", "get_examples"),
        ("manage_cost_controls", "get_capabilities"),
        ("manage_cost_controls", "get_examples"),
        ("manage_alerts", "get_examples"),
        ("manage_products", "get_capabilities"),
        ("get_business_analytics", "get_capabilities"),
        ("get_capabilities", "get_capabilities"),
    ],
)
async def test_help_that_sends_nothing_still_works_for_a_scoped_login(platform, tool, action):
    text = await call_as(platform, MEMBER, tool, action)

    assert text
    assert "not available to a Member login" not in text
    assert platform.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "login, tool, action, page",
    [
        (MEMBER, "get_system_setup", "show_welcome", "my-usage"),
        (MEMBER, "system_diagnostics", "system_health", "my-usage"),
        (DEPARTMENT_ADMIN, "get_system_setup", "setup_checklist", "my-department"),
        (DEPARTMENT_ADMIN, "system_diagnostics", "onboarding_status", "my-department"),
    ],
)
async def test_setup_and_health_describe_the_scoped_login_without_probing_the_platform(
    platform, login, tool, action, page
):
    text = await call_as(platform, login, tool, action)

    assert f"signed in to Revenium as a {login.value}" in text
    assert "get_cost_controls: list" in text
    assert "get_business_analytics: get_user_costs, get_department_costs" in text
    assert (
        "get_user_costs and get_department_costs report cost, requests and tokens for "
        f"{USAGE_REACH[login]} only, not for the whole team."
    ) in text
    assert f"{APP}/{page}" in text
    assert "permission_denied" not in text
    assert "Forbidden" not in text
    assert platform.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", [PROFILES[None], {"roles": ["ROLE_TENANT_ADMIN"]}])
async def test_a_whole_team_caller_sees_no_change(platform, profile):
    platform.refused_paths[f"{API}/ai/cost-controls/cc_9"] = {"status": 403, "error": "Forbidden"}

    with patch.dict(PROFILES, {None: profile}):
        message = await refusal_as(platform, None, "get_cost_controls", "get", control_id="cc_9")
        await call_as(platform, None, "get_products", "list")

    assert "not found" in message.lower()
    assert "Member" not in message
    assert ("GET", f"{API}/products") in platform.sent


def _client_signed_in_as(
    login: Optional[ScopedLogin], answer_with: Answer = (200, {})
) -> Tuple[ReveniumClient, Sent]:
    scope = None if login is None else CallerScope(
        kind=ScopeKind.SELF if login is MEMBER else ScopeKind.DEPARTMENTS
    )
    client = ReveniumClient(
        auth_config=AuthConfig(
            clerk_jwt="clerk.jwt.value", team_id=TEAM, base_url=PLATFORM, caller_scope=scope
        )
    )
    sent: Sent = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append((request.method, request.url.raw_path.decode().split("?")[0]))
        status, body = answer_with
        return httpx.Response(status, json=body)

    client.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    return client, sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "send",
    [
        lambda client: client.get(f"{API}/products"),
        lambda client: client._request("GET", f"{API}/products"),
        lambda client: client.post("/meter/v2/ai/completions", data={}),
        lambda client: client.get(
            "/api/v2/analytics/cost-by-user", base_url=APP, use_bearer=True
        ),
    ],
    ids=["retried-read", "single-read", "metering", "analytics-host"],
)
async def test_the_client_refuses_a_closed_request_of_a_scoped_login_without_sending_it(send):
    client, sent = _client_signed_in_as(MEMBER)

    with pytest.raises(ScopedLoginRefused) as refused:
        await send(client)

    assert "not available to a Member login" in refused.value.message
    assert sent == []


@pytest.mark.asyncio
async def test_the_client_sends_an_open_request_of_a_scoped_login_and_any_request_of_a_whole_team_caller():
    member, member_sent = _client_signed_in_as(MEMBER)
    admin, admin_sent = _client_signed_in_as(None)

    await member.get(f"{API}/ai/cost-controls")
    await member.get(USER_COSTS, base_url=APP, use_bearer=True)
    await admin.get(f"{API}/products")

    assert member_sent == [("GET", f"{API}/ai/cost-controls"), ("GET", USER_COSTS)]
    assert admin_sent == [("GET", f"{API}/products")]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{}, {"status": 403, "error": "Forbidden"}, {"code": "FORBIDDEN"}])
async def test_a_403_naming_no_cause_of_its_own_is_the_scoped_refusal(body):
    client, _ = _client_signed_in_as(DEPARTMENT_ADMIN, (403, body))

    with pytest.raises(ScopedLoginRefused) as refused:
        await client._request("GET", f"{API}/ai/cost-controls")

    assert "for your Department Admin login" in refused.value.message


@pytest.mark.asyncio
async def test_a_scoped_logins_codeless_403_is_never_noted_as_a_refused_key():
    client, _ = _client_signed_in_as(MEMBER, (403, {"status": 403, "error": "Forbidden"}))
    evicted: List[str] = []

    with evicting_refused_keys(evicted.append, evicted.append):
        with pytest.raises(ScopedLoginRefused):
            await client._request("GET", f"{API}/ai/cost-controls")

    assert evicted == []


def test_stating_a_refusal_is_separate_from_reading_its_wording():
    refusal = refusal_module.not_available(MEMBER, "get_products(action='list')")

    wording = refusal.brief
    assert not refusal.stated

    refusal.mark_stated()
    assert refusal.stated
    assert wording == "not available to a Member login"


@pytest.mark.asyncio
async def test_a_403_naming_its_own_cause_keeps_its_meaning_for_a_scoped_login():
    client, _ = _client_signed_in_as(DEPARTMENT_ADMIN, (403, {"code": "AI_RECOMMENDATIONS_DISABLED"}))

    with pytest.raises(ReveniumAPIError) as refused:
        await client._request("GET", f"{API}/ai/cost-controls")

    assert not isinstance(refused.value, ScopedLoginRefused)
    assert refused.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{}, {"code": "TEAM_NOT_IN_MEMBERSHIP"}])
async def test_a_team_scope_refusal_stays_a_team_scope_refusal_for_a_scoped_login(monkeypatch, body):
    monkeypatch.setattr(client_module, "refuses_request", lambda *_args, **_kwargs: False)
    client, _ = _client_signed_in_as(MEMBER, (403, body))

    with pytest.raises(TeamScopeForbiddenError) as refused:
        await client._request(
            "GET", "/api/v2/analytics/cost-by-user", params={"teamId": TEAM}, base_url=APP, use_bearer=True
        )

    assert not isinstance(refused.value, ScopedLoginRefused)


def _imported_modules(module: Any) -> List[str]:
    tree = ast.parse(Path(module.__file__).read_text())
    return [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]


def test_the_client_takes_the_scoped_refusal_from_the_auth_leaf_at_load():
    tree = ast.parse(Path(client_module.__file__).read_text())
    module_level = {node.module for node in tree.body if isinstance(node, ast.ImportFrom)}

    assert "auth.scoped_login_refusal" in module_level
    assert [name for name in _imported_modules(client_module) if "scoped_login" in name] == [
        "auth.scoped_login_refusal"
    ]


@pytest.mark.parametrize("module", [refusal_module, tool_error_module])
def test_the_refusal_the_client_raises_depends_on_nothing_in_the_tool_layer(module):
    tool_layer = [
        name
        for name in _imported_modules(module)
        if name.startswith("common") or "tool_surface" in name or name == "client"
    ]

    assert tool_layer == []


def test_every_summary_subject_the_tool_sends_is_closed_to_scoped_logins():
    from src.revenium_mcp_server.auth.scoped_caller_policy import closed_arguments
    from src.revenium_mcp_server.tools_decomposed.cost_controls_management import SUMMARY_SUBJECT_ARGUMENTS

    every_subject_sent = dict.fromkeys(SUMMARY_SUBJECT_ARGUMENTS, "x")

    assert closed_arguments("get_cost_controls", "get_enforcement_events_summary", every_subject_sent) == list(
        SUMMARY_SUBJECT_ARGUMENTS
    )
