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
from src.revenium_mcp_server.common.scoped_login_answer import SETUP_OVERVIEW_ACTIONS
from src.revenium_mcp_server.common.team_scope_error import TeamScopeForbiddenError
from src.revenium_mcp_server.common.tool_execution import standardized_tool_execution
from src.revenium_mcp_server.common.tool_surface import domain_for
from src.revenium_mcp_server.config_store import get_config_store
from src.revenium_mcp_server.tools_decomposed.tool_registry import get_tool_class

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
                tool_class=get_tool_class(domain.key),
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
    ("get_cost_controls", "check_limits"): [{"subscriber": "ash@acme.test"}, {"department_id": 253}],
    ("get_cost_controls", "get_enforcement_rule_roster"): [{"rule_id": "rule_1"}],
    ("get_cost_controls", "list_blocked_people"): [{}, {"department_id": 253, "offset": 25}],
    ("get_customers", "get_coding_assistant_billing_settings"): [{"team_id": TEAM}],
    ("get_customers", "search_directory_people"): [{"query": "ada"}],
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
    ("get_alerts", "get_budget_portfolio"): [{}],
    ("get_alerts", "get_budget_progress"): [{"anomaly_id": "an_1"}],
    ("get_slack", "list_configurations"): [{}],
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

    An anomaly's Slack channels are read one configuration at a time
    (GET /configurations/slack/{id}), which the platform closes to a Department
    Admin although it opens the list; the anomaly itself is open to them.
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

    monkeypatch.setattr(get_tool_class("manage_cost_controls"), "handle_action", lookup_then_swallow)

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

    monkeypatch.setattr(get_tool_class("manage_cost_controls"), "handle_action", swallow_then_fail)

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

    monkeypatch.setattr(get_tool_class("manage_cost_controls"), "handle_action", fail_on_the_refusal)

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
        "to a Department Admin login; get_slack(action='list_configurations') lists each "
        "configuration's workspace and channel)"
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


ROSTER = f"{API}/ai/enforcement-rules/{TEAM}/roster"
BLOCKED_PEOPLE = f"{API}/ai/enforcement-rules/{TEAM}/blocked-people"
PEOPLE_SEARCH = f"{API}/directory/persons/search"
BUDGET_PORTFOLIO = f"{API}/ai/alerts/budgets/portfolio"
BUDGET_PROGRESS = f"{API}/ai/alerts/an_1/budget/progress"
SLACK_LIST = f"{API}/configurations/slack"
COVERAGE = f"{API}/ai/enforcement-rules/{TEAM}/coverage"

MOBILE = {"id": 253, "name": "Mobile", "path": [{"id": 253, "name": "Mobile"}]}
MOBILE_CAP = {
    "ruleId": "r_mobile",
    "name": "Mobile monthly cap",
    "kind": "DEPARTMENT",
    "metricType": "TOTAL_COST",
    "limit": 500,
    "used": 512.0,
    "periodType": "MONTHLY",
    "windowEnd": "2027-01-01T00:00:00Z",
    "callCondition": {"scope": "ALL_CALLS", "filters": []},
}
BLOCKED_IN_YOUR_DEPARTMENTS = {
    "status": "COMPUTED",
    "notComputed": [],
    "notComputedReason": None,
    "asOf": "2026-12-21T09:00:00Z",
    "covers": "YOUR_DEPARTMENTS",
    "department": None,
    "peopleInView": 12,
    "blockingEveryone": [],
    "uncountedBudgets": [],
    "count": 1,
    "hiddenCount": 0,
    "limit": 25,
    "offset": 0,
    "nextOffset": None,
    "people": [
        {
            "key": "ash@acme.test",
            "label": "Ash Kim",
            "email": "ash@acme.test",
            "inDirectory": True,
            "department": MOBILE,
            "blockedBy": [MOBILE_CAP],
        }
    ],
}
MOBILE_PROGRESS = {
    "alertId": "an_1",
    "name": "Mobile monthly alert",
    "metricType": "TOTAL_COST",
    "currentValue": 120.0,
    "threshold": 500.0,
}
SLACK_CHANNELS_A_DEPARTMENT_ADMIN_SEES = {
    "_embedded": {
        "slackConfigurations": [
            {
                "id": SLACK_CONFIGURATION,
                "label": "Mobile alerts",
                "name": "Mobile alerts",
                "teamName": "Acme",
                "channelId": "C01",
                "channelName": "#mobile-alerts",
            }
        ]
    },
    "page": {"size": 20, "totalElements": 1, "totalPages": 1, "number": 0},
}

DEPARTMENT_ADMIN_READS = [
    (
        "get_cost_controls",
        "get_enforcement_rule_roster",
        {"rule_id": "rule_1"},
        ("GET", ROSTER),
        {
            "ruleId": "rule_1",
            "dimension": "SUBSCRIBER",
            "rows": [{"key": "ash@acme.test", "label": "Ash Kim", "band": "BLOCKED", "checked": True}],
            "total": 1,
            "blockedCount": 1,
            "warnedCount": 0,
            "underCount": 0,
        },
        "Roster for rule rule_1 (SUBSCRIBER): 1 row(s) of 1 matching; over the people and departments you may "
        "see, 1 blocked, 0 warned, 0 under.",
    ),
    (
        "get_cost_controls",
        "list_blocked_people",
        {},
        ("GET", BLOCKED_PEOPLE),
        BLOCKED_IN_YOUR_DEPARTMENTS,
        '- "Ash Kim" (ash@acme.test), department "Mobile": "Mobile monthly cap"',
    ),
    (
        "get_customers",
        "search_directory_people",
        {"query": "ash"},
        ("POST", PEOPLE_SEARCH),
        [{"email": "ash@acme.test", "displayName": "Ash Kim", "department": "Mobile"}],
        "ash@acme.test",
    ),
    (
        "get_alerts",
        "get_budget_portfolio",
        {},
        ("GET", BUDGET_PORTFOLIO),
        {
            "_embedded": {"budgetPortfolioItemResourceList": [MOBILE_PROGRESS]},
            "page": {"size": 20, "totalElements": 1, "totalPages": 1, "number": 0},
        },
        "Mobile monthly alert (`an_1`)",
    ),
    (
        "get_alerts",
        "get_budget_progress",
        {"anomaly_id": "an_1"},
        ("GET", BUDGET_PROGRESS),
        MOBILE_PROGRESS,
        "Mobile monthly alert",
    ),
    (
        "get_slack",
        "list_configurations",
        {},
        ("GET", SLACK_LIST),
        SLACK_CHANNELS_A_DEPARTMENT_ADMIN_SEES,
        "**Channel:** #mobile-alerts",
    ),
]
DEPARTMENT_ADMIN_READ_IDS = [action for _, action, *_ in DEPARTMENT_ADMIN_READS]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, action, arguments, request_sent, body, rendered", DEPARTMENT_ADMIN_READS, ids=DEPARTMENT_ADMIN_READ_IDS
)
async def test_a_department_admin_is_answered_the_reads_the_platform_opens_to_them(
    platform, tool, action, arguments, request_sent, body, rendered
):
    platform.answers_in_turn[request_sent[1]] = [(200, body)]

    text = await call_as(platform, DEPARTMENT_ADMIN, tool, action, **arguments)

    assert request_sent in platform.sent
    assert platform.closed_attempts(DEPARTMENT_ADMIN) == []
    assert rendered in text
    assert "not available" not in text


@pytest.mark.asyncio
async def test_a_department_admin_is_told_who_is_blocked_in_their_departments(platform):
    platform.answers_in_turn[BLOCKED_PEOPLE] = [(200, BLOCKED_IN_YOUR_DEPARTMENTS)]

    text = await call_as(platform, DEPARTMENT_ADMIN, "get_cost_controls", "list_blocked_people")

    assert platform.sent == [("GET", BLOCKED_PEOPLE)]
    assert text.splitlines()[0].startswith("Blocked right now across your departments: 1 person counted one by one")


@pytest.mark.asyncio
async def test_a_department_admin_sees_the_slack_channels_without_fields_or_actions_withheld_from_them(platform):
    platform.answers_in_turn[SLACK_LIST] = [(200, SLACK_CHANNELS_A_DEPARTMENT_ADMIN_SEES)]

    text = await call_as(platform, DEPARTMENT_ADMIN, "get_slack", "list_configurations")

    assert "#mobile-alerts" in text
    for withheld in ("Created", "get_configuration", "set_default_configuration"):
        assert withheld not in text


@pytest.mark.asyncio
async def test_a_whole_team_caller_still_sees_the_slack_detail_actions(platform):
    platform.answers_in_turn[SLACK_LIST] = [(200, SLACK_CHANNELS_A_DEPARTMENT_ADMIN_SEES)]

    text = await call_as(platform, None, "get_slack", "list_configurations")

    assert "get_slack(action='get_configuration', config_id='CONFIG_ID')" in text
    assert "manage_slack(action='set_default_configuration', config_id='CONFIG_ID')" in text


@pytest.mark.asyncio
async def test_a_department_admin_finding_nobody_is_told_only_their_departments_were_searched(platform):
    platform.answers_in_turn[PEOPLE_SEARCH] = [(200, [])]

    text = await call_as(platform, DEPARTMENT_ADMIN, "get_customers", "search_directory_people", query="zed")

    assert (
        'No active person whose primary department is one you administer has an email, name or last name '
        'starting with "zed".'
    ) in text
    assert "No active person in the directory" not in text


@pytest.mark.asyncio
async def test_a_department_admin_finding_someone_is_told_the_search_covers_their_departments(platform):
    platform.answers_in_turn[PEOPLE_SEARCH] = [(200, [{"email": "ash@acme.test", "displayName": "Ash Kim"}])]

    text = await call_as(platform, DEPARTMENT_ADMIN, "get_customers", "search_directory_people", query="ash")

    assert "As a Department Admin you find only people whose primary department is one you administer." in text


@pytest.mark.asyncio
async def test_a_whole_team_caller_finding_nobody_is_told_nobody_in_the_directory_matches(platform):
    platform.answers_in_turn[PEOPLE_SEARCH] = [(200, [])]

    text = await call_as(platform, None, "get_customers", "search_directory_people", query="zed")

    assert 'No active person in the directory has an email, name or last name starting with "zed".' in text
    assert "you administer" not in text


@pytest.mark.asyncio
async def test_a_department_admin_whose_team_is_not_found_is_not_sent_to_a_team_listing_they_cannot_run(platform):
    platform.answers_in_turn[PEOPLE_SEARCH] = [(404, {"status": 404, "message": "Team not found"})]

    message = await refusal_as(
        platform, DEPARTMENT_ADMIN, "get_customers", "search_directory_people", query="ash", team_id="t_other"
    )

    assert message.startswith("Team not found: t_other")
    assert "list(resource_type='teams')" not in message


@pytest.mark.asyncio
async def test_a_department_admins_roster_404_names_a_budget_whose_figures_are_not_theirs(platform):
    platform.answers_in_turn[ROSTER] = [(404, {"status": 404, "message": "Not found"})]

    message = await refusal_as(platform, DEPARTMENT_ADMIN, "get_cost_controls", "get_enforcement_rule_roster", rule_id="rule_1")

    assert message.startswith("No roster for rule rule_1")
    assert "figures are not yours to see" in message


@pytest.mark.asyncio
async def test_a_department_admins_empty_portfolio_covers_their_budgets_and_suggests_no_alert_write(platform):
    platform.answers_in_turn[BUDGET_PORTFOLIO] = [
        (200, {"page": {"size": 20, "totalElements": 0, "totalPages": 0, "number": 0}})
    ]

    text = await call_as(platform, DEPARTMENT_ADMIN, "get_alerts", "get_budget_portfolio")

    assert "No budget alerts you can read" in text
    assert "create_cumulative_usage_alert" not in text


@pytest.mark.asyncio
async def test_a_whole_team_callers_empty_portfolio_still_suggests_creating_a_budget_alert(platform):
    platform.answers_in_turn[BUDGET_PORTFOLIO] = [
        (200, {"page": {"size": 20, "totalElements": 0, "totalPages": 0, "number": 0}})
    ]

    text = await call_as(platform, None, "get_alerts", "get_budget_portfolio")

    assert "create_cumulative_usage_alert(...)" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("argument", [{"department_id": 253}, {"blocked_now_offset": 25}])
async def test_a_member_sending_a_subject_to_an_open_read_is_not_pointed_at_the_list_closed_to_them(platform, argument):
    message = await refusal_as(platform, MEMBER, "get_cost_controls", "get_enforcement_rules", **argument)

    assert "call list_blocked_people" not in message
    assert "call check_limits" in message
    assert platform.sent == []


UNKNOWN_DEPARTMENT = {"status": 404, "message": "Department not found"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "login, action, arguments, path",
    [
        (MEMBER, "check_limits", {"department_id": 999}, COVERAGE),
        (DEPARTMENT_ADMIN, "check_limits", {"department_id": 999}, COVERAGE),
        (DEPARTMENT_ADMIN, "list_blocked_people", {"department_id": 999}, BLOCKED_PEOPLE),
    ],
)
async def test_a_scoped_login_naming_an_unknown_department_is_not_sent_to_list_departments(
    platform, login, action, arguments, path
):
    platform.answers_in_turn[path] = [(404, UNKNOWN_DEPARTMENT)]

    message = await refusal_as(platform, login, "get_cost_controls", action, **arguments)

    assert message.startswith("No department 999 on this team")
    assert "list_departments" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["check_limits", "list_blocked_people"])
async def test_a_department_admin_sending_a_department_id_that_is_not_a_number_is_not_sent_to_list_departments(
    platform, action
):
    message = await refusal_as(platform, DEPARTMENT_ADMIN, "get_cost_controls", action, department_id="mobile")

    assert "must be a numeric department id" in message
    assert "list_departments" not in message
    assert platform.sent == []


@pytest.mark.asyncio
async def test_a_whole_team_caller_naming_an_unknown_department_is_still_sent_to_list_departments(platform):
    platform.answers_in_turn[COVERAGE] = [(404, UNKNOWN_DEPARTMENT)]

    with pytest.raises(ToolError) as refused:
        await call_as(platform, None, "get_cost_controls", "check_limits", department_id=999)

    assert "get_customers(action='list_departments')" in str(refused.value.suggestions)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, action, arguments", [(tool, action, arguments) for tool, action, arguments, *_ in DEPARTMENT_ADMIN_READS],
    ids=DEPARTMENT_ADMIN_READ_IDS,
)
async def test_a_member_is_refused_the_department_admin_reads_before_anything_is_sent(
    platform, tool, action, arguments
):
    message = await refusal_as(platform, MEMBER, tool, action, **arguments)

    assert f"{tool}(action='{action}') is not available to a Member login" in message
    assert platform.sent == []


SLACK_SETUP_READS = [
    "check_new_configurations",
    "detect_and_recommend",
    "first_time_guidance",
    "guided_setup",
    "refresh_configurations",
    "setup_status",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", SLACK_SETUP_READS)
async def test_a_department_admin_is_refused_the_slack_setup_reads_though_they_read_only_the_open_list(
    platform, action
):
    message = await refusal_as(platform, DEPARTMENT_ADMIN, "get_slack", action)

    assert f"get_slack(action='{action}') is not available to a Department Admin login" in message
    assert platform.sent == []


def _reads_not_open_to(login: ScopedLogin) -> List[Tuple[str, str]]:
    import asyncio

    from src.revenium_mcp_server.common.tool_surface import TOOL_DOMAINS, ToolSide

    reads = []
    for domain in TOOL_DOMAINS:
        actions = asyncio.run(get_tool_class(domain.key)()._get_supported_actions())
        reads += [
            (domain.read_name, action)
            for action in actions
            if domain.serving_side(action) is ToolSide.READ
            and action not in ACTIONS_OPEN_TO[login].get(domain.read_name, ())
        ]
    return reads


UNLISTED_READS = [(login, tool, action) for login in (MEMBER, DEPARTMENT_ADMIN) for tool, action in _reads_not_open_to(login)]
IDS_A_READ_MAY_NEED = {
    "control_id": "cc_1",
    "anomaly_id": "an_1",
    "alert_id": "al_1",
    "config_id": SLACK_CONFIGURATION,
    "rule_id": "rule_1",
}


# The arguments without which a closed read stops on its own validation before any request,
# so neither set above would reach the login guard.
ARGUMENTS_A_CLOSED_READ_NEEDS: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("get_cost_controls", "list_changes"): {"control_id": "cc_1"},
    ("get_cost_controls", "list_control_changes"): {
        "since": "2026-12-01T00:00:00Z",
        "until": "2026-12-08T00:00:00Z",
    },
    ("get_cost_controls", "preview_department_group"): {"parent_department_id": 7},
    ("get_alerts", "list_changes"): {"anomaly_id": "an_1"},
}


def _arguments_to_try(tool: str, action: str) -> List[Dict[str, Any]]:
    needed = ARGUMENTS_A_CLOSED_READ_NEEDS.get((tool, action))
    return [{}, IDS_A_READ_MAY_NEED, *([needed] if needed else [])]


async def _sends_for_a_whole_team_caller(platform: FakePlatform, tool: str, action: str, arguments: Dict[str, Any]) -> bool:
    try:
        await call_as(platform, None, tool, action, **arguments)
    except Exception:
        pass
    return bool(platform.sent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "login, tool, action", UNLISTED_READS, ids=[f"{login.name}-{tool}-{action}" for login, tool, action in UNLISTED_READS]
)
async def test_a_read_not_open_to_the_login_sends_nothing_to_the_platform(platform, login, tool, action):
    """Where a whole-team caller's call with the same arguments sends a request, the login guard refuses it.

    The scoped call runs first, so nothing the whole-team call caches can spare it a request.
    """
    expected = (
        f"signed in to Revenium as a {login.value}"
        if (tool, action) in SETUP_OVERVIEW_ACTIONS
        else f"is not available to a {login.value} login"
    )
    for arguments in _arguments_to_try(tool, action):
        try:
            answer = await call_as(platform, login, tool, action, **arguments)
        except Exception as failure:
            answer = getattr(failure, "message", str(failure))
        assert platform.sent == [], f"{tool}(action='{action}') sent {platform.sent} for a {login.value} login"
        if await _sends_for_a_whole_team_caller(platform, tool, action, arguments):
            assert expected in answer, f"{tool}(action='{action}'): {answer}"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool, action", sorted(ARGUMENTS_A_CLOSED_READ_NEEDS))
async def test_the_arguments_a_closed_read_needs_take_it_to_the_platform(platform, tool, action):
    assert await _sends_for_a_whole_team_caller(platform, tool, action, ARGUMENTS_A_CLOSED_READ_NEEDS[(tool, action)])


def _coverage_of(subscriber: str) -> Dict[str, Any]:
    return {
        "subject": {"query": subscriber, "department": None, "notes": []},
        "verdict": {"state": "BLOCKED", "unreadRuleCount": 0, "blockingRules": [{"ruleName": "Own cap"}]},
        "stack": [],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("login", [MEMBER, DEPARTMENT_ADMIN])
async def test_a_scoped_login_checking_limits_gets_the_platforms_answer(platform, login):
    platform.answers_in_turn[COVERAGE] = [(200, _coverage_of("ash@acme.test"))]

    text = await call_as(platform, login, "get_cost_controls", "check_limits", subscriber="ash@acme.test")

    assert platform.sent == [("GET", COVERAGE)]
    assert "Check limits for ash@acme.test (person)" in text
    assert "1. Own cap" in text
    assert "not available" not in text


@pytest.mark.asyncio
async def test_a_member_naming_someone_else_is_answered_about_themselves_and_told_so(platform):
    platform.answers_in_turn[COVERAGE] = [(200, _coverage_of("ash@acme.test"))]

    text = await call_as(platform, MEMBER, "get_cost_controls", "check_limits", subscriber="bo@acme.test")

    assert platform.sent == [("GET", COVERAGE)]
    assert "Check limits for ash@acme.test (person)" in text
    assert "Answered for ash@acme.test, not for the requested bo@acme.test." in text


@pytest.mark.asyncio
async def test_a_member_checking_a_department_gets_the_platforms_refusal(platform):
    platform.refused_paths[COVERAGE] = {"status": 403, "message": "Outside your departments"}

    message = await refusal_as(platform, MEMBER, "get_cost_controls", "check_limits", department_id=253)

    assert "Outside your departments" in message
    assert "is not available to a Member login" not in message
    assert platform.sent == [("GET", COVERAGE)]


FEATURE_GATE_REFUSAL = {
    "timestamp": "2026-12-21T09:00:00Z",
    "status": 403,
    "error": "403 FORBIDDEN",
    "message": "Feature not available",
    "path": "/profitstream/v2/api/ai/enforcement-rules/a91XJp/coverage",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "login, tool, action, arguments, path, answer",
    [
        (MEMBER, "get_cost_controls", "check_limits", {"subscriber": "ash@acme.test"}, COVERAGE,
         "Check limits is off for this team"),
        (DEPARTMENT_ADMIN, "get_cost_controls", "list_blocked_people", {}, BLOCKED_PEOPLE,
         "Check limits is off for this team"),
        (DEPARTMENT_ADMIN, "get_customers", "search_directory_people", {"query": "ash"}, PEOPLE_SEARCH,
         "Check limits is off for this team, and the people search is part of it"),
    ],
    ids=["member-check-limits", "department-admin-blocked-people", "department-admin-people-search"],
)
async def test_a_scoped_login_on_a_team_with_check_limits_off_is_told_so(
    platform, login, tool, action, arguments, path, answer
):
    platform.answers_in_turn[path] = [(403, FEATURE_GATE_REFUSAL)]

    message = await refusal_as(platform, login, tool, action, **arguments)

    assert message.startswith(answer)
    assert "may not exist" not in message


@pytest.mark.asyncio
async def test_a_department_admin_is_refused_progress_for_several_alerts_at_once_before_sending(platform):
    message = await refusal_as(
        platform, DEPARTMENT_ADMIN, "get_alerts", "get_budget_progress", anomaly_ids=["an_1", "an_2"]
    )

    assert message.startswith(
        "get_alerts(action='get_budget_progress') with anomaly_ids is not available to a Department Admin login."
    )
    assert platform.sent == []


@pytest.mark.asyncio
async def test_a_department_admin_sending_an_empty_anomaly_ids_beside_one_anomaly_id_reads_that_budget(platform):
    platform.answers_in_turn[BUDGET_PROGRESS] = [(200, MOBILE_PROGRESS)]

    text = await call_as(
        platform, DEPARTMENT_ADMIN, "get_alerts", "get_budget_progress", anomaly_id="an_1", anomaly_ids=[]
    )

    assert platform.sent == [("GET", BUDGET_PROGRESS)]
    assert "Mobile monthly alert" in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action, arguments",
    [
        ("create", {"resource_type": "anomalies", "anomaly_data": {"name": "Mobile spend", "alertType": "THRESHOLD"}}),
        ("update", {"anomaly_id": "an_1", "anomaly_data": {"name": "Mobile spend"}}),
        ("delete", {"anomaly_id": "an_1"}),
        ("reset_budget", {"anomaly_id": "an_1"}),
    ],
)
async def test_a_department_admin_is_refused_the_alert_writes_the_platform_opens_but_this_server_does_not(
    platform, action, arguments
):
    message = await refusal_as(platform, DEPARTMENT_ADMIN, "manage_alerts", action, **arguments)

    assert f"manage_alerts(action='{action}') is not available to a Department Admin login" in message
    assert platform.sent == []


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
        ("get_cost_controls", "preview_department_group", {"parent_department_id": 7}),
        ("get_alerts", "search_provider_api_keys", {}),
        ("get_business_analytics", "get_cost_summary", {"period": "SEVEN_DAYS"}),
        ("get_business_analytics", "list_skills", {}),
        ("get_customers", "get_pr_health_settings", {"team_id": TEAM}),
        ("get_customers", "list_departments", {}),
        ("get_slack", "get_configuration", {"config_id": SLACK_CONFIGURATION}),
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


OPEN_ACTIONS_BY_ID = [
    (MEMBER, "get_cost_controls", "get", {"control_id": "cc_9"}, f"{API}/ai/cost-controls/cc_9"),
    (DEPARTMENT_ADMIN, "get_cost_controls", "get", {"control_id": "cc_9"}, f"{API}/ai/cost-controls/cc_9"),
    (
        DEPARTMENT_ADMIN,
        "manage_cost_controls",
        "update",
        {"control_id": "cc_9", "control_data": {"hardLimit": 5}},
        f"{API}/ai/cost-controls/cc_9",
    ),
    (DEPARTMENT_ADMIN, "manage_cost_controls", "delete", {"control_id": "cc_9"}, f"{API}/ai/cost-controls/cc_9"),
    (
        DEPARTMENT_ADMIN,
        "get_alerts",
        "get",
        {"resource_type": "anomalies", "anomaly_id": "an_9"},
        f"{API}/sources/ai/anomaly/an_9",
    ),
    (DEPARTMENT_ADMIN, "get_alerts", "get", {"resource_type": "alerts", "alert_id": "al_9"}, f"{API}/sources/ai/alert/al_9"),
    (DEPARTMENT_ADMIN, "get_alerts", "get_budget_progress", {"anomaly_id": "an_1"}, BUDGET_PROGRESS),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "login, tool, action, arguments, path",
    OPEN_ACTIONS_BY_ID,
    ids=[f"{login.name}-{tool}-{action}-{index}" for index, (login, tool, action, *_) in enumerate(OPEN_ACTIONS_BY_ID)],
)
async def test_a_feature_gate_on_an_open_action_by_id_says_the_feature_is_off_not_that_the_record_is_missing(
    platform, login, tool, action, arguments, path
):
    platform.answers_in_turn[path] = [(403, FEATURE_GATE_REFUSAL)]

    message = await refusal_as(platform, login, tool, action, **arguments)

    assert message.startswith(
        f"Revenium did not answer {tool}(action='{action}') for your {login.value} login: a feature it "
        "needs is off for this team (HTTP 403: Feature not available)."
    )
    assert "not found" not in message.lower()
    assert "may not exist" not in message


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


def test_the_people_search_help_says_what_each_scoped_login_gets():
    from src.revenium_mcp_server.tools_decomposed.directory_people import DIRECTORY_SEARCH_ACCESS_NOTE

    assert "search_directory_people" in ACTIONS_OPEN_TO[DEPARTMENT_ADMIN]["get_customers"]
    assert "search_directory_people" not in ACTIONS_OPEN_TO[MEMBER]["get_customers"]
    assert "a Department Admin finds only people whose primary department is one they administer" in (
        DIRECTORY_SEARCH_ACCESS_NOTE
    )
    assert "a Member login is refused before anything is sent" in DIRECTORY_SEARCH_ACCESS_NOTE
