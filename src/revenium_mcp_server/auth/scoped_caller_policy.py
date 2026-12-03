"""The requests a Member or Department Admin sign-in may make, and the actions they enable.

The platform endpoint sets mirror the platform's ``ScopedCallerPolicy`` (hypercurrent
``service/.../security/config/ScopedCallerPolicy.kt``) set for set: the platform
refuses these logins every endpoint outside them. The analytics host (isotope)
answers them only the two usage reads in ``ANALYTICS_ENDPOINTS_OPEN_TO_SCOPED_CALLERS``,
cut to the caller's own reach. ``ACTIONS_OPEN_TO`` names the tool actions those
endpoints answer; ``tests/unit/test_scoped_logins.py`` runs each one and fails
when it sends a request outside the endpoints open to its login.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, FrozenSet, List, Mapping, Tuple

from .caller_scope import ScopedLogin

PLATFORM_PATH_PREFIX = "/profitstream"
_TEMPLATE_SEGMENT_START = "{"


@dataclass(frozen=True)
class Endpoint:
    """A request Revenium answers, its path a template matched like Spring's ``PathPattern``."""

    http_method: str
    path: str

    def matches(self, method: str, path: str) -> bool:
        return self.http_method == method.upper() and _segments_match(
            self.path.split("/"), path.split("/")
        )


def _segments_match(template: list, path: list) -> bool:
    return len(template) == len(path) and all(
        _segment_matches(expected, actual) for expected, actual in zip(template, path)
    )


def _segment_matches(expected: str, actual: str) -> bool:
    if expected.startswith(_TEMPLATE_SEGMENT_START):
        return bool(actual)
    return expected == actual


SCOPE_AWARE_ENDPOINTS: FrozenSet[Endpoint] = frozenset(
    {
        Endpoint("GET", "/v2/api/users/me"),
        Endpoint("GET", "/v2/api/ai/cost-controls"),
        Endpoint("GET", "/v2/api/ai/cost-controls/{id}"),
        Endpoint("GET", "/v2/api/ai/cost-controls/{id}/changes/summary"),
        Endpoint("GET", "/v2/api/ai/enforcement-rules/{teamId}"),
        Endpoint("GET", "/v2/api/ai/enforcement-events"),
        Endpoint("GET", "/v2/api/ai/enforcement-events/summary"),
        Endpoint("GET", "/v2/api/ai/enforcement-events/affected"),
        Endpoint("GET", "/v2/api/ai/enforcement-events/history"),
    }
)

TEAM_AGNOSTIC_ENDPOINTS: FrozenSet[Endpoint] = frozenset(
    {Endpoint("GET", "/v2/api/announcements/whats-new")}
)

TEAM_SETTING_ENDPOINTS: FrozenSet[Endpoint] = frozenset(
    {Endpoint("GET", "/v2/api/teams/{id}/settings/coding-assistant-filter")}
)

ENDPOINTS_OPEN_TO_SCOPED_CALLERS: FrozenSet[Endpoint] = (
    SCOPE_AWARE_ENDPOINTS | TEAM_AGNOSTIC_ENDPOINTS | TEAM_SETTING_ENDPOINTS
)

DEPARTMENT_ADMIN_READ_ENDPOINTS: FrozenSet[Endpoint] = frozenset(
    {
        Endpoint("GET", "/v2/api/sources/ai/anomaly"),
        Endpoint("GET", "/v2/api/sources/ai/anomaly/{id}"),
        Endpoint("GET", "/v2/api/sources/ai/anomaly/{id}/changes/summary"),
        Endpoint("GET", "/v2/api/sources/ai/alert"),
        Endpoint("GET", "/v2/api/sources/ai/alert/{id}"),
    }
)

DEPARTMENT_ADMIN_WRITE_ENDPOINTS: FrozenSet[Endpoint] = frozenset(
    {
        Endpoint("POST", "/v2/api/ai/cost-controls"),
        Endpoint("PATCH", "/v2/api/ai/cost-controls/{id}"),
        Endpoint("DELETE", "/v2/api/ai/cost-controls/{id}"),
    }
)

DEPARTMENT_ADMIN_ENDPOINTS: FrozenSet[Endpoint] = (
    DEPARTMENT_ADMIN_READ_ENDPOINTS | DEPARTMENT_ADMIN_WRITE_ENDPOINTS
)

# Mirrors by hand the isotope operations marked ``scopedLogins: true``
# (``packages/api-core/src/operations``); nothing detects that list moving.
ANALYTICS_ENDPOINTS_OPEN_TO_SCOPED_CALLERS: FrozenSet[Endpoint] = frozenset(
    {
        Endpoint("GET", "/api/v2/analytics/cost-by-user-aggregated"),
        Endpoint("GET", "/api/v2/analytics/cost-by-department-aggregated"),
    }
)

_ENDPOINTS_OPEN_TO: Mapping[ScopedLogin, FrozenSet[Endpoint]] = MappingProxyType(
    {
        ScopedLogin.MEMBER: ENDPOINTS_OPEN_TO_SCOPED_CALLERS,
        ScopedLogin.DEPARTMENT_ADMIN: ENDPOINTS_OPEN_TO_SCOPED_CALLERS | DEPARTMENT_ADMIN_ENDPOINTS,
    }
)


def refuses_request(
    login: ScopedLogin, method: str, endpoint: str, *, sent_to_platform: bool = True
) -> bool:
    """Whether Revenium refuses ``login`` this request; ``endpoint`` is the client's path.

    A request not sent to the platform goes to the analytics host, the only
    other host the client overrides its base URL with.
    """
    path = endpoint.split("?", 1)[0]
    if not sent_to_platform:
        return not _any_matches(ANALYTICS_ENDPOINTS_OPEN_TO_SCOPED_CALLERS, method, path)
    if not path.startswith(PLATFORM_PATH_PREFIX + "/"):
        return True
    return not _any_matches(
        _ENDPOINTS_OPEN_TO[login], method, path[len(PLATFORM_PATH_PREFIX):]
    )


def _any_matches(endpoints: FrozenSet[Endpoint], method: str, path: str) -> bool:
    return any(candidate.matches(method, path) for candidate in endpoints)


_COST_CONTROL_READS: Tuple[str, ...] = (
    "list",
    "get",
    "get_changes_summary",
    "get_enforcement_rules",
    "list_enforcement_events",
    "get_enforcement_events_summary",
    "get_enforcement_events_history",
    "get_enforcement_events_affected",
)

USAGE_REPORT_TOOL = "get_business_analytics"
USAGE_REPORTS: Tuple[str, ...] = ("get_user_costs", "get_department_costs")

_MEMBER_ACTIONS: Mapping[str, Tuple[str, ...]] = {
    "get_cost_controls": _COST_CONTROL_READS,
    "get_customers": ("get_coding_assistant_billing_settings",),
    "system_diagnostics": ("get_usage_billing",),
    USAGE_REPORT_TOOL: USAGE_REPORTS,
}

# Keyed by public tool name as ``public_tool_for`` resolves it: ``get_cost_controls``
# for a read of the cost-controls domain, ``manage_cost_controls`` for a write of it.
ACTIONS_OPEN_TO: Mapping[ScopedLogin, Mapping[str, Tuple[str, ...]]] = MappingProxyType(
    {
        ScopedLogin.MEMBER: MappingProxyType(_MEMBER_ACTIONS),
        ScopedLogin.DEPARTMENT_ADMIN: MappingProxyType(
            {
                **_MEMBER_ACTIONS,
                "manage_cost_controls": ("create", "update", "delete"),
                "get_alerts": ("list", "get", "query", "get_status", "get_changes_summary"),
            }
        ),
    }
)


def opens_action(login: ScopedLogin, public_tool: str, action: str) -> bool:
    return action in ACTIONS_OPEN_TO[login].get(public_tool, ())


# Arguments of an open action that the platform still refuses both logins with a 403:
# EnforcementEventController.summary (hypercurrent release/v2.29.0) refuses them a
# person or department filter.
_ARGUMENTS_CLOSED_TO_SCOPED_LOGINS: Mapping[Tuple[str, str], Tuple[str, ...]] = MappingProxyType(
    {("get_cost_controls", "get_enforcement_events_summary"): ("subscriber", "department_id")}
)


def closed_arguments(public_tool: str, action: str, arguments: Mapping[str, Any]) -> List[str]:
    """The arguments of this call the platform refuses a scoped login, though it opens the action."""
    closed = _ARGUMENTS_CLOSED_TO_SCOPED_LOGINS.get((public_tool, action), ())
    return [name for name in closed if arguments.get(name) is not None]


def reports_usage(public_tool: str, action: str) -> bool:
    """Whether the action reads usage the analytics host cuts to the caller's reach."""
    return public_tool == USAGE_REPORT_TOOL and action in USAGE_REPORTS
