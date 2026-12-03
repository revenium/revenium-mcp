"""BACK-6120: the platform requests a Member or Department Admin sign-in may make.

``scoped_caller_policy`` mirrors the platform's ``ScopedCallerPolicy``: a path
template matches one segment per ``{id}``. Outside the platform host only the
analytics host's usage by user and by department are open to these logins.
"""
from __future__ import annotations

import pytest

from src.revenium_mcp_server.auth.caller_scope import ScopedLogin
from src.revenium_mcp_server.auth.scoped_caller_policy import (
    DEPARTMENT_ADMIN_ENDPOINTS,
    ENDPOINTS_OPEN_TO_SCOPED_CALLERS,
    Endpoint,
    refuses_request,
)

API = "/profitstream/v2/api"
ANALYTICS = "/api/v2/analytics"
MEMBER = ScopedLogin.MEMBER
DEPARTMENT_ADMIN = ScopedLogin.DEPARTMENT_ADMIN


@pytest.mark.parametrize(
    "method, endpoint",
    [
        ("GET", f"{API}/users/me"),
        ("GET", f"{API}/ai/cost-controls"),
        ("GET", f"{API}/ai/cost-controls/cc_1"),
        ("GET", f"{API}/ai/cost-controls/cc_1/changes/summary"),
        ("GET", f"{API}/ai/enforcement-rules/a91XJp"),
        ("GET", f"{API}/ai/enforcement-events"),
        ("GET", f"{API}/ai/enforcement-events/summary"),
        ("GET", f"{API}/ai/enforcement-events/affected"),
        ("GET", f"{API}/ai/enforcement-events/history"),
        ("GET", f"{API}/announcements/whats-new"),
        ("GET", f"{API}/teams/a91XJp/settings/coding-assistant-filter"),
        ("GET", f"{API}/ai/cost-controls?teamId=a91XJp&page=0"),
        ("get", f"{API}/ai/cost-controls"),
    ],
)
def test_every_scoped_login_may_make_the_scope_aware_reads(method, endpoint):
    assert not refuses_request(MEMBER, method, endpoint)
    assert not refuses_request(DEPARTMENT_ADMIN, method, endpoint)


@pytest.mark.parametrize(
    "method, endpoint",
    [
        ("GET", f"{API}/sources/ai/anomaly"),
        ("GET", f"{API}/sources/ai/anomaly/an_1"),
        ("GET", f"{API}/sources/ai/anomaly/an_1/changes/summary"),
        ("GET", f"{API}/sources/ai/alert"),
        ("GET", f"{API}/sources/ai/alert/al_1"),
        ("POST", f"{API}/ai/cost-controls"),
        ("PATCH", f"{API}/ai/cost-controls/cc_1"),
        ("DELETE", f"{API}/ai/cost-controls/cc_1"),
    ],
)
def test_only_a_department_admin_may_make_the_department_admin_requests(method, endpoint):
    assert refuses_request(MEMBER, method, endpoint)
    assert not refuses_request(DEPARTMENT_ADMIN, method, endpoint)


@pytest.mark.parametrize(
    "method, endpoint",
    [
        ("GET", f"{API}/ai/cost-controls/cc_1/changes"),
        ("POST", f"{API}/ai/cost-controls/department-group-preview"),
        ("GET", f"{API}/ai/enforcement-rules/a91XJp/roster"),
        ("GET", f"{API}/ai/control-changes"),
        ("GET", f"{API}/ai/filter-values"),
        ("GET", f"{API}/sources/ai/anomaly/an_1/changes"),
        ("GET", f"{API}/sources/ai/anomaly/provider-dimensions/api-keys"),
        ("PUT", f"{API}/sources/ai/anomaly/an_1"),
        ("DELETE", f"{API}/sources/ai/anomaly"),
        ("PUT", f"{API}/ai/cost-controls/cc_1"),
        ("GET", f"{API}/departments"),
        ("GET", f"{API}/users"),
        ("GET", f"{API}/sources/metrics/ai/data-connected/sources"),
        ("GET", f"{API}/ai/cost-controls/"),
        ("GET", "/meter/v2/ai/completions"),
        ("GET", "/v2/api/users/me"),
    ],
)
def test_every_other_platform_request_is_closed_to_both_logins(method, endpoint):
    assert refuses_request(MEMBER, method, endpoint)
    assert refuses_request(DEPARTMENT_ADMIN, method, endpoint)


@pytest.mark.parametrize(
    "method, endpoint",
    [
        ("GET", f"{ANALYTICS}/cost-by-user-aggregated"),
        ("GET", f"{ANALYTICS}/cost-by-department-aggregated"),
        ("GET", f"{ANALYTICS}/cost-by-user-aggregated?teamId=a91XJp&users=ash%40acme.test"),
    ],
)
def test_every_scoped_login_may_read_usage_by_user_and_by_department_on_the_analytics_host(
    method, endpoint
):
    assert not refuses_request(MEMBER, method, endpoint, sent_to_platform=False)
    assert not refuses_request(DEPARTMENT_ADMIN, method, endpoint, sent_to_platform=False)


@pytest.mark.parametrize(
    "method, endpoint, sent_to_platform",
    [
        ("GET", f"{ANALYTICS}/cost-by-user", False),
        ("GET", f"{ANALYTICS}/cost-by-department", False),
        ("GET", f"{ANALYTICS}/cost-by-provider", False),
        ("GET", f"{ANALYTICS}/filter-options/users", False),
        ("POST", f"{ANALYTICS}/cost-by-user-aggregated", False),
        ("GET", f"{API}/users/me", False),
        ("GET", f"{ANALYTICS}/cost-by-user-aggregated", True),
        ("GET", f"/profitstream{ANALYTICS}/cost-by-user-aggregated", True),
    ],
)
def test_every_other_analytics_request_is_closed_to_both_logins(method, endpoint, sent_to_platform):
    assert refuses_request(MEMBER, method, endpoint, sent_to_platform=sent_to_platform)
    assert refuses_request(DEPARTMENT_ADMIN, method, endpoint, sent_to_platform=sent_to_platform)


def test_a_template_segment_matches_exactly_one_segment():
    endpoint = Endpoint("GET", "/v2/api/ai/cost-controls/{id}")

    assert endpoint.matches("GET", "/v2/api/ai/cost-controls/cc_1")
    assert endpoint.matches("GET", "/v2/api/ai/cost-controls/..%2Fusers%2FU1")
    assert not endpoint.matches("GET", "/v2/api/ai/cost-controls/cc_1/changes")
    assert not endpoint.matches("GET", "/v2/api/ai/cost-controls/")
    assert not endpoint.matches("POST", "/v2/api/ai/cost-controls/cc_1")


def test_the_department_admin_set_adds_to_the_set_every_scoped_login_shares():
    assert not ENDPOINTS_OPEN_TO_SCOPED_CALLERS & DEPARTMENT_ADMIN_ENDPOINTS
