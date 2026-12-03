"""BACK-6120: the slice of the team a signed-in caller may see, read from their own /users/me.

The rule mirrors the app's ``callerScopeForTeam``: an answer with no ``access``
list comes from a platform that predates it, a team missing from a present
list reads nobody, and the entry for the team names whole team, departments
or self.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.revenium_mcp_server.auth.caller_profile import CallerProfileLookup
from src.revenium_mcp_server.auth.caller_scope import (
    CallerScope,
    ScopedLogin,
    ScopeKind,
    caller_scope_for_team,
    team_access_of,
)
from src.revenium_mcp_server.auth.config_factory import AuthConfigFactory
from src.revenium_mcp_server.auth.tenant_context import TenantContext

TEAM = "a91XJp"
OTHER_TEAM = "Zq7Lm2"


def _entry(kind: str, team_id: str = TEAM, departments=(), emails=()) -> dict:
    return {
        "teamId": team_id,
        "kind": kind,
        "departmentIds": list(departments),
        "emails": list(emails),
    }


def _scope(entries, roles=("ROLE_TENANT_ADMIN",), team_id: str = TEAM) -> CallerScope:
    return caller_scope_for_team(team_access_of({"access": entries}), team_id, roles)


def test_a_team_entry_reads_the_whole_team():
    scope = _scope([_entry("TEAM")])

    assert scope.kind is ScopeKind.TEAM
    assert scope.scoped_login is None


def test_a_self_entry_is_a_member_reading_their_own_emails():
    scope = _scope([_entry("SELF", emails=["ash@acme.test"])], roles=["ROLE_MEMBER"])

    assert scope == CallerScope(kind=ScopeKind.SELF, own_emails=("ash@acme.test",))
    assert scope.scoped_login is ScopedLogin.MEMBER


def test_a_departments_entry_is_a_department_admin_reading_those_departments():
    scope = _scope(
        [_entry("DEPARTMENTS", departments=[253, 254], emails=["ash@acme.test"])],
        roles=["ROLE_MEMBER"],
    )

    assert scope == CallerScope(
        kind=ScopeKind.DEPARTMENTS, department_ids=(253, 254), own_emails=("ash@acme.test",)
    )
    assert scope.scoped_login is ScopedLogin.DEPARTMENT_ADMIN


def test_only_the_entry_for_the_signed_in_team_counts():
    scope = _scope([_entry("TEAM", team_id=OTHER_TEAM), _entry("SELF")])

    assert scope.kind is ScopeKind.SELF


def test_a_team_missing_from_a_present_list_reads_nobody():
    scope = _scope([_entry("TEAM", team_id=OTHER_TEAM)])

    assert scope.kind is ScopeKind.NONE
    assert scope.scoped_login is None


def test_an_unknown_kind_reads_nobody():
    assert _scope([_entry("EVERYTHING")]).kind is ScopeKind.NONE


@pytest.mark.parametrize("profile", [{}, {"access": None}, {"access": "TEAM"}])
def test_an_answer_without_an_access_list_predates_it_and_reads_the_whole_team(profile):
    scope = caller_scope_for_team(team_access_of(profile), TEAM, ["ROLE_TENANT_ADMIN"])

    assert scope.kind is ScopeKind.TEAM


def test_an_answer_without_an_access_list_reads_nobody_for_a_stored_member():
    scope = caller_scope_for_team(team_access_of({}), TEAM, ["ROLE_MEMBER"])

    assert scope.kind is ScopeKind.NONE


def test_malformed_entries_are_skipped_and_malformed_fields_read_as_empty():
    access = team_access_of(
        {"access": ["TEAM", {"teamId": TEAM, "kind": "SELF", "departmentIds": "x", "emails": [3]}]}
    )

    scope = caller_scope_for_team(access, TEAM, [])

    assert scope == CallerScope(kind=ScopeKind.SELF)


def _clerk_context(team_id: str = TEAM) -> TenantContext:
    return TenantContext(
        team_id=team_id,
        tenant_id="tenant_1",
        clerk_jwt="clerk.jwt.value",
        user_id="user_clerk_sub",
        base_url="https://api.test",
    )


def _users_me(body: dict) -> MagicMock:
    http = MagicMock()
    http.get = AsyncMock(return_value=httpx.Response(200, json=body))
    return http


_LOOKUP = "src.revenium_mcp_server.auth.caller_profile.get_shared_http_client"


@pytest.mark.asyncio
async def test_the_profile_lookup_keeps_the_callers_scope_for_the_signed_in_team():
    body = {
        "id": "usr_1",
        "label": "ash@acme.test",
        "roles": ["ROLE_MEMBER"],
        "access": [_entry("DEPARTMENTS", departments=[7], emails=["ash@acme.test"])],
    }
    with patch(_LOOKUP, return_value=_users_me(body)):
        ctx = await CallerProfileLookup().with_profile(_clerk_context())

    assert ctx.owner_id == "usr_1"
    assert ctx.caller_scope == CallerScope(
        kind=ScopeKind.DEPARTMENTS, department_ids=(7,), own_emails=("ash@acme.test",)
    )


@pytest.mark.asyncio
async def test_one_cached_profile_gives_each_team_its_own_scope():
    body = {
        "id": "usr_1",
        "roles": ["ROLE_MEMBER"],
        "access": [_entry("SELF"), _entry("DEPARTMENTS", team_id=OTHER_TEAM, departments=[9])],
    }
    http = _users_me(body)
    lookup = CallerProfileLookup()
    with patch(_LOOKUP, return_value=http):
        first = await lookup.with_profile(_clerk_context(TEAM))
        second = await lookup.with_profile(_clerk_context(OTHER_TEAM))

    http.get.assert_awaited_once()
    assert first.caller_scope.kind is ScopeKind.SELF
    assert second.caller_scope.kind is ScopeKind.DEPARTMENTS


@pytest.mark.asyncio
async def test_a_failed_profile_lookup_leaves_the_scope_unknown():
    http = MagicMock()
    http.get = AsyncMock(return_value=httpx.Response(503))
    with patch(_LOOKUP, return_value=http):
        ctx = await CallerProfileLookup().with_profile(_clerk_context())

    assert ctx.caller_scope is None


def test_the_scope_travels_from_the_tenant_context_to_the_client_config():
    scope = CallerScope(kind=ScopeKind.SELF, own_emails=("ash@acme.test",))
    ctx = _clerk_context().model_copy(update={"caller_scope": scope})

    assert AuthConfigFactory.from_tenant_context(ctx).caller_scope == scope


def test_an_api_key_context_carries_no_scope():
    ctx = TenantContext(team_id=TEAM, api_key="rev_sk_0123456789abcdef")

    assert ctx.caller_scope is None
    assert AuthConfigFactory.from_tenant_context(ctx).caller_scope is None
