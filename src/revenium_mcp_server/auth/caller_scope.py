"""The slice of a team a signed-in caller may see, as the platform's /users/me states it.

Mirrors the app's ``callerScopeForTeam`` (isotope ``packages/shared/src/team-access.ts``)
so the server and the app read the same answer the same way.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Mapping, NamedTuple, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict

ROLE_MEMBER = "ROLE_MEMBER"


class ScopeKind(str, Enum):
    TEAM = "team"
    DEPARTMENTS = "departments"
    SELF = "self"
    # Access unknown or empty. Nothing is enforced here for it (``scoped_login`` is
    # None): the platform's own refusal answers such a caller.
    NONE = "none"


class ScopedLogin(str, Enum):
    """A login that sees only part of its team, by the name the app gives it."""

    MEMBER = "Member"
    DEPARTMENT_ADMIN = "Department Admin"


_LOGIN_BY_KIND: Mapping[ScopeKind, ScopedLogin] = {
    ScopeKind.SELF: ScopedLogin.MEMBER,
    ScopeKind.DEPARTMENTS: ScopedLogin.DEPARTMENT_ADMIN,
}

_KIND_BY_ACCESS_KIND: Mapping[str, ScopeKind] = {
    "TEAM": ScopeKind.TEAM,
    "DEPARTMENTS": ScopeKind.DEPARTMENTS,
    "SELF": ScopeKind.SELF,
}


class CallerScope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ScopeKind
    department_ids: Tuple[int, ...] = ()
    own_emails: Tuple[str, ...] = ()

    @property
    def scoped_login(self) -> Optional[ScopedLogin]:
        """The scoped login this caller signed in as; None for a whole-team or unresolved caller."""
        return _LOGIN_BY_KIND.get(self.kind)


class TeamAccess(NamedTuple):
    team_id: str
    kind: str
    department_ids: Tuple[int, ...]
    emails: Tuple[str, ...]


def team_access_of(user_profile: Any) -> Optional[Tuple[TeamAccess, ...]]:
    """The ``access`` list of a /users/me answer; None when the answer carries no list."""
    entries = user_profile.get("access") if isinstance(user_profile, dict) else None
    if not isinstance(entries, list):
        return None
    return tuple(_team_access(entry) for entry in entries if isinstance(entry, dict))


def roles_of(user_profile: Any) -> Tuple[str, ...]:
    roles = user_profile.get("roles") if isinstance(user_profile, dict) else None
    return _items_of(roles, str)


def caller_scope_for_team(
    access: Optional[Sequence[TeamAccess]], team_id: str, roles: Sequence[str]
) -> CallerScope:
    """What the caller may see in ``team_id``.

    No access list means a platform that predates it: the whole team, unless the
    stored roles make the caller a Member. A team the list leaves out reads nobody.
    Both of those Member-less answers are ``ScopeKind.NONE``, which the server does
    not enforce: the platform refuses such a caller itself.
    """
    if access is None:
        kind = ScopeKind.NONE if ROLE_MEMBER in roles else ScopeKind.TEAM
        return CallerScope(kind=kind)
    entry = next((entry for entry in access if entry.team_id == team_id), None)
    if entry is None:
        return CallerScope(kind=ScopeKind.NONE)
    kind = _KIND_BY_ACCESS_KIND.get(entry.kind, ScopeKind.NONE)
    if kind is ScopeKind.TEAM or kind is ScopeKind.NONE:
        return CallerScope(kind=kind)
    department_ids = entry.department_ids if kind is ScopeKind.DEPARTMENTS else ()
    return CallerScope(kind=kind, department_ids=department_ids, own_emails=entry.emails)


def _team_access(entry: Mapping[str, Any]) -> TeamAccess:
    return TeamAccess(
        team_id=str(entry.get("teamId") or ""),
        kind=str(entry.get("kind") or ""),
        department_ids=_items_of(entry.get("departmentIds"), int),
        emails=_items_of(entry.get("emails"), str),
    )


def _items_of(values: Any, item_type: type) -> Tuple[Any, ...]:
    if not isinstance(values, list):
        return ()
    return tuple(
        value for value in values if isinstance(value, item_type) and not isinstance(value, bool)
    )
