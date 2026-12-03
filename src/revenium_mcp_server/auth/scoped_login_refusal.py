"""What a Member or Department Admin is told about a request Revenium does not answer for them.

The platform refuses these logins every endpoint outside a short allowlist
(``auth/scoped_caller_policy.py``). ReveniumClient refuses such a request before
sending it, and turns a 403 that names no cause of its own into the same
refusal, so no tool's own handling can report it as a missing record, a
disabled feature or an API-key problem. Each refusal is noted on the tool call
running at the time (``ScopedCall``), which the tool layer
(``common/scoped_login_answer.py``) reads once the call ends. A usage report
the analytics host cannot cut to the login's reach (``OVERSIZED_REACH_STATUS`` ``OVERSIZED_REACH_CODE``)
is a refusal too, of a request the login may make.

A leaf of the client: nothing here imports the tool layer.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator, List, Mapping, Optional

from ..endpoint_registry import _resolved_app_base_url
from ..tool_error import ErrorCodes, ToolError
from .caller_scope import ScopedLogin
from .scoped_caller_policy import ACTIONS_OPEN_TO, USAGE_REPORTS, opens_action


@dataclass(frozen=True)
class _LoginWording:
    sees: str
    usage_page_name: str
    usage_page_path: str
    usage_figures: str
    usage_reach: str
    oversized_reach: str


_WORDING: Mapping[ScopedLogin, _LoginWording] = {
    ScopedLogin.MEMBER: _LoginWording(
        sees="you see only your own usage",
        usage_page_name="My usage",
        usage_page_path="/my-usage",
        usage_figures="your usage figures",
        usage_reach="your own usage",
        oversized_reach="your own usage is too large for it",
    ),
    ScopedLogin.DEPARTMENT_ADMIN: _LoginWording(
        sees="you see the departments you are named on",
        usage_page_name="My department",
        usage_page_path="/my-department",
        usage_figures="your departments' usage figures",
        usage_reach="the departments you are named on and your own usage",
        oversized_reach="the departments you are named on are too large for it",
    ),
}

OVERSIZED_REACH_CODE = "DEPARTMENT_TOO_LARGE"
OVERSIZED_REACH_STATUS = 422


class ScopedLoginRefused(ToolError):
    """A request Revenium does not answer for a Member or Department Admin login."""

    def __init__(self, message: str, login: ScopedLogin) -> None:
        super().__init__(message=message, error_code=ErrorCodes.API_AUTHORIZATION)
        self.login = login
        self.stated = False

    @property
    def brief(self) -> str:
        """The refusal in a few words, for an answer that goes on without the refused part."""
        return f"not available to a {self.login.value} login"

    def mark_stated(self) -> None:
        """The tool's answer tells the caller of this refusal, so the call's answer does not add it again."""
        self.stated = True


@dataclass
class ScopedCall:
    """One tool call of a scoped login, and every refusal its requests met."""

    login: ScopedLogin
    public_tool: str
    action: str
    refusals: List[ScopedLoginRefused] = field(default_factory=list)

    @property
    def rendered(self) -> str:
        return f"{self.public_tool}(action='{self.action}')"

    @property
    def is_open(self) -> bool:
        return opens_action(self.login, self.public_tool, self.action)

    @property
    def unstated_refusals(self) -> List[ScopedLoginRefused]:
        return [refusal for refusal in self.refusals if not refusal.stated]


# One object per tool call, mutated and never re-bound: a task the tool spawns
# runs on a copy of this context, so only a mutation reaches the call.
_running_call: ContextVar[Optional[ScopedCall]] = ContextVar("scoped_call", default=None)


@contextmanager
def running(call: ScopedCall) -> Iterator[ScopedCall]:
    """Note every refusal raised inside the block on ``call``."""
    token = _running_call.set(call)
    try:
        yield call
    finally:
        _running_call.reset(token)


def scoped_login_overview(login: ScopedLogin) -> str:
    """Who the caller is signed in as, what works for them here, and where their usage is."""
    wording = _WORDING[login]
    return "\n\n".join(
        [
            f"You are signed in to Revenium as a {login.value}, so {wording.sees}.",
            _available_actions(login),
            (
                f"{' and '.join(USAGE_REPORTS)} report cost, requests and tokens for "
                f"{wording.usage_reach} only, not for the whole team."
            ),
            (
                f"For {wording.usage_figures}, open {wording.usage_page_name} in the Revenium app: "
                f"{_resolved_app_base_url().rstrip('/')}{wording.usage_page_path}"
            ),
        ]
    )


def _available_actions(login: ScopedLogin) -> str:
    lines = [f"What a {login.value} login can use through this server:"]
    lines += [f"- {tool}: {', '.join(actions)}" for tool, actions in ACTIONS_OPEN_TO[login].items()]
    lines.append(
        "Help actions that read nothing from Revenium, such as get_capabilities "
        "and get_examples, work on every tool."
    )
    return "\n".join(lines)


def usage_reach_note(login: ScopedLogin) -> str:
    """What a usage report answered for ``login`` covers, for the end of that answer."""
    return (
        f"These figures cover only {_WORDING[login].usage_reach}, the reach of your "
        f"{login.value} login, not the whole team. A person outside it is answered with "
        "no rows, not an error."
    )


def not_available(login: ScopedLogin, request: str) -> ScopedLoginRefused:
    return ScopedLoginRefused(
        f"{request} is not available to a {login.value} login.\n\n" + scoped_login_overview(login),
        login,
    )


def _refused_upstream(login: ScopedLogin, request: str, platform_reason: str) -> ScopedLoginRefused:
    return ScopedLoginRefused(
        f"Revenium refused {request} for your {login.value} login ({platform_reason}). "
        "The record may not exist, or it lies outside what this login can see.\n\n"
        + scoped_login_overview(login),
        login,
    )


def _noted(refusal: ScopedLoginRefused) -> ScopedLoginRefused:
    call = _running_call.get()
    if call is not None:
        call.refusals.append(refusal)
    return refusal


def refusal_before_sending(login: ScopedLogin, method: str, endpoint: str) -> ScopedLoginRefused:
    """The refusal of a request the platform closes to ``login``, noted on the running call."""
    call = _running_call.get()
    if call is None:
        return not_available(login, "This request")
    if not call.is_open:
        return _noted(not_available(login, call.rendered))
    request = f"{method.upper()} {endpoint.split('?', 1)[0]}"
    return _noted(
        ScopedLoginRefused(
            f"Part of {call.rendered} needs {request}, which is not available to a "
            f"{login.value} login.\n\n" + scoped_login_overview(login),
            login,
        )
    )


def refusal_from_platform(login: ScopedLogin, platform_reason: str) -> ScopedLoginRefused:
    """The refusal of a request the platform answered with a bare 403, noted on the running call."""
    call = _running_call.get()
    if call is None:
        return _refused_upstream(login, "this request", platform_reason)
    if not call.is_open:
        return _noted(not_available(login, call.rendered))
    return _noted(_refused_upstream(login, call.rendered, platform_reason))


def refusal_of_an_oversized_reach(login: ScopedLogin, platform_reason: str) -> ScopedLoginRefused:
    """The refusal of a usage report whose cut to ``login``'s reach is too large, noted on the running call."""
    call = _running_call.get()
    request = call.rendered if call is not None else "this request"
    return _noted(
        ScopedLoginRefused(
            f"Revenium cannot cut {request} to your {login.value} login: "
            f"{_WORDING[login].oversized_reach} ({platform_reason}). "
            "A shorter period or other filters do not change this.\n\n"
            + scoped_login_overview(login),
            login,
        )
    )
