"""How each tool call answers a Member or Department Admin sign-in.

``answer_within_caller_scope`` runs each tool call. A change the login may not
make is refused before the tool runs, dry runs included, and so is an argument
the platform refuses the login on an action it opens. While the tool runs,
every refusal the client raises (``auth/scoped_login_refusal.py``) is noted on
the call. When the action is not one the login may run and any of its requests
was refused, the caller gets the refusal whatever the tool made of it. When the
action is open to the login and the tool carried on past a refusal without
telling the caller, the answer states it; when the call then fails, the failure
is the refusal only if it was raised from it, and otherwise carries it. A usage
report the analytics host cut to the login ends by saying what it covers.
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable, FrozenSet, List, Mapping, Optional, Tuple, Union

from mcp.types import EmbeddedResource, ImageContent, TextContent

from ..auth.caller_scope import ScopedLogin
from ..auth.scoped_caller_policy import closed_arguments, reports_usage
from ..auth.scoped_login_refusal import (
    ScopedCall,
    ScopedLoginRefused,
    not_available,
    running,
    scoped_login_overview,
    usage_reach_note,
)
from ..auth.tenant_context import TenantContext
from ..tool_error import ToolError
from .tool_surface import ToolSide, domain_for, public_tool_for

ToolResult = List[Union[TextContent, ImageContent, EmbeddedResource]]

# Keyed by the public tool ``public_tool_for`` resolves (``ScopedCall.public_tool``),
# not the domain name the call arrives with: ``get_system_setup``, not ``manage_system_setup``.
SETUP_OVERVIEW_ACTIONS: FrozenSet[Tuple[str, str]] = frozenset(
    {
        ("get_system_setup", "show_welcome"),
        ("get_system_setup", "setup_checklist"),
        ("system_diagnostics", "system_health"),
        ("system_diagnostics", "onboarding_status"),
    }
)


def _scoped_call(ctx: Optional[TenantContext], tool_name: str, action: str) -> Optional[ScopedCall]:
    scope = ctx.caller_scope if ctx is not None else None
    login = scope.scoped_login if scope is not None else None
    if login is None:
        return None
    try:
        public_tool = public_tool_for(tool_name, action)
    except KeyError:
        public_tool = tool_name
    return ScopedCall(login=login, public_tool=public_tool, action=action)


def _changes_data(tool_name: str, action: str) -> bool:
    try:
        return domain_for(tool_name).serving_side(action) is ToolSide.WRITE
    except KeyError:
        return False


async def answer_within_caller_scope(
    ctx: Optional[TenantContext],
    tool_name: str,
    action: str,
    arguments: Mapping[str, Any],
    run: Callable[[], Awaitable[ToolResult]],
) -> ToolResult:
    """Run one tool call, answering a scoped login for what the platform does not open to it.

    Whole-team callers, and callers whose scope is unknown, run unchanged.
    """
    call = _scoped_call(ctx, tool_name, action)
    if call is None:
        return await run()
    if (call.public_tool, action) in SETUP_OVERVIEW_ACTIONS:
        return _overview_answer(call.login)
    if _changes_data(tool_name, action) and not call.is_open:
        raise not_available(call.login, call.rendered)
    refused = closed_arguments(call.public_tool, action, arguments)
    if refused:
        raise not_available(call.login, f"{call.rendered} with {' or '.join(refused)}")
    with running(call):
        try:
            result = await run()
        except ScopedLoginRefused:
            raise
        except Exception as failure:
            _raise_a_refusal_behind_the_failure(call, failure)
            _state_the_refusals_on_the_failure(call, failure)
            raise
    _raise_a_closed_actions_refusal(call)
    return [*result, *_reach_of_a_usage_report(call), *_statement_of_unstated_refusals(call)]


def _reach_of_a_usage_report(call: ScopedCall) -> ToolResult:
    if not reports_usage(call.public_tool, call.action):
        return []
    return [TextContent(type="text", text=usage_reach_note(call.login))]


def _raise_a_closed_actions_refusal(call: ScopedCall, cause: Optional[BaseException] = None) -> None:
    if call.refusals and not call.is_open:
        raise not_available(call.login, call.rendered) from cause


def _raise_a_refusal_behind_the_failure(call: ScopedCall, failure: BaseException) -> None:
    _raise_a_closed_actions_refusal(call, cause=failure)
    chain = _chain_of(failure)
    behind = [refusal for refusal in call.unstated_refusals if refusal in chain]
    if behind:
        raise behind[0] from None


def _chain_of(failure: BaseException) -> List[BaseException]:
    chain: List[BaseException] = []
    link: Optional[BaseException] = failure
    while link is not None and link not in chain:
        chain.append(link)
        link = link.__cause__ or link.__context__
    return chain


def _unstated_messages(call: ScopedCall) -> List[str]:
    return list(dict.fromkeys(refusal.message for refusal in call.unstated_refusals))


def _state_the_refusals_on_the_failure(call: ScopedCall, failure: BaseException) -> None:
    messages = _unstated_messages(call)
    if not messages:
        return
    text = "\n\n".join([str(failure), *messages])
    if isinstance(failure, ToolError):
        failure.message = text
    failure.args = (text,)


def _statement_of_unstated_refusals(call: ScopedCall) -> ToolResult:
    return [
        TextContent(type="text", text=f"This answer is incomplete. {message}")
        for message in _unstated_messages(call)
    ]


def _overview_answer(login: ScopedLogin) -> ToolResult:
    return [TextContent(type="text", text=scoped_login_overview(login))]
