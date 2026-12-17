"""Whether this server can send AI usage and tool events to Revenium metering, and what it says when it cannot."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import FrozenSet, Iterable, List, Mapping, Optional, Tuple

from ..auth import auth_mode
from .error_handling import ErrorCodes, ToolError
from .tool_surface import domain_for, tool_call

SUBMIT_ACTION = "submit_ai_transaction"
TOOL_EVENT_ACTIONS: FrozenSet[str] = frozenset({"meter_event", "record_event"})

SUBMISSION_NEEDS_METERING_KEY = (
    "Submitting AI usage is not available here: it needs a Revenium metering API key, "
    "and this server acts with your Revenium sign-in, which cannot submit usage."
)
SEND_USAGE_INSTEAD = (
    "Send usage from your application through a Revenium SDK or middleware set up "
    "with a metering API key."
)
SUBMISSION_UNAVAILABLE_NOTE = f"{SUBMISSION_NEEDS_METERING_KEY} {SEND_USAGE_INSTEAD}"

TOOL_EVENTS_NEED_METERING_KEY = (
    "Recording tool events is not available here: it needs a Revenium metering API key, "
    "and this server acts with your Revenium sign-in, which cannot record them."
)
SEND_TOOL_EVENTS_INSTEAD = (
    "Send tool events from your application through a Revenium SDK or middleware set up "
    "with a metering API key, such as meter_tool or report_tool_call in the Python SDK."
)
TOOL_EVENTS_UNAVAILABLE_NOTE = f"{TOOL_EVENTS_NEED_METERING_KEY} {SEND_TOOL_EVENTS_INSTEAD}"


@dataclass(frozen=True)
class _MeteringWrite:
    """Actions of one tool that write to the metering endpoint, and the refusal they get without a metering key."""

    actions: FrozenSet[str]
    needs_key: str
    send_instead: str
    suggestions: Tuple[str, ...]


_METERING_WRITES: Mapping[str, _MeteringWrite] = MappingProxyType(
    {
        "manage_metering": _MeteringWrite(
            actions=frozenset({SUBMIT_ACTION}),
            needs_key=SUBMISSION_NEEDS_METERING_KEY,
            send_instead=SEND_USAGE_INSTEAD,
            suggestions=(
                f"{tool_call('manage_metering', 'get_integration_guide')} shows how to send "
                "usage from your code with a metering API key.",
                f"{tool_call('manage_metering', 'validate')} checks a transaction payload "
                "without sending it.",
            ),
        ),
        "manage_tools": _MeteringWrite(
            actions=TOOL_EVENT_ACTIONS,
            needs_key=TOOL_EVENTS_NEED_METERING_KEY,
            send_instead=SEND_TOOL_EVENTS_INSTEAD,
            suggestions=(
                f"{tool_call('manage_tools', 'list_events')} reads the tool events already recorded.",
            ),
        ),
    }
)


def submission_text(available: str, unavailable: str = "") -> str:
    """The help text for a server that can submit usage, or the one for a server that cannot."""
    return available if auth_mode.usage_submission_available() else unavailable


def _metering_writes_of(tool_name: str) -> Optional[_MeteringWrite]:
    try:
        return _METERING_WRITES.get(domain_for(tool_name).key)
    except KeyError:
        return None


def _metering_write(tool_name: str, action: str) -> Optional[_MeteringWrite]:
    write = _metering_writes_of(tool_name)
    return write if write is not None and action in write.actions else None


def _left_out(tool_name: str, action: str) -> bool:
    return not auth_mode.usage_submission_available() and _metering_write(tool_name, action) is not None


def without_refused_metering_writes(tool_name: str, actions: Iterable[str]) -> List[str]:
    """The ``actions`` of ``tool_name`` this server offers: without a metering key, its metering writes are left out."""
    return [action for action in actions if not _left_out(tool_name, action)]


def nothing_runs_sentence(public_name: str) -> str:
    """What stands in for a tool's empty action list, with the reason when leaving out its metering writes emptied it."""
    write = _metering_writes_of(public_name)
    if write is None or auth_mode.usage_submission_available():
        return f"{public_name} has no action to run."
    return f"{public_name} has no action to run. {write.needs_key} {write.send_instead}"


def refuse_metering_write_without_metering_key(tool_name: str, action: str) -> None:
    """Refuse an action that writes to the metering endpoint, dry run included, on a server without a metering key."""
    if auth_mode.usage_submission_available():
        return
    write = _metering_write(tool_name, action)
    if write is None:
        return
    raise ToolError(
        message=f"{write.needs_key} Nothing was sent. {write.send_instead}",
        error_code=ErrorCodes.BUSINESS_RULE_VIOLATION,
        field="action",
        value=action,
        suggestions=list(write.suggestions),
    )
