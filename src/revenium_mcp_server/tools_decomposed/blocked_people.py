"""list_blocked_people: everyone a budget is blocking right now (platform operation list_blocked_people).

The answer is the platform's, unchanged, under a header. The header states
what the list covers, the shared budgets blocking everyone apart from the people
listed one by one (the platform counts only the latter), names each person with
the budgets blocking them in the order the platform gave, and quotes rather than
rewords the caveats of the operation's description and schema that bear on the
answer. A figure the platform leaves out is never written as 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from ..common.answer_parts import as_dict, as_list, header_text, is_count
from ..common.error_handling import ErrorCodes, ToolError
from ..common.one_line import quoted
from ..common.validation import is_blank

LIST_BLOCKED_PEOPLE_ACTION = "list_blocked_people"
OFFSET_ARGUMENT = "offset"
DIRECTION_ARGUMENT = "direction"
SORT_ARGUMENT = "sort"

BLOCKED_PEOPLE_SORTS = ("person", "department", "budget", "used", "limit", "resets")
BLOCKED_PEOPLE_DIRECTIONS = ("asc", "desc")

# Quoted from the platform's list_blocked_people operation and its BlockedPeopleAnswer
# schema (specs/openapi/hypercurrent.json); tests/unit/test_openapi_contract.py fails
# when one stops being the platform's text.
BLOCKING_EVERYONE_QUOTE = (
    "one that names nobody blocks everyone it lets through (one blockingEveryone entry, not repeated per person)"
)
UNCOUNTED_BUDGETS_QUOTE = (
    "A budget whose people cannot be listed one by one (a shared budget that matches people by pattern, "
    "exclusion or department, a budget on a tool metric, or a per-person budget compiled without a window) "
    "is named in uncountedBudgets and makes the answer PARTIAL."
)
SNAPSHOT_QUOTE = (
    "The list is a picture the rule compiler takes every 30 seconds and keeps 2 minutes, while metering "
    "judges per-person budgets on live spend, so for up to about 2 minutes it can disagree with the person "
    "page; asOf says how old it is."
)
SCOPED_LOGINS_QUOTE = "A Department Admin is answered about their departments only; a Member is refused."
STARTING_UP_QUOTE = (
    "For up to 5 minutes after Check limits is switched on, per-person blocks may be missing and the answer is PARTIAL."
)
AMOUNT_SORT_QUOTE = (
    "used and limit sort by unit first (dollars, then other metrics by name) in both directions, then by amount; "
    "used ranks a row with no figure above every amount, in name order, so first when descending and last when "
    "ascending"
)
HIDDEN_COUNT_QUOTE = "Counted in count but left out of people: only budgets hidden from the viewer block them."
NOT_COMPUTED_QUOTE = "NOT_COMPUTED: nothing could be said."
OPERATION_QUOTES = (
    BLOCKING_EVERYONE_QUOTE,
    UNCOUNTED_BUDGETS_QUOTE,
    SNAPSHOT_QUOTE,
    SCOPED_LOGINS_QUOTE,
    STARTING_UP_QUOTE,
    AMOUNT_SORT_QUOTE,
)
SCHEMA_QUOTES = {"hiddenCount": HIDDEN_COUNT_QUOTE, "status": NOT_COMPUTED_QUOTE}

LIST_BLOCKED_PEOPLE_NOTE = (
    "list_blocked_people lists everyone a budget is blocking right now, across the team or, with "
    "department_id, one department and its sub-departments, 25 people a page, each with the budgets "
    "blocking them, strongest first. It counts only budgets that really stop calls; warn-only, Shadow and "
    f'advisory budgets and alerts never block anyone. In the platform\'s words: "{BLOCKING_EVERYONE_QUOTE}"; '
    f'"{UNCOUNTED_BUDGETS_QUOTE}" "{STARTING_UP_QUOTE}" "{SNAPSHOT_QUOTE}" "{SCOPED_LOGINS_QUOTE}" '
    f'hiddenCount: "{HIDDEN_COUNT_QUOTE}" count is the people counted one by one, hiddenCount of them not '
    "listed; the people a blockingEveryone budget reaches are stated apart and may include some of them. "
    "A NOT_COMPUTED answer has no count "
    f"and never means nobody is blocked. sort is one of {', '.join(BLOCKED_PEOPLE_SORTS)} (omitted: by number of blocking budgets), "
    f'and "{AMOUNT_SORT_QUOTE}"; direction is {" or ".join(BLOCKED_PEOPLE_DIRECTIONS)}. '
    "When nextOffset is a number, send it as offset to read the next page; page and size do not apply, "
    "and every other narrowing, rule_id included, is refused. To ask about one person or one department, "
    "use check_limits; to list who one budget blocks, use get_enforcement_rule_roster with band BLOCKED."
)

_COVERS_WORDS = {"TEAM": "across the team", "YOUR_DEPARTMENTS": "across your departments"}
_NOT_COMPUTED_REASON_WORDS = {
    "NOT_COMPILED": "the budgets have not been compiled yet",
    "SOURCES_MISSING": "no source of blocks could be read",
    "TOO_LARGE": "the team is too large for this list",
}
_SOURCE_WORDS = {"DEPARTMENT_CAPS": "department caps", "PER_PERSON_RULES": "per-person budgets"}
COMPUTED = "COMPUTED"
PARTIAL = "PARTIAL"
NOT_COMPUTED = "NOT_COMPUTED"
_PER_PERSON_SOURCE = "PER_PERSON_RULES"
_AMOUNT_SORTS = ("used", "limit")
_DEPARTMENT_COVERS = "DEPARTMENT"
_SOME_CALLS = "SOME_CALLS"
_HIDDEN_BUDGET = "a budget hidden from you"
# Every field path blocked_people_header reads, pinned against the generated model by the
# contract tests.
BLOCKED_PEOPLE_HEADER_FIELDS = (
    ("status",),
    ("notComputed",),
    ("notComputedReason",),
    ("asOf",),
    ("covers",),
    ("department", "name"),
    ("department", "id"),
    ("peopleInView",),
    ("blockingEveryone", "budget", "name"),
    ("blockingEveryone", "budget", "callCondition", "scope"),
    ("blockingEveryone", "peopleCount"),
    ("uncountedBudgets", "name"),
    ("count",),
    ("hiddenCount",),
    ("offset",),
    ("nextOffset",),
    ("people", "label"),
    ("people", "email"),
    ("people", "key"),
    ("people", "department", "name"),
    ("people", "blockedBy", "name"),
    ("people", "blockedBy", "callCondition", "scope"),
)


@dataclass(frozen=True)
class BlockedPeopleRequest:
    """What one list_blocked_people call asks the platform for, every part optional."""

    offset: Optional[int] = None
    department_id: Optional[int] = None
    sort: Optional[str] = None
    direction: Optional[str] = None

    def next_page_call(self, next_offset: int) -> str:
        narrowing = [
            f"{name}={value!r}"
            for name, value in (("department_id", self.department_id), ("sort", self.sort), ("direction", self.direction))
            if value is not None
        ]
        return f"{LIST_BLOCKED_PEOPLE_ACTION}({', '.join([f'offset={next_offset}', *narrowing])})"


def _choice(arguments: Dict[str, Any], name: str, choices: tuple, refusal: str) -> Optional[str]:
    raw = arguments.get(name)
    if is_blank(raw):
        return None
    value = str(raw).strip().lower()
    if value not in choices:
        raise ToolError(
            message=f"{refusal}, got {raw!r}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            field=name,
            value=raw,
            suggestions=[f"{LIST_BLOCKED_PEOPLE_ACTION}({name}={choices[0]!r})"],
        )
    return value


def sort_of(arguments: Dict[str, Any]) -> Optional[str]:
    return _choice(
        arguments,
        SORT_ARGUMENT,
        BLOCKED_PEOPLE_SORTS,
        f"{SORT_ARGUMENT} for {LIST_BLOCKED_PEOPLE_ACTION} must be one of {', '.join(BLOCKED_PEOPLE_SORTS)}",
    )


def direction_of(arguments: Dict[str, Any]) -> Optional[str]:
    return _choice(arguments, DIRECTION_ARGUMENT, BLOCKED_PEOPLE_DIRECTIONS, f"{DIRECTION_ARGUMENT} must be asc or desc")


SHARED_PAGING_DEFAULTS = {"page": 0, "size": 20}


def refuse_shared_paging(arguments: Dict[str, Any]) -> None:
    """Refuse a page or size other than the tool's defaults: this read pages by offset alone."""
    for name, default in SHARED_PAGING_DEFAULTS.items():
        raw = arguments.get(name)
        if is_blank(raw) or str(raw).strip() == str(default):
            continue
        raise ToolError(
            message=(
                f"{LIST_BLOCKED_PEOPLE_ACTION} pages by offset, 25 people a page, and does not "
                f"read page or size, got {name}={raw!r}"
            ),
            error_code=ErrorCodes.INVALID_PARAMETER,
            field=name,
            value=raw,
            suggestions=["Send nextOffset from the previous list_blocked_people answer as offset."],
        )


def offset_refusal(raw: Any) -> ToolError:
    return ToolError(
        message=f"{OFFSET_ARGUMENT} must be a whole number of people, 0 or more, got {raw!r}",
        error_code=ErrorCodes.INVALID_PARAMETER,
        field=OFFSET_ARGUMENT,
        value=raw,
        suggestions=["Send nextOffset from the previous list_blocked_people answer."],
    )


def _people(count: Any) -> str:
    return "1 person" if count == 1 else f"{count:,} people"


def _where(answer: Dict[str, Any]) -> str:
    covers = answer.get("covers")
    if covers == _DEPARTMENT_COVERS:
        department = as_dict(answer.get("department"))
        return f"in {quoted(header_text(department.get('name')))} (department {department.get('id')}) and its sub-departments"
    return _COVERS_WORDS.get(str(covers), "across what you may see")


def _summary_line(answer: Dict[str, Any]) -> str:
    where = _where(answer)
    status = answer.get("status")
    count = answer.get("count")
    if status == NOT_COMPUTED or not is_count(count):
        reason = answer.get("notComputedReason")
        words = _NOT_COMPUTED_REASON_WORDS.get(str(reason), "the platform gave no count")
        return (
            f"Who is blocked right now {where} could not be computed: {words} ({header_text(reason)}). "
            f'This does not mean nobody is blocked. Revenium: "{NOT_COMPUTED_QUOTE}"'
        )
    at_least = "" if status == COMPUTED else "at least "
    listed = f"{at_least}{_people(count)} counted one by one"
    everyone = len(as_list(answer.get("blockingEveryone")))
    if everyone:
        budgets = "1 shared budget lets" if everyone == 1 else f"{everyone} shared budgets let"
        besides = f", and {listed}, who may be among them" if count else "; nobody else is counted one by one"
        listed = f"everyone {budgets} through (named below){besides}"
    as_of = f", as of {header_text(answer['asOf'])}" if answer.get("asOf") else ""
    in_view = answer.get("peopleInView")
    covered = f" The list covers {_people(in_view)} in the directory." if is_count(in_view) else ""
    return f"Blocked right now {where}: {listed}{as_of}.{covered}"


def _budget_name(budget: Any) -> str:
    name = as_dict(budget).get("name")
    return quoted(header_text(name)) if name else _HIDDEN_BUDGET


def _blocking_budget(budget: Any) -> str:
    some_calls = as_dict(as_dict(budget).get("callCondition")).get("scope") == _SOME_CALLS
    return _budget_name(budget) + (" (some calls only)" if some_calls else "")


def _everyone_lines(answer: Dict[str, Any]) -> List[str]:
    entries = [as_dict(entry) for entry in as_list(answer.get("blockingEveryone"))]
    if not entries:
        return []
    lines = []
    for entry in entries:
        reach = entry.get("peopleCount")
        in_view = f": {_people(reach)} in view" if is_count(reach) else ""
        budget = entry.get("budget")
        name = _blocking_budget(budget) if budget else _HIDDEN_BUDGET.capitalize()
        lines.append(f"{name} blocks everyone it lets through{in_view}.")
    lines.append(f'They are stated once, not per person. Revenium: "{BLOCKING_EVERYONE_QUOTE}."')
    return lines


def _uncounted_lines(answer: Dict[str, Any]) -> List[str]:
    budgets = as_list(answer.get("uncountedBudgets"))
    if not budgets:
        return []
    names = "; ".join(_budget_name(budget) for budget in budgets)
    return [f"Not counted person by person: {names}.", f'Revenium: "{UNCOUNTED_BUDGETS_QUOTE}"']


def _not_read_line(answer: Dict[str, Any]) -> List[str]:
    sources = as_list(answer.get("notComputed"))
    if not sources or answer.get("status") == NOT_COMPUTED:
        return []
    return [f"Not read: {', '.join(_SOURCE_WORDS.get(str(source), header_text(source)) for source in sources)}."]


def _starting_up_line(answer: Dict[str, Any]) -> List[str]:
    per_person_unread = _PER_PERSON_SOURCE in as_list(answer.get("notComputed"))
    if answer.get("status") != PARTIAL or not per_person_unread:
        return []
    return [f'Revenium: "{STARTING_UP_QUOTE}"']


def _amount_sort_line(request: BlockedPeopleRequest) -> List[str]:
    if request.sort not in _AMOUNT_SORTS:
        return []
    return [f'Sorted by {request.sort}. Revenium: "{AMOUNT_SORT_QUOTE}."']


def _hidden_line(answer: Dict[str, Any]) -> List[str]:
    hidden = answer.get("hiddenCount")
    if not is_count(hidden) or hidden < 1:
        return []
    return [f'{hidden:,} of them are not listed. Revenium: "{HIDDEN_COUNT_QUOTE}"']


def page_line(offset: Any, next_offset: Any, shown: int, call_from: Callable[[int], str]) -> Optional[str]:
    """Which blocked people one page holds, when there is more than one page, and the call that reads on.

    ``call_from`` renders the call that lists from a given offset.
    """
    start = offset if is_count(offset) else 0
    more = is_count(next_offset)
    if shown == 0:
        if more:
            return f"Nobody is listed on this page. More are blocked: {call_from(next_offset)} lists the next ones."
        return f"Nobody is listed from offset {start}." if start > 0 else None
    if start == 0 and not more:
        return None
    listed = f"Listed here: blocked people {start + 1} to {start + shown}."
    if not more:
        return listed
    return f"{listed} More are blocked: {call_from(next_offset)} lists the next ones."


def _page_line(answer: Dict[str, Any], request: BlockedPeopleRequest) -> List[str]:
    shown = len(as_list(answer.get("people")))
    line = page_line(answer.get("offset"), answer.get("nextOffset"), shown, request.next_page_call)
    return [line] if line else []


def _person_line(row: Any) -> str:
    person = as_dict(row)
    label = quoted(header_text(person.get("label") or person.get("key")))
    email = person.get("email")
    who = f"{label} ({header_text(email)})" if email and email != person.get("label") else label
    department = as_dict(person.get("department")).get("name")
    where = f", department {quoted(header_text(department))}" if department else ""
    budgets = "; ".join(_blocking_budget(budget) for budget in as_list(person.get("blockedBy")))
    return f"- {who}{where}: {budgets}"


def blocked_people_header(answer: Any, request: BlockedPeopleRequest) -> str:
    """The lines above the platform's answer, with no blank line among them."""
    payload = as_dict(answer)
    lines = [_summary_line(payload)]
    lines += _not_read_line(payload)
    lines += _starting_up_line(payload)
    lines += _everyone_lines(payload)
    lines += _uncounted_lines(payload)
    lines += _hidden_line(payload)
    lines += _page_line(payload, request)
    lines += _amount_sort_line(request)
    lines += [_person_line(row) for row in as_list(payload.get("people"))]
    if payload.get("asOf"):
        lines.append(f'Revenium: "{SNAPSHOT_QUOTE}"')
    lines.append("Read-only: this action changes nothing.")
    return "\n".join(lines)
