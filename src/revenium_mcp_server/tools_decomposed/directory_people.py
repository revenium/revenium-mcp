"""Find people in a team's directory by the start of their email or name.

search_directory_people reads the platform's people search, the lookup behind
the Check limits page (POST /v2/api/directory/persons/search). It turns a partial
name or address into the email that check_limits and the department actions take.
"""

from typing import Any, Dict, List, NoReturn, Optional

from ..auth.caller_scope import ScopedLogin
from ..auth.scoped_login_refusal import caller_may_run, names_a_feature_gate, running_login
from ..client import ReveniumAPIError, ReveniumClient
from ..common.error_handling import (
    ErrorCodes,
    ToolError,
    create_structured_validation_error,
)
from ..common.one_line import one_line, quoted
from ..common.tool_surface import tool_call

SEARCH_DIRECTORY_PEOPLE = "search_directory_people"

# MATCH_LIMIT, MIN_QUERY_LENGTH and MAX_QUERY_LENGTH of hypercurrent's DirectoryPersonSearchService.
SEARCH_MATCH_LIMIT = 8
QUERY_MIN_LENGTH = 2
QUERY_MAX_LENGTH = 320

# Department.name is a 256-character column upstream; names shown beside it get the same bound.
_SHOWN_TEXT_MAX_LENGTH = 256

_TEAM_NOT_FOUND_MESSAGE = "team not found"
_AMBIENT_TEAM = "(ambient team)"

DIRECTORY_SEARCH_MATCH_NOTE = (
    "search_directory_people lists up to "
    f"{SEARCH_MATCH_LIMIT} active people in the team's directory whose primary email, "
    "directory name or that name's last word, or Revenium account full or last name, "
    "starts with query, ignoring case, in email order, each with their name and primary "
    "department today."
)

DIRECTORY_SEARCH_QUERY_NOTE = (
    f"query is the start of an email, a name or a last name: {QUERY_MIN_LENGTH} to "
    f"{QUERY_MAX_LENGTH} characters after trimming, with no control characters."
)

DIRECTORY_SEARCH_ACCESS_NOTE = (
    "The platform serves the people search only where Check limits is on for the team. "
    "Administrator and Read Only logins search the whole team; a Department Admin finds only "
    "people whose primary department is one they administer; a Member login is refused before "
    "anything is sent."
)

CHECK_LIMITS_OTHER_TEAM_NOTE = (
    "check_limits reads only the team this connection is signed in to, so it cannot say "
    "whether a person found with team_id is blocked in that team."
)

DEPARTMENT_ADMIN_SEARCH_REACH = (
    "As a Department Admin you find only people whose primary department is one you administer."
)

TOP_LEVEL_QUERY_ALTERNATIVE = (
    "A list takes its search text inside filters, as filters={'query': ...}"
)


def _is_iso_control(char: str) -> bool:
    """Kotlin's Char.isISOControl, the test the platform refuses a query by."""
    code_point = ord(char)
    return code_point <= 0x1F or 0x7F <= code_point <= 0x9F


def validated_query(arguments: Dict[str, Any]) -> str:
    """The trimmed query, or a refusal for one the platform would answer with 422."""
    raw = arguments.get("query")
    query = raw.strip() if isinstance(raw, str) else ""
    if QUERY_MIN_LENGTH <= len(query) <= QUERY_MAX_LENGTH and not any(map(_is_iso_control, query)):
        return query
    raise create_structured_validation_error(
        message="query must be the start of an email or a name",
        field="query",
        value=raw[:QUERY_MAX_LENGTH] if isinstance(raw, str) else raw,
        suggestions=[DIRECTORY_SEARCH_QUERY_NOTE],
        examples={"usage": f"{SEARCH_DIRECTORY_PEOPLE}(query='ada')"},
    )


def _team_scope(arguments: Dict[str, Any]) -> Optional[str]:
    team_id = arguments.get("team_id")
    return team_id.strip() if isinstance(team_id, str) and team_id.strip() else None


def _shown_text(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    return one_line(value, _SHOWN_TEXT_MAX_LENGTH) or None


def normalize_match(entry: Any) -> Optional[Dict[str, Optional[str]]]:
    """One match as its email, name and department, or None for an entry with no email."""
    if not isinstance(entry, dict):
        return None
    email = _shown_text(entry.get("email"))
    if email is None:
        return None
    return {
        "email": email,
        "displayName": _shown_text(entry.get("displayName")),
        "department": _shown_text(entry.get("department")),
    }


def _read_matches(response: Any) -> Dict[str, Any]:
    if not isinstance(response, list):
        return {
            "people": [],
            "warning": (
                "The platform answered with something other than a list of people; "
                "nothing could be read from it."
            ),
        }
    people = [match for match in map(normalize_match, response) if match]
    read: Dict[str, Any] = {"people": people, "may_have_more": len(response) >= SEARCH_MATCH_LIMIT}
    skipped = len(response) - len(people)
    if skipped:
        read["warning"] = f"{skipped} of {len(response)} entries had no email and were skipped."
    return read


def _raise_search_error(error: ReveniumAPIError, query: str, team_id: Optional[str]) -> NoReturn:
    """Translate the search's documented refusals; leave the rest to the shared handler."""
    platform_text = error.platform_message
    lowered = platform_text.lower()
    team_value = team_id or _AMBIENT_TEAM
    if error.status_code == 403 and names_a_feature_gate(platform_text):
        raise ToolError(
            message="Check limits is off for this team, and the people search is part of it",
            error_code=ErrorCodes.API_AUTHORIZATION,
            field="team_id",
            value=team_value,
            suggestions=[
                "This is the team's configuration, not a permission problem with the "
                "caller; nobody was looked up.",
                platform_text,
            ],
        ) from error
    if error.status_code == 403:
        raise ToolError(
            message=f"The platform refused the people search (403): {platform_text}",
            error_code=ErrorCodes.API_AUTHORIZATION,
            field="team_id",
            value=team_value,
            suggestions=[DIRECTORY_SEARCH_ACCESS_NOTE],
        ) from error
    if error.status_code == 404 and _TEAM_NOT_FOUND_MESSAGE in lowered:
        raise ToolError(
            message=f"Team not found: {team_value}",
            error_code=ErrorCodes.RESOURCE_NOT_FOUND,
            field="team_id",
            value=team_value,
            suggestions=[*_team_listing_hint(), platform_text],
        ) from error
    if error.answers_an_unmapped_route:
        raise ToolError(
            message="This Revenium platform does not offer the people search yet",
            error_code=ErrorCodes.RESOURCE_UNAVAILABLE,
            suggestions=[
                "The search arrives with platform release v2.29.0; an earlier release "
                "answers 404 for its route.",
                platform_text,
            ],
        ) from error
    if error.status_code == 422:
        raise create_structured_validation_error(
            message="The platform refused the query",
            field="query",
            value=query,
            suggestions=[platform_text, DIRECTORY_SEARCH_QUERY_NOTE],
        ) from error
    raise error


def _team_listing_hint() -> List[str]:
    if not caller_may_run("get_customers", "list"):
        return []
    return ["Verify the team id with list(resource_type='teams')"]


class DirectoryPeopleSearch:
    """Look people up in a team's directory by the start of their email or name."""

    def __init__(self, client: ReveniumClient) -> None:
        self.client = client

    async def search(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        query = validated_query(arguments)
        team_id = _team_scope(arguments)
        try:
            response: Any = await self.client.search_directory_people(query, team_id)
        except ReveniumAPIError as e:
            _raise_search_error(e, query, team_id)
        return {
            "action": SEARCH_DIRECTORY_PEOPLE,
            "query": query,
            "team_id": team_id,
            **_read_matches(response),
        }


def _person_line(person: Dict[str, Optional[str]]) -> str:
    name = quoted(person["displayName"]) if person["displayName"] else "no name on record"
    department = f"department {quoted(person['department'])}" if person["department"] else "no department"
    return f"- {person['email']} - {name} - {department}"


def _people_count(count: int) -> str:
    return "1 person" if count == 1 else f"{count} people"


def format_directory_people_text(result: Dict[str, Any]) -> str:
    people: List[Dict[str, Optional[str]]] = result["people"]
    query = quoted(one_line(result["query"], QUERY_MAX_LENGTH))
    scope = f"team {result['team_id']}" if result.get("team_id") else "the ambient team"
    lines = [f"## Directory people starting with {query} in {scope}", ""]
    if result.get("warning"):
        lines += [f"WARNING: {result['warning']}", ""]
    searched_by_a_department_admin = running_login() is ScopedLogin.DEPARTMENT_ADMIN
    if searched_by_a_department_admin:
        lines += [DEPARTMENT_ADMIN_SEARCH_REACH, ""]
    if not people:
        if not result.get("warning"):
            searched = (
                "whose primary department is one you administer"
                if searched_by_a_department_admin
                else "in the directory"
            )
            lines += [
                f"No active person {searched} has an email, name or last name starting with {query}.",
                "",
            ]
        return "\n".join(lines + [DIRECTORY_SEARCH_MATCH_NOTE])

    lines += [f"Found {_people_count(len(people))}:", ""]
    lines += [_person_line(person) for person in people]
    lines.append("")
    if result.get("may_have_more"):
        lines += [
            f"These are the first matches, the most the search returns ({SEARCH_MATCH_LIMIT}); "
            "more people may match, so type more of the email or name to narrow it.",
            "",
        ]
    lines += [DIRECTORY_SEARCH_MATCH_NOTE, "", _follow_up(result, people[0]["email"])]
    return "\n".join(lines)


def _follow_up(result: Dict[str, Any], email: Optional[str]) -> str:
    if result.get("team_id"):
        return CHECK_LIMITS_OTHER_TEAM_NOTE
    check = tool_call("manage_cost_controls", "check_limits", subscriber=email)
    return f"To see whether someone is blocked now, pass their email to check_limits: `{check}`."
