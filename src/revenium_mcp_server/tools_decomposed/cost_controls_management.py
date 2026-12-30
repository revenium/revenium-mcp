"""AI Cost Controls management following MCP best practices.

This module implements CostControlsManagement(ToolBase) for the Revenium AI
Cost Controls API (/v2/api/ai/cost-controls), covering 5 CRUD actions (list,
get, create, update, delete), 8 read-only enforcement-visibility actions
(list_enforcement_events and its unpaged summary/history/affected sub-reads,
get_enforcement_rules, one rule's get_enforcement_rule_roster, check_limits and
list_blocked_people), the
list_filter_values lookup of the provider values a filter accepts, 3 read-only
change-history actions (one budget's list_changes and get_changes_summary, and
the team-wide list_control_changes over a required window), plus the standard
introspection actions.

Cost controls are spend guardrails: each pairs a warn threshold and a hard
limit over a spend window (windowType) for a metric (metricType) with an
enforcement action taken when the hard limit is crossed. ``shadowMode``
evaluates and logs a control without enforcing it; ``enabled`` toggles the
control on or off. The enforcement surface exposes the events emitted when a
control fires and the compiled rule set the enforcer evaluates.

A guardrail can be scoped per department by setting
``groupBy`` to DEPARTMENT, which turns one control into one independent budget
per department; ``preview_department_group`` reports that fan-out before the
control is written. On alerts DEPARTMENT fits only the forms
``DEPARTMENT_DIMENSION_SCOPE_NOTE`` names, and is gated per tenant (see
``DEPARTMENT_BUDGETS_FEATURE_NOTE``).
"""

import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Dict, List, NoReturn, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from ..auth.tenant_context import TenantContext

from loguru import logger
from mcp.types import EmbeddedResource, ImageContent, TextContent

from ..auth.caller_scope import ScopedLogin
from ..auth.scoped_login_refusal import caller_may_run, names_a_feature_gate, running_login
from ..client import ReveniumAPIError, ReveniumClient
from ..common.change_history import (
    CHANGE_AUTHOR_NOTE,
    CHANGE_ENTRY_FIELDS_NOTE,
    read_change_history,
    render_change_page,
    render_team_change_page,
    render_change_summary,
)
from ..alerts.update_fidelity import (
    DEPARTMENT_ALERT_BUDGET_SHAPE,
    DEPARTMENT_ALERT_FORMS,
    DEPARTMENT_ALERT_SWITCHES,
)
from ..common.change_reason import (
    COST_CONTROL_CHANGE_REASON,
    CHANGE_REASON_ARGUMENT,
    CHANGE_REASON_FIELD,
    CHANGE_REASON_MAX_LENGTH,
    change_reason_field_schema,
    checked_change_reason,
    delete_refusal_is_id_or_change_reason,
    id_or_change_reason_refused,
)
from ..common.creator_filter import (
    CREATOR_FILTER_EXAMPLE,
    CREATOR_FILTER_KEY,
    CREATOR_FILTER_NOTE,
    CREATOR_QUERY_PARAMETER,
    NAME_SEARCH_NARROWING,
    creator_checked_filters,
    no_rule_by_creator,
)
from ..common.department_aliases import (
    deprecated_aliases_note,
    deprecated_argument_properties,
)
from ..common.error_handling import (
    ErrorCodes,
    ToolError,
    create_structured_missing_parameter_error,
    raise_refusal,
    raise_unknown_action_error,
)
from ..common.formatting import format_page_count_heading
from ..common.money import is_finite_number
from ..common.platform_paging import PLATFORM_MAX_PAGE_SIZE
from ..common.resource_fields import UNKNOWN_FIELDS_NOTE, ResourceFields
from ..common.sample_coverage import platform_total
from ..common.validation import (
    is_blank,
    refuse_arguments_the_action_ignores,
    refuse_every_argument_the_read_ignores,
    refuse_ignored_filter,
    validate_pagination_params,
)
from ..introspection.metadata import (
    ToolCapability,
    ToolType,
)
from ..common.answer_parts import as_dict, as_list, header_text, is_count
from .blocked_people import (
    AMOUNT_SORT_QUOTE,
    BLOCKED_PEOPLE_DIRECTIONS,
    BLOCKED_PEOPLE_SORTS,
    DIRECTION_ARGUMENT,
    LIST_BLOCKED_PEOPLE_ACTION,
    LIST_BLOCKED_PEOPLE_NOTE,
    OFFSET_ARGUMENT,
    SORT_ARGUMENT,
    BlockedPeopleRequest,
    blocked_people_header,
    direction_of,
    offset_refusal,
    page_line,
    refuse_shared_paging,
    sort_of,
)
from .unified_tool_base import ToolBase

# Boundary-required write fields for create. The OpenAPI `required` list also
# carries read-view artifacts (id, resourceType, label) that are response-only,
# so those are deliberately NOT required here — only the fields a caller must
# supply to define a guardrail are validated at the boundary.
_CREATE_REQUIRED_FIELDS = ("name", "metricType", "hardLimit", "windowType", "action")

# The platform returns ownNumbersOnly on reads and hides it from the published contract.
# warnLevels and warnThresholdAfter are newer than the committed contract snapshot
# (hypercurrent BACK-5032). Drop the omission once the snapshot's CostControlResource
# lists both fields.
COST_CONTROL_FIELDS = ResourceFields(
    "a cost control",
    "CostControlResource",
    contract_omits=("ownNumbersOnly", "warnLevels", "warnThresholdAfter"),
)

WARN_LEVELS_NOTE = (
    "warnLevels lists a budget's warning levels, each a percent of hardLimit (or of "
    "warnThreshold on a budget with no hardLimit): 1 to 99.99, at most 2 decimals, at most 10, "
    "no repeats. Each level sends one warning per period when spend reaches it. A read leaves it "
    "out when the budget has a single warning. On update, leaving it out keeps the levels and "
    "null or [] removes them. warnThresholdAfter is read-only: the warning amount the budget "
    "returns to when a this-period limit change ends, or null; a record sent back with it is "
    "accepted and the platform ignores it. With levels and a hardLimit, warnThreshold is the lowest level's "
    "amount, kept by the platform: a different warnThreshold without warnLevels is refused with "
    "422 WARN_LEVELS_OWN_THE_WARNING. The platform also refuses levels on a budget that follows "
    "each person's own numbers (see ownNumbersOnly), on a budget with no positive limit, and when "
    "every level comes to under one cent; a warnThreshold sent beside warnLevels that is not the "
    "lowest level's line; and removing the hardLimit on a budget with levels unless warnThreshold "
    "comes as the new limit. The platform's refusal of invalid levels is shown as is."
)

# CostControlResource (hypercurrent release/v2.29.0) documents the tool metrics, the
# JOB_TYPE and TOOL dimensions and warnOnlyUntil; the server validates every one of them.
TOOL_METRICS_NOTE = (
    "TOOL_CALL_COUNT and TOOL_COST count tool events (POST /v2/tool/events) and no AI call: "
    "TOOL_CALL_COUNT one per event, TOOL_COST the event's charge in dollars, so hardLimit and "
    "warnThreshold are dollars for TOOL_COST and whole counts for TOOL_CALL_COUNT. Every other "
    "metric counts AI calls and no tool event. A tool metric counts from the rule's creation, or "
    "from its last edit that changed its filters or window, not from the start of the window. A "
    "rule cannot switch to or from a tool metric. The tool metrics are accepted only for "
    "organizations where guardrails on tool calls are switched on; otherwise saving answers 422."
)

JOB_TYPE_AND_TOOL_FILTERS_NOTE = (
    "JOB_TYPE matches the call's agenticJobType; a new JOB_TYPE filter is accepted only for "
    "organizations where the job type scope is switched on, and otherwise saving answers 422. "
    "TOOL matches a tool event's toolId. A rule on a tool metric (TOOL_CALL_COUNT, TOOL_COST) "
    "filters only on TOOL, AGENT and PRODUCT, and TOOL is accepted only on such a rule."
)

# CostControlService.WARN_ONLY_UNTIL_MAX (hypercurrent release/v2.29.0); a later instant answers 400.
WARN_ONLY_UNTIL_MAX_DAYS = 90

WARN_ONLY_UNTIL_NOTE = (
    "The instant (ISO 8601, UTC) a WARN_ONLY rule switches back to BLOCK by itself; null when it "
    "has no end date, and sending null clears it. Blocking resumes within about two and a half "
    "minutes after it. Accepted on update only, when the rule's action after the update is "
    "WARN_ONLY, the instant is in the future and at most "
    f"{WARN_ONLY_UNTIL_MAX_DAYS} days away, and the rule is a shape that may block. Changing "
    "the action to anything else clears it, and the switch back is recorded in the change "
    "history as a system change. On create, only null or an omitted field is accepted."
)

PERIOD_ONLY_FIELD = "periodOnly"
PERIOD_ONLY_VALUES = ("RESTORE_LIMIT", "RETURN_TO_SHARED_LIMIT", "PERMANENT")
PERIOD_ONLY_VALUES_TEXT = ", ".join(PERIOD_ONLY_VALUES)

PENDING_RETURN_FIELDS_NOTE = (
    "A read shows a pending return as hardLimitUntil (the instant, ISO 8601 UTC, the "
    "period-only raise ends), hardLimitAfter (the hardLimit it returns to) and periodEndAction "
    "(RESTORE_LIMIT or RETURN_TO_SHARED_LIMIT); all three are null when the limit is permanent. "
    "periodEndsAt is when the current windowType period ends, which is when a period-only raise "
    "made now would return."
)

PERIOD_ONLY_NOTE = (
    "Update only: create refuses it (400). Department Admins may send it on the budgets they may "
    "write. One rule: what is scheduled happens unless PERMANENT is sent. Omitted or null, it "
    "gives no instruction and changes nothing about a pending return, so this tool never fills "
    "it in; the pending action is read from periodEndAction. RESTORE_LIMIT makes the hardLimit "
    "sent in the same update last until the current windowType period ends (UTC, see "
    "periodEndsAt), then puts back the limit the budget had before. A first RESTORE_LIMIT needs "
    "a hardLimit above the current one in the same update (400), a budget that already has a "
    "limit (422), and no windowType or metricType change (400). While a return is pending: a "
    "different hardLimit, with RESTORE_LIMIT or with no instruction, changes the amount and "
    "keeps hardLimitAfter and hardLimitUntil, and must stay above hardLimitAfter (400; it may "
    "be below the current one); the current hardLimit alone changes nothing; hardLimit null and "
    "a windowType or metricType change need PERMANENT (400). PERMANENT cancels a pending return, "
    "keeping the current or the sent hardLimit for good, and unlocks those changes in the same "
    "update; with nothing pending it changes nothing. RETURN_TO_SHARED_LIMIT is for a personal "
    "limit (one Subscriber IS filter) carved from a team rule that leaves its person out by name "
    "with the same metric, period and other filters (422 otherwise); it needs no hardLimit, may "
    "not come with a groupBy or filter change (400, and while it is pending such a change needs "
    "PERMANENT), and a Department Admin who may not change every matching team rule gets 403. A "
    "hardLimit change with no instruction keeps a pending RETURN_TO_SHARED_LIMIT exactly as "
    "stored, its approved rules included, and needs no such approval. When the period ends, the "
    "person is put back under the matching rules approved with the request and the personal "
    "limit is deleted; it is kept, and only the return dropped, when none of those rules is left "
    "or another rule still leaves the person out. Between hardLimitUntil and the automatic "
    "return (about a minute) a change of hardLimit, windowType, metricType, groupBy or any "
    "filter, or any periodOnly, is refused with 409; other fields apply. A daily budget raised "
    "at 23:59 UTC returns at midnight. The return is recorded in the change history as a system "
    "change. Switching the budget off keeps the return; deleting it drops it. "
    + PENDING_RETURN_FIELDS_NOTE
)

PERSON_NOTICE_KEPT_NOTE = (
    "On create, omit it to leave it off. On update, omit it to keep the saved value, and send "
    "false to turn it off; a saved value is kept through later edits. This tool never fills it in."
)

NOTIFY_MEASURED_PERSON_NOTE = (
    "Tell the person this budget measures, by warning them before the limit stops them. From "
    "platform release 2.31.0, a message is sent when the person passes the budget's warning line "
    "(warnThreshold), only for a money (TOTAL_COST) budget and only while the company's warnings "
    "feature is on; an earlier release saves the setting and sends nothing. Each "
    "budget sends its own warning, so a person under two budgets may get two. A budget counted "
    "in tokens or anything other than money accepts and keeps the setting but sends nothing. "
    "Sending true is accepted only on a blocking "
    "budget (or one paused with a warn-only end date) split by person: grouped by SUBSCRIBER, or "
    "limiting one named person with a single SUBSCRIBER IS filter, with a warning line "
    "below its hard limit; otherwise the platform refuses it with a 422. A budget that gives "
    "each person their own number has no shared limit to warn against, so the platform refuses "
    "true on one with a 400. "
    + PERSON_NOTICE_KEPT_NOTE
    + " Nothing is sent while the budget is not a blocking budget split by person with a "
    "warning line below its hard limit, or while it is in shadow mode, switched off or paused."
)

COPY_DEPARTMENT_ADMINS_NOTE = (
    "Include the warnings sent to people under this budget in the one daily summary email to the "
    "team's administrators and the person's department admins, so it has nothing in it while "
    "notifyMeasuredPerson is off. From platform release 2.31.0, the summary goes out once a day "
    "while the company's warnings feature is on; a team administrator sees every person and a "
    "department admin only the "
    "people of their own departments. Accepted and kept under the same rules as "
    "notifyMeasuredPerson, except that sending true does not need a warning line. "
    + PERSON_NOTICE_KEPT_NOTE
)

OWN_NUMBERS_ONLY_NOTE = (
    "ownNumbersOnly is present only when true: the budget gives each person their own number and "
    "has no shared amount; a hardLimit or warnThreshold stored on it is not enforced."
)

PENDING_RETURN_LIST_FIELDS = ("hardLimitUntil", "hardLimitAfter", "periodEndAction")

LIST_ENTRY_EXTRA_FIELDS_NOTE = (
    "A list entry carries hardLimitUntil, hardLimitAfter and periodEndAction only while a "
    "period-only raise is pending, ownNumbersOnly only when true, and warnLevels only when the "
    "budget has them; get returns every field. "
    + OWN_NUMBERS_ONLY_NOTE
)


EXAMPLES_PAYLOAD_KEYS = (
    "examples",
    "filter_notes",
    "list_notes",
    "enforcement_notes",
    "change_history_notes",
    "department_notes",
)


def _pending_return(control: Dict[str, Any]) -> Dict[str, Any]:
    if all(control.get(field) is None for field in PENDING_RETURN_LIST_FIELDS):
        return {}
    return {field: control.get(field) for field in PENDING_RETURN_LIST_FIELDS}


def _own_numbers_only(control: Dict[str, Any]) -> Dict[str, Any]:
    return {"ownNumbersOnly": True} if control.get("ownNumbersOnly") is True else {}


def _warn_levels(control: Dict[str, Any]) -> Dict[str, Any]:
    return {"warnLevels": control["warnLevels"]} if control.get("warnLevels") else {}


NOTIFICATION_EMAILS_MAX = 10

AI_ANOMALY_LINK_NOTE = (
    "Optional: the id of one active alert of this team to link to the guardrail, so the "
    "alert's changes join the guardrail's change history. The link does not change when the "
    "guardrail or the alert fires. On update, omitted keeps the current link and null clears "
    "it. Write-only: reads show the linked alert as aiAnomaly."
)

HISTORY_FIELDS_NOTE = (
    "Both writes also take changeReason (why, up to "
    f"{CHANGE_REASON_MAX_LENGTH} characters, kept on the change history and never returned) "
    "and aiAnomalyId (links one active alert of the team; null clears the link)."
)

# An agent told only "a list of emails" may send [] to mean "no change" and
# wipe the recipients, so the PATCH rule is spelled the way the platform spec
# spells it.
NOTIFICATION_EMAILS_PATCH_NOTE = (
    "On update: passing an empty list clears the addresses; passing a "
    "non-empty list replaces them; omitting the field or passing JSON null leaves "
    "them unchanged."
)

# The platform creates a control with shadowMode true unless the caller sets
# it, so a newly created limit observes and does not enforce, and a disabled
# control is never evaluated at all; the written control must say so, or a
# caller who asked for a limit is told it exists and never learns it blocks
# nobody.
SHADOW_MODE_NOTE = (
    "This control is in shadow mode: crossings of its warn threshold and hard "
    "limit are evaluated and recorded as enforcement events, and its notification "
    "addresses receive a preview, but the {action} action is not applied{held}. "
    "To apply it, update(control_id='{control_id}', control_data={{'shadowMode': False}})."
)
DISABLED_NOTE = (
    "This control is disabled: it is not evaluated, records no enforcement events "
    "and sends no notice{shadow_clause}. To turn it on{apply_clause}, "
    "update(control_id='{control_id}', control_data={update})."
)


def written_control_note(control: Any) -> Optional[str]:
    """The note for a written control that is disabled or in shadow mode, else None."""
    if not isinstance(control, dict):
        return None
    action = control.get("action") or "enforcement"
    control_id = control.get("id") or "<id>"
    shadow = control.get("shadowMode") is True
    if control.get("enabled") is False:
        return DISABLED_NOTE.format(
            shadow_clause=", and it is also in shadow mode" if shadow else "",
            apply_clause=f" and apply its {action} action" if shadow else "",
            control_id=control_id,
            update="{'enabled': True, 'shadowMode': False}" if shadow else "{'enabled': True}",
        )
    if shadow:
        return SHADOW_MODE_NOTE.format(
            action=action,
            held=", so nobody is blocked by it" if action == "BLOCK" else "",
            control_id=control_id,
        )
    return None


def _written_control_text(heading: str, control: Any) -> str:
    text = f"{heading}:\n{json.dumps(control, indent=2)}"
    note = written_control_note(control)
    return f"{text}\n\n{note}" if note else text


# snake_case filter name -> camelCase query parameter, bounded to what the
# endpoint applies. CostControlController.list (hypercurrent origin/develop,
# re-read 2026-10-28) declares query / teamId / a hidden type plus a Pageable
# (page, size, sort), and never reads type: dev answered type=BLOCK, NOTIFY and
# ZZZ_NOT_A_TYPE with the same full list (BACK-5154). teamId and page/size are
# set by the client, so query, sort and createdById (in the preview spec,
# 2026-11-17, checked by creator_checked_filters, BACK-5958) are what a caller
# may set; type is refused in _cost_control_list_filters.
#
# Decision (BACK-7510): the `person` query parameter is not sent, neither on this
# list (GET /v2/api/ai/cost-controls) nor on get_enforcement_rules (GET
# /v2/api/ai/enforcement-rules/{teamId}), so it is not a filter here.
# check_limits with subscriber already answers the one-person question in one call,
# from the coverage read: every rule that applies to the person, its limit, its
# balance and why it applies, also for an address outside the directory. A person
# read answers each budget as a Member sees it, without notificationEmails,
# notificationChannelIds, aiAnomaly or any filter that names a colleague, and the
# spec says never to build an update from such a row; update_cost_control sends the
# caller's body as given, so an update built from one would change who the budget
# covers. On the enforcement-rules read the spec ignores include=advisory when person
# is sent, so the notify-only per-person budgets (alerts) would silently drop out.
# No screen of the web app sends person.
# Indexed under `decision_exclusions` in .claude/commands/mcp-api-exclusions.yaml,
# scoped to the parameter so other drift on both operations stays reported.
# Revisit when a caller needs the full budget objects for one person where Check
# limits is not available.
_COST_CONTROL_FILTER_MAP: Dict[str, str] = {
    "query": "query",
    "sort": "sort",
    CREATOR_FILTER_KEY: CREATOR_QUERY_PARAMETER,
}

_COST_CONTROL_FILTER_KEYS = ", ".join(sorted(_COST_CONTROL_FILTER_MAP))

_COST_CONTROL_TYPE_FILTER_ALTERNATIVE = (
    "List without the type filter and read each control's `action` field, or "
    "search by name with filters={'query': '<name>'}."
)

_COST_CONTROL_FILTERS_DESCRIPTION = (
    f"Optional filters for list. Valid keys: {_COST_CONTROL_FILTER_KEYS}. 'query' is a "
    "server-side search on the cost control name. "
    f"{CREATOR_FILTER_NOTE} type is refused: the platform returns every "
    "cost control whatever type is sent. Any other key is rejected rather than "
    "silently ignored."
)

_CREATOR_LIST_EXAMPLE = f"list(filters={CREATOR_FILTER_EXAMPLE!r})"

_TOP_LEVEL_QUERY_ON_LIST_REFUSAL = (
    "list does not read the top-level query argument; it is the enforcement-event "
    "search. Search cost controls by name with filters={'query': '<name>'}."
)

# snake_case tool argument -> camelCase query parameter shared by the
# enforcement-events list and its summary, history and affected sub-reads.
# Bounded and built by name rather than splatted from a caller dict, the way
# `since` and `rule_id` always were: `ruleId` is read off the raw request
# upstream instead of being an annotated @RequestParam, so an unbounded splat
# would forward names no endpoint declares.
_ENFORCEMENT_EVENT_FILTER_MAP: Dict[str, str] = {
    "since": "since",
    "until": "until",
    "rule_id": "ruleId",
    "level": "level",
    "mode": "mode",
    "query": "query",
    "group_by": "groupBy",
    "group_value": "groupValue",
    "transaction_id": "transactionId",
}

# Filters only one of the sub-reads declares, folded in on top of the shared
# set for that read alone.
_HISTORY_ONLY_FILTER_MAP: Dict[str, str] = {"bucket": "bucket", "zone": "zone"}
_AFFECTED_ONLY_FILTER_MAP: Dict[str, str] = {"affected_search": "affectedSearch"}

# Each key names whose events the summary counts, so at most one is sent, and
# check_limits reads the same ones.
_SUMMARY_SUBJECT_FILTER_MAP: Dict[str, str] = {"subscriber": "subscriber", "department_id": "departmentId"}
SUMMARY_SUBJECT_ARGUMENTS = tuple(_SUMMARY_SUBJECT_FILTER_MAP)

# EnforcementEventController.summary (hypercurrent release/v2.29.0) answers 422 when a
# subject comes with any of these that is not blank.
_FILTERS_A_SUMMARY_SUBJECT_EXCLUDES = ("query", "group_by", "group_value", "transaction_id")
_SUMMARY_SUBJECT_EXCLUDED_TEXT = (
    f"{', '.join(_FILTERS_A_SUMMARY_SUBJECT_EXCLUDES[:-1])} or {_FILTERS_A_SUMMARY_SUBJECT_EXCLUDES[-1]}"
)

ENFORCEMENT_SUMMARY_SUBJECT_NOTE = (
    "get_enforcement_events_summary also takes subscriber (an email or a subscriber id) or "
    "department_id (a raw numeric department id), not both, to count one person's or one "
    "department's events rule by rule over every enabled rule that reaches them; neither "
    f"combines with {_SUMMARY_SUBJECT_EXCLUDED_TEXT}. A person's count covers "
    "every address and subscriber id of theirs, the team-wide caps and the caps of every "
    "department they were in during the window. A department's count covers its own rules "
    "and today's members' events on per-person rules and personal limits, each from their "
    "membership start. distinctAffected is null then. The platform opens it to "
    "administrators and Read Only users only, when check limits is switched on for the team."
)

ENFORCEMENT_GROUP_PAIR_NOTE = (
    "group_by and group_value travel together: group_value is the exact "
    "affected person or object and group_by is the dimension it belongs to "
    "(SUBSCRIBER, DEPARTMENT, MODEL and so on). Sending either one alone is "
    "refused upstream with a 422, so it is refused here before the request. "
    "Send back the group_value these endpoints returned - hashed for a "
    "DEPARTMENT group, raw otherwise."
)

ENFORCEMENT_LEVEL_MODE_NOTE = (
    "level picks the tier (HARD, the list's default, is cap breaches; WARN is "
    "warning-line crossings; ALL is both) and mode picks whether the rows are "
    "real enforcement actions (ENFORCED), a shadow rule's would-have-done rows "
    "(SHADOW) or both (ALL, the default). They compose rather than replace each "
    "other, so mode='SHADOW' alone still returns shadow cap breaches only - add "
    "level='ALL' for shadow warnings too. get_enforcement_events_summary accepts "
    "both for query-string compatibility and deliberately does NOT apply them to "
    "its counts, so selecting a tier there leaves the counts where they were "
    "instead of zeroing the buckets it excludes."
)

ENFORCEMENT_EVENT_ROW_FIELDS_NOTE = (
    "Event rows reach the caller unmodified and carry tier (the line the event "
    "crossed: HARD for the cap, WARN for the warning line), level (HARD for a "
    "cap breach, or a would-be breach in shadow mode; WARN when nothing was "
    "blocked), isShadow (whether the rule was only evaluating), groupBy and "
    "groupValue (the dimension and the affected person or object) with "
    "groupLabel as its display name, transactionId (the request that tripped "
    "the rule), ruleId and ruleDeleted (the rule fired but has since been "
    "removed), plus outcome and subscriberEmail. tier and level differ only "
    "when a non-blocking rule crosses its cap: tier is HARD, but level stays "
    "WARN because nothing was blocked. Every one of those except tier, "
    "groupLabel, ruleDeleted, outcome and subscriberEmail is also a filter on "
    "this action."
)

# The three sub-reads answer with a single object and no page: summary is one
# set of counts, history one set of bars, affected one capped list whose
# `total` - not a page count - says whether it is showing everybody.
ENFORCEMENT_SUBREADS_UNPAGED_NOTE = (
    "get_enforcement_events_summary, get_enforcement_events_history and "
    "get_enforcement_events_affected are unpaged: each answers with one object "
    "rather than a page, so page and size are ignored. affected caps its rows "
    "upstream and reports the real count in total; reach somebody below the cap "
    "with affected_search rather than by asking for another page."
)

ENFORCEMENT_ROSTER_NOTE = (
    "get_enforcement_rule_roster needs a rule_id and pages one grouped rule's "
    "roster: who or which department it measures, each one's spend against the "
    "cap the row is measured against (limit: the rule's threshold, or the person's "
    "own amount for a person with one, and 0 for a person at 0), and the "
    "whole-roster blockedCount, warnedCount, underCount and notCheckedCount, which "
    "ignore search, band, page and size so pressing one band cannot zero the "
    "others. notCheckedCount counts the rows shown but never checked against the "
    "cap: a person who has left the rule's department, or a deleted department; "
    "their spend still counts toward the rule. Such a row has checked false, is "
    "never blocked or warned and reads band UNDER whatever its spend; it is "
    "counted in notCheckedCount, never in underCount, and band=UNDER leaves it "
    "out while band=ALL lists it. A pooled rule groups on nothing, has no roster "
    "and answers 404. dimension is a guard, not a selector: one that disagrees "
    "with the rule's own grouping is refused rather than answered with the "
    "other kind of row. A roster covers one rule; to list everyone a budget is "
    "blocking right now across the team, call list_blocked_people."
)

# Verified on dev 2026-10-22: the advisory rows include=advisory appends
# carry this source; cost-control rows carry none.
ADVISORY_ROW_SOURCE = "ANOMALY"

ENFORCEMENT_ADVISORY_ROWS_NOTE = (
    "include_advisory=true also returns the team's notify-only per-person "
    "budgets (alerts), after the cost-control rows, as rows whose action is "
    f"NOTIFY and whose source is {ADVISORY_ROW_SOURCE}. Such a row never blocks, even when "
    "breached; its readingAt says when the per-person figures in its "
    "groupBreakdown were last read, and is absent until the current window has "
    "a reading. Off by default, so the answer is cost-control rows only, and "
    "without include_notify_only it also leaves out the budgets that only notify. "
    "The platform ignores it when rule_id is sent, so the two are refused together, "
    "and for a Member or Department Admin, whose answer carries no advisory rows. "
    "These alerts are created and edited with manage_alerts."
)

NOTIFY_ONLY_INCLUDE_ARGUMENT = "include_notify_only"

ENFORCEMENT_NOTIFY_ONLY_ROWS_NOTE = (
    "include_notify_only=true also returns the budgets that only notify (action "
    "WARN_ONLY, no end date, created after the notify-only opt-in), and the "
    "department verdicts that name them; a request without it never sees them, "
    "because released clients stop on any crossed rule. Such a rule carries "
    "notifyOnly true and warns, never blocks. Off by default. Unlike "
    "include_advisory it is honoured beside rule_id, and a rule_id that names a "
    "budget that only notifies serves that budget even without it. It is also "
    "honoured for a Member or Department Admin. With include_advisory both are "
    "sent in one include value."
)

ENFORCEMENT_OWN_NUMBERS_ONLY_NOTE = (
    OWN_NUMBERS_ONLY_NOTE
    + " On a get_enforcement_rules rules row threshold is then 0 and is not a limit, "
    "warnThreshold and percentUsed have no value and breached is false; for a Member or "
    "Department Admin the row is judged on the people they may see, so breached can be true, and "
    "a row that shows the caller's own number carries their own threshold, warnThreshold and "
    "percentUsed. On a lockedRules row threshold is null and warnThreshold has no value, because "
    "the caller's own number is not shown there."
)

BUDGET_HISTORY_ACTIONS = ("list_changes", "get_changes_summary")

TEAM_LOG_READERS = ("list_control_changes",)

# Every other action is refused since and until, so an action whose handler reads them
# (list_control_changes and each caller of _build_enforcement_event_filters) must be listed.
_WINDOW_READERS = (
    "list_control_changes",
    "list_enforcement_events",
    "get_enforcement_events_summary",
    "get_enforcement_events_history",
    "get_enforcement_events_affected",
)

# snake_case tool argument -> query parameter of GET /v2/api/ai/control-changes,
# as ChangeHistoryController.listControlChanges declares them (hypercurrent
# release/v2.27.0); teamId, since, until, page and size are sent by name.
CONTROL_CHANGE_FILTER_MAP: Dict[str, str] = {
    "subject_type": "subjectType",
    "subject_id": "subjectId",
    "change_type": "changeType",
    "changed_by": "changedBy",
    "api_key_id": "apiKeyId",
}

CONTROL_CHANGES_MAX_WINDOW_DAYS = 366

CONTROL_CHANGES_WINDOW_NOTE = (
    "list_control_changes needs both since and until, and this tool does not choose a "
    "window for you: send full ISO-8601 date-times with Z or an offset, since inclusive and "
    f"until exclusive, at most {CONTROL_CHANGES_MAX_WINDOW_DAYS} days apart."
)

ONE_BUDGET_IN_A_WINDOW = (
    "For one budget's changes in a window, call list_control_changes with "
    "subject_type='COST_CONTROL' and subject_id set to the budget id"
)

NARROW_THE_TEAM_LOG_TO_ONE_BUDGET = (
    "list_control_changes is narrowed only by "
    + ", ".join(CONTROL_CHANGE_FILTER_MAP)
    + "; for one budget, send subject_type='COST_CONTROL' with subject_id set to the budget id"
)

HISTORY_READ_ARGUMENTS: Dict[str, Tuple[str, ...]] = {
    "list_changes": ("control_id", "page", "size"),
    "get_changes_summary": ("control_id",),
    "list_control_changes": ("since", "until", "page", "size", *CONTROL_CHANGE_FILTER_MAP),
}

# manage_cost_controls is not a thin tool: page and size are defaulted in the signature of
# _register_manage_cost_controls, so every call carries them whatever the caller asked for.
SENT_ON_EVERY_CALL = ("action", "page", "size")

_HISTORY_READ_ALTERNATIVES = {
    **dict.fromkeys(BUDGET_HISTORY_ACTIONS, ONE_BUDGET_IN_A_WINDOW),
    "list_control_changes": NARROW_THE_TEAM_LOG_TO_ONE_BUDGET,
}

LINKED_ALERT_CHANGES_NOTE = (
    "A budget's list_changes also lists the changes of every alert linked to it now or at any "
    "recorded revision, marked as linked to this budget; get_changes_summary counts the "
    "budget's own changes only."
)

COST_CONTROLS_GATE_NOTE = (
    "On a tenant without cost controls, list_changes and get_changes_summary answer 403 and "
    "list_control_changes leaves budget entries out (and answers 403 when asked for "
    "budgets alone)."
)

CONTROL_CHANGES_EXPORT_NOTE = (
    "The platform's CSV export of the team log is not offered: it returns the whole window "
    "in one file. Page through list_control_changes instead."
)

CONTROL_CHANGES_HISTORY_START_NOTE = (
    "list_control_changes ends with when the team's earliest recorded change of the listed "
    "item types was saved (historyStartsAt), whatever the window and the page, or says the "
    "team has none, so an empty window can be told from a team with no recorded history."
)

CHANGE_HISTORY_NOTES = (
    CHANGE_ENTRY_FIELDS_NOTE,
    CHANGE_AUTHOR_NOTE,
    CONTROL_CHANGES_WINDOW_NOTE,
    CONTROL_CHANGES_HISTORY_START_NOTE,
    LINKED_ALERT_CHANGES_NOTE,
    COST_CONTROLS_GATE_NOTE,
    CONTROL_CHANGES_EXPORT_NOTE,
)


def refuse_history_arguments_the_action_ignores(
    action: str, arguments: Dict[str, Any], known_actions: Sequence[str]
) -> None:
    """Refuse the window or the team-log filters on an action that would drop them.

    A history read refuses every argument it does not read, the window and the team-log filters
    included, by the rule both guardrail tools' history reads share.
    """
    reads = HISTORY_READ_ARGUMENTS.get(action)
    if reads is not None:
        refuse_every_argument_the_read_ignores(
            action,
            arguments,
            reads=reads,
            sent_on_every_call=SENT_ON_EVERY_CALL,
            alternative=_HISTORY_READ_ALTERNATIVES[action],
        )
        return
    for names, readers in (
        (("since", "until"), _WINDOW_READERS),
        (tuple(CONTROL_CHANGE_FILTER_MAP), TEAM_LOG_READERS),
    ):
        refuse_arguments_the_action_ignores(
            action, arguments, names, honoured_by=readers, known_actions=known_actions
        )


def _text_argument(arguments: Dict[str, Any], name: str) -> str:
    """The argument as stripped text, or "" when blank, which a read treats as not sent."""
    value = arguments.get(name)
    return "" if is_blank(value) else str(value).strip()


def _build_enforcement_event_filters(
    arguments: Dict[str, Any], extra: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """Build the enforcement-event query params by name from tool arguments.

    ``extra`` folds in the names only one sub-read declares, so no endpoint is
    sent a filter it does not know.
    """
    mapping = dict(_ENFORCEMENT_EVENT_FILTER_MAP)
    if extra:
        mapping.update(extra)
    filters: Dict[str, Any] = {}
    for tool_name, query_name in mapping.items():
        if arguments.get(tool_name) is not None:
            filters[query_name] = arguments[tool_name]

    has_group_by = "groupBy" in filters
    has_group_value = "groupValue" in filters
    if has_group_by != has_group_value:
        missing = "group_value" if has_group_by else "group_by"
        raise create_structured_missing_parameter_error(
            parameter_name=missing,
            action="filter enforcement events by group",
            examples={
                "usage": "list_enforcement_events(group_by='SUBSCRIBER', group_value='alex@example.com')",
                "valid_format": ENFORCEMENT_GROUP_PAIR_NOTE,
            },
        )
    return filters

# Department budgets sit behind two per-tenant flags: the org-unit-budgets-enabled
# feature gate on the preview endpoint and the org-unit-attribution-enabled check
# nested beneath it. A tenant without them is refused before any counting
# happens — dev answers 403 "Feature not available" (verified 2026-08-26)
# while a tenant with attribution but no budget feature answers 422
# "Department budgets not enabled for this team". Neither is a credential
# problem, so both are translated instead of passed through raw.
DEPARTMENT_PREVIEW_SEMANTICS_NOTE = (
    "preview_department_group's target_count is the number of DIRECT CHILDREN of "
    "the given parent department — NOT how many budgets the rule creates. A "
    "groupBy=DEPARTMENT rule is organization-wide and unscoped by that parent: it "
    "caps every attributed department in the organization, so the preview can "
    "understate the real fan-out of a BLOCK rule. DEPARTMENT filter entries "
    "accept only the IS operator upstream: an IN row naming several departments "
    "in values is refused for this dimension even though every other dimension "
    "takes one (re-verified 2026-09-09), because the ancestor-cap evaluation "
    "assumes exactly one department id. To cap several departments, use "
    "groupBy=DEPARTMENT (one budget per department) or one control per "
    "department."
)

# What the three department-budget maps on the compiled ruleset mean. Stated
# once because two surfaces need it: the Enforcement Visibility capability and
# the notes get_capabilities/get_examples publish. The distinction that matters
# is which of them is a verdict — departmentBudgetBlockUnits is not.
DEPARTMENT_ENFORCEMENT_MAPS_NOTE = (
    "departmentBudgetWarnings is the same subscriber email -> rule-id shape as "
    "departmentBudgetBlocks, for the people who crossed a rule's WARN tier and "
    "are not blocked yet; the two maps are disjoint, and get_enforcement_rules "
    "summarizes the warnings per rule - the rule name, how many people it is "
    "warning, and their balances from departmentBudgetBlockBalances (subscriber "
    "email -> the balance that rule's threshold was compared against for them, "
    "which is neither the rule's own currentValue nor a per-department total) - "
    "leaving the email addresses in the payload rather than in the summary "
    "line. departmentBudgetBlockUnits (subscriber email -> the department whose cap "
    "named them) covers warned and blocked people alike: it is an attribution "
    "helper for notification routing, NOT a verdict, so an entry there does "
    "not mean that person is blocked and nothing summarizes it as one."
)

DEPARTMENT_BUDGETS_FEATURE_NOTE = (
    "Department budgets are gated per tenant by the org-unit-budgets-enabled "
    "feature flag and the org-unit-attribution-enabled flag beneath it, both OFF by "
    "default. A 403 or 422 here means the tenant does not have them enabled — "
    "it is a tenant-configuration state, not a permissions problem with your key."
)

# The platform admits DEPARTMENT on an alert only in the DEPARTMENT_ALERT_FORMS that
# DepartmentAlertGate accepts (BACK-5706), so an agent that discovers the dimension
# here must not carry a wider use over to manage_alerts.
DEPARTMENT_DIMENSION_SCOPE_NOTE = (
    f"manage_alerts takes DEPARTMENT only on {DEPARTMENT_ALERT_BUDGET_SHAPE}, for a "
    f"company with {DEPARTMENT_ALERT_SWITCHES}: {DEPARTMENT_ALERT_FORMS}. The platform refuses "
    "DEPARTMENT on any other alert, so combining it with other filters is cost-control-only."
)

COST_CONTROL_GROUP_BY_NOTE = (
    "A cost control gets one budget per value only when grouped by SUBSCRIBER (one "
    "budget per person, on total cost or alongside a DEPARTMENT filter) or "
    "DEPARTMENT (one budget per department). Any other groupBy is one shared budget "
    "that blocks every value at once when it is reached, not one budget per value, "
    "and the platform refuses it on a new cost control with a 400 naming the "
    "dimension once that check is deployed. To cap one value, drop groupBy and add "
    "a filter on that value. To watch every value separately, set enforcement off "
    "and create an alert with manage_alerts, which keeps per-value grouping."
)

# DEPARTMENT ids are raw numbers, not the hashids used for most Revenium
# resources, and this tool has no listing of its own to resolve them.
DEPARTMENT_IDS_ARE_NUMBERS = "DEPARTMENT ids are raw numeric department ids (not hashids)."
DEPARTMENT_ID_SOURCE_NOTE = (
    "DEPARTMENT ids are raw numeric department ids (not hashids); list them with "
    "get_customers(action='list_departments')."
)

# Blocked-subscriber lists are unbounded (one entry per blocked person), so the
# human summary renders a bounded prefix and points at the payload for the rest.
# The warn summary reuses the bound for the per-rule balance list, which is one
# entry per warned person and unbounded for the same reason.
_MAX_BLOCKED_SUBSCRIBERS_RENDERED = 10

# The filter row shape the IN operator takes. Stated once because the input
# schema, the capability text and the examples all have to teach the same rule:
# IN carries its list in `values` and no scalar `value`, every other operator
# carries `value` and no `values`, and the server is the only validator of
# either (the tool declares no operator enum, so a new upstream operator needs
# no MCP release).
FILTER_IN_OPERATOR_NOTE = (
    "The IN operator (\"is one of\") takes its list in `values` instead of a "
    "single `value` and matches when the dimension equals any listed entry; "
    "every other operator takes `value`. Filter rows are still combined with "
    "AND, so IN adds OR within one row only. Both fields are optional here and "
    "validated server-side."
)

FILTER_VALUES_DIMENSION = "PROVIDER"

FILTER_VALUES_NOTE = (
    "list_filter_values lists the PROVIDER values a cost-control filter accepts: "
    "vendor groups first (each covering the provider labels in its covers list), "
    "then every provider label the team recorded in the last 90 days. Saving an "
    "IS, IS_NOT or IN filter with a new PROVIDER value outside that list is "
    "refused upstream with a 400, so read it before writing a provider filter. "
    "PROVIDER is the only dimension the platform lists."
)

CHECK_LIMITS_ACTION = "check_limits"

BLOCKED_NOW_OFFSET_ARGUMENT = "blocked_now_offset"

# Decision (BACK-7512): POST /v2/api/ai/enforcement-rules/{teamId}/blocked-people/search
# is not wrapped. search_directory_people finds the person, and check_limits for that
# person says whether they are blocked and by which rules. The search answers at most
# 8 rows, and with them the name, email and department of people who are not blocked:
# it is the typeahead of a screen. The list of everyone blocked now (GET
# .../blocked-people) is not part of this decision; list_blocked_people reads it (BACK-7540).
# Indexed under `decision_exclusions` in .claude/commands/mcp-api-exclusions.yaml.
# Revisit when a caller needs blocked status for several partial-name matches in one
# call.
CHECK_LIMITS_NOTE = (
    "check_limits says whether one person (subscriber: an email or a subscriber id) or one "
    "department (department_id) is blocked now and by which rules, in enforcement order, from "
    "the read the Check limits page makes; send exactly one. The answer is the platform's, "
    "unchanged, under a short header: name verdict.blockingRules in the order given and never "
    "re-order them. It is read-only: clearOptions list what the page offers, not anything this "
    "tool does. The platform decides who may be checked: a Member is answered about themselves "
    "and a Department Admin only inside their departments; a refusal is an error, not a clear "
    "answer. If it answers Feature not available, check limits is off for this team. A team "
    "with cost controls switched off is answered, not refused: nothing can block there. Stack "
    "rows in section SWITCHED_OFF (status OFF) are rules switched off, so not checked, and rows "
    "in section ALERTS (status FIRING or QUIET) notify and never block; neither is a block. "
    "enforcedBy COWORK_GATE means the Claude Cowork gate blocks that rule's calls. A department's "
    "blockedNow lists up to limit people from offset; when nextOffset is a number, send it as "
    "blocked_now_offset to read the next ones."
)

CHECK_LIMITS_ALTERNATIVE = "To ask who is blocked and by what, call check_limits"

SUBJECT_ARGUMENTS_ALTERNATIVE = (
    f"{CHECK_LIMITS_ALTERNATIVE}; to count one person's or one department's enforcement "
    "events, call get_enforcement_events_summary"
)

# The verdict states in which verdict.blockingRules names the rules, per the coverage contract.
_BLOCKING_VERDICT_STATES = ("BLOCKED", "BLOCKED_FOR_SOME_CALLS")

# The engine's block response names at most this many rules (coverage contract, section 5).
_BLOCKING_RULES_LISTED_AT_MOST = 10

_NOT_IN_DIRECTORY_NOTE = "NOT_IN_DIRECTORY"
_KEY_NOT_INDEXED_NOTE = "KEY_NOT_INDEXED"
_KEY_NOT_INDEXED_LINE = (
    "One of the team's API keys may not be known to enforcement yet: calls made with it are not "
    "checked, so this answer covers calls with the other keys only."
)
# The 404 text check_limits and list_blocked_people get for a department that is not one of the
# team's, per their contracts. Any other 404 (a platform that does not serve the read yet) names no
# department.
_DEPARTMENT_NOT_FOUND_MESSAGE = "department not found"

_DEPARTMENT_MODE = "DEPARTMENT"
_PERSON_MODE = "PERSON"


def _subject_mode(subject: Dict[str, Any]) -> str:
    return _DEPARTMENT_MODE if subject.get("department") is not None else _PERSON_MODE

FILTER_VALUES_NOT_OFFERED_NOTE = (
    "This platform does not offer the list of accepted filter values yet. "
    "create and update still refuse an unknown PROVIDER value with their own 400."
)


def _non_negative_whole_number(raw: Any) -> Optional[int]:
    """``raw`` as a whole number of 0 or more, from an int or a digit string; None otherwise."""
    if isinstance(raw, bool):
        # bool is an int subclass; a boolean is never an id.
        candidate: Optional[int] = None
    elif isinstance(raw, int):
        candidate = raw
    elif isinstance(raw, float) and raw.is_integer():
        # JSON numbers can decode as floats; 173.0 is the id 173, not "173.0".
        candidate = int(raw)
    elif isinstance(raw, str) and raw.strip().isascii() and raw.strip().isdigit():
        # isascii() first: Python's isdigit() accepts Unicode digit characters
        # (superscripts like "2" as U+00B2, other numeral forms) that int()
        # cannot parse — without the guard those raised an unhandled ValueError
        # instead of this function's structured error.
        candidate = int(raw.strip())
    else:
        candidate = None
    return candidate if candidate is not None and candidate >= 0 else None


def _coerce_department_id(raw: Any, field: str = "parent_department_id") -> int:
    """Return ``raw`` as the whole number a department endpoint expects.

    Accepts an int or a numeric string because both reach the tool: the
    department listing hands out ids as strings while a caller reading the raw
    API sees JSON numbers. Anything else is rejected here rather than sent, so
    the caller learns the id is wrong instead of reading an upstream 400.
    """
    candidate = _non_negative_whole_number(raw)
    if candidate is None:
        raise ToolError(
            message=f"{field} must be a numeric department id, got {raw!r}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            field=field,
            value=raw,
            suggestions=[
                _department_id_source_note(),
                "Pass the id as a number or a digit string, e.g. 173 or '173'.",
            ],
        )
    return candidate


def _with_checked_summary_subject(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """``arguments`` with the summary's person or department in the form the platform takes.

    Refused here, before the request, wherever the platform answers 422
    (``ENFORCEMENT_SUMMARY_SUBJECT_NOTE``).
    """
    subjects = [name for name in SUMMARY_SUBJECT_ARGUMENTS if arguments.get(name) is not None]
    if not subjects:
        return arguments
    if len(subjects) > 1:
        _refuse_summary_subject("Send subscriber or department_id, not both", "subscriber")
    subject = subjects[0]
    narrowing = [name for name in _FILTERS_A_SUMMARY_SUBJECT_EXCLUDES if not is_blank(arguments.get(name))]
    if narrowing:
        _refuse_summary_subject(
            f"{subject} counts one subject's events rule by rule, so it cannot be combined "
            f"with {', '.join(narrowing)}",
            subject,
        )
    return {**arguments, subject: _SUMMARY_SUBJECT_FORMS[subject](arguments)}


def _summary_subscriber(arguments: Dict[str, Any]) -> str:
    subscriber = _text_argument(arguments, "subscriber")
    if not subscriber:
        _refuse_summary_subject("subscriber is blank: send an email or a subscriber id", "subscriber")
    return subscriber


def _summary_department_id(arguments: Dict[str, Any]) -> Any:
    return _coerce_department_id(arguments["department_id"], field="department_id")


_SUMMARY_SUBJECT_FORMS: Dict[str, Callable[[Dict[str, Any]], Any]] = {
    "subscriber": _summary_subscriber,
    "department_id": _summary_department_id,
}


def _refuse_summary_subject(message: str, field: str) -> NoReturn:
    raise ToolError(
        message=f"get_enforcement_events_summary: {message}",
        error_code=ErrorCodes.INVALID_PARAMETER,
        field=field,
        suggestions=[
            "get_enforcement_events_summary(subscriber='tom@acme.com') for one person",
            "get_enforcement_events_summary(department_id=173) for one department",
        ],
    )


def _unapplied_summary_subject_notes(arguments: Dict[str, Any], result: Any) -> List[str]:
    """Say so when the summary answered the team's counts to a request for one subject's.

    A subject's counts always carry distinctAffected null (EnforcementSubjectEventService,
    hypercurrent release/v2.29.0). An earlier release drops subscriber and departmentId as
    unknown query parameters and answers the team's counts, which carry a number there.
    """
    subject = next((name for name in SUMMARY_SUBJECT_ARGUMENTS if arguments.get(name) is not None), None)
    if subject is None or not isinstance(result, dict) or not is_finite_number(result.get("distinctAffected")):
        return []
    return [
        f"**Note:** the platform did not apply {subject}={arguments[subject]!r}: it answered the "
        "team's counts, which carry distinctAffected, and a person's or a department's never do. "
        "These counts are not one person's or one department's. The platform release this "
        "server reaches most likely predates that filter."
    ]


_BLOCK_ACTION = "BLOCK"


def _is_block(action: Any) -> bool:
    return str(action).strip().upper() == _BLOCK_ACTION


def _is_cap(hard_limit: Any) -> bool:
    """Whether ``hard_limit`` is a limit the enforcer applies.

    The platform refuses a hardLimit of zero or less on create and PATCH
    (CostControlService.validateThreshold), so only a stored control reaches
    the comparison: one stored before that rule can still carry such a value,
    and the enforcer reads it as no cap.
    """
    if hard_limit is None or isinstance(hard_limit, bool):
        return False
    try:
        return float(hard_limit) > 0
    except (TypeError, ValueError):
        return False


def _refuse_a_blank_name(control_data: Dict[str, Any]) -> None:
    name = control_data.get("name")
    if name is None or not is_blank(name):
        return
    raise ToolError(
        message=(
            "control_data.name cannot be blank: a cost control without a name cannot be found "
            "by list(filters={'query': ...}). Nothing was sent."
        ),
        error_code=ErrorCodes.VALIDATION_ERROR,
        field="control_data.name",
        value=name,
        suggestions=[
            "Pass a name with visible text, e.g. 'Monthly OpenAI cap'",
            "Or omit name to keep the current one",
        ],
    )


def _period_only_update_guidance(period_only: Any) -> Tuple[str, str]:
    if period_only == "RESTORE_LIMIT":
        return (
            "then send periodOnly RESTORE_LIMIT on an update with the raised hardLimit",
            "After the create, send update(control_id=..., control_data={'hardLimit': ..., "
            "'periodOnly': 'RESTORE_LIMIT'})",
        )
    if period_only in PERIOD_ONLY_VALUES:
        return (
            f"then send periodOnly {period_only} on an update; it needs no hardLimit",
            "After the create, send update(control_id=..., control_data="
            f"{{'periodOnly': '{period_only}'}})",
        )
    return (
        f"and on an update periodOnly takes one of {PERIOD_ONLY_VALUES_TEXT}",
        f"On an update, send periodOnly as one of {PERIOD_ONLY_VALUES_TEXT}; see the "
        "limitations for each value's rules",
    )


def _refuse_period_only_on_create(control_data: Dict[str, Any]) -> None:
    period_only = control_data.get(PERIOD_ONLY_FIELD)
    if period_only is None:
        return
    next_step, update_suggestion = _period_only_update_guidance(period_only)
    raise ToolError(
        message=(
            "control_data.periodOnly is update only: the platform refuses it on create (400). "
            f"Create the budget without it, {next_step}. Nothing was sent."
        ),
        error_code=ErrorCodes.VALIDATION_ERROR,
        field=f"control_data.{PERIOD_ONLY_FIELD}",
        value=period_only,
        suggestions=["Remove periodOnly from the create", update_suggestion],
    )


# The platform refuses namedPeopleOnly beside the hardLimit a create requires, and a
# release without the field ignores it and answers with success.
def _refuse_named_people_only(control_data: Dict[str, Any]) -> None:
    if "namedPeopleOnly" in control_data:
        raise_refusal(
            "control_data.namedPeopleOnly cannot be set through the MCP, so nothing was sent. "
            "Leave it out of control_data.",
            field="control_data.namedPeopleOnly",
            value=control_data["namedPeopleOnly"],
        )


def _refuse_own_numbers_only_on_create(control_data: Dict[str, Any]) -> None:
    if "ownNumbersOnly" in control_data:
        raise_refusal(
            "control_data.ownNumbersOnly is only read back from a budget and cannot be set on a "
            "create, so nothing was sent. Leave it out of control_data.",
            field="control_data.ownNumbersOnly",
            value=control_data["ownNumbersOnly"],
        )


def _may_leave_block_without_a_cap(control_data: Dict[str, Any]) -> bool:
    clears_cap = "hardLimit" in control_data and control_data["hardLimit"] is None
    if "action" in control_data:
        return _is_block(control_data["action"]) and (
            clears_cap or "hardLimit" not in control_data
        )
    return clears_cap


def _capless_block_refusal(control_id: str) -> ToolError:
    return ToolError(
        message=(
            f"Cost control {control_id!r} would be a BLOCK control with no hardLimit. The "
            "platform applies BLOCK at the hard limit; without one it applies it at "
            "warnThreshold, and never when that is unset too. hardLimit null clears the cap "
            "only on a control that does not block. Nothing was sent."
        ),
        error_code=ErrorCodes.VALIDATION_ERROR,
        field="control_data.hardLimit",
        value=None,
        suggestions=[
            "Pass a hardLimit greater than 0 to keep the control blocking",
            "To stop blocking and clear the cap, send "
            "control_data={'action': 'WARN_ONLY', 'hardLimit': None}",
            "To pause the control instead, send control_data={'enabled': False}",
        ],
    )


def _unreadable_control_refusal(control_id: str) -> ToolError:
    return ToolError(
        message=(
            f"Cost control {control_id!r} could not be read, and this update needs its stored "
            "action and hardLimit to tell whether it would leave a BLOCK control with no "
            "hardLimit, which the platform would store. Nothing was sent."
        ),
        error_code=ErrorCodes.API_ERROR,
        field="control_id",
        value=control_id,
        suggestions=[
            "Retry the update once get(control_id=...) reads the control",
            "Or send action and hardLimit together so the update alone decides, e.g. "
            "control_data={'action': 'WARN_ONLY', 'hardLimit': None}, or a hardLimit "
            "greater than 0",
        ],
    )


def _readable_rule_names(rules: Any) -> Tuple[List[str], int]:
    """The ``ruleName`` of every entry, in the order received, and how many entries had none."""
    entries = rules if isinstance(rules, list) else []
    names = [
        header_text(entry["ruleName"])
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("ruleName"), str) and header_text(entry["ruleName"])
    ]
    return names, len(entries) - len(names)


_VERDICT_STATE_WORDS = {
    "BLOCKED": "blocked now",
    "BLOCKED_FOR_SOME_CALLS": "blocked for some calls",
    "WARNED": "warning crossed",
    "NOTHING_CAN_BLOCK": "nothing can block this team right now",
    "ONLY_ALERTS_CAN_ACT": "nothing can block this traffic",
}
_NOTHING_CAN_BLOCK_STATE = "NOTHING_CAN_BLOCK"
_NOTHING_CAN_BLOCK_REASON_WORDS = {
    "COST_CONTROLS_OFF": "cost controls are switched off",
    "RULES_NOT_COMPILED": "rules are not compiled",
    "COMPILED_RULES_EXPIRED": "the compiled rules expired",
    "KEY_NOT_INDEXED": "this team has an API key that is not yet known to enforcement",
    "EVALUATION_FAILED": "the compiled rules could not be read, so evaluation fails open",
}
_NOTHING_BLOCKING_STATES = ("CLEAR", "NEAR_LIMIT")
_PARTIAL_STATE = "PARTIAL"
_NOT_COVERED_STATE = "NOT_COVERED"
_WARNED_STATE = "WARNED"


def _thousands(count: Any) -> str:
    return f"{count:,}" if is_count(count) else str(count)


def _rules_count(count: int, noun: str = "rule") -> str:
    return f"1 {noun}" if count == 1 else f"{_thousands(count)} {noun}s"


def _nothing_blocking_words(mode: Any) -> str:
    return "no department-level rule is blocking" if mode == _DEPARTMENT_MODE else "nothing is blocking"


def _nothing_can_block_words(reasons: Any) -> str:
    said = [header_text(_NOTHING_CAN_BLOCK_REASON_WORDS.get(str(reason), reason)) for reason in as_list(reasons)]
    because = "; ".join(reason for reason in said if reason)
    return f"{_VERDICT_STATE_WORDS[_NOTHING_CAN_BLOCK_STATE]}, {because}" if because else _VERDICT_STATE_WORDS[_NOTHING_CAN_BLOCK_STATE]


def _verdict_state_words(state: Any, mode: Any, verdict: Dict[str, Any]) -> str:
    if state == _NOTHING_CAN_BLOCK_STATE:
        return _nothing_can_block_words(verdict.get("nothingCanBlockReasons"))
    if state in _NOTHING_BLOCKING_STATES:
        return _nothing_blocking_words(mode)
    if state == _NOT_COVERED_STATE:
        return f"no enforced rule applies to this {'department' if mode == _DEPARTMENT_MODE else 'person'}"
    return _VERDICT_STATE_WORDS.get(str(state), str(state))


def _hidden_rules_words(unread: Any) -> str:
    if not is_count(unread) or unread < 1:
        return "some rules could not be read or are hidden from you"
    if unread == 1:
        return "1 rule could not be read or is hidden from you"
    return f"{_thousands(unread)} rules could not be read or are hidden from you"


def _utc_time_of_day(instant: Any) -> str:
    """``HH:MM:SS UTC`` as the page shows it; text that is not an instant is passed through."""
    try:
        parsed = datetime.fromisoformat(str(instant).replace("Z", "+00:00"))
    except ValueError:
        return str(instant)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%H:%M:%S UTC")


def _check_limits_verdict_line(subject: str, mode: Any, verdict: Any, in_directory: bool = True) -> str:
    """The verdict sentence; it never reads as clear while any rule could not be read, nor for an
    address the directory does not know."""
    prefix = f"Check limits for {header_text(subject)} ({header_text(mode).lower()})"
    if not isinstance(verdict, dict):
        return f"{prefix}: the verdict could not be read; this is not a clear answer."
    state = verdict.get("state")
    state_words = _verdict_state_words(state, mode, verdict)
    as_of = f" Figures as of {_utc_time_of_day(verdict['asOf'])}." if verdict.get("asOf") else ""
    names, unreadable = _readable_rule_names(verdict.get("blockingRules"))
    if names:
        listed = "; ".join(f"{position}. {name}" for position, name in enumerate(names, 1))
        line = f"{prefix}: {state_words}. Blocking rules in enforcement order: {listed}.{as_of}"
        if not unreadable:
            return line
        return f"{line} ({_rules_count(unreadable, 'blocking rule')} could not be read.)"
    if state in _BLOCKING_VERDICT_STATES or unreadable:
        return f"{prefix}: {state_words}, but the blocking rules could not be read."
    unread = verdict.get("unreadRuleCount")
    every_rule_read = is_count(unread) and unread == 0
    if state == _PARTIAL_STATE or (state in _NOTHING_BLOCKING_STATES and not every_rule_read):
        partial = f"no rule shown here is blocking, but {_hidden_rules_words(unread)}"
        return f"{prefix}: {partial}; this is not a clear answer.{as_of}"
    if not is_count(unread):
        return f"{prefix}: {state_words}. Whether any rule went unread is not known; this is not a clear answer."
    if unread > 0:
        return f"{prefix}: {state_words}. {_rules_count(unread)} could not be read; this is not a clear answer.{as_of}"
    if not in_directory and state != _NOTHING_CAN_BLOCK_STATE:
        return (
            f"{prefix}: not in the directory, so no department rule applies; check the address is "
            f"spelled right. This address alone: {state_words}; this is not a clear answer about a "
            f"person.{as_of}"
        )
    if state == _WARNED_STATE:
        return f"{prefix}: {state_words}. {_nothing_blocking_words(mode).capitalize()}.{as_of}"
    return f"{prefix}: {state_words}.{as_of}"


_BLOCKED_NOW_NOT_COMPUTED_LINE = "People blocked right now: not computed."

_BLOCKED_NOW_LINES = {
    "COMPUTED": "People blocked right now: {count} of {members}.",
    "PARTIAL": "People blocked right now: at least {count} of {members}.",
    "NOT_COMPUTED": _BLOCKED_NOW_NOT_COMPUTED_LINE,
}

# Every field path _check_limits_header reads, pinned against the generated model by the
# contract tests.
CHECK_LIMITS_HEADER_FIELDS = (
    ("subject", "query"),
    ("subject", "department", "id"),
    ("subject", "department", "name"),
    ("subject", "department", "memberCount"),
    ("subject", "notes"),
    ("verdict", "state"),
    ("verdict", "nothingCanBlockReasons"),
    ("verdict", "asOf"),
    ("verdict", "unreadRuleCount"),
    ("verdict", "blockingRules", "ruleName"),
    ("blockedNow", "status"),
    ("blockedNow", "count"),
    ("blockedNow", "first"),
    ("blockedNow", "offset"),
    ("blockedNow", "nextOffset"),
    ("stack", "section"),
    ("stack", "status"),
)


_BLOCKING_NOW_SECTION = "BLOCKING_NOW"
_SWITCHED_OFF_SECTION = "SWITCHED_OFF"
_ALERTS_SECTION = "ALERTS"
_FIRING_STATUS = "FIRING"
_QUIET_STATUS = "QUIET"


def _stack_rows_in(result: Dict[str, Any], section: str) -> List[Dict[str, Any]]:
    rows = (as_dict(row) for row in as_list(result.get("stack")))
    return [row for row in rows if row.get("section") == section]


def _switched_off_line(result: Dict[str, Any]) -> Optional[str]:
    switched_off = len(_stack_rows_in(result, _SWITCHED_OFF_SECTION))
    if switched_off == 0:
        return None
    if switched_off == 1:
        return "1 rule is switched off, so it is not checked."
    return f"{_thousands(switched_off)} rules are switched off, so they are not checked."


def _alerts_line(result: Dict[str, Any], mode: Any) -> Optional[str]:
    statuses = [row.get("status") for row in _stack_rows_in(result, _ALERTS_SECTION)]
    if not statuses:
        return None
    subject = "department" if mode == _DEPARTMENT_MODE else "person"
    firing = statuses.count(_FIRING_STATUS)
    quiet = statuses.count(_QUIET_STATUS)
    return (
        f"Alerts on this {subject} notify and never block: {_thousands(firing)} firing, "
        f"{_thousands(quiet)} quiet."
    )


def _blocked_now_page_line(blocked_now: Dict[str, Any], department: Dict[str, Any]) -> Optional[str]:
    """Say which blocked people ``first`` holds when they are one page of several."""

    def call_from(offset: int) -> str:
        return f"check_limits(department_id={department.get('id')}, {BLOCKED_NOW_OFFSET_ARGUMENT}={offset})"

    shown = len(as_list(blocked_now.get("first")))
    return page_line(blocked_now.get("offset"), blocked_now.get("nextOffset"), shown, call_from)


def _blocked_members_line(result: Dict[str, Any], department: Dict[str, Any]) -> str:
    blocked_now = as_dict(result.get("blockedNow"))
    line = _BLOCKED_NOW_LINES.get(str(blocked_now.get("status")), _BLOCKED_NOW_NOT_COMPUTED_LINE)
    return line.format(
        count=_thousands(blocked_now.get("count")), members=_thousands(department.get("memberCount"))
    )


def _blocking_rows_not_listed_line(result: Dict[str, Any]) -> Optional[str]:
    """Say how many rules blocking now the capped ``verdict.blockingRules`` left out."""
    listed = len(as_list(as_dict(result.get("verdict")).get("blockingRules")))
    if listed < _BLOCKING_RULES_LISTED_AT_MOST:
        return None
    blocking_rows = sum(
        1 for row in as_list(result.get("stack")) if as_dict(row).get("section") == _BLOCKING_NOW_SECTION
    )
    more = blocking_rows - listed
    if more < 1:
        return None
    rows = "1 more row is" if more == 1 else f"{_thousands(more)} more rows are"
    return (
        f"The platform lists at most {_BLOCKING_RULES_LISTED_AT_MOST} blocking rules: {rows} "
        "blocking now in the stack."
    )


def _blocked_now_offset(arguments: Dict[str, Any], department_id: Optional[int]) -> Optional[int]:
    raw = arguments.get(BLOCKED_NOW_OFFSET_ARGUMENT)
    if is_blank(raw):
        return None
    if department_id is None:
        raise ToolError(
            message=f"{BLOCKED_NOW_OFFSET_ARGUMENT} pages a department's blocked people; send it with department_id",
            error_code=ErrorCodes.INVALID_PARAMETER,
            field=BLOCKED_NOW_OFFSET_ARGUMENT,
            value=raw,
            suggestions=["check_limits(department_id=173, blocked_now_offset=25)"],
        )
    offset = _non_negative_whole_number(raw)
    if offset is None:
        raise ToolError(
            message=f"{BLOCKED_NOW_OFFSET_ARGUMENT} must be a whole number of people, 0 or more, got {raw!r}",
            error_code=ErrorCodes.INVALID_PARAMETER,
            field=BLOCKED_NOW_OFFSET_ARGUMENT,
            value=raw,
            suggestions=["Send blockedNow.nextOffset from the previous answer."],
        )
    return offset


def _roster_cut_to_a_department_admin_cause() -> List[str]:
    if running_login() is not ScopedLogin.DEPARTMENT_ADMIN:
        return []
    return [
        "As a Department Admin you are also answered 404 for a budget whose figures are not yours to "
        "see; get_enforcement_rules lists such budgets under lockedRules."
    ]


def _department_id_source_note() -> str:
    """Where a department id comes from, naming the department listing only to a caller who may run it."""
    if caller_may_run("get_customers", "list_departments"):
        return DEPARTMENT_ID_SOURCE_NOTE
    return DEPARTMENT_IDS_ARE_NUMBERS


def _raise_a_check_limits_refusal(error: ReveniumAPIError, department_id: Optional[int], unread: str) -> None:
    """Raise what a refusal of check_limits or list_blocked_people means; return for any other failure.

    Both reads sit behind the platform's check-limits gate and resolve a department the same way.
    """
    platform_message = error.platform_message
    if error.status_code == 403 and names_a_feature_gate(platform_message):
        raise ToolError(
            message="Check limits is off for this team",
            error_code=ErrorCodes.API_AUTHORIZATION,
            suggestions=[
                f"This is the team's configuration, not a permission problem with the caller; {unread}.",
                platform_message,
            ],
        ) from error
    if error.status_code == 403:
        raise ToolError(
            message=platform_message,
            error_code=ErrorCodes.API_AUTHORIZATION,
            suggestions=[f"The platform refused this check for the signed-in caller; {unread}."],
        ) from error
    if (
        error.status_code == 404
        and department_id is not None
        and _DEPARTMENT_NOT_FOUND_MESSAGE in platform_message.lower()
    ):
        raise ToolError(
            message=f"No department {department_id} on this team",
            error_code=ErrorCodes.RESOURCE_NOT_FOUND,
            field="department_id",
            value=department_id,
            suggestions=[_department_id_source_note()],
        ) from error


_BLOCKED_PEOPLE_READS = (OFFSET_ARGUMENT, "department_id", SORT_ARGUMENT, DIRECTION_ARGUMENT)
_ONE_BUDGET_BLOCKING = (
    "To list who one budget blocks, call get_enforcement_rule_roster(rule_id=..., band='BLOCKED')"
)


def _blocked_people_request(arguments: Dict[str, Any]) -> BlockedPeopleRequest:
    """The list_blocked_people request, refusing before sending every value the platform answers 422
    and every narrowing it does not read."""
    refuse_every_argument_the_read_ignores(
        LIST_BLOCKED_PEOPLE_ACTION,
        arguments,
        reads=_BLOCKED_PEOPLE_READS,
        sent_on_every_call=SENT_ON_EVERY_CALL,
        alternative=_ONE_BUDGET_BLOCKING,
    )
    refuse_shared_paging(arguments)
    raw_offset = arguments.get(OFFSET_ARGUMENT)
    offset = None if is_blank(raw_offset) else _non_negative_whole_number(raw_offset)
    if offset is None and not is_blank(raw_offset):
        raise offset_refusal(raw_offset)
    raw_department_id = arguments.get("department_id")
    department_id = (
        None if raw_department_id is None else _coerce_department_id(raw_department_id, field="department_id")
    )
    return BlockedPeopleRequest(offset, department_id, sort_of(arguments), direction_of(arguments))


def _not_in_directory_line(query: Any) -> str:
    return (
        f"{header_text(query)} is not in the directory, so no department rule applies to it; "
        "check the address is spelled right."
    )


def _requested_subject(arguments: Dict[str, Any]) -> Tuple[str, str]:
    """What the caller asked about, as the header names it, and the key the answer must match."""
    subscriber = _text_argument(arguments, "subscriber")
    if subscriber:
        return subscriber, subscriber.casefold()
    department_id = str(_coerce_department_id(arguments.get("department_id"), field="department_id"))
    return f"department {department_id}", department_id


def _answered_subject_key(mode: Any, subject: Dict[str, Any], department: Dict[str, Any]) -> str:
    if mode == _DEPARTMENT_MODE:
        return str(department.get("id"))
    return str(subject.get("query")).strip().casefold()


def _check_limits_header(result: Any, arguments: Dict[str, Any]) -> str:
    """Name the blocking rules in the order the platform gave, with no blank line inside.

    Only names and counts are read; the verdict, its order and every other field reach the
    caller as the platform sent them, so the header can never re-rank what the page shows.
    """
    payload = as_dict(result)
    subject = as_dict(payload.get("subject"))
    mode = _subject_mode(subject)
    department = as_dict(subject.get("department"))
    query = subject.get("query")
    label = str(department.get("name") or query if mode == _DEPARTMENT_MODE else query)
    verdict = payload.get("verdict")
    notes = as_list(subject.get("notes"))
    in_directory = _NOT_IN_DIRECTORY_NOTE not in notes
    lines = [_check_limits_verdict_line(label, mode, verdict, in_directory)]
    if not in_directory and as_dict(verdict).get("state") in _BLOCKING_VERDICT_STATES:
        lines.append(_not_in_directory_line(query))
    if _KEY_NOT_INDEXED_NOTE in notes:
        lines.append(_KEY_NOT_INDEXED_LINE)
    for extra in (
        _blocking_rows_not_listed_line(payload),
        _switched_off_line(payload),
        _alerts_line(payload, mode),
    ):
        if extra:
            lines.append(extra)
    if mode == _DEPARTMENT_MODE:
        lines.append(_blocked_members_line(payload, department))
        blocked_now_page = _blocked_now_page_line(as_dict(payload.get("blockedNow")), department)
        if blocked_now_page:
            lines.append(blocked_now_page)
    requested, requested_key = _requested_subject(arguments)
    if _answered_subject_key(mode, subject, department) != requested_key:
        lines.append(f"Answered for {header_text(label)}, not for the requested {header_text(requested)}.")
    lines.append("Read-only: this action changes nothing.")
    return "\n".join(lines)


def _rule_names_by_id(result: Any) -> Dict[str, Any]:
    """Map ``rules[].ruleId`` to ``rules[].name``, keyed as strings.

    Both department summaries resolve rule ids the same way, and the keys are
    stringified because the id maps' values and ``ruleId`` are not guaranteed
    to share a JSON type. Advisory rows (notify-only per-person budgets from
    alerts) are skipped: their ``ruleId`` is an alert's id, which can equal a
    cost control's, and only a cost control can block or warn anyone.
    """
    rule_names: Dict[str, Any] = {}
    if not isinstance(result, dict):
        return rule_names
    rules = result.get("rules")
    if isinstance(rules, list):
        for rule in rules:
            if (
                isinstance(rule, dict)
                and rule.get("ruleId") is not None
                and rule.get("source") != ADVISORY_ROW_SOURCE
            ):
                rule_names[str(rule["ruleId"])] = rule.get("name")
    return rule_names


def _balance_sort_key(raw: Any) -> Any:
    """Order balances highest-first, keeping unparseable ones last.

    The map's values are decimals on the wire but a caller can be handed
    anything, and the point of the listing is "who is closest to the block",
    so a value that will not parse is kept (never dropped: it is a real
    warning) and sorted after the ones that will.
    """
    if isinstance(raw, bool):
        return (1, 0.0)
    if isinstance(raw, (int, float)):
        return (0, -float(raw))
    if isinstance(raw, str):
        try:
            return (0, -float(raw))
        except ValueError:
            return (1, 0.0)
    return (1, 0.0)


def _summarize_department_warnings(result: Any) -> Optional[str]:
    """Render ``departmentBudgetWarnings`` as which rules are warning how many people.

    The key is a flat map of subscriber email -> the id of the rule whose warn
    tier that person crossed, disjoint from ``departmentBudgetBlocks`` (a person
    already blocked is not warned). It answers "who is about to be blocked by a
    department budget", which the raw map does not: the same rule id repeats
    once per person, and the number that was compared against the threshold
    lives in a second map, ``departmentBudgetBlockBalances``.

    The summary is per rule, not per person: it names the rule, counts the
    people it is warning and lists their compared balances, and leaves the
    email addresses in the payload. Returns None when the key is absent, so a
    tenant on an older payload is not told that nobody is warned by a map that
    never came.
    """
    if not isinstance(result, dict):
        return None
    if result.get("departmentBudgetWarnings") is None:
        return None
    warnings = result["departmentBudgetWarnings"]
    if not isinstance(warnings, dict):
        return (
            "departmentBudgetWarnings was not the expected subscriber-email -> rule-id "
            "map; read it from the payload below."
        )
    if not warnings:
        return "No subscribers have crossed a department budget warn threshold."

    rule_names = _rule_names_by_id(result)
    balances = result.get("departmentBudgetBlockBalances")
    if not isinstance(balances, dict):
        # A missing or malformed balance map costs the balances, never the
        # warning: the counts are what tell an operator someone is at risk.
        balances = {}

    # Insertion-ordered so the rendering is stable for a given payload.
    counts: Dict[str, int] = {}
    per_rule_balances: Dict[str, List[Any]] = {}
    for email, rule_id in warnings.items():
        key = str(rule_id)
        counts[key] = counts.get(key, 0) + 1
        per_rule_balances.setdefault(key, [])
        balance = balances.get(email)
        if balance is not None:
            per_rule_balances[key].append(balance)

    lines: List[str] = []
    for key, count in counts.items():
        name = rule_names.get(key)
        label = name if name else f"rule {key}"
        subject = "subscriber" if count == 1 else "subscribers"
        line = f"- {label}: {count} {subject} warned"
        rendered_balances = sorted(per_rule_balances[key], key=_balance_sort_key)
        shown = rendered_balances[:_MAX_BLOCKED_SUBSCRIBERS_RENDERED]
        if shown:
            listing = ", ".join(str(balance) for balance in shown)
            remaining = len(rendered_balances) - len(shown)
            if remaining > 0:
                listing += f", and {remaining} more"
            line += f"; balances compared: {listing}"
        lines.append(line)

    total = len(warnings)
    subject = "subscriber is" if total == 1 else "subscribers are"
    header = (
        f"{total} {subject} approaching a department budget (warned, not blocked); "
        "see departmentBudgetWarnings in the payload below for who:"
    )
    return "\n".join([header] + lines)


def _summarize_department_blocks(result: Any) -> Optional[str]:
    """Render ``departmentBudgetBlocks`` as the people it says are blocked.

    The key is a flat map of subscriber email -> the id of the rule currently
    blocking that person, compiled server-side from department membership. It is
    NOT a per-department block count, so the summary resolves each value
    against ``rules`` to recover the rule name and lists the people.

    Returns None when the key is absent, so tenants on an older payload still
    format cleanly rather than being told "0 blocked" by a map that never came.
    """
    if not isinstance(result, dict):
        return None
    if result.get("departmentBudgetBlocks") is None:
        return None
    blocks = result["departmentBudgetBlocks"]
    if not isinstance(blocks, dict):
        return (
            "departmentBudgetBlocks was not the expected subscriber-email -> rule-id "
            "map; read it from the payload below."
        )
    if not blocks:
        return "No subscribers are currently blocked by a department budget."

    rule_names = _rule_names_by_id(result)

    rendered: List[str] = []
    for email, rule_id in list(blocks.items())[:_MAX_BLOCKED_SUBSCRIBERS_RENDERED]:
        name = rule_names.get(str(rule_id))
        rendered.append(f"{email} ({name})" if name else f"{email} (rule {rule_id})")
    remaining = len(blocks) - len(rendered)
    listing = ", ".join(rendered)
    if remaining > 0:
        listing += f", and {remaining} more (see departmentBudgetBlocks in the payload below)"

    subject = "subscriber is" if len(blocks) == 1 else "subscribers are"
    return (
        f"{len(blocks)} {subject} currently blocked by a department budget: "
        f"{listing}. This listing contains subscriber email addresses."
    )


def _narrowing_rule_id(arguments: Dict[str, Any]) -> Optional[Any]:
    """Return the rule_id that narrows the read, or None for a blank one.

    The registry passes a blank string through, and a blank id narrows
    nothing, so both the advisory guard and the request treat it as absent.
    """
    rule_id = arguments.get("rule_id")
    if isinstance(rule_id, str) and not rule_id.strip():
        return None
    return rule_id


def _strict_boolean_argument(arguments: Dict[str, Any], name: str) -> bool:
    """Read a boolean argument strictly, refusing anything else.

    The registry has already turned the usual string spellings into booleans,
    so a value still not boolean here is one the caller cannot have meant.
    """
    raw = arguments.get(name)
    if raw is None:
        return False
    if isinstance(raw, bool):
        return raw
    raise ToolError(
        message=f"{name} must be true or false, got {raw!r}",
        error_code=ErrorCodes.INVALID_PARAMETER,
        field=name,
        value=raw,
        suggestions=[f"get_enforcement_rules({name}=true)"],
    )


def _include_advisory_requested(arguments: Dict[str, Any]) -> bool:
    return _strict_boolean_argument(arguments, "include_advisory")


def _include_notify_only_requested(arguments: Dict[str, Any]) -> bool:
    return _strict_boolean_argument(arguments, NOTIFY_ONLY_INCLUDE_ARGUMENT)


def _advisory_rows(result: Any) -> List[Dict[str, Any]]:
    """Return the advisory rows (``source`` ANOMALY, from alerts) of a compiled ruleset."""
    if not isinstance(result, dict) or not isinstance(result.get("rules"), list):
        return []
    return [
        rule
        for rule in result["rules"]
        if isinstance(rule, dict) and rule.get("source") == ADVISORY_ROW_SOURCE
    ]


def _compiled_row_label(row: Dict[str, Any]) -> str:
    """A compiled row's name as one header line, or ``rule <ruleId>`` when it has none."""
    name = row.get("name")
    label = header_text(name) if isinstance(name, str) else ""
    return label or f"rule {header_text(row.get('ruleId'))}"


def _summarize_advisory_rows(result: Any, requested: bool) -> Optional[str]:
    """Name each notify-only per-person budget (alert) as one that never blocks, with its readingAt.

    A NOTIFY row carries the same breached and groupBreakdown fields a BLOCK
    rule does, so without this line a reader counts it as spend being stopped.
    Returns None when no advisory row came back and none was asked for, so the
    default read renders as it always has.
    """
    advisory = _advisory_rows(result)
    if not advisory:
        return "No notify-only per-person budgets (alerts) on this team." if requested else None

    lines: List[str] = []
    for row in advisory:
        reading_at = row.get("readingAt")
        reading = (
            f"per-person figures read at {header_text(reading_at)}"
            if reading_at
            else "no reading yet for the current window"
        )
        lines.append(f"- {_compiled_row_label(row)}: notify-only, never blocks; {reading}")

    if len(advisory) == 1:
        subject = "row is a notify-only per-person budget from an alert"
        verdict = "it alerts and never blocks, even when breached, so it is not an enforcement rule"
    else:
        subject = "rows are notify-only per-person budgets from alerts"
        verdict = "they alert and never block, even when breached, so they are not enforcement rules"
    header = f"{len(advisory)} {subject} (action NOTIFY, source {ADVISORY_ROW_SOURCE}): {verdict}:"
    return "\n".join([header] + lines)


def _notify_only_rows(result: Any) -> List[Dict[str, Any]]:
    """Return the budgets that only notify (``notifyOnly`` true) of a compiled ruleset."""
    if not isinstance(result, dict) or not isinstance(result.get("rules"), list):
        return []
    return [
        rule
        for rule in result["rules"]
        if isinstance(rule, dict)
        and rule.get("notifyOnly") is True
        and rule.get("source") != ADVISORY_ROW_SOURCE
    ]


def _summarize_notify_only_rows(result: Any, requested: bool, narrowed: bool) -> Optional[str]:
    """Name each budget that only notifies as one that warns and never blocks.

    Such a row carries the same breached and warnBreached fields a BLOCK rule
    does. A narrowed read that holds none says nothing: it shows one rule, not
    the team.
    """
    rows = _notify_only_rows(result)
    if not rows:
        return "No budgets that only notify on this team." if requested and not narrowed else None

    lines = [f"- {_compiled_row_label(row)}: only notifies, never blocks" for row in rows]
    if len(rows) == 1:
        subject = "row is a budget that only notifies"
        verdict = "it warns and never blocks, even when crossed"
    else:
        subject = "rows are budgets that only notify"
        verdict = "they warn and never block, even when crossed"
    header = f"{len(rows)} {subject} (notifyOnly true, action WARN_ONLY): {verdict}:"
    return "\n".join([header] + lines)


def _count_compiled_rows(result: Any, rules: List[Any]) -> str:
    """Count the rule rows apart from the two kinds that never block."""
    advisory_count = len(_advisory_rows(result))
    notify_only_count = len(_notify_only_rows(result))
    kinds = [f"{len(rules) - advisory_count - notify_only_count} rules"]
    if notify_only_count:
        kinds.append(f"{notify_only_count} budgets that only notify")
    if advisory_count:
        kinds.append(f"{advisory_count} notify-only per-person budgets")
    if len(kinds) == 1:
        return kinds[0]
    return ", ".join(kinds[:-1]) + " and " + kinds[-1]


_PERSONAL_LIMIT_STILL_LEFT_OUT = "PERSONAL_LIMIT_STILL_LEFT_OUT"


def _raise_if_personal_limit_still_left_out(error: ReveniumAPIError) -> None:
    """A personal limit cannot stop blocking while another rule leaves its person out."""
    if error.status_code != 422 or error.platform_code != _PERSONAL_LIMIT_STILL_LEFT_OUT:
        return
    raise ToolError(
        message=error.platform_message,
        error_code=ErrorCodes.INVALID_PARAMETER,
        suggestions=[
            "Another enabled cost control of the team leaves this person out with a SUBSCRIBER "
            "IS_NOT filter, so this personal limit is what still caps them. Remove that exclusion "
            "first, or keep this limit blocking.",
        ],
    ) from error


def _cost_control_list_filters(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """The query parameters the cost-control list sends for the caller's filters."""
    if arguments.get("query") is not None:
        raise_refusal(_TOP_LEVEL_QUERY_ON_LIST_REFUSAL, field="query", value=arguments["query"])
    refuse_ignored_filter(
        arguments.get("filters"),
        "type",
        listing="Cost controls",
        instead=_COST_CONTROL_TYPE_FILTER_ALTERNATIVE,
    )
    return creator_checked_filters(
        arguments.get("filters"), _COST_CONTROL_FILTER_MAP, action="list_cost_controls"
    )


class CostControlsManager:
    """Internal manager for cost-control CRUD and enforcement-visibility operations."""

    def __init__(self, client: ReveniumClient) -> None:
        """Initialize cost controls manager with client."""
        self.client = client

    async def list_cost_controls(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List cost controls with pagination and optional search."""
        arguments = validate_pagination_params(arguments, action="list cost controls")
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        filters = _cost_control_list_filters(arguments)
        response = await self.client.get_cost_controls(page=page, size=size, **filters)
        controls = self.client._extract_embedded_data(response)
        page_info = self.client._extract_pagination_info(response)
        result = {
            "action": "list",
            "cost_controls": controls,
            "pagination": page_info,
            "total_found": len(controls),
            "total_records": platform_total(page_info),
            "page": page,
        }
        if not controls and platform_total(page_info) in (0, None):
            note = no_rule_by_creator(filters, "cost control", narrowing=NAME_SEARCH_NARROWING)
            if note:
                result["note"] = note
        return result

    @classmethod
    def _raise_control_not_found(cls, control_id: str) -> None:
        """Raise a structured RESOURCE_NOT_FOUND ToolError for a missing control.

        Mirrors the manage_agents pattern so the caller sees "Cost control not
        found" instead of a passthrough upstream error, and no cross-tenant
        existence can be inferred.
        """
        raise cls._control_not_found(control_id)

    @staticmethod
    def _control_not_found(control_id: str) -> ToolError:
        return ToolError(
            message=f"Cost control not found for id: {control_id!r}",
            error_code=ErrorCodes.RESOURCE_NOT_FOUND,
            field="control_id",
            value=control_id,
            suggestions=[
                "Verify the cost control ID exists using list(action='list')",
                "Use list(filters={'query': '...'}) to search cost controls by name",
            ],
        )

    async def get_cost_control(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get a specific cost control by ID."""
        control_id = arguments.get("control_id")
        if not control_id:
            raise create_structured_missing_parameter_error(
                parameter_name="control_id",
                action="get cost control",
                examples={
                    "usage": "get(control_id='cc_123')",
                    "valid_format": "Cost control ID should be a string identifier",
                },
            )
        try:
            return await self.client.get_cost_control_by_id(control_id)
        except ReveniumAPIError as e:
            # Unknown ids can 400, deleted/foreign ids 403; GET-by-id has no
            # input other than the id, so 400/403/404 all mean "no accessible
            # cost control for this id". 5xx propagates — a server failure is
            # not evidence the control is missing.
            if e.status_code in (400, 403, 404):
                self._raise_control_not_found(control_id)
            raise

    async def create_cost_control(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new cost control.

        Refuses a field a cost control does not have, namedPeopleOnly, an
        ownNumbersOnly, which is only read back, and a periodOnly, which only an
        update takes, validates presence of the
        boundary-required write fields, then injects
        teamId when the caller omits it. The `action` value is passed through
        without a client-side enum check — the accepted set differs across
        environments (THROTTLE on prod but removed on dev; denyMessage is
        dev-only until v2.17.0), so the server is the authority.
        """
        control_data = arguments.get("control_data")
        if not control_data:
            raise create_structured_missing_parameter_error(
                parameter_name="control_data",
                action="create cost control",
                examples={
                    "usage": (
                        "create(control_data={'name': 'Monthly Guardrail', "
                        "'metricType': 'TOTAL_COST', 'hardLimit': 1000, "
                        "'windowType': 'MONTHLY', 'action': 'BLOCK'})"
                    ),
                    "required_fields": list(_CREATE_REQUIRED_FIELDS),
                },
            )
        COST_CONTROL_FIELDS.refuse_unknown(control_data, container="control_data")
        _refuse_named_people_only(control_data)
        _refuse_own_numbers_only_on_create(control_data)
        _refuse_period_only_on_create(control_data)
        missing = [f for f in _CREATE_REQUIRED_FIELDS if control_data.get(f) is None]
        if missing:
            raise create_structured_missing_parameter_error(
                parameter_name=f"control_data.{missing[0]}",
                action="create cost control",
                examples={
                    "usage": (
                        "create(control_data={'name': 'Monthly Guardrail', "
                        "'metricType': 'TOTAL_COST', 'hardLimit': 1000, "
                        "'windowType': 'MONTHLY', 'action': 'BLOCK'})"
                    ),
                    "required_fields": list(_CREATE_REQUIRED_FIELDS),
                    "missing_fields": missing,
                },
            )
        if "teamId" not in control_data:
            control_data = {**control_data, "teamId": self.client.team_id}
        return await self.client.create_cost_control(control_data)

    async def _stored_control(self, control_id: str) -> Dict[str, Any]:
        try:
            stored = await self.get_cost_control({"control_id": control_id})
        except ReveniumAPIError as e:
            logger.warning(f"Cost control {control_id} unreadable before update ({e.status_code})")
            raise _unreadable_control_refusal(control_id) from e
        if not isinstance(stored, dict):
            raise _unreadable_control_refusal(control_id)
        return stored

    async def _refuse_a_block_control_without_a_cap(
        self, control_id: str, control_data: Dict[str, Any]
    ) -> None:
        if not _may_leave_block_without_a_cap(control_data):
            return
        if {"action", "hardLimit"} <= control_data.keys():
            raise _capless_block_refusal(control_id)
        stored = await self._stored_control(control_id)
        action = control_data.get("action", stored.get("action"))
        hard_limit = control_data.get("hardLimit", stored.get("hardLimit"))
        if _is_block(action) and not _is_cap(hard_limit):
            raise _capless_block_refusal(control_id)

    async def update_cost_control(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing cost control.

        PATCH is a partial update server-side, so the body is sent unchanged,
        never merged with the stored control. It is refused first when it names a
        field a cost control does not have or namedPeopleOnly, sets a blank name
        or would leave a BLOCK control without a hardLimit. The stored
        control is read, through get_cost_control, only when the body alone
        cannot decide the latter; a read that fails for any other reason than
        not found refuses the update, since the platform stores a BLOCK control
        with no hardLimit. A hardLimit of zero or less
        is sent unread because the platform refuses it with a 400.
        """
        control_id = arguments.get("control_id")
        if not control_id:
            raise create_structured_missing_parameter_error(
                parameter_name="control_id",
                action="update cost control",
                examples={"usage": "update(control_id='cc_123', control_data={'hardLimit': 2000})"},
            )
        control_data = arguments.get("control_data")
        if not control_data:
            raise create_structured_missing_parameter_error(
                parameter_name="control_data",
                action="update cost control",
                examples={"usage": "update(control_id='cc_123', control_data={'hardLimit': 2000})"},
            )
        COST_CONTROL_FIELDS.refuse_unknown(control_data, container="control_data")
        if isinstance(control_data, dict):
            _refuse_named_people_only(control_data)
            _refuse_a_blank_name(control_data)
            await self._refuse_a_block_control_without_a_cap(control_id, control_data)
        try:
            return await self.client.update_cost_control(control_id, control_data)
        except ReveniumAPIError as e:
            # 403/404 mean the id does not resolve to an accessible control.
            # 400 is deliberately NOT folded on PATCH: it can describe a body
            # validation problem, which must reach the caller as the API error.
            _raise_if_personal_limit_still_left_out(e)
            if e.status_code in (403, 404):
                self._raise_control_not_found(control_id)
            raise

    async def delete_cost_control(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Delete a cost control by ID."""
        control_id = arguments.get("control_id")
        if not control_id:
            raise create_structured_missing_parameter_error(
                parameter_name="control_id",
                action="delete cost control",
                examples={"usage": "delete(control_id='cc_123')"},
            )
        change_reason = checked_change_reason(arguments.get(CHANGE_REASON_ARGUMENT))
        try:
            return await self.client.delete_cost_control(control_id, change_reason=change_reason)
        except ReveniumAPIError as e:
            _raise_if_personal_limit_still_left_out(e)
            if delete_refusal_is_id_or_change_reason(e, change_reason):
                raise id_or_change_reason_refused(
                    "cost control", "control_id", control_id, list_call="list(action='list')"
                ) from e
            if e.status_code in (400, 403, 404):
                self._raise_control_not_found(control_id)
            raise

    async def list_enforcement_events(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List enforcement events emitted when cost controls fire.

        Every filter is optional and built by name through
        ``_build_enforcement_event_filters``; see
        ``ENFORCEMENT_EVENT_ROW_FIELDS_NOTE`` for what the returned rows carry.
        """
        arguments = validate_pagination_params(arguments, action="list enforcement events")
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        filters = _build_enforcement_event_filters(arguments)
        response = await self.client.get_enforcement_events(page=page, size=size, **filters)
        events = self.client._extract_embedded_data(response)
        page_info = self.client._extract_pagination_info(response)
        return {
            "action": "list_enforcement_events",
            "enforcement_events": events,
            "pagination": page_info,
            "total_found": len(events),
            "total_records": platform_total(page_info),
            "page": page,
        }

    async def list_changes(self, arguments: Dict[str, Any]) -> str:
        """One page of a budget's change history, its linked alerts' changes included."""
        control_id = self._budget_history_id(arguments, "list_changes")
        arguments = validate_pagination_params(arguments, action="list budget changes")
        page = arguments.get("page", 0)
        response = await read_change_history(
            self.client.get_cost_control_changes(
                control_id, page=page, size=arguments.get("size", 20)
            ),
            not_found=lambda: self._control_not_found(control_id),
        )
        return render_change_page(f"Change history of budget {control_id}", response, page)

    async def get_changes_summary(self, arguments: Dict[str, Any]) -> str:
        """Who created a budget, who changed it last and why, from its own history."""
        control_id = self._budget_history_id(arguments, "get_changes_summary")
        summary = await read_change_history(
            self.client.get_cost_control_change_summary(control_id),
            not_found=lambda: self._control_not_found(control_id),
        )
        return render_change_summary(f"Change summary of budget {control_id}", summary)

    @staticmethod
    def _budget_history_id(arguments: Dict[str, Any], action: str) -> str:
        """The budget id a history read names."""
        control_id = arguments.get("control_id")
        if not control_id:
            raise create_structured_missing_parameter_error(
                parameter_name="control_id",
                action=action,
                examples={"usage": f"{action}(control_id='cc_123')"},
            )
        return str(control_id)

    # Decision (BACK-5680): GET /v2/api/ai/control-changes/export is not wrapped.
    #
    # list_control_changes below reads the same entries a page at a time. The export
    # answers text/csv, one row per setting changed, for the whole window in one body
    # that only the platform's row and byte ceilings bound, so it is neither pageable
    # nor a bounded MCP result, and the paged list already carries every field it has.
    #
    # What reopens it: a caller needs the file itself, to hand to someone outside the
    # conversation, and the MCP gains a way to deliver a file rather than inline text.
    # Then wrap it as its own read that names the row ceiling it can refuse at.
    async def list_control_changes(self, arguments: Dict[str, Any]) -> str:
        """One page of every change to the team's budgets and alerts in a required window."""
        window = {name: _text_argument(arguments, name) for name in ("since", "until")}
        missing = [name for name, value in window.items() if not value]
        if missing:
            raise_refusal(
                f"{CONTROL_CHANGES_WINDOW_NOTE} Missing: {' and '.join(missing)}. Example: "
                "list_control_changes(since='2026-10-01T00:00:00Z', until='2026-11-01T00:00:00Z').",
                error_code=ErrorCodes.MISSING_PARAMETER,
                field=missing[0],
            )
        arguments = validate_pagination_params(arguments, action="list control changes")
        page = arguments.get("page", 0)
        filters = {
            query_name: text
            for name, query_name in CONTROL_CHANGE_FILTER_MAP.items()
            if (text := _text_argument(arguments, name))
        }
        response = await read_change_history(
            self.client.get_control_changes(
                window["since"], window["until"], page=page, size=arguments.get("size", 20), **filters
            )
        )
        title = (
            f"Changes to the team's budgets and alerts from {window['since']} "
            f"until {window['until']}"
        )
        return render_team_change_page(title, response, page)

    async def get_enforcement_events_summary(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Count the matching enforcement events by outcome, over one window.

        Unpaged by contract (``ENFORCEMENT_SUBREADS_UNPAGED_NOTE``), and
        ``level``/``mode`` are accepted but not applied to the counts upstream
        (``ENFORCEMENT_LEVEL_MODE_NOTE``). The response is returned unmodified.
        """
        filters = _build_enforcement_event_filters(
            _with_checked_summary_subject(arguments), extra=_SUMMARY_SUBJECT_FILTER_MAP
        )
        return await self.client.get_enforcement_events_summary(**filters)

    async def get_enforcement_events_history(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Bucket the matching enforcement events over time.

        Unpaged (``ENFORCEMENT_SUBREADS_UNPAGED_NOTE``). A bucket with no
        events is absent rather than zero, so nothing here fills gaps in: an
        absent bar means no events, which the caller can render as it likes.
        The ``zone`` on the answer is the one actually used and can differ from
        the one asked for, so it is the label to read.
        """
        filters = _build_enforcement_event_filters(arguments, extra=_HISTORY_ONLY_FILTER_MAP)
        return await self.client.get_enforcement_events_history(**filters)

    async def get_enforcement_events_affected(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List the people and objects the matching enforcement events name.

        Unpaged and capped upstream (``ENFORCEMENT_SUBREADS_UNPAGED_NOTE``):
        ``total`` is what says whether the rows are everybody, and
        ``affected_search`` — not a second page — is how somebody below the cap
        is reached. The response is returned unmodified.
        """
        filters = _build_enforcement_event_filters(arguments, extra=_AFFECTED_ONLY_FILTER_MAP)
        return await self.client.get_enforcement_events_affected(**filters)

    async def get_enforcement_rule_roster(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Page one grouped rule's roster (``ENFORCEMENT_ROSTER_NOTE``).

        ``rule_id`` is required: a roster belongs to one rule, and the query
        parameter is required upstream.
        """
        rule_id = arguments.get("rule_id")
        if not rule_id:
            raise create_structured_missing_parameter_error(
                parameter_name="rule_id",
                action="read an enforcement rule roster",
                examples={
                    "usage": "get_enforcement_rule_roster(rule_id='cc_123')",
                    "valid_format": ENFORCEMENT_ROSTER_NOTE,
                },
            )
        arguments = validate_pagination_params(arguments, action="read an enforcement rule roster")
        try:
            return await self.client.get_enforcement_rule_roster(
                rule_id=rule_id,
                page=arguments.get("page", 0),
                size=arguments.get("size", 20),
                search=arguments.get("search"),
                band=arguments.get("band"),
                sort=arguments.get("sort"),
                dimension=arguments.get("dimension"),
            )
        except ReveniumAPIError as e:
            # A pooled rule has no roster at all, and so does an id no rule
            # carries; upstream answers 404 to both, which reads as a missing
            # endpoint unless it is translated.
            if e.status_code == 404:
                raise ToolError(
                    message=f"No roster for rule {rule_id}",
                    error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                    field="rule_id",
                    value=rule_id,
                    suggestions=[
                        "A pooled cost control groups on nothing and has no roster; "
                        "check the rule's groupBy with get_enforcement_rules(rule_id=...).",
                        "Confirm the rule id exists on this team with get_enforcement_rules().",
                        *_roster_cut_to_a_department_admin_cause(),
                    ],
                )
            raise

    async def get_enforcement_rules(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get the compiled enforcement rule set for the current team.

        The team id is the path parameter (from the client's configured
        team_id); the response is the compiled ruleset, e.g.
        {"rules": [...], "compiledAt": ...}.

        An optional ``rule_id`` narrows the answer to one rule. Upstream
        answers an id it does not know with 200 and an empty ``rules`` list
        rather than 404, so the action boundary has to say "no compiled rule
        with this id" instead of reporting a team with no rules — which is why
        the narrowing is recorded on the result.

        The compiled payload is returned unmodified. Read-only response fields
        such as ``groupBreakdown`` (shape documented on the Enforcement
        Visibility capability) are never synthesized when the API omits them: a
        missing or null groupBreakdown means the rule is pooled, which is not
        the same thing as a grouped rule with zero groups.

        The payload also carries ``departmentBudgetBlocks`` and
        ``departmentBudgetWarnings`` on tenants with department budgets;
        ``_summarize_department_blocks`` and ``_summarize_department_warnings`` are
        what turn them into readable prose at the action boundary.

        ``include_advisory`` adds the notify-only per-person budgets (alerts)
        (``ENFORCEMENT_ADVISORY_ROWS_NOTE``). It is refused beside ``rule_id``
        because the platform drops advisory rows on a narrowed read, and an
        answer without them would read as a team that has none.

        ``include_notify_only`` adds the budgets that only notify
        (``ENFORCEMENT_NOTIFY_ONLY_ROWS_NOTE``). It is not refused beside
        ``rule_id``: the platform honours it there.
        """
        rule_id = _narrowing_rule_id(arguments)
        include_advisory = _include_advisory_requested(arguments)
        if include_advisory and rule_id:
            raise ToolError(
                message=(
                    "include_advisory cannot be combined with rule_id: the platform "
                    "returns notify-only per-person budgets (alerts) only on the "
                    "whole-team read"
                ),
                error_code=ErrorCodes.INVALID_PARAMETER,
                field="include_advisory",
                value=True,
                suggestions=[
                    "get_enforcement_rules(include_advisory=true, include_notify_only=true) "
                    "to list every rule, budget that only notifies and notify-only "
                    "per-person budget (alert)",
                    "get_enforcement_rules(rule_id='cc_123') to read one rule; "
                    "include_notify_only=true is honoured beside rule_id",
                ],
            )
        return await self.client.get_enforcement_rules(
            rule_id=rule_id,
            include_advisory=include_advisory,
            include_notify_only=_include_notify_only_requested(arguments),
        )

    async def check_limits(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Read who is blocked and by which rules (``CHECK_LIMITS_NOTE``), unchanged.

        The caller's own credential makes the request, so the platform's gate decides
        who may be checked; this method adds no gate of its own and never softens the
        platform's refusal into an answer.
        """
        subscriber = _text_argument(arguments, "subscriber")
        raw_department_id = arguments.get("department_id")
        if bool(subscriber) == (not is_blank(raw_department_id)):
            raise ToolError(
                message="check_limits needs exactly one of subscriber and department_id",
                error_code=ErrorCodes.INVALID_PARAMETER,
                field="subscriber",
                suggestions=[
                    "check_limits(subscriber='tomas@acme.com') for one person",
                    "check_limits(department_id=173) for one department",
                ],
            )
        department_id = (
            None if subscriber else _coerce_department_id(raw_department_id, field="department_id")
        )
        blocked_now_offset = _blocked_now_offset(arguments, department_id)
        try:
            result = await self.client.get_enforcement_coverage(
                subscriber=subscriber or None, department_id=department_id, blocked_now_offset=blocked_now_offset
            )
        except ReveniumAPIError as e:
            _raise_a_check_limits_refusal(e, department_id, "nothing about the subject was read")
            raise
        if not result:
            raise ToolError(
                message="Check limits returned no answer, so nothing can be said about blocks. Try again.",
                error_code=ErrorCodes.API_ERROR,
            )
        return result

    async def list_blocked_people(self, request: BlockedPeopleRequest) -> Dict[str, Any]:
        """Read one page of everyone a budget is blocking right now (``LIST_BLOCKED_PEOPLE_NOTE``), unchanged.

        The caller's own credential makes the request, so the platform decides what the list
        covers: the team, a Department Admin's departments, or the department asked for.
        """
        try:
            result = await self.client.get_blocked_people(
                offset=request.offset,
                department_id=request.department_id,
                sort=request.sort,
                direction=request.direction,
            )
        except ReveniumAPIError as e:
            _raise_a_check_limits_refusal(e, request.department_id, "nothing was read")
            raise
        if not result:
            raise ToolError(
                message=(
                    "list_blocked_people returned no answer, so nothing can be said about who is blocked. Try again."
                ),
                error_code=ErrorCodes.API_ERROR,
            )
        return result

    async def list_filter_values(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List the values a cost-control filter accepts (``FILTER_VALUES_NOTE``)."""
        dimension = str(arguments.get("dimension") or FILTER_VALUES_DIMENSION).strip().upper()
        if dimension != FILTER_VALUES_DIMENSION:
            raise ToolError(
                message=(
                    f"list_filter_values lists {FILTER_VALUES_DIMENSION} only; "
                    f"{dimension} is not listed"
                ),
                error_code=ErrorCodes.INVALID_VALUE,
                field="dimension",
                value=dimension,
                suggestions=[
                    f"Call list_filter_values(dimension='{FILTER_VALUES_DIMENSION}') "
                    "or omit dimension.",
                    "Other dimensions are not listed; the server validates their values on save.",
                ],
            )
        try:
            return await self.client.get_cost_control_filter_values(dimension)
        except ReveniumAPIError as e:
            # A platform released before the endpoint answers 404 for the
            # unmapped route; the caller needs to know the save still validates.
            if e.status_code == 404:
                raise ToolError(
                    message=FILTER_VALUES_NOT_OFFERED_NOTE,
                    error_code=ErrorCodes.RESOURCE_UNAVAILABLE,
                    field="action",
                    value="list_filter_values",
                    suggestions=[
                        "Write the provider filter with create or update and read the "
                        "400 message if the value is refused.",
                    ],
                )
            raise

    async def preview_department_group(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Preview the departments under a parent before creating a DEPARTMENT rule.

        Read-only and never called implicitly from create/update. Read
        targetCount for what it is: the DIRECT CHILDREN of the given
        parent. The groupBy=DEPARTMENT rule this previews is organization-wide
        and unscoped by that parent — it caps every attributed department in
        the organization, so the preview can materially understate the
        created rule's fan-out (upstream's own contract note).
        """
        raw_parent_id = arguments.get("parent_department_id")
        if raw_parent_id is None or (isinstance(raw_parent_id, str) and not raw_parent_id.strip()):
            raise create_structured_missing_parameter_error(
                parameter_name="parent_department_id",
                action="preview department group",
                examples={
                    "usage": "preview_department_group(parent_department_id=173)",
                    "valid_format": DEPARTMENT_ID_SOURCE_NOTE,
                },
            )
        parent_department_id = _coerce_department_id(raw_parent_id)

        # Typed as Any on purpose: the client's return annotation promises a dict,
        # but that promise is a cast over an untyped JSON body, so the shape check
        # below is a real runtime guard rather than dead code.
        response: Any
        try:
            response = await self.client.preview_department_group(parent_department_id)
        except ReveniumAPIError as e:
            # The endpoint refuses an ungated tenant before it counts anything:
            # 403 from the feature gate, 422 from the org-unit-attribution-enabled check
            # nested under it. Both mean "not enabled", which is a different
            # answer from "your key cannot do this" and must read that way.
            if e.status_code in (403, 422):
                raise ToolError(
                    message="Department budgets are not enabled for this team",
                    error_code=ErrorCodes.API_AUTHORIZATION,
                    field="parent_department_id",
                    value=parent_department_id,
                    suggestions=[
                        DEPARTMENT_BUDGETS_FEATURE_NOTE,
                        "Ask Revenium to enable department budgets for this tenant, "
                        "then retry preview_department_group.",
                    ],
                )
            raise

        if not isinstance(response, dict):
            # Documented as {targetCount, targets}; anything else is an upstream
            # contract change, and saying so beats reporting a fabricated zero.
            return {
                "action": "preview_department_group",
                "parent_department_id": str(parent_department_id),
                "warning": (
                    "The preview endpoint answered with an unexpected shape "
                    "(expected an object with targetCount and targets)."
                ),
                "raw_response": response,
            }

        target_count = response.get("targetCount")
        targets = response.get("targets")
        if not isinstance(target_count, int) or isinstance(target_count, bool) or not isinstance(targets, list):
            # A response that is a dict but not the documented shape must take
            # the same warning path as a non-dict one — silently rendering
            # "None per-department budgets" would present a contract change as
            # an answer.
            return {
                "action": "preview_department_group",
                "parent_department_id": str(parent_department_id),
                "warning": (
                    "The preview endpoint answered with an unexpected shape "
                    "(expected an object with an integer targetCount and a "
                    "targets list)."
                ),
                "raw_response": response,
            }

        return {
            "action": "preview_department_group",
            "parent_department_id": str(parent_department_id),
            "target_count": target_count,
            "targets": targets,
        }


class CostControlsManagement(ToolBase):
    """Consolidated AI cost-controls management MCP tool.

    Exposes the Revenium AI Cost Controls API with 21 actions:
    - 5 CRUD: list, get, create, update, delete
    - 8 enforcement visibility: list_enforcement_events,
      get_enforcement_events_summary, get_enforcement_events_history,
      get_enforcement_events_affected, get_enforcement_rules,
      get_enforcement_rule_roster, check_limits, list_blocked_people
    - 3 change history: list_changes, get_changes_summary,
      list_control_changes
    - 1 department scoping: preview_department_group
    - 1 filter lookup: list_filter_values
    - 3 introspection: get_capabilities, get_examples, get_tool_metadata
    """

    tool_name = "manage_cost_controls"
    tool_description = (
        "AI spend guardrail management for Revenium platform. Cost controls pair "
        "a warn threshold and a hard limit over a spend window with an enforcement "
        "action taken when the limit is crossed; the enforcement surface exposes "
        "the events fired and the compiled rules evaluated. "
        + COST_CONTROL_GROUP_BY_NOTE
        + " "
        "Guardrails can be scoped per department with groupBy=DEPARTMENT, and "
        "preview_department_group reports the direct children of a parent department "
        "before a rule is written - note the created DEPARTMENT rule itself is "
        "organization-wide, capping every attributed department, so the preview "
        "can understate the rule's real fan-out. "
        "Enforcement events can be narrowed by window, tier, mode, group, "
        "transaction and free text, counted with get_enforcement_events_summary "
        "(also for one person or one department), "
        "bucketed over time with get_enforcement_events_history and reduced to who "
        "they name with get_enforcement_events_affected; get_enforcement_rule_roster "
        "pages one grouped rule's people or departments against its cap. "
        "check_limits says whether one person or department is blocked now and by which "
        "rules, in enforcement order, as the Check limits page does. "
        "list_blocked_people lists everyone a budget is blocking right now, across the team "
        "or one department, with the budgets blocking each person. "
        "list_filter_values lists the PROVIDER values a provider filter accepts. "
        "list_changes and get_changes_summary read who changed a budget, when and why; "
        "list_control_changes reads every budget and alert change of the team within a "
        "since/until window the caller must give. "
        "Key actions: list, get, create, update, delete, list_enforcement_events, "
        "get_enforcement_events_summary, get_enforcement_events_history, "
        "get_enforcement_events_affected, get_enforcement_rules, "
        "get_enforcement_rule_roster, check_limits, list_blocked_people, list_changes, get_changes_summary, "
        "list_control_changes, preview_department_group, list_filter_values. "
        "Use get_capabilities for full action list."
    )
    business_category = "Core Business Management Tools"
    tool_type = ToolType.CRUD
    tool_version = "1.0.0"

    def __init__(self, ucm_helper: Any = None) -> None:
        """Initialize cost controls management."""
        super().__init__(ucm_helper)

    async def _get_input_schema(self) -> Dict[str, Any]:
        """Return the JSON schema for manage_cost_controls."""
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": await self._get_supported_actions(),
                    "description": "Action to perform on cost controls",
                },
                "control_id": {
                    "type": "string",
                    "description": (
                        "Cost control identifier for get, update, delete, list_changes and "
                        "get_changes_summary"
                    ),
                },
                "control_data": {
                    "type": "object",
                    "description": (
                        "Cost control data for create or update operations. "
                        "Required for create: name, metricType, hardLimit, windowType, action. "
                        "windowType values observed on dev: DAILY, WEEKLY, MONTHLY, QUARTERLY (server-validated; not enforced client-side). "
                        + HISTORY_FIELDS_NOTE + " " + UNKNOWN_FIELDS_NOTE
                    ),
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": (
                                "Human-friendly name for the guardrail (required for create). "
                                "update refuses a blank name."
                            ),
                        },
                        "description": {
                            "type": "string",
                            "description": "Optional free-text description of the guardrail",
                        },
                        "metricType": {
                            "type": "string",
                            "description": (
                                "The spend metric the control tracks (free string; the server "
                                "validates the accepted set, e.g. TOTAL_COST). Required for create. "
                                + TOOL_METRICS_NOTE
                            ),
                        },
                        "warnThreshold": {
                            "type": "number",
                            "description": (
                                "Spend level that raises a warning without enforcing (optional). "
                                "On a budget with warnLevels and a hardLimit it is the lowest "
                                "level's amount, set by the platform."
                            ),
                        },
                        "warnLevels": {
                            "type": ["array", "null"],
                            "items": {"type": "number", "minimum": 1, "maximum": 99.99},
                            "maxItems": 10,
                            "uniqueItems": True,
                            "description": WARN_LEVELS_NOTE,
                        },
                        "hardLimit": {
                            "type": "number",
                            "description": (
                                "Spend level that triggers the enforcement action (required for "
                                "create). On update, null clears it, which update refuses when the "
                                "control would then be a BLOCK control with no hardLimit, including "
                                "when the update sets action BLOCK on a control that has none. To "
                                "raise it only until the current period ends, send periodOnly "
                                "RESTORE_LIMIT with it."
                            ),
                        },
                        "windowType": {
                            "type": "string",
                            "description": (
                                "The spend window the thresholds apply over (free string; the "
                                "server validates; values observed on dev: DAILY, WEEKLY, MONTHLY, QUARTERLY). Required for create."
                            ),
                        },
                        "action": {
                            "type": "string",
                            "description": (
                                "Enforcement action taken when the hard limit is crossed. Free "
                                "string — the accepted set differs per environment, so it is not "
                                "validated client-side; the server is the authority. Required for create."
                            ),
                        },
                        "shadowMode": {
                            "type": "boolean",
                            "description": (
                                "When true, the control is evaluated and its firing logged, but the "
                                "enforcement action is NOT applied (dry-run visibility)."
                            ),
                        },
                        "enabled": {
                            "type": "boolean",
                            "description": "Whether the control is active. Disabled controls are not evaluated.",
                        },
                        "groupBy": {
                            "type": "string",
                            "description": (
                                "Optional dimension that gives one independent budget per person "
                                "(SUBSCRIBER) or per department (DEPARTMENT) instead of a single pooled one. "
                                + COST_CONTROL_GROUP_BY_NOTE
                                + " JOB_TYPE and TOOL are not accepted, and a rule on a tool metric "
                                "(TOOL_CALL_COUNT, TOOL_COST) takes no groupBy. "
                                "Use preview_department_group to see the direct children of a parent department "
                                "before creating a DEPARTMENT rule; note the created rule caps every "
                                "attributed department organization-wide, not only the departments under that parent. "
                                + DEPARTMENT_DIMENSION_SCOPE_NOTE
                                + " "
                                + deprecated_aliases_note("DEPARTMENT")
                            ),
                        },
                        "filters": {
                            "type": "array",
                            "description": (
                                "Optional filters narrowing which spend the control tracks. On update "
                                "the list replaces the existing set (an empty list clears every "
                                "filter); it is never merged. "
                                + DEPARTMENT_ID_SOURCE_NOTE
                            ),
                            "items": {
                                "type": "object",
                                "properties": {
                                    "dimension": {
                                        "type": "string",
                                        "description": (
                                            "Spend dimension the filter matches on, e.g. DEPARTMENT for a "
                                            "department. Free string — the server validates. "
                                            + JOB_TYPE_AND_TOOL_FILTERS_NOTE
                                            + " "
                                            + FILTER_VALUES_NOTE
                                            + " "
                                            + DEPARTMENT_DIMENSION_SCOPE_NOTE
                                            + " "
                                            + deprecated_aliases_note("DEPARTMENT")
                                        ),
                                    },
                                    "operator": {
                                        "type": "string",
                                        "description": (
                                            "Comparison applied to value (server-validated). "
                                            + FILTER_IN_OPERATOR_NOTE
                                            + " DEPARTMENT is the exception: it accepts only IS, so "
                                            "one control cannot cover several departments through "
                                            "an IN row."
                                        ),
                                    },
                                    "value": {
                                        "type": "string",
                                        "description": (
                                            "Value matched on this dimension, for every operator "
                                            "except IN (which uses values). For DEPARTMENT this is "
                                            "the raw numeric department id as a string, e.g. '173'."
                                        ),
                                    },
                                    "values": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                        "description": (
                                            "Value list for the IN operator, e.g. ['gpt-4', "
                                            "'claude-sonnet-4-5'] to cover several models in one "
                                            "row. Send it instead of value, not alongside it. "
                                            + FILTER_IN_OPERATOR_NOTE
                                        ),
                                    },
                                    "includeDescendants": {
                                        "type": "boolean",
                                        "description": (
                                            "Meaningful only when this filter's dimension is DEPARTMENT: "
                                            "when true the filter also counts spend attributed to "
                                            "departments nested beneath the one named by value, instead of "
                                            "that department alone."
                                        ),
                                    },
                                },
                            },
                        },
                        "warnOnlyUntil": {
                            "type": ["string", "null"],
                            "format": "date-time",
                            "description": WARN_ONLY_UNTIL_NOTE,
                        },
                        PERIOD_ONLY_FIELD: {
                            "type": ["string", "null"],
                            "enum": [*PERIOD_ONLY_VALUES, None],
                            "description": PERIOD_ONLY_NOTE,
                        },
                        "notifyMeasuredPerson": {
                            "type": ["boolean", "null"],
                            "description": NOTIFY_MEASURED_PERSON_NOTE,
                        },
                        "copyDepartmentAdmins": {
                            "type": ["boolean", "null"],
                            "description": COPY_DEPARTMENT_ADMINS_NOTE,
                        },
                        "notificationChannelIds": {
                            "type": "array",
                            "description": "Optional notification channel IDs alerted when the control fires",
                        },
                        "notificationEmails": {
                            "type": ["array", "null"],
                            "items": {"type": "string", "format": "email"},
                            "maxItems": NOTIFICATION_EMAILS_MAX,
                            "description": (
                                "Optional email addresses that receive the control's warn and "
                                f"block notices, at most {NOTIFICATION_EMAILS_MAX}. Addresses are "
                                "trimmed and lowercased, and duplicates collapse. A shadow-mode "
                                "control emails a preview. "
                                + NOTIFICATION_EMAILS_PATCH_NOTE
                            ),
                        },
                        CHANGE_REASON_FIELD: change_reason_field_schema(),
                        "aiAnomalyId": {
                            "type": ["string", "null"],
                            "description": AI_ANOMALY_LINK_NOTE,
                        },
                    },
                },
                CHANGE_REASON_ARGUMENT: COST_CONTROL_CHANGE_REASON.schema(),
                "parent_department_id": {
                    "type": ["string", "integer"],
                    "description": (
                        "Department whose descendants preview_department_group counts. "
                        + DEPARTMENT_ID_SOURCE_NOTE
                    ),
                },
                **deprecated_argument_properties("parent_department_id", ["string", "integer"]),
                "rule_id": {
                    "type": "string",
                    "description": (
                        "Cost-control (rule) ID. Optional on the enforcement-event "
                        "actions and on get_enforcement_rules (which narrows to that "
                        "one compiled rule); REQUIRED for get_enforcement_rule_roster."
                    ),
                },
                "subscriber": {
                    "type": "string",
                    "description": (
                        "check_limits and get_enforcement_events_summary only: the person to "
                        "check or count events for, an email address or a subscriber id. Send "
                        "it or department_id, not both. On the summary it does not combine "
                        f"with {_SUMMARY_SUBJECT_EXCLUDED_TEXT}."
                    ),
                },
                "department_id": {
                    "type": ["string", "integer"],
                    "description": (
                        "check_limits, get_enforcement_events_summary and list_blocked_people only: "
                        "the department to check, count events for or list blocked people in (with "
                        "its sub-departments), a raw numeric id. On check_limits and the summary send "
                        "it or subscriber, not both. On the summary it does not combine with "
                        f"{_SUMMARY_SUBJECT_EXCLUDED_TEXT}. "
                        + DEPARTMENT_ID_SOURCE_NOTE
                    ),
                },
                OFFSET_ARGUMENT: {
                    "type": ["string", "integer"],
                    "description": (
                        "list_blocked_people only: where the page of 25 blocked people starts, as "
                        "nextOffset of the previous answer gives it. Defaults to 0."
                    ),
                },
                DIRECTION_ARGUMENT: {
                    "type": "string",
                    "enum": list(BLOCKED_PEOPLE_DIRECTIONS),
                    "description": "list_blocked_people only: the order of sort, asc (the default) or desc.",
                },
                BLOCKED_NOW_OFFSET_ARGUMENT: {
                    "type": ["string", "integer"],
                    "description": (
                        "check_limits with department_id only: where the list of blocked people "
                        "starts, as blockedNow.nextOffset of the previous answer gives it. "
                        "Defaults to 0."
                    ),
                },
                "include_advisory": {
                    "type": "boolean",
                    "description": (
                        "Optional on get_enforcement_rules. " + ENFORCEMENT_ADVISORY_ROWS_NOTE
                    ),
                },
                NOTIFY_ONLY_INCLUDE_ARGUMENT: {
                    "type": "boolean",
                    "description": (
                        "Optional on get_enforcement_rules. " + ENFORCEMENT_NOTIFY_ONLY_ROWS_NOTE
                    ),
                },
                "since": {
                    "type": "string",
                    "description": (
                        "REQUIRED for list_control_changes: the window's start, inclusive. "
                        + CONTROL_CHANGES_WINDOW_NOTE
                        + " Optional lower time bound for the enforcement-event actions "
                        "(a full ISO-8601 timestamp, inclusive, measured on when the event was "
                        "written). A date alone is refused with a 422 naming the format - "
                        "verified on dev 2026-09-23. Omitted, the range starts 30 days "
                        "before its end."
                    ),
                },
                "until": {
                    "type": "string",
                    "description": (
                        "REQUIRED for list_control_changes: the window's end, exclusive. "
                        "Optional upper time bound for the enforcement-event actions "
                        "(a full ISO-8601 timestamp, inclusive, not a bare date). Omitted, the "
                        "range ends now. A range "
                        "longer than 30 days that ends in the past is refused with 422 "
                        "rather than trimmed."
                    ),
                },
                "subject_type": {
                    "type": "string",
                    "description": (
                        "list_control_changes only: COST_CONTROL for budgets, ALERT for "
                        "alerts, or ALL (the default)."
                    ),
                },
                "subject_id": {
                    "type": "string",
                    "description": (
                        "list_control_changes only: one budget or alert id; needs "
                        "subject_type COST_CONTROL or ALERT. An unknown id matches nothing."
                    ),
                },
                "change_type": {
                    "type": "string",
                    "description": (
                        "list_control_changes only: CREATED, EDITED, DELETED or "
                        "STARTING_STATE; several separated by commas."
                    ),
                },
                "changed_by": {
                    "type": "string",
                    "description": (
                        "list_control_changes only: a person's email, case-insensitive; "
                        "also matches the changes made through that person's API keys."
                    ),
                },
                "api_key_id": {
                    "type": "string",
                    "description": (
                        "list_control_changes only: an API key id; matches the changes "
                        "made through that key."
                    ),
                },
                "level": {
                    "type": "string",
                    "description": (
                        "Which tier of enforcement events to return: HARD, WARN or ALL. "
                        + ENFORCEMENT_LEVEL_MODE_NOTE
                    ),
                },
                "mode": {
                    "type": "string",
                    "description": (
                        "Whether to return real enforcement actions (ENFORCED), a shadow "
                        "rule's would-have-done rows (SHADOW) or both (ALL). "
                        + ENFORCEMENT_LEVEL_MODE_NOTE
                    ),
                },
                "query": {
                    "type": "string",
                    "description": (
                        "Optional free-text search over an enforcement event's details "
                        "string (rule name, tenant, group, masked API-key hint), matched "
                        "case-insensitively. This is the enforcement-event search; the "
                        "cost-control list searches names through filters={'query': ...}."
                    ),
                },
                "group_by": {
                    "type": "string",
                    "description": (
                        "Dimension the group_value belongs to (SUBSCRIBER, DEPARTMENT, MODEL, "
                        "...). " + ENFORCEMENT_GROUP_PAIR_NOTE
                    ),
                },
                "group_value": {
                    "type": "string",
                    "description": (
                        "Exact affected person or object to narrow the enforcement-event "
                        "actions to. " + ENFORCEMENT_GROUP_PAIR_NOTE
                    ),
                },
                "transaction_id": {
                    "type": "string",
                    "description": (
                        "Optional exact match on the request that tripped a rule, for the "
                        "enforcement-event actions."
                    ),
                },
                "bucket": {
                    "type": "string",
                    "description": (
                        "Bar width for get_enforcement_events_history: HOUR, DAY (the "
                        "default) or WEEK. HOUR is what keeps a one-day window from "
                        "drawing a single bar."
                    ),
                },
                "zone": {
                    "type": "string",
                    "description": (
                        "IANA region id the history buckets are cut in, e.g. "
                        "'America/Denver'; defaults to UTC. An offset such as 'UTC+01:00' "
                        "is not a zone name and is refused with 422. Read the zone on the "
                        "answer, not this one: an unrecognised region falls back to UTC."
                    ),
                },
                "affected_search": {
                    "type": "string",
                    "description": (
                        "Case-insensitive substring of the affected person or object for "
                        "get_enforcement_events_affected, narrowing the rows and the total "
                        "together so somebody below the row cap can still be reached. "
                        "Unlike query, it searches the affected value alone."
                    ),
                },
                "search": {
                    "type": "string",
                    "description": (
                        "Case-insensitive substring over a roster row's key, label and "
                        "email for get_enforcement_rule_roster; narrows the rows and the "
                        "total together."
                    ),
                },
                "band": {
                    "type": "string",
                    "description": (
                        "Narrow get_enforcement_rule_roster to one band: BLOCKED, WARNED, "
                        "UNDER or ALL. The whole-roster counts on the answer ignore it."
                    ),
                },
                "sort": {
                    "type": "string",
                    "description": (
                        "Roster sort field for get_enforcement_rule_roster: PERCENT, SPEND, "
                        f"NAME or LAST_EVENT. For list_blocked_people: {', '.join(BLOCKED_PEOPLE_SORTS)}; "
                        "omitted, people blocked by the most budgets come first. "
                        f'In the platform\'s words: "{AMOUNT_SORT_QUOTE}."'
                    ),
                },
                "dimension": {
                    "type": "string",
                    "description": (
                        "Roster grouping guard for get_enforcement_rule_roster: SUBSCRIBER "
                        "or DEPARTMENT. A dimension that disagrees with the rule's own "
                        "grouping is refused rather than answered with the other kind of row. "
                        "For list_filter_values it is the filter dimension to list, "
                        "defaulting to PROVIDER, the only one the platform lists."
                    ),
                },
                "page": {
                    "type": "integer",
                    "minimum": 0,
                    "description": (
                        "Page number for pagination (0-based). "
                        + ENFORCEMENT_SUBREADS_UNPAGED_NOTE
                        + " get_changes_summary is unpaged too."
                    ),
                },
                "size": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Number of items per page",
                },
                "filters": {
                    "type": "object",
                    "description": _COST_CONTROL_FILTERS_DESCRIPTION,
                },
            },
            "required": ["action"],
        }

    async def _get_supported_actions(self) -> List[str]:
        """Get list of supported actions for this tool."""
        return [
            # CRUD actions
            "list",
            "get",
            "create",
            "update",
            "delete",
            # Enforcement visibility
            "list_enforcement_events",
            "get_enforcement_events_summary",
            "get_enforcement_events_history",
            "get_enforcement_events_affected",
            "get_enforcement_rules",
            "get_enforcement_rule_roster",
            CHECK_LIMITS_ACTION,
            LIST_BLOCKED_PEOPLE_ACTION,
            # Change history
            "list_changes",
            "get_changes_summary",
            "list_control_changes",
            # Department scoping
            "preview_department_group",
            # Filter lookup
            "list_filter_values",
            # Introspection
            "get_capabilities",
            "get_examples",
            "get_tool_metadata",
        ]

    async def _get_tool_capabilities(self) -> List[ToolCapability]:
        return [
            ToolCapability(
                name="Cost Control CRUD",
                description="Lifecycle management for AI spend guardrails",
                parameters={
                    "list": {
                        "page": "int (optional)",
                        "size": "int (optional)",
                        "filters": _COST_CONTROL_FILTERS_DESCRIPTION,
                    },
                    "get": {"control_id": "str"},
                    "create": {
                        "control_data": (
                            "dict (required: name, metricType, hardLimit, windowType, action; "
                            "optional: description, warnThreshold, warnLevels, shadowMode, enabled, groupBy, "
                            "filters, notificationChannelIds, notificationEmails, changeReason, "
                            "aiAnomalyId, notifyMeasuredPerson, copyDepartmentAdmins; periodOnly "
                            "is refused on create). "
                            "Read accepted PROVIDER filter values with list_filter_values first. "
                            + HISTORY_FIELDS_NOTE + " " + UNKNOWN_FIELDS_NOTE
                        )
                    },
                    "update": {
                        "control_id": "str",
                        "control_data": (
                            "dict (partial — PATCH sends the given fields as-is). "
                            "notificationEmails: " + NOTIFICATION_EMAILS_PATCH_NOTE
                            + f" periodOnly ({PERIOD_ONLY_VALUES_TEXT}) schedules or cancels a "
                            "return of the hardLimit at the end of the current period and is "
                            "sent only when given; see the limitations for its rules."
                            + " Read accepted PROVIDER filter values with list_filter_values first. "
                            + HISTORY_FIELDS_NOTE + " " + UNKNOWN_FIELDS_NOTE
                        ),
                    },
                    "delete": {
                        "control_id": "str",
                        CHANGE_REASON_ARGUMENT: COST_CONTROL_CHANGE_REASON.capability_text(),
                    },
                },
                examples=[
                    "list(page=0, size=20)",
                    "list(filters={'query': 'monthly'})",
                    _CREATOR_LIST_EXAMPLE,
                    "create(control_data={'name': 'Monthly Guardrail', 'metricType': 'TOTAL_COST', 'hardLimit': 1000, 'windowType': 'MONTHLY', 'action': 'BLOCK'})",
                    "create(control_data={'name': 'Frontier models cap', 'metricType': 'TOTAL_COST', 'hardLimit': 1000, 'windowType': 'MONTHLY', 'action': 'BLOCK', 'filters': [{'dimension': 'MODEL', 'operator': 'IN', 'values': ['gpt-4', 'claude-sonnet-4-5']}]})",
                    "update(control_id='cc_123', control_data={'hardLimit': 2000})",
                    "update(control_id='cc_123', control_data={'hardLimit': 2000, 'changeReason': 'Raised for the Q4 launch'})",
                    "update(control_id='cc_123', control_data={'action': 'WARN_ONLY', 'warnOnlyUntil': '2027-01-15T00:00:00Z'})",
                    "update(control_id='cc_123', control_data={'hardLimit': 2000, 'periodOnly': 'RESTORE_LIMIT'})",
                    "update(control_id='cc_123', control_data={'warnLevels': [50, 80, 90]})",
                    "create(control_data={'name': 'Search tool cap', 'metricType': 'TOOL_COST', 'hardLimit': 50, 'windowType': 'MONTHLY', 'action': 'BLOCK', 'filters': [{'dimension': 'TOOL', 'operator': 'IS', 'value': 'web-search'}]})",
                    "delete(control_id='cc_123')",
                    "delete(control_id='cc_123', change_reason='Replaced by the department budget')",
                ],
                limitations=[
                    "Requires valid API authentication",
                    "action/metricType/windowType are validated server-side, not client-side",
                    "shadowMode evaluates and logs a control without applying its enforcement action",
                    TOOL_METRICS_NOTE,
                    JOB_TYPE_AND_TOOL_FILTERS_NOTE,
                    "groupBy: " + COST_CONTROL_GROUP_BY_NOTE,
                    "warnOnlyUntil: " + WARN_ONLY_UNTIL_NOTE,
                    "periodOnly: " + PERIOD_ONLY_NOTE,
                    "notifyMeasuredPerson: " + NOTIFY_MEASURED_PERSON_NOTE,
                    "warnLevels: " + WARN_LEVELS_NOTE,
                    "copyDepartmentAdmins: " + COPY_DEPARTMENT_ADMINS_NOTE,
                    LIST_ENTRY_EXTRA_FIELDS_NOTE,
                    "A filter row carries either value or values, never both: "
                    + FILTER_IN_OPERATOR_NOTE,
                    FILTER_VALUES_NOTE,
                ],
            ),
            ToolCapability(
                name="Filter Values",
                description=FILTER_VALUES_NOTE,
                parameters={
                    "list_filter_values": {
                        "dimension": "str (optional, PROVIDER - the default and the only one listed)",
                    },
                },
                examples=[
                    "list_filter_values()",
                    "create(control_data={'name': 'Anthropic cap', 'metricType': 'TOTAL_COST', 'hardLimit': 500, 'windowType': 'MONTHLY', 'action': 'BLOCK', 'filters': [{'dimension': 'PROVIDER', 'operator': 'IS', 'value': 'Anthropic'}]})",
                ],
                limitations=[
                    "Read-only; never called implicitly by create or update",
                    FILTER_VALUES_NOT_OFFERED_NOTE,
                ],
            ),
            ToolCapability(
                name="Enforcement Visibility",
                # This description is the single authoritative spelling of the
                # groupBreakdown response shape; the limitations below and the
                # CostControlsManager.get_enforcement_rules docstring point at
                # it instead of restating the entry fields.
                description=(
                    "Read-only view of enforcement events fired and the compiled rule set. "
                    "Rules in that set carry a groupBreakdown array of per-group balances "
                    "(groupValue, displayName, currentValue, usagePercent, breached) when the "
                    "rule is subscriber-grouped, and a null groupBreakdown when it is pooled. "
                    "The compiled payload also carries departmentBudgetBlocks on tenants with "
                    "department budgets: a flat map of subscriber email -> the id of the rule "
                    "currently blocking that person (not a per-department count), which "
                    "get_enforcement_rules summarizes into who is blocked and by which rule. "
                    "That output therefore contains subscriber email addresses. "
                    + DEPARTMENT_ENFORCEMENT_MAPS_NOTE
                    + " To say whether one person or department is blocked and by which rules, "
                    "in the order the Check limits page shows, use check_limits. "
                    + CHECK_LIMITS_NOTE
                    + " To list everyone a budget is blocking right now, across the team or one "
                    "department, use list_blocked_people."
                    + " "
                    + ENFORCEMENT_EVENT_ROW_FIELDS_NOTE
                ),
                parameters={
                    "list_enforcement_events": {
                        "page": "int (optional)",
                        "size": "int (optional)",
                        "since": "str (optional, ISO-8601 lower time bound)",
                        "until": "str (optional, ISO-8601 upper time bound)",
                        "rule_id": "str (optional, filters events to one cost control)",
                        "level": "str (optional, HARD|WARN|ALL tier selector)",
                        "mode": "str (optional, ENFORCED|SHADOW|ALL)",
                        "query": "str (optional, free-text search over the event details)",
                        "group_by": "str (optional, dimension of group_value; sent with it)",
                        "group_value": "str (optional, exact affected person or object)",
                        "transaction_id": "str (optional, the request that tripped the rule)",
                    },
                    "get_enforcement_events_summary": {
                        "same filters as list_enforcement_events": "unpaged; level and mode are not applied to the counts",
                        "subscriber": f"str (optional, one person's events rule by rule; not with department_id, {_SUMMARY_SUBJECT_EXCLUDED_TEXT})",
                        "department_id": f"str|int (optional, one department's events rule by rule; not with subscriber, {_SUMMARY_SUBJECT_EXCLUDED_TEXT})",
                    },
                    "get_enforcement_events_history": {
                        "same filters as list_enforcement_events": "unpaged",
                        "bucket": "str (optional, HOUR|DAY|WEEK bar width)",
                        "zone": "str (optional, IANA region id the bars are cut in)",
                    },
                    "get_enforcement_events_affected": {
                        "same filters as list_enforcement_events": "unpaged and row-capped",
                        "affected_search": "str (optional, substring of the affected person or object)",
                    },
                    "get_enforcement_rules": {
                        "rule_id": "str (optional, narrows the compiled set to one rule)",
                        "include_advisory": (
                            "bool (optional, also return the notify-only per-person budgets "
                            "(alerts), which never block; ignored upstream with rule_id, so "
                            "refused with it)"
                        ),
                        NOTIFY_ONLY_INCLUDE_ARGUMENT: (
                            "bool (optional, also return the budgets that only notify "
                            "(notifyOnly true), which never block and are left out without "
                            "it; honoured with rule_id)"
                        ),
                    },
                    "get_enforcement_rule_roster": {
                        "rule_id": "str (required)",
                        "page": "int (optional)",
                        "size": "int (optional)",
                        "search": "str (optional, over a row's key, label and email)",
                        "band": "str (optional, BLOCKED|WARNED|UNDER|ALL)",
                        "sort": "str (optional, PERCENT|SPEND|NAME|LAST_EVENT)",
                        "dimension": "str (optional guard, SUBSCRIBER|DEPARTMENT)",
                    },
                    CHECK_LIMITS_ACTION: {
                        "subscriber": "str (one of the two: an email or a subscriber id)",
                        "department_id": "str|int (one of the two: a raw numeric department id)",
                    },
                    LIST_BLOCKED_PEOPLE_ACTION: {
                        "department_id": "str|int (optional, that department and its sub-departments)",
                        OFFSET_ARGUMENT: "int (optional, nextOffset of the previous page)",
                        "sort": f"str (optional, {'|'.join(BLOCKED_PEOPLE_SORTS)})",
                        DIRECTION_ARGUMENT: f"str (optional, {'|'.join(BLOCKED_PEOPLE_DIRECTIONS)})",
                    },
                },
                examples=[
                    "list_enforcement_events(page=0, size=20)",
                    "list_enforcement_events(since='2026-01-01T00:00:00Z', rule_id='cc_123')",
                    "list_enforcement_events(since='2026-09-01T00:00:00Z', until='2026-09-23T00:00:00Z', level='ALL', mode='SHADOW')",
                    "list_enforcement_events(group_by='SUBSCRIBER', group_value='alex@example.com')",
                    "list_enforcement_events(transaction_id='txn_abc')",
                    "get_enforcement_events_summary(since='2026-09-01T00:00:00Z', rule_id='cc_123')",
                    "get_enforcement_events_summary(since='2026-09-01T00:00:00Z', subscriber='tomas@acme.com')",
                    "get_enforcement_events_history(since='2026-09-22T00:00:00Z', bucket='HOUR', zone='America/Denver')",
                    "get_enforcement_events_affected(rule_id='cc_123', affected_search='data')",
                    "get_enforcement_rules()",
                    "get_enforcement_rules(rule_id='cc_123')",
                    "get_enforcement_rules(include_advisory=true)",
                    "get_enforcement_rules(include_notify_only=true)",
                    "get_enforcement_rules(include_advisory=true, include_notify_only=true)",
                    "get_enforcement_rule_roster(rule_id='cc_123', band='BLOCKED', sort='PERCENT')",
                    "check_limits(subscriber='tomas@acme.com')",
                    "check_limits(department_id=173)",
                    "list_blocked_people()",
                    "list_blocked_people(department_id=173, sort='used', direction='desc')",
                    "list_blocked_people(offset=25)",
                ],
                limitations=[
                    "Every action here is read-only",
                    ENFORCEMENT_SUBREADS_UNPAGED_NOTE,
                    ENFORCEMENT_GROUP_PAIR_NOTE,
                    ENFORCEMENT_LEVEL_MODE_NOTE,
                    ENFORCEMENT_SUMMARY_SUBJECT_NOTE,
                    ENFORCEMENT_ROSTER_NOTE,
                    CHECK_LIMITS_NOTE,
                    LIST_BLOCKED_PEOPLE_NOTE,
                    "get_enforcement_rules returns the compiled ruleset for the configured team only",
                    "get_enforcement_rules(rule_id=...) answers an id no rule carries with an "
                    "empty rules list rather than a 404, so an empty narrowed read means "
                    "'no compiled rule with this id', never 'this team has no rules'",
                    ENFORCEMENT_ADVISORY_ROWS_NOTE,
                    ENFORCEMENT_NOTIFY_ONLY_ROWS_NOTE,
                    ENFORCEMENT_OWN_NUMBERS_ONLY_NOTE,
                    "get_enforcement_rules output includes subscriber email addresses when "
                    "department budgets are blocking anyone (see this capability's description)",
                    "departmentBudgetBlocks is absent on tenants without department budgets; the "
                    "summary omits the line rather than reporting zero blocked subscribers",
                    "departmentBudgetWarnings is treated the same way - absent means no warn "
                    "summary at all, not zero warned - and its summary counts people per rule "
                    "instead of naming them",
                    "groupBreakdown (see this capability's description) is a response field, never "
                    "an input, and is populated on API reads only",
                ],
            ),
            ToolCapability(
                name="Change History",
                description=(
                    "Read-only view of who changed a budget or alert, when and why. "
                    + CHANGE_ENTRY_FIELDS_NOTE
                    + " "
                    + CHANGE_AUTHOR_NOTE
                ),
                parameters={
                    "list_changes": {
                        "control_id": "str (required)",
                        "page": "int (optional, 0-based)",
                        "size": f"int (optional, 1-{PLATFORM_MAX_PAGE_SIZE}, default 20)",
                    },
                    "get_changes_summary": {"control_id": "str (required)"},
                    "list_control_changes": {
                        "since": "str (required, ISO-8601 with Z or an offset, inclusive)",
                        "until": (
                            "str (required, ISO-8601 with Z or an offset, exclusive, at most "
                            f"{CONTROL_CHANGES_MAX_WINDOW_DAYS} days after since)"
                        ),
                        "subject_type": "str (optional, COST_CONTROL|ALERT|ALL, default ALL)",
                        "subject_id": "str (optional, one budget or alert id; needs subject_type)",
                        "change_type": "str (optional, CREATED|EDITED|DELETED|STARTING_STATE, comma-separated)",
                        "changed_by": "str (optional, a person's email; also matches their API keys)",
                        "api_key_id": "str (optional, changes made through that API key)",
                        "page": "int (optional, 0-based)",
                        "size": f"int (optional, 1-{PLATFORM_MAX_PAGE_SIZE}, default 20)",
                    },
                },
                examples=[
                    "list_changes(control_id='cc_123')",
                    "list_changes(control_id='cc_123', page=1, size=50)",
                    "get_changes_summary(control_id='cc_123')",
                    "list_control_changes(since='2026-10-01T00:00:00Z', until='2026-11-01T00:00:00Z')",
                    "list_control_changes(since='2026-10-01T00:00:00Z', until='2026-11-01T00:00:00Z', "
                    "subject_type='ALERT', changed_by='jane@acme.com')",
                ],
                limitations=[
                    "Every action here is read-only",
                    "get_changes_summary is unpaged: one object, so page and size are ignored",
                    CONTROL_CHANGES_WINDOW_NOTE,
                    LINKED_ALERT_CHANGES_NOTE,
                    COST_CONTROLS_GATE_NOTE,
                    CONTROL_CHANGES_EXPORT_NOTE,
                ],
            ),
            ToolCapability(
                name="Department Scoping",
                description=(
                    "Scope a guardrail per department: control_data.groupBy='DEPARTMENT' "
                    "turns one control into one independent budget per department, and a "
                    "control_data.filters entry with dimension='DEPARTMENT' (optionally "
                    "includeDescendants=true to include nested departments) narrows a control to one "
                    "department's spend. preview_department_group reports the fan-out - "
                    "target_count is the number of DIRECT CHILDREN of the given parent department "
                    "— NOT how many budgets the rule creates: a groupBy=DEPARTMENT rule is "
                    "organization-wide and unscoped by the parent, capping every attributed "
                    "department, so the preview can understate the rule's real fan-out. The "
                    "preview itself creates nothing. "
                    + DEPARTMENT_ID_SOURCE_NOTE
                    + " "
                    + DEPARTMENT_DIMENSION_SCOPE_NOTE
                ),
                parameters={
                    "preview_department_group": {
                        "parent_department_id": "str|int (required, raw numeric department id)",
                    },
                },
                examples=[
                    "preview_department_group(parent_department_id=173)",
                    "create(control_data={'name': 'Per-department monthly cap', 'metricType': 'TOTAL_COST', 'hardLimit': 500, 'windowType': 'MONTHLY', 'action': 'BLOCK', 'groupBy': 'DEPARTMENT'})",
                    "create(control_data={'name': 'Engineering cap', 'metricType': 'TOTAL_COST', 'hardLimit': 500, 'windowType': 'MONTHLY', 'action': 'BLOCK', 'filters': [{'dimension': 'DEPARTMENT', 'operator': 'IS', 'value': '173', 'includeDescendants': True}]})",
                ],
                limitations=[
                    "preview_department_group is read-only and is never called implicitly by "
                    "create or update",
                    DEPARTMENT_BUDGETS_FEATURE_NOTE,
                    DEPARTMENT_PREVIEW_SEMANTICS_NOTE,
                    deprecated_aliases_note(
                        "preview_department_group", "parent_department_id", "DEPARTMENT"
                    ),
                ],
            ),
        ]

    async def handle_action(
        self,
        action: str,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle cost controls management actions."""
        try:
            supported_actions = await self._get_supported_actions()
            refuse_history_arguments_the_action_ignores(action, arguments, supported_actions)
            for subject, also_read_by in (("subscriber", ()), ("department_id", (LIST_BLOCKED_PEOPLE_ACTION,))):
                refuse_arguments_the_action_ignores(
                    action,
                    arguments,
                    (subject,),
                    honoured_by=(CHECK_LIMITS_ACTION, "get_enforcement_events_summary", *also_read_by),
                    known_actions=supported_actions,
                    alternative=SUBJECT_ARGUMENTS_ALTERNATIVE,
                )
            refuse_arguments_the_action_ignores(
                action,
                arguments,
                (OFFSET_ARGUMENT, DIRECTION_ARGUMENT),
                honoured_by=(LIST_BLOCKED_PEOPLE_ACTION,),
                known_actions=supported_actions,
            )
            refuse_arguments_the_action_ignores(
                action,
                arguments,
                (BLOCKED_NOW_OFFSET_ARGUMENT,),
                honoured_by=(CHECK_LIMITS_ACTION,),
                known_actions=supported_actions,
                alternative=CHECK_LIMITS_ALTERNATIVE,
            )
            if action == "get_tool_metadata":
                metadata = await self.get_tool_metadata()
                return [TextContent(type="text", text=json.dumps(metadata.to_dict(), indent=2))]

            if action in ("get_capabilities", "get_examples"):
                capabilities = {
                    "supported_actions": await self._get_supported_actions(),
                    "schema": await self._get_input_schema(),
                    "examples": {
                        "list": {"action": "list", "page": 0, "size": 20},
                        "search": {"action": "list", "filters": {"query": "monthly"}},
                        "by_creator": {"action": "list", "filters": dict(CREATOR_FILTER_EXAMPLE)},
                        "get": {"action": "get", "control_id": "cc_123"},
                        "create": {
                            "action": "create",
                            "control_data": {
                                "name": "Monthly Guardrail",
                                "metricType": "TOTAL_COST",
                                "hardLimit": 1000,
                                "windowType": "MONTHLY",
                                "action": "BLOCK",
                                "shadowMode": False,
                                "enabled": True,
                            },
                        },
                        "update": {
                            "action": "update",
                            "control_id": "cc_123",
                            "control_data": {"hardLimit": 2000},
                        },
                        "warn_only_until_a_date": {
                            "action": "update",
                            "control_id": "cc_123",
                            "control_data": {
                                "action": "WARN_ONLY",
                                "warnOnlyUntil": "2027-01-15T00:00:00Z",
                            },
                        },
                        "raise_for_the_current_period": {
                            "action": "update",
                            "control_id": "cc_123",
                            "control_data": {"hardLimit": 2000, "periodOnly": "RESTORE_LIMIT"},
                        },
                        "warning_levels": {
                            "action": "update",
                            "control_id": "cc_123",
                            "control_data": {"warnLevels": [50, 80, 90]},
                        },
                        "tool_cost_guardrail": {
                            "action": "create",
                            "control_data": {
                                "name": "Search tool cap",
                                "metricType": "TOOL_COST",
                                "hardLimit": 50,
                                "windowType": "MONTHLY",
                                "action": "BLOCK",
                                "filters": [
                                    {"dimension": "TOOL", "operator": "IS", "value": "web-search"}
                                ],
                            },
                        },
                        "delete": {"action": "delete", "control_id": "cc_123"},
                        "delete_with_reason": {
                            "action": "delete",
                            "control_id": "cc_123",
                            CHANGE_REASON_ARGUMENT: "Replaced by the department budget",
                        },
                        "list_enforcement_events": {
                            "action": "list_enforcement_events",
                            "since": "2026-01-01T00:00:00Z",
                            "rule_id": "cc_123",
                        },
                        "narrow_enforcement_events": {
                            "action": "list_enforcement_events",
                            "since": "2026-09-01T00:00:00Z",
                            "until": "2026-09-23T00:00:00Z",
                            "level": "ALL",
                            "mode": "SHADOW",
                        },
                        "one_persons_enforcement_events": {
                            "action": "list_enforcement_events",
                            "group_by": "SUBSCRIBER",
                            "group_value": "alex@example.com",
                        },
                        "get_enforcement_events_summary": {
                            "action": "get_enforcement_events_summary",
                            "since": "2026-09-01T00:00:00Z",
                            "rule_id": "cc_123",
                        },
                        "one_persons_enforcement_counts": {
                            "action": "get_enforcement_events_summary",
                            "since": "2026-09-01T00:00:00Z",
                            "subscriber": "tomas@acme.com",
                        },
                        "get_enforcement_events_history": {
                            "action": "get_enforcement_events_history",
                            "since": "2026-09-22T00:00:00Z",
                            "bucket": "HOUR",
                            "zone": "America/Denver",
                        },
                        "get_enforcement_events_affected": {
                            "action": "get_enforcement_events_affected",
                            "rule_id": "cc_123",
                            "affected_search": "data",
                        },
                        "get_enforcement_rules": {"action": "get_enforcement_rules"},
                        "get_one_compiled_rule": {
                            "action": "get_enforcement_rules",
                            "rule_id": "cc_123",
                        },
                        "get_enforcement_rules_with_advisory_alerts": {
                            "action": "get_enforcement_rules",
                            "include_advisory": True,
                        },
                        "get_enforcement_rules_with_budgets_that_only_notify": {
                            "action": "get_enforcement_rules",
                            NOTIFY_ONLY_INCLUDE_ARGUMENT: True,
                        },
                        "get_enforcement_rule_roster": {
                            "action": "get_enforcement_rule_roster",
                            "rule_id": "cc_123",
                            "band": "BLOCKED",
                            "sort": "PERCENT",
                        },
                        "check_limits_for_a_person": {
                            "action": CHECK_LIMITS_ACTION,
                            "subscriber": "tomas@acme.com",
                        },
                        "check_limits_for_a_department": {
                            "action": CHECK_LIMITS_ACTION,
                            "department_id": 173,
                        },
                        "list_everyone_blocked_now": {"action": LIST_BLOCKED_PEOPLE_ACTION},
                        "list_blocked_people_in_a_department_by_spend": {
                            "action": LIST_BLOCKED_PEOPLE_ACTION,
                            "department_id": 173,
                            "sort": "used",
                            DIRECTION_ARGUMENT: "desc",
                        },
                        "list_changes": {"action": "list_changes", "control_id": "cc_123"},
                        "get_changes_summary": {
                            "action": "get_changes_summary",
                            "control_id": "cc_123",
                        },
                        "list_control_changes": {
                            "action": "list_control_changes",
                            "since": "2026-10-01T00:00:00Z",
                            "until": "2026-11-01T00:00:00Z",
                        },
                        "one_persons_alert_changes": {
                            "action": "list_control_changes",
                            "since": "2026-10-01T00:00:00Z",
                            "until": "2026-11-01T00:00:00Z",
                            "subject_type": "ALERT",
                            "changed_by": "jane@acme.com",
                        },
                        "create_per_department_guardrail": {
                            "action": "create",
                            "control_data": {
                                "name": "Per-department monthly cap",
                                "metricType": "TOTAL_COST",
                                "hardLimit": 500,
                                "windowType": "MONTHLY",
                                "action": "BLOCK",
                                "groupBy": "DEPARTMENT",
                            },
                        },
                        "filter_one_department": {
                            "action": "create",
                            "control_data": {
                                "name": "Engineering cap",
                                "metricType": "TOTAL_COST",
                                "hardLimit": 500,
                                "windowType": "MONTHLY",
                                "action": "BLOCK",
                                "filters": [
                                    {
                                        "dimension": "DEPARTMENT",
                                        "operator": "IS",
                                        "value": "173",
                                        "includeDescendants": True,
                                    }
                                ],
                            },
                        },
                        "filter_several_values_in_one_row": {
                            "action": "create",
                            "control_data": {
                                "name": "Frontier models cap",
                                "metricType": "TOTAL_COST",
                                "hardLimit": 1000,
                                "windowType": "MONTHLY",
                                "action": "BLOCK",
                                "filters": [
                                    {
                                        "dimension": "MODEL",
                                        "operator": "IN",
                                        "values": ["gpt-4", "claude-sonnet-4-5"],
                                    }
                                ],
                            },
                        },
                        "preview_department_group": {
                            "action": "preview_department_group",
                            "parent_department_id": 173,
                        },
                        "list_filter_values": {"action": "list_filter_values"},
                        "filter_one_provider": {
                            "action": "create",
                            "control_data": {
                                "name": "Anthropic cap",
                                "metricType": "TOTAL_COST",
                                "hardLimit": 500,
                                "windowType": "MONTHLY",
                                "action": "BLOCK",
                                "filters": [
                                    {"dimension": "PROVIDER", "operator": "IS", "value": "Anthropic"}
                                ],
                            },
                        },
                    },
                    "filter_notes": [FILTER_IN_OPERATOR_NOTE, FILTER_VALUES_NOTE],
                    "list_notes": [LIST_ENTRY_EXTRA_FIELDS_NOTE],
                    "enforcement_notes": [
                        ENFORCEMENT_EVENT_ROW_FIELDS_NOTE,
                        ENFORCEMENT_GROUP_PAIR_NOTE,
                        ENFORCEMENT_LEVEL_MODE_NOTE,
                        ENFORCEMENT_SUBREADS_UNPAGED_NOTE,
                        ENFORCEMENT_SUMMARY_SUBJECT_NOTE,
                        ENFORCEMENT_ROSTER_NOTE,
                        CHECK_LIMITS_NOTE,
                        LIST_BLOCKED_PEOPLE_NOTE,
                    ],
                    "change_history_notes": list(CHANGE_HISTORY_NOTES),
                    "department_notes": [
                        DEPARTMENT_ID_SOURCE_NOTE,
                        DEPARTMENT_DIMENSION_SCOPE_NOTE,
                        DEPARTMENT_BUDGETS_FEATURE_NOTE,
                        DEPARTMENT_PREVIEW_SEMANTICS_NOTE,
                        DEPARTMENT_ENFORCEMENT_MAPS_NOTE,
                        deprecated_aliases_note(
                            "preview_department_group", "parent_department_id", "DEPARTMENT"
                        ),
                    ],
                }
                if action == "get_examples":
                    return [
                        TextContent(
                            type="text",
                            text=f"Cost Controls Management Examples:\n{json.dumps({'action': 'get_examples', **{key: capabilities[key] for key in EXAMPLES_PAYLOAD_KEYS}}, indent=2)}",
                        )
                    ]
                return [
                    TextContent(
                        type="text",
                        text=f"Cost Controls Management Capabilities:\n{json.dumps(capabilities, indent=2)}",
                    )
                ]

            client = await self.get_client(ctx=ctx)
            manager = CostControlsManager(client)

            if action == "list":
                result = await manager.list_cost_controls(arguments)
                return [TextContent(type="text", text=self._list_text(result))]

            elif action == "get":
                result = await manager.get_cost_control(arguments)
                return [TextContent(type="text", text=json.dumps(result, indent=2))]

            elif action == "create":
                result = await manager.create_cost_control(arguments)
                return [TextContent(type="text", text=_written_control_text("Cost control created", result))]

            elif action == "update":
                result = await manager.update_cost_control(arguments)
                return [TextContent(type="text", text=_written_control_text("Cost control updated", result))]

            elif action == "delete":
                result = await manager.delete_cost_control(arguments)
                deleted_control_id = arguments.get("control_id", "")
                return [TextContent(type="text", text=f"Cost control {deleted_control_id} deleted:\n{json.dumps(result, indent=2)}")]

            elif action == "list_enforcement_events":
                result = await manager.list_enforcement_events(arguments)
                return [
                    TextContent(
                        type="text",
                        text=format_page_count_heading(
                            "enforcement events",
                            result["total_found"],
                            result["pagination"],
                            result["page"],
                        )
                        + "\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            elif action == "get_enforcement_events_summary":
                result = await manager.get_enforcement_events_summary(arguments)
                header = "\n".join(
                    [
                        *_unapplied_summary_subject_notes(arguments, result),
                        self._summarize_enforcement_counts(result),
                    ]
                )
                return [TextContent(type="text", text=f"{header}\n\n{json.dumps(result, indent=2)}")]

            elif action == "get_enforcement_events_history":
                result = await manager.get_enforcement_events_history(arguments)
                buckets = result.get("buckets") if isinstance(result, dict) else None
                bucket_count = len(buckets) if isinstance(buckets, list) else 0
                zone = result.get("zone") if isinstance(result, dict) else None
                return [
                    TextContent(
                        type="text",
                        text=(
                            f"Enforcement event history: {bucket_count} non-empty bucket(s) "
                            f"cut in {zone}. A bucket with no events is absent, not zero:\n\n"
                            + json.dumps(result, indent=2)
                        ),
                    )
                ]

            elif action == "get_enforcement_events_affected":
                result = await manager.get_enforcement_events_affected(arguments)
                header = self._affected_header(result, arguments)
                return [TextContent(type="text", text=header + "\n\n" + json.dumps(result, indent=2))]

            elif action == "get_enforcement_rule_roster":
                result = await manager.get_enforcement_rule_roster(arguments)
                if not result:
                    return [
                        TextContent(
                            type="text",
                            text=(
                                f"No compiled roster is available for rule {arguments.get('rule_id')} "
                                "yet; the reading is produced by the next compile."
                            ),
                        )
                    ]
                header = self._roster_header(result)
                return [TextContent(type="text", text=header + "\n\n" + json.dumps(result, indent=2))]

            elif action == "get_enforcement_rules":
                result = await manager.get_enforcement_rules(arguments)
                rules = result.get("rules", []) if isinstance(result, dict) else []
                requested_rule_id = _narrowing_rule_id(arguments)
                if requested_rule_id and not rules:
                    # Upstream answers an unknown ruleId with 200 and an empty
                    # list; rendering that as "0 rules" would read as a team
                    # with no cost controls at all.
                    return [
                        TextContent(
                            type="text",
                            text=(
                                f"No compiled rule with id {requested_rule_id} on this team. "
                                "The team may still have other rules - call "
                                "get_enforcement_rules() without a rule_id to list them.\n\n"
                                + json.dumps(result, indent=2)
                            ),
                        )
                    ]
                scope = f" for rule {requested_rule_id}" if requested_rule_id else ""
                compiled_at = result.get("compiledAt") if isinstance(result, dict) else None
                header = (
                    f"Compiled enforcement rules{scope} ({_count_compiled_rows(result, rules)}, "
                    f"compiledAt={header_text(compiled_at)}):"
                )
                # Extra lines, never a blank one: callers (and tests) split the
                # first blank line to recover the JSON payload.
                blocks_summary = _summarize_department_blocks(result)
                if blocks_summary:
                    header = f"{header}\n{blocks_summary}"
                # Blocks first, then warnings: the two maps are disjoint
                # upstream, and what is already enforced outranks what is
                # merely approaching.
                warnings_summary = _summarize_department_warnings(result)
                if warnings_summary:
                    header = f"{header}\n{warnings_summary}"
                notify_only_summary = _summarize_notify_only_rows(
                    result,
                    requested=_include_notify_only_requested(arguments),
                    narrowed=bool(requested_rule_id),
                )
                if notify_only_summary:
                    header = f"{header}\n{notify_only_summary}"
                advisory_summary = _summarize_advisory_rows(
                    result, requested=_include_advisory_requested(arguments)
                )
                if advisory_summary:
                    header = f"{header}\n{advisory_summary}"
                return [
                    TextContent(
                        type="text",
                        text=header + "\n\n" + json.dumps(result, indent=2),
                    )
                ]

            elif action == CHECK_LIMITS_ACTION:
                result = await manager.check_limits(arguments)
                header = _check_limits_header(result, arguments)
                return [TextContent(type="text", text=header + "\n\n" + json.dumps(result, indent=2))]

            elif action == LIST_BLOCKED_PEOPLE_ACTION:
                request = _blocked_people_request(arguments)
                result = await manager.list_blocked_people(request)
                header = blocked_people_header(result, request)
                return [TextContent(type="text", text=header + "\n\n" + json.dumps(result, indent=2))]

            elif action == "list_changes":
                return [TextContent(type="text", text=await manager.list_changes(arguments))]

            elif action == "get_changes_summary":
                return [TextContent(type="text", text=await manager.get_changes_summary(arguments))]

            elif action == "list_control_changes":
                return [
                    TextContent(type="text", text=await manager.list_control_changes(arguments))
                ]

            elif action == "preview_department_group":
                result = await manager.preview_department_group(arguments)
                if "warning" in result:
                    # The manager could not extract a preview from the response;
                    # a summary sentence with target_count=None would present the
                    # failure as an answer.
                    return [
                        TextContent(
                            type="text",
                            text=(
                                f"WARNING: {result['warning']}\n\n"
                                + json.dumps(result, indent=2)
                            ),
                        )
                    ]
                target_count = result.get("target_count")
                return [
                    TextContent(
                        type="text",
                        text=(
                            f"Department {result.get('parent_department_id')} has "
                            f"{target_count} direct child department(s) (targets below). "
                            "Note: a groupBy=DEPARTMENT rule is organization-wide — it "
                            "caps every attributed department, not only these:\n\n"
                            + json.dumps(result, indent=2)
                        ),
                    )
                ]

            elif action == "list_filter_values":
                result = await manager.list_filter_values(arguments)
                return [TextContent(type="text", text=self._filter_values_text(result))]

            else:
                # BACK-2937: raise so the envelope carries the error flag.
                raise_unknown_action_error(action)

        except ToolError as e:
            logger.error(f"Tool error in manage_cost_controls: {e}")
            raise e
        except ReveniumAPIError as e:
            logger.error(f"Revenium API error in manage_cost_controls: {e}")
            raise e
        except Exception as e:
            logger.error(f"Unexpected error in manage_cost_controls action '{action}': {e}")
            raise e

    @staticmethod
    def _summarize_enforcement_counts(result: Any) -> str:
        """Render the summary counts as a sentence, stating what they ignore.

        A reader who has just filtered by tier or mode would otherwise read
        these counts as the filtered ones; upstream deliberately leaves them
        unfiltered by both, so the header has to say so.
        """
        if not isinstance(result, dict):
            return (
                "The enforcement-events summary answered with an unexpected shape "
                "(expected an object of counts):"
            )
        counts = CostControlsManagement._present_count_clauses(result)
        return (
            f"Enforcement events {result.get('resolvedSince')} to {result.get('resolvedUntil')}: "
            f"{', '.join(counts) if counts else 'the response carried no counts'}. "
            + "".join(f"{caveat} " for caveat in CostControlsManagement._subject_count_caveats(result))
            + "These counts ignore level and mode by design, so a tier or mode filter "
            "does not move them:"
        )

    @staticmethod
    def _subject_count_caveats(result: Dict[str, Any]) -> List[str]:
        """What limits a person's or a department's counts; the platform sends neither field otherwise."""
        caveats = []
        if result.get("atLeast") is True:
            caveats.append(
                "At least: a rule had more events than the platform counts in one read, "
                "so these counts are lower bounds."
            )
        if result.get("perPersonScope") == "NOT_COMPUTED":
            caveats.append(
                "The department is too large for its members' events to be counted, so only "
                "the department's own rules are counted."
            )
        return caveats

    @staticmethod
    def _present_count_clauses(result: Dict[str, Any]) -> List[str]:
        """Phrase only the counts the response carries; the contract requires none."""

        def phrase(field: str, label: str) -> List[str]:
            value = result.get(field)
            return [] if value is None else [f"{value} {label}"]

        shadow = phrase("wouldBlock", "would have been blocked") + phrase(
            "wouldWarn", "would have been warned"
        )
        shadow_clause = [f"{' and '.join(shadow)} in shadow mode"] if shadow else []
        return (
            phrase("blocked", "blocked")
            + phrase("warned", "warned")
            + shadow_clause
            + phrase("distinctAffected", "distinct people or objects affected")
        )

    @staticmethod
    def _affected_header(result: Any, arguments: Dict[str, Any]) -> str:
        """Say which scope ``rows`` and ``total`` each describe.

        Upstream applies level and mode to the rows but not to ``total``, so
        the two only read as one result set when neither selector is active.
        """
        payload = result if isinstance(result, dict) else {}
        rows = payload.get("rows")
        shown = len(rows) if isinstance(rows, list) else 0
        total = payload.get("total")
        cap_note = (
            "The rows are capped upstream, so narrow with affected_search rather "
            "than paging:"
        )
        active_selectors = [
            f"{name}={arguments[name]}" for name in ("level", "mode") if arguments.get(name)
        ]
        if not active_selectors:
            return f"{shown} affected person/object row(s) shown of {total} matching. {cap_note}"
        return (
            f"{shown} affected person/object row(s) shown (filtered by "
            f"{', '.join(active_selectors)}); total matching before the level/mode "
            f"filter: {total}. {cap_note}"
        )

    @staticmethod
    def _filter_values_text(result: Any) -> str:
        """Render the accepted values as one line each, then the payload."""
        payload = result if isinstance(result, dict) else {}
        values = payload.get("values")
        if not isinstance(values, list):
            return (
                "WARNING: The filter-values endpoint answered with an unexpected shape "
                "(expected an object with a values list).\n\n" + json.dumps(result, indent=2)
            )
        lines = [
            f"- {entry.get('value')}: covers {', '.join(map(str, entry.get('covers') or []))}"
            if isinstance(entry, dict)
            else f"- {entry}"
            for entry in values
        ]
        return (
            f"{len(values)} accepted {payload.get('dimension')} filter value(s). {FILTER_VALUES_NOTE}\n"
            + "\n".join(lines)
            + "\n\n"
            + json.dumps(result, indent=2)
        )

    @staticmethod
    def _roster_header(result: Any) -> str:
        payload = result if isinstance(result, dict) else {}
        rows = payload.get("rows")
        shown = len(rows) if isinstance(rows, list) else 0
        not_checked = payload.get("notCheckedCount")
        not_checked_text = (
            f", {not_checked} not checked against the cap (checked false, band UNDER)"
            if isinstance(not_checked, int) and not isinstance(not_checked, bool)
            else ""
        )
        counted_over = (
            "over the people and departments you may see,"
            if running_login() is ScopedLogin.DEPARTMENT_ADMIN
            else "whole roster"
        )
        return (
            f"Roster for rule {payload.get('ruleId')} ({payload.get('dimension')}): "
            f"{shown} row(s) of {payload.get('total')} matching; {counted_over} "
            f"{payload.get('blockedCount')} blocked, {payload.get('warnedCount')} warned, "
            f"{payload.get('underCount')} under{not_checked_text}. "
            "This listing names people or departments:"
        )

    @classmethod
    def _list_text(cls, result: Dict[str, Any]) -> str:
        heading = format_page_count_heading(
            "cost controls", len(result["cost_controls"]), result["pagination"], result["page"]
        )
        note = result.get("note")
        if note:
            heading = f"{heading}\n{note}"
        return f"{heading}\n\n{json.dumps(cls._compact_list(result), indent=2)}"

    @staticmethod
    def _compact_list(result: Dict[str, Any]) -> Dict[str, Any]:
        """Render list entries compactly to bound the payload size.

        Keeps only the identifying and guardrail-shape fields per entry
        (id, name, metricType, thresholds, action, enabled/shadowMode) so a
        large page of controls does not dump every response-view field, plus a
        pending period-end return, ownNumbersOnly and warnLevels on the entries that have them.
        """
        compact_entries = []
        for entry in result.get("cost_controls", []):
            if not isinstance(entry, dict):
                compact_entries.append(entry)
                continue
            compact_entries.append(
                {
                    "id": entry.get("id"),
                    "name": entry.get("name"),
                    "metricType": entry.get("metricType"),
                    "warnThreshold": entry.get("warnThreshold"),
                    "hardLimit": entry.get("hardLimit"),
                    "windowType": entry.get("windowType"),
                    "action": entry.get("action"),
                    "enabled": entry.get("enabled"),
                    "shadowMode": entry.get("shadowMode"),
                    **_pending_return(entry),
                    **_own_numbers_only(entry),
                    **_warn_levels(entry),
                }
            )
        return {
            "action": result.get("action"),
            "cost_controls": compact_entries,
            "pagination": result.get("pagination"),
            "total_found": result.get("total_found"),
            "total_records": result.get("total_records"),
            "page": result.get("page"),
        }
