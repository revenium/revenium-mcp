"""Coverage answers from the frozen check limits contract, shared by the check_limits tests.

Each answer is one the platform can produce: the two contract examples (section 12, a
person; section 13, a department) and variants built from them. ``test_openapi_contract``
validates every one against the generated ``EnforcementCoverageResource``, so none is a
shape the platform does not serve.
"""

import copy
from typing import Any, Dict

PERSON_BLOCKED_BY_TWO_RULES: Dict[str, Any] = {   'subject': {   'query': 'tomas@acme.com',
                   'person': {   'identity': 'DIRECTORY_PERSON',
                                 'email': 'tomas@acme.com',
                                 'subscriberIds': [],
                                 'displayName': 'Tomas Lindqvist',
                                 'department': {   'id': 173,
                                                   'name': 'Mobile',
                                                   'path': [   {'id': 12, 'name': 'Engineering'},
                                                               {'id': 173, 'name': 'Mobile'}],
                                                   'memberSince': '2026-09-01T00:00:00Z'},
                                 'aliases': [{'email': 't.lindqvist@acme.com'}]},
                   'notes': ['NO_SUBSCRIBER_FAILS_OPEN']},
    'verdict': {   'state': 'BLOCKED',
                   'blockingRules': [   {   'ruleId': 'mN3xpQz',
                                            'ruleName': 'Mobile monthly cap',
                                            'ruleType': 'DEPARTMENT',
                                            'percentUsed': 1.042,
                                            'limit': 5000.0,
                                            'balance': 5210.0,
                                            'windowEnd': '2026-12-01T00:00:00Z',
                                            'asOf': '2026-11-12T07:41:20Z'},
                                        {   'ruleId': 'kP7wRta',
                                            'ruleName': 'Tomas personal limit',
                                            'ruleType': 'PER_PERSON',
                                            'percentUsed': 1.0333333333,
                                            'limit': 600.0,
                                            'balance': 620.0,
                                            'windowEnd': '2026-12-01T00:00:00Z',
                                            'asOf': '2026-11-12T07:41:23Z'}],
                   'asOf': '2026-11-12T07:41:20Z',
                   'ruleEditedAfterReadingAt': None,
                   'nothingCanBlockReasons': [],
                   'unreadRuleCount': 0,
                   'nearest': None},
    'stack': [   {   'ruleId': 'mN3xpQz',
                     'kind': 'CAP',
                     'name': 'Mobile monthly cap',
                     'section': 'BLOCKING_NOW',
                     'status': 'BLOCKED',
                     'locked': False,
                     'whyApplies': {   'reason': 'IN_DEPARTMENT',
                                       'departmentId': 173,
                                       'departmentName': 'Mobile',
                                       'includeDescendants': True},
                     'callCondition': {'scope': 'ALL_CALLS', 'filters': []},
                     'enforcedBy': 'SDK',
                     'measures': 'POOLED',
                     'metricType': 'TOTAL_COST',
                     'limit': 5000.0,
                     'warnLimit': 4000.0,
                     'balance': 5210.0,
                     'percentUsed': 1.042,
                     'periodType': 'MONTHLY',
                     'windowStart': '2026-11-01T00:00:00Z',
                     'windowEnd': '2026-12-01T00:00:00Z',
                     'asOf': '2026-11-12T07:41:20Z',
                     'action': 'BLOCK',
                     'denyMessage': 'Blocked by {ruleName}: {spent} of {limit} used this {window}.',
                     'mayChange': True,
                     'setAboveViewer': False,
                     'affected': {'scope': 'DEPARTMENT', 'count': 84, 'departmentName': 'Mobile'},
                     'clearOptions': [   {'option': 'PERSONAL_LIMIT', 'allowed': True},
                                         {'option': 'RAISE_LIMIT', 'allowed': True},
                                         {'option': 'WAIT', 'allowed': True},
                                         {'option': 'SWITCH_TO_REHEARSAL', 'allowed': True},
                                         {'option': 'TURN_OFF', 'allowed': True}]},
                 {   'ruleId': 'kP7wRta',
                     'kind': 'CAP',
                     'name': 'Tomas personal limit',
                     'section': 'BLOCKING_NOW',
                     'status': 'BLOCKED',
                     'locked': False,
                     'whyApplies': {'reason': 'NAMED_ON_RULE'},
                     'callCondition': {'scope': 'ALL_CALLS', 'filters': []},
                     'enforcedBy': 'SDK',
                     'measures': 'PER_PERSON',
                     'metricType': 'TOTAL_COST',
                     'limit': 600.0,
                     'warnLimit': None,
                     'balance': 620.0,
                     'percentUsed': 1.0333333333,
                     'periodType': 'MONTHLY',
                     'windowStart': '2026-11-01T00:00:00Z',
                     'windowEnd': '2026-12-01T00:00:00Z',
                     'asOf': '2026-11-12T07:41:23Z',
                     'action': 'BLOCK',
                     'denyMessage': None,
                     'mayChange': True,
                     'setAboveViewer': False,
                     'affected': {'scope': 'PEOPLE', 'count': 1},
                     'clearOptions': [   {'option': 'RAISE_LIMIT', 'allowed': True},
                                         {'option': 'WAIT', 'allowed': True},
                                         {'option': 'SWITCH_TO_REHEARSAL', 'allowed': True},
                                         {'option': 'TURN_OFF', 'allowed': True}]},
                 {   'ruleId': 'tV4bLqe',
                     'kind': 'CAP',
                     'name': 'Opus guard',
                     'section': 'ENFORCED_UNDER_LIMIT',
                     'status': 'UNDER',
                     'locked': False,
                     'whyApplies': {'reason': 'CALL_FILTER_ONLY'},
                     'callCondition': {   'scope': 'SOME_CALLS',
                                          'filters': [   {   'dimension': 'MODEL',
                                                             'operator': 'CONTAINS',
                                                             'value': 'opus',
                                                             'values': []}]},
                     'enforcedBy': 'SDK',
                     'measures': 'POOLED',
                     'metricType': 'TOTAL_COST',
                     'limit': 2000.0,
                     'warnLimit': None,
                     'balance': 1220.0,
                     'percentUsed': 0.61,
                     'periodType': 'MONTHLY',
                     'windowStart': '2026-11-01T00:00:00Z',
                     'windowEnd': '2026-12-01T00:00:00Z',
                     'asOf': '2026-11-12T07:41:20Z',
                     'projectedExhaustionAt': '2026-11-19T10:12:00Z',
                     'action': 'BLOCK',
                     'denyMessage': None,
                     'mayChange': True,
                     'setAboveViewer': False,
                     'affected': {'scope': 'EVERYONE', 'count': None},
                     'clearOptions': []},
                 {   'ruleId': 'aZ9cDyu',
                     'kind': 'ALERT',
                     'name': 'Mobile 80% heads-up',
                     'section': 'ALERTS',
                     'status': 'FIRING',
                     'locked': False,
                     'whyApplies': {   'reason': 'IN_DEPARTMENT',
                                       'departmentId': 173,
                                       'departmentName': 'Mobile',
                                       'includeDescendants': True},
                     'callCondition': {'scope': 'ALL_CALLS', 'filters': []},
                     'enforcedBy': 'NONE',
                     'measures': 'POOLED',
                     'metricType': 'TOTAL_COST',
                     'limit': 4000.0,
                     'warnLimit': None,
                     'periodType': 'MONTHLY',
                     'windowStart': '2026-11-01T00:00:00Z',
                     'windowEnd': '2026-12-01T00:00:00Z',
                     'asOf': None,
                     'action': 'NOTIFY',
                     'denyMessage': None,
                     'mayChange': True,
                     'setAboveViewer': False,
                     'affected': {'scope': 'DEPARTMENT', 'count': 84, 'departmentName': 'Mobile'},
                     'clearOptions': []}],
    'foldedCounts': {'teamWideAlerts': 4, 'switchedOff': 0},
    'recentEvents': {   'rules': [   {   'ruleId': 'mN3xpQz',
                                         'since': '2026-11-01T00:00:00Z',
                                         'blocked': 9,
                                         'wouldBlock': 0,
                                         'warned': 2,
                                         'wouldWarn': 0,
                                         'lastBlockedAt': '2026-11-12T07:12:04Z',
                                         'atLeast': False},
                                     {   'ruleId': 'kP7wRta',
                                         'since': '2026-11-01T00:00:00Z',
                                         'blocked': 5,
                                         'wouldBlock': 0,
                                         'warned': 0,
                                         'wouldWarn': 0,
                                         'lastBlockedAt': '2026-11-12T07:10:40Z',
                                         'atLeast': False},
                                     {   'ruleId': 'tV4bLqe',
                                         'since': '2026-11-01T00:00:00Z',
                                         'blocked': 0,
                                         'wouldBlock': 0,
                                         'warned': 0,
                                         'wouldWarn': 0,
                                         'lastBlockedAt': None,
                                         'atLeast': False}],
                        'totals': {   'blocked': 14,
                                      'wouldBlock': 0,
                                      'warned': 2,
                                      'wouldWarn': 0,
                                      'since': '2026-11-01T00:00:00Z',
                                      'lastBlockedAt': '2026-11-12T07:12:04Z',
                                      'atLeast': False}},
    'whoCanHelp': {   'departmentAdmins': [   {   'name': 'Marisol Vega',
                                                  'departmentId': 173,
                                                  'departmentName': 'Mobile'}],
                      'accountAdministrators': [   {'name': 'Priya Natarajan'},
                                                   {'name': 'Sam Okafor'}]}}

DEPARTMENT_WITH_BLOCKED_MEMBERS: Dict[str, Any] = {   'subject': {   'query': '173',
                   'department': {   'id': 173,
                                     'name': 'Mobile',
                                     'path': [   {'id': 12, 'name': 'Engineering'},
                                                 {'id': 173, 'name': 'Mobile'}],
                                     'memberCount': 84},
                   'notes': ['NO_SUBSCRIBER_FAILS_OPEN']},
    'verdict': {   'state': 'BLOCKED',
                   'blockingRules': [   {   'ruleId': 'mN3xpQz',
                                            'ruleName': 'Mobile monthly cap',
                                            'ruleType': 'DEPARTMENT',
                                            'percentUsed': 1.042,
                                            'limit': 5000.0,
                                            'balance': 5210.0,
                                            'windowEnd': '2026-12-01T00:00:00Z',
                                            'asOf': '2026-11-12T07:41:20Z'}],
                   'asOf': '2026-11-12T07:41:20Z',
                   'ruleEditedAfterReadingAt': '2026-11-12T07:41:48Z',
                   'nothingCanBlockReasons': [],
                   'unreadRuleCount': 0,
                   'nearest': {   'ruleId': 'hG2nMvc',
                                  'percentUsed': 0.78,
                                  'projectedExhaustionAt': '2026-11-16T03:30:00Z'}},
    'stack': [   {   'ruleId': 'mN3xpQz',
                     'kind': 'CAP',
                     'name': 'Mobile monthly cap',
                     'section': 'BLOCKING_NOW',
                     'status': 'BLOCKED',
                     'locked': False,
                     'whyApplies': {   'reason': 'IN_DEPARTMENT',
                                       'departmentId': 173,
                                       'departmentName': 'Mobile',
                                       'includeDescendants': True},
                     'callCondition': {'scope': 'ALL_CALLS', 'filters': []},
                     'enforcedBy': 'SDK',
                     'measures': 'POOLED',
                     'metricType': 'TOTAL_COST',
                     'limit': 5000.0,
                     'warnLimit': 4000.0,
                     'balance': 5210.0,
                     'percentUsed': 1.042,
                     'periodType': 'MONTHLY',
                     'windowStart': '2026-11-01T00:00:00Z',
                     'windowEnd': '2026-12-01T00:00:00Z',
                     'asOf': '2026-11-12T07:41:20Z',
                     'action': 'BLOCK',
                     'denyMessage': None,
                     'mayChange': False,
                     'setAboveViewer': False,
                     'affected': {'scope': 'DEPARTMENT', 'count': 84, 'departmentName': 'Mobile'},
                     'clearOptions': [   {'option': 'PERSONAL_LIMIT', 'allowed': False},
                                         {'option': 'RAISE_LIMIT', 'allowed': False},
                                         {'option': 'WAIT', 'allowed': True},
                                         {'option': 'SWITCH_TO_REHEARSAL', 'allowed': False},
                                         {'option': 'TURN_OFF', 'allowed': False}]},
                 {   'ruleId': 'hG2nMvc',
                     'kind': 'CAP',
                     'name': 'AI spend ceiling',
                     'section': 'ENFORCED_UNDER_LIMIT',
                     'status': 'UNDER',
                     'locked': False,
                     'whyApplies': {'reason': 'EVERYONE_ON_TEAM'},
                     'callCondition': {'scope': 'ALL_CALLS', 'filters': []},
                     'enforcedBy': 'SDK',
                     'measures': 'POOLED',
                     'metricType': 'TOTAL_COST',
                     'limit': 40000.0,
                     'warnLimit': None,
                     'balance': 31200.0,
                     'percentUsed': 0.78,
                     'periodType': 'MONTHLY',
                     'windowStart': '2026-11-01T00:00:00Z',
                     'windowEnd': '2026-12-01T00:00:00Z',
                     'asOf': '2026-11-12T07:41:20Z',
                     'projectedExhaustionAt': '2026-11-16T03:30:00Z',
                     'action': 'BLOCK',
                     'denyMessage': None,
                     'mayChange': False,
                     'setAboveViewer': True,
                     'affected': {'scope': 'EVERYONE', 'count': None},
                     'clearOptions': []},
                 {   'ruleId': 'qW8eJxs',
                     'kind': 'CAP',
                     'name': 'Per-developer daily limit',
                     'section': 'ENFORCED_UNDER_LIMIT',
                     'status': 'PER_PERSON',
                     'locked': False,
                     'whyApplies': {'reason': 'EVERYONE_ON_TEAM'},
                     'callCondition': {'scope': 'ALL_CALLS', 'filters': []},
                     'enforcedBy': 'SDK',
                     'measures': 'PER_PERSON',
                     'metricType': 'TOTAL_COST',
                     'limit': 50.0,
                     'warnLimit': None,
                     'periodType': 'DAILY',
                     'windowStart': '2026-11-12T00:00:00Z',
                     'windowEnd': '2026-11-13T00:00:00Z',
                     'asOf': '2026-11-12T07:41:20Z',
                     'action': 'BLOCK',
                     'denyMessage': None,
                     'mayChange': False,
                     'setAboveViewer': True,
                     'affected': {'scope': 'EVERYONE', 'count': None},
                     'clearOptions': []}],
    'foldedCounts': {'teamWideAlerts': 0, 'switchedOff': 0},
    'recentEvents': {   'rules': [   {   'ruleId': 'mN3xpQz',
                                         'since': '2026-11-01T00:00:00Z',
                                         'blocked': 212,
                                         'wouldBlock': 0,
                                         'warned': 40,
                                         'wouldWarn': 0,
                                         'lastBlockedAt': '2026-11-12T07:40:58Z',
                                         'atLeast': False},
                                     {   'ruleId': 'qW8eJxs',
                                         'since': '2026-11-12T00:00:00Z',
                                         'blocked': 3,
                                         'wouldBlock': 0,
                                         'warned': 0,
                                         'wouldWarn': 0,
                                         'lastBlockedAt': '2026-11-12T06:02:10Z',
                                         'atLeast': False}],
                        'memberLimits': {   'ruleCount': 6,
                                            'blocked': 5,
                                            'wouldBlock': 0,
                                            'warned': 1,
                                            'wouldWarn': 0,
                                            'atLeast': False},
                        'perPersonScope': 'MEMBERS_TODAY'},
    'blockedNow': {   'status': 'COMPUTED',
                      'notComputed': [],
                      'count': 84,
                      'asOf': '2026-11-12T07:41:20Z',
                      'limit': 25,
                      'first': [   {   'key': 'tomas@acme.com',
                                       'label': 'Tomas Lindqvist',
                                       'email': 'tomas@acme.com',
                                       'blockedBy': ['mN3xpQz', 'kP7wRta']},
                                   {   'key': 'ada@acme.com',
                                       'label': 'Ada Okoye',
                                       'email': 'ada@acme.com',
                                       'blockedBy': ['mN3xpQz']},
                                   {   'key': 'sub_8f31c2',
                                       'label': 'ben@acme.com',
                                       'email': 'ben@acme.com',
                                       'blockedBy': ['mN3xpQz']}],
                      'rules': [   {'ruleId': 'mN3xpQz', 'name': 'Mobile monthly cap'},
                                   {'ruleId': 'kP7wRta', 'name': 'Tomas personal limit'}],
                      'hiddenCount': 0,
                      'offset': 0,
                      'nextOffset': 25},
    'whoCanHelp': {   'departmentAdmins': [   {   'name': 'Marisol Vega',
                                                  'departmentId': 173,
                                                  'departmentName': 'Mobile'}],
                      'accountAdministrators': [   {'name': 'Priya Natarajan'},
                                                   {'name': 'Sam Okafor'}]}}

_COMPILED_AT = "2026-11-12T07:41:20Z"


def _blocking_rule(rule_id: str, name: str, rule_type: str, percent: float, limit: float, balance: float, as_of: str) -> Dict[str, Any]:
    return {
        "ruleId": rule_id,
        "ruleName": name,
        "ruleType": rule_type,
        "percentUsed": percent,
        "limit": limit,
        "balance": balance,
        "windowEnd": "2026-12-01T00:00:00Z",
        "asOf": as_of,
    }


def _blocking_row(rule: Dict[str, Any], measures: str) -> Dict[str, Any]:
    row = copy.deepcopy(PERSON_BLOCKED_BY_TWO_RULES["stack"][1])
    row.update(
        ruleId=rule["ruleId"],
        name=rule["ruleName"],
        measures=measures,
        limit=rule["limit"],
        balance=rule["balance"],
        percentUsed=rule["percentUsed"],
        asOf=rule["asOf"],
    )
    return row


def person_blocked_by_four_rules() -> Dict[str, Any]:
    """The governing department cap first, then the other rules over, as the engine orders them.

    No sort on percent, name, id, asOf, ruleType, limit or balance, in either direction,
    gives this order: department first, then furthest over is the engine's rule, and the
    figures are chosen so every other field disagrees with it.
    """
    rules = [
        _blocking_rule("mN3xpQz", "Mobile monthly cap", "DEPARTMENT", 1.01, 5000.0, 5050.0, _COMPILED_AT),
        _blocking_rule("aR5kLwe", "Alpha per-person cap", "PER_PERSON", 1.40, 50.0, 70.0, "2026-11-12T07:41:25Z"),
        _blocking_rule("tV4bLqe", "Opus guard", "POOLED", 1.20, 2000.0, 2400.0, _COMPILED_AT),
        _blocking_rule("kP7wRta", "Tomas personal limit", "PER_PERSON", 1.10, 600.0, 660.0, "2026-11-12T07:41:22Z"),
    ]
    answer = copy.deepcopy(PERSON_BLOCKED_BY_TWO_RULES)
    answer["verdict"]["blockingRules"] = rules
    measures = {"DEPARTMENT": "POOLED", "POOLED": "POOLED", "PER_PERSON": "PER_PERSON"}
    answer["stack"] = [_blocking_row(rule, measures[rule["ruleType"]]) for rule in rules]
    answer["recentEvents"] = None
    return answer


def person_with_unread_rules() -> Dict[str, Any]:
    """Nothing is over, but two rules could not be read: the banner is never green."""
    answer = copy.deepcopy(PERSON_BLOCKED_BY_TWO_RULES)
    answer["verdict"].update(state="PARTIAL", blockingRules=[], unreadRuleCount=2)
    unread = []
    for row in answer["stack"][:2]:
        for absent in ("balance", "percentUsed", "projectedExhaustionAt"):
            row.pop(absent, None)
        row.update(section="ENFORCED_UNDER_LIMIT", status="UNREAD", asOf=None, clearOptions=[])
        unread.append(row)
    answer["stack"] = unread
    answer["recentEvents"] = None
    return answer


def department_under_its_own_caps(blocked_now: Dict[str, Any]) -> Dict[str, Any]:
    """The department's own caps are under while members are blocked by their own limits."""
    answer = copy.deepcopy(DEPARTMENT_WITH_BLOCKED_MEMBERS)
    answer["verdict"].update(state="NEAR_LIMIT", blockingRules=[])
    own_cap = answer["stack"][0]
    own_cap.update(section="ENFORCED_UNDER_LIMIT", status="UNDER", balance=3900.0, percentUsed=0.78, clearOptions=[])
    answer["blockedNow"] = copy.deepcopy(blocked_now)
    return answer


def person_warned_until_a_date() -> Dict[str, Any]:
    """A warn-only rule with an end date, last set by a Department Admin: nothing blocks."""
    answer = copy.deepcopy(PERSON_BLOCKED_BY_TWO_RULES)
    answer["verdict"].update(state="WARNED", blockingRules=[])
    row = answer["stack"][1]
    row.update(
        section="WARN_ONLY",
        status="WARNED",
        action="WARN_ONLY",
        warnOnlyUntil="2026-11-17T23:59:59Z",
        setBy={"name": "marisol@acme.com", "role": "DEPARTMENT_ADMIN", "at": "2026-11-12T07:30:00.000Z"},
        clearOptions=[{"option": "WAIT", "allowed": True}, {"option": "WARN_ONLY_UNTIL", "allowed": True}],
    )
    answer["stack"] = [row]
    answer["recentEvents"] = None
    return answer


def person_not_in_the_directory() -> Dict[str, Any]:
    """A mistyped address: no directory person, so no department rule can apply to it."""
    answer = copy.deepcopy(PERSON_BLOCKED_BY_TWO_RULES)
    answer["subject"] = {
        "query": "tomas@acme.con",
        "person": {
            "identity": "BARE_IDENTITY",
            "email": "tomas@acme.con",
            "subscriberIds": [],
            "displayName": None,
            "department": None,
            "aliases": [],
        },
        "notes": ["NOT_IN_DIRECTORY"],
    }
    answer["verdict"].update(state="NOT_COVERED", blockingRules=[])
    answer["stack"] = []
    answer["recentEvents"] = None
    return answer


def team_with_cost_controls_off() -> Dict[str, Any]:
    """Cost controls are switched off for the team, so nothing can block anyone."""
    answer = copy.deepcopy(PERSON_BLOCKED_BY_TWO_RULES)
    answer["verdict"].update(
        state="NOTHING_CAN_BLOCK", blockingRules=[], asOf=None, nothingCanBlockReasons=["COST_CONTROLS_OFF"]
    )
    answer["stack"] = []
    answer["recentEvents"] = None
    return answer


def person_blocked_by_more_rules_than_listed(blocking_now: int) -> Dict[str, Any]:
    """The engine names at most 10 blocking rules; ``blocking_now`` rows are over in the stack."""
    rules = [
        _blocking_rule(f"r{index:02d}", f"Rule {index}", "POOLED", 1.5 - index / 100, 100.0, 150.0, _COMPILED_AT)
        for index in range(1, blocking_now + 1)
    ]
    answer = copy.deepcopy(PERSON_BLOCKED_BY_TWO_RULES)
    answer["verdict"]["blockingRules"] = rules[:10]
    answer["stack"] = [_blocking_row(rule, "POOLED") for rule in rules]
    answer["recentEvents"] = None
    return answer


BLOCKED_NOW_COMPUTED: Dict[str, Any] = {
    "status": "COMPUTED",
    "notComputed": [],
    "count": 12,
    "asOf": _COMPILED_AT,
    "limit": 25,
    "first": [{"key": "tomas@acme.com", "label": "Tomas Lindqvist", "email": "tomas@acme.com", "blockedBy": ["kP7wRta"]}],
    "rules": [{"ruleId": "kP7wRta", "name": "Tomas personal limit"}],
    "hiddenCount": 0,
    "offset": 0,
    "nextOffset": None,
}

BLOCKED_NOW_PARTIAL: Dict[str, Any] = {
    **copy.deepcopy(BLOCKED_NOW_COMPUTED), "status": "PARTIAL", "notComputed": ["PER_PERSON_RULES"], "count": 3
}

BLOCKED_NOW_NOT_COMPUTED: Dict[str, Any] = {
    "status": "NOT_COMPUTED",
    "notComputed": ["DEPARTMENT_CAPS", "PER_PERSON_RULES"],
    "count": None,
    "asOf": None,
    "limit": 25,
    "first": [],
    "rules": [],
    "hiddenCount": 0,
    "offset": 0,
    "nextOffset": None,
}


def department_blocked_now_page(offset: int, next_offset: Any) -> Dict[str, Any]:
    """A later page of the department's blocked people, read with ``blockedNowOffset``."""
    answer = copy.deepcopy(DEPARTMENT_WITH_BLOCKED_MEMBERS)
    answer["blockedNow"].update(offset=offset, nextOffset=next_offset)
    return answer


def _without_figures(row: Dict[str, Any]) -> Dict[str, Any]:
    for absent in ("balance", "percentUsed", "projectedExhaustionAt"):
        row.pop(absent, None)
    row["clearOptions"] = []
    return row


def _switched_off_row(rule_id: str, name: str) -> Dict[str, Any]:
    row = copy.deepcopy(PERSON_BLOCKED_BY_TWO_RULES["stack"][1])
    row.update(ruleId=rule_id, name=name, section="SWITCHED_OFF", status="OFF", kind="CAP")
    return _without_figures(row)


def _alert_row(rule_id: str, name: str, status: str) -> Dict[str, Any]:
    row = copy.deepcopy(PERSON_BLOCKED_BY_TWO_RULES["stack"][1])
    row.update(
        ruleId=rule_id, name=name, section="ALERTS", status=status, kind="ALERT", action="NOTIFY", enforcedBy="NONE"
    )
    return _without_figures(row)


def person_with_switched_off_rules_and_alerts(switched_off: int = 1) -> Dict[str, Any]:
    """One rule blocks through the Cowork gate; others are switched off, and two alerts watch."""
    answer = copy.deepcopy(PERSON_BLOCKED_BY_TWO_RULES)
    answer["verdict"]["blockingRules"] = answer["verdict"]["blockingRules"][1:]
    blocking = answer["stack"][1]
    blocking["enforcedBy"] = "COWORK_GATE"
    off_rows = [_switched_off_row(f"off{index}", f"Old cap {index}") for index in range(1, switched_off + 1)]
    alerts = [_alert_row("al1", "Spend spike", "FIRING"), _alert_row("al2", "Opus watch", "QUIET")]
    answer["stack"] = [blocking, *off_rows, *alerts]
    answer["foldedCounts"] = {"teamWideAlerts": 2, "switchedOff": switched_off}
    answer["recentEvents"] = None
    return answer


def every_answer() -> Dict[str, Dict[str, Any]]:
    """Every fixture by name, for the contract test that validates them all."""
    return {
        "person blocked by two rules": PERSON_BLOCKED_BY_TWO_RULES,
        "department with blocked members": DEPARTMENT_WITH_BLOCKED_MEMBERS,
        "person blocked by four rules": person_blocked_by_four_rules(),
        "person with unread rules": person_with_unread_rules(),
        "person warned until a date": person_warned_until_a_date(),
        "department under its caps, computed": department_under_its_own_caps(BLOCKED_NOW_COMPUTED),
        "department under its caps, partial": department_under_its_own_caps(BLOCKED_NOW_PARTIAL),
        "department under its caps, not computed": department_under_its_own_caps(BLOCKED_NOW_NOT_COMPUTED),
        "person not in the directory": person_not_in_the_directory(),
        "team with cost controls off": team_with_cost_controls_off(),
        "person blocked by more rules than listed": person_blocked_by_more_rules_than_listed(12),
        "department blocked now, a later page": department_blocked_now_page(25, 50),
        "department blocked now, the last page": department_blocked_now_page(75, None),
        "person with switched-off rules and alerts": person_with_switched_off_rules_and_alerts(),
    }
