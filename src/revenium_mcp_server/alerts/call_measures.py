"""What a sentence measures about calls when it does not count all of them."""

import re
from typing import NoReturn, Optional

from ..common.error_handling import create_structured_validation_error

_CALLS = r"(?:api[\s_-]+)?(?:calls?|requests?)(?:[\s_-]+counts?)?(?![\w-])"
_KIND_OF_CALL = (
    r"(?:[\s_-]+(?:ai|llm|api|http|model|chat|completion|inference|customer|user|production"
    r"|daily|hourly|weekly|monthly)){0,2}[\s_-]*"
)
_NOT_A_KIND = (
    r"(?:to|over|for|from|in|on|at|by|of|with|than|as|and|or|the|an?|is|are|was|were|we|our|back"
    r"|so|but|when|while|if|once|because|since|after|before|until|during|exceeds?|\d+"
    r"|(?:make|send|receive|cause|trigger|see|need|start)s?|ha[sd]|have|made|sent|got)\b"
)
_ANOTHER_THING = r"(?:tier|lane|queue|pool|path)s?\b"
_GAP = r"[\s_-]{1,5}"
_WORD = r"[^\W_][\w.-]{0,30}"
_PLURAL_NOUN = r"(?!(?:aws|dns|https|ios|sms)(?![\w-]))[^\W_][\w.-]{0,29}(?<![su])(?<!si)s"
_NOT_A_THING_THAT_MAKES_CALLS = (
    rf"(?!{_GAP}(?:{_PLURAL_NOUN}{_GAP}(?:create|generate|produce|push|drive|use|get)"
    rf"|{_WORD}{_GAP}(?:creates|generates|produces|pushes|drives|uses|gets)){_GAP}{_CALLS})"
)
_OF_ONE_KIND = (
    rf"(?:\s+(?:and|or))?{_NOT_A_THING_THAT_MAKES_CALLS}"
    rf"(?:{_GAP}(?!{_NOT_A_KIND}){_WORD}){{1,2}}{_GAP}"
)
_OF_ANY_KIND = (
    rf"(?:\s+(?:and|or))?{_NOT_A_THING_THAT_MAKES_CALLS}"
    rf"(?:{_GAP}(?!{_NOT_A_KIND}|{_ANOTHER_THING}){_WORD}){{0,2}}[\s_-]*"
)
_NOT_PART_OF_A_NAME = (
    r"(?!\s+(?:apps?|dashboards?|teams?|services?|trackers?|pages?|reports?|projects?|queues?)\b)"
)
_NAMED_AFTER_CALLS = (
    r"[\s_-]+(?:(?:handler|endpoint|recovery|analysis|analyzer|profiler|processor|monitor)s?|retries)\b"
)
_NOT_THE_START_OF_A_NAME = rf"(?!{_KIND_OF_CALL}{_CALLS}{_NAMED_AFTER_CALLS})"
_NOT_IN_A_NAME = rf"{_NOT_PART_OF_A_NAME}(?!{_NAMED_AFTER_CALLS})"
_UP_TO_THREE_WORDS = r"(?:[\w.-]+\s+){0,3}?"
_WHO = r"(?:\s+(?:to|from|for|by|on|via)\s+(?!(?:the|our|a|an)\b)[\w.-]+)?"
_THAT_IS = r"(?:[\s(]+(?:that|which|have|has|had|are|is|were|was|been|being|keep))+"
_THAT_ARE = rf"(?:{_THAT_IS})?"
_PERIOD = r"(?:min(?:ute)?|hour|day|week|month|quarter)s?"
_PER_PERIOD = rf"(?:\s+(?:per|an?|each|every)\s+{_PERIOD})?"
_CLAUSE_GOES_ON = (
    r"(?=\s*(?:$|[,.;)]|\d[\d,.]*k?\s*(?:times|per|an?|each|every|in)\b"
    r"|(?:exceeds?|goe?s?|rises?|climbs?|drops?|falls?|reach(?:es)?|hits?|is|are|per|times)\b"
    r"|(?:more\s+than|over|above|at\s+least)\s+[\d$]"
    rf"|(?:in|within|every|each|an?)\s+(?:an?\s+|one\s+|the\s+(?:last|past)\s+)?(?:\d+\s+)?{_PERIOD}\b))"
)
_FAILURE = r"(?:fail(?:ure)?s?|errors?)"
_FAIL = (
    r"(?:fail(?:s|ed|ing)?|error(?:ed|ing)|error(?:s|ed|ing)?\s+out|unsuccessful"
    r"|(?:(?:(?:comes?|came|coming)\s+back\s+)?with|return(?:s|ed|ing)?|get(?:s|ting)?|throw(?:s|ing)?"
    r"|(?:end|result)(?:s|ed|ing)?\s+in)\s+(?:an?\s+)?(?:\d\w\w\s+)?(?:errors?(?:\s+codes?)?|failures?)"
    r"|with\s+(?:an?\s+)?(?:failed\s+status|status\s+(?:of\s+)?failed)|marked\s+(?:as\s+)?failed)"
    rf"{_CLAUSE_GOES_ON}"
)
_FAIL_AFTER_A_NAME = rf"{_WHO}\s+(?-i:{_FAIL})"
_FAILED = (
    r"(?<![\w-])(?<!non )(?<!who )(?<!that )(?<!which )"
    r"(?:failed|failing|errored|erroring|unsuccessful)"
)
_COST = r"(?:costs?|spend|spending|expenses?)"
_NOT_AN_AI_CALL = (
    r"(?!(?:[\w.-]+\s+){0,2}?(?:(?:pull|merge|feature|support|service|phone|sales|video|voice)"
    r"[\s-]+(?:call|request)|call[\s-]+cent(?:er|re))s?\b)"
)
_ONE = r"(?:an?|each|every|any|one|single|individual)(?:\s+(?:single|individual))?"
_ROUND_NUMBER = r"(?:ten|dozen|hundred|thousand|million|billion|k|mm?)"
_A_NUMBER_OF = rf"(?:\d[\d,.]*(?:[\s-]*{_ROUND_NUMBER})?|{_ROUND_NUMBER})(?![a-z\d])"
_NOT_A_NUMBER_OF = rf"(?!(?:(?:an?|one)\s+)?{_A_NUMBER_OF})"
_COMPARED = r"(?:exceeds?|goe?s?|rises?|climbs?|reach(?:es)?|hits?|is|are|pass(?:es)?)\b"


def _pattern(*alternatives: str) -> re.Pattern[str]:
    return re.compile("|".join(alternatives), re.IGNORECASE)


FAILED_CALLS = _pattern(
    rf"{_FAILED}{_KIND_OF_CALL}{_CALLS}{_NOT_IN_A_NAME}",
    rf"(?<![\w-]){_CALLS}(?:{_WHO}\s+(?:that|which))?{_THAT_ARE}\s+{_FAIL}",
    rf"(?<![\w-]){_CALLS}(?:\s+{_FAIL}|{_FAIL_AFTER_A_NAME})\s+(?:more\s+than|over|above|at\s+least)\b",
    rf"(?<![\w-])(?:call|request)s?[\s_-]+{_FAILURE}(?![\w-]){_NOT_PART_OF_A_NAME}",
    rf"(?<![\w-])(?:failures?|errors?)(?:\s+(?:count|rate))?{_PER_PERIOD}\s+(?:in|on|of|from|for|with|across|among)\s+{_UP_TO_THREE_WORDS}{_CALLS}",
)
FAILED_CALLS_OF_ONE_KIND = _pattern(
    rf"{_FAILED}{_NOT_THE_START_OF_A_NAME}{_OF_ONE_KIND}{_CALLS}{_NOT_IN_A_NAME}",
)
SLOW_CALLS = _pattern(
    rf"(?<![\w-])slow(?:er|est)?{_NOT_THE_START_OF_A_NAME}{_OF_ANY_KIND}{_CALLS}{_NOT_IN_A_NAME}",
    rf"(?<![\w-]){_CALLS}(?:{_THAT_ARE}\s+slower|{_THAT_IS}\s+(?:too\s+)?slow)(?![\w-])",
)
COST_OF_ONE_CALL = _pattern(
    rf"(?<![\w-]){_COST}\s+per\s+{_NOT_A_NUMBER_OF}{_NOT_AN_AI_CALL}(?:(?!(?:for|of|on|in|from|across)\b)[\w.-]+\s+){{0,3}}?{_CALLS}{_NOT_PART_OF_A_NAME}",
    rf"(?<![\w-]){_COST}\s+(?:of|for)\s+{_NOT_A_NUMBER_OF}{_ONE}\s+{_NOT_A_NUMBER_OF}{_NOT_AN_AI_CALL}{_UP_TO_THREE_WORDS}{_CALLS}",
    rf"(?<![\w-]){_ONE}\s+(?:api\s+)?(?:call|request)\s+costs?\b",
)
COST_OF_ALL_CALLS = _pattern(
    rf"(?<![\w-]){_COST}{_PER_PERIOD}\s+(?:of|for|on|from)\s+{_UP_TO_THREE_WORDS}{_CALLS}{_NOT_PART_OF_A_NAME}",
    rf"(?<![\w-])(?:call|request)s?\s+(?:costs|spend|spending)\s+{_COMPARED}",
)
COSTLY_CALLS = _pattern(
    rf"(?<![\w-])(?:expensive|costly|pricey|high[\s-]cost){_OF_ANY_KIND}{_CALLS}{_NOT_PART_OF_A_NAME}",
    rf"(?<![\w-]){_CALLS}{_THAT_ARE}\s+cost(?:s|ing)?\s+(?:more|over|above|at\s+least|\$)",
    rf"(?<![\w-])(?:call|request)s?\s+cost\s+{_COMPARED}",
    rf"(?<![\w-]){_COST}\s+(?:per|of|for)\s+(?:{_ONE}\s+)?{_A_NUMBER_OF}{_KIND_OF_CALL}{_CALLS}{_NOT_PART_OF_A_NAME}",
)
COST_OF_FAILED_CALLS = _pattern(
    rf"(?<![\w-]){_COST}{_PER_PERIOD}\s+(?:of|for|on|from|per|due\s+to|caused\s+by)\s+(?:(?:the|our|all|{_ONE})\s+)?(?:{FAILED_CALLS.pattern})",
    rf"(?:{FAILED_CALLS.pattern})\s+cost(?:s|ing)?\s+(?:more|over|above|at\s+least|{_COMPARED})",
)
_PROPER_NAME = re.compile(
    r"(?<=[^\s.!?]\s)(?:Failed|Slow|Expensive|Costly)(?=[\s-]+(?!(?:(?:API|LLM|AI|HTTP)\s+)+(?:calls?|requests?)\b)[A-Z])"
    r"(?!\S*(?:\s+\S+){0,3}?\s+(?:Call|Request|CALL|REQUEST))"
)
_COUNTED_APART = re.compile(
    r"(?:including|excluding|except|ignoring|without|besides|despite|(?:regardless|instead)\s+of"
    r"|(?:other|apart|aside)\s+(?:than|from)|as\s+well\s+as|net\s+of|(?:call|request)s?\s+about"
    r"|plus|minus|non|not|avoid|prevent|stop)[\s-]+(?:the\s+|any\s+|our\s+)?$",
    re.IGNORECASE,
)
_OUTCOME = r"(?:failed|failing|errored|unsuccessful|slow)(?:\s+[\w-]+)?"
_OTHER_OUTCOME = r"(?:successful|succeeded|completed|ok|fast)(?:\s+[\w-]+)?"
_AND_OR = r"\s*(?:[/&+]|\b(?:and|or|plus)\b)\s*"
_EVERY_OUTCOME = re.compile(
    rf"\b{_OTHER_OUTCOME}{_AND_OR}|\b{_OUTCOME}{_AND_OR}{_OTHER_OUTCOME}\b",
    re.IGNORECASE,
)
_ANY_CALLS = re.compile(rf"(?<![a-z0-9-])(?:failed|slow)?{_CALLS}", re.IGNORECASE)
_CALLS_WITH_AN_AMOUNT = _pattern(
    r"(?<![a-z0-9-])(?:failed|slow)?(?:calls|requests|api[\s_-]+(?:calls?|requests?))"
    r"(?:[\s_-]+counts?)?(?![\w-])",
    rf"(?<![\w-]){_ONE}\s+(?:[\w.-]+\s+){{0,2}}?(?:call|request)(?:\s+(?:that|which))?"
    rf"\s+(?:{_COMPARED}|(?:over|above|more\s+than)\b)",
    rf"\b(?:per|an?|each|every){_KIND_OF_CALL}(?:call|request)"
    r"(?=\s*(?:$|[^\w\s-]|(?:on|in|for|from|to|at|by|with|per|and|or|when|if|is|are|was|were)\b))",
)
_REPORTS_AN_OUTCOME = (
    r"(?:is|are|was|were|be|been|being|ha(?:ve|s|d|ving)|return(?:s|ed|ing)?|get(?:s|ting)?|got(?:ten)?"
    r"|see(?:s|n|ing)?|saw|giv(?:e|es|en|ing)|gave|show(?:s|ed|n|ing)?|includ(?:e|es|ed|ing)"
    r"|contain(?:s|ed|ing)?|produc(?:e|es|ed|ing)|caus(?:e|es|ed|ing)|yield(?:s|ed|ing)?"
    r"|end(?:s|ed|ing)?|result(?:s|ed|ing)?"
    r"|experienc(?:e|es|ed|ing)|trigger(?:s|ed|ing)?|encounter(?:s|ed|ing)?|hit(?:s|ting)?)\b"
)
_CALLS_DEALING_WITH = _pattern(
    rf"(?<![a-z0-9-]){_CALLS}\s+(?:(?:that|which|to)\s+(?!(?:the|our)\b|{_REPORTS_AN_OUTCOME})[\w-]+"
    rf"|(?!{_REPORTS_AN_OUTCOME})[\w-]+ing)(?:\s+(?:the|our|an?|any|all|these|those))?\s+$",
)
_TOKENS_OR_TOOLS = re.compile(r"\btokens?\b|\btool[\s_-]+(?:call|request)", re.IGNORECASE)
_CLAUSE_START = re.compile(
    r"\b(?:when(?:ever)?|if|once|whether|as\s+soon\s+as|after|unless)\b|[;,:.](?=\s)", re.IGNORECASE
)
_CLAUSE_END = re.compile(
    r"[;,.](?=\s|$)|\b(?:so|because|since|while|when|if|unless|but|and|or(?!\s+(?:more|less|fewer)\b)|whatever|regardless|despite)\b",
    re.IGNORECASE,
)
_A_PERIOD = r"(?:\s+(?:per|an?|each|every|in\s+an?)\s+(?:hour|day|week|month|quarter))?"
_FAILING_AFTER_THE_NUMBER = re.compile(
    rf"\s*(?:{_FAILURE}(?![\w-])"
    rf"|{_CALLS}{_A_PERIOD}{_THAT_ARE}\s+{_FAIL}"
    rf"|{_CALLS}{_WHO}{_A_PERIOD}{_THAT_ARE}\s+(?-i:{_FAIL}))",
    re.IGNORECASE,
)
_SLOW_AFTER_THE_NUMBER = re.compile(
    rf"\s*{_CALLS}{_A_PERIOD}{_THAT_IS}\s+slow(?![\w-])", re.IGNORECASE
)
_FAILURES_BEFORE_THE_NUMBER = re.compile(
    rf"^\s*(?:the\s+|our\s+|total\s+)?(?:failures?|errors?)(?:\s+(?:count|rate))?\s+{_COMPARED}",
    re.IGNORECASE,
)
_MONEY_BEFORE = re.compile(r"[$€£]\s*[\d.,]+$")
_MONEY_AFTER = re.compile(
    r"\s*(?:-?(?:k|thousand|million)\s*|-\s*)?(?:dollars?|usd|bucks?|euros?|eur)\b", re.IGNORECASE
)
_PRICE = re.compile(r"\bprices?\b", re.IGNORECASE)
_CENTS = re.compile(r"\s*-?cents?\b", re.IGNORECASE)
_PERCENT = re.compile(r"\s*(?:%|(?:percent|pct)\b)", re.IGNORECASE)
_SHARE = re.compile(
    r"\b(?:percent(?:age)?|share|proportion)\s+of\b"
    r"|\bfail(?:ure)?\s+(?:rate|percent(?:age)?)\b",
    re.IGNORECASE,
)
_SHARE_SET_ASIDE = re.compile(
    r"\b(?:(?:regardless|irrespective|instead)\s+of|whatever|no\s+matter|despite|in\s+spite\s+of|without\s+regard\s+to|ignoring|not|so|because|since|while|even\s+if)"
    r"\s+(?:(?:the|our|its)\s+)?(?:(?:overall|total|average)\s+)?$",
    re.IGNORECASE,
)
_CHANGE = re.compile(r"\b(?:in|de)creases?\s+by\b", re.IGNORECASE)
_EACH_AFTER = re.compile(
    r"[^,;]{0,12}\b(?:each(?!\s+(?:(?:and\s+every|single|calendar|working|business|billing)\s+)?"
    rf"(?:{_PERIOD}|years?|weekdays?|periods?|cycles?)\b)|apiece|per\s+(?:call|request))\b",
    re.IGNORECASE,
)
_LONGEST_LEAD = 200
_MONEY_NOUN = re.compile(
    r"(?<![\w-])(?:invoices?|charges?|expenses?|billed\s+amounts?)(?![\w-])", re.IGNORECASE
)


def clause_before(text: str, threshold_end: int) -> str:
    """The words from the last clause start up to and including the threshold's digits."""
    starts = [match.end() for match in _CLAUSE_START.finditer(text, 0, threshold_end)]
    return text[starts[-1] if starts else 0 : threshold_end]


def _clause_after(text: str, threshold_end: int) -> str:
    end = _CLAUSE_END.search(text, threshold_end)
    return text[threshold_end : end.start() if end else len(text)]


def threshold_clause(text: str, threshold_end: int) -> str:
    """The clause the threshold stands in."""
    return clause_before(text, threshold_end) + _clause_after(text, threshold_end)


def _up_to_the_first_calls(words: str) -> str:
    """For "failed requests, per customer, exceed 100": the calls are named in an earlier clause."""
    first = _ANY_CALLS.search(words)
    if first is None:
        return words
    next_clause = _CLAUSE_START.search(words, first.end())
    return words[: next_clause.start() if next_clause else len(words)]


def _follows(lead: re.Pattern[str], words: str, start: int) -> bool:
    return lead.search(words, max(0, start - _LONGEST_LEAD), start) is not None


def _names(
    pattern: re.Pattern[str], words: str, set_aside: re.Pattern[str] = _COUNTED_APART
) -> bool:
    return any(
        not _follows(set_aside, words, match.start()) for match in pattern.finditer(words)
    )


def _counts(pattern: re.Pattern[str], words: str) -> bool:
    """Like _names, but not for the "failed requests" of "API calls that retry failed requests"."""
    return any(
        not _follows(_COUNTED_APART, words, match.start())
        and not _follows(_CALLS_DEALING_WITH, words, match.start())
        for match in pattern.finditer(words)
    )


def _without_proper_names(text: str) -> str:
    """The text with the "Slow" of "Alert when Slow Food API calls" blanked out, in place."""
    return _PROPER_NAME.sub(lambda name: "x" * len(name.group()), text)


def threshold_is_money(text: str, threshold_end: int) -> bool:
    return bool(_MONEY_BEFORE.search(text[:threshold_end]) or _MONEY_AFTER.match(text, threshold_end))


def names_an_amount_of_money(text: str, threshold_end: int) -> bool:
    """Whether the threshold is written as money, or follows a `_MONEY_NOUN` and no calls in its clause."""
    if threshold_is_money(text, threshold_end):
        return True
    before = clause_before(text, threshold_end)
    return bool(_MONEY_NOUN.search(before)) and not _ANY_CALLS.search(before)


def measure_of_calls(text: str, threshold_end: int, asks_for_a_rate: bool) -> Optional[str]:
    """The metric for failed or costly calls the threshold counts, or None when none is read.

    Raises a refusal for texts it reads as slow calls, one kind of failed calls, a rate of
    failures, an amount in cents or an unclear cost of calls.
    """
    unnamed = _without_proper_names(text)
    before = clause_before(unnamed, threshold_end)
    after = _clause_after(unnamed, threshold_end)
    if not _ANY_CALLS.search(before) and not _ANY_CALLS.search(after):
        before = _up_to_the_first_calls(unnamed[:threshold_end])
    counted = before if _ANY_CALLS.search(before) else before + after

    if _EVERY_OUTCOME.search(counted) or _TOKENS_OR_TOOLS.search(before):
        return None
    failed = _counts(FAILED_CALLS, counted) or bool(
        _FAILING_AFTER_THE_NUMBER.match(text, threshold_end)
        or (_FAILURES_BEFORE_THE_NUMBER.search(before) and _ANY_CALLS.search(after))
    )
    of_one_kind = _counts(FAILED_CALLS_OF_ONE_KIND, counted)
    if _CENTS.match(text, threshold_end) and re.search(rf"\b{_COST}\b", before, re.IGNORECASE):
        _refuse_an_amount_in_cents(text)
    if (failed or of_one_kind) and (
        threshold_is_money(text, threshold_end) or _names(COST_OF_FAILED_CALLS, before)
    ):
        _refuse_an_unclear_cost_of_calls(text)
    if _counts(SLOW_CALLS, counted) or _SLOW_AFTER_THE_NUMBER.match(text, threshold_end):
        _refuse_slow_calls(text)
    if failed:
        return _measure_of_failed_calls(text, threshold_end, asks_for_a_rate)
    if of_one_kind:
        _refuse_one_kind_of_failed_calls(text)
    return _cost_of_calls(text, before, counted, threshold_end)


def _measure_of_failed_calls(text: str, threshold_end: int, asks_for_a_rate: bool) -> str:
    if _CHANGE.search(text):
        return "ERROR_COUNT"
    if _PERCENT.match(text, threshold_end) or _names(_SHARE, text, _SHARE_SET_ASIDE):
        return "ERROR_RATE"
    if asks_for_a_rate:
        _refuse_a_rate_of_failed_calls(text)
    return "ERROR_COUNT"


def _cost_of_calls(text: str, before: str, counted: str, threshold_end: int) -> Optional[str]:
    if _names(COST_OF_ONE_CALL, before):
        return "COST_PER_TRANSACTION"
    if _names(COSTLY_CALLS, counted):
        if _EACH_AFTER.match(text, threshold_end):
            return "COST_PER_TRANSACTION"
        _refuse_an_unclear_cost_of_calls(text)
    if _names(COST_OF_ALL_CALLS, before):
        return "TOTAL_COST"
    if _PRICE.search(before):
        return None
    if threshold_is_money(text, threshold_end) and (
        _CALLS_WITH_AN_AMOUNT.search(counted)
        or _CALLS_WITH_AN_AMOUNT.search(threshold_clause(text, threshold_end))
    ):
        _refuse_an_unclear_cost_of_calls(text)
    return None


def _refuse(text: str, message: str, *suggestions: str) -> NoReturn:
    raise create_structured_validation_error(
        message=f"{message} Nothing was created.",
        field="text",
        value=text,
        suggestions=list(suggestions),
    )


def _refuse_slow_calls(text: str) -> NoReturn:
    _refuse(
        text,
        "The platform does not count slow calls, so this alert cannot be made from text.",
        "To hear when any one call takes too long, call create with the longest time in "
        "milliseconds, e.g. create(anomaly_data={'name': ..., 'alertType': 'THRESHOLD', "
        "'metricType': 'DURATION', 'operatorType': 'GREATER_THAN', 'threshold': 30000, "
        "'periodDuration': 'ONE_HOUR'})",
        "To count every call, fast or slow, leave the words about speed out of the text "
        "and call create_from_text again",
    )


def _refuse_one_kind_of_failed_calls(text: str) -> NoReturn:
    _refuse(
        text,
        "The text does not ask for failed calls in general, and an alert made from text counts "
        "all of them.",
        "To count every failed call, write 'Alert when failed requests exceed 100 per hour' "
        "and call create_from_text again",
        "To count the failed calls of one model, customer or agent, call create with "
        "anomaly_data.filters stating it, e.g. create(anomaly_data={'name': ..., "
        "'alertType': 'THRESHOLD', 'metricType': 'ERROR_COUNT', 'operatorType': 'GREATER_THAN', "
        "'threshold': 100, 'periodDuration': 'ONE_HOUR', "
        "'filters': [{'dimension': 'AGENT', 'operator': 'CONTAINS', 'value': 'checkout-bot'}]})",
    )


def _refuse_a_rate_of_failed_calls(text: str) -> NoReturn:
    _refuse(
        text,
        "The platform gives the number of failed calls in a period of 15 minutes or longer, "
        "not a rate.",
        "Give the number for a longer period, e.g. 'Alert when failed requests exceed 100 "
        "per hour', and call create_from_text again",
        "Or ask for the share of calls that fail, e.g. 'Alert when error rate exceeds 5%'",
    )


def _refuse_an_amount_in_cents(text: str) -> NoReturn:
    _refuse(
        text,
        "The text gives the amount in cents, and an alert takes dollars.",
        "Write the amount in dollars, e.g. 'Alert when cost per request exceeds $0.50' or "
        "'Alert when total cost exceeds $50 per day', and call create_from_text again",
    )


def _refuse_an_unclear_cost_of_calls(text: str) -> NoReturn:
    _refuse(
        text,
        "The text puts a cost beside the calls in a way that can be read more than one way, "
        "and the platform does not count calls by their cost.",
        "For the cost of one call, write 'Alert when cost per request exceeds $1'",
        "For the cost of all calls, write 'Alert when total cost exceeds $500 per day'",
        "To count calls, leave the cost out, e.g. 'Alert when API calls exceed 1000 per day'",
    )
