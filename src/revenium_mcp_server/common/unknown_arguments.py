"""Refuse an argument a tool does not declare, naming the declared field the caller most likely meant.

FastMCP refuses an undeclared top-level name before a tool runs, and
``FrameworkLeakGuardMiddleware`` words that refusal with
``unrecognized_parameter_message``. A name sent inside a thin tool's ``params``
object never reaches that binding layer, so ``merge_params_argument`` refuses it
through ``refuse_unrecognized_arguments`` with the same wording (BACK-5151).
A key inside a write's data object that the resource does not have is refused
through ``refuse_unknown_fields`` (BACK-6964).
"""

import difflib
import re
from typing import Iterable, Optional, Sequence, Tuple

from .error_handling import ErrorCodes, raise_refusal

#: Fixed-width lookarounds only: the name is caller input, and a quantified
#: group such as ``([A-Z]+)`` backtracks quadratically on a long capital run.
_WORD_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

NOTHING_SENT = "Nothing was sent or changed."


def snake_case(name: str) -> str:
    """``taskType`` -> ``task_type``, ``traceID`` -> ``trace_id``; a snake_case name is unchanged."""
    return _WORD_BOUNDARY.sub("_", name).lower()


def _casing_folded(name: str) -> str:
    return name.replace("_", "").replace("-", "").lower()


def suggest_parameter(field: str, accepted_params: Sequence[str]) -> Optional[str]:
    """Return the accepted name ``field`` most likely meant, or None.

    Tiers (first hit wins):
      1. The same name in another casing - ``taskType`` -> ``task_type``,
         ``hard_limit`` -> ``hardLimit``; the snake_case spelling first when
         several casings are accepted.
      2. Suffix or prefix match - ``id`` -> ``product_id``, ``subscription_id``.
         Every match is returned, comma-joined, so the caller is not misled by
         dict-order chance (BACK-1312 finding B.1).
      3. difflib ratio >= 0.6, for typos.
    """
    if not accepted_params:
        return None
    accepted = list(accepted_params)

    snake = snake_case(field)
    folded = _casing_folded(field)
    recased = [name for name in accepted if name != field and _casing_folded(name) == folded]
    if recased:
        return min(recased, key=lambda name: name != snake)

    affixed = [
        candidate
        for candidate in accepted
        if candidate != field
        and (candidate.endswith(f"_{field}") or candidate.startswith(f"{field}_"))
    ]
    if affixed:
        return ", ".join(affixed)

    matches = difflib.get_close_matches(field, accepted, n=1, cutoff=0.6)
    return matches[0] if matches else None


def _inside(container: Optional[str]) -> str:
    return f" inside {container}" if container else ""


def _with_suggestion(head: str, field: str, accepted: Sequence[str]) -> str:
    suggestion = suggest_parameter(field, accepted)
    return f"{head} Did you mean: {suggestion}?" if suggestion else head


def unrecognized_parameter_message(
    field: str,
    tool_name: str,
    accepted_params: Sequence[str],
    *,
    container: Optional[str] = None,
) -> str:
    """One caller-facing paragraph refusing ``field``; ``container`` names the object it was sent in."""
    head = f"Field '{field}'{_inside(container)} is not a recognized parameter of {tool_name}."
    return _with_suggestion(head, field, accepted_params)


def unknown_field_message(
    field: str,
    resource: str,
    known_fields: Sequence[str],
    *,
    container: Optional[str] = None,
) -> str:
    """One caller-facing paragraph refusing a data field ``resource`` (with its article) does not have."""
    head = f"Field '{field}'{_inside(container)} is not a field of {resource}."
    return _with_suggestion(head, field, known_fields)


def refuse_unrecognized_arguments(
    fields: Iterable[str],
    tool_name: str,
    accepted_params: Sequence[str],
    *,
    container: Optional[str] = None,
) -> None:
    """Raise one refusal naming every field in ``fields``; return when there is none."""
    _refuse_each(
        [
            (field, unrecognized_parameter_message(field, tool_name, accepted_params, container=container))
            for field in fields
        ]
    )


def refuse_unknown_fields(
    fields: Iterable[str],
    resource: str,
    known_fields: Sequence[str],
    *,
    container: Optional[str] = None,
) -> None:
    """Raise one refusal naming every data field ``resource`` does not have; return when there is none."""
    _refuse_each(
        [
            (field, unknown_field_message(field, resource, known_fields, container=container))
            for field in fields
        ]
    )


def _refuse_each(refusals: Sequence[Tuple[str, str]]) -> None:
    if not refusals:
        return
    unrecognized = [field for field, _ in refusals]
    paragraphs = [paragraph for _, paragraph in refusals]
    raise_refusal(
        "\n\n".join([*paragraphs, NOTHING_SENT]),
        error_code=ErrorCodes.INVALID_PARAMETER,
        field=unrecognized[0],
    )
