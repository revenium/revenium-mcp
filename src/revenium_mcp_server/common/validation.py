"""Common validation utilities.

This module provides shared validation functions used across the MCP server.
"""

from typing import (
    Callable,
    Any,
    Collection,
    Dict,
    Iterable,
    List,
    Mapping,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
)
from ..validators import InputValidator
from ..exceptions import ValidationError
from .platform_paging import PLATFORM_MAX_PAGE_SIZE

_SAFE_INT_MAX = 2**53
# Public alias so per-tool validators share the same ceiling.
SAFE_INT_MAX = _SAFE_INT_MAX
MAX_PAGE_INDEX = 10_000

# Re-export common validation functions
__all__ = [
    "InputValidator",
    "ValidationError",
    "validate_required_params",
    "validate_id_format",
    "preprocess_numeric_parameters",
    "preprocess_boolean_parameters",
    "validate_pagination_params",
    "validate_string_params",
    "apply_filter_allowlist",
    "refuse_arguments_the_action_ignores",
    "refuse_every_argument_the_read_ignores",
    "is_blank",
    "SAFE_INT_MAX",
    "MAX_PAGE_INDEX",
]


def validate_required_params(params: Dict[str, Any], required_fields: List[str]) -> None:
    """Validate that required parameters are present.

    Args:
        params: Dictionary of parameters to validate
        required_fields: List of required field names

    Raises:
        ValidationError: If any required field is missing
    """
    missing_fields = [field for field in required_fields if field not in params or params[field] is None]

    if missing_fields:
        raise ValidationError(
            message=f"Missing required parameters: {', '.join(missing_fields)}",
            field="parameters",
            expected=f"Required fields: {', '.join(required_fields)}"
        )


def validate_id_format(id_value: Any, field_name: str = "id") -> str:
    """Validate ID format and convert to string.

    Args:
        id_value: ID value to validate
        field_name: Name of the field for error messages

    Returns:
        Validated ID as string

    Raises:
        ValidationError: If ID format is invalid
    """
    if not id_value:
        raise ValidationError(
            message=f"{field_name} cannot be empty",
            field=field_name,
            expected="Non-empty string or number"
        )

    # Convert to string and validate
    id_str = str(id_value).strip()
    if not id_str:
        raise ValidationError(
            message=f"{field_name} cannot be empty after conversion",
            field=field_name,
            expected="Non-empty string or number"
        )

    return id_str


def preprocess_numeric_parameters(
    arguments: Dict[str, Any],
    numeric_params: Mapping[str, type],
) -> Dict[str, Any]:
    """Convert string numeric parameters to appropriate types.

    Handles string-to-numeric conversion for MCP tool parameters, gracefully
    handling conversion errors by keeping invalid strings as-is for downstream
    error handling.

    Args:
        arguments: Dictionary of tool arguments to process
        numeric_params: Mapping of parameter names to target types (int or float)

    Returns:
        Processed arguments dictionary with converted numeric parameters

    Example:
        >>> args = {"page": "1", "size": "10", "threshold": "99.5", "name": "test"}
        >>> numeric_map = {"page": int, "size": int, "threshold": float}
        >>> result = preprocess_numeric_parameters(args, numeric_map)
        >>> result
        {"page": 1, "size": 10, "threshold": 99.5, "name": "test"}
    """
    processed_args = arguments.copy()

    for param_name, param_type in numeric_params.items():
        if param_name in processed_args and processed_args[param_name] is not None:
            value = processed_args[param_name]
            if isinstance(value, str):
                try:
                    processed_args[param_name] = param_type(value)
                except (ValueError, TypeError):
                    # Keep as string if conversion fails - let tool handle the error
                    pass

    return processed_args


def preprocess_boolean_parameters(
    arguments: Dict[str, Any],
    boolean_params: List[str]
) -> Dict[str, Any]:
    """Convert string boolean parameters to actual boolean values.

    Handles string-to-boolean conversion for MCP tool parameters, supporting
    common string representations of boolean values.

    Args:
        arguments: Dictionary of tool arguments to process
        boolean_params: List of parameter names that should be converted to booleans

    Returns:
        Processed arguments dictionary with converted boolean parameters

    Example:
        >>> args = {"enabled": "true", "debug": "false", "count": "5", "name": "test"}
        >>> boolean_list = ["enabled", "debug"]
        >>> result = preprocess_boolean_parameters(args, boolean_list)
        >>> result
        {"enabled": True, "debug": False, "count": "5", "name": "test"}
    """
    processed_args = arguments.copy()

    for param_name in boolean_params:
        if param_name in processed_args and processed_args[param_name] is not None:
            value = processed_args[param_name]
            if isinstance(value, str):
                # Convert string to boolean using common representations
                lower_value = value.lower().strip()
                if lower_value in ('true', '1', 'yes', 'on', 'enabled'):
                    processed_args[param_name] = True
                elif lower_value in ('false', '0', 'no', 'off', 'disabled'):
                    processed_args[param_name] = False
                # Keep as string if not a recognized boolean value - let tool handle the error

    return processed_args


def validate_pagination_params(arguments: Dict[str, Any], action: str) -> Dict[str, Any]:
    """Validate page/size pagination parameters and return a copy with coerced ints.

    Strings that parse cleanly as non-negative ints are coerced (e.g. "0" → 0).
    Booleans are rejected (True/False are technically int subclasses in Python).
    Anything else raises a structured ToolError so callers see a usable message
    instead of a raw Python TypeError downstream (BACK-1097).

    Args:
        arguments: Tool arguments dict (not mutated)
        action: Action name used in the error suggestion text

    Returns:
        A shallow copy of arguments with `page` and `size` coerced to int when present

    Raises:
        ToolError: when page or size is present but not a non-negative int
    """
    # Local import to avoid circular dependency: common.error_handling imports
    # from common.validation in some places.
    from .error_handling import ToolError, ErrorCodes

    out = arguments.copy()
    bounds = {"page": (0, MAX_PAGE_INDEX), "size": (1, PLATFORM_MAX_PAGE_SIZE)}

    for name, (min_value, max_value) in bounds.items():
        if name not in out or out[name] is None:
            continue

        raw = out[name]
        if isinstance(raw, bool):
            coerced = None
        elif isinstance(raw, int):
            coerced = raw
        elif isinstance(raw, str):
            stripped = raw.strip()
            # CVE-2020-10735: int() on very large digit strings can saturate CPU.
            if len(stripped) > 20:
                coerced = None
            else:
                try:
                    coerced = int(stripped)
                except (ValueError, AttributeError):
                    coerced = None
        else:
            coerced = None

        if coerced is not None and abs(coerced) > _SAFE_INT_MAX:
            raise ToolError(
                message=f"{name} exceeds safe integer range (max 2^53)",
                error_code=ErrorCodes.VALIDATION_ERROR,
                field=name,
                value=str(raw),
                suggestions=[
                    f"When calling '{action}', pass {name} as a reasonable integer (e.g. {name}={min_value if name == 'page' else 20})",
                ],
            )

        if coerced is None or coerced < min_value or (max_value is not None and coerced > max_value):
            range_hint = (
                f"a non-negative integer (>= {min_value})"
                if max_value is None
                else f"an integer in [{min_value}, {max_value}]"
            )
            if coerced is None:
                suggestions = [
                    f"When calling '{action}', pass {name} as an integer (e.g. {name}={min_value if name == 'page' else 20})",
                    f"When calling '{action}' over string transports, send a digit-only string for {name} (e.g. {name}=\"{min_value if name == 'page' else 20}\")",
                ]
            else:
                # The value is a well-formed integer; only its range is wrong,
                # so advice about its type would send the caller the wrong way.
                suggestions = [f"When calling '{action}', pass {name} between {min_value} and {max_value}"]
                if name == "size" and coerced > max_value:
                    suggestions.append(
                        f"When calling '{action}', a page holds at most {max_value} rows; "
                        "request the next page with page=<n + 1> for more"
                    )
            raise ToolError(
                message=f"{name} must be {range_hint}, got {raw!r}",
                error_code=ErrorCodes.VALIDATION_ERROR,
                field=name,
                value=raw,
                suggestions=suggestions,
            )

        out[name] = coerced

    return out


def validate_string_params(
    arguments: Dict[str, Any],
    string_fields: List[str],
    action: str,
) -> Dict[str, Any]:
    """Reject non-string values on fields the server expects as strings.

    Rejects rather than coerces so caller bugs (dropped quotes, int math)
    surface clearly instead of being string-concatenated into URLs downstream.

    Args:
        arguments: Tool arguments dict (not mutated)
        string_fields: Field names expected to be strings
        action: Action name used for the suggestion text

    Returns:
        Shallow copy of arguments, unchanged if validation passes.

    Raises:
        ToolError: when a listed field is present with a non-string, non-None value.
    """
    # Local import to avoid circular dependency: common.error_handling imports
    # from common.validation in some places.
    from .error_handling import ToolError, ErrorCodes

    for name in string_fields:
        if name not in arguments:
            continue
        value = arguments[name]
        if value is None or isinstance(value, str):
            continue
        observed = type(value).__name__
        raise ToolError(
            message=f"{name} must be a string, got {observed} ({value!r})",
            error_code=ErrorCodes.VALIDATION_ERROR,
            field=name,
            value=value,
            suggestions=[
                f"When calling '{action}', pass {name} as a string (e.g. {name}=\"{value}\")",
                f"Check whether the caller dropped quotes or did string math on {name}",
            ],
        )

    return arguments.copy()


def preprocess_array_parameters(
    arguments: Dict[str, Any],
    array_params: List[str]
) -> Dict[str, Any]:
    """Convert string array parameters to actual Python lists.

    Handles string-to-array conversion for MCP tool parameters, supporting
    JSON string representations of arrays that need to be converted to Python lists.

    Args:
        arguments: Dictionary of tool arguments to process
        array_params: List of parameter names that should be converted to arrays

    Returns:
        Processed arguments dictionary with converted array parameters

    Example:
        >>> args = {"include_dimensions": '["providers", "models"]', "transaction_ids": '["tx_123"]', "name": "test"}
        >>> array_list = ["include_dimensions", "transaction_ids"]
        >>> result = preprocess_array_parameters(args, array_list)
        >>> result
        {"include_dimensions": ["providers", "models"], "transaction_ids": ["tx_123"], "name": "test"}
    """
    import json

    processed_args = arguments.copy()

    for param_name in array_params:
        if param_name in processed_args and processed_args[param_name] is not None:
            value = processed_args[param_name]
            if isinstance(value, str):
                try:
                    # Try to parse as JSON array
                    parsed_value = json.loads(value)
                    if isinstance(parsed_value, list):
                        processed_args[param_name] = parsed_value
                    # Keep as string if not a list - let tool handle the error
                except (json.JSONDecodeError, ValueError):
                    # Keep as string if JSON parsing fails - let tool handle the error
                    pass
            # If it's already a list, keep it as-is

    return processed_args


# Pagination reaches every list client method as explicit `page` / `size`
# arguments, so the same names inside a `filters` object are duplicates rather
# than unrecognised filters: the endpoint does accept them, the explicit
# arguments already carry them, and forwarding both is a TypeError. On a
# PAGINATED caller they are dropped, preserving the behaviour the per-tool
# strips had before this allowlist existed. A non-paginated caller has no
# explicit arguments shadowing them, so there the silent drop would be a
# silent no-op — those callers pass paginated=False and the keys are rejected
# like any other unknown name. `sort` is different — Spring's Pageable binds
# it as a real query parameter with no explicit argument shadowing it, so
# per-endpoint allowlists may declare it.
_RESERVED_FILTER_KEYS: Tuple[str, ...] = ("page", "size")


def apply_filter_allowlist(
    filters: Any,
    allowlist: Mapping[str, str],
    *,
    action: str,
    paginated: bool = True,
    value_enums: Optional[Mapping[str, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Bound a caller-supplied filter object to an endpoint's declared parameters.

    ``allowlist`` maps the snake_case name a caller may pass to the camelCase
    query parameter the backend declares for that endpoint. Both spellings are
    accepted on input (agents and older callers already write camelCase), and
    the camelCase form is always what leaves this function.

    Any other key raises instead of being forwarded. A filter key the API does
    not recognise is worse than no filter at all: today the API discards it and
    the caller gets a confidently wrong unfiltered answer, and once strict
    parameter checking is switched on the same key becomes a 400 whose cause is
    a word the model chose.

    A filter *value* the endpoint cannot bind is the same problem one step in.
    Where the caller passes ``value_enums``, the value is checked against the
    published list before the request leaves: the backend answers an unbindable
    enum with a type-conversion 400 naming its own internal classes, which is
    unreadable for a person, useless for an agent, and a leak of implementation
    naming (BACK-2941). Filters with free-form values are simply left out of
    ``value_enums`` and pass through unchecked.

    Args:
        filters: The raw ``filters`` value from tool arguments (may be None)
        allowlist: snake_case argument name -> camelCase API query parameter
        action: Action name used in the error text
        paginated: Whether ``page``/``size`` are dropped rather than rejected
        value_enums: camelCase API query parameter -> the values the endpoint
            accepts for it. Omit a parameter to leave its values unchecked.

    Returns:
        A dict of camelCase query parameters, with None values omitted.

    Raises:
        ToolError: when ``filters`` is not an object, carries a key the target
            endpoint does not declare, or carries a value outside a declared
            enum.
    """
    # Local import to avoid a circular dependency at module import time.
    from .error_handling import ErrorCodes, ToolError

    if filters is None:
        return {}

    keys_hint = (
        f"Valid filter keys for '{action}': {', '.join(sorted(allowlist))}"
        if allowlist
        else f"'{action}' does not accept any filter keys"
    )

    if not isinstance(filters, Mapping):
        raise ToolError(
            message=f"filters must be an object (got {type(filters).__name__})",
            error_code=ErrorCodes.VALIDATION_ERROR,
            field="filters",
            value=filters,
            suggestions=[keys_hint],
        )

    api_names = set(allowlist.values())
    mapped: Dict[str, Any] = {}
    unknown: List[str] = []

    for key, value in filters.items():
        if paginated and key in _RESERVED_FILTER_KEYS:
            continue
        if key in allowlist:
            if value is not None:
                mapped[allowlist[key]] = value
        elif key in api_names:
            if value is not None:
                mapped[str(key)] = value
        else:
            unknown.append(str(key))

    if unknown:
        names = ", ".join(f"'{k}'" for k in sorted(unknown))
        plural = "keys" if len(unknown) > 1 else "key"
        suggestions = [keys_hint]
        if "query" in allowlist:
            suggestions.append("Free-text search on this endpoint is the 'query' filter")
        raise ToolError(
            message=(
                f"Unknown filter {plural} {names} for '{action}'. "
                f"The API does not accept {'them' if len(unknown) > 1 else 'it'}, "
                f"so the results would be unfiltered rather than filtered. {keys_hint}"
            ),
            error_code=ErrorCodes.VALIDATION_ERROR,
            field="filters",
            value=sorted(unknown),
            suggestions=suggestions,
        )

    if value_enums:
        for api_name, accepted in value_enums.items():
            if api_name not in mapped:
                continue
            value = mapped[api_name]
            if value in accepted:
                continue
            # The platform uppercases these query values before matching, so a
            # lowercase spelling has always worked upstream. Accept it here too
            # and forward the canonical form, so this gate never refuses a value
            # the API would have served.
            if isinstance(value, str):
                canonical = next((a for a in accepted if a.upper() == value.strip().upper()), None)
                if canonical is not None:
                    mapped[api_name] = canonical
                    continue
            raise ToolError(
                message=(
                    f"Invalid value '{value}' for filter '{api_name}' on '{action}'. "
                    f"The API cannot convert it, so the request would fail rather than "
                    f"filter. Valid values for '{api_name}': {', '.join(accepted)}"
                ),
                error_code=ErrorCodes.VALIDATION_ERROR,
                field=f"filters.{api_name}",
                value=value,
                suggestions=[
                    f"Use one of: {', '.join(accepted)}",
                    "Case does not matter; the accepted values are published by get_capabilities()",
                ],
            )

    return mapped


def refuse_ignored_filter(filters: Any, key: str, *, listing: str, instead: str) -> None:
    """Refuse a filter key the endpoint binds but never applies.

    Forwarding it returns every row under an answer that reads as filtered,
    so the key is refused before the read instead.

    Args:
        filters: The raw ``filters`` value from tool arguments (may be None)
        key: The filter key the platform ignores
        listing: What the caller is listing, e.g. "Agents"
        instead: How the caller can get the answer without that key

    Raises:
        ToolError: flagged as an error, when ``filters`` carries ``key``.
    """
    if not isinstance(filters, Mapping) or key not in filters:
        return

    # Local import to avoid a circular dependency at module import time.
    from .error_handling import raise_refusal

    raise_refusal(
        f"{listing} cannot be filtered by {key}: the platform accepts the {key} "
        f"parameter but returns every row, so the answer would look filtered when "
        f"it is not. {instead}",
        field=f"filters.{key}",
        value=filters[key],
    )


def filter_was_sent(raw_filters: Any, key: str, parameter: str) -> bool:
    """Whether the caller's own ``filters`` carry a key under either spelling, null included.

    apply_filter_allowlist drops a null as an unset filter, so a narrowing key whose null
    would answer the whole list is looked up here, before that drop.
    """
    return isinstance(raw_filters, Mapping) and (key in raw_filters or parameter in raw_filters)


def sent_text_filter(
    raw_filters: Any,
    filters: Mapping[str, Any],
    key: str,
    parameter: str,
    *,
    takes: str,
    as_sent: Callable[[str], str] = str.strip,
) -> Optional[str]:
    """The text sent for a narrowing filter, or None when the caller did not send it.

    Args:
        raw_filters: The raw ``filters`` value from tool arguments (may be None)
        filters: What apply_filter_allowlist returned for them
        key: The snake_case name the caller may write
        parameter: The query parameter the endpoint declares for it
        takes: What the filter takes, for the refusal
        as_sent: How the caller's text becomes the value sent; two spellings that
            become the same value are one filter, not two

    Raises:
        ToolError: flagged as an error, when the key was sent with a value that is
            not one non-blank text, a null included, or under both spellings with
            two different values.
    """
    if not filter_was_sent(raw_filters, key, parameter):
        return None
    _refuse_two_spellings_apart(raw_filters, key, parameter, as_sent)
    value = filters.get(parameter)
    if not isinstance(value, str) or not value.strip():
        refuse_text_filter(key, value, takes=takes)
    return as_sent(value)


def refuse_text_filter(key: str, value: Any, *, takes: str) -> NoReturn:
    """Refuse a narrowing text filter whose value cannot narrow, naming what it takes."""
    # Local import to avoid a circular dependency at module import time.
    from .error_handling import raise_refusal

    field = f"filters.{key}"
    raise_refusal(f"{field} takes {takes}; got {value!r}.", field=field, value=value)


def _refuse_two_spellings_apart(
    raw_filters: Mapping[str, Any], key: str, parameter: str, as_sent: Callable[[str], str]
) -> None:
    if key not in raw_filters or parameter not in raw_filters:
        return
    written, platform_spelled = raw_filters[key], raw_filters[parameter]
    if written == platform_spelled:
        return
    if isinstance(written, str) and isinstance(platform_spelled, str) and as_sent(written) == as_sent(platform_spelled):
        return
    # Local import to avoid a circular dependency at module import time.
    from .error_handling import raise_refusal

    field = f"filters.{key}"
    raise_refusal(
        f"{field} was sent twice with different values, as {key!r} ({written!r}) and as "
        f"{parameter!r} ({platform_spelled!r}); send it once.",
        field=field,
        value={key: written, parameter: platform_spelled},
    )


def refuse_arguments_the_action_ignores(
    action: str,
    arguments: Mapping[str, Any],
    names: Iterable[str],
    *,
    honoured_by: Collection[str],
    known_actions: Collection[str],
    alternative: Optional[str] = None,
) -> None:
    """Refuse a call that sends an argument ``action`` never reads.

    Only a known action is checked, so a mistyped one still gets the tool's
    unknown-action answer. The refusal names the arguments and never quotes
    their values, which carry emails, names and free-form data. ``alternative``
    ends the refusal when the action has another way to take what they carry.

    Raises:
        ToolError: when ``action`` is known, is not in ``honoured_by`` and
            one of ``names`` was sent.
    """
    if action not in known_actions or action in honoured_by:
        return
    # The registries pass an argument the caller left out as None, so any other value, a blank
    # one included, was sent to an action that has no use for it.
    sent = [name for name in names if arguments.get(name) is not None]
    readers = ", ".join(sorted(honoured_by))
    _refuse_sent(action, sent, f"; it is read only by {readers}", alternative)


def refuse_every_argument_the_read_ignores(
    action: str,
    arguments: Mapping[str, Any],
    *,
    reads: Collection[str],
    sent_on_every_call: Collection[str],
    alternative: str,
) -> None:
    """Refuse every argument a read does not take, so its answer never reads as narrowed.

    The refused set is what the call carries minus what the read takes and what the registry
    sends on every call, so an argument a tool declares later is refused without being listed.
    A blank value narrows nothing and is not refused. The refusal names the arguments, never
    their values.

    Raises:
        ToolError: when an argument outside ``reads`` and ``sent_on_every_call`` is not blank.
    """
    # A registry passes an unsent ``filters`` as {}, and a blank value narrows nothing, so only a
    # value that is not blank is a narrowing the caller expects to see applied.
    sent = [
        name
        for name, value in arguments.items()
        if name not in reads and name not in sent_on_every_call and not is_blank(value)
    ]
    _refuse_sent(action, sent, "", alternative)


def is_blank(value: Any) -> bool:
    """True for None, text that is only whitespace, and an empty collection."""
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (Mapping, list, tuple, set)):
        return not value
    return value is None


def _refuse_sent(action: str, sent: List[str], readers_clause: str, alternative: Optional[str]) -> None:
    if not sent:
        return

    # Local import to avoid a circular dependency at module import time.
    from .error_handling import create_structured_validation_error

    refused = ", ".join(sent)
    message = f"{action} does not read {refused}{readers_clause}."
    raise create_structured_validation_error(
        message=f"{message} {alternative}." if alternative else message,
        field=sent[0],
        value=None,
        suggestions=[f"Drop {refused} from this {action} call."],
    )
