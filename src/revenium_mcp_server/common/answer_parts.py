"""Read the parts of a platform answer a header is built from, whatever shape arrives."""

from typing import Any, Dict, List, TypeGuard

from .one_line import one_line

# Department.name is a 256-character column upstream; rule names and queries get the same bound.
HEADER_TEXT_MAX_LENGTH = 256


def header_text(value: Any) -> str:
    return one_line(value, HEADER_TEXT_MAX_LENGTH)


def as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def is_count(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)
