"""Flatten untrusted text to one bounded line before it reaches agent-facing output."""

import unicodedata
from typing import Any, Mapping

# C0/C1 controls (Cc), format characters including the zero-width and
# bidi-override family (Cf), and lone surrogates (Cs). Unassigned code points
# (Cn) are deliberately NOT dropped: that would silently eat characters a newer
# Unicode release assigns.
_DROPPED_CATEGORIES = frozenset({"Cc", "Cf", "Cs"})

_ELLIPSIS = "..."

# A platform warning line is a status line, so it is bounded. A real warning message
# is one short sentence; anything far longer is not something a reader gains from and
# would push the rest of the answer off the top of the output.
PLATFORM_WARNING_MAX_LENGTH = 500


STORED_NAME_MAX_LENGTH = 200


def stored_name(record: Mapping[str, Any]) -> str:
    """A stored record's name as one bounded line, for an answer that names the record."""
    name = record.get("name")
    return one_line(name, STORED_NAME_MAX_LENGTH) if name else "unnamed"


def one_line(value: Any, max_length: int) -> str:
    """Flatten a platform value to a single line of at most ``max_length`` characters.

    Rendered output is plain text an agent reads as status, so an embedded
    newline must not be able to fabricate a line of its own. Every run of
    whitespace, newlines and carriage returns included, collapses to a single
    space; other control and format characters are dropped; an overlong result
    is cut and ends in an ellipsis.
    """
    text = "".join(
        " " if char.isspace() else char
        for char in str(value)
        if char.isspace() or unicodedata.category(char) not in _DROPPED_CATEGORIES
    )
    text = " ".join(text.split())
    if len(text) > max_length:
        text = text[: max_length - len(_ELLIPSIS)].rstrip() + _ELLIPSIS
    return text


def quoted(text: str) -> str:
    """``text`` in double quotes it cannot close, so none of it reads as the line's own structure."""
    return '"' + text.replace('"', "'") + '"'
