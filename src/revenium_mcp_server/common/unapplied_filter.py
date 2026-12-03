"""Saying so when a list came back that the platform did not narrow by a filter it was sent.

A platform release older than a list filter ignores the unknown query parameter and
answers the unfiltered list, which would otherwise read as the filtered one.
"""

from typing import Any


def unapplied_filter_note(caller_field: str, value: Any, listing: str) -> str:
    return (
        f"**Note:** the platform did not apply {caller_field}={value!r}: it answered {listing} "
        "that do not match it, so this list is not narrowed by it. The platform release this "
        "server reaches most likely predates that filter."
    )
