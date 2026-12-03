"""The refusal of a subscription date the platform would not apply or cannot read.

Shared by every subscription write that takes caller dates: the subscription
tool's update and create paths, and the subscription that `manage_products`
`create_with_subscription` creates beside its product.
"""

import json
import re
from typing import Any, Mapping

from .error_handling import ErrorCodes, create_structured_validation_error, raise_refusal
from .subscription_create_fields import SUBSCRIPTION_CREATE_UNAPPLIED_DATES

SUBSCRIPTION_DATE_FIELDS = ("expiration", "start", "periodStart", "periodEnd", "trialEnd")

_MAY_BE_ISO_8601_TEXT = re.compile(
    r"[+-]?\d{4,}(?:-?(?:\d{2}(?:-?\d{2})?|\d{3}|W\d{2}(?:-?\d)?))?"
    r"(?:[Tt ]\d{2}(?::?\d{2}(?::?\d{2})?)?(?:[.,]\d+)?)?"
    r"(?:[Zz]|[+-]\d{2}(?::?\d{2}(?::?\d{2})?)?)?"
)


def may_be_a_date_time(value: Any) -> bool:
    """False only for a value that is certainly not a date-time the platform reads.

    The platform states its format only as ISO 8601 (its 400 and the date fields of
    SubscriptionResource_Write), and which ISO 8601 forms it parses is unknown, so text
    in any ISO 8601 or RFC 3339 date or date-time layout passes whatever its values, and
    the platform may still refuse some of it. `_MAY_BE_ISO_8601_TEXT` is a superset of
    those layouts, not a validator: basic-format dates and expanded years are bare
    digits, so any run of four or more digits passes, and a date with an offset but no
    time (`2027-01-01Z`, `20270101+0100`) is a form Java's `DateTimeFormatter.ISO_DATE`
    and `BASIC_ISO_DATE` read, so an offset never requires a time; both also read an
    offset with seconds (`+01:00:30`, `+013015`). Null, blank text and
    a number reached the platform before this check and still do.
    """
    if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)):
        return True
    if not isinstance(value, str):
        return False
    text = value.strip()
    return not text or _MAY_BE_ISO_8601_TEXT.fullmatch(text) is not None


def _shown_date_value(value: Any) -> str:
    return f"'{value}'" if isinstance(value, str) else json.dumps(value, default=str)


def refuse_unreadable_dates(subscription_data: Mapping[str, Any], outcome: str) -> None:
    """Refuse a date field that is certainly not a date-time; the platform's 400 names no field."""
    for field in SUBSCRIPTION_DATE_FIELDS:
        value = subscription_data.get(field)
        if may_be_a_date_time(value):
            continue
        raise create_structured_validation_error(
            message=(
                f"`{field}` is {_shown_date_value(value)}, which is not an ISO 8601 "
                f"date-time, the format the platform takes, so nothing was {outcome}"
            ),
            field=field,
            value=value,
            suggestions=[
                f"Send {field} as an ISO 8601 date-time such as 2027-01-01T00:00:00Z",
                f"Leave {field} out",
            ],
        )


def refuse_unsendable_create_dates(subscription_data: Any) -> None:
    """Refuse a create date the platform ignores, then one that is certainly not a date-time."""
    if not isinstance(subscription_data, dict):
        return
    _refuse_unapplied_start(subscription_data)
    refuse_unreadable_dates(subscription_data, outcome="created")


def _refuse_unapplied_start(subscription_data: Mapping[str, Any]) -> None:
    """Refuse a create that asks for a start or trial end the platform sets itself."""
    for field in SUBSCRIPTION_CREATE_UNAPPLIED_DATES:
        requested = subscription_data.get(field)
        if requested is not None:
            raise_refusal(
                "**Requested date not applied**\n\n"
                f"**Field**: `{field}`\n"
                f"**Value**: `{requested}`\n\n"
                "The platform sets a new subscription's start and trial end itself and "
                "ignores a requested one, so billing would begin when the subscription is "
                f"created, not on {requested}. Nothing was created.\n\n"
                f"**Solution**: remove `{field}` to create a subscription that starts now, "
                "or create it on the day it should start. `expiration` ends a subscription "
                "on a date.",
                error_code=ErrorCodes.VALIDATION_ERROR,
                field=field,
                value=requested,
            )
