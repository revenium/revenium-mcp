"""Turning the caller's ``email``, ``notificationAddresses`` and Slack channels into one list each.

An address the caller names that is not an email address is refused before anything is sent.
"""

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ..common.error_handling import create_structured_validation_error
from ..config_store import DEFAULT_RECIPIENT


RECIPIENT_FIELDS = ("email", "notificationAddresses", "notification_addresses")
NOTIFICATION_TARGET_FIELDS = ("notificationAddresses", "slackConfigurations", "webhookConfigurations")
NO_RECIPIENT_MESSAGE = "Email address is required for alert notifications"
PLATFORM_ADDRESS_FIELD_DESCRIPTION = "Email addresses to notify when an alert fires"

# RFC 5321 section 4.5.3.1 (the 254 is its 256-octet path less the angle brackets) and RFC 1035 section 2.3.4.
_MAX_ADDRESS_OCTETS = 254
_MAX_LOCAL_PART_OCTETS = 64
_MAX_DOMAIN_LABEL_OCTETS = 63

_LOCAL_PART_ATOM = r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+"
_DOMAIN_LABEL = rf"[A-Za-z0-9](?:[A-Za-z0-9-]{{0,{_MAX_DOMAIN_LABEL_OCTETS - 2}}}[A-Za-z0-9])?"
_TOP_LEVEL_LABEL = rf"[A-Za-z]{{2,{_MAX_DOMAIN_LABEL_OCTETS}}}"
_MAILBOX_ADDRESS = re.compile(
    rf"{_LOCAL_PART_ATOM}(?:\.{_LOCAL_PART_ATOM})*@(?:{_DOMAIN_LABEL}\.)+{_TOP_LEVEL_LABEL}"
)


def _is_mailbox_address(text: str) -> bool:
    """Whether an alert can be delivered to ``text``, an ASCII ``local@domain`` mailbox within mail's length limits.

    It decides whether an address is valid, so it is stricter than ``_EMAIL_ADDRESS_PATTERN``
    in ``client.py``, whose job is only to keep address-shaped text whole in an error message.
    Like ``InputValidator.EMAIL_PATTERN`` it takes ASCII only and wants a last label of two or
    more letters. Refused on purpose: a quoted local part, an empty dot-separated atom, a
    non-ASCII address, a domain label that starts or ends with a hyphen or holds an
    underscore, a domain with no dot (``ops@localhost``), a last label that is not letters
    (``ops@10.0.0.1``), and anything over the length limits.
    """
    local_part = text.partition("@")[0]
    return (
        len(text) <= _MAX_ADDRESS_OCTETS
        and len(local_part) <= _MAX_LOCAL_PART_OCTETS
        and _MAILBOX_ADDRESS.fullmatch(text) is not None
    )


def _as_address_list(addresses: Any, field: str = "notificationAddresses") -> List[str]:
    if addresses is None:
        return []
    listed = [addresses] if isinstance(addresses, str) else addresses
    if not isinstance(listed, list) or not all(isinstance(address, str) for address in listed):
        raise create_structured_validation_error(
            message=f"{field} must be an email address or a list of email addresses",
            field=field,
            value=addresses,
            suggestions=[f'Send {field} as "a@example.com" or ["a@example.com", "b@example.com"]'],
        )
    _refuse_what_is_not_an_email_address(listed, field)
    return listed


def _refuse_what_is_not_an_email_address(addresses: List[str], field: str) -> None:
    for address in addresses:
        candidate = address.strip()
        if candidate and not _is_mailbox_address(candidate):
            raise create_structured_validation_error(
                message=f"{field} '{candidate}' is not an email address; nothing was sent",
                field=field,
                value=candidate,
                suggestions=[
                    f"Send a full email address in {field}, for example ops@example.com: the "
                    f'platform documents notificationAddresses as "{PLATFORM_ADDRESS_FIELD_DESCRIPTION}"',
                    "A Slack channel goes in slack_config_id or slackConfigurations, not in an email field",
                    "On a create or validate, leave email and notificationAddresses out to notify "
                    f"{DEFAULT_RECIPIENT}; on an update, leave them out to keep the stored addresses",
                ],
            )


def _as_slack_id_list(ids: Any, field: str) -> List[str]:
    if ids is None:
        return []
    if isinstance(ids, str):
        return [ids]
    if isinstance(ids, list) and all(isinstance(config_id, str) for config_id in ids):
        return ids
    raise create_structured_validation_error(
        message=f"{field} must be a Slack configuration id or a list of them",
        field=field,
        value=ids,
        suggestions=[f'Send {field} as "slack_1" or ["slack_1", "slack_2"]'],
    )


def union_named_recipients(named: Iterable[Tuple[str, Any]]) -> List[str]:
    """Every address under each ``(field, value)`` pair, once each, in the order given.

    Each value is validated under its own field name; addresses are compared without
    regard to case, and the first spelling is kept.
    """
    candidates: List[str] = []
    for field, addresses in named:
        candidates.extend(_as_address_list(addresses, field))
    return _distinct_addresses(candidates)


def union_slack_configurations(named: Iterable[Tuple[str, Any]]) -> List[str]:
    """Every Slack configuration id under each ``(field, value)`` pair, once each, in order."""
    candidates: List[str] = []
    for field, ids in named:
        candidates.extend(_as_slack_id_list(ids, field))
    return list(dict.fromkeys(config_id.strip() for config_id in candidates if config_id.strip()))


def union_recipients(email: Any, notification_addresses: Any) -> List[str]:
    """Every address from ``email`` and ``notificationAddresses``, once each, in the order given.

    Addresses are compared without regard to case, and the first spelling is kept.
    """
    return union_named_recipients(
        [("email", email), ("notificationAddresses", notification_addresses)]
    )


def update_recipients(update_data: Dict[str, Any]) -> Optional[List[str]]:
    """The recipient list an update names under any recipient field, once each.

    None when the update names no recipient field. Each field is validated under its
    own name, and an update whose every named address is blank is refused.
    """
    named = [field for field in RECIPIENT_FIELDS if field in update_data]
    if not named:
        return None
    candidates: List[str] = []
    for field in named:
        candidates.extend(_as_address_list(update_data[field], field))
    recipients = _distinct_addresses(candidates)
    if candidates and not recipients:
        raise create_structured_validation_error(
            message="The update names a recipient but every address is blank; nothing was updated",
            field=named[0],
            value=candidates,
            suggestions=["Send email='user@example.com' or notificationAddresses=[...]"],
        )
    return recipients


def _distinct_addresses(candidates: List[str]) -> List[str]:
    recipients: List[str] = []
    seen = set()
    for candidate in candidates:
        address = candidate.strip()
        if address and address.lower() not in seen:
            seen.add(address.lower())
            recipients.append(address)
    return recipients


def refuse_an_update_that_notifies_nobody(
    changes: Mapping[str, Any], merged: Mapping[str, Any]
) -> None:
    """Refuse an update that empties the alert's last email, Slack channel and webhook, as create refuses one."""
    if not any(field in changes for field in NOTIFICATION_TARGET_FIELDS):
        return
    if any(merged.get(field) for field in NOTIFICATION_TARGET_FIELDS):
        return
    raise create_structured_validation_error(
        message=f"{NO_RECIPIENT_MESSAGE}; nothing was updated",
        field="notificationAddresses",
        value=[],
        suggestions=[
            "Keep at least one email in notificationAddresses, one Slack channel in "
            "slackConfigurations or one webhook in webhookConfigurations",
            "Leave notificationAddresses, slackConfigurations and webhookConfigurations out to keep the stored ones",
        ],
    )
