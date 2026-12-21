"""The external ID and secret a caller sends for a credential, and when they are display forms.

The platform answers with a credential's ``externalId`` masked as three dots and
its last four characters, and keeps the stored external ID on update only when
the value sent starts with those three dots; it replaces the secret with any
non-blank value sent. This server then obfuscates both fields again before
showing them (``obfuscate_credential_data``). A record copied from a read
therefore carries display forms, and sending one as a value would replace the
real external ID or secret with it.
"""

from typing import Any, Dict, List, Mapping, Set

from .security_utils import has_obfuscated_shape, obfuscate_credential_data
from ..tool_error import ErrorCodes, ToolError

PLATFORM_MASK_PREFIX = "..."
_PLATFORM_MASK_TAIL_LENGTH = 4

EXTERNAL_FIELDS_ON_UPDATE = (
    "Answers show externalId and externalSecret obfuscated, as asterisks and their last "
    "characters. An update that leaves them out, or sends them back exactly as shown, keeps "
    "the stored values; to change one, send its new real value. A value that looks masked "
    "but is not the form shown for the stored value is refused, and nothing is sent."
)

EXTERNAL_ID = "externalId"
EXTERNAL_SECRET = "externalSecret"
_FIELD_LABELS = {EXTERNAL_ID: "external ID", EXTERNAL_SECRET: "external secret"}


def _has_platform_mask_shape(value: Any) -> bool:
    return (
        isinstance(value, str)
        and value.startswith(PLATFORM_MASK_PREFIX)
        and len(value) - len(PLATFORM_MASK_PREFIX) <= _PLATFORM_MASK_TAIL_LENGTH
    )


def looks_masked(field: str, value: Any) -> bool:
    """Whether ``value`` has the shape of a form this server or the platform shows instead of ``field``.

    The platform's three-dot mask applies to the external ID only: a real secret may start with
    three dots (BACK-4996).
    """
    return has_obfuscated_shape(value) or (field == EXTERNAL_ID and _has_platform_mask_shape(value))


def _shown_forms(field: str, stored: Any) -> Set[str]:
    if not isinstance(stored, str) or not stored:
        return set()
    return {stored, obfuscate_credential_data({field: stored})[field]}


def _masked_value_refusal(field: str, consequence: str, remedy: str) -> ToolError:
    return ToolError(
        message=(
            f"{field} looks like the masked form this server shows instead of the real "
            f"value. {consequence} Nothing was sent."
        ),
        error_code=ErrorCodes.INVALID_VALUE,
        field=f"credential_data.{field}",
        suggestions=[remedy],
    )


def _update_refusal(field: str) -> ToolError:
    label = _FIELD_LABELS[field]
    return _masked_value_refusal(
        field,
        f"It does not match the form shown for the stored {label}, so it does not mean "
        f"keep the stored one, and sending it could replace the real {label} with it.",
        f"Send the real {label}, or leave {field} out to keep the stored one.",
    )


def _create_refusal(field: str) -> ToolError:
    label = _FIELD_LABELS[field]
    return _masked_value_refusal(
        field,
        f"Creating the credential with it would store the masked text as its {label}.",
        f"Send the real {label}.",
    )


def without_unchanged_external_fields(
    update: Mapping[str, Any], stored: Mapping[str, Any]
) -> Dict[str, Any]:
    """The update without the external fields it leaves as stored.

    A value equal to the stored one or to the form this server shows for it means
    the caller copied it from a read: it is dropped, so the update keeps the
    stored value. A value that only looks masked is refused before anything is
    sent. Any other value is a change and stays.
    """
    kept = dict(update)
    for field in _FIELD_LABELS:
        if field not in kept:
            continue
        value = kept[field]
        if isinstance(value, str) and value in _shown_forms(field, stored.get(field)):
            del kept[field]
        elif looks_masked(field, value):
            raise _update_refusal(field)
    return kept


def stored_fields_to_resend(stored: Mapping[str, Any]) -> Dict[str, Any]:
    """The stored record an update merges over, without the secret.

    The credential update contract says "externalSecret is replaced when you send a
    non-empty value and kept otherwise" (``PUT /v2/api/credentials/{id}`` in
    specs/openapi/hypercurrent.json), so leaving the secret out keeps it. Sending
    the stored one back is not needed, and would store a mask if the record ever
    carried one. The stored external ID is the platform's mask, which it reads as keep.
    """
    return {key: value for key, value in stored.items() if key != EXTERNAL_SECRET}


def refuse_masked_create_values(credential_data: Mapping[str, Any]) -> None:
    for field in _FIELD_LABELS:
        if looks_masked(field, credential_data.get(field)):
            raise _create_refusal(field)


def masked_value_validation_notes(credential_data: Mapping[str, Any], *, for_update: bool) -> List[str]:
    """What ``validate`` says about external fields that look masked, without reading the stored record."""
    masked_fields = [field for field in _FIELD_LABELS if looks_masked(field, credential_data.get(field))]
    if for_update:
        return [
            f"{field} looks like the masked form this server shows: an update keeps the stored "
            f"value when this is the form shown for it, and refuses it otherwise"
            for field in masked_fields
        ]
    return [_create_refusal(field).message for field in masked_fields]
