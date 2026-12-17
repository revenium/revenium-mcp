"""The write-only confirmPerson an alert create or update forwards only when the caller gave one."""

from typing import Any, Dict, Mapping, Optional

from ..exceptions import ValidationError

CONFIRM_PERSON_FIELD = "confirmPerson"

# AIAnomalyResource.confirmPerson in specs/openapi/hypercurrent.json, word for word.
CONFIRM_PERSON_DESCRIPTION = (
    "Saves a one-person budget whose person has no recorded spend and is not in the team's "
    "directory. Send the person value the 400 PERSON_NOT_RECORDED answer named. Any other "
    "value is no confirmation, and it is ignored when the check does not apply. Never stored "
    "or returned. Sending it on the first try skips the typo question for that request."
)

CONFIRM_PERSON_NOTE = (
    f"anomaly_data also takes {CONFIRM_PERSON_FIELD} on create and update: "
    f"{CONFIRM_PERSON_DESCRIPTION}"
)


def confirm_person_field_schema() -> Dict[str, Any]:
    """The JSON schema of the ``confirmPerson`` field a create or update body takes."""
    return {"type": ["string", "null"], "description": CONFIRM_PERSON_DESCRIPTION}


def caller_confirm_person(data: Mapping[str, Any]) -> Optional[str]:
    """The confirmPerson the caller gave, as given; None when none or a blank one."""
    value = data.get(CONFIRM_PERSON_FIELD)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValidationError(
            message=f"Invalid {CONFIRM_PERSON_FIELD} value",
            field=CONFIRM_PERSON_FIELD,
            value=type(value).__name__,
            expected="The person value the 400 PERSON_NOT_RECORDED answer named, as text",
        )
    return value if value.strip() else None
