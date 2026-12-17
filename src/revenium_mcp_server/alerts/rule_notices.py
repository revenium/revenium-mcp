"""The billingData and warnings the platform attaches to an alert rule, in words.

billingData arrives on get and list only; warnings on get, list, create and update.
Both are absent when there is nothing to say, and then nothing is rendered.
"""

from typing import Any, List, Mapping, Optional

from ..common.one_line import PLATFORM_WARNING_MAX_LENGTH, one_line

# AlertBillingDataResource.code in specs/openapi/hypercurrent.json, word for word; a
# unit test holds the keys to the generated enum, so a refreshed snapshot fails there.
BILLING_DATA_STATES = {
    "BILLING_DATA_STALE": "the billing data the rule reads has not updated for two full days",
    "NO_BILLING_DATA": "the rule has no billing data to read",
}

NOT_CHECKED = "so it is not being checked against current spend"


def _shown_part(value: Any) -> Optional[str]:
    """The value as one bounded line, or None when nothing of it would show."""
    if value is None:
        return None
    return one_line(value, PLATFORM_WARNING_MAX_LENGTH) or None


def billing_data_text(rule: Mapping[str, Any]) -> Optional[str]:
    """The rule's billingData from its code and lastSyncedOn; None when the platform sent none."""
    billing = rule.get("billingData")
    if not isinstance(billing, Mapping):
        return None
    code = _shown_part(billing.get("code"))
    if code is None:
        return None
    state = BILLING_DATA_STATES.get(code)
    text = f"{code}: {state}, {NOT_CHECKED}" if state else code
    synced = _shown_part(billing.get("lastSyncedOn"))
    if synced:
        text += f". Billing data is complete through {synced} (UTC)"
    return text


def warning_texts(rule: Mapping[str, Any]) -> List[str]:
    """Each warning the platform attached, as ``code: message``."""
    warnings = rule.get("warnings")
    if not isinstance(warnings, list):
        return []
    texts = []
    for warning in warnings:
        if not isinstance(warning, Mapping):
            continue
        parts = (_shown_part(warning.get("code")), _shown_part(warning.get("message")))
        texts.append(": ".join(part for part in parts if part))
    return [text for text in texts if text]


def rule_notices_block(rule: Mapping[str, Any]) -> str:
    """The billing data and warnings sections of a single rule's answer, empty when it carries neither."""
    block = ""
    billing = billing_data_text(rule)
    if billing:
        block += f"\n\n**Billing data:** {billing}"
    warnings = warning_texts(rule)
    if warnings:
        block += "\n\n**Warnings:**" + "".join(f"\n  • {text}" for text in warnings)
    return block


def rule_notices_rows(rule: Mapping[str, Any]) -> str:
    """The billing data and warnings rows of a rule in a list, empty when it carries neither."""
    rows = ""
    billing = billing_data_text(rule)
    if billing:
        rows += f"\n  • Billing data: {billing}"
    rows += "".join(f"\n  • Warning: {text}" for text in warning_texts(rule))
    return rows
