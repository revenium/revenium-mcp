"""The built-in workflow templates and the call each step asks an agent to run.

A step names a domain action and the public tool that serves it after the
read/write split (``public_tool_for``), plus the arguments the call needs.

Two kinds of placeholder appear in those arguments:

- ``{field}`` is a context field. Each one is listed in the template's
  ``required_context`` or ``optional_context``. An optional field the caller
  does not pass takes the value ``optional_context`` gives it: a real default
  (``GREATER_THAN``), a ``<...>`` placeholder for the user to supply, or null,
  which leaves the argument out of the call and needs an entry in
  ``_LEFT_OUT_NOTES`` saying what leaving it out does. A null the caller passes
  counts as not passing the field.
- ``<...>`` is a value that only the result of an earlier step provides, and
  that step is named in the placeholder.

A rendered call shows every ``<...>`` placeholder unquoted, so it never reads as
a value to send, and the step's notes say who supplies each one and what an
argument left out does.
"""

import re
from typing import Any, Dict, Iterator, List

from ..common.tool_surface import public_tool_for, tool_call
from ..config_store import DEFAULT_RECIPIENT

_WHOLE_FIELD = re.compile(r"\{(\w+)\}")
_PLACEHOLDER = re.compile(r"<[^<>]+>")
_LEFT_OUT = object()
_LEFT_OUT_NOTES = {
    "alert_email": (
        "The call leaves email out because the workflow context has no alert_email: the alert "
        f"then notifies {DEFAULT_RECIPIENT}, and validate and create are refused when none of "
        "those holds an address. To notify a different address, add the email argument to the "
        "call or start the workflow with alert_email in its context."
    ),
}


class _Unfilled(str):
    """A placeholder that renders unquoted in a call, so it cannot pass for a value."""

    def __repr__(self) -> str:
        return str(self)


def _invoiced_product() -> Dict[str, Any]:
    return {
        "name": "{product_name}",
        "description": "{product_description}",
        "version": "1.0.0",
        "paymentSource": "INVOICE_ONLY_NO_PAYMENT",
        "plan": {
            "type": "SUBSCRIPTION",
            "name": "{product_name} plan",
            "currency": "USD",
            "period": "MONTH",
            "tiers": [
                {"name": "Base", "up_to": None, "flat_amount": "{monthly_price}"}
            ],
        },
    }


def _alert() -> Dict[str, Any]:
    return {
        "name": "{alert_name}",
        "alertType": "{alert_type}",
        "metricType": "{metric_name}",
        "operatorType": "{operator_type}",
        "threshold": "{threshold}",
    }


def _step(domain: str, action: str, purpose: str, **arguments: Any) -> Dict[str, Any]:
    return {
        "action": action,
        "tool": public_tool_for(domain, action),
        "arguments": arguments,
        "purpose": purpose,
    }


def fill_from_context(value: Any, context: Dict[str, Any]) -> Any:
    """``value`` with every ``{field}`` replaced; a whole-value field keeps its type.

    A whole-value field whose context value is None is left out of its dict or list.
    """
    filled = _fill(value, context)
    return None if filled is _LEFT_OUT else filled


def _fill(value: Any, context: Dict[str, Any]) -> Any:
    if isinstance(value, str):
        whole = _WHOLE_FIELD.fullmatch(value)
        if whole and whole.group(1) in context:
            field_value = context[whole.group(1)]
            return _LEFT_OUT if field_value is None else field_value
        if _is_placeholder(value):
            return _Unfilled(value)
        return value.format_map(context)
    if isinstance(value, dict):
        filled_items = ((key, _fill(item, context)) for key, item in value.items())
        return {key: item for key, item in filled_items if item is not _LEFT_OUT}
    if isinstance(value, list):
        return [item for item in (_fill(entry, context) for entry in value) if item is not _LEFT_OUT]
    return value


def step_context(template: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    """The workflow context over the template's optional defaults; a null counts as not passed."""
    defaults = {
        field: _Unfilled(default) if _is_placeholder(default) else default
        for field, default in template.get("optional_context", {}).items()
    }
    return {**defaults, **{field: value for field, value in context.items() if value is not None}}


def render_step_call(step: Dict[str, Any], context: Dict[str, Any]) -> str:
    """The step's call with ``context`` filled in; a placeholder still to fill shows unquoted."""
    arguments = fill_from_context(step["arguments"], context)
    return tool_call(step["tool"], step["action"], **arguments)


def _strings_in(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings_in(item)


def _is_placeholder(value: Any) -> bool:
    return isinstance(value, str) and _PLACEHOLDER.fullmatch(value) is not None


def step_notes(step: Dict[str, Any], template: Dict[str, Any], context: Dict[str, Any]) -> List[str]:
    """What the caller must know before running the step's call, one sentence each.

    Names each argument left out and what that does, each value to ask the user for,
    and each value an earlier step's result provides.
    """
    arguments = list(_strings_in(step["arguments"]))
    defaults = template.get("optional_context", {})
    used = dict.fromkeys(field for text in arguments for field in _WHOLE_FIELD.findall(text))
    absent = [field for field in used if field in defaults and context.get(field) is None]
    notes = [_LEFT_OUT_NOTES[field] for field in absent if defaults[field] is None]
    to_ask = [defaults[field] for field in absent if _is_placeholder(defaults[field])]
    from_earlier_steps = list(dict.fromkeys(text for text in arguments if _is_placeholder(text)))
    supply = []
    if to_ask:
        supply.append(f"ask the user for {_and_list(to_ask)}")
    if from_earlier_steps:
        supply.append(f"take {_and_list(from_earlier_steps)} from that step's result")
    if supply:
        notes.append(
            "The values in angle brackets are not values to send: before running the call, "
            f"{' and '.join(supply)}."
        )
    return notes


def step_guidance(step: Dict[str, Any], call: str, notes: List[str]) -> str:
    """The step's purpose and the call to run, followed by its notes."""
    lead = f"{step['purpose']}: run {call}"
    return " ".join([f"{lead}.", *notes]) if notes else lead


def _and_list(items: List[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _customer_onboarding() -> Dict[str, Any]:
    return {
        "name": "Customer Onboarding",
        "description": "Complete customer setup workflow",
        "steps": [
            _step(
                "manage_customers",
                "create",
                "Create the customer's organization",
                resource_type="organizations",
                organization_data={"name": "{organization_name}"},
            ),
            _step(
                "manage_customers",
                "create",
                "Create the subscriber who will use the product, in that organization",
                resource_type="subscribers",
                subscriber_data={
                    "email": "{customer_email}",
                    "organizationIds": ["<organization id from step 1>"],
                },
            ),
            _step(
                "manage_subscriptions",
                "create",
                "Subscribe the customer to a product so usage is billed",
                subscription_data={
                    "name": "{organization_name} subscription",
                    "product_id": "{product_id}",
                    "clientEmailAddress": "{customer_email}",
                },
            ),
            _step(
                "manage_alerts",
                "create",
                "Alert when this organization's monthly cost passes its budget",
                anomaly_data={
                    "name": "{organization_name} monthly budget",
                    "alertType": "CUMULATIVE_USAGE",
                    "metricType": "TOTAL_COST",
                    "threshold": "{monthly_budget}",
                    "periodDuration": "MONTHLY",
                    "filters": [
                        {
                            "dimension": "ORGANIZATION",
                            "operator": "IS",
                            "value": "{organization_name}",
                        }
                    ],
                },
                email="{alert_email}",
            ),
        ],
        "required_context": ["customer_email", "organization_name"],
        "optional_context": {
            "product_id": "<product id>",
            "monthly_budget": "<monthly budget in USD>",
            "alert_email": None,
        },
    }


def _product_setup() -> Dict[str, Any]:
    return {
        "name": "Product Setup",
        "description": "Product creation and configuration workflow",
        "steps": [
            _step(
                "manage_products",
                "clarify_pricing",
                "Check how the pricing model maps to a plan. The plan in the next steps "
                "is a flat monthly fee; replace its tiers when the pricing model is usage based",
                text="{pricing_model}",
            ),
            _step(
                "manage_products",
                "validate",
                "Check the product the way create will, without creating it",
                product_data=_invoiced_product(),
            ),
            _step(
                "manage_products",
                "create",
                "Create the product",
                product_data=_invoiced_product(),
            ),
            _step(
                "manage_usage_meters",
                "create",
                "Create a usage meter that records the product's usage, for a usage-based "
                "plan to rate by",
                element_data={"name": "{meter_name}", "type": "NUMBER"},
            ),
        ],
        "required_context": ["product_name", "pricing_model"],
        "optional_context": {
            "product_description": "<product description>",
            "monthly_price": "<monthly price in USD>",
            "meter_name": "<meter name>",
        },
    }


def _alert_configuration() -> Dict[str, Any]:
    return {
        "name": "Alert Configuration",
        "description": "Alert setup and testing workflow",
        "steps": [
            _step(
                "manage_alerts",
                "validate",
                "Check the alert the way create will, without creating it",
                anomaly_data=_alert(),
                email="{alert_email}",
            ),
            _step(
                "manage_alerts",
                "create",
                "Create the alert",
                anomaly_data=_alert(),
                email="{alert_email}",
            ),
            _step(
                "manage_alerts",
                "get",
                "Read the created alert back",
                anomaly_id="<alert id from step 2>",
            ),
            _step(
                "manage_alerts",
                "enable",
                "Make sure the alert is enabled",
                anomaly_id="<alert id from step 2>",
            ),
        ],
        "required_context": ["alert_type", "metric_name"],
        "optional_context": {
            "alert_name": "<alert name>",
            "threshold": "<threshold>",
            "operator_type": "GREATER_THAN",
            "alert_email": None,
        },
    }


def _subscription_setup() -> Dict[str, Any]:
    return {
        "name": "Subscription Setup",
        "description": "Complete subscription creation workflow",
        "steps": [
            _step(
                "manage_subscriptions",
                "validate_product_for_subscription",
                "Check that the product can be subscribed to",
                product_id="{product_id}",
            ),
            _step(
                "manage_customers",
                "lookup_subscriber",
                "Check that the customer exists as a subscriber",
                email="{customer_email}",
            ),
            _step(
                "manage_subscriptions",
                "create",
                "Create the subscription",
                subscription_data={
                    "name": "{subscription_name}",
                    "product_id": "{product_id}",
                    "clientEmailAddress": "{customer_email}",
                },
            ),
            _step(
                "manage_subscriptions",
                "get",
                "Read the subscription back",
                subscription_id="<subscription id from step 3>",
            ),
        ],
        "required_context": ["product_id", "customer_email"],
        "optional_context": {"subscription_name": "<subscription name>"},
    }


def build_workflow_templates() -> Dict[str, Dict[str, Any]]:
    """A fresh copy of every built-in template."""
    return {
        "customer_onboarding": _customer_onboarding(),
        "product_setup": _product_setup(),
        "alert_configuration": _alert_configuration(),
        "subscription_setup": _subscription_setup(),
    }
