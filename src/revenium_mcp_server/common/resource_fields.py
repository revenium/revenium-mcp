"""The fields a platform resource has, read off the generated contract, and the refusal of any other.

The platform ignores a body key it does not know and still answers the write
with success, so a misspelled or snake_case key reaches the caller as a change
that was never kept (BACK-6964). A write tool declares one ``ResourceFields``
per resource it writes and refuses the rest before any request.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, FrozenSet, Optional, Tuple

from .unknown_arguments import refuse_unknown_fields

UNKNOWN_FIELDS_NOTE = (
    "A key the resource does not have, a snake_case spelling of a camelCase field "
    "included (billing_email for billingEmail), is refused before anything is sent, "
    "naming the spelling the platform takes."
)


@lru_cache(maxsize=None)
def contract_fields(model_name: str) -> FrozenSet[str]:
    """The wire names of a generated hypercurrent model's properties.

    The generated module is large and nothing on the startup path needs it, so
    it is imported on the first write that asks.
    """
    from ..generated import hypercurrent_models  # noqa: PLC0415

    model = getattr(hypercurrent_models, model_name)
    return frozenset(field.alias or name for name, field in model.model_fields.items())


@dataclass(frozen=True)
class ResourceFields:
    """One platform resource's body fields.

    ``resource`` names it with its article ("an organization"), as the refusal
    reads. ``contract_model`` is the generated model of the request body.
    ``contract_omits`` holds the fields the platform's resource has that the
    generated model does not list: newer than the committed snapshot, or hidden
    from the published contract, which no snapshot will ever list. A record read
    back carries them, so a record sent back whole must pass; each caller says
    why next to it.
    """

    resource: str
    contract_model: str
    contract_omits: Tuple[str, ...] = ()

    def known(self) -> FrozenSet[str]:
        return contract_fields(self.contract_model) | frozenset(self.contract_omits)

    def refuse_unknown(self, data: Any, *, container: Optional[str] = None) -> None:
        """Refuse every key of ``data`` the resource does not have; a non-object is the caller's to refuse."""
        if not isinstance(data, dict):
            return
        known = self.known()
        refuse_unknown_fields(
            [key for key in data if key not in known],
            self.resource,
            sorted(known),
            container=container,
        )
