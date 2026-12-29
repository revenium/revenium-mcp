"""The fields a platform resource has, read off the generated contract, and the refusal of any other.

The platform ignores a body key it does not know and still answers the write
with success, so a misspelled or snake_case key reaches the caller as a change
that was never kept (BACK-6964). A write tool declares one ``ResourceFields``
per resource it writes and refuses the rest before any request.
"""

from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from types import MappingProxyType
from typing import Any, FrozenSet, Mapping, Optional, Tuple, get_args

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


@lru_cache(maxsize=None)
def contract_enum_values(model_name: str, field_name: str) -> Tuple[str, ...]:
    """The values a generated hypercurrent model's enum field takes, in the contract's order."""
    from ..generated import hypercurrent_models  # noqa: PLC0415

    annotation = getattr(hypercurrent_models, model_name).model_fields[field_name].annotation
    for candidate in (annotation, *get_args(annotation)):
        if isinstance(candidate, type) and issubclass(candidate, Enum):
            return tuple(str(member.value) for member in candidate)
    raise RuntimeError(
        f"{model_name}.{field_name} is no longer an enum in the generated models; refresh "
        "specs/openapi/hypercurrent.json and the generated models."
    )


@dataclass(frozen=True)
class ResourceFields:
    """One platform resource's body fields.

    ``resource`` names it with its article ("an organization"), as the refusal
    reads. ``contract_model`` is the generated model of the request body.
    ``contract_omits`` holds the fields the platform's resource has that the
    generated model does not list: newer than the committed snapshot, or hidden
    from the published contract, which no snapshot will ever list. A record read
    back carries them, so a record sent back whole must pass; each caller says
    why next to it. ``tool_aliases`` maps a key the tool takes in place of a
    platform field to the field it is sent as (``url`` to a source's
    ``resource``); an alias of a field the resource does not have is refused
    like any other key, and a suggestion names the platform's spelling. The
    aliases are copied into a read-only mapping, so a declaration made from a
    shared table keeps what it was given, and they stay out of the hash.
    """

    resource: str
    contract_model: str
    contract_omits: Tuple[str, ...] = ()
    tool_aliases: Mapping[str, str] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tool_aliases", MappingProxyType(dict(self.tool_aliases)))

    def platform_fields(self) -> FrozenSet[str]:
        return contract_fields(self.contract_model) | frozenset(self.contract_omits)

    def known(self) -> FrozenSet[str]:
        platform = self.platform_fields()
        aliases = {alias for alias, sent_as in self.tool_aliases.items() if sent_as in platform}
        return platform | aliases

    def refuse_unknown(self, data: Any, *, container: Optional[str] = None) -> None:
        """Refuse every key of ``data`` the resource does not have; a non-object is the caller's to refuse."""
        if not isinstance(data, dict):
            return
        known = self.known()
        refuse_unknown_fields(
            [key for key in data if key not in known],
            self.resource,
            sorted(self.platform_fields()),
            container=container,
        )
