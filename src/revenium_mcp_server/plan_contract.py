"""Product plan values read off the generated platform contract."""

from functools import lru_cache
from typing import Tuple

from .common.resource_fields import contract_enum_values


@lru_cache(maxsize=1)
def platform_plan_currencies() -> Tuple[str, ...]:
    """Plan currencies in the order the platform lists them when it refuses one."""
    return contract_enum_values("Plan", "currency")
