"""The platform's subscription list for a mock client: current records, searched the way the platform searches.

BACK-7678: a subscription update merges onto the list row, because the single
read can serve the record from before a recent write. The platform's ``query``
matches the subscription name, the subscriber's username and email, the
customer organization name and the product name, case-insensitively, as a
substring (``ProductKeySpecifications.matchesQuery`` in hypercurrent).
"""

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Union
from unittest.mock import AsyncMock

Records = Union[Iterable[Mapping[str, Any]], Callable[[], Iterable[Mapping[str, Any]]]]


def _label(reference: Any) -> Any:
    return reference.get("label") if isinstance(reference, Mapping) else None


def _searched_values(record: Mapping[str, Any]) -> List[str]:
    values = (
        record.get("name"),
        record.get("subscriberEmail"),
        record.get("clientEmailAddress"),
        _label(record.get("client")),
        _label(record.get("organization")),
        _label(record.get("product")),
    )
    return [value.lower() for value in values if isinstance(value, str)]


def matches_platform_query(record: Mapping[str, Any], query: Optional[str]) -> bool:
    if not query:
        return True
    return any(query.lower() in value for value in _searched_values(record))


def subscription_list_page(
    records: Iterable[Mapping[str, Any]],
    query: Optional[str] = None,
    without: Iterable[str] = (),
) -> Dict[str, Any]:
    """One list page of ``records`` matching ``query``, each row lacking the ``without`` keys."""
    left_out = frozenset(without)
    rows = [
        {key: value for key, value in record.items() if key not in left_out}
        for record in records
        if matches_platform_query(record, query)
    ]
    return {
        "_embedded": {"subscriptionResourceList": rows},
        "page": {"size": 100, "totalElements": len(rows), "totalPages": 1, "number": 0},
    }


def serve_subscription_list(
    client: Any, records: Records, without: Iterable[str] = ()
) -> AsyncMock:
    """Give ``client`` a ``get_subscriptions`` that answers with ``records`` as they are at each call.

    ``without`` names keys the list rows leave out, for a list narrower than the single read.
    """

    async def _list(page: int = 0, size: int = 20, **filters: Any) -> Dict[str, Any]:
        current = records() if callable(records) else records
        return subscription_list_page(
            current if page == 0 else [], filters.get("query"), without
        )

    client.get_subscriptions = AsyncMock(side_effect=_list)
    return client.get_subscriptions
