"""Read a subscription as the platform stores it now, for an update to merge onto.

The platform answers GET /profitstream/v2/api/subscriptions/{id} from a cache its
update and delete do not clear (BACK-7679), so for minutes after a write that read
returns the record from before it, and an update merged onto it puts those earlier
values back. The list route reads the stored records, so the subscription's list
row, found by searching the values the single read shows, is the record to merge
onto when it is whole. When the list cannot give a whole row, the update merges
onto the single read alone, as it did before. A rate limit met while reading the
list is the exception: the client then holds every call with the key for the
stated wait, the update's own write included, as it does after any rate limit.
"""

import asyncio
import time
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Protocol

from loguru import logger

from . import partial_update_handler
from .partial_update_handler import FieldTransformers, StoredRecord
from .platform_paging import PLATFORM_MAX_PAGE_SIZE, is_last_page, listed_rows

SEARCH_MAX_PAGES_PER_TERM = 5
SEARCH_MAX_LIST_PAGES = 8
SEARCH_TIME_LIMIT_SECONDS = 10.0
# The handler gives the single read and the search one UPDATE_CALL_TIMEOUT_SECONDS
# together; the search ends this far ahead of it, so it falls back rather than
# letting the handler time the update out.
SEARCH_DEADLINE_MARGIN_SECONDS = 1.0

Transformations = Mapping[str, Mapping[str, Callable[[Any], Any]]]


class SubscriptionReads(Protocol):
    async def get_subscription_by_id(self, subscription_id: str) -> Dict[str, Any]: ...

    async def get_subscriptions(
        self, page: int = 0, size: int = 20, **filters: Any
    ) -> Dict[str, Any]: ...


class _NoWholeRow(Exception):
    """Why the list did not give the subscription's whole stored record, in words fit for a log."""


class _Search(NamedTuple):
    row: Optional[Dict[str, Any]]
    pages_read: int
    reached_last_page: bool = False


def search_terms(single_read: Mapping[str, Any]) -> List[str]:
    """The values the platform's list search matches that the single read carries, most specific first.

    The search matches the subscription name, the subscriber's email and the
    product and customer organization names, so a write that changed one of them
    is still found through another.
    """
    candidates = (
        single_read.get("name"),
        single_read.get("subscriberEmail"),
        single_read.get("clientEmailAddress"),
        FieldTransformers.extract_label(single_read.get("client")),
        FieldTransformers.extract_label(single_read.get("product")),
        FieldTransformers.extract_label(single_read.get("organization")),
    )
    terms: List[str] = []
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip() and candidate not in terms:
            terms.append(candidate)
    return terms


async def read_current_subscription(
    client: SubscriptionReads, subscription_id: str, *, field_transformations: Transformations
) -> Dict[str, Any]:
    """The subscription's list row as a ``StoredRecord`` when it is whole, otherwise the single read alone.

    The single read runs first, so a subscription that does not exist fails the
    way get does, and it supplies the search terms. ``field_transformations`` are
    the update config's own, which derive request values from the record read.
    Each reason the list gives no whole row is logged and the single read is
    returned, a failed list call included.
    """
    read_started = time.monotonic()
    single_read = await client.get_subscription_by_id(subscription_id)
    if not single_read:
        return single_read
    time_limit = _search_time_limit(read_started)
    try:
        row = await asyncio.wait_for(
            _listed_row(client, subscription_id, search_terms(single_read)), timeout=time_limit
        )
        _require_whole(row, single_read, field_transformations)
    except _NoWholeRow as reason:
        return _single_read_alone(subscription_id, single_read, str(reason))
    except asyncio.TimeoutError:
        return _single_read_alone(
            subscription_id,
            single_read,
            f"the list search did not finish within its {time_limit:.1f} second limit",
        )
    return StoredRecord(row, lagging_read=single_read)


def _search_time_limit(read_started: float) -> float:
    left_of_the_read = (
        partial_update_handler.UPDATE_CALL_TIMEOUT_SECONDS
        - SEARCH_DEADLINE_MARGIN_SECONDS
        - (time.monotonic() - read_started)
    )
    return max(0.0, min(SEARCH_TIME_LIMIT_SECONDS, left_of_the_read))


def _single_read_alone(
    subscription_id: str, single_read: Dict[str, Any], reason: str
) -> Dict[str, Any]:
    logger.warning(
        f"Subscription {subscription_id} update builds on the single read, which can lag "
        f"recent updates, because {reason}"
    )
    return single_read


async def _listed_row(
    client: SubscriptionReads, subscription_id: str, terms: List[str]
) -> Dict[str, Any]:
    if not terms:
        raise _NoWholeRow(
            "the single read has no name, email, product or organization to search the list by"
        )
    pages_left = SEARCH_MAX_LIST_PAGES
    stopped_short = False
    for term in terms:
        if pages_left == 0:
            stopped_short = True
            break
        search = await _search(
            client, subscription_id, term, min(SEARCH_MAX_PAGES_PER_TERM, pages_left)
        )
        if search.row is not None:
            return search.row
        pages_left -= search.pages_read
        stopped_short = stopped_short or not search.reached_last_page
    if stopped_short:
        raise _NoWholeRow("the list search reached its page limit without finding it")
    raise _NoWholeRow("the subscription list did not show it")


async def _search(
    client: SubscriptionReads, subscription_id: str, term: str, max_pages: int
) -> _Search:
    for page in range(max_pages):
        try:
            response = await client.get_subscriptions(
                page=page, size=PLATFORM_MAX_PAGE_SIZE, query=term
            )
        except Exception as error:
            raise _NoWholeRow(f"a list call failed ({type(error).__name__})") from error
        rows = listed_rows(response) if isinstance(response, Mapping) else None
        if rows is None:
            raise _NoWholeRow("the list answered in a shape this server does not read")
        match = next((row for row in rows if row.get("id") == subscription_id), None)
        if match is not None:
            return _Search(match, page + 1)
        if is_last_page(response, page, len(rows), PLATFORM_MAX_PAGE_SIZE):
            return _Search(None, page + 1, reached_last_page=True)
    return _Search(None, max_pages)


def _require_whole(
    row: Mapping[str, Any], single_read: Mapping[str, Any], transformations: Transformations
) -> None:
    """Raise for a row lacking a key of the single read, or a value the update derives from the read but not from the row.

    Each value derived from the row must be a non-blank string, as the
    platform's ids and labels are. A reference must give one where the single
    read's does, and a link list must be an array giving one for each of its
    own entries, since the update resends the list as ids and a link left out of
    them is unlinked. The contract allows a null link list without saying it
    means no links, so a null one gives no whole row either.
    """
    missing = single_read.keys() - row.keys()
    if missing:
        raise _NoWholeRow(f"its list row lacks {sorted(missing)}")
    for source, targets in transformations.items():
        for target, derive in targets.items():
            if not _derives_all_the_read_does(derive, row.get(source), single_read.get(source)):
                raise _NoWholeRow(
                    f"its list row does not give the {target} the update derives from {source}"
                )


def _derives_all_the_read_does(
    derive: Callable[[Any], Any], listed: Any, single_read_value: Any
) -> bool:
    from_read = derive(single_read_value)
    from_row = derive(listed)
    if isinstance(from_read, list):
        return (
            isinstance(listed, list)
            and isinstance(from_row, list)
            and len(_given(from_row)) == len(listed)
        )
    if from_row is None:
        return not _gives(from_read)
    return _gives(from_row)


def _given(values: List[Any]) -> List[Any]:
    return [value for value in values if _gives(value)]


def _gives(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())
