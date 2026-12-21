"""The Revenium platform's Spring Pageable list routes: their page size limit and how to read one page."""

from typing import Any, Dict, List, Mapping, Optional

# The platform serves at most this many rows per page on a Spring Pageable list
# route (spring.data.web.pageable.max-page-size in the hypercurrent api module's
# application.properties); dev answered size=200 and size=1000 on both log
# endpoints with 100 rows (2026-10-17). A larger size is silently clamped.
# An endpoint that enforces its own limit (the isotope insights routes, the
# provider key search, the analytics endpoints) keeps its own bound, which this
# cap moving must not change.
PLATFORM_MAX_PAGE_SIZE = 100


def page_info(response: Mapping[str, Any]) -> Mapping[str, Any]:
    """The ``page`` block of a Spring Pageable answer, or an empty one."""
    info = response.get("page")
    return info if isinstance(info, Mapping) else {}


def listed_rows(response: Mapping[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """The rows of one list page, or None when the answer is in a shape no list route uses."""
    rows = _listed(response)
    if rows is None or not all(isinstance(row, dict) for row in rows):
        return None
    return rows


def _listed(response: Mapping[str, Any]) -> Optional[List[Any]]:
    embedded = response.get("_embedded")
    if isinstance(embedded, Mapping):
        listed = [rows for rows in embedded.values() if isinstance(rows, list)]
        if listed:
            return listed[0]
    data = response.get("data")
    if isinstance(data, list):
        return data
    if page_info(response).get("totalElements") == 0:
        return []
    return None


def is_last_page(
    response: Mapping[str, Any], page: int, row_count: int, requested_size: int
) -> bool:
    """True when ``page`` is the last one, by ``totalPages`` or else by fewer rows than were asked for."""
    total_pages = page_info(response).get("totalPages")
    if isinstance(total_pages, int):
        return page + 1 >= total_pages
    return row_count < requested_size
