"""The alert-rule list's ``metricType`` narrowing.

AIAnomalyController.listFiltered declares it from hypercurrent release/v2.29.0 and
refuses a lower-case metric name with 400, so the name is sent upper-cased. An older
release ignores the parameter and answers every rule, which the list then says.
"""

from typing import Any, Dict, List, Mapping

from ..common.creator_filter import NAME_SEARCH_NARROWING
from ..common.validation import sent_text_filter

RULE_METRIC_FILTER_KEY = "metric_type"
RULE_METRIC_PARAMETER = "metricType"
RULE_METRIC_FILTER_FIELD = f"filters.{RULE_METRIC_FILTER_KEY}"

RULE_METRIC_FILTER_NOTE = (
    f"{RULE_METRIC_FILTER_KEY} lists only the rules on one metric, such as TOTAL_COST; the "
    "name is sent upper-cased, and the platform refuses one it does not have, naming the "
    "accepted metrics."
)

RULE_LIST_NARROWING: Mapping[str, str] = {
    **NAME_SEARCH_NARROWING,
    RULE_METRIC_PARAMETER: RULE_METRIC_FILTER_KEY,
}


def upper_cased_rule_metric(raw_filters: Any, filters: Dict[str, Any]) -> Dict[str, Any]:
    """The rule list filters with the metric the caller sent checked and upper-cased."""
    metric = sent_text_filter(
        raw_filters,
        filters,
        RULE_METRIC_FILTER_KEY,
        RULE_METRIC_PARAMETER,
        takes="one metric name, such as TOTAL_COST",
        as_sent=_upper_cased,
    )
    if metric is None:
        return filters
    return {**filters, RULE_METRIC_PARAMETER: metric}


def _upper_cased(metric: str) -> str:
    return metric.strip().upper()


def metric_filter_ignored(metric: Any, rules: List[Dict[str, Any]]) -> bool:
    """Whether a rule on another metric came back, which proves the platform skipped the filter."""
    if not isinstance(metric, str) or not metric.strip():
        return False
    wanted = metric.strip().upper()
    return any(
        isinstance(rule.get("metricType"), str) and rule["metricType"].upper() != wanted
        for rule in rules
    )
