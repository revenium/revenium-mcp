"""Alert and anomaly schema discovery for MCP tools.

This module provides schema discovery, examples, and validation
specifically for alert and anomaly management functionality.
"""

from typing import Any, Dict, List, Optional

from loguru import logger

from ..alert_metrics import (
    QUALITY_RATE,
    QUALITY_RATE_PREREQUISITES,
    QUALITY_RATE_SUMMARY,
    bucket_metrics,
    quick_reference_metrics,
)
from ..alert_operators import (
    ACCEPTED_OPERATORS,
    CHANGE_OPERATORS,
    COMPARISON_OPERATORS,
    FILTER_IN_OPERATOR_NOTE,
    FILTER_LIST_OPERATOR,
    FILTER_OPERATORS,
)
from ..alerts.update_fidelity import (
    DEPARTMENT_INCLUDE_DESCENDANTS_DEFAULT,
    MODEL_MAKER_CALLER_OPERATORS,
    MODEL_MAKER_FILTER_NOTE,
    advertised_metric_types,
    tool_dimension_note,
    tool_metric_guidance,
)
from .discovery_engine import BaseSchemaDiscovery


async def get_alert_metrics_capabilities(ucm_helper=None) -> Dict[str, Any]:
    """Get alert metrics capabilities with UCM integration and API-verified fallback.

    This function implements the single source of truth pattern for alert metrics,
    following the MCP tool architecture guide. It tries UCM first for dynamic
    API-verified metrics, then falls back to the user-validated MetricType enum.

    Args:
        ucm_helper: Optional UCM helper for dynamic capability retrieval

    Returns:
        Dictionary containing categorized metrics and flat list
    """
    # Try UCM integration first for dynamic API-verified metrics
    if ucm_helper:
        try:
            logger.debug("Alert metrics: Attempting UCM capability retrieval")
            ucm_capabilities = await ucm_helper.ucm.get_capabilities("alerts")
            if ucm_capabilities and "metrics" in ucm_capabilities:
                logger.info("Alert metrics: Using UCM-verified metrics")
                return ucm_capabilities["metrics"]
        except Exception as e:
            logger.debug(f"Alert metrics: UCM retrieval failed, using fallback: {e}")
            logger.warning("Failed to get metrics capabilities from UCM, using static fallback")

    # Fallback to user-validated MetricType enum (single source of truth)
    logger.debug("Alert metrics: Using MetricType enum fallback")
    all_metrics = advertised_metric_types()

    # Grouped by the explicit mapping in revenium_mcp_server.alert_metrics rather than
    # by substring, which listed ERROR_RATE under performance and quality at once and
    # would file QUALITY_RATE under performance (BACK-3103).
    return {
        **bucket_metrics(all_metrics),
        "all": all_metrics,
    }


def _tool_filter_description() -> str:
    guidance = tool_metric_guidance()
    rules = f" {guidance.note}" if guidance else ""
    return f"Filter by the tool's toolId, as the tool registry lists it. {tool_dimension_note()}{rules}"


class AlertSchemaDiscovery(BaseSchemaDiscovery):
    """Alert and anomaly specific schema discovery."""

    def get_capabilities(self) -> Dict[str, Any]:
        """Get alert and anomaly capabilities using single source of truth.

        Returns:
            Capabilities dictionary for alerts and anomalies with user-validated metrics
        """
        from ..alerts.alert_periods import accepted_period_durations  # noqa: PLC0415

        # Get metrics from single source of truth (MetricType enum)
        all_metrics = advertised_metric_types()

        # Grouped by the explicit mapping in revenium_mcp_server.alert_metrics
        # (BACK-3103), not by substring.
        return {
            "alert_types": ["THRESHOLD", "CUMULATIVE_USAGE", "RELATIVE_CHANGE"],
            "metrics": {
                **bucket_metrics(all_metrics),
                "all": all_metrics,
            },
            "quality_rate": {
                "metric": QUALITY_RATE,
                "summary": QUALITY_RATE_SUMMARY,
                "prerequisites": list(QUALITY_RATE_PREREQUISITES),
            },
            # Threshold and relative-change operators mirror the platform's
            # accepted sets. The string and equality entries below are *filter*
            # operators (a dimension against a value), a different vocabulary that
            # has nothing to do with operatorType.
            "operators": {
                "threshold_operators": list(COMPARISON_OPERATORS),
                "relative_change_operators": list(CHANGE_OPERATORS),
                "string_operators": ["CONTAINS", "STARTS_WITH", "ENDS_WITH"],
                "equality_operators": ["EQUALS", "NOT_EQUALS"],
                # IN stays OUT of every list here, "all" included: this map feeds
                # the detection-rule operatorType field mapping, and the platform
                # refuses IN as an operatorType. The filter vocabulary is published
                # under its own key below.
                "all": list(ACCEPTED_OPERATORS)
                + [
                    "CONTAINS",
                    "STARTS_WITH",
                    "ENDS_WITH",
                    "EQUALS",
                    "NOT_EQUALS",
                ],
            },
            # The filter vocabulary, kept apart from the operatorType lists above.
            "filter_operators": list(FILTER_OPERATORS),
            "filter_row_shape": FILTER_IN_OPERATOR_NOTE,
            "time_periods": {
                "period_duration": list(accepted_period_durations()),
                "trigger_after_persists_duration": [
                    "FIVE_MINUTES",
                    "TEN_MINUTES",
                    "FIFTEEN_MINUTES",
                    "THIRTY_MINUTES",
                    "ONE_HOUR",
                    "TWO_HOURS",
                    "SIX_HOURS",
                    "TWELVE_HOURS",
                    "ONE_DAY",
                    "THREE_DAYS",
                    "SEVEN_DAYS",
                    "FOURTEEN_DAYS",
                    "THIRTY_DAYS",
                ],
                "comparison_period": [
                    "ONE_DAY",
                    "THREE_DAYS",
                    "SEVEN_DAYS",
                    "FOURTEEN_DAYS",
                    "THIRTY_DAYS",
                ],
                "tracking_period": ["DAILY", "WEEKLY", "MONTHLY", "QUARTERLY"],
            },
            # DEPARTMENT takes a single IS row, on its own or with groupBy SUBSCRIBER, or a groupBy
            # with no filters, on a total-cost budget alert only; the platform refuses it anywhere
            # else (see DEPARTMENT_DIMENSION_SCOPE_NOTE in
            # tools_decomposed/cost_controls_management.py).
            "filter_dimensions": {
                "DEPARTMENT": {
                    "description": (
                        "Filter by one department; on an alert, only on a total-cost budget, "
                        "on its own or split per person (groupBy SUBSCRIBER)"
                    ),
                    "operators": ["EQUALS"],
                    "example": (
                        "4127 (numeric department id; includeDescendants: "
                        f"{DEPARTMENT_INCLUDE_DESCENDANTS_DEFAULT})"
                    ),
                },
                "ORGANIZATION": {
                    "description": "Filter by customer/business organization",
                    "operators": ["CONTAINS", "EQUALS", "NOT_EQUALS", FILTER_LIST_OPERATOR],
                    "example": "acme corp",
                },
                "CREDENTIAL": {
                    "description": "Filter by API key/credential name",
                    "operators": ["CONTAINS", "EQUALS", "NOT_EQUALS", FILTER_LIST_OPERATOR],
                    "example": "production-api-key",
                },
                "PRODUCT": {
                    "description": "Filter by product name",
                    "operators": ["CONTAINS", "EQUALS", "NOT_EQUALS", FILTER_LIST_OPERATOR],
                    "example": "AI API Service",
                },
                "MODEL": {
                    "description": "Filter by AI model name",
                    "operators": ["CONTAINS", "EQUALS", "NOT_EQUALS", FILTER_LIST_OPERATOR],
                    "example": "gpt-4",
                },
                "PROVIDER": {
                    "description": "Filter by AI provider",
                    "operators": ["CONTAINS", "EQUALS", "NOT_EQUALS", FILTER_LIST_OPERATOR],
                    "example": "openai",
                },
                "AGENT": {
                    "description": "Filter by agent/user",
                    "operators": ["CONTAINS", "EQUALS", "NOT_EQUALS", FILTER_LIST_OPERATOR],
                    "example": "support-agent",
                },
                "SUBSCRIBER": {
                    "description": "Filter by subscriber name or email",
                    "operators": ["CONTAINS", "EQUALS", "NOT_EQUALS", FILTER_LIST_OPERATOR],
                    "example": "john.doe@company.com",
                },
                "MODEL_MAKER": {
                    "description": (
                        f"Filter by the company that makes the model. {MODEL_MAKER_FILTER_NOTE}"
                    ),
                    "operators": list(MODEL_MAKER_CALLER_OPERATORS),
                    "example": "anthropic",
                },
                "TOOL": {
                    "description": _tool_filter_description(),
                    "operators": ["CONTAINS", "EQUALS", "NOT_EQUALS", FILTER_LIST_OPERATOR],
                    "example": "web_search",
                },
            },
            "schema": {
                "anomaly_data": {
                    "required": ["name", "alertType", "detection_rules"],
                    "optional": ["description", "enabled", "notificationAddresses", "filters"],
                    "detection_rule_schema": {
                        "required": ["rule_type", "metric", "operator", "value"],
                        "optional": ["time_window", "filters", "group_by", "isPercentage"],
                    },
                }
            },
        }

    def get_examples(self, example_type: Optional[str] = None) -> Dict[str, Any]:
        """Get alert and anomaly examples.

        Args:
            example_type: Optional filter for specific example types

        Returns:
            Examples dictionary
        """
        examples = [
            {
                "name": "High Cost Per Transaction Alert",
                "type": "threshold_cost",
                "description": "Triggers when cost per transaction exceeds threshold",
                "use_case": "Monitor API costs to prevent budget overruns",
                "template": {
                    "name": "High Cost Alert",
                    "alertType": "THRESHOLD",
                    "description": "Alert when cost per transaction is too high",
                    "enabled": True,
                    "detection_rules": [
                        {
                            "rule_type": "THRESHOLD",
                            "metric": "COST_PER_TRANSACTION",
                            "operator": "GREATER_THAN_OR_EQUAL_TO",
                            "value": 0.50,
                            "time_window": "5m",
                        }
                    ],
                    "notificationAddresses": ["admin@company.com"],
                },
            },
            {
                "name": "Token Usage Monitoring",
                "type": "threshold_tokens",
                "description": "Monitor token consumption rates",
                "use_case": "Prevent excessive token usage",
                "template": {
                    "name": "High Token Usage",
                    "alertType": "THRESHOLD",
                    "description": "Alert when token usage is high",
                    "enabled": True,
                    "detection_rules": [
                        {
                            "rule_type": "THRESHOLD",
                            "metric": "TOKENS_PER_MINUTE",
                            "operator": "GREATER_THAN",
                            "value": 1000,
                            "time_window": "1m",
                        }
                    ],
                },
            },
            {
                "name": "Monthly Budget Alert",
                "type": "cumulative_cost",
                "description": "Track cumulative spending over time periods",
                "use_case": "Monthly budget monitoring",
                "template": {
                    "name": "Monthly Budget Alert",
                    "alertType": "CUMULATIVE_USAGE",
                    "description": "Alert when monthly spending exceeds budget",
                    "enabled": True,
                    "detection_rules": [
                        {
                            "rule_type": "CUMULATIVE_USAGE",
                            "metric": "TOTAL_COST",
                            "operator": "GREATER_THAN_OR_EQUAL_TO",
                            "value": 1000.00,
                            "time_window": "monthly",
                        }
                    ],
                    "notificationAddresses": ["billing@company.com"],
                },
            },
            {
                "name": "Error Rate Monitoring",
                "type": "threshold_quality",
                "description": "Monitor API error rates",
                "use_case": "Service quality monitoring",
                "template": {
                    "name": "High Error Rate",
                    "alertType": "THRESHOLD",
                    "description": "Alert when error rate exceeds threshold",
                    "enabled": True,
                    "detection_rules": [
                        {
                            "rule_type": "THRESHOLD",
                            "metric": "ERROR_RATE",
                            "operator": "GREATER_THAN",
                            "value": 5.0,
                            "time_window": "5m",
                            "isPercentage": True,
                        }
                    ],
                },
            },
        ]

        if example_type:
            filtered_examples = [ex for ex in examples if ex.get("type") == example_type]
            return {"examples": filtered_examples}

        return {"examples": examples}

    def validate_configuration(
        self, config_data: Dict[str, Any], dry_run: bool = True
    ) -> Dict[str, Any]:
        """Validate alert/anomaly configuration.

        Args:
            config_data: Configuration data to validate
            dry_run: Whether this is a dry run validation

        Returns:
            Validation results
        """
        validation_result = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "suggestions": [],
            "dry_run": dry_run,
        }

        # Check required fields
        required_fields = ["name", "alertType"]
        for field in required_fields:
            if field not in config_data:
                validation_result["valid"] = False
                validation_result["errors"].append(
                    {
                        "field": field,
                        "error": f"Required field '{field}' is missing",
                        "suggestion": f"Add '{field}' field to your configuration",
                    }
                )

        # Validate detection rules if present
        if "detection_rules" in config_data:
            for i, rule in enumerate(config_data["detection_rules"]):
                rule_validation = self._validate_detection_rule(rule, i)
                if not rule_validation["valid"]:
                    validation_result["valid"] = False
                    validation_result["errors"].extend(rule_validation["errors"])
                validation_result["warnings"].extend(rule_validation.get("warnings", []))
                validation_result["suggestions"].extend(rule_validation.get("suggestions", []))

        # Add suggestions for improvement
        if validation_result["valid"]:
            validation_result["suggestions"].append(
                {
                    "type": "optimization",
                    "message": "Configuration is valid and ready for creation",
                    "next_steps": [
                        "Use 'create' action to create this anomaly",
                        "Consider adding filters for more specific monitoring",
                    ],
                }
            )

        return validation_result

    def _validate_detection_rule(self, rule: Dict[str, Any], rule_index: int) -> Dict[str, Any]:
        """Validate a single detection rule."""
        result = {"valid": True, "errors": [], "warnings": [], "suggestions": []}

        # Check required fields
        required_fields = ["rule_type", "metric", "operator", "value"]
        for field in required_fields:
            if field not in rule:
                result["valid"] = False
                result["errors"].append(
                    {
                        "field": f"detection_rules[{rule_index}].{field}",
                        "error": f"Required field '{field}' is missing in detection rule {rule_index}",
                        "valid_values": self._get_valid_values_for_field(field),
                    }
                )

        # Validate specific field values
        capabilities = self.get_capabilities()

        if "rule_type" in rule:
            valid_types = ["THRESHOLD", "CUMULATIVE_USAGE", "RELATIVE_CHANGE"]
            if rule["rule_type"] not in valid_types:
                result["valid"] = False
                result["errors"].append(
                    {
                        "field": f"detection_rules[{rule_index}].rule_type",
                        "error": f"Invalid rule type: {rule['rule_type']}",
                        "valid_values": valid_types,
                        "suggestion": f"Use one of: {', '.join(valid_types)}",
                    }
                )

        if "metric" in rule:
            valid_metrics = capabilities["metrics"]["all"]
            if rule["metric"] not in valid_metrics:
                result["valid"] = False
                result["errors"].append(
                    {
                        "field": f"detection_rules[{rule_index}].metric",
                        "error": f"Invalid metric: {rule['metric']}",
                        "valid_values": valid_metrics,
                        "suggestion": "See capabilities for categorized metric options",
                    }
                )

        if "operator" in rule:
            valid_operators = capabilities["operators"]["all"]
            if rule["operator"] not in valid_operators:
                result["valid"] = False
                result["errors"].append(
                    {
                        "field": f"detection_rules[{rule_index}].operator",
                        "error": f"Invalid operator: {rule['operator']}",
                        "valid_values": valid_operators,
                        "suggestion": "Use operators like 'GREATER_THAN', 'LESS_THAN', 'CONTAINS', etc.",
                    }
                )

        return result

    def _get_valid_values_for_field(self, field: str) -> List[str]:
        """Get valid values for a specific field."""
        capabilities = self.get_capabilities()
        field_mappings = {
            "rule_type": ["THRESHOLD", "CUMULATIVE_USAGE", "RELATIVE_CHANGE"],
            "metric": capabilities["metrics"]["all"],
            "operator": capabilities["operators"]["all"],
        }
        return field_mappings.get(field, [])

    def _build_quick_reference(self, capabilities: Dict[str, Any]) -> Dict[str, Any]:
        """Build quick reference for alerts."""
        return {
            "alert_types": capabilities.get("alert_types", []),
            "available_metrics": quick_reference_metrics(capabilities["metrics"]),
            "operators": {
                "threshold": capabilities["operators"]["threshold_operators"],
                "relative_change": capabilities["operators"]["relative_change_operators"],
                "string": capabilities["operators"]["string_operators"],
            },
            "filter_operators": capabilities.get("filter_operators", list(FILTER_OPERATORS)),
            "time_periods": {
                "check_every": capabilities["time_periods"]["period_duration"],
                "trigger_after": capabilities["time_periods"]["trigger_after_persists_duration"],
                "compare_to": capabilities["time_periods"]["comparison_period"],
            },
            "filter_dimensions": list(capabilities.get("filter_dimensions", {}).keys()),
            "filter_row_shape": FILTER_IN_OPERATOR_NOTE,
        }

    def _build_common_patterns(self, capabilities: Dict[str, Any]) -> Dict[str, Any]:
        """Build common patterns for alerts using dynamic metrics."""
        # Get metrics dynamically from capabilities
        all_metrics = capabilities.get("metrics", {}).get(
            "all", advertised_metric_types()
        )
        buckets = bucket_metrics(all_metrics)
        cost_metrics = buckets["cost_metrics"]
        token_metrics = buckets["token_metrics"]
        performance_metrics = buckets["performance_metrics"]

        patterns: Dict[str, Any] = {
            "cost_monitoring": {
                "metrics": cost_metrics,
                "operators": ["GREATER_THAN", "GREATER_THAN_OR_EQUAL_TO"],
                "typical_values": "0.01 to 100.00 (dollars)",
            },
            "performance_monitoring": {
                "metrics": performance_metrics,
                "operators": ["GREATER_THAN", "LESS_THAN"],
                "typical_values": "Depends on metric (rates: 1-1000, error_rate: 1-10%)",
            },
            "usage_monitoring": {
                "metrics": token_metrics,
                "operators": ["GREATER_THAN", "GREATER_THAN_OR_EQUAL_TO"],
                "typical_values": "100 to 100000 (tokens)",
            },
            "cumulative_usage_monitoring": {
                "metrics": cost_metrics + token_metrics,  # Dynamic combination
                "operators": ["GREATER_THAN_OR_EQUAL_TO", "GREATER_THAN"],
                "typical_values": "Budget limits: $100-$50000, Tokens: 100K-10M, Requests: 1K-100K",
                "time_periods": ["daily", "weekly", "monthly", "quarterly"],
                "description": "Monitor cumulative usage over calendar periods",
            },
        }
        tool_guidance = tool_metric_guidance()
        if tool_guidance:
            patterns["tool_usage_monitoring"] = {
                **tool_guidance.usage_pattern,
                "metrics": buckets["tool_metrics"],
            }
        return patterns
