"""Alert metrics capabilities for MCP tools."""

from typing import Any, Dict

from loguru import logger

from ..alert_metrics import bucket_metrics
from ..alerts.update_fidelity import advertised_metric_types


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
