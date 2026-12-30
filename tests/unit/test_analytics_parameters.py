"""Unit tests for analytics_parameters module."""

import pytest

from src.revenium_mcp_server.analytics_parameters import (
    TimePeriod,
    AggregationType,
    ChartType,
    SortOrder,
    BaseAnalyticsParams,
    CostAnalysisParams,
    VisualizationParams,
    PaginationParams,
    AdvancedAnalyticsParams,
    AnalyticsParameterBuilder,
)


class TestEnums:
    """Tests for analytics enum types."""

    def test_time_period_values(self):
        assert TimePeriod.HOUR.value == "HOUR"
        assert TimePeriod.THIRTY_DAYS.value == "THIRTY_DAYS"
        assert TimePeriod.TWELVE_MONTHS.value == "TWELVE_MONTHS"

    def test_aggregation_type_values(self):
        assert AggregationType.TOTAL.value == "TOTAL"
        assert AggregationType.MEAN.value == "MEAN"
        assert AggregationType.MEDIAN.value == "MEDIAN"

    def test_chart_type_values(self):
        assert ChartType.BAR.value == "bar"
        assert ChartType.LINE.value == "line"
        assert ChartType.PIE.value == "pie"
        assert ChartType.AREA.value == "area"

    def test_sort_order_values(self):
        assert SortOrder.ASC.value == "asc"
        assert SortOrder.DESC.value == "desc"


class TestDataclasses:
    """Tests for analytics parameter dataclasses."""

    def test_base_analytics_params(self):
        p = BaseAnalyticsParams(action="get_costs", period=TimePeriod.THIRTY_DAYS)
        assert p.action == "get_costs"
        assert p.aggregation is None

    def test_cost_analysis_params(self):
        p = CostAnalysisParams(
            action="analyze", threshold=100.0, provider_filter="OPENAI"
        )
        assert p.threshold == 100.0
        assert p.include_details is False

    def test_visualization_params_defaults(self):
        p = VisualizationParams()
        assert p.chart_type is None
        assert p.include_chart is False
        assert p.width == 800
        assert p.height == 600

    def test_pagination_params_defaults(self):
        p = PaginationParams()
        assert p.limit is None
        assert p.offset == 0
        assert p.sort_order is None

    def test_advanced_analytics_params_defaults(self):
        p = AdvancedAnalyticsParams()
        assert p.output_format == "text"
        assert p.precision == 2
        assert p.strict_validation is True
        assert p.allow_partial_data is False
        assert p.include_summary is True


class TestAnalyticsParameterBuilder:
    """Tests for AnalyticsParameterBuilder base class."""

    def test_initial_state_no_errors(self):
        builder = AnalyticsParameterBuilder()
        assert builder.has_errors() is False
        assert builder.get_validation_errors() == []

    def test_add_error(self):
        builder = AnalyticsParameterBuilder()
        builder._add_error("Test error")
        assert builder.has_errors() is True
        assert "Test error" in builder.get_validation_errors()

    def test_validate_and_raise_with_errors(self):
        builder = AnalyticsParameterBuilder()
        builder._add_error("Error 1")
        builder._add_error("Error 2")
        with pytest.raises(ValueError, match="Error 1"):
            builder._validate_and_raise()

    def test_validate_and_raise_no_errors(self):
        builder = AnalyticsParameterBuilder()
        # Should not raise
        builder._validate_and_raise()

    def test_get_validation_errors_returns_copy(self):
        builder = AnalyticsParameterBuilder()
        builder._add_error("err")
        errors = builder.get_validation_errors()
        errors.clear()
        assert builder.has_errors() is True
