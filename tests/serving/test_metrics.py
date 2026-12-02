"""Tests for the Prometheus metrics registry.

The registry must render the standard text exposition format, sort its
output deterministically, escape label values, and keep families under
one lock. Rendering is asserted against literal expected lines.
"""

from __future__ import annotations

import pytest

from forecastforge.serving.metrics import MetricsRegistry


def test_counter_renders_the_standard_format() -> None:
    registry = MetricsRegistry()
    registry.inc(
        "ff_http_requests_total",
        help_text="HTTP requests handled.",
        labels={"route": "forecast", "status": "200"},
    )
    registry.inc(
        "ff_http_requests_total",
        help_text="HTTP requests handled.",
        labels={"route": "forecast", "status": "200"},
    )
    text = registry.render()
    assert "# HELP ff_http_requests_total HTTP requests handled." in text
    assert "# TYPE ff_http_requests_total counter" in text
    assert 'ff_http_requests_total{route="forecast",status="200"} 2' in text


def test_gauge_set_replaces_the_value() -> None:
    registry = MetricsRegistry()
    registry.set("ff_process_uptime_seconds", help_text="Uptime.", value=12.5)
    registry.set("ff_process_uptime_seconds", help_text="Uptime.", value=30.0)
    assert "ff_process_uptime_seconds 30" in registry.render()


def test_summary_renders_count_and_sum() -> None:
    registry = MetricsRegistry()
    registry.observe(
        "ff_forecast_duration_seconds",
        help_text="Fit+predict.",
        labels={"model": "naive"},
        value=0.25,
    )
    registry.observe(
        "ff_forecast_duration_seconds",
        help_text="Fit+predict.",
        labels={"model": "naive"},
        value=0.75,
    )
    text = registry.render()
    assert "# TYPE ff_forecast_duration_seconds summary" in text
    assert 'ff_forecast_duration_seconds_count{model="naive"} 2' in text
    assert 'ff_forecast_duration_seconds_sum{model="naive"} 1' in text


def test_output_is_sorted_and_byte_stable() -> None:
    registry = MetricsRegistry()
    registry.inc("b_total", help_text="B.")
    registry.inc("a_total", help_text="A.")
    registry.set("c_gauge", help_text="C.", value=1.0)
    first = registry.render()
    second = registry.render()
    assert first == second
    names = [line.split()[2] for line in first.splitlines() if line.startswith("# TYPE")]
    assert names == sorted(names)


def test_label_values_are_escaped() -> None:
    registry = MetricsRegistry()
    registry.inc("weird_total", help_text="Weird.", labels={"path": 'a"b\\c\nd'})
    assert 'weird_total{path="a\\"b\\\\c\\nd"} 1' in registry.render()


def test_float_values_render_without_trailing_zeros() -> None:
    registry = MetricsRegistry()
    registry.set("g", help_text="G.", value=2.5)
    assert "g 2.5" in registry.render()


def test_same_name_with_different_metadata_is_rejected() -> None:
    registry = MetricsRegistry()
    registry.inc("x_total", help_text="First.")
    with pytest.raises(ValueError, match="already registered"):
        registry.inc("x_total", help_text="Second.")


def test_registry_is_iterable_over_families() -> None:
    registry = MetricsRegistry()
    registry.inc("one_total", help_text="One.")
    registry.set("two_gauge", help_text="Two.", value=1.0)
    assert [family.name for family in registry] == ["one_total", "two_gauge"]
