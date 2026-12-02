"""Tests for the correlation-ID machinery (ADR 0003 logging).

The filter must make the current request's ID available to every log
record, sanitize hostile header values, and default to ``-`` outside a
request so the same logging configuration serves the CLI and the API.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from forecastforge.serving.app import create_app
from forecastforge.serving.correlation import (
    CORRELATION_HEADER,
    CorrelationIdFilter,
    current_correlation_id,
    new_correlation_id,
    reset_correlation_id,
    set_correlation_id,
)
from forecastforge.serving.settings import ServingSettings


@pytest.fixture(autouse=True)
def _clean_correlation_context() -> None:
    """Every test starts and ends with an unset correlation context."""
    reset_correlation_id()


def test_header_name_is_the_documented_one() -> None:
    assert CORRELATION_HEADER == "X-Request-ID"


def test_unset_context_reads_as_a_placeholder() -> None:
    assert current_correlation_id() == "-"


def test_set_and_read_round_trip() -> None:
    assert set_correlation_id("req-42") == "req-42"
    assert current_correlation_id() == "req-42"


def test_hostile_values_are_sanitized() -> None:
    # Control characters are dropped and long values are truncated.
    assert set_correlation_id("a\nb\tc") == "abc"
    assert len(set_correlation_id("x" * 500)) == 64


def test_empty_value_falls_back_to_the_placeholder() -> None:
    assert set_correlation_id("   ") == "-"


def test_new_correlation_id_sets_a_unique_value() -> None:
    first = new_correlation_id()
    second = new_correlation_id()
    assert first != second
    assert current_correlation_id() == second


def test_filter_injects_the_id_into_log_records() -> None:
    set_correlation_id("trace-9")
    record = logging.LogRecord(
        name="forecastforge.serving",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="handled",
        args=(),
        exc_info=None,
    )
    assert CorrelationIdFilter().filter(record) is True
    assert record.correlation_id == "trace-9"


def test_records_outside_a_request_carry_the_placeholder() -> None:
    record = logging.LogRecord(
        name="forecastforge.serving",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="handled",
        args=(),
        exc_info=None,
    )
    CorrelationIdFilter().filter(record)
    assert record.correlation_id == "-"


def test_middleware_stamps_and_echoes_the_header() -> None:
    client = TestClient(create_app(ServingSettings()))
    response = client.get("/v1/health", headers={CORRELATION_HEADER: "gw-77"})
    assert response.headers[CORRELATION_HEADER] == "gw-77"
    assert response.json()["status"] == "ok"


def test_settings_validate_their_bounds() -> None:
    with pytest.raises(ValueError, match="max_history_rows"):
        ServingSettings(max_history_rows=0)
    with pytest.raises(ValueError, match="max_horizon"):
        ServingSettings(max_horizon=-5)


def test_settings_read_environment_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FORECASTFORGE_SERVING_MAX_HISTORY_ROWS", "5000")
    monkeypatch.setenv("FORECASTFORGE_SERVING_MAX_HORIZON", "32")
    settings = ServingSettings()
    assert settings.max_history_rows == 5000
    assert settings.max_horizon == 32
