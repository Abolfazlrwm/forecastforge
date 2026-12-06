"""Contract tests for the serving API (ADR 0002).

Every test drives the app through FastAPI's TestClient — fully
network-free. The happy-path assertions compare the served forecast
against the same model fitted directly, which is the ADR's core claim:
the API adds an interface, not a second evaluation semantics.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import forecastforge
import forecastforge.serving.app as serving_app_module
from forecastforge.core.errors import MissingOptionalDependencyError
from forecastforge.models import SeasonalNaive
from forecastforge.models.registry import ModelSpec
from forecastforge.models.registry import model_catalog as real_catalog
from forecastforge.serving.app import create_app
from forecastforge.serving.settings import ServingSettings

_HISTORY_ROWS = 120


@pytest.fixture
def history() -> list[dict[str, Any]]:
    """A deterministic 120-row close history as the API receives it."""
    index = pd.date_range("2025-06-01", periods=_HISTORY_ROWS, freq="D")
    values = 100.0 + np.sin(np.arange(_HISTORY_ROWS) / 7.0) * 5.0 + np.arange(_HISTORY_ROWS) * 0.05
    return [
        {"timestamp": stamp.isoformat(), "close": round(float(value), 6)}
        for stamp, value in zip(index, values, strict=True)
    ]


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(ServingSettings()))


def _forecast_payload(history: list[dict[str, Any]], **overrides: object) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "series": history,
        "column": "close",
        "model": "seasonal_naive",
        "model_params": {"season": 7},
        "horizon": 5,
    }
    payload.update(overrides)
    return payload


def test_health_reports_version_and_inventory(client: TestClient) -> None:
    response = client.get("/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == forecastforge.__version__
    assert "seasonal_naive" in body["models"]
    # Registry-backed serving (ADR 0006) is opt-in and off by default.
    assert body["registry"] == {"configured": False}


def test_models_lists_the_catalog_with_extra_requirements(client: TestClient) -> None:
    response = client.get("/v1/models")
    assert response.status_code == 200
    by_name = {entry["name"]: entry for entry in response.json()}
    assert by_name["naive"]["extra"] is None
    assert by_name["arima"]["extra"] == "models"
    assert by_name["lightgbm"]["requires_features"] is True


def test_forecast_matches_the_model_fitted_directly(
    client: TestClient, history: list[dict[str, Any]]
) -> None:
    response = client.post("/v1/forecast", json=_forecast_payload(history))
    assert response.status_code == 200
    body = response.json()

    index = pd.DatetimeIndex([row["timestamp"] for row in history])
    direct = (
        SeasonalNaive(season=7, horizon=5)
        .fit(pd.Series([row["close"] for row in history], index=index))
        .predict()
    )
    served = [row["value"] for row in body["forecast"]]
    assert np.allclose(served, direct)
    assert body["model"] == "seasonal_naive"
    assert body["horizon"] == 5
    assert body["history_rows"] == _HISTORY_ROWS


def test_forecast_response_is_reproducible_from_its_payload(
    client: TestClient, history: list[dict[str, Any]]
) -> None:
    """Two identical requests produce identical, digest-pinned answers."""
    first = client.post("/v1/forecast", json=_forecast_payload(history)).json()
    second = client.post("/v1/forecast", json=_forecast_payload(history)).json()
    assert first == second
    assert len(first["history_sha256"]) == 64

    revised = [dict(row) for row in history]
    revised[-1]["close"] = revised[-1]["close"] + 10.0
    third = client.post("/v1/forecast", json=_forecast_payload(revised)).json()
    assert third["history_sha256"] != first["history_sha256"]


def test_forecast_continues_the_history_index(
    client: TestClient, history: list[dict[str, Any]]
) -> None:
    body = client.post("/v1/forecast", json=_forecast_payload(history)).json()
    last = pd.Timestamp(history[-1]["timestamp"], tz="UTC")
    first_step = pd.Timestamp(body["forecast"][0]["timestamp"])
    assert first_step == last + pd.Timedelta(days=1)
    assert len(body["forecast"]) == 5


def test_unknown_model_is_404(client: TestClient, history: list[dict[str, Any]]) -> None:
    response = client.post("/v1/forecast", json=_forecast_payload(history, model="turbo"))
    assert response.status_code == 404
    assert "catalog carries" in response.text


def test_unsorted_history_is_422(client: TestClient, history: list[dict[str, Any]]) -> None:
    response = client.post("/v1/forecast", json=_forecast_payload(history[::-1]))
    assert response.status_code == 422


def test_non_finite_history_is_422(client: TestClient, history: list[dict[str, Any]]) -> None:
    broken = [dict(row) for row in history]
    broken[10]["close"] = None
    response = client.post("/v1/forecast", json=_forecast_payload(broken))
    assert response.status_code == 422


def test_non_numeric_extra_column_is_422(client: TestClient, history: list[dict[str, Any]]) -> None:
    broken = [dict(row) for row in history]
    broken[0]["label"] = "unexpected"
    response = client.post("/v1/forecast", json=_forecast_payload(broken))
    assert response.status_code == 422


def test_missing_target_column_is_422(client: TestClient, history: list[dict[str, Any]]) -> None:
    response = client.post("/v1/forecast", json=_forecast_payload(history, column="open_price"))
    assert response.status_code == 422


def test_invalid_model_params_are_422(client: TestClient, history: list[dict[str, Any]]) -> None:
    response = client.post(
        "/v1/forecast",
        json=_forecast_payload(history, model="moving_average", model_params={"window": 0}),
    )
    assert response.status_code == 422


def test_horizon_cap_is_422(client: TestClient, history: list[dict[str, Any]]) -> None:
    response = client.post("/v1/forecast", json=_forecast_payload(history, horizon=10_000))
    assert response.status_code == 422


def test_oversize_history_is_413(client: TestClient, history: list[dict[str, Any]]) -> None:
    settings = ServingSettings(max_history_rows=10)
    strict = TestClient(create_app(settings))
    response = strict.post("/v1/forecast", json=_forecast_payload(history))
    assert response.status_code == 413
    assert "documented maximum" in response.text


def test_feature_requiring_model_without_features_is_422(
    client: TestClient, history: list[dict[str, Any]]
) -> None:
    response = client.post("/v1/forecast", json=_forecast_payload(history, model="lightgbm"))
    assert response.status_code == 422
    assert "features" in response.text


def test_missing_extra_is_503_naming_the_extra(
    client: TestClient, history: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A catalog model behind an uninstalled extra maps to 503."""

    def _raise(**kwargs: object) -> None:
        raise MissingOptionalDependencyError(
            "model 'ghost' needs the 'models' extra; install it first"
        )

    ghost = ModelSpec(name="ghost", build=_raise, extra="models")
    monkeypatch.setattr(
        serving_app_module, "model_catalog", lambda: {**real_catalog(), "ghost": ghost}
    )
    # A model the serving policy does not list accepts no parameters (the
    # policy fails closed), so the payload carries none.
    response = client.post(
        "/v1/forecast", json=_forecast_payload(history, model="ghost", model_params={})
    )
    assert response.status_code == 503
    assert "'models' extra" in response.text


def test_request_id_is_echoed_and_generated(client: TestClient) -> None:
    echoed = client.get("/v1/health", headers={"X-Request-ID": "client-abc-123"})
    assert echoed.headers["X-Request-ID"] == "client-abc-123"
    generated = client.get("/v1/health")
    request_id = generated.headers["X-Request-ID"]
    assert request_id
    assert request_id != "client-abc-123"
    hostile = client.get("/v1/health", headers={"X-Request-ID": "x" * 500 + "\n"})
    assert len(hostile.headers["X-Request-ID"]) <= 64


def test_metrics_expose_request_and_forecast_counters(
    client: TestClient, history: list[dict[str, Any]]
) -> None:
    client.post("/v1/forecast", json=_forecast_payload(history))
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    text = metrics.text
    assert "# TYPE ff_http_requests_total counter" in text
    assert 'ff_http_requests_total{method="POST",route="forecast",status="200"}' in text
    # The registry is process-wide, so earlier tests have already run
    # forecasts through this counter; assert it is live, not its value.
    forecast_lines = [
        line
        for line in text.splitlines()
        if line.startswith('ff_forecasts_total{model="seasonal_naive"}')
    ]
    assert forecast_lines
    assert float(forecast_lines[0].rsplit(" ", 1)[1]) >= 1
    assert "# TYPE ff_process_uptime_seconds gauge" in text
    assert "# TYPE ff_http_request_duration_seconds summary" in text


def test_openapi_schema_is_self_describing(client: TestClient) -> None:
    """The ADR's transport rationale: the API documents itself."""
    schema = client.get("/openapi.json").json()
    assert set(schema["paths"]) == {
        "/v1/forecast",
        "/v1/models",
        "/v1/health",
        "/metrics",
        "/v1/registry",
        "/v1/registry/{name}",
        "/v1/registry/{name}/forecast",
    }
    forecast_schema = schema["paths"]["/v1/forecast"]["post"]
    assert forecast_schema["requestBody"] is not None
    assert "422" in forecast_schema["responses"]


def test_feature_aligned_request_scores_lightgbm(
    client: TestClient, history: list[dict[str, Any]]
) -> None:
    """A features payload aligned to the history reaches the model."""
    pytest.importorskip("lightgbm")
    features = [{"ret_1": 0.01, "ret_2": -0.02} for _ in history]
    response = client.post(
        "/v1/forecast",
        json=_forecast_payload(history, model="lightgbm", features=features, model_params={}),
    )
    assert response.status_code == 200
    assert len(response.json()["forecast"]) == 5


def test_misaligned_features_are_422(client: TestClient, history: list[dict[str, Any]]) -> None:
    response = client.post(
        "/v1/forecast",
        json=_forecast_payload(history, model="lightgbm", features=[{"ret_1": 0.01}]),
    )
    assert response.status_code == 422


# -- the model-parameter policy and the request envelope ----------------------


@pytest.mark.parametrize(
    ("model", "params", "fragment"),
    [
        # Regression: these reached the model and crashed predict/fit with
        # an unhandled TypeError, answering HTTP 500.
        ("seasonal_naive", {"season": 2.5}, "must be an integer"),
        ("moving_average", {"window": 2.5}, "must be an integer"),
        ("seasonal_naive", {"season": True}, "got bool"),
        # Regression: silently overwritten by the request's own horizon.
        ("naive", {"horizon": 50}, "top-level horizon"),
        # Regression: forwarded verbatim to lightgbm.train from an
        # unauthenticated body (file-path parameters included).
        ("lightgbm", {"extra_params": {"forcedsplits_filename": "/etc/passwd"}}, "extra_params"),
        ("lightgbm", {"num_boost_round": 1_000_000}, "at most 1000"),
        ("seasonal_naive", {"unknown": 1}, "unsupported parameter"),
    ],
)
def test_model_params_outside_the_policy_are_422(
    client: TestClient,
    history: list[dict[str, Any]],
    model: str,
    params: dict[str, Any],
    fragment: str,
) -> None:
    payload = _forecast_payload(history, model=model, model_params=params)
    if model == "lightgbm":
        payload["features"] = [{"ret_1": 0.01} for _ in history]
    response = client.post("/v1/forecast", json=payload)
    assert response.status_code == 422
    assert fragment in response.text


def test_integral_float_params_are_accepted(
    client: TestClient, history: list[dict[str, Any]]
) -> None:
    """A client serializing 7 as 7.0 gets the same forecast as one sending 7."""
    as_int = client.post("/v1/forecast", json=_forecast_payload(history))
    as_float = client.post(
        "/v1/forecast", json=_forecast_payload(history, model_params={"season": 7.0})
    )
    assert as_float.status_code == 200
    assert as_float.json()["forecast"] == as_int.json()["forecast"]


def test_arima_orders_arrive_as_json_lists(
    client: TestClient, history: list[dict[str, Any]]
) -> None:
    pytest.importorskip("statsmodels")
    response = client.post(
        "/v1/forecast",
        json=_forecast_payload(history, model="arima", model_params={"order": [1, 1, 0]}),
    )
    assert response.status_code == 200
    assert len(response.json()["forecast"]) == 5


def test_estimator_refusal_during_fit_is_422_not_500(
    client: TestClient, history: list[dict[str, Any]]
) -> None:
    """statsmodels rejects a seasonal order with a zero period inside the fit."""
    pytest.importorskip("statsmodels")
    response = client.post(
        "/v1/forecast",
        json=_forecast_payload(
            history,
            model="arima",
            model_params={"order": [1, 0, 0], "seasonal_order": [1, 0, 0, 0]},
        ),
    )
    assert response.status_code == 422
    assert "could not be fitted" in response.text


def test_models_route_publishes_the_parameter_policy(client: TestClient) -> None:
    by_name = {entry["name"]: entry for entry in client.get("/v1/models").json()}
    assert by_name["naive"]["parameters"] == {}
    season = by_name["seasonal_naive"]["parameters"]["season"]
    assert season["kind"] == "integer"
    assert season["minimum"] == 1
    lightgbm = by_name["lightgbm"]["parameters"]
    assert "extra_params" not in lightgbm
    assert lightgbm["num_boost_round"]["maximum"] == 1000
    assert by_name["arima"]["parameters"]["order"]["items"] == [[0, 10], [0, 2], [0, 10]]
    # Every published default is itself inside the published policy.
    for entry in by_name.values():
        assert set(entry["default_params"]) <= set(entry["parameters"])


def test_declared_oversize_body_is_413_before_parsing(history: list[dict[str, Any]]) -> None:
    strict = TestClient(create_app(ServingSettings(max_body_bytes=1_024)))
    response = strict.post("/v1/forecast", json=_forecast_payload(history))
    assert response.status_code == 413
    assert "FORECASTFORGE_SERVING_MAX_BODY_BYTES" in response.text
    # The refusal still carries the correlation header the middleware stack adds.
    assert response.headers["X-Request-ID"]


def test_streamed_oversize_body_is_413(history: list[dict[str, Any]]) -> None:
    """A chunked body with no Content-Length is counted as it streams."""
    strict = TestClient(create_app(ServingSettings(max_body_bytes=1_024)))
    payload = json.dumps(_forecast_payload(history)).encode()

    def chunks() -> Iterator[bytes]:
        for start in range(0, len(payload), 256):
            yield payload[start : start + 256]

    response = strict.post(
        "/v1/forecast", content=chunks(), headers={"content-type": "application/json"}
    )
    assert response.status_code == 413


def test_body_inside_the_limit_is_served_unchanged(history: list[dict[str, Any]]) -> None:
    payload = _forecast_payload(history)
    limit = len(json.dumps(payload).encode()) + 64
    roomy = TestClient(create_app(ServingSettings(max_body_bytes=limit)))
    response = roomy.post("/v1/forecast", json=payload)
    assert response.status_code == 200


def test_malformed_content_length_is_400(client: TestClient) -> None:
    response = client.post(
        "/v1/forecast",
        content=b"{}",
        headers={"content-type": "application/json", "content-length": "not-a-number"},
    )
    assert response.status_code == 400


def test_settings_reject_a_non_positive_body_limit() -> None:
    with pytest.raises(ValueError, match="max_body_bytes"):
        ServingSettings(max_body_bytes=0)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc and ru_maxrss")
def test_metrics_report_current_and_peak_resident_memory(client: TestClient) -> None:
    """Current RSS comes from /proc, the high-water mark from ru_maxrss.

    No ordering between the two is asserted: Linux updates the high-water
    mark lazily, so a scrape can read it slightly below the current RSS.
    """
    text = client.get("/metrics").text
    assert "# TYPE ff_process_rss_bytes gauge" in text
    assert "# TYPE ff_process_peak_rss_bytes gauge" in text
    values = {
        line.split(" ", 1)[0]: float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith(("ff_process_rss_bytes ", "ff_process_peak_rss_bytes "))
    }
    assert values["ff_process_rss_bytes"] > 0
    assert values["ff_process_peak_rss_bytes"] > 0


def test_resident_memory_is_omitted_where_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(serving_app_module, "Path", lambda _path: Path("/nonexistent/statm"))
    assert serving_app_module._resident_memory_bytes() is None
