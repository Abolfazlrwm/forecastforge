"""Contract tests for the serving API (ADR 0002).

Every test drives the app through FastAPI's TestClient — fully
network-free. The happy-path assertions compare the served forecast
against the same model fitted directly, which is the ADR's core claim:
the API adds an interface, not a second evaluation semantics.
"""

from __future__ import annotations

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
    response = client.post("/v1/forecast", json=_forecast_payload(history, model="ghost"))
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
