"""Tests for registry-backed serving (ADR 0006).

The full path under test is the ADR 0005 story continued through the
HTTP surface: fit, track, pin, register, promote — then serve. Every
response quotes the pointer it served from, the artifact is re-hashed
against both pins on every serve, a drifted or missing artifact is
refused loudly, and the forecast continues the artifact's own timeline.

A registered conformal model (ADR 0008) extends the same path with its
prediction intervals: the served bands are the pinned artifact's own,
quoted with the level and the calibration coverage they answer at — the
last field pair is the reason the wrapper serialization exists.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import forecastforge
from forecastforge.models import ConformalForecaster, Naive, SeasonalNaive
from forecastforge.registry import ModelRegistry, load_model, save_model
from forecastforge.serving.app import _route_label, create_app
from forecastforge.serving.settings import ServingSettings
from forecastforge.tracking import RunStore

_HISTORY_ROWS = 60


@pytest.fixture
def series() -> pd.Series:
    """A deterministic daily history the fixture model is fitted on."""
    index = pd.date_range("2026-01-01", periods=_HISTORY_ROWS, freq="D")
    values = 100.0 + np.arange(_HISTORY_ROWS, dtype="float64") * 0.5
    return pd.Series(values, index=index)


class RegistryFixture:
    """A run store plus registry with one registered, promoted model."""

    def __init__(self, store_root: Path, registry_root: Path, series: pd.Series) -> None:
        self.store_root = store_root
        self.registry_root = registry_root
        self.run_store = RunStore(store_root)
        self.registry = ModelRegistry(registry_root)
        self.artifact_path: Path | None = None
        self.run_id: str | None = None
        self._register(series)

    def _register(self, series: pd.Series) -> None:
        model = SeasonalNaive(season=7, horizon=5).fit(series)
        run = self.run_store.start_run("demo", params={"model": "seasonal_naive"})
        staged = run.directory.parent.parent / f"staged-{run.run_id}.json"
        save_model(model, staged)
        run.log_artifact(staged, name="model.json")
        run.finish()
        self.registry.register("demo-drift", run.run_id, "model.json", store_root=self.store_root)
        self.registry.promote("demo-drift", 1, "production")
        self.run_id = run.run_id
        self.artifact_path = self.store_root / run.run_id / "artifacts" / "model.json"


@pytest.fixture
def fixture(series: pd.Series, tmp_path: Path) -> RegistryFixture:
    return RegistryFixture(tmp_path / "mlruns", tmp_path / "mlregistry", series)


@pytest.fixture
def client(fixture: RegistryFixture) -> TestClient:
    settings = ServingSettings(
        registry_root=fixture.registry_root,
        run_store=fixture.store_root,
    )
    return TestClient(create_app(settings))


@pytest.fixture
def default_client() -> TestClient:
    return TestClient(create_app(ServingSettings()))


def test_unconfigured_registry_routes_answer_503_naming_the_setting(
    default_client: TestClient,
) -> None:
    """The surface exists in the schema but refuses until configured."""
    listing = default_client.get("/v1/registry")
    assert listing.status_code == 503
    assert "FORECASTFORGE_SERVING_REGISTRY" in listing.text

    detail = default_client.get("/v1/registry/demo-drift")
    assert detail.status_code == 503

    serve = default_client.post("/v1/registry/demo-drift/forecast", json={})
    assert serve.status_code == 503
    assert "FORECASTFORGE_SERVING_REGISTRY" in serve.text


def test_health_reports_the_registry_state(client: TestClient, default_client: TestClient) -> None:
    """A probe sees whether registry-backed serving is on, and how full it is."""
    unconfigured = default_client.get("/v1/health").json()
    assert unconfigured["registry"] == {"configured": False}

    configured = client.get("/v1/health").json()
    assert configured["registry"]["configured"] is True
    assert configured["registry"]["models"] == 1


def test_the_listing_reports_versions_and_stages(client: TestClient) -> None:
    response = client.get("/v1/registry")
    assert response.status_code == 200
    models = response.json()
    assert [model["name"] for model in models] == ["demo-drift"]
    model = models[0]
    assert model["latest_version"] == 1
    assert model["stages"] == {"production": 1}
    version = model["versions"][0]
    assert version["version"] == 1
    assert version["artifact"] == "model.json"
    assert len(version["sha256"]) == 64
    assert version["bytes"] > 0


def test_the_detail_route_reports_one_model(client: TestClient) -> None:
    response = client.get("/v1/registry/demo-drift")
    assert response.status_code == 200
    assert response.json()["name"] == "demo-drift"

    unknown = client.get("/v1/registry/ghost")
    assert unknown.status_code == 404


def test_the_latest_version_is_served_by_default(
    client: TestClient, fixture: RegistryFixture
) -> None:
    response = client.post("/v1/registry/demo-drift/forecast", json={})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "demo-drift"
    assert body["version"] == 1
    assert body["stage"] is None
    assert body["run_id"] == fixture.run_id
    assert body["artifact"] == "model.json"
    assert body["sha256"] == fixture.registry.verify("demo-drift").expected_sha256
    assert body["horizon"] == 5
    assert len(body["forecast"]) == 5


def test_the_served_forecast_matches_the_restored_model(
    client: TestClient, fixture: RegistryFixture, series: pd.Series
) -> None:
    """The served values are the artifact's own, byte-for-byte reproducible."""
    response = client.post("/v1/registry/demo-drift/forecast", json={})
    values = [row["value"] for row in response.json()["forecast"]]

    assert fixture.artifact_path is not None
    direct = load_model(fixture.artifact_path).predict()
    np.testing.assert_allclose(values, direct)


def test_the_forecast_continues_the_artifact_timeline(client: TestClient) -> None:
    """The stamps come from the artifact's own origin, daily, after 2026-03-01."""
    response = client.post("/v1/registry/demo-drift/forecast", json={})
    stamps = [row["timestamp"] for row in response.json()["forecast"]]
    parsed = pd.DatetimeIndex(pd.to_datetime(stamps))
    expected = pd.date_range("2026-03-02", periods=5, freq="D")
    assert list(parsed) == list(expected)


def test_stage_and_version_resolution(client: TestClient) -> None:
    production = client.post("/v1/registry/demo-drift/forecast", json={"stage": "production"})
    assert production.status_code == 200
    assert production.json()["stage"] == "production"
    assert production.json()["version"] == 1

    numbered = client.post("/v1/registry/demo-drift/forecast", json={"version": 1})
    assert numbered.status_code == 200
    assert numbered.json()["version"] == 1

    staging = client.post("/v1/registry/demo-drift/forecast", json={"stage": "staging"})
    assert staging.status_code == 404
    assert "no staging pointer" in staging.text


def test_request_validation(client: TestClient) -> None:
    both = client.post(
        "/v1/registry/demo-drift/forecast", json={"version": 1, "stage": "production"}
    )
    assert both.status_code == 422

    bad_stage = client.post("/v1/registry/demo-drift/forecast", json={"stage": "canary"})
    assert bad_stage.status_code == 422

    zero = client.post("/v1/registry/demo-drift/forecast", json={"version": 0})
    assert zero.status_code == 422

    unknown_version = client.post("/v1/registry/demo-drift/forecast", json={"version": 9})
    assert unknown_version.status_code == 404

    unknown_model = client.post("/v1/registry/ghost/forecast", json={})
    assert unknown_model.status_code == 404


def test_a_drifted_artifact_is_refused_with_500(
    client: TestClient, fixture: RegistryFixture
) -> None:
    """Serve-time verification: the checksum discipline applied per request."""
    assert fixture.artifact_path is not None
    original = fixture.artifact_path.read_text(encoding="utf-8")
    fixture.artifact_path.write_text(
        original.replace('"season": 7', '"season": 9'), encoding="utf-8"
    )

    response = client.post("/v1/registry/demo-drift/forecast", json={})
    assert response.status_code == 500
    assert "verdict: drifted" in response.text
    assert "refused" in response.text


def test_a_missing_artifact_is_refused_with_500(
    client: TestClient, fixture: RegistryFixture
) -> None:
    assert fixture.artifact_path is not None
    fixture.artifact_path.unlink()
    response = client.post("/v1/registry/demo-drift/forecast", json={})
    assert response.status_code == 500
    assert "verdict: missing" in response.text


def test_a_pre_timeline_artifact_is_refused_with_503(
    client: TestClient, fixture: RegistryFixture
) -> None:
    """A v1-format artifact verifies but cannot place stamps: refuse, name the fix."""
    assert fixture.artifact_path is not None
    record = json.loads(fixture.artifact_path.read_text(encoding="utf-8"))
    record["format_version"] = 1
    record.pop("timeline", None)
    fixture.artifact_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    # The tampered bytes no longer verify, so rewrite the pins through the
    # honest path: save the modified record as a new version's artifact.
    run_store = fixture.run_store
    registry = fixture.registry
    run = run_store.start_run("legacy-format")
    run.log_artifact(fixture.artifact_path, name="legacy.json")
    run.finish()
    registry.register("legacy-model", run.run_id, "legacy.json", store_root=fixture.store_root)
    run_store.load_run(run.run_id)  # exists; keeps the fixture honest

    response = client.post("/v1/registry/legacy-model/forecast", json={})
    assert response.status_code == 503
    assert "timeline-carrying format" in response.text


def test_registry_serves_are_counted_and_timed(client: TestClient) -> None:
    client.post("/v1/registry/demo-drift/forecast", json={})
    text = client.get("/metrics").text
    assert "ff_registry_forecasts_total" in text
    assert "ff_registry_forecast_duration_seconds" in text


def test_registry_forecasts_do_not_touch_the_served_request_log(
    tmp_path: Path, fixture: RegistryFixture
) -> None:
    """The ADR 0003 request log records the stateless surface only."""
    log_path = tmp_path / "requests.jsonl"
    settings = ServingSettings(
        registry_root=fixture.registry_root,
        run_store=fixture.store_root,
        request_log_path=log_path,
    )
    client = TestClient(create_app(settings))
    assert client.post("/v1/registry/demo-drift/forecast", json={}).status_code == 200
    assert not log_path.exists()


def test_the_openapi_schema_carries_the_registry_surface(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert {
        "/v1/registry",
        "/v1/registry/{name}",
        "/v1/registry/{name}/forecast",
    } <= set(schema["paths"])
    serve = schema["paths"]["/v1/registry/{name}/forecast"]["post"]
    assert {"404", "422", "500", "503"} <= set(serve["responses"])


def test_the_package_version_is_reported(client: TestClient) -> None:
    body = client.get("/v1/health").json()
    assert body["version"] == forecastforge.__version__


def test_route_labels_stay_bounded(fixture: RegistryFixture) -> None:
    """Registry paths collapse onto one label, model names never become series keys."""
    assert _route_label("/v1/registry") == "registry"
    assert _route_label("/v1/registry/demo-drift") == "registry"
    assert _route_label("/v1/registry/demo-drift/forecast") == "registry"
    assert _route_label("/v1/forecast") == "forecast"
    assert _route_label("/nowhere") == "other"


# -- a registered conformal model serves its intervals (ADR 0008 + 0006) -----


class ConformalFixture:
    """A run store plus registry with one registered conformal artifact."""

    def __init__(
        self,
        store_root: Path,
        registry_root: Path,
        series: pd.Series,
        *,
        block: int | None = None,
        name: str = "conformal-demo",
    ) -> None:
        self.store_root = store_root
        self.registry_root = registry_root
        self.run_store = RunStore(store_root)
        self.registry = ModelRegistry(registry_root)
        model = ConformalForecaster(Naive(horizon=5), initial_train=30, step=1, block=block)
        model.fit(series)
        self.diagnose = model.calibrator.diagnose()
        run = self.run_store.start_run("conformal", params={"model": "conformal"})
        staged = run.directory.parent.parent / f"staged-{run.run_id}.json"
        save_model(model, staged)
        run.log_artifact(staged, name="model.json")
        run.finish()
        self.registry.register(name, run.run_id, "model.json", store_root=self.store_root)
        self.artifact_path = self.store_root / run.run_id / "artifacts" / "model.json"


@pytest.fixture
def conformal_fixture(series: pd.Series, tmp_path: Path) -> ConformalFixture:
    return ConformalFixture(tmp_path / "mlruns", tmp_path / "mlregistry", series)


@pytest.fixture
def conformal_client(conformal_fixture: ConformalFixture) -> TestClient:
    settings = ServingSettings(
        registry_root=conformal_fixture.registry_root,
        run_store=conformal_fixture.store_root,
    )
    return TestClient(create_app(settings))


def test_a_registered_conformal_model_serves_intervals(
    conformal_client: TestClient, conformal_fixture: ConformalFixture
) -> None:
    """The response carries the bands and the provenance that audits them."""
    response = conformal_client.post("/v1/registry/conformal-demo/forecast", json={})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "conformal-demo"
    assert body["horizon"] == 5
    assert body["intervals"] is not None
    assert len(body["intervals"]) == 5
    assert body["interval_level"] == pytest.approx(conformal_fixture.diagnose["level"])
    assert body["interval_coverage"] == pytest.approx(
        conformal_fixture.diagnose["calibration_coverage"]
    )


def test_the_served_intervals_are_the_artifacts_own(
    conformal_client: TestClient, conformal_fixture: ConformalFixture
) -> None:
    """The bounds come from the pinned scores, reproducible from the bytes."""
    response = conformal_client.post("/v1/registry/conformal-demo/forecast", json={})
    body = response.json()
    values = [row["value"] for row in body["forecast"]]
    stamps = pd.DatetimeIndex(pd.to_datetime([row["timestamp"] for row in body["forecast"]]))
    served_lower = [row["lower"] for row in body["intervals"]]
    served_upper = [row["upper"] for row in body["intervals"]]

    assert conformal_fixture.artifact_path is not None
    direct = load_model(conformal_fixture.artifact_path)
    lower, upper = direct.predict_interval()
    np.testing.assert_allclose(served_lower, lower)
    np.testing.assert_allclose(served_upper, upper)
    # The stamps continue the artifact's own timeline, as every serve does.
    timeline = direct._timeline_record()
    assert timeline is not None
    expected = pd.date_range(
        start=pd.Timestamp(timeline["last"]), periods=direct.horizon + 1, freq=timeline["freq"]
    )[1:]
    assert list(stamps) == list(expected)
    # The bands bracket the served point forecast.
    assert all(
        low <= value <= high
        for low, value, high in zip(served_lower, values, served_upper, strict=True)
    )


def test_a_point_forecast_artifact_serves_no_interval_provenance(
    client: TestClient,
) -> None:
    """The baseline registry fixture has no intervals: all three fields unset."""
    response = client.post("/v1/registry/demo-drift/forecast", json={})
    assert response.status_code == 200
    body = response.json()
    assert body["intervals"] is None
    assert body["interval_level"] is None
    assert body["interval_coverage"] is None


def test_a_registered_block_conformal_model_serves_its_intervals(
    tmp_path: Path, series: pd.Series
) -> None:
    """Block calibration rides the same serve path (ADR 0009).

    26 folds, blocks of two -> 13 units; level 0.9 needs
    k = ceil(14 * 0.9) = 13, exactly attainable, so the calibration
    coverage the response quotes is 13 / 13.
    """
    fixture = ConformalFixture(
        tmp_path / "mlruns",
        tmp_path / "mlregistry",
        series,
        block=2,
        name="conformal-block",
    )
    client = TestClient(
        create_app(
            ServingSettings(registry_root=fixture.registry_root, run_store=fixture.store_root)
        )
    )
    response = client.post("/v1/registry/conformal-block/forecast", json={})
    assert response.status_code == 200
    body = response.json()
    assert body["intervals"] is not None
    assert len(body["intervals"]) == 5
    assert body["interval_level"] == pytest.approx(fixture.diagnose["level"])
    assert body["interval_coverage"] == pytest.approx(fixture.diagnose["calibration_coverage"])
    assert fixture.diagnose["block"] == 2
    assert fixture.diagnose["n_blocks"] == 13
    assert fixture.diagnose["calibration_coverage"] == pytest.approx(1.0)


def test_artifact_swapped_after_verification_is_refused(
    client: TestClient, fixture: RegistryFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: restore used to re-read the file after verify() hashed it.

    The swap is staged inside verify() itself — the verdict comes back
    ``verified`` and the bytes change immediately afterwards — so the
    serve must notice that the buffer it would deserialize is not the
    pinned one.
    """
    original_verify = ModelRegistry.verify
    assert fixture.artifact_path is not None
    artifact_path = fixture.artifact_path

    def verify_then_swap(self: ModelRegistry, *args: object, **kwargs: object) -> object:
        verification = original_verify(self, *args, **kwargs)  # type: ignore[arg-type]
        record = json.loads(artifact_path.read_text(encoding="utf-8"))
        record["state"]["values"] = [0.0] * len(record["state"]["values"])
        artifact_path.write_text(json.dumps(record), encoding="utf-8")
        return verification

    monkeypatch.setattr(ModelRegistry, "verify", verify_then_swap)
    response = client.post("/v1/registry/demo-drift/forecast", json={})
    assert response.status_code == 500
    assert "changed between verification and restore" in response.text


@pytest.mark.parametrize("name", ["%2E%2E", "Demo-Drift", "..%5Coutside"])
def test_invalid_registry_names_are_404(client: TestClient, name: str) -> None:
    """A URL segment that is not a valid model name never reaches the filesystem."""
    assert client.get(f"/v1/registry/{name}").status_code == 404
    assert client.post(f"/v1/registry/{name}/forecast", json={}).status_code == 404


def test_malformed_record_makes_the_listing_a_500_naming_the_file(
    client: TestClient, fixture: RegistryFixture
) -> None:
    broken = fixture.registry_root / "broken"
    broken.mkdir()
    (broken / "model.json").write_text(
        json.dumps({"registry_version": 1, "name": "broken"}), encoding="utf-8"
    )
    response = client.get("/v1/registry")
    assert response.status_code == 500
    assert "is malformed" in response.text
