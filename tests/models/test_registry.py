"""Tests for the shared model catalog.

The catalog is the single source of truth for model construction: the
benchmarks, the serving API, and the monitoring jobs all build models
from it, so its identifiers and defaults are pinned here.
"""

from __future__ import annotations

import pytest

from forecastforge.core.errors import MissingOptionalDependencyError
from forecastforge.evaluation.benchmark import BenchmarkConfig, build_models
from forecastforge.models import model_catalog
from forecastforge.models import statistical as statistical_module
from forecastforge.models.registry import ModelSpec


def test_catalog_carries_every_shipped_model() -> None:
    assert set(model_catalog()) == {
        "naive",
        "seasonal_naive",
        "moving_average",
        "drift",
        "ets",
        "arima",
        "lightgbm",
    }


def test_catalog_returns_a_fresh_mapping_on_every_call() -> None:
    catalog = model_catalog()
    catalog["naive"] = ModelSpec(name="naive", build=lambda **kw: None)
    assert "naive" in catalog
    # A second call must not observe the caller's mutation.
    assert "naive" in model_catalog()
    assert model_catalog()["naive"].build.__name__ != "<lambda>"


def test_baseline_specs_carry_no_extra() -> None:
    catalog = model_catalog()
    for name in ("naive", "seasonal_naive", "moving_average", "drift"):
        assert catalog[name].extra is None, name


def test_optional_specs_name_the_models_extra() -> None:
    catalog = model_catalog()
    for name in ("ets", "arima", "lightgbm"):
        assert catalog[name].extra == "models", name


def test_lightgbm_declares_its_feature_requirement() -> None:
    catalog = model_catalog()
    assert catalog["lightgbm"].requires_features is True
    assert catalog["naive"].requires_features is False


def test_benchmark_defaults_are_pinned_in_the_catalog() -> None:
    catalog = model_catalog()
    # The benchmark's parameter choices live here, not in a second table.
    assert dict(catalog["arima"].default_params) == {"order": (1, 1, 0)}
    assert dict(catalog["moving_average"].default_params) == {"window": 20}
    assert dict(catalog["drift"].default_params) == {"window": 20}


def test_catalog_construction_matches_build_models() -> None:
    """The benchmark's model set must be the catalog minus missing extras."""
    catalog = model_catalog()
    built = build_models(BenchmarkConfig(seeds=(1,), length=800, horizon=5, season=7))
    assert set(built) <= set(catalog)
    # In this CI environment the models extra is installed, so every
    # catalog entry must be constructable — the sets are equal.
    try:
        catalog["ets"].build(horizon=5)
    except MissingOptionalDependencyError:
        pytest.skip("statsmodels not installed; catalog subset is asserted above")
    assert set(built) == set(catalog)


def test_optional_model_construction_raises_naming_the_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Construction without the dependency raises, naming the extra.

    The module-level optional import is forced to ``None`` so the test is
    deterministic in every environment, including CI where statsmodels is
    installed.
    """
    monkeypatch.setattr(statistical_module, "_ARIMA", None)
    catalog = model_catalog()
    spec = catalog["arima"]
    with pytest.raises(MissingOptionalDependencyError, match="models"):
        spec.build(order=(1, 1, 0), horizon=5)
