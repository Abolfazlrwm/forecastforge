"""Unit tests for the serving parameter policy (forecastforge.serving.params).

The policy is the boundary between an unauthenticated JSON body and the
model constructors: every catalog model must have a declared policy,
only declared parameters pass, and each passes only with the declared
type and inside the declared bounds.
"""

from __future__ import annotations

import pytest

from forecastforge.core.errors import DataValidationError
from forecastforge.models.registry import model_catalog
from forecastforge.serving.params import (
    SERVABLE_PARAMETERS,
    ParamRule,
    describe_parameters,
    validate_model_params,
)


def test_every_catalog_model_declares_a_policy() -> None:
    """Adding a model to the catalog forces a decision about its HTTP surface."""
    assert set(SERVABLE_PARAMETERS) == set(model_catalog())


def test_catalog_defaults_pass_their_own_policy() -> None:
    for name, spec in model_catalog().items():
        validate_model_params(name, dict(spec.default_params))


def test_unlisted_model_accepts_no_parameters() -> None:
    assert validate_model_params("injected", {}) == {}
    with pytest.raises(DataValidationError, match="accepts: none"):
        validate_model_params("injected", {"season": 5})


def test_horizon_is_refused_before_anything_else() -> None:
    with pytest.raises(DataValidationError, match="top-level horizon"):
        validate_model_params("naive", {"horizon": 3})


def test_unknown_parameters_are_listed_with_the_accepted_ones() -> None:
    with pytest.raises(DataValidationError, match=r"extra_params; the serving API accepts: "):
        validate_model_params("lightgbm", {"extra_params": {}})


@pytest.mark.parametrize(
    ("value", "expected"),
    [(7, 7), (7.0, 7), (2**40, 2**40)],
)
def test_integer_rule_accepts_integral_values(value: object, expected: int) -> None:
    assert validate_model_params("seasonal_naive", {"season": value}) == {"season": expected}


@pytest.mark.parametrize(
    ("value", "fragment"),
    [
        (2.5, "must be an integer, got 2.5"),
        (True, "got bool"),
        ("7", "got str"),
        (None, "must not be null"),
        (0, "must be at least 1, got 0"),
        ([7], "got list"),
    ],
)
def test_integer_rule_rejects(value: object, fragment: str) -> None:
    with pytest.raises(DataValidationError, match=fragment):
        validate_model_params("seasonal_naive", {"season": value})


def test_nullable_integer_accepts_null() -> None:
    assert validate_model_params("drift", {"window": None}) == {"window": None}
    with pytest.raises(DataValidationError, match="at least 2"):
        validate_model_params("drift", {"window": 1})


def test_number_rule_bounds_and_finiteness() -> None:
    assert validate_model_params("lightgbm", {"learning_rate": 1}) == {"learning_rate": 1.0}
    with pytest.raises(DataValidationError, match="greater than 0"):
        validate_model_params("lightgbm", {"learning_rate": 0})
    with pytest.raises(DataValidationError, match="at most 1"):
        validate_model_params("lightgbm", {"learning_rate": 1.5})
    with pytest.raises(DataValidationError, match="finite"):
        validate_model_params("lightgbm", {"learning_rate": float("nan")})
    with pytest.raises(DataValidationError, match="must be a number"):
        validate_model_params("lightgbm", {"learning_rate": "fast"})
    with pytest.raises(DataValidationError, match="must be a number"):
        validate_model_params("lightgbm", {"learning_rate": False})


def test_choice_rule() -> None:
    assert validate_model_params("ets", {"trend": "mul", "seasonal": None}) == {
        "trend": "mul",
        "seasonal": None,
    }
    with pytest.raises(DataValidationError, match=r"one of 'add', 'mul', or null"):
        validate_model_params("ets", {"trend": "exp"})


def test_integer_tuple_rule_coerces_lists_to_tuples() -> None:
    assert validate_model_params("arima", {"order": [2, 1, 0]}) == {"order": (2, 1, 0)}


@pytest.mark.parametrize(
    ("order", "fragment"),
    [
        ([1, 1], "must have 3 terms"),
        ([11, 0, 0], r"order\[0\] for 'arima' must be between 0 and 10"),
        ([1, 3, 0], r"order\[1\] for 'arima' must be between 0 and 2"),
        ([1, True, 0], r"order\[1\] for 'arima' must be an integer, got bool"),
        ("110", "must be a list of 3 integers"),
    ],
)
def test_integer_tuple_rule_rejects(order: object, fragment: str) -> None:
    with pytest.raises(DataValidationError, match=fragment):
        validate_model_params("arima", {"order": order})


def test_describe_publishes_bounds_and_kinds() -> None:
    described = describe_parameters("lightgbm")
    assert described["learning_rate"] == {
        "kind": "number",
        "description": "Shrinkage per round.",
        "nullable": False,
        "minimum": 0,
        "exclusive_minimum": True,
        "maximum": 1,
    }
    assert describe_parameters("ets")["trend"]["choices"] == ["add", "mul"]
    assert describe_parameters("injected") == {}


def test_rules_refuse_an_unknown_kind_or_an_unbounded_tuple() -> None:
    with pytest.raises(ValueError, match="unknown parameter rule kind"):
        ParamRule("matrix", "not a kind")
    with pytest.raises(ValueError, match="per-position bounds"):
        ParamRule("integer_tuple", "no bounds")
