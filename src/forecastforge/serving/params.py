"""The parameter policy of the stateless forecast route.

``POST /v1/forecast`` constructs a model from caller-supplied
``model_params``. The library constructors are written for trusted,
in-process callers: they accept any keyword the model understands —
including LightGBM's ``extra_params``, which is forwarded verbatim to
``lightgbm.train`` and can name files on the server — and they bound
cost only by what the history allows. An unauthenticated HTTP body is
not a trusted caller, so the serving layer applies its own allowlist
before any model is built:

* only the parameters listed here are accepted, per model;
* each value must have the declared type and lie inside the declared
  bounds — bounds sized so a single request cannot pin a worker on
  boosting rounds, ARIMA orders, or seasonal state counts;
* ``horizon`` is the request's own top-level field and is refused inside
  ``model_params`` rather than silently overwritten.

A model the policy does not list (only possible when a deployment
injects one into the catalog) accepts no parameters at all: the policy
fails closed. ``GET /v1/models`` publishes every rule through
:func:`describe_parameters`, so clients can discover the envelope
instead of probing it.

The bounds are a serving envelope, not a statement about the models:
library callers constructing models directly are unaffected.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Final

from forecastforge.core.errors import DataValidationError

__all__ = [
    "SERVABLE_PARAMETERS",
    "ParamRule",
    "describe_parameters",
    "validate_model_params",
]

_INTEGER: Final = "integer"
_NUMBER: Final = "number"
_CHOICE: Final = "choice"
_INTEGER_TUPLE: Final = "integer_tuple"
_KINDS: Final = frozenset({_INTEGER, _NUMBER, _CHOICE, _INTEGER_TUPLE})


@dataclass(frozen=True, slots=True)
class ParamRule:
    """The accepted type and range of one servable model parameter.

    Attributes:
        kind: ``integer``, ``number``, ``choice``, or ``integer_tuple``.
        description: What the parameter controls, as clients read it.
        minimum: Inclusive lower bound for ``integer`` and ``number``
            (exclusive when ``exclusive_minimum`` is set).
        maximum: Inclusive upper bound for ``integer`` and ``number``.
        exclusive_minimum: Whether ``minimum`` itself is refused.
        nullable: Whether JSON ``null`` is accepted (and passed as
            ``None``).
        choices: The accepted strings for a ``choice`` rule.
        items: Per-position inclusive ``(minimum, maximum)`` bounds for
            an ``integer_tuple`` rule; the tuple length is fixed by it.
    """

    kind: str
    description: str
    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: bool = False
    nullable: bool = False
    choices: tuple[str, ...] = ()
    items: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"unknown parameter rule kind {self.kind!r}")
        if self.kind == _INTEGER_TUPLE and not self.items:
            raise ValueError("an integer_tuple rule needs per-position bounds")

    def coerce(self, model: str, name: str, value: Any) -> Any:  # noqa: ANN401 - JSON value
        """Validate one caller value and return the value to construct with.

        Raises:
            DataValidationError: If the value has the wrong type or lies
                outside the rule's bounds.
        """
        where = f"model_params.{name} for '{model}'"
        if value is None:
            if self.nullable:
                return None
            raise DataValidationError(f"{where} must not be null")
        if self.kind == _INTEGER:
            number = _as_integer(value, where)
            self._check_bounds(number, where)
            return number
        if self.kind == _NUMBER:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise DataValidationError(f"{where} must be a number, got {_type_name(value)}")
            real = float(value)
            if not math.isfinite(real):
                raise DataValidationError(f"{where} must be finite, got {real}")
            self._check_bounds(real, where)
            return real
        if self.kind == _CHOICE:
            if value not in self.choices:
                accepted = ", ".join(repr(choice) for choice in self.choices)
                suffix = ", or null" if self.nullable else ""
                raise DataValidationError(
                    f"{where} must be one of {accepted}{suffix}; got {value!r}"
                )
            return value
        return self._coerce_tuple(value, model, name)

    def describe(self) -> dict[str, Any]:
        """The rule as JSON-shaped data for ``GET /v1/models``."""
        described: dict[str, Any] = {
            "kind": self.kind,
            "description": self.description,
            "nullable": self.nullable,
        }
        if self.minimum is not None:
            described["minimum"] = self.minimum
            described["exclusive_minimum"] = self.exclusive_minimum
        if self.maximum is not None:
            described["maximum"] = self.maximum
        if self.choices:
            described["choices"] = list(self.choices)
        if self.items:
            described["items"] = [list(bounds) for bounds in self.items]
        return described

    def _check_bounds(self, value: float, where: str) -> None:
        if self.minimum is not None:
            below = value <= self.minimum if self.exclusive_minimum else value < self.minimum
            if below:
                relation = "greater than" if self.exclusive_minimum else "at least"
                raise DataValidationError(
                    f"{where} must be {relation} {_render(self.minimum)}, got {_render(value)}"
                )
        if self.maximum is not None and value > self.maximum:
            raise DataValidationError(
                f"{where} must be at most {_render(self.maximum)}, got {_render(value)} "
                "(the serving envelope; see GET /v1/models)"
            )

    def _coerce_tuple(self, value: Any, model: str, name: str) -> tuple[int, ...]:  # noqa: ANN401
        where = f"model_params.{name} for '{model}'"
        if not isinstance(value, (list, tuple)):
            raise DataValidationError(
                f"{where} must be a list of {len(self.items)} integers, got {_type_name(value)}"
            )
        if len(value) != len(self.items):
            raise DataValidationError(
                f"{where} must have {len(self.items)} terms, got {len(value)}"
            )
        terms: list[int] = []
        for position, (term, (low, high)) in enumerate(zip(value, self.items, strict=True)):
            term_where = f"model_params.{name}[{position}] for '{model}'"
            number = _as_integer(term, term_where)
            if not low <= number <= high:
                raise DataValidationError(
                    f"{term_where} must be between {low} and {high}, got {number} "
                    "(the serving envelope; see GET /v1/models)"
                )
            terms.append(number)
        return tuple(terms)


def _as_integer(value: Any, where: str) -> int:  # noqa: ANN401 - JSON value
    """Accept a JSON integer, or a float with an integral value."""
    if isinstance(value, bool):
        raise DataValidationError(f"{where} must be an integer, got bool")
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise DataValidationError(f"{where} must be an integer, got {_render_value(value)}")


def _type_name(value: Any) -> str:  # noqa: ANN401
    return type(value).__name__


def _render(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def _render_value(value: Any) -> str:  # noqa: ANN401
    if isinstance(value, float):
        return str(value)
    return _type_name(value)


# The envelope. Upper bounds exist where a value drives per-request cost
# beyond what the history-length cap already bounds: boosting rounds and
# tree size (LightGBM), the number of estimated parameters (ARIMA orders),
# and the seasonal state count (Holt-Winters estimates one initial state
# per seasonal period).
_ARIMA_ORDER_BOUNDS = ((0, 10), (0, 2), (0, 10))
_ARIMA_SEASONAL_BOUNDS = ((0, 3), (0, 1), (0, 3), (0, 366))
_MAX_SEASONAL_PERIODS = 366
_MAX_BOOST_ROUNDS = 1_000
_MAX_LEAVES = 256
_MAX_MIN_DATA_IN_LEAF = 10_000
_MAX_RANDOM_STATE = 2**31 - 1

SERVABLE_PARAMETERS: Final[Mapping[str, Mapping[str, ParamRule]]] = {
    "naive": {},
    "seasonal_naive": {
        "season": ParamRule(_INTEGER, "Season length in observations.", minimum=1),
    },
    "moving_average": {
        "window": ParamRule(_INTEGER, "Trailing observations to average.", minimum=1),
    },
    "drift": {
        "window": ParamRule(
            _INTEGER,
            "Trailing observations the slope is estimated over; null uses the whole history.",
            minimum=2,
            nullable=True,
        ),
    },
    "ets": {
        "trend": ParamRule(
            _CHOICE, "Trend component, or null for none.", choices=("add", "mul"), nullable=True
        ),
        "seasonal": ParamRule(
            _CHOICE,
            "Seasonal component, or null for none; set together with seasonal_periods.",
            choices=("add", "mul"),
            nullable=True,
        ),
        "seasonal_periods": ParamRule(
            _INTEGER,
            "Seasonal cycle length; set together with seasonal.",
            minimum=2,
            maximum=_MAX_SEASONAL_PERIODS,
            nullable=True,
        ),
    },
    "arima": {
        "order": ParamRule(
            _INTEGER_TUPLE,
            "(p, d, q): autoregressive, differencing, and moving-average orders.",
            items=_ARIMA_ORDER_BOUNDS,
        ),
        "seasonal_order": ParamRule(
            _INTEGER_TUPLE,
            "(P, D, Q, s): seasonal orders and period; all zeros disables the seasonal part.",
            items=_ARIMA_SEASONAL_BOUNDS,
        ),
    },
    "lightgbm": {
        "num_boost_round": ParamRule(
            _INTEGER, "Boosting rounds per horizon step.", minimum=1, maximum=_MAX_BOOST_ROUNDS
        ),
        "learning_rate": ParamRule(
            _NUMBER, "Shrinkage per round.", minimum=0, exclusive_minimum=True, maximum=1
        ),
        "num_leaves": ParamRule(
            _INTEGER, "Maximum leaves per tree.", minimum=2, maximum=_MAX_LEAVES
        ),
        "min_data_in_leaf": ParamRule(
            _INTEGER, "Minimum rows per leaf.", minimum=1, maximum=_MAX_MIN_DATA_IN_LEAF
        ),
        "random_state": ParamRule(
            _INTEGER, "Seed for a reproducible fit.", minimum=0, maximum=_MAX_RANDOM_STATE
        ),
    },
}


def validate_model_params(model: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Check caller ``model_params`` against the policy and coerce them.

    Args:
        model: The catalog identifier the request names.
        params: The request's ``model_params`` mapping.

    Returns:
        The validated parameters, ready to merge over the catalog
        defaults (ARIMA orders arrive as JSON lists and leave as tuples).

    Raises:
        DataValidationError: If a parameter is not servable for the
            model, is ``horizon``, or fails its rule. Mapped to HTTP 422.
    """
    if "horizon" in params:
        raise DataValidationError(
            "model_params must not carry 'horizon'; set the request's top-level horizon field"
        )
    rules = SERVABLE_PARAMETERS.get(model, {})
    unknown = sorted(set(params) - set(rules))
    if unknown:
        accepted = ", ".join(sorted(rules)) or "none"
        raise DataValidationError(
            f"model_params for '{model}' carries unsupported parameter(s) "
            f"{', '.join(unknown)}; the serving API accepts: {accepted}"
        )
    return {name: rules[name].coerce(model, name, value) for name, value in params.items()}


def describe_parameters(model: str) -> dict[str, dict[str, Any]]:
    """The servable parameters of one model, as ``GET /v1/models`` lists them."""
    return {name: rule.describe() for name, rule in SERVABLE_PARAMETERS.get(model, {}).items()}
