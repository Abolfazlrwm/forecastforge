"""Constructor argument checks shared by the forecasters.

Integer-valued hyperparameters (horizons, seasons, windows, tree sizes)
are used as slice bounds, array lengths, and list indices. A fractional
or boolean value passes a bare ``value <= 0`` check and then fails deep
inside ``fit`` or ``predict`` with an unrelated ``TypeError`` — or, for
``True``, silently means ``1``. Rejecting them at construction keeps the
failure where the mistake is and inside the library's own error type.
"""

from __future__ import annotations

from numbers import Integral

from forecastforge.core.errors import DataValidationError

__all__ = ["require_int"]


def require_int(name: str, value: object, *, minimum: int) -> int:
    """Return ``value`` as an ``int`` after checking its type and lower bound.

    Any :class:`numbers.Integral` is accepted (so NumPy integers read from
    a config work); ``bool`` is refused even though it subclasses ``int``.

    Args:
        name: Parameter name, used in the error message.
        value: The candidate value.
        minimum: Inclusive lower bound.

    Returns:
        The value as a plain ``int``.

    Raises:
        DataValidationError: If ``value`` is not an integer or is below
            ``minimum``.
    """
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise DataValidationError(f"{name} must be an integer, got {value!r}")
    number = int(value)
    if number < minimum:
        qualifier = "positive" if minimum == 1 else f"at least {minimum}"
        raise DataValidationError(f"{name} must be {qualifier}, got {number}")
    return number
