"""A minimal Prometheus text-format metrics registry.

ADR 0002 and ADR 0003 commit the serving process to a pull-based
``/metrics`` endpoint in the Prometheus exposition format. This module
implements the counters, gauges, and histograms the API exports — in the
standard text format, with no monitoring client dependency — so a plain
HTTP GET is all the deployment needs to scrape.

All values are recorded in a thread-safe registry, and :meth:`render`
emits lines in a deterministic (sorted) order so scrapes are comparable.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

__all__ = ["MetricsRegistry", "default_registry"]


def _escape_label(value: object) -> str:
    """Escape a label value per the Prometheus exposition format."""
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_value(value: float) -> str:
    """Render a sample value the way the text format expects."""
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))


@dataclass(frozen=True, slots=True)
class Metric:
    """One metric family: its name, help string, and type."""

    name: str
    help: str
    type: str  # "counter", "gauge", or "histogram"


@dataclass
class _Sample:
    value: float = 0.0
    count: int = 0
    sum: float = 0.0


class MetricsRegistry:
    """Collect counters, gauges, and histograms behind one lock.

    A metric is created implicitly on first use, with its label names
    fixed by the first observation. Samples are keyed by their full label
    mapping, so ``ff_http_requests_total{route="/v1/forecast",status="200"}``
    and the ``status="500"`` variant are distinct time series under one
    family.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._families: dict[str, Metric] = {}
        self._samples: dict[tuple[str, tuple[tuple[str, str], ...]], _Sample] = {}

    # -- registration -----------------------------------------------------

    def _family(self, name: str, help_text: str, metric_type: str) -> Metric:
        family = Metric(name=name, help=help_text, type=metric_type)
        with self._lock:
            existing = self._families.get(name)
            if existing is not None and existing != family:
                raise ValueError(f"metric '{name}' already registered with different metadata")
            self._families[name] = family
        return family

    def _key(
        self, name: str, labels: Mapping[str, object]
    ) -> tuple[str, tuple[tuple[str, str], ...]]:
        return name, tuple(sorted((key, str(value)) for key, value in labels.items()))

    def _sample(self, name: str, labels: Mapping[str, object]) -> _Sample:
        key = self._key(name, labels)
        sample = self._samples.get(key)
        if sample is None:
            sample = _Sample()
            self._samples[key] = sample
        return sample

    # -- updates ----------------------------------------------------------

    def inc(
        self,
        name: str,
        *,
        help_text: str,
        labels: Mapping[str, object] | None = None,
        amount: float = 1.0,
    ) -> None:
        """Increment a counter by ``amount`` (non-negative)."""
        self._family(name, help_text, "counter")
        with self._lock:
            self._sample(name, labels or {}).value += amount

    def set(
        self, name: str, *, help_text: str, labels: Mapping[str, object] | None = None, value: float
    ) -> None:
        """Set a gauge to ``value``."""
        self._family(name, help_text, "gauge")
        with self._lock:
            self._sample(name, labels or {}).value = value

    def observe(
        self, name: str, *, help_text: str, labels: Mapping[str, object] | None = None, value: float
    ) -> None:
        """Record one observation in a summary family (count and sum)."""
        self._family(name, help_text, "summary")
        with self._lock:
            sample = self._sample(name, labels or {})
            sample.count += 1
            sample.sum += value

    # -- rendering --------------------------------------------------------

    def render(self) -> str:
        """Render every metric in the Prometheus text exposition format.

        Lines are sorted by family name and then by label key, so two
        scrapes of an unchanged registry produce byte-identical output.
        """
        with self._lock:
            lines: list[str] = []
            for family in sorted(self._families.values(), key=lambda f: f.name):
                lines.append(f"# HELP {family.name} {family.help}")
                lines.append(f"# TYPE {family.name} {family.type}")
                for (name, labels), sample in self._samples.items():
                    if name != family.name:
                        continue
                    label_text = ""
                    if labels:
                        pairs = ",".join(f'{key}="{_escape_label(value)}"' for key, value in labels)
                        label_text = f"{{{pairs}}}"
                    if family.type == "summary":
                        lines.append(
                            f"{family.name}_count{label_text} {_format_value(sample.count)}"
                        )
                        lines.append(f"{family.name}_sum{label_text} {_format_value(sample.sum)}")
                    else:
                        lines.append(f"{family.name}{label_text} {_format_value(sample.value)}")
            return "\n".join(lines) + "\n"

    def __iter__(self) -> Iterator[Metric]:
        return iter(sorted(self._families.values(), key=lambda f: f.name))


#: The process-wide registry the serving application writes to.
default_registry = MetricsRegistry()
