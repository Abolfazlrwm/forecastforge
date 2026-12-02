"""Experiment tracking: digest-pinned run directories, without a server.

Implemented per :doc:`ADR 0004 </adr/0004-track-runs-as-digest-pinned-directories>`:
a run is a directory under the store root (default ``mlruns/``) carrying
a ``run.json`` and an ``artifacts/`` folder. Parameters, metrics, tags,
data provenance, and artifacts are all recorded; data frames are pinned
by :func:`forecastforge.monitoring.provenance.frame_digest` — the one
digest formula every other component quotes — and artifacts by the
SHA-256 of their bytes. :meth:`~forecastforge.tracking.run.Run.finish`
freezes a run, and the frozen record is what makes it auditable.

The store is part of the core install on purpose: tracking must work
wherever the evaluation stack works, so it depends on nothing beyond
the standard library and pandas. There is no server and no resident
daemon; the model registry (ADR 0005) builds on these records —
see :mod:`forecastforge.registry`.

Usage::

    from forecastforge.tracking import RunStore

    store = RunStore()
    run = store.start_run("pipeline", params={"seed": 2024})
    run.log_metrics({"mase": 0.98})
    run.finish()
    print(store.latest().metrics)
"""

from __future__ import annotations

from forecastforge.tracking.run import RUN_RECORD_VERSION, Run, load_run_record
from forecastforge.tracking.store import DEFAULT_STORE_ROOT, RunRecord, RunStore

__all__ = [
    "DEFAULT_STORE_ROOT",
    "RUN_RECORD_VERSION",
    "Run",
    "RunRecord",
    "RunStore",
    "load_run_record",
]
