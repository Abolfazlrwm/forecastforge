"""Scheduled monitoring batch job: drift and performance reports (ADR 0003).

The deployment-side half of the monitoring design: the library ships the
machinery, this script is the schedule's payload. It runs the two batch
monitors over a deterministic synthetic series — the same generator the
demos use, so every run is offline and reproducible — pins both windows
by SHA-256, applies the documented alert thresholds, and writes the
markdown reports plus a machine-readable summary.

The job is alert-clean on unchanged data: reference and recent windows
come from the same stationary process, so low PSI values and healthy MASE
ratios are the expected outcome. An alert therefore means something real
moved — a generator change, a threshold misconfiguration, or (when the
job is repointed at served histories) the data itself.

Exit codes are the delivery mechanism: 0 when no threshold is breached,
1 when any alert fires, so a scheduled CI job's failure notification is
the alert channel (see ``.github/workflows/monitoring.yml``).

Run::

    python -m pipelines.monitoring_report --out reports/monitoring
    # or: make monitoring-report
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from forecastforge.data import SyntheticConfig, SyntheticSource
from forecastforge.evaluation.backtest import BacktestConfig
from forecastforge.models import Drift, MovingAverage, Naive, SeasonalNaive
from forecastforge.monitoring import (
    AlertThresholds,
    DriftMonitor,
    PerformanceMonitor,
    evaluate_alerts,
)

# The fold layout both windows are scored on — the same shape the demos
# use, so the reference MASE is comparable with the demo backtests.
_FOLD_CONFIG = BacktestConfig(initial_train=120, horizon=5, step=20)

# Windows: a ~14-month reference window and a ~10-month recent window on
# business days — comfortably above the PSI noise floor the docs warn
# about for a 10-bin histogram.
_REFERENCE_ROWS = 300
_RECENT_ROWS = 204

# PSI bound for THIS job, calibrated against the empirical null of the
# same-window split (3000 permutations, these window sizes, 10 bins):
# median 0.071 — the documented floor — p99 ≈ 0.19, p99.9 ≈ 0.25, and a
# maximum of 0.265. The conventional 0.25 line is a ~1% false-positive
# rule here, which a nightly cadence trips every year or so; 0.30 sits
# above the observed null maximum while staying well under the readings
# that would indicate a real shift. Re-calibrate on window-size changes.
_PSI_MAX = 0.30


def _echo(text: str) -> None:
    """Write one line to stdout, flushing it (the CLI's own pattern).

    The lint configuration bans bare ``print`` across the repository; the
    helper exists for the same reason the CLI's does — a batch job whose
    stdout is the operator-facing report needs an explicit, flushed
    writer instead of an implicit print.
    """
    sys.stdout.write(text if text.endswith("\n") else f"{text}\n")
    sys.stdout.flush()


def build_series(*, seed: int, length: int) -> pd.DataFrame:
    """Generate the deterministic synthetic frame the job monitors."""
    config = SyntheticConfig(
        seed=seed,
        length=length,
        # Stationary by default: no regimes, so unchanged data keeps the
        # job green and the digests stable.
    )
    fetched = SyntheticSource(config).fetch(symbol="MON")
    return fetched.frame


def run_report(
    *,
    out_dir: Path,
    run_id: str,
    seed: int,
) -> int:
    """Run both monitors, write reports, return the process exit code."""
    frame = build_series(seed=seed, length=_REFERENCE_ROWS + _RECENT_ROWS)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise SystemExit("the synthetic frame must carry a DatetimeIndex")

    # --- drift: PSI over stationary features ----------------------------
    # Price *levels* are non-stationary by construction (the generator
    # compounds log-returns), so PSI on raw levels would fire on any long
    # enough window — a false alarm, not a finding. The monitored features
    # are the ones that should stay distributionally stable when nothing
    # has changed: the daily log-return and the log of volume.
    drift_features = pd.DataFrame(
        {
            "log_return": np.log(frame["close"] / frame["close"].shift(1)),
            "log_volume": np.log(frame["volume"]),
        }
    ).dropna()
    drift_reference = drift_features.iloc[: _REFERENCE_ROWS - 1]
    drift_recent = drift_features.iloc[-(_RECENT_ROWS - 1) :]
    drift_monitor = DriftMonitor(reference=drift_reference, threshold=_PSI_MAX)
    drift_report = drift_monitor.check(drift_recent, run_id=run_id)

    # --- performance: the same audited folds on both windows ------------
    close = frame["close"]
    models = {
        "naive": Naive(horizon=_FOLD_CONFIG.horizon),
        "seasonal_naive": SeasonalNaive(season=5, horizon=_FOLD_CONFIG.horizon),
        "moving_average": MovingAverage(window=20, horizon=_FOLD_CONFIG.horizon),
        "drift": Drift(horizon=_FOLD_CONFIG.horizon),
    }
    performance_monitor = PerformanceMonitor(
        reference=close.iloc[:_REFERENCE_ROWS],
        models=models,
        config=_FOLD_CONFIG,
    )
    performance_report = performance_monitor.score(close.iloc[-_RECENT_ROWS:], run_id=run_id)

    # --- thresholds: reports become alerts ------------------------------
    alerts = evaluate_alerts(
        drift=drift_report,
        performance=performance_report,
        thresholds=AlertThresholds(psi_max=_PSI_MAX),
    )

    # --- reports land where the scheduler can archive them --------------
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    target = out_dir / run_id
    target.mkdir(parents=True, exist_ok=True)
    (target / "drift.md").write_text(drift_report.to_markdown() + "\n")
    (target / "performance.md").write_text(performance_report.to_markdown() + "\n")
    summary = {
        "run_id": run_id,
        "generated_at": stamp,
        "generator": {"seed": seed, "rows": len(frame)},
        "reference": drift_monitor.reference_provenance,
        "recent": drift_report.recent,
        "drift": {
            "max_psi": drift_report.max_psi,
            "drifted": drift_report.drifted,
        },
        "performance": {
            "degradation": performance_report.degradation,
            "degraded": performance_report.degraded,
        },
        "alerts": [
            {"monitor": a.monitor, "subject": a.subject, "message": a.message} for a in alerts
        ],
    }
    (target / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    _echo(drift_report.to_markdown())
    _echo("")
    _echo(performance_report.to_markdown())
    _echo("")
    if alerts:
        _echo(f"{len(alerts)} alert(s):")
        for alert in alerts:
            _echo(f"  [{alert.monitor}] {alert.subject}: {alert.message}")
    else:
        _echo("no alerts — all thresholds hold")
    _echo(f"reports written to {target}")
    return 1 if alerts else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the ADR 0003 batch monitoring reports.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/monitoring"),
        help="Directory the reports are written to (default reports/monitoring).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Label recorded in the reports (default: today's UTC date).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2024,
        help="Seed of the synthetic generator (default 2024).",
    )
    args = parser.parse_args(argv)
    run_id = args.run_id or date.today().isoformat()
    return run_report(out_dir=args.out, run_id=run_id, seed=args.seed)


if __name__ == "__main__":
    sys.exit(main())
