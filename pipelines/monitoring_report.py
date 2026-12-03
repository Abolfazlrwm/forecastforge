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
import os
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
    WebhookSink,
    evaluate_alerts,
)
from forecastforge.monitoring.provenance import frame_digest
from forecastforge.serving.request_log import frame_from_record, read_request_log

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


def load_served_frame(request_log: Path) -> tuple[pd.DataFrame, str]:
    """Rebuild the most recent served history from a request log.

    The frame is reconstructed exactly as the serving application built
    it, then audited: :func:`frame_digest` of the reconstruction must
    equal the ``history_sha256`` the served response carried, so a
    truncated, reordered, or hand-edited log fails here instead of
    silently changing what the monitors compute.

    Returns:
        The history frame and the served digest it was verified against.

    Raises:
        SystemExit: When the log is empty or a record fails its digest
            audit.
    """
    records = list(read_request_log(request_log))
    if not records:
        raise SystemExit(
            f"{request_log} carries no served requests; run the API with "
            "FORECASTFORGE_SERVING_REQUEST_LOG set first"
        )
    record = records[-1]
    frame = frame_from_record(record)
    recomputed = frame_digest(frame)
    if recomputed != record.history_sha256:
        raise SystemExit(
            f"digest audit failed for the served request at {record.ts}: the log "
            f"rebuilds to {recomputed[:16]}... but the response pinned "
            f"{record.history_sha256[:16]}...; the log is not intact"
        )
    return frame, record.history_sha256


def run_report(
    *,
    out_dir: Path,
    run_id: str,
    seed: int,
    request_log: Path | None = None,
    webhook: WebhookSink | None = None,
) -> int:
    """Run both monitors, write reports, return the process exit code.

    With ``request_log`` set, the monitored frame is the most recent
    served history instead of the synthetic generator — the served
    mode ADR 0003's rollout describes. The windows, monitors,
    thresholds, and report formats are identical in both modes: the
    data source is the only thing that changes.

    With ``webhook`` set, alerts are routed to the sink after the
    reports are written (ADR 0007): the delivery outcome is echoed,
    pinned into ``summary.json``, and never raised — a sink that is
    down must not crash the job that found the alerts. Only non-empty
    alert lists are delivered: an all-clear run POSTs nothing, so a
    sink operator sees real breaches only.
    """
    if request_log is not None:
        frame, served_digest = load_served_frame(request_log)
        source_block: dict[str, object] = {
            "mode": "served",
            "request_log": str(request_log),
            "history_sha256": served_digest,
            "rows": len(frame),
        }
    else:
        frame = build_series(seed=seed, length=_REFERENCE_ROWS + _RECENT_ROWS)
        source_block = {"mode": "synthetic", "seed": seed, "rows": len(frame)}
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise SystemExit("the monitored frame must carry a DatetimeIndex")
    if len(frame) < _REFERENCE_ROWS + _RECENT_ROWS:
        raise SystemExit(
            f"the monitored frame carries {len(frame)} rows; the job cuts a "
            f"{_REFERENCE_ROWS}-row reference and a {_RECENT_ROWS}-row recent "
            "window, so it needs at least "
            f"{_REFERENCE_ROWS + _RECENT_ROWS} — serve a longer history or "
            "lower the window constants"
        )

    # --- drift: PSI over stationary features ----------------------------
    # Price *levels* are non-stationary by construction (the generator
    # compounds log-returns, and served price histories compound the same
    # way), so PSI on raw levels would fire on any long enough window —
    # a false alarm, not a finding. The monitored features are the ones
    # that should stay distributionally stable when nothing has changed:
    # the daily log-return, plus the log of volume when the served
    # history carries it.
    target = "close" if "close" in frame.columns else frame.columns[0]
    features: dict[str, pd.Series] = {"log_return": np.log(frame[target] / frame[target].shift(1))}
    if "volume" in frame.columns:
        features["log_volume"] = np.log(frame["volume"].astype(float))
    drift_features = pd.DataFrame(features).dropna()
    drift_reference = drift_features.iloc[: _REFERENCE_ROWS - 1]
    drift_recent = drift_features.iloc[-(_RECENT_ROWS - 1) :]
    drift_monitor = DriftMonitor(reference=drift_reference, threshold=_PSI_MAX)
    drift_report = drift_monitor.check(drift_recent, run_id=run_id)

    # --- performance: the same audited folds on both windows ------------
    close = frame[target]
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
        "source": source_block,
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

    # --- delivery: route the alerts, record the outcome -----------------
    webhook_block: dict[str, object] | None = None
    if webhook is not None:
        delivery = webhook.deliver(alerts)
        webhook_block = {
            "url": webhook.url,
            "delivered": delivery.delivered,
            "status_code": delivery.status_code,
            "attempts": delivery.attempts,
            "detail": delivery.detail,
            "alert_count": delivery.alert_count,
        }
        _echo(delivery.summary_line())
        summary["webhook"] = webhook_block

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
    parser.add_argument(
        "--request-log",
        type=Path,
        default=None,
        help=(
            "Monitor the most recent served history from this JSONL request "
            "log instead of the synthetic generator (the served mode the "
            "monitoring docs describe)."
        ),
    )
    parser.add_argument(
        "--webhook-url",
        default=None,
        help=(
            "Route fired alerts to this webhook (ADR 0007); overrides the "
            "FORECASTFORGE_MONITORING_WEBHOOK environment variable. Without "
            "either, alerts stay in the report and the exit code."
        ),
    )
    parser.add_argument(
        "--webhook-header",
        action="append",
        default=None,
        metavar="NAME:VALUE",
        help=(
            "Extra header for the webhook sink (repeatable), e.g. "
            "'Authorization: Bearer ...' — keep the token in the "
            "deployment's environment, not in a committed command."
        ),
    )
    args = parser.parse_args(argv)
    run_id = args.run_id or date.today().isoformat()
    webhook = _webhook_from_args(args.webhook_url, args.webhook_header)
    return run_report(
        out_dir=args.out,
        run_id=run_id,
        seed=args.seed,
        request_log=args.request_log,
        webhook=webhook,
    )


def _webhook_from_args(url: str | None, headers: list[str] | None) -> WebhookSink | None:
    """Build the sink from CLI arguments and the environment fallback.

    The environment variable is the deployment's configuration path —
    a scheduled job reads the URL from its secrets, so no token lands
    in a committed command line.

    Raises:
        SystemExit: When a header is not a ``NAME: VALUE`` pair or the
            URL is not an http(s) URL — misconfiguration fails fast,
            before any monitor runs.
    """
    resolved_url = url or os.environ.get("FORECASTFORGE_MONITORING_WEBHOOK")
    if resolved_url is None:
        return None
    parsed: dict[str, str] = {}
    for entry in headers or []:
        name, separator, value = entry.partition(":")
        if not separator or not name.strip():
            raise SystemExit(f"--webhook-header expects 'NAME: VALUE', got {entry!r}")
        parsed[name.strip()] = value.strip()
    try:
        return WebhookSink(resolved_url, headers=parsed)
    except ValueError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    sys.exit(main())
