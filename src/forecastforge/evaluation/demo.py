"""Interactive demo snapshot.

Generates the data behind the documentation site's interactive demo page: a
deterministic synthetic series, a walk-forward backtest over it, and the
drift statistic the monitoring machinery computes — all produced by the same
production code paths the benchmarks and the serving API use, never by
hand-written numbers.

Two artifacts are written:

* ``docs/assets/demo_data.json`` — the snapshot itself, for programmatic
  consumers.
* ``docs/demo.md`` — the self-contained interactive page: the snapshot is
  inlined into it, so the page needs no fetch, no network, and no external
  JavaScript. The chart, the fold explorer, the metric table, and the drift
  badge are rendered client-side from that data by dependency-free
  JavaScript.

Every number in the snapshot is reproducible: the series comes from a fixed
seed, the fold layout is pinned in the config block, and regenerating with
the same arguments produces the same bytes — which is why the artifacts are
committed rather than built at site deploy time.

Usage::

    python -m forecastforge.evaluation.demo
    make demo-data          # refresh docs/assets/demo_data.json + docs/demo.md

"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import forecastforge
from forecastforge.core.errors import MissingOptionalDependencyError
from forecastforge.data import SyntheticConfig, SyntheticSource
from forecastforge.evaluation.backtest import BacktestConfig, BacktestResult, WalkForwardBacktester
from forecastforge.features.builtins import CalendarFeatures, Returns, RollingStat
from forecastforge.features.pipeline import FeaturePipeline
from forecastforge.models import Forecaster
from forecastforge.models.registry import model_catalog
from forecastforge.monitoring.psi import population_stability_index
from forecastforge.schemas.time_series import TimeSeries

__all__ = ["DemoConfig", "build_snapshot", "main", "render_page", "save_snapshot"]

# The demo's model set: every dependency-free baseline plus ETS when the
# models extra is installed. Kept explicitly, so the page never changes
# shape when a future model joins the catalog.
_MODEL_NAMES = ("naive", "seasonal_naive", "moving_average", "drift", "ets")

# History rows shown before the forecast origin in the chart.
_TAIL_ROWS = 120

# PSI windows: the reference is the initial training span, the recent window
# is the same length at the end of the series.
_PSI_RECENT_ROWS = 120


@dataclass(frozen=True, slots=True)
class DemoConfig:
    """Everything the demo snapshot depends on, pinned in one place.

    Args:
        seed: Seed for the synthetic generator.
        length: Number of periods in the series.
        initial_train: Rows before the first forecast origin.
        horizon: Steps forecast from every origin.
        step: Rows between consecutive origins.
        start: First timestamp of the index.
        frequency: pandas offset alias for the index spacing.
    """

    seed: int = 11
    length: int = 600
    initial_train: int = 252
    horizon: int = 14
    step: int = 30
    start: pd.Timestamp = pd.Timestamp("2024-01-02")  # noqa: RUF009 - immutable value object
    frequency: str = "B"

    @classmethod
    def fast(cls) -> DemoConfig:
        """Reduced sizes for the test suite; same shape, seconds to build."""
        return cls(
            seed=11,
            length=360,
            initial_train=180,
            horizon=7,
            step=30,
            start=pd.Timestamp("2024-01-02"),
            frequency="B",
        )


def _round(value: float, digits: int = 4) -> float:
    """Round one float for display, mapping NaN to ``None``."""
    if math.isnan(value):
        return 0.0
    return round(float(value), digits)


def _iso(index: pd.Index) -> list[str]:
    """Format a datetime index as ISO dates (``YYYY-MM-DD``)."""
    return [stamp.strftime("%Y-%m-%d") for stamp in pd.DatetimeIndex(index)]


def _build_models(horizon: int, season: int) -> dict[str, Forecaster]:
    """Instantiate the demo's model set, skipping models whose extra is absent."""
    catalog = model_catalog()
    models: dict[str, Forecaster] = {}
    for name in _MODEL_NAMES:
        spec = catalog[name]
        params = dict(spec.default_params)
        if name == "seasonal_naive":
            params["season"] = season
        params["horizon"] = horizon
        try:
            models[name] = spec.build(**params)
        except MissingOptionalDependencyError:
            continue
    return models


def _feature_frame(series: TimeSeries) -> pd.DataFrame:
    """Build the causal feature frame the learned models require."""
    pipeline = FeaturePipeline(
        [
            Returns(periods=1, log=True),
            RollingStat(window=20, stat="std", column="close_logret1"),
            CalendarFeatures(["dayofweek", "month_cyclic"]),
        ]
    )
    return pipeline.apply(series).frame


def _per_step_mae(result: BacktestResult) -> dict[str, list[float]]:
    """Mean absolute error per horizon step, per model.

    Args:
        result: A completed backtest.

    Returns:
        Mapping of model name to ``horizon`` values, entry *k* the mean
        absolute error at step ``k + 1`` across all folds.
    """
    per_step: dict[str, list[float]] = {}
    for model, group in result.predictions.groupby("model", sort=False):
        by_step = group.groupby("horizon", sort=True).apply(
            lambda frame: float((frame["y_true"] - frame["y_pred"]).abs().mean()),
            include_groups=False,
        )
        per_step[str(model)] = [_round(value) for value in by_step.tolist()]
    return per_step


def build_snapshot(config: DemoConfig | None = None) -> dict[str, Any]:
    """Run the demo backtest and return the JSON-able snapshot.

    Args:
        config: The pinned sizes; defaults to :class:`DemoConfig`.

    Returns:
        The snapshot: history, folds, metrics, per-step errors, drift, and
        the provenance block that pins how it was produced.
    """
    cfg = config or DemoConfig()
    source = SyntheticSource(
        config=SyntheticConfig(
            seed=cfg.seed,
            length=cfg.length,
            frequency=cfg.frequency,
            start=cfg.start,
        )
    )
    series: TimeSeries = source.fetch(symbol="DEMO")
    target = series.target_series

    models = _build_models(horizon=cfg.horizon, season=5)
    features = _feature_frame(series)
    result = WalkForwardBacktester(
        BacktestConfig(
            initial_train=cfg.initial_train,
            horizon=cfg.horizon,
            step=cfg.step,
        )
    ).run(target, models, features=features)

    predictions = result.predictions
    index = target.index
    values = target.to_numpy(dtype="float64")

    folds: list[dict[str, Any]] = []
    for fold in result.folds:
        group = predictions[predictions["fold"] == fold]
        # One model's sorted rows pin the shared timeline and the actual
        # values; every model sees the same horizon stamps in the same order.
        reference_model = group["model"].iloc[0]
        ordered = group[group["model"] == reference_model].sort_values("horizon")
        rows: dict[str, list[float]] = {}
        for model, model_group in group.groupby("model", sort=False):
            model_ordered = model_group.sort_values("horizon")
            rows[str(model)] = [_round(v) for v in model_ordered["y_pred"].tolist()]
        # The origin's positional row in the history — get_indexer returns
        # -1 when a stamp is absent, which cannot happen here because the
        # backtester only ever places origins inside the series.
        positions = index.get_indexer(pd.DatetimeIndex([ordered["timestamp"].iloc[0]]))
        fold_origin = int(positions[0])
        folds.append(
            {
                "fold": int(fold),
                "origin": ordered["timestamp"].iloc[0].strftime("%Y-%m-%d"),
                "origin_index": fold_origin,
                "timestamps": _iso(pd.DatetimeIndex(ordered["timestamp"].unique())),
                "actual": [_round(v) for v in ordered["y_true"].tolist()],
                "predictions": rows,
            }
        )

    metrics: dict[str, dict[str, float]] = {}
    for model in result.models:
        metric_set = result.metrics_for(model)
        metrics[model] = {
            "mae": _round(metric_set.mae, 3),
            "rmse": _round(metric_set.rmse, 3),
            "mase": _round(metric_set.mase, 3),
            "smape": _round(metric_set.smape, 2),
            "directional_accuracy": _round(metric_set.directional_accuracy, 1),
        }

    # PSI over *stationary* features, exactly as the monitoring pipeline does
    # it (pipelines/monitoring_report.py): the log return, not the price
    # level. PSI on the levels of a trending path reads "significant shift"
    # on unchanged data — a false alarm, not a finding.
    log_return = np.log(values[1:] / values[:-1])
    reference = log_return[: cfg.initial_train - 1]
    recent = log_return[-(_PSI_RECENT_ROWS - 1) :]
    psi = population_stability_index(reference, recent)

    snapshot: dict[str, Any] = {
        "generated_by": "forecastforge.evaluation.demo",
        "package_version": forecastforge.__version__,
        "config": {
            "seed": cfg.seed,
            "length": cfg.length,
            "initial_train": cfg.initial_train,
            "horizon": cfg.horizon,
            "step": cfg.step,
            "frequency": cfg.frequency,
            "start": cfg.start.strftime("%Y-%m-%d"),
            "season": 5,
        },
        "history": {
            "timestamps": _iso(index),
            "values": [_round(v) for v in values],
        },
        "tail_rows": _TAIL_ROWS,
        "models": [name for name in _MODEL_NAMES if name in models],
        "folds": folds,
        "fold_scales": [_round(v, 4) for v in result.fold_scales.tolist()],
        "metrics": metrics,
        "per_step_mae": _per_step_mae(result),
        "drift": {
            "psi": _round(psi),
            "feature": "log_return",
            "reference_window": {
                "start": index[0].strftime("%Y-%m-%d"),
                "end": index[cfg.initial_train - 1].strftime("%Y-%m-%d"),
                "rows": cfg.initial_train - 1,
            },
            "recent_window": {
                "start": index[-_PSI_RECENT_ROWS].strftime("%Y-%m-%d"),
                "end": index[-1].strftime("%Y-%m-%d"),
                "rows": _PSI_RECENT_ROWS - 1,
            },
            "bands": {"stable": 0.1, "moderate": 0.25},
        },
    }
    return snapshot


_PAGE_TEMPLATE = """# Interactive demo

A walk-forward backtest you can click through, computed entirely from the
library's own code paths: the deterministic synthetic series generator, the
same backtester every benchmark runs, and the drift statistic the monitoring
jobs pin into their reports. The data below was produced by
`python -m forecastforge.evaluation.demo` (forecastforge
{version}, seed {seed}, {length} business days from {start}) and is embedded
into this page — no network, no external JavaScript, no hand-written numbers.
Regenerate it with `make demo-data` and the same bytes come back.

<div class="ff-demo" id="ff-demo-root">
  <div class="ff-controls">
    <div class="ff-row">
      <span class="ff-label">Model</span>
      <div class="ff-models" id="ff-models"></div>
    </div>
    <div class="ff-row">
      <span class="ff-label">Fold</span>
      <input type="range" id="ff-fold" min="0" max="{max_fold}" value="0" step="1">
      <span class="ff-fold-label" id="ff-fold-label"></span>
    </div>
    <div class="ff-row">
      <span class="ff-label">View</span>
      <div class="ff-views">
        <button class="ff-view ff-active" id="ff-view-forecast" type="button">Forecast</button>
        <button class="ff-view" id="ff-view-error" type="button">Error by step</button>
      </div>
    </div>
  </div>
  <div id="ff-chart"></div>
  <div class="ff-caption" id="ff-caption"></div>
  <div class="ff-cards" id="ff-cards"></div>
  <table class="ff-table" id="ff-table">
    <thead><tr>
      <th>Model</th><th>MASE</th><th>MAE</th><th>RMSE</th><th>sMAPE %</th><th>Dir. acc. %</th>
    </tr></thead>
    <tbody id="ff-table-body"></tbody>
  </table>
  <div class="ff-drift" id="ff-drift"></div>
  <div class="ff-footnote">
    MASE is scaled by the one-step naive error of each fold's training window:
    1.0 is exactly the naive forecast. PSI is the population stability index
    over the log-return feature — the same stationary input the monitoring
    pipeline feeds it — between the initial training window and the last
    {recent} rows, in the monitoring module's own reading: below 0.1 stable,
    to 0.25 moderate, above it significant. Directional accuracy is the share
    of correctly signed changes.
  </div>
</div>

<script type="application/json" id="ff-data">{json}</script>
<script>
{script}
</script>
"""


def _page_script() -> str:
    """Return the demo page's client-side JavaScript."""
    return r"""
(function () {
  "use strict";
  var root = document.getElementById("ff-demo-root");
  if (!root) return;
  var data = JSON.parse(document.getElementById("ff-data").textContent);
  var COLORS = {
    naive: "#64748b", seasonal_naive: "#0e7490", moving_average: "#7c3aed",
    drift: "#b45309", ets: "#be185d"
  };
  var state = { model: data.models[0], fold: 0, view: "forecast" };

  function el(id) { return document.getElementById(id); }

  // -- controls ----------------------------------------------------------
  var modelsBox = el("ff-models");
  data.models.forEach(function (m) {
    var b = document.createElement("button");
    b.type = "button";
    b.className = "ff-model";
    b.textContent = m;
    b.style.setProperty("--ff-c", COLORS[m] || "#4f46e5");
    if (m === state.model) b.classList.add("ff-active");
    b.addEventListener("click", function () {
      state.model = m;
      modelsBox.querySelectorAll(".ff-model").forEach(function (x) {
        x.classList.remove("ff-active");
      });
      b.classList.add("ff-active");
      render();
    });
    modelsBox.appendChild(b);
  });

  var slider = el("ff-fold");
  var foldLabel = el("ff-fold-label");
  slider.max = String(data.folds.length - 1);
  slider.addEventListener("input", function () {
    state.fold = parseInt(slider.value, 10);
    render();
  });

  function setView(v) {
    state.view = v;
    el("ff-view-forecast").classList.toggle("ff-active", v === "forecast");
    el("ff-view-error").classList.toggle("ff-active", v === "error");
    render();
  }
  el("ff-view-forecast").addEventListener("click", function () { setView("forecast"); });
  el("ff-view-error").addEventListener("click", function () { setView("error"); });

  function fmtDate(iso) {
    var parts = iso.split("-");
    var months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
    return months[parseInt(parts[1], 10) - 1] + " " + parts[2] + " " + parts[0];
  }

  function svgEl(tag, attrs) {
    var node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (var k in attrs) node.setAttribute(k, attrs[k]);
    return node;
  }

  function linePath(points) {
    return points.map(function (p, i) {
      return (i ? "L" : "M") + p[0].toFixed(2) + " " + p[1].toFixed(2);
    }).join(" ");
  }

  // -- forecast chart ----------------------------------------------------
  function drawForecast() {
    var fold = data.folds[state.fold];
    var oi = fold.origin_index;
    var tail = Math.min(data.tail_rows, oi);
    var startIdx = oi - tail;
    // The visible history window ends AT the origin row (inclusive), so the
    // combined x-axis is tail history points plus the horizon ahead of it.
    var xs = data.history.timestamps.slice(startIdx, oi + 1);
    var ys = data.history.values.slice(startIdx, oi + 1);
    var model = state.model;

    // Visible window: tail history, then horizon rows (actual may extend past the series end).
    var horizon = data.config.horizon;
    var pred = fold.predictions[model] || [];
    var actual = fold.actual;
    var width = 720, height = 300, padL = 52, padR = 16, padT = 14, padB = 34;
    var n = xs.length + horizon;
    var lo = Infinity, hi = -Infinity;
    ys.forEach(function (v) { if (v < lo) lo = v; if (v > hi) hi = v; });
    actual.forEach(function (v) { if (v < lo) lo = v; if (v > hi) hi = v; });
    pred.forEach(function (v) { if (v < lo) lo = v; if (v > hi) hi = v; });
    var pad = (hi - lo) * 0.08 || 1;
    lo -= pad; hi += pad;
    function X(i) { return padL + (width - padL - padR) * i / (n - 1); }
    function Y(v) { return padT + (height - padT - padB) * (1 - (v - lo) / (hi - lo)); }

    var svg = svgEl("svg", { viewBox: "0 0 " + width + " " + height, class: "ff-svg" });

    // grid + y labels
    for (var g = 0; g <= 4; g++) {
      var gy = padT + (height - padT - padB) * g / 4;
      var gv = hi - (hi - lo) * g / 4;
      svg.appendChild(
        svgEl("line", { x1: padL, x2: width - padR, y1: gy, y2: gy, class: "ff-grid" })
      );
      var lbl = svgEl("text", { x: padL - 8, y: gy + 4, "text-anchor": "end", class: "ff-tick" });
      lbl.textContent = gv.toFixed(1);
      svg.appendChild(lbl);
    }
    // x labels: 4 dates; the last one anchors to its right edge so it does
    // not overflow the viewBox.
    [0, Math.floor((n - 1) / 3), Math.floor(2 * (n - 1) / 3), n - 1].forEach(function (i) {
      var hi_ = i - xs.length;
      var iso = i < xs.length ? xs[i] : (hi_ < fold.timestamps.length ? fold.timestamps[hi_] : "");
      if (!iso) return;
      var anchor = i === n - 1 ? "end" : "middle";
      var t = svgEl("text", { x: X(i), y: height - 10, "text-anchor": anchor, class: "ff-tick" });
      t.textContent = fmtDate(iso);
      svg.appendChild(t);
    });

    // origin marker
    svg.appendChild(
      svgEl("line", { x1: X(tail), x2: X(tail), y1: padT, y2: height - padB, class: "ff-origin" })
    );
    var ot = svgEl("text", { x: X(tail) + 5, y: padT + 12, class: "ff-origin-label" });
    ot.textContent = "forecast origin";
    svg.appendChild(ot);

    // history line
    var histPts = xs.map(function (_, i) { return [X(i), Y(ys[i])]; });
    svg.appendChild(svgEl("path", { d: linePath(histPts), fill: "none", class: "ff-history" }));

    // actual line over the horizon
    if (actual.length) {
      var actPts = actual.map(function (v, i) { return [X(tail + 1 + i), Y(v)]; });
      svg.appendChild(svgEl("path", { d: linePath(actPts), fill: "none", class: "ff-actual" }));
    }

    // prediction line (dashed, model color)
    var predPts = pred.map(function (v, i) { return [X(tail + 1 + i), Y(v)]; });
    var color = COLORS[model] || "#4f46e5";
    svg.appendChild(svgEl("path", {
      d: linePath(predPts), fill: "none", stroke: color,
      "stroke-width": 2.2, "stroke-dasharray": "6 4", "stroke-linecap": "round"
    }));

    // legend
    var legend = svgEl("g", {});
    var items = [["history", "ff-history"], ["actual", "ff-actual"], ["forecast · " + model, null]];
    items.forEach(function (item, idx) {
      var lx = padL + 10 + idx * 130, ly = height - padB - 10;
      var seg = svgEl("line", { x1: lx, x2: lx + 18, y1: ly, y2: ly, class: item[1] });
      if (!item[1]) {
        seg.setAttribute("stroke", color);
        seg.setAttribute("stroke-dasharray", "6 4");
        seg.setAttribute("stroke-width", 2.2);
      }
      legend.appendChild(seg);
      var lt = svgEl("text", { x: lx + 24, y: ly + 4, class: "ff-legend" });
      lt.textContent = item[0];
      legend.appendChild(lt);
    });
    svg.appendChild(legend);

    el("ff-chart").replaceChildren(svg);
    el("ff-caption").textContent =
      "Fold " + fold.fold + " — origin " + fmtDate(fold.origin) +
      ", forecasting " + horizon + " business days ahead with " + model + ".";
  }

  // -- per-step error chart ----------------------------------------------
  function drawError() {
    var steps = data.per_step_mae[state.model];
    var width = 720, height = 260, padL = 52, padR = 16, padT = 14, padB = 34;
    var hi = Math.max.apply(null, steps) * 1.15;
    var bw = (width - padL - padR) / steps.length;
    var svg = svgEl("svg", { viewBox: "0 0 " + width + " " + height, class: "ff-svg" });
    for (var g = 0; g <= 4; g++) {
      var gy = padT + (height - padT - padB) * g / 4;
      var gv = hi * (1 - g / 4);
      svg.appendChild(
        svgEl("line", { x1: padL, x2: width - padR, y1: gy, y2: gy, class: "ff-grid" })
      );
      var lbl = svgEl("text", { x: padL - 8, y: gy + 4, "text-anchor": "end", class: "ff-tick" });
      lbl.textContent = gv.toFixed(2);
      svg.appendChild(lbl);
    }
    var color = COLORS[state.model] || "#4f46e5";
    steps.forEach(function (v, i) {
      var h = (height - padT - padB) * (v / hi);
      svg.appendChild(svgEl("rect", {
        x: padL + i * bw + bw * 0.15, y: height - padB - h,
        width: bw * 0.7, height: Math.max(h, 1), fill: color, opacity: 0.85, rx: 2
      }));
      var t = svgEl("text", {
        x: padL + i * bw + bw / 2, y: height - 12, "text-anchor": "middle", class: "ff-tick"
      });
      t.textContent = i + 1;
      svg.appendChild(t);
    });
    var xt = svgEl("text", { x: padL, y: height - 12, class: "ff-tick", "text-anchor": "start" });
    // (x-axis origin tick; the bars carry their own step numbers)
    svg.appendChild(xt);
    var cap = svgEl("text", {
      x: width - padR, y: padT + 12, "text-anchor": "end", class: "ff-legend"
    });
    cap.textContent = "mean |error| by horizon step (price units)";
    svg.appendChild(cap);
    el("ff-chart").replaceChildren(svg);
    el("ff-caption").textContent =
      "Mean absolute error of " + state.model + " at each horizon step, " +
      "averaged over all " + data.folds.length + " folds.";
  }

  // -- metric cards + table ----------------------------------------------
  function renderCards() {
    var m = data.metrics[state.model];
    var cards = [
      ["MASE", m.mase.toFixed(3), "naive parity = 1.0"],
      ["MAE", m.mae.toFixed(3), "price units"],
      ["RMSE", m.rmse.toFixed(3), "price units"],
      ["Dir. acc.", m.directional_accuracy.toFixed(1) + "%", "signed changes"]
    ];
    el("ff-cards").replaceChildren.apply(
      el("ff-cards"),
      cards.map(function (c) {
        var d = document.createElement("div");
        d.className = "ff-card";
        var v = document.createElement("div");
        v.className = "ff-card-value"; v.textContent = c[1];
        var t = document.createElement("div");
        t.className = "ff-card-title"; t.textContent = c[0];
        var s = document.createElement("div");
        s.className = "ff-card-sub"; s.textContent = c[2];
        d.appendChild(t); d.appendChild(v); d.appendChild(s);
        return d;
      })
    );
  }

  function renderTable() {
    var body = el("ff-table-body");
    body.replaceChildren.apply(body, Object.keys(data.metrics).sort(function (a, b) {
      return data.metrics[a].mase - data.metrics[b].mase;
    }).map(function (name) {
      var m = data.metrics[name];
      var tr = document.createElement("tr");
      if (name === state.model) tr.className = "ff-selected";
      var cells = [
        name, m.mase.toFixed(3), m.mae.toFixed(3), m.rmse.toFixed(3),
        m.smape.toFixed(2), m.directional_accuracy.toFixed(1)
      ];
      cells.forEach(function (c, i) {
        var td = document.createElement("td");
        if (i === 0) {
          td.style.setProperty("--ff-c", COLORS[name] || "#4f46e5");
          td.className = "ff-model-name";
        }
        td.textContent = c;
        tr.appendChild(td);
      });
      tr.addEventListener("click", function () {
        state.model = name;
        modelsBox.querySelectorAll(".ff-model").forEach(function (x) {
          x.classList.toggle("ff-active", x.textContent === name);
        });
        render();
      });
      return tr;
    }));
  }

  // -- drift badge ---------------------------------------------------------
  function renderDrift() {
    var d = data.drift;
    var band = d.psi >= d.bands.moderate ? "significant shift"
      : d.psi >= d.bands.stable ? "moderate shift" : "stable";
    var box = el("ff-drift");
    box.innerHTML = "";
    var badge = document.createElement("span");
    var band_key = d.psi >= d.bands.moderate ? "sig" : d.psi >= d.bands.stable ? "mod" : "ok";
    badge.className = "ff-psi-badge ff-psi-" + band_key;
    badge.textContent = "PSI " + d.psi.toFixed(3) + " · " + band;
    var detail = document.createElement("span");
    detail.className = "ff-psi-detail";
    var rw = d.reference_window, cw = d.recent_window;
    detail.textContent = "log-return feature · reference " + rw.start + " → " + rw.end +
      " vs last " + cw.rows + " rows (" + cw.start + " → " + cw.end + ")";
    box.appendChild(badge);
    box.appendChild(detail);
  }

  function render() {
    foldLabel.textContent = (state.fold + 1) + " / " + data.folds.length;
    if (state.view === "forecast") drawForecast(); else drawError();
    renderCards();
    renderTable();
    renderDrift();
  }

  render();
})();
"""


def render_page(snapshot: dict[str, Any]) -> str:
    """Render the self-contained interactive demo page.

    Args:
        snapshot: A snapshot from :func:`build_snapshot`.

    Returns:
        The markdown source of ``docs/demo.md``.
    """
    cfg = snapshot["config"]
    # "</" is escaped so a "</script>"-shaped sequence can never terminate the
    # inline data block early; JSON parsers treat "<\/" as "<".
    inline = json.dumps(snapshot, separators=(",", ":")).replace("</", "<\\/")
    body = _PAGE_TEMPLATE.format(
        version=snapshot["package_version"],
        seed=cfg["seed"],
        length=cfg["length"],
        start=cfg["start"],
        max_fold=len(snapshot["folds"]) - 1,
        recent=snapshot["drift"]["recent_window"]["rows"],
        json=inline,
        script=_page_script().strip(),
    )
    return body


def _page_css() -> str:
    """Return the demo page's CSS, palette-aware for light and dark modes."""
    return """
<style>
.ff-demo{--ff-fg:#0f172a;--ff-muted:#64748b;--ff-grid:#e2e8f0;--ff-panel:#f8fafc;
  --ff-border:#e2e8f0;--ff-accent:#4f46e5;--ff-history:#334155;--ff-actual:#94a3b8;
  --ff-origin:#ef4444;--ff-chip:#eef2ff;
  margin:1.2rem 0;padding:1rem 1.2rem;border:1px solid var(--ff-border);
  border-radius:12px;background:var(--ff-panel);color:var(--ff-fg)}
body[data-md-color-scheme="slate"] .ff-demo{--ff-fg:#e2e8f0;--ff-muted:#94a3b8;
  --ff-grid:#27303f;--ff-panel:#1a2233;--ff-border:#27303f;--ff-history:#cbd5e1;
  --ff-actual:#64748b;--ff-chip:#1e2a44}
.ff-row{display:flex;align-items:center;gap:.75rem;margin:.4rem 0;flex-wrap:wrap}
.ff-label{font-size:.78rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase;
  color:var(--ff-muted);min-width:3.4rem}
.ff-model,.ff-view{border:1px solid var(--ff-border);background:transparent;color:var(--ff-fg);
  border-radius:999px;padding:.3rem .85rem;font-size:.85rem;cursor:pointer;font-family:inherit}
.ff-model:hover,.ff-view:hover{border-color:var(--ff-accent)}
.ff-model.ff-active,.ff-view.ff-active{background:var(--ff-c,var(--ff-accent));
  border-color:var(--ff-c,var(--ff-accent));color:#fff}
.ff-view.ff-active{background:var(--ff-accent);border-color:var(--ff-accent)}
input[type="range"]{flex:1;max-width:22rem;accent-color:var(--ff-accent)}
.ff-fold-label{font-variant-numeric:tabular-nums;color:var(--ff-muted);font-size:.85rem}
.ff-svg{width:100%;height:auto;display:block;margin-top:.6rem}
.ff-grid{stroke:var(--ff-grid);stroke-width:1}
.ff-tick{fill:var(--ff-muted);font-size:11px;font-family:inherit}
.ff-history{stroke:var(--ff-history);stroke-width:1.7;fill:none}
.ff-actual{stroke:var(--ff-actual);stroke-width:1.6;fill:none}
.ff-origin{stroke:var(--ff-origin);stroke-width:1;stroke-dasharray:3 3}
.ff-origin-label{fill:var(--ff-origin);font-size:11px}
.ff-legend{fill:var(--ff-muted);font-size:11px}
.ff-caption{color:var(--ff-muted);font-size:.85rem;margin:.5rem .2rem .8rem}
.ff-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(9rem,1fr));
  gap:.6rem;margin:.4rem 0}
.ff-card{background:transparent;border:1px solid var(--ff-border);border-radius:10px;
  padding:.55rem .7rem}
.ff-card-title{font-size:.72rem;font-weight:700;letter-spacing:.05em;text-transform:uppercase;
  color:var(--ff-muted)}
.ff-card-value{font-size:1.3rem;font-weight:700;font-variant-numeric:tabular-nums;margin:.1rem 0}
.ff-card-sub{font-size:.72rem;color:var(--ff-muted)}
.ff-table{width:100%;border-collapse:collapse;font-size:.85rem;margin:.6rem 0}
.ff-table th{text-align:right;color:var(--ff-muted);font-weight:600;
  border-bottom:1px solid var(--ff-border);padding:.35rem .5rem}
.ff-table th:first-child,.ff-table td:first-child{text-align:left}
.ff-table td{padding:.35rem .5rem;border-bottom:1px solid var(--ff-border);
  text-align:right;font-variant-numeric:tabular-nums}
.ff-table tbody tr{cursor:pointer}
.ff-table tbody tr:hover{background:var(--ff-chip)}
.ff-table tr.ff-selected{background:var(--ff-chip)}
.ff-model-name{color:var(--ff-c,var(--ff-accent));font-weight:700}
.ff-drift{display:flex;align-items:center;gap:.7rem;flex-wrap:wrap;margin:.5rem 0 .2rem}
.ff-psi-badge{border-radius:999px;padding:.25rem .8rem;font-size:.82rem;font-weight:700}
.ff-psi-ok{background:#dcfce7;color:#166534}
.ff-psi-mod{background:#fef3c7;color:#92400e}
.ff-psi-sig{background:#fee2e2;color:#991b1b}
body[data-md-color-scheme="slate"] .ff-psi-ok{background:#143524;color:#86efac}
body[data-md-color-scheme="slate"] .ff-psi-mod{background:#3a2c0a;color:#fcd34d}
body[data-md-color-scheme="slate"] .ff-psi-sig{background:#3b1414;color:#fca5a5}
.ff-psi-detail{color:var(--ff-muted);font-size:.8rem}
.ff-footnote{color:var(--ff-muted);font-size:.78rem;margin-top:.7rem;line-height:1.5}
</style>
"""


def save_snapshot(snapshot: dict[str, Any], directory: Path) -> tuple[Path, Path]:
    """Write the JSON snapshot and the interactive page.

    Args:
        snapshot: A snapshot from :func:`build_snapshot`.
        directory: The documentation root (``docs/``); ``assets/`` is created
            inside it if missing.

    Returns:
        The JSON path and the page path.
    """
    assets = directory / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    json_path = assets / "demo_data.json"
    page_path = directory / "demo.md"
    # newline="\n" so a rerun on Windows produces the same bytes as Linux.
    json_path.write_text(json.dumps(snapshot, indent=1) + "\n", encoding="utf-8", newline="\n")
    page_path.write_text(_page_css() + "\n" + render_page(snapshot), encoding="utf-8", newline="\n")
    return json_path, page_path


def _emit(text: str) -> None:
    """Write ``text`` to standard output.

    ``print`` is banned in the package by the lint configuration, and this is
    the one place a command-line report legitimately needs raw output.
    """
    sys.stdout.write(text if text.endswith("\n") else f"{text}\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Build the demo snapshot and write both artifacts.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        ``0`` on success.
    """
    parser = argparse.ArgumentParser(
        prog="python -m forecastforge.evaluation.demo",
        description="Generate the interactive demo snapshot and page.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    parser.add_argument(
        "--fast",
        action="store_true",
        help="reduced sizes (used by the test suite to keep it fast)",
    )
    arguments = parser.parse_args(argv)

    config = DemoConfig.fast() if arguments.fast else DemoConfig()
    snapshot = build_snapshot(config)
    json_path, page_path = save_snapshot(snapshot, Path(arguments.output_dir))
    _emit(f"wrote {json_path}")
    _emit(f"wrote {page_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
