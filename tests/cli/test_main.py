"""Tests for the command-line interface.

The suite drives :func:`forecastforge.cli.main` directly with argument
lists, so no subprocess is involved and the console script's exit contract
(``0`` success, ``1`` data or file failure, ``2`` usage error) is asserted
against the return value and raised exceptions.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from forecastforge.cli import build_parser, main
from forecastforge.data import SyntheticConfig, SyntheticSource


def _write_series(path: Path, *, seed: int = 1, length: int = 60) -> None:
    """Write a small synthetic OHLCV frame to ``path``."""
    series = SyntheticSource(config=SyntheticConfig(seed=seed, length=length)).fetch(symbol="TEST")
    if path.suffix == ".parquet":
        series.frame.to_parquet(path)
    else:
        series.frame.to_csv(path)


class TestParser:
    def test_no_command_is_a_usage_error(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main([])
        assert excinfo.value.code == 2
        assert "command" in capsys.readouterr().err

    def test_unknown_command_is_a_usage_error(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(["frobnicate"])
        assert excinfo.value.code == 2

    def test_version_flag_prints_and_exits_zero(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(["--version"])
        assert excinfo.value.code == 0
        assert "ForecastForge" in capsys.readouterr().out

    def test_parser_builder_is_independent_of_global_state(self) -> None:
        first, second = build_parser(), build_parser()
        assert first.prog == second.prog


class TestInfo:
    def test_info_reports_runtime_configuration(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["info"]) == 0
        out = capsys.readouterr().out
        assert "ForecastForge" in out
        assert "Python" in out
        assert "Environment" in out
        assert "Device" in out
        assert "Random seed" in out


class TestValidate:
    def test_valid_csv_passes(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        path = tmp_path / "prices.csv"
        _write_series(path)
        assert main(["validate", str(path)]) == 0
        out = capsys.readouterr().out
        assert "rows      : 60" in out
        assert "validation: OK" in out
        assert "target    : close" in out

    def test_valid_parquet_passes(self, tmp_path: Path) -> None:
        path = tmp_path / "prices.parquet"
        _write_series(path, length=40)
        assert main(["validate", str(path)]) == 0

    def test_missing_target_column_fails_cleanly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "prices.csv"
        _write_series(path)
        assert main(["validate", str(path), "--target", "nope"]) == 1
        assert "error:" in capsys.readouterr().err

    def test_missing_file_fails_cleanly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        missing = tmp_path / "absent.csv"
        assert main(["validate", str(missing)]) == 1
        assert "error:" in capsys.readouterr().err

    def test_unsupported_extension_fails_cleanly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "prices.xlsx"
        path.write_text("not really")
        assert main(["validate", str(path)]) == 1
        assert "unsupported file format" in capsys.readouterr().err


class TestGenerate:
    def test_writes_a_csv_round_trippable_by_validate(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        output = tmp_path / "spy.csv"
        assert main(["generate", "--seed", "5", "--length", "30", "--output", str(output)]) == 0
        assert output.exists()
        assert "wrote 30 rows" in capsys.readouterr().out
        assert main(["validate", str(output)]) == 0

    def test_writes_a_parquet_file(self, tmp_path: Path) -> None:
        output = tmp_path / "spy.parquet"
        assert main(["generate", "--length", "30", "--output", str(output)]) == 0
        assert output.exists()

    def test_default_output_lands_in_data_raw_under_the_cwd(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.chdir(tmp_path)
        assert main(["generate", "--symbol", "spy", "--length", "30"]) == 0
        assert (tmp_path / "data/raw/spy.csv").exists()
        assert "data/raw/spy.csv" in capsys.readouterr().out

    def test_same_seed_writes_identical_bytes(self, tmp_path: Path) -> None:
        first, second = tmp_path / "a.csv", tmp_path / "b.csv"
        for target in (first, second):
            assert main(["generate", "--seed", "9", "--length", "25", "--output", str(target)]) == 0
        assert first.read_bytes() == second.read_bytes()


class TestFeatures:
    def test_reports_columns_and_warmup(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "prices.csv"
        _write_series(path, seed=2, length=80)
        assert main(["features", str(path)]) == 0
        out = capsys.readouterr().out
        assert "feature columns: 13" in out
        assert "warm-up rows" in out
        assert "complete       : True" in out

    def test_output_flag_writes_the_feature_frame(self, tmp_path: Path) -> None:
        path = tmp_path / "prices.csv"
        output = tmp_path / "features.parquet"
        _write_series(path, seed=2, length=80)
        assert main(["features", str(path), "--output", str(output)]) == 0
        assert output.exists()

    def test_missing_file_fails_cleanly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["features", str(tmp_path / "absent.csv")]) == 1
        assert "error:" in capsys.readouterr().err


class TestBacktest:
    def test_backtests_the_default_baselines(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "prices.csv"
        _write_series(path, seed=3, length=100)
        argv = [
            "backtest",
            str(path),
            "--initial-train",
            "50",
            "--step",
            "10",
            # The default drift window (60) exceeds the 50-row training
            # windows this series produces, so it is shrunk here.
            "--drift-window",
            "30",
        ]
        assert main(argv) == 0
        out = capsys.readouterr().out
        assert "folds  : 5" in out
        assert "naive" in out
        assert "drift" in out

    def test_all_four_baselines_can_be_requested(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "prices.csv"
        _write_series(path, seed=3, length=120)
        argv = [
            "backtest",
            str(path),
            "--initial-train",
            "60",
            "--step",
            "15",
            "--models",
            "naive, seasonal_naive , moving_average,drift,naive",
        ]
        assert main(argv) == 0
        out = capsys.readouterr().out
        for name in ("naive", "seasonal_naive", "moving_average", "drift"):
            assert name in out

    def test_unknown_model_fails_with_the_available_names(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "prices.csv"
        _write_series(path, seed=3, length=80)
        assert main(["backtest", str(path), "--models", "arima"]) == 1
        assert "unknown model name 'arima'" in capsys.readouterr().err

    def test_blank_model_list_fails_cleanly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "prices.csv"
        _write_series(path, seed=3, length=80)
        assert main(["backtest", str(path), "--models", " , "]) == 1
        assert "error:" in capsys.readouterr().err

    def test_window_option_selects_rolling_folds(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "prices.csv"
        _write_series(path, seed=3, length=150)
        argv = ["backtest", str(path), "--initial-train", "60", "--step", "30", "--window", "60"]
        assert main(argv) == 0
        assert "window 60" in capsys.readouterr().out


class TestPipeline:
    def test_pipeline_runs_end_to_end(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        argv = [
            "pipeline",
            "--seed",
            "3",
            "--length",
            "160",
            "--initial-train",
            "80",
            "--step",
            "20",
            "--models",
            "naive,drift",
        ]
        assert main(argv) == 0
        out = capsys.readouterr().out
        assert "series : 160 rows (SPY, seed 3" in out
        assert "folds  : 4" in out
        assert "naive" in out

    def test_pipeline_is_deterministic(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        argv = [
            "pipeline",
            "--seed",
            "11",
            "--length",
            "150",
            "--initial-train",
            "80",
            "--step",
            "20",
        ]
        first = []
        for _ in range(2):
            assert main(argv) == 0
            first.append(capsys.readouterr().out)
        assert first[0] == first[1]
