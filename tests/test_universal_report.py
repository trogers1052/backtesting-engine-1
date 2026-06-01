"""Tests for universal validation report writers (validation/universal/report.py)."""
from datetime import date

import pytest

from backtesting.engine.backtrader_runner import BacktestResult
from backtesting.validation.universal.models import (
    GateResult,
    SymbolResult,
    ValidationReport,
)
from backtesting.validation.universal.report import (
    write_master_report,
    write_symbol_report,
)
from backtesting.validation.walk_backward import RegimeWindow, WalkBackwardResult


def _bt(total_return=0.15, total_trades=20, win_rate=0.6, sharpe=1.3,
        pf=2.1, dd=6.0):
    return BacktestResult(
        symbol="AEM",
        start_date=date(2021, 1, 1),
        end_date=date(2024, 12, 31),
        strategy_name="combo",
        initial_cash=10_000.0,
        final_value=11_500.0,
        total_return=total_return,
        total_trades=total_trades,
        winning_trades=int(total_trades * win_rate),
        losing_trades=total_trades - int(total_trades * win_rate),
        win_rate=win_rate,
        avg_win=100.0,
        avg_loss=-50.0,
        profit_factor=pf,
        sharpe_ratio=sharpe,
        max_drawdown=600.0,
        max_drawdown_pct=dd,
        trades=[],
    )


def _wb_result():
    rw = RegimeWindow(
        label="2022 Bear",
        start=date(2022, 1, 3),
        end=date(2022, 10, 14),
        expected_regime="bear",
        actual_dominant_regime="bear",
        result=_bt(total_return=-0.02, total_trades=4),
        passed=False,
        reason="negative",
    )
    return WalkBackwardResult(
        symbol="AEM",
        tune_start=date(2024, 1, 1),
        tune_end=date(2024, 10, 31),
        tune_result=_bt(),
        holdout_start=date(2024, 11, 1),
        holdout_end=date(2024, 12, 31),
        holdout_result=_bt(total_return=0.05, total_trades=3),
        regime_windows=[rw],
        min_regimes_pass=2,
    )


def _report(label="mining_core_3 config", with_wb=True):
    gates = [
        GateResult("Bootstrap", True, "edge confirmed"),
        GateResult("Monte Carlo", True, "x" * 200),  # long detail -> truncation
    ]
    if with_wb:
        gates.append(GateResult("Walk-Backward", True, "robust", data=_wb_result()))
    return ValidationReport(
        label=label,
        kwargs={
            "rules": ["commodity_breakout", "death_cross"],
            "profit_target": 0.10,
            "min_confidence": 0.5,
            "max_loss_pct": 5.0,
            "cooldown_bars": 5,
            "stop_mode": "atr",
            "atr_multiplier": 2.0,
        },
        backtest=_bt(),
        gates=gates,
    )


def _symbol_result(symbol="AEM", recommendation="deploy", validated=True):
    sr = SymbolResult(symbol=symbol, sector="mining", recommendation=recommendation)
    sr.elapsed = 120.0
    sr.individual_results = [("commodity_breakout", {}, _bt())]
    sr.combo_results = [("mining_core_3", {}, _bt())]
    sr.sweep_results = [(f"cfg{i}", {}, _bt(total_trades=10)) for i in range(12)]
    if validated:
        sr.validated_reports = [_report()]
    return sr


def test_write_symbol_report(tmp_path):
    sr = _symbol_result()
    path = write_symbol_report(sr, str(tmp_path))
    assert path.endswith("aem-validated.md")
    text = (tmp_path / "aem-validated.md").read_text()
    assert "Universal Validation" in text
    assert "Individual Rule Screen" in text
    assert "Walk-Backward Detail" in text  # WB gate data branch hit
    assert "2022 Bear" in text  # regime window row


def test_write_symbol_report_no_wb_data(tmp_path):
    sr = _symbol_result()
    sr.validated_reports = [_report(with_wb=False)]
    path = write_symbol_report(sr, str(tmp_path))
    assert "Walk-Backward Detail" not in (tmp_path / "aem-validated.md").read_text()


def test_write_master_report_with_winner(tmp_path):
    results = [
        _symbol_result("AEM", "deploy"),
        _symbol_result("XOM", "conditional"),
        _symbol_result("ZZZ", "skip", validated=False),
    ]
    # Mark conditional symbol's winner to 2/4 gates
    results[1].validated_reports[0].gates = [
        GateResult("Walk-Backward", True, ""),
        GateResult("Bootstrap", True, ""),
        GateResult("Monte Carlo", False, ""),
        GateResult("Regime", False, ""),
    ]
    path = write_master_report(results, total_elapsed=600.0, output_dir=str(tmp_path))
    text = open(path).read()
    assert "Universal Validation Report" in text
    assert "Results Matrix" in text
    assert "Deploy (3-4/4 gates)" in text
    assert "Conditional (2/4 gates)" in text
    assert "Skip (<2/4 gates)" in text
    assert "No valid config" in text  # ZZZ has no validated reports


def test_write_master_report_with_deployed_comparison(tmp_path):
    results = [_symbol_result("AEM", "deploy"), _symbol_result("NEW", "deploy")]
    deployed = {"AEM": {"gates": 2, "sharpe": 0.9}}  # NEW absent -> "new" branch
    path = write_master_report(
        results, total_elapsed=10.0, output_dir=str(tmp_path),
        deployed_configs=deployed,
    )
    text = open(path).read()
    assert "vs Currently Deployed" in text
    assert "improved" in text or "same/worse" in text
    assert "NEW" in text
