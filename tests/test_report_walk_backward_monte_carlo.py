"""Smoke tests for the walk-backward and Monte Carlo report printers.

These cover print_walk_backward_report and print_monte_carlo_report in
validation/report.py, exercising every verdict / colour branch. They only
assert the functions run without raising (Rich output not asserted).
"""
from datetime import date

import pytest

from backtesting.engine.backtrader_runner import BacktestResult
from backtesting.validation.monte_carlo import MonteCarloResult
from backtesting.validation.report import (
    print_monte_carlo_report,
    print_walk_backward_report,
)
from backtesting.validation.walk_backward import RegimeWindow, WalkBackwardResult


def _bt(total_return=0.10, total_trades=20, sharpe=1.2, win_rate=0.6):
    return BacktestResult(
        symbol="TEST",
        start_date=date(2022, 1, 1),
        end_date=date(2022, 12, 31),
        strategy_name="t",
        initial_cash=10_000,
        final_value=11_000,
        total_return=total_return,
        total_trades=total_trades,
        winning_trades=int(total_trades * win_rate),
        losing_trades=total_trades - int(total_trades * win_rate),
        win_rate=win_rate,
        sharpe_ratio=sharpe,
        trades=[],
    )


def _regime_window(label, passed, ret, trades=5):
    return RegimeWindow(
        label=label,
        start=date(2022, 1, 1),
        end=date(2022, 6, 1),
        expected_regime="bear",
        actual_dominant_regime="bear",
        result=_bt(total_return=ret, total_trades=trades),
        passed=passed,
        reason="x",
    )


def _wb(holdout_return, regime_passes):
    windows = [
        _regime_window(f"w{i}", passed=(i < regime_passes), ret=(0.05 if i < regime_passes else -0.03))
        for i in range(4)
    ]
    return WalkBackwardResult(
        symbol="TEST",
        tune_start=date(2024, 1, 1),
        tune_end=date(2024, 10, 1),
        tune_result=_bt(total_return=0.2),
        holdout_start=date(2024, 11, 1),
        holdout_end=date(2024, 12, 31),
        holdout_result=_bt(total_return=holdout_return),
        regime_windows=windows,
        min_regimes_pass=3,
    )


class TestWalkBackwardReport:
    def test_robust_verdict(self):
        # holdout passes + >=3 regimes pass -> ROBUST
        print_walk_backward_report(_wb(holdout_return=0.05, regime_passes=4))

    def test_regime_dependent_verdict(self):
        # holdout passes + 1-2 regimes pass -> REGIME_DEPENDENT
        print_walk_backward_report(_wb(holdout_return=0.02, regime_passes=1))

    def test_fragile_verdict(self):
        # holdout fails -> FRAGILE
        print_walk_backward_report(_wb(holdout_return=-0.20, regime_passes=0))

    def test_zero_trade_regime_window(self):
        wb = _wb(holdout_return=0.05, regime_passes=2)
        wb.regime_windows[0] = _regime_window("empty", passed=False, ret=0.0, trades=0)
        print_walk_backward_report(wb)

    def test_negative_tune_return(self):
        wb = _wb(holdout_return=0.05, regime_passes=3)
        wb.tune_result = _bt(total_return=-0.05)
        print_walk_backward_report(wb)


def _mc(ruin_probability, dd_median=15.0, dd_p95=30.0, dd_worst=45.0):
    return MonteCarloResult(
        symbol="TEST",
        n_simulations=10_000,
        n_trades=25,
        initial_cash=10_000.0,
        equity_p5=8_000.0,
        equity_p25=9_500.0,
        equity_median=11_000.0,
        equity_p75=13_000.0,
        equity_p95=16_000.0,
        drawdown_median=dd_median,
        drawdown_p95=dd_p95,
        drawdown_worst=dd_worst,
        ruin_probability=ruin_probability,
        ruin_threshold=5_000.0,
    )


class TestMonteCarloReport:
    def test_safe_low_ruin(self):
        # ruin < 5% -> green branch
        print_monte_carlo_report(_mc(ruin_probability=0.02))

    def test_warning_medium_ruin(self):
        # 5% <= ruin < 15% -> yellow branch
        print_monte_carlo_report(_mc(ruin_probability=0.10))

    def test_danger_high_ruin(self):
        # ruin >= 15% -> red branch, with high drawdowns triggering red colours
        print_monte_carlo_report(
            _mc(ruin_probability=0.30, dd_median=25.0, dd_p95=40.0, dd_worst=60.0)
        )

    def test_survival_rate_property(self):
        assert _mc(ruin_probability=0.10).survival_rate == pytest.approx(0.90)
