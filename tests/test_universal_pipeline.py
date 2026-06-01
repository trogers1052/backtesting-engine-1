"""Tests for the UniversalValidator pipeline (validation/universal/pipeline.py).

The BacktraderRunner and the heavy gate analyses (bootstrap / monte carlo /
regime / walk-backward) are mocked so the orchestration logic is exercised
without real backtests, DB, or multiprocessing.
"""
from datetime import date
from unittest.mock import MagicMock, patch

import pytest

import backtesting.validation.universal.pipeline as pl
from backtesting.validation.universal.models import (
    GateResult,
    SymbolResult,
    ValidationReport,
)
from backtesting.validation.universal.pipeline import UniversalValidator


def _result(total_trades=10, total_return=0.12, sharpe=1.2, win_rate=0.6,
            pf=2.0, dd=6.0):
    return MagicMock(
        total_trades=total_trades, total_return=total_return,
        sharpe_ratio=sharpe, win_rate=win_rate, profit_factor=pf,
        max_drawdown_pct=dd,
    )


def _validator(run_return=None, run_side_effect=None):
    runner = MagicMock()
    if run_side_effect is not None:
        runner.run.side_effect = run_side_effect
    else:
        runner.run.return_value = run_return if run_return is not None else _result()
    # No data_cache -> vectorized engine path skipped, runner.run used directly.
    return UniversalValidator(
        runner=runner,
        start_date=date(2021, 1, 1),
        end_date=date(2024, 12, 31),
        initial_cash=1000,
        data_cache=None,
    ), runner


# ── _neighbor_values (pure) ──────────────────────────────────────────────

class TestNeighborValues:
    def test_center_in_middle(self):
        out = UniversalValidator._neighbor_values(0.50, [0.40, 0.45, 0.50, 0.55, 0.60])
        assert out == [0.45, 0.50, 0.55]

    def test_center_at_start(self):
        out = UniversalValidator._neighbor_values(0.40, [0.40, 0.45, 0.50])
        assert out == [0.40, 0.45]

    def test_center_at_end(self):
        out = UniversalValidator._neighbor_values(0.50, [0.40, 0.45, 0.50])
        assert out == [0.45, 0.50]

    def test_center_not_in_grid(self):
        assert UniversalValidator._neighbor_values(0.99, [0.4, 0.5]) == [0.99]


# ── _ensure_vec_engine / _run_backtest fallback ─────────────────────────

def test_run_backtest_uses_runner_when_no_vec_engine():
    v, runner = _validator(run_return=_result(total_trades=7))
    out = v._run_backtest("AAPL", {"rules": ["r"]})
    assert out.total_trades == 7
    runner.run.assert_called_once()


def test_ensure_vec_engine_noop_without_cache():
    v, _ = _validator()
    v._ensure_vec_engine("AAPL")  # data_cache is None -> early return
    assert v._vec_engine is None


def test_ensure_vec_engine_handles_preload_failure():
    runner = MagicMock()
    cache = MagicMock()
    cache.preload.side_effect = RuntimeError("no data")
    v = UniversalValidator(runner=runner, data_cache=cache)
    v._ensure_vec_engine("AAPL")  # exception caught -> falls back
    assert v._vec_engine is None


# ── _serial_sweep ────────────────────────────────────────────────────────

def test_serial_sweep_skips_failures():
    v, runner = _validator()
    runner.run.side_effect = [_result(), RuntimeError("boom"), _result()]
    configs = [("a", {"rules": ["r"]}), ("b", {"rules": ["r"]}), ("c", {"rules": ["r"]})]
    out = v._serial_sweep("AAPL", configs)
    assert len(out) == 2  # the failing one dropped


# ── _set_recommendation ──────────────────────────────────────────────────

class TestSetRecommendation:
    def _report(self, pass_count, n_gates, sharpe=1.0):
        gates = [GateResult(f"g{i}", i < pass_count, "") for i in range(n_gates)]
        return ValidationReport(label="cfg", kwargs={}, backtest=_result(sharpe=sharpe), gates=gates)

    def test_deploy(self):
        v, _ = _validator()
        sr = SymbolResult(symbol="AAPL")
        sr.validated_reports = [self._report(pass_count=4, n_gates=4)]
        v._set_recommendation(sr, 0.0)
        assert sr.recommendation == "deploy"

    def test_conditional(self):
        v, _ = _validator()
        sr = SymbolResult(symbol="AAPL")
        sr.validated_reports = [self._report(pass_count=2, n_gates=4)]
        v._set_recommendation(sr, 0.0)
        assert sr.recommendation == "conditional"

    def test_skip_low_gates(self):
        v, _ = _validator()
        sr = SymbolResult(symbol="AAPL")
        sr.validated_reports = [self._report(pass_count=1, n_gates=4)]
        v._set_recommendation(sr, 0.0)
        assert sr.recommendation == "skip"

    def test_skip_no_reports(self):
        v, _ = _validator()
        sr = SymbolResult(symbol="AAPL")
        v._set_recommendation(sr, 0.0)
        assert sr.recommendation == "skip"


# ── _run_full_validation ─────────────────────────────────────────────────

def test_run_full_validation_backtest_error():
    v, runner = _validator()
    runner.run.side_effect = RuntimeError("bt failed")
    report = v._run_full_validation("AAPL", "cfg", {"rules": ["r"]})
    assert report.pass_count == 0
    assert all(not g.passed for g in report.gates)
    assert len(report.gates) == 4


def test_run_full_validation_too_few_trades():
    v, runner = _validator(run_return=_result(total_trades=1))
    report = v._run_full_validation("AAPL", "cfg", {"rules": ["r"]})
    assert report.backtest is not None
    assert all("Too few trades" in g.detail for g in report.gates)


def test_run_full_validation_full_gates():
    v, runner = _validator(run_return=_result(total_trades=20))

    wb_window = MagicMock(label="2022 Bear", passed=True, total_return=0.05, total_trades=5)
    wb_result = MagicMock(regime_windows=[wb_window])
    bs_result = MagicMock(p_value=0.01, no_edge_sharpe=False,
                          sharpe_ci_lower=0.5, sharpe_ci_upper=1.5)
    mc_result = MagicMock(ruin_probability=0.02, drawdown_p95=20.0)
    regime_result = MagicMock(regime_dependent=False, regime_metrics={})

    with patch.object(pl, "WalkBackwardValidator") as MockWB, \
         patch.object(pl, "bootstrap_analysis", return_value=bs_result), \
         patch.object(pl, "monte_carlo_analysis", return_value=mc_result), \
         patch.object(pl, "analyze_by_regime", return_value=regime_result):
        MockWB.return_value.validate.return_value = wb_result
        report = v._run_full_validation("AAPL", "cfg", {"rules": ["r"]})

    gate_names = [g.name for g in report.gates]
    assert "Bootstrap" in gate_names
    assert "Monte Carlo" in gate_names
    assert "Regime" in gate_names
    assert any(n.startswith("WB:") for n in gate_names)
    # All gates pass given the mocked-favourable inputs
    assert report.pass_count == len(report.gates)


def test_run_full_validation_gate_errors():
    v, runner = _validator(run_return=_result(total_trades=20))
    with patch.object(pl, "WalkBackwardValidator", side_effect=RuntimeError("wb")), \
         patch.object(pl, "bootstrap_analysis", side_effect=RuntimeError("bs")), \
         patch.object(pl, "monte_carlo_analysis", side_effect=RuntimeError("mc")), \
         patch.object(pl, "analyze_by_regime", side_effect=RuntimeError("rg")):
        report = v._run_full_validation("AAPL", "cfg", {"rules": ["r"]})
    # Every gate recorded an error and failed
    assert all(not g.passed for g in report.gates)
    assert any("Error" in g.detail for g in report.gates)


# ── validate_symbol_revalidate (Step 4 only) ─────────────────────────────

def test_validate_symbol_revalidate():
    v, runner = _validator(run_return=_result(total_trades=1))  # too-few-trades shortcut
    sr = v.validate_symbol_revalidate("AAPL", [("winner", {"rules": ["r"]})])
    assert isinstance(sr, SymbolResult)
    assert len(sr.validated_reports) == 1
    assert sr.recommendation in ("deploy", "conditional", "skip")


# ── validate_symbol (full) — no-combo skip path ──────────────────────────

def test_validate_symbol_skips_when_no_combos_have_trades():
    # All backtests return <5 trades -> combo screen yields no qualifying combos
    v, runner = _validator(run_return=_result(total_trades=2))
    sr = v.validate_symbol("AAPL")
    assert sr.recommendation == "skip"
    # Individual + combo screens ran (results recorded)
    assert len(sr.individual_results) > 0
    assert len(sr.combo_results) > 0


# ── validate_symbol_retune — no qualifying combos ────────────────────────

def test_validate_symbol_retune_no_trades():
    v, runner = _validator(run_return=_result(total_trades=1))
    sr = v.validate_symbol_retune("AAPL", [("c1", {"rules": ["r1"]})])
    assert sr.recommendation == "skip"
