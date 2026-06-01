"""Tests for shared validation data models (validation/universal/models.py)."""
from backtesting.validation.universal.models import (
    GateResult,
    SymbolResult,
    ValidationReport,
)


def test_gate_result_defaults():
    g = GateResult(name="Bootstrap", passed=True, detail="ok")
    assert g.data is None


def test_validation_report_all_passed_true():
    r = ValidationReport(
        label="combo_a",
        kwargs={},
        gates=[
            GateResult("Walk-Backward", True, ""),
            GateResult("Bootstrap", True, ""),
        ],
    )
    assert r.all_passed is True
    assert r.pass_count == 2
    assert r.failed_gates == []


def test_validation_report_with_failures():
    r = ValidationReport(
        label="combo_b",
        kwargs={},
        gates=[
            GateResult("Walk-Backward", True, ""),
            GateResult("Bootstrap", False, "no edge"),
            GateResult("Monte Carlo", False, "ruin"),
        ],
    )
    assert r.all_passed is False
    assert r.pass_count == 1
    assert r.failed_gates == ["Bootstrap", "Monte Carlo"]


def test_validation_report_empty_gates_all_passed():
    # all() over empty list is True
    assert ValidationReport(label="x", kwargs={}).all_passed is True
    assert ValidationReport(label="x", kwargs={}).pass_count == 0


def test_symbol_result_defaults():
    sr = SymbolResult(symbol="AEM")
    assert sr.sector == ""
    assert sr.individual_results == []
    assert sr.combo_results == []
    assert sr.sweep_results == []
    assert sr.validated_reports == []
    assert sr.elapsed == 0.0
    assert sr.deployed_config is None
    assert sr.recommendation == ""
