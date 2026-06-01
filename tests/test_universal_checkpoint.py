"""Tests for CheckpointManager (validation/universal/checkpoint.py)."""
from datetime import date

import pytest

from backtesting.validation.universal.checkpoint import CheckpointManager


@pytest.fixture
def cm(tmp_path):
    return CheckpointManager(checkpoint_dir=str(tmp_path / "ckpt"))


def test_creates_dir(tmp_path):
    d = tmp_path / "nested" / "checkpoints"
    CheckpointManager(checkpoint_dir=str(d))
    assert d.is_dir()


def test_get_run_id_is_today(cm):
    assert cm.get_run_id() == date.today().isoformat()


def test_save_and_get_completed(cm):
    run_id = "run1"
    assert cm.get_completed_symbols(run_id) == []
    cm.save_symbol_complete(run_id, "AAPL", {"return": 0.1})
    cm.save_symbol_complete(run_id, "MSFT", {"return": 0.2})
    completed = set(cm.get_completed_symbols(run_id))
    assert completed == {"AAPL", "MSFT"}


def test_load_symbol_summary(cm):
    cm.save_symbol_complete("r", "AEM", {"sharpe": 1.5, "d": date(2021, 1, 1)})
    summary = cm.load_symbol_summary("r", "AEM")
    assert summary["sharpe"] == 1.5
    # date serialized via default=str
    assert summary["d"] == "2021-01-01"


def test_load_missing_returns_none(cm):
    assert cm.load_symbol_summary("r", "NOPE") is None


def test_clear_run(cm):
    cm.save_symbol_complete("r", "AAPL", {"x": 1})
    assert cm.get_completed_symbols("r") == ["AAPL"]
    cm.clear_run("r")
    # Directory recreated empty by _run_dir
    assert cm.get_completed_symbols("r") == []


def test_clear_nonexistent_run_is_safe(cm):
    cm.clear_run("never-existed")  # should not raise
