"""Tests for multiprocessing helpers (validation/universal/parallel.py).

Process pools and worker runners are mocked — no real subprocesses / DB.
"""
from datetime import date
from unittest.mock import MagicMock, patch

import backtesting.validation.universal.parallel as par
from backtesting.validation.universal.parallel import (
    _init_worker,
    _run_one_config,
    parallel_sweep,
    parallel_validate_symbols,
)


def test_init_worker_sets_runner():
    with patch("backtesting.engine.BacktraderRunner") as MockRunner:
        _init_worker(1000.0)
        MockRunner.assert_called_once_with(initial_cash=1000.0)
    assert par._worker_runner is not None


def test_run_one_config_success():
    fake_runner = MagicMock()
    fake_runner.run.return_value = "RESULT"
    par._worker_runner = fake_runner
    out = _run_one_config(
        ("label1", "AAPL", "2023-01-01", "2023-12-31", {"rules": ["r"]})
    )
    assert out == ("label1", {"rules": ["r"]}, "RESULT")
    fake_runner.run.assert_called_once()


def test_run_one_config_failure_returns_none():
    fake_runner = MagicMock()
    fake_runner.run.side_effect = RuntimeError("boom")
    par._worker_runner = fake_runner
    out = _run_one_config(
        ("label1", "AAPL", "2023-01-01", "2023-12-31", {})
    )
    assert out is None


def test_parallel_sweep_empty_returns_empty():
    assert parallel_sweep([], "AAPL", date(2023, 1, 1), date(2023, 12, 31), 1000) == []


def test_parallel_validate_symbols_empty_returns_empty():
    assert parallel_validate_symbols([]) == []


class _ImmediateFuture:
    def __init__(self, value):
        self._value = value

    def result(self):
        if isinstance(self._value, Exception):
            raise self._value
        return self._value


class _FakeExecutor:
    """Runs submitted callables immediately (single-threaded)."""

    def __init__(self, *a, **k):
        self._futures = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def submit(self, fn, item):
        return _ImmediateFuture(fn(item))


def test_parallel_sweep_collects_results():
    fake_runner = MagicMock()
    fake_runner.run.return_value = "OK"
    par._worker_runner = fake_runner
    configs = [("a", {"rules": ["r1"]}), ("b", {"rules": ["r2"]})]
    with patch.object(par, "ProcessPoolExecutor", _FakeExecutor), \
         patch.object(par, "as_completed", lambda fs: list(fs)):
        results = parallel_sweep(
            configs, "AAPL", date(2023, 1, 1), date(2023, 12, 31), 1000, max_workers=2
        )
    assert len(results) == 2
    labels = {r[0] for r in results}
    assert labels == {"a", "b"}


def test_parallel_validate_symbols_collects_results():
    work_items = [
        {
            "symbol": "AAPL",
            "start_date": date(2023, 1, 1),
            "end_date": date(2023, 12, 31),
            "initial_cash": 1000,
            "exit_timeframe": None,
            "top_combos": 5,
            "top_validate": 3,
            "regime_windows": None,
            "mode": "full",
        }
    ]
    sentinel = MagicMock(recommendation="deploy")
    with patch.object(par, "ProcessPoolExecutor", _FakeExecutor), \
         patch.object(par, "as_completed", lambda fs: list(fs)), \
         patch.object(par, "_run_one_symbol", return_value=("AAPL", sentinel)):
        results = parallel_validate_symbols(work_items, max_workers=1)
    assert results == [("AAPL", sentinel)]
