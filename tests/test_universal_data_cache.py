"""Tests for DataCache (validation/universal/data_cache.py).

External I/O (TimescaleLoader), indicator computation, and integrity checks
are mocked — no DB or network.
"""
from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from backtesting.validation.universal.data_cache import DataCache


def _df(start="2021-01-01", n=5, price=100.0):
    idx = pd.date_range(start, periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"close": [price] * n, "volume": [1_000_000] * n}, index=idx)


@pytest.fixture
def cache():
    # Patch TimescaleLoader so __init__ doesn't touch settings/DB.
    with patch("backtesting.validation.universal.data_cache.TimescaleLoader"):
        c = DataCache()
    return c


class TestGetters:
    def test_get_daily_missing_raises(self, cache):
        with pytest.raises(KeyError):
            cache.get_daily("AAPL")

    def test_get_intraday_missing_returns_none(self, cache):
        assert cache.get_intraday("AAPL") is None

    def test_get_and_slice(self, cache):
        df = _df(n=10)
        cache._daily["AAPL"] = df
        assert cache.get_daily("AAPL") is df
        sl = cache.get_daily_slice("AAPL", date(2021, 1, 3), date(2021, 1, 6))
        assert len(sl) == 4

    def test_intraday_slice(self, cache):
        cache._intraday["AAPL"] = _df(n=10)
        sl = cache.get_intraday_slice("AAPL", date(2021, 1, 1), date(2021, 1, 2))
        assert len(sl) == 2

    def test_intraday_slice_none(self, cache):
        assert cache.get_intraday_slice("NOPE", date(2021, 1, 1), date(2021, 1, 2)) is None

    def test_loaded_symbols_and_memory(self, cache):
        cache._daily["AAPL"] = _df()
        cache._intraday["AAPL"] = _df()
        assert cache.loaded_symbols == ["AAPL"]
        assert cache.memory_usage_mb() > 0

    def test_clear_one_and_all(self, cache):
        cache._daily["AAPL"] = _df()
        cache._daily["MSFT"] = _df()
        cache._intraday["AAPL"] = _df()
        cache.clear("AAPL")
        assert "AAPL" not in cache._daily
        assert "MSFT" in cache._daily
        cache.clear()
        assert cache._daily == {}
        assert cache._intraday == {}


class TestPreload:
    @patch("backtesting.validation.universal.data_cache.run_integrity_checks")
    @patch("backtesting.validation.universal.data_cache.calculate_indicators")
    def test_preload_daily(self, mock_calc, mock_integrity, cache):
        mock_integrity.return_value = MagicMock(all_passed=True)
        mock_calc.side_effect = lambda df, **kw: df
        cache._loader.load.return_value = _df(n=10)

        cache.preload("AAPL", date(2021, 1, 1), date(2021, 1, 10))
        assert "AAPL" in cache._daily
        # Second call is a no-op (already loaded)
        cache._loader.load.reset_mock()
        cache.preload("AAPL", date(2021, 1, 1), date(2021, 1, 10))
        cache._loader.load.assert_not_called()

    @patch("backtesting.validation.universal.data_cache.run_integrity_checks")
    def test_preload_empty_raises(self, mock_integrity, cache):
        cache._loader.load.return_value = pd.DataFrame()
        with pytest.raises(ValueError, match="No daily data"):
            cache.preload("AAPL", date(2021, 1, 1), date(2021, 1, 10))

    @patch("backtesting.validation.universal.data_cache.run_integrity_checks")
    @patch("backtesting.validation.universal.data_cache.calculate_indicators")
    def test_preload_integrity_failure_raises(self, mock_calc, mock_integrity, cache):
        bad = MagicMock(all_passed=False)
        bad.failures = [MagicMock(detail="bad bar")]
        mock_integrity.return_value = bad
        cache._loader.load.return_value = _df(n=10)
        with pytest.raises(ValueError, match="integrity check failed"):
            cache.preload("AAPL", date(2021, 1, 1), date(2021, 1, 10))

    @patch("backtesting.validation.universal.data_cache.run_integrity_checks")
    @patch("backtesting.validation.universal.data_cache.calculate_indicators")
    def test_preload_multi_tf(self, mock_calc, mock_integrity, cache):
        mock_integrity.return_value = MagicMock(all_passed=True)
        mock_calc.side_effect = lambda df, **kw: df
        cache._loader.load.return_value = _df(n=10)
        cache.preload("AAPL", date(2021, 1, 1), date(2021, 1, 10), exit_timeframe="5min")
        assert "AAPL" in cache._daily
        assert "AAPL" in cache._intraday
