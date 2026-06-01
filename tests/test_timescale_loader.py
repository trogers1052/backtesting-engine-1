"""Tests for TimescaleLoader (data/timescale_loader.py).

psycopg2 connections are faked — no real DB.
"""
from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from backtesting.data.timescale_loader import TIMEFRAME_MAP, TimescaleLoader


class FakeCursor:
    def __init__(self, fetchall=None, fetchone=None):
        self._fetchall = fetchall if fetchall is not None else []
        self._fetchone = fetchone

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, *a, **k):
        pass

    def fetchall(self):
        return self._fetchall

    def fetchone(self):
        return self._fetchone


class FakeConn:
    def __init__(self, cursor):
        self._cursor = cursor
        self.closed_called = False

    def cursor(self, cursor_factory=None):
        return self._cursor

    def close(self):
        self.closed_called = True


@pytest.fixture
def loader():
    return TimescaleLoader(
        host="h", port=1, user="u", password="p", database="d"
    )


def test_init_uses_explicit_params(loader):
    assert loader.host == "h"
    assert loader.port == 1
    assert loader.database == "d"


def test_init_falls_back_to_settings():
    ld = TimescaleLoader()
    # market_data_db_host default is localhost (from Settings)
    assert ld.host == "localhost"


def test_load_unknown_timeframe_raises(loader):
    with pytest.raises(ValueError, match="Unknown timeframe"):
        loader.load("AAPL", date(2023, 1, 1), date(2023, 12, 31), timeframe="bogus")


def test_load_empty_returns_empty_df(loader):
    conn = FakeConn(FakeCursor(fetchall=[]))
    with patch.object(loader, "_get_connection", return_value=conn):
        df = loader.load("AAPL", date(2023, 1, 1), date(2023, 12, 31))
    assert df.empty
    assert conn.closed_called


def test_load_builds_dataframe(loader):
    rows = [
        {"datetime": "2023-01-02T00:00:00+00:00", "open": "10", "high": "12",
         "low": "9", "close": "11", "volume": "1000"},
        {"datetime": "2023-01-03T00:00:00+00:00", "open": "11", "high": "13",
         "low": "10", "close": "12", "volume": "2000"},
    ]
    conn = FakeConn(FakeCursor(fetchall=rows))
    with patch.object(loader, "_get_connection", return_value=conn):
        df = loader.load("AAPL", date(2023, 1, 1), date(2023, 12, 31), timeframe="daily")
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 2
    assert df.index.name == "datetime"
    assert str(df.index.tz) == "UTC"
    assert df["close"].dtype.kind in ("f", "i", "u")
    assert df["volume"].dtype.kind in ("i", "u")
    assert df["close"].iloc[0] == 11
    assert conn.closed_called


def test_load_default_end_date(loader):
    conn = FakeConn(FakeCursor(fetchall=[]))
    with patch.object(loader, "_get_connection", return_value=conn):
        df = loader.load("AAPL", date(2023, 1, 1))  # end_date None -> today
    assert df.empty


def test_load_propagates_db_error(loader):
    def boom():
        raise RuntimeError("connection refused")
    with patch.object(loader, "_get_connection", side_effect=boom):
        with pytest.raises(RuntimeError):
            loader.load("AAPL", date(2023, 1, 1), date(2023, 12, 31))


def test_get_available_symbols(loader):
    conn = FakeConn(FakeCursor(fetchall=[("AAPL",), ("MSFT",)]))
    with patch.object(loader, "_get_connection", return_value=conn):
        syms = loader.get_available_symbols()
    assert syms == ["AAPL", "MSFT"]


def test_get_available_symbols_error_returns_empty(loader):
    with patch.object(loader, "_get_connection", side_effect=RuntimeError("x")):
        assert loader.get_available_symbols() == []


def test_get_date_range_found(loader):
    conn = FakeConn(FakeCursor(fetchone={"min_date": date(2021, 1, 1),
                                         "max_date": date(2024, 1, 1)}))
    with patch.object(loader, "_get_connection", return_value=conn):
        lo, hi, n = loader.get_date_range("AAPL")
    assert lo == date(2021, 1, 1)
    assert hi == date(2024, 1, 1)
    assert n == 0


def test_get_date_range_missing(loader):
    conn = FakeConn(FakeCursor(fetchone=None))
    with patch.object(loader, "_get_connection", return_value=conn):
        assert loader.get_date_range("AAPL") == (None, None, 0)


def test_get_date_range_error(loader):
    with patch.object(loader, "_get_connection", side_effect=RuntimeError("x")):
        assert loader.get_date_range("AAPL") == (None, None, 0)


def test_timeframe_map_complete():
    for tf in ["1min", "5min", "15min", "30min", "1hour", "4hour", "daily"]:
        assert tf in TIMEFRAME_MAP


def test_get_connection_wraps_psycopg2():
    ld = TimescaleLoader(host="h", port=1, user="u", password="p", database="d")
    with patch("backtesting.data.timescale_loader.psycopg2.connect") as mock_connect:
        mock_connect.return_value = MagicMock()
        ld._get_connection()
        mock_connect.assert_called_once()
