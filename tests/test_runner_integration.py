"""End-to-end integration test for BacktraderRunner.run().

Mocks only the data loader (no DB / network) and drives a real Cerebro
backtest through the DecisionEngineStrategy. This exercises the runner's
single-timeframe path plus the strategy's next()/notify_order/notify_trade
and exit logic against synthetic OHLCV data.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtesting.engine.backtrader_runner import BacktestResult, BacktraderRunner


def _ohlcv(n=320, seed=11, start="2023-01-02"):
    """Synthetic daily OHLCV with a wavy uptrend.

    Wavy so dip-buy rules trigger and trades open/close, but moves stay well
    under the integrity sanity threshold (75%/bar).
    """
    rng = np.random.default_rng(seed)
    # Business-day index keeps gaps regular (passes the gap check).
    # tz-aware (UTC) to match the production TimescaleLoader output.
    idx = pd.date_range(start, periods=n, freq="B", tz="UTC")
    trend = np.linspace(40, 75, n)
    wave = 6 * np.sin(np.linspace(0, 14 * np.pi, n))
    noise = rng.normal(0, 0.8, n)
    close = np.clip(trend + wave + noise, 5, None)
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


@pytest.fixture
def runner():
    r = BacktraderRunner(initial_cash=10_000, commission=0.0)
    # Replace the loader so no DB is touched.
    r.loader = _FakeLoader(_ohlcv())
    return r


class _FakeLoader:
    def __init__(self, df):
        self._df = df

    def load(self, symbol, start, end, timeframe="daily"):
        # Slice to requested window so warmup/trim logic is exercised.
        d = self._df
        if len(d) == 0:
            return d.copy()
        tz = d.index.tz
        start_ts = pd.Timestamp(start, tz=tz)
        end_ts = pd.Timestamp(end, tz=tz)
        return d[(d.index >= start_ts) & (d.index <= end_ts)].copy()


def test_run_single_tf_produces_result(runner):
    result = runner.run(
        symbol="TEST",
        start_date=date(2023, 1, 2),
        end_date=date(2024, 3, 1),
        rules=["buy_dip_in_uptrend", "rsi_oversold"],
        min_confidence=0.3,
        profit_target=0.05,
        max_loss_pct=8.0,
        cooldown_bars=2,
    )
    assert isinstance(result, BacktestResult)
    assert result.symbol == "TEST"
    assert result.initial_cash == 10_000
    assert result.total_trades >= 0
    assert result.winning_trades + result.losing_trades == result.total_trades
    assert 0.0 <= result.win_rate <= 1.0


def test_run_with_atr_stop_mode(runner):
    result = runner.run(
        symbol="TEST",
        start_date=date(2023, 1, 2),
        end_date=date(2024, 3, 1),
        rules=["enhanced_buy_dip"],
        min_confidence=0.3,
        stop_mode="atr",
        atr_multiplier=2.0,
        cooldown_bars=1,
    )
    assert isinstance(result, BacktestResult)


def test_run_with_scale_in(runner):
    result = runner.run(
        symbol="TEST",
        start_date=date(2023, 1, 2),
        end_date=date(2024, 3, 1),
        rules=["buy_dip_in_uptrend"],
        min_confidence=0.3,
        allow_scale_in=True,
        max_scale_ins=2,
        scale_in_size=0.5,
        cooldown_bars=1,
    )
    assert isinstance(result, BacktestResult)


def test_run_with_warmup_start(runner):
    # warmup_start before start_date -> warmup trim branch
    result = runner.run(
        symbol="TEST",
        start_date=date(2023, 6, 1),
        end_date=date(2024, 3, 1),
        warmup_start=date(2023, 1, 2),
        rules=["rsi_oversold"],
        min_confidence=0.3,
    )
    assert isinstance(result, BacktestResult)


def test_run_empty_data_raises():
    r = BacktraderRunner(initial_cash=10_000)
    r.loader = _FakeLoader(pd.DataFrame(
        {"open": [], "high": [], "low": [], "close": [], "volume": []},
        index=pd.DatetimeIndex([]),
    ))
    with pytest.raises(ValueError, match="No data found"):
        r.run(symbol="TEST", start_date=date(2023, 1, 2), end_date=date(2023, 12, 31))
