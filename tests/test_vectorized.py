"""Tests for the vectorized backtesting engine (validation/universal/vectorized.py).

Covers per-rule confidence computation, entry-signal generation, trade
simulation, and the public VectorizedEngine API using synthetic indicator
DataFrames (no DB / network).
"""
import numpy as np
import pandas as pd
import pytest

from backtesting.validation.universal.vectorized import (
    VectorResult,
    VectorizedEngine,
    _compute_rule_confidence,
    compute_entry_signals,
    simulate_trades,
)

# All rules implemented in _compute_rule_confidence (the elif chain).
ALL_RULES = [
    "rsi_oversold", "rsi_overbought", "rsi_approaching_oversold",
    "macd_bullish_crossover", "macd_bearish_crossover", "macd_momentum",
    "weekly_uptrend", "monthly_uptrend", "trend_alignment", "golden_cross",
    "death_cross", "trend_break_warning", "buy_dip_in_uptrend",
    "strong_buy_signal", "rsi_macd_confluence", "dip_recovery",
    "enhanced_buy_dip", "momentum_reversal", "trend_continuation",
    "commodity_breakout", "miner_metal_ratio", "dollar_weakness",
    "seasonality", "volume_breakout", "energy_momentum",
    "energy_mean_reversion", "energy_seasonality", "midstream_yield_reversion",
    "defense_momentum", "defense_mean_reversion", "defense_budget_cycle",
    "defense_counter_cyclical", "industrial_mean_reversion",
    "industrial_pullback", "industrial_seasonality", "tech_ema_pullback",
    "tech_mean_reversion", "tech_seasonality", "semi_cycle",
    "financial_mean_reversion", "financial_pullback", "financial_seasonality",
    "utility_mean_reversion", "utility_rate_reversion", "utility_seasonality",
    "nuclear_power_momentum", "consumer_staples_mean_reversion",
    "consumer_staples_pullback", "consumer_staples_seasonality",
    "healthcare_mean_reversion", "healthcare_pullback", "healthcare_seasonality",
]


def _make_indicator_df(n=400, seed=7):
    """Build a synthetic daily DataFrame with every indicator column the
    vectorized rules reference. Values are varied (random + trend) so the
    rule branches actually fire on at least some bars."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")

    # Gentle uptrend with noise so SMAs / extension vary
    base = np.linspace(50, 90, n)
    noise = rng.normal(0, 1.5, n)
    close = base + noise
    close = np.clip(close, 5, None)

    df = pd.DataFrame(index=idx)
    df["close"] = close
    df["open"] = close * (1 + rng.normal(0, 0.005, n))
    df["high"] = close * 1.01
    df["low"] = close * 0.99
    df["volume"] = rng.integers(1_000_000, 5_000_000, n).astype(float)
    df["volume_sma_20"] = pd.Series(df["volume"]).rolling(20, min_periods=1).mean().values

    c = pd.Series(close, index=idx)
    df["SMA_20"] = c.rolling(20, min_periods=1).mean()
    df["SMA_50"] = c.rolling(50, min_periods=1).mean()
    df["SMA_200"] = c.rolling(200, min_periods=1).mean()
    df["EMA_9"] = c.ewm(span=9).mean()
    df["EMA_21"] = c.ewm(span=21).mean()

    # RSI-like oscillator spanning the full 0-100 range
    df["RSI_14"] = (50 + 40 * np.sin(np.linspace(0, 12 * np.pi, n))).clip(2, 98)
    df["STOCH_K"] = (50 + 45 * np.cos(np.linspace(0, 10 * np.pi, n))).clip(1, 99)
    df["STOCH_D"] = df["STOCH_K"].rolling(3, min_periods=1).mean()

    df["MACD"] = np.sin(np.linspace(0, 8 * np.pi, n))
    df["MACD_SIGNAL"] = np.sin(np.linspace(0.3, 8 * np.pi + 0.3, n))
    df["MACD_HISTOGRAM"] = df["MACD"] - df["MACD_SIGNAL"]

    df["ATR_14"] = (close * 0.02)
    df["BB_LOWER"] = df["SMA_20"] * 0.95
    df["BB_UPPER"] = df["SMA_20"] * 1.05
    df["BB_PERCENT"] = ((c - df["BB_LOWER"]) / (df["BB_UPPER"] - df["BB_LOWER"])).clip(0, 1)
    df["ADX_14"] = (15 + 20 * np.abs(np.sin(np.linspace(0, 6 * np.pi, n)))).clip(0, 60)
    return df


@pytest.fixture
def df_daily():
    return _make_indicator_df()


class TestComputeRuleConfidence:
    @pytest.mark.parametrize("rule", ALL_RULES)
    def test_every_rule_returns_series(self, rule, df_daily):
        conf = _compute_rule_confidence(rule, df_daily, symbol="TEST")
        assert isinstance(conf, pd.Series)
        assert len(conf) == len(df_daily)
        # No NaNs leak out — each branch fills/clips
        assert not conf.isna().any()

    def test_unknown_rule_returns_zero(self, df_daily):
        conf = _compute_rule_confidence("does_not_exist", df_daily)
        assert (conf == 0).all()

    def test_rsi_oversold_fires_on_low_rsi(self, df_daily):
        conf = _compute_rule_confidence("rsi_oversold", df_daily)
        # Some bars have RSI < 30 in the synthetic data
        assert (conf > 0).any()
        assert conf.max() <= 0.9

    def test_rsi_overbought_is_negative(self, df_daily):
        conf = _compute_rule_confidence("rsi_overbought", df_daily)
        assert conf.min() < 0
        assert conf.max() <= 0


class TestComputeEntrySignals:
    def test_returns_mask_and_confidence(self, df_daily):
        signal, avg_conf = compute_entry_signals(
            df_daily, ["buy_dip_in_uptrend", "rsi_oversold"], min_confidence=0.3
        )
        assert signal.dtype == bool
        assert len(signal) == len(df_daily)
        assert len(avg_conf) == len(df_daily)

    def test_high_min_confidence_suppresses_signals(self, df_daily):
        sig_low, _ = compute_entry_signals(df_daily, ["rsi_oversold"], min_confidence=0.1)
        sig_high, _ = compute_entry_signals(df_daily, ["rsi_oversold"], min_confidence=0.95)
        assert sig_high.sum() <= sig_low.sum()

    def test_extension_filter_blocks_far_above_sma(self, df_daily):
        # Negative max extension forces all signals off
        sig, _ = compute_entry_signals(
            df_daily, ["buy_dip_in_uptrend"], min_confidence=0.1,
            max_price_extension_pct=-100.0,
        )
        assert sig.sum() == 0


class TestSimulateTrades:
    def test_no_signals_returns_zero_trades(self, df_daily):
        signal = np.zeros(len(df_daily), dtype=bool)
        avg_conf = np.zeros(len(df_daily))
        result = simulate_trades(
            signal, avg_conf, df_daily, df_daily,
            profit_target=0.07, max_loss_pct=5.0, cooldown_bars=5,
            initial_cash=10_000, is_multi_tf=False,
        )
        assert isinstance(result, VectorResult)
        assert result.total_trades == 0
        assert result.final_value == 10_000

    def test_daily_simulation_produces_trades(self, df_daily):
        signal = np.zeros(len(df_daily), dtype=bool)
        signal[::40] = True  # periodic entries
        avg_conf = np.full(len(df_daily), 0.6)
        result = simulate_trades(
            signal, avg_conf, df_daily, df_daily,
            profit_target=0.03, max_loss_pct=10.0, cooldown_bars=2,
            initial_cash=10_000, is_multi_tf=False,
        )
        assert result.total_trades > 0
        assert result.winning_trades + result.losing_trades == result.total_trades
        assert 0.0 <= result.win_rate <= 1.0
        # Each trade dict was serialized (dates -> isoformat strings)
        assert isinstance(result.trades[0]["entry_date"], str)


class TestVectorizedEngine:
    def test_run_daily_only(self, df_daily):
        engine = VectorizedEngine(df_daily, initial_cash=10_000)
        assert engine.is_multi_tf is False
        result = engine.run(
            symbol="TEST",
            rules=["buy_dip_in_uptrend", "rsi_oversold"],
            min_confidence=0.3, profit_target=0.04, max_loss_pct=8.0,
            cooldown_bars=3,
        )
        assert result.symbol == "TEST"
        assert "buy_dip_in_uptrend" in result.strategy_name
        assert result.initial_cash == 10_000

    def test_run_defaults_rules(self, df_daily):
        engine = VectorizedEngine(df_daily, initial_cash=5_000)
        result = engine.run()
        assert result.strategy_name == "buy_dip_in_uptrend"

    def test_run_ignores_unrelated_kwargs(self, df_daily):
        engine = VectorizedEngine(df_daily, initial_cash=5_000)
        # stop_mode / atr_multiplier are accepted and ignored
        result = engine.run(rules=["rsi_oversold"], stop_mode="atr", atr_multiplier=2.0)
        assert isinstance(result, VectorResult)

    def test_multi_tf_run(self):
        # Small, controlled daily frame -> exactly one entry. Intraday spans
        # the full range with a profit-target-hitting move so the multi-TF
        # exit-scan branch resolves cleanly (no runaway compounding).
        days = 30
        didx = pd.date_range("2021-01-01", periods=days, freq="D", tz="UTC")
        ddf = pd.DataFrame(index=didx)
        ddf["close"] = 100.0
        ddf["open"] = 100.0
        ddf["high"] = 101.0
        ddf["low"] = 99.0
        ddf["volume"] = 1_000_000.0
        ddf["volume_sma_20"] = 1_000_000.0
        ddf["SMA_20"] = 100.0
        ddf["SMA_50"] = 100.0
        ddf["SMA_200"] = 100.0
        ddf["EMA_9"] = 100.0
        ddf["EMA_21"] = 100.0
        # RSI deeply oversold only on the second bar -> single entry
        ddf["RSI_14"] = 50.0
        ddf.iloc[1, ddf.columns.get_loc("RSI_14")] = 18.0
        ddf["STOCH_K"] = 50.0
        ddf["STOCH_D"] = 50.0
        ddf["MACD"] = 0.0
        ddf["MACD_SIGNAL"] = 0.0
        ddf["MACD_HISTOGRAM"] = 0.0
        ddf["ATR_14"] = 2.0
        ddf["BB_LOWER"] = 95.0
        ddf["BB_UPPER"] = 105.0
        ddf["BB_PERCENT"] = 0.5
        ddf["ADX_14"] = 25.0

        n = days * 78  # ~78 5-min bars/day
        iidx = pd.date_range("2021-01-01", periods=n, freq="5min", tz="UTC")
        # Price ramps up well past the 7% profit target after entry.
        iclose = np.linspace(100, 130, n)
        idf = pd.DataFrame({"close": iclose}, index=iidx)

        engine = VectorizedEngine(ddf, df_intraday=idf, initial_cash=10_000)
        assert engine.is_multi_tf is True
        result = engine.run(rules=["rsi_oversold"], min_confidence=0.3,
                            profit_target=0.07, max_loss_pct=8.0, cooldown_bars=5)
        assert isinstance(result, VectorResult)
        assert result.total_trades == 1
        assert result.trades[0]["exit_reason"] == "Profit target"
