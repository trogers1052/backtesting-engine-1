"""
Backtesting Service Configuration

Subclasses ``trading_commons.config.BaseServiceSettings`` for shared
pydantic-settings behaviour: Docker-secrets support (``/run/secrets/<name>``
preferred over env via ``SECRET_FIELDS``) and the env > YAML > defaults
precedence helper. Service-specific fields (DB connections, backtest and
indicator defaults) are added below.
"""

from typing import ClassVar, List, Optional

from pydantic import Field
from trading_commons.config import BaseServiceSettings


class Settings(BaseServiceSettings):
    """Backtesting service configuration."""

    # Sensitive fields that may be supplied via Docker secrets (extends the
    # base redis/telegram secrets with this service's DB passwords).
    SECRET_FIELDS: ClassVar[tuple[str, ...]] = (
        *BaseServiceSettings.SECRET_FIELDS,
        "market_data_db_password",
        "trading_db_password",
    )

    # Market Data Database (TimescaleDB)
    market_data_db_host: str = "localhost"
    market_data_db_port: int = 5433
    market_data_db_user: str = "ingestor"
    market_data_db_password: str = Field(..., description="Market data DB password (required)")
    market_data_db_name: str = "stock_db"

    # Trading Platform Database (PostgreSQL on Pi — profiles, audit, patterns)
    trading_db_host: str = "192.168.105.247"
    trading_db_port: int = 5432
    trading_db_user: str = "trader"
    trading_db_password: str = Field(..., description="Trading platform DB password (required)")
    trading_db_name: str = "trading_platform"

    # Default backtest parameters
    default_timeframe: str = "daily"  # 1min, 5min, 15min, 30min, 1hour, 4hour, daily
    default_exit_timeframe: Optional[str] = None  # None = single-timeframe; "5min" enables multi-TF
    default_start_date: str = "2021-01-01"
    default_end_date: Optional[str] = None  # None = today

    # Strategy defaults
    default_initial_cash: float = 100000.0
    default_commission: float = 0.0  # Robinhood: $0 stock commissions
    default_profit_target: float = 0.07  # 7%
    default_stop_loss: float = 0.05  # 5%
    default_min_confidence: float = 0.6

    # Position sizing
    default_position_size_pct: float = 0.95  # Use 95% of available cash
    default_sizing_mode: str = "percent"  # "percent" or "risk_based"
    default_risk_pct: float = 5.0  # % of portfolio risked per trade
    default_max_position_pct: float = 20.0  # Max % of portfolio in one position
    default_stop_mode: str = "fixed"  # "fixed" or "atr"
    default_atr_multiplier: float = 2.0  # ATR multiplier for stop calculation
    default_atr_stop_min_pct: float = 3.0  # Minimum stop distance %
    default_atr_stop_max_pct: float = 15.0  # Maximum stop distance %
    default_max_price_extension_pct: float = 15.0  # Skip buy if price > X% above SMA_20
    default_cooldown_bars: int = 5  # Wait N bars after exit before re-entering
    default_max_trend_spread_pct: float = 20.0  # Skip buy if SMA_20/SMA_50 spread > X%
    default_max_loss_pct: float = 5.0  # Force exit if trade down > X% (primary downside protection)

    # Indicator periods (match analytics-service)
    rsi_period: int = 14
    sma_periods: List[int] = [20, 50, 200]
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    atr_period: int = 14

    @property
    def market_data_db_url(self) -> str:
        """PostgreSQL connection URL for market data."""
        return (
            f"postgresql://{self.market_data_db_user}:{self.market_data_db_password}"
            f"@{self.market_data_db_host}:{self.market_data_db_port}/{self.market_data_db_name}"
        )


# Global settings instance
settings = Settings()
