"""
Polymarket BTC 15-Minute Prediction Market Trading Bot — Configuration.

Uses Pydantic v2+ (pydantic-settings) for validated, environment-driven config.
All env vars are prefixed with BOT_ and loaded from .env automatically.
"""

from functools import lru_cache
from typing import ClassVar

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Central application settings for the BTC 15-min prediction-market bot."""

    model_config = SettingsConfigDict(
        env_prefix="BOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        validate_default=True,
    )

    # ── Mode ──────────────────────────────────────────────────────────
    paper: bool = True  # DRY_RUN / paper-trade mode
    live: bool = False  # Real-money trading
    debug: bool = False  # Extra logging / diagnostics

    # ── API Endpoints ─────────────────────────────────────────────────
    gamma_api_url: str = "https://gamma-api.polymarket.com"
    clob_api_url: str = "https://clob.polymarket.com"
    clob_ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    chainlink_ws_url: str = "wss://ws-live-data.polymarket.com"
    binance_spot_url: str = "https://api.binance.com"

    # ── Wallet / Auth ─────────────────────────────────────────────────
    private_key: str = ""
    proxy_wallet: str = ""
    signature_type: int = 1  # 0 = EOA, 1 = Magic

    # ── BTC Market ────────────────────────────────────────────────────
    window_seconds: int = 900  # 15-minute prediction window
    btc_binance_symbol: str = "BTCUSDT"
    btc_chainlink_symbol: str = "btc/usd"
    timezone_offset: int = 8  # 北京时间 UTC+8

    # ── Timing ────────────────────────────────────────────────────────
    wake_before_close_seconds: int = 120  # Wake N seconds before window close
    poll_interval_seconds: int = 3  # Order-book / price poll interval
    entry_window_max_seconds: int = 120  # Allow trading in last 120 s
    entry_window_min_seconds: int = 10  # Block orders in last 10 s

    # ── Markov Chain ──────────────────────────────────────────────────
    markov_states: int = 2  # 2-state: UP/DOWN (简化, 56%胜率)
    markov_lookback_candles: int = 30  # 用30根1分钟K线(30分钟lookback)
    markov_persistence_threshold: float = 0.40  # p(j*,j*) ≥ 40% (2状态)
    markov_window_seconds: int = 60  # Sample every 60 s
    markov_gate_enabled: bool = False  # 关闭Markov, 纯ML模式

    # ── Trend Filter ─────────────────────────────────────────────────
    trend_filter_enabled: bool = True
    trend_filter_windows: int = 3  # 连续N个窗口同向则降低阈值
    trend_filter_threshold_discount: float = 0.10  # 降10个百分点

    # ── ML ────────────────────────────────────────────────────────────
    ml_model_path: str = "models/xgboost_model.pkl"
    ml_feature_store: str = "data/feature_store.db"
    ml_min_samples: int = 200
    ml_retrain_days: int = 7
    ml_calibration_enabled: bool = True

    # ── Entry Gates ───────────────────────────────────────────────────
    min_edge: float = 0.02  # Minimum EV gap (2%). 数据证明过高反而降低胜率
    min_probability: float = 0.87  # Core threshold from the paper
    entry_price_min: float = 0.10
    entry_price_max: float = 0.90
    btc_entry_price_max: float = 0.85  # BTC 85c+ 入场风险极高，单次逆转可毁掉多窗口利润
    max_spread_pct: float = 0.05

    # ── Kelly Sizing ──────────────────────────────────────────────────
    kelly_fraction: float = 0.5  # Half-Kelly
    max_bet_usd: float = 5.0
    min_bet_usd: float = 1.0
    bankroll_usd: float = 100.0

    # ── Risk ──────────────────────────────────────────────────────────
    daily_loss_limit_pct: float = 0.20  # Stop after 20 % daily loss
    daily_drawdown_breaker_pct: float = 0.15  # 每日回撤熔断：日内亏损超15%直接暂停交易（不等窗口结束）
    max_drawdown_pct: float = 0.30
    max_consecutive_losses: int = 5
    cooldown_after_loss_minutes: int = 30

    # ── Settlement ────────────────────────────────────────────────────
    result_push_bps: float = 0.0
    max_settlement_line_drift_bps: float = 10.0

    # ── Learning ──────────────────────────────────────────────────────
    learning_rate: float = 0.1
    min_trades_for_learning: int = 10
    nightly_review_enabled: bool = True

    # ── Logging ───────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_file: str = "data/bot.log"
    trade_journal: str = "data/trades.db"

    # ── Derived / Computed Properties ─────────────────────────────────

    @property
    def effective_entry_price_min(self) -> float:
        """Minimum entry price (delegates to entry_price_min)."""
        return self.entry_price_min

    @property
    def effective_entry_price_max(self) -> float:
        """Maximum entry price (delegates to entry_price_max)."""
        return self.entry_price_max

    @property
    def effective_bankroll(self) -> float:
        """Effective bankroll in USD (delegates to bankroll_usd)."""
        return self.bankroll_usd

    @property
    def is_dry_run(self) -> bool:
        """True when paper-trading and not live-trading."""
        return self.paper and not self.live


# ── Singleton loader ──────────────────────────────────────────────────


@lru_cache(maxsize=1)
def load_settings() -> AppSettings:
    """Return a cached singleton AppSettings instance.

    Uses ``functools.lru_cache`` so the .env file is read only once per
    process lifetime.  Call this anywhere you need the config, e.g.::

        from config import load_settings
        cfg = load_settings()
        print(cfg.is_dry_run)
    """
    return AppSettings()
