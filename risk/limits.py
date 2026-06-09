
"""
risk/limits.py — Risk management system.

Hard limits: daily loss, max drawdown, consecutive losses, cooldowns.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from config import AppSettings


@dataclass
class RiskState:
    daily_trades: int = 0
    daily_wins: int = 0
    daily_losses: int = 0
    daily_pnl: float = 0.0
    daily_start_balance: float = 0.0
    daily_start_day: str = ""  # YYYY-MM-DD

    consecutive_losses: int = 0
    peak_balance: float = 0.0
    current_balance: float = 0.0
    drawdown_pct: float = 0.0

    total_trades: int = 0
    total_wins: int = 0
    total_losses: int = 0
    total_pnl: float = 0.0

    cooldown_until: float = 0.0  # unix timestamp
    stopped: bool = False
    stop_reason: str = ""

    # Daily drawdown circuit breaker (日内回撤熔断)
    daily_breaker_triggered: bool = False
    breaker_cooldown_until: float = 0.0  # unix timestamp


class RiskManager:
    """Enforces risk limits before each trade."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.state = RiskState(
            daily_start_day=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            peak_balance=settings.bankroll_usd,
            current_balance=settings.bankroll_usd,
        )

    def check(self) -> tuple[bool, str]:
        """Check all risk limits. Returns (allowed, reason)."""
        import time
        s = self.state

        if s.stopped:
            return False, s.stop_reason

        # Check cooldown
        if time.time() < s.cooldown_until:
            return False, f"Cooldown active until {datetime.fromtimestamp(s.cooldown_until).strftime('%H:%M')}"

        # ── Daily drawdown circuit breaker (日内回撤熔断) ──
        # 日内亏损超过阈值 → 暂停 2 小时不等窗口结束
        daily_drawdown_pct = abs(s.daily_pnl) / self.settings.bankroll_usd if self.settings.bankroll_usd > 0 else 0
        if daily_drawdown_pct >= self.settings.daily_drawdown_breaker_pct:
            if not s.daily_breaker_triggered:
                s.daily_breaker_triggered = True
                s.breaker_cooldown_until = time.time() + 7200  # 2h pause
                import logging
                logging.getLogger("btc-bot").warning(
                    "!!! DAILY DRAWDOWN BREAKER TRIGGERED: daily PnL=$%.2f (%.1f%%) >= %.0f%% threshold. "
                    "Pausing 2h. 不会等到晚上11点才发现问题。",
                    s.daily_pnl, daily_drawdown_pct * 100,
                    self.settings.daily_drawdown_breaker_pct * 100,
                )
            if time.time() < s.breaker_cooldown_until:
                return False, (
                    f"Daily drawdown breaker: -${abs(s.daily_pnl):.2f} ({daily_drawdown_pct:.0%}) "
                    f">= {self.settings.daily_drawdown_breaker_pct:.0%}, "
                    f"cooldown until {datetime.fromtimestamp(s.breaker_cooldown_until).strftime('%H:%M')}"
                )
        else:
            # 日内回撤恢复 → 重置熔断状态，允许重新交易
            if s.daily_breaker_triggered:
                s.daily_breaker_triggered = False

        # Daily loss limit
        if s.daily_pnl <= -self.settings.daily_loss_limit_pct * self.settings.bankroll_usd:
            return False, f"Daily loss limit reached: ${s.daily_pnl:.2f}"

        # Max drawdown
        s.drawdown_pct = (s.peak_balance - s.current_balance) / s.peak_balance if s.peak_balance > 0 else 0
        if s.drawdown_pct >= self.settings.max_drawdown_pct:
            return False, f"Max drawdown reached: {s.drawdown_pct:.1%}"

        return True, "ok"

    def record_result(self, pnl: float, won: bool):
        """Record a trade result and update risk state."""
        import time
        s = self.state
        s.total_trades += 1
        s.daily_trades += 1
        s.total_pnl += pnl
        s.daily_pnl += pnl
        s.current_balance += pnl

        if s.current_balance > s.peak_balance:
            s.peak_balance = s.current_balance

        if won:
            s.total_wins += 1
            s.daily_wins += 1
            s.consecutive_losses = 0
        else:
            s.total_losses += 1
            s.daily_losses += 1
            s.consecutive_losses += 1

            if s.consecutive_losses >= self.settings.max_consecutive_losses:
                s.cooldown_until = time.time() + self.settings.cooldown_after_loss_minutes * 60

            if s.consecutive_losses >= self.settings.max_consecutive_losses + 3:
                s.stopped = True
                s.stop_reason = f"{s.consecutive_losses} consecutive losses"

    def reset_daily(self):
        """Reset daily counters."""
        self.state.daily_trades = 0
        self.state.daily_wins = 0
        self.state.daily_losses = 0
        self.state.daily_pnl = 0.0
        self.state.daily_start_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def need_daily_reset(self) -> bool:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d") != self.state.daily_start_day

    def summary(self) -> str:
        s = self.state
        return (
            f"Risk Summary: {s.total_trades} trades | "
            f"P&L: ${s.total_pnl:.2f} | "
            f"Drawdown: {s.drawdown_pct:.1%} | "
            f"Win rate: {(s.total_wins / s.total_trades * 100) if s.total_trades > 0 else 0:.1f}%"
        )
