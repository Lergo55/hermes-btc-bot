
"""
strategy/decision.py — Core decision engine.

Implements the 3-stage gate:
  1. Markov Gate (p ≥ threshold)
  2. EV Gate (model price - market price ≥ min_edge)
  3. Risk Gate (limits check)
Then: Kelly Sizing → Order
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict, Any

from config import AppSettings
from analysis.markov import MarkovAnalysis, estimate_up_probability, estimate_down_probability
from analysis.probability import estimate_probability, kelly_fraction, compute_odds, position_size


@dataclass
class TradeDecision:
    should_trade: bool
    direction: str                    # "BUY_UP" or "BUY_DOWN" or "SKIP"
    market_price: float = 0.0
    model_price: float = 0.0
    edge: float = 0.0
    kelly_size: float = 0.0
    quantity: float = 0.0
    reason: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


def make_decision(
    settings: AppSettings,
    markov: Optional[MarkovAnalysis],
    market_price_up: float,
    ml_prob_up: Optional[float] = None,
    seconds_left: float = 60.0,
    bankroll: float = 100.0,
) -> TradeDecision:
    """
    Make a trading decision for the current 15-min window.

    Gate sequence:
    1. Markov must be tradable (p ≥ threshold)
    2. EV gap must ≥ min_edge
    3. Market price must be in acceptable range
    4. Time remaining must be sufficient
    """
    details = {}

    # ── Gate 1: Markov Analysis (可关闭) ──
    if settings.markov_gate_enabled:
        if markov is None:
            return TradeDecision(False, "SKIP", reason="No Markov analysis (insufficient data)")

        details["markov_persistence"] = markov.persistence_prob
        details["markov_direction"] = markov.predicted_direction
        details["markov_tradable"] = markov.is_tradable
        details["markov_entropy"] = markov.entropy

        if not markov.is_tradable:
            return TradeDecision(
                False, "SKIP",
                market_price=market_price_up,
                reason=f"Markov gate: p={markov.persistence_prob:.2%} < {settings.markov_persistence_threshold:.0%}",
                details=details,
            )

        # ── Gate 2: Markov entropy (high entropy = too random) ──
        if markov.entropy > 1.8:
            return TradeDecision(
                False, "SKIP",
                market_price=market_price_up,
                reason=f"Entropy too high: {markov.entropy:.2f} > 1.8 (market too random)",
                details=details,
            )
    else:
        details["markov_gate"] = "disabled"

    # ── Probability estimation ──
    prob = estimate_probability(
        markov_persistence=markov.persistence_prob if markov else 0.5,
        markov_direction=markov.predicted_direction if markov else "NEUTRAL",
        ml_prob_up=ml_prob_up,
        market_price_up=market_price_up,
        fusion_weight=0.0,  # 100% ML 权重
    )
    details["p_up"] = prob.p_up
    details["p_down"] = prob.p_down
    details["edge"] = prob.edge
    details["markov_prob"] = prob.markov_p
    details["ml_prob"] = prob.ml_p

    # ── Gate 3: EV Gate (gap ≥ min_edge) ──
    if prob.edge < settings.min_edge:
        return TradeDecision(
            False, "SKIP",
            market_price=market_price_up,
            model_price=prob.p_up,
            edge=prob.edge,
            reason=f"EV gate: edge={prob.edge:.2%} < {settings.min_edge:.0%}",
            details=details,
        )

    # ── Gate 4: Market price range ──
    if not (settings.entry_price_min <= market_price_up <= settings.entry_price_max):
        return TradeDecision(
            False, "SKIP",
            market_price=market_price_up,
            reason=f"Price range: {market_price_up:.2%} not in [{settings.entry_price_min:.0%}, {settings.entry_price_max:.0%}]",
            details=details,
        )

    # ── Gate 4b: BTC 85c 高危过滤 ──
    # 高于 85c 入场，最后几秒一次逆转就能毁掉多窗口累积利润
    if market_price_up > settings.btc_entry_price_max:
        return TradeDecision(
            False, "SKIP",
            market_price=market_price_up,
            reason=f"BTC 85c filter: {market_price_up:.2%} > {settings.btc_entry_price_max:.0%} (高危区间，尾部风险过大)",
            details=details,
        )

    # ── Gate 5: Time remaining ──
    if seconds_left < settings.entry_window_min_seconds:
        return TradeDecision(
            False, "SKIP",
            market_price=market_price_up,
            reason=f"Too late: only {seconds_left:.0f}s left (min {settings.entry_window_min_seconds}s)",
            details=details,
        )

    # ── Determine direction (跟市场价格比, 不是跟 p_down 比) ──
    if prob.p_up > market_price_up:
        direction = "BUY_UP"      # 模型比市场更看涨 → 买UP
        model_price = prob.p_up
    else:
        direction = "BUY_DOWN"    # 模型比市场更看跌 → 买DOWN
        model_price = prob.p_down

    # ── Kelly Sizing ──
    odds = compute_odds(market_price_up if direction == "BUY_UP" else 1 - market_price_up)
    kelly_f = kelly_fraction(
        p=prob.p_up if direction == "BUY_UP" else prob.p_down,
        b=odds,
        fraction=settings.kelly_fraction,
    )
    qty = position_size(bankroll, kelly_f, settings.min_bet_usd, settings.max_bet_usd)

    details["odds"] = odds
    details["kelly_full"] = kelly_f / settings.kelly_fraction if settings.kelly_fraction > 0 else 0
    details["kelly_used"] = kelly_f
    details["quantity"] = qty
    details["seconds_left"] = seconds_left

    return TradeDecision(
        should_trade=True,
        direction=direction,
        market_price=market_price_up,
        model_price=model_price,
        edge=prob.edge,
        kelly_size=kelly_f,
        quantity=qty,
        reason=f"{direction}: p_model={model_price:.1%}, mkt={market_price_up:.1%}, "
               f"edge={prob.edge:.1%}, kelly={kelly_f:.1%}, qty=${qty:.2f}",
        details=details,
    )


def make_nightly_review_prompt(trades: list, settings: AppSettings) -> str:
    """Generate a Claude Opus prompt for nightly strategy review."""
    total = len(trades)
    wins = sum(1 for t in trades if t.get("pnl", 0) > 0)
    losses = sum(1 for t in trades if t.get("pnl", 0) < 0)
    win_rate = wins / total if total > 0 else 0
    total_pnl = sum(t.get("pnl", 0) for t in trades)

    return f"""## Nightly Strategy Review

Today's performance:
- Trades: {total}
- Win/Loss: {wins}/{losses} ({win_rate:.1%})
- P&L: ${total_pnl:.2f}

Please analyze:
1. Which Markov states had the best win rates?
2. Which entry price ranges had the best EV?
3. Should MIN_PROB ({settings.markov_persistence_threshold}) be adjusted?
4. Should MIN_EDGE ({settings.min_edge}) be adjusted?
5. Is the Kelly fraction ({settings.kelly_fraction}) too aggressive?
6. Any time windows that consistently lose?

Based on the trade journal, suggest updated parameters for tomorrow.
"""
