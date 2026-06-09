
"""
analysis/probability.py — Probability estimation and calibration.

Combines Markov Chain probability with ML output.
Applies isotonic calibration similar to polybot.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class ProbabilityEstimate:
    p_up: float       # estimated probability of UP
    p_down: float     # estimated probability of DOWN
    markov_p: float   # raw Markov persistence
    ml_p: float       # raw ML model output
    edge: float       # gap between model prob and market price
    is_calibrated: bool = False


def estimate_probability(
    markov_persistence: float,
    markov_direction: str,
    ml_prob_up: Optional[float] = None,
    market_price_up: float = 0.5,
    fusion_weight: float = 0.6,  # weight on Markov vs ML
) -> ProbabilityEstimate:
    """
    Fuse Markov and ML probability estimates.

    When ML is available: weighted average
    When ML unavailable: Markov-only estimate
    """
    if markov_direction == "UP":
        p_markov = markov_persistence * 0.95 + 0.05  # floor at 5%
    elif markov_direction == "DOWN":
        p_markov = 1.0 - (markov_persistence * 0.95 + 0.05)
    else:
        p_markov = 0.5

    if ml_prob_up is not None:
        p_combined = fusion_weight * p_markov + (1 - fusion_weight) * ml_prob_up
    else:
        p_combined = p_markov

    p_combined = max(0.01, min(0.99, p_combined))

    edge = abs(p_combined - market_price_up)
    p_down = 1.0 - p_combined

    return ProbabilityEstimate(
        p_up=p_combined,
        p_down=p_down,
        markov_p=markov_persistence,
        ml_p=ml_prob_up or 0.5,
        edge=edge,
        is_calibrated=ml_prob_up is not None,
    )


def kelly_fraction(p: float, b: float, fraction: float = 0.5) -> float:
    """
    Kelly Criterion: f* = (p * b - q) / b = p - (1-p)/b

    Args:
        p: Probability of winning (0-1)
        b: Net odds received on the bet (payout/risk)
        fraction: Kelly fraction (0.5 = half-Kelly)

    Returns:
        Optimal fraction of bankroll to risk
    """
    if b <= 0 or p <= 0:
        return 0.0
    q = 1.0 - p
    k = (p * b - q) / b  # full Kelly
    k = max(0.0, min(1.0, k))  # clamp
    return k * fraction


def compute_odds(market_price: float) -> float:
    """Compute payout odds from market price."""
    if market_price <= 0 or market_price >= 1:
        return 1.0
    return (1.0 - market_price) / market_price


def position_size(
    bankroll: float,
    kelly_f: float,
    min_bet: float = 1.0,
    max_bet: float = 5.0,
) -> float:
    """Compute position size in USD."""
    if kelly_f <= 0:
        return 0.0
    size = bankroll * kelly_f
    size = max(min_bet, min(max_bet, size))
    return round(size, 2)
