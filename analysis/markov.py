"""
analysis/markov.py — Markov Chain Analysis for BTC 15-minute markets.

Core strategy module: analyzes BTC price state transitions to detect
directional persistence and compute tradable signals.

Reference: 0x_Miko article — p(j*,j*) ≥ 0.87 threshold for entries.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ── 2 Price States ──────────────────────────────────────────────
# S0: UP   (return > 0)
# S1: DOWN (return ≤ 0)

STATE_LABELS = ["up", "down"]
NUM_STATES = 2
DEFAULT_THRESHOLD = 0.50  # p(j*,j*) minimum for tradability (lowered from 4-state 0.87)
RETURN_THRESHOLDS = [0.0]  # single boundary: >0 = UP, ≤0 = DOWN


@dataclass
class MarkovState:
    """A single state classification."""
    state_id: int
    label: str
    price_return: float
    probability: float = 0.0  # persistence probability for this state


@dataclass
class MarkovAnalysis:
    """Complete Markov analysis for a 15-min window."""
    current_state: MarkovState
    transition_matrix: np.ndarray          # 4×4
    persistence_prob: float                # p(current_state, current_state)
    steady_state: np.ndarray               # stationary distribution (length 4)
    entropy: float                         # Shannon entropy of transition matrix
    state_sequence: List[int]              # full sequence for this window
    is_tradable: bool = False              # meets threshold
    predicted_direction: str = "NEUTRAL"   # "UP" / "DOWN" / "NEUTRAL"
    confidence: float = 0.0                # combined confidence metric
    detail: str = ""                       # human-readable reasoning


# ── Core Functions ──────────────────────────────────────────────


def classify_state(price_return: float) -> int:
    """Classify a price return into a state index (0=UP, 1=DOWN)."""
    return 0 if price_return > 0 else 1


def classify_states_from_returns(returns: np.ndarray) -> np.ndarray:
    """Classify an array of returns into state indices (0=UP, 1=DOWN)."""
    return (returns <= 0).astype(int)


def build_transition_matrix(state_sequence: np.ndarray) -> np.ndarray:
    """
    Build a 4×4 transition matrix from a sequence of states.

    T[i][j] = P(next_state = j | current_state = i)
    Each row sums to 1.0.
    """
    matrix = np.zeros((NUM_STATES, NUM_STATES), dtype=np.float64)
    for i in range(len(state_sequence) - 1):
        s_from = state_sequence[i]
        s_to = state_sequence[i + 1]
        matrix[s_from, s_to] += 1.0

    # Normalize rows (handle zeros gracefully)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0  # avoid division by zero
    matrix = matrix / row_sums

    return matrix


def compute_persistence(transition_matrix: np.ndarray, current_state: int) -> float:
    """Get p(j*,j*) — probability that current state persists."""
    return float(transition_matrix[current_state, current_state])


def compute_steady_state(transition_matrix: np.ndarray) -> np.ndarray:
    """
    Compute the stationary distribution of the transition matrix.

    Uses power iteration: π = π × P until convergence.
    Returns a length-4 array that sums to 1.0.
    """
    n = transition_matrix.shape[0]
    pi = np.ones(n) / n  # uniform initial
    for _ in range(1000):
        pi_next = pi @ transition_matrix
        if np.linalg.norm(pi_next - pi) < 1e-12:
            break
        pi = pi_next
    return pi


def compute_entropy(transition_matrix: np.ndarray) -> float:
    """
    Shannon entropy of the transition matrix.

    Low entropy → predictable, high entropy → random.
    """
    entropy = 0.0
    for i in range(NUM_STATES):
        for j in range(NUM_STATES):
            p = transition_matrix[i, j]
            if p > 0:
                entropy -= p * np.log2(p)
    return float(entropy / NUM_STATES)  # average row entropy


def analyze_window(
    price_series: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
) -> Optional[MarkovAnalysis]:
    """
    Full Markov analysis of a price window.

    Args:
        price_series: Array of BTC prices in the 15-min window (15 samples, 1 per minute)
        threshold: p(j*,j*) threshold for tradability

    Returns:
        MarkovAnalysis or None if not enough data
    """
    if len(price_series) < 3:
        return None

    # Compute returns from prices
    prices = np.asarray(price_series, dtype=np.float64)
    returns = np.diff(prices) / prices[:-1]

    if len(returns) < 2:
        return None

    # Classify states
    state_seq = classify_states_from_returns(returns)

    # Build transition matrix
    transition_matrix = build_transition_matrix(state_seq)

    # Current state
    current_state_id = int(state_seq[-1])
    current_return = float(returns[-1])

    # Persistence probability
    persistence = compute_persistence(transition_matrix, current_state_id)

    # Steady state
    steady = compute_steady_state(transition_matrix)

    # Entropy
    entropy = compute_entropy(transition_matrix)

    # Determine tradability
    is_tradable = persistence >= threshold

    # Determine direction
    if is_tradable:
        if current_state_id == 0:  # UP state
            predicted = "UP"
            confidence_val = persistence * (1.0 - entropy / 2.0)
        else:  # DOWN state
            predicted = "DOWN"
            confidence_val = persistence * (1.0 - entropy / 2.0)
    else:
        predicted = "NEUTRAL"
        confidence_val = 0.0

    state = MarkovState(
        state_id=current_state_id,
        label=STATE_LABELS[current_state_id],
        price_return=current_return,
        probability=persistence,
    )

    # Build detail string
    regimes = {0: "up", 1: "down"}
    steady_str = ", ".join(f"{regimes[i]}: {steady[i]:.1%}" for i in range(NUM_STATES))
    detail = (
        f"state={STATE_LABELS[current_state_id]}, "
        f"p( persist )={persistence:.2%}, "
        f"entropy={entropy:.3f}, "
        f"steady=[{steady_str}]"
    )

    return MarkovAnalysis(
        current_state=state,
        transition_matrix=transition_matrix,
        persistence_prob=persistence,
        steady_state=steady,
        entropy=entropy,
        state_sequence=state_seq.tolist(),
        is_tradable=is_tradable,
        predicted_direction=predicted,
        confidence=confidence_val,
        detail=detail,
    )


def update_global_matrix(
    existing_matrix: np.ndarray,
    new_prices: np.ndarray,
    alpha: float = 0.3,
) -> np.ndarray:
    """
    Exponentially-weighted update of the global transition matrix.

    Args:
        existing_matrix: Current global 4×4 transition matrix
        new_prices: New window's price series
        alpha: Learning rate (0 = ignore new data, 1 = replace entirely)

    Returns:
        Updated 4×4 transition matrix
    """
    prices = np.asarray(new_prices)
    returns = np.diff(prices) / prices[:-1]
    states = classify_states_from_returns(returns)
    new_matrix = build_transition_matrix(states)

    updated = (1 - alpha) * existing_matrix + alpha * new_matrix

    # Re-normalize rows
    row_sums = updated.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    updated = updated / row_sums

    return updated


def estimate_up_probability(analysis: MarkovAnalysis) -> float:
    """Estimate the probability of UP at the end of the window."""
    s = analysis.current_state.state_id
    return float(analysis.transition_matrix[s, 0])  # prob of transitioning to UP


def estimate_down_probability(analysis: MarkovAnalysis) -> float:
    """Estimate the probability of DOWN at end of window."""
    s = analysis.current_state.state_id
    return float(analysis.transition_matrix[s, 1])  # prob of transitioning to DOWN
