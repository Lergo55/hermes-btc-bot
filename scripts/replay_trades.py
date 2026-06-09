#!/usr/bin/env python3
"""
从 trades.db 回放历史交易特征到 feature_store.db。
每笔已结算交易：取窗口前200根K线 → 算25维特征 → 写入ML库。
"""
import json
import sqlite3
import sys
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, "/home/lergo/workplace/hermes-btc-bot")
from analysis.ml_engine import FEATURE_NAMES, _rsi, _macd, _bollinger_pct_b, _vol_regime, _time_features

BINANCE_URL = "https://api.binance.com/api/v3/klines"


def fetch_candles(end_time_ms: int, limit: int = 200) -> list:
    """Fetch 1m candles ending at end_time_ms."""
    url = f"{BINANCE_URL}?symbol=BTCUSDT&interval=1m&limit={limit}&endTime={end_time_ms}"
    req = urllib.request.Request(url, headers={"User-Agent": "bot/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode())


def build_features_from_candles(candles: list, market_price: float) -> np.ndarray | None:
    """Build 25-dim feature vector from 1m candles."""
    prices = np.array([float(c[4]) for c in candles], dtype=np.float64)
    if len(prices) < 30:
        return None

    returns = np.diff(prices) / prices[:-1] if len(prices) > 1 else np.array([0.0])
    macd_vals = _macd(prices)

    # Time features use window close time
    close_ts = int(candles[-1][0]) / 1000
    dt = datetime.fromtimestamp(close_ts, tz=timezone.utc)
    tf = _time_features(dt)

    features_dict = {
        "rsi": _rsi(prices, 14),
        "macd_line": macd_vals[0],
        "macd_signal": macd_vals[1],
        "pct_b": _bollinger_pct_b(prices),
        "ret1": float(returns[-1]) if len(returns) >= 1 else 0.0,
        "ret3": float(returns[-3:].mean()) if len(returns) >= 3 else 0.0,
        "ret5": float(returns[-5:].mean()) if len(returns) >= 5 else 0.0,
        "ret15": float(returns[-15:].mean()) if len(returns) >= 15 else 0.0,
        "vol_regime": _vol_regime(prices),
        "cvd_delta_norm": 0.0,
        "ob_imbalance": 0.0,
        "funding_rate": 0.0,
        "oi_change": 0.0,
        "liq_imbalance": 0.0,
        "liq_total_norm": 0.0,
        "tick_vel_60s": 0.0,
        "tick_vel_30s": 0.0,
        "poly_ob_imbalance": 0.0,
        "spot_momentum": (prices[-1] - prices[-6]) / prices[-6] if len(prices) >= 6 else 0.0,
        "poly_prob": market_price,
        **tf,
    }
    return np.array([features_dict[f] for f in FEATURE_NAMES], dtype=np.float32)


def main():
    # Connect to both DBs
    trades_conn = sqlite3.connect("data/trades.db")
    ml_conn = sqlite3.connect("data/feature_store.db")

    # Check existing slugs in ML store
    existing_slugs = {r[0] for r in ml_conn.execute("SELECT market_slug FROM trades WHERE market_slug IS NOT NULL").fetchall()}

    # Get settled trades
    rows = trades_conn.execute(
        "SELECT id, direction, market_price, details, pnl, won FROM trades WHERE status='settled' ORDER BY id"
    ).fetchall()

    added = 0
    skipped = 0
    errors = 0

    for r in rows:
        tid, direction, mkt_price, details_raw, pnl, won = r

        try:
            det = json.loads(details_raw) if details_raw else {}
        except (json.JSONDecodeError, TypeError):
            det = {}

        slug = det.get("slug", "")
        close_ts = det.get("close_ts", 0)

        if not slug or not close_ts:
            print(f"  Trade #{tid}: missing slug/close_ts, skip")
            skipped += 1
            continue

        if slug in existing_slugs:
            print(f"  Trade #{tid}: slug {slug[:30]} already in ML store, skip")
            skipped += 1
            continue

        # Fetch historical candles
        end_ms = close_ts * 1000
        try:
            candles = fetch_candles(end_ms, 200)
        except Exception as e:
            print(f"  Trade #{tid}: fetch candles failed: {e}")
            errors += 1
            continue

        if len(candles) < 30:
            print(f"  Trade #{tid}: only {len(candles)} candles, skip")
            skipped += 1
            continue

        # Build features
        features = build_features_from_candles(candles, mkt_price)
        if features is None:
            print(f"  Trade #{tid}: feature build failed")
            errors += 1
            continue

        # Determine outcome: 1=UP, 0=DOWN
        # won=1 means trade won, so outcome matches the direction bet
        btc_up = (direction == "BUY_UP" and won == 1) or (direction == "BUY_DOWN" and won == 0)
        outcome = 1 if btc_up else 0

        # Insert into feature_store
        feat_dict = dict(zip(FEATURE_NAMES, features.tolist()))
        cols = ["timestamp", "market_slug", "poly_price"] + FEATURE_NAMES + ["outcome"]
        vals = [
            datetime.fromtimestamp(close_ts, tz=timezone.utc).isoformat(),
            slug,
            mkt_price,
        ] + [feat_dict[f] for f in FEATURE_NAMES] + [outcome]

        try:
            ml_conn.execute(
                f"INSERT INTO trades ({', '.join(cols)}) VALUES ({', '.join(['?'] * len(cols))})",
                vals,
            )
            ml_conn.commit()
            existing_slugs.add(slug)
            added += 1
            print(f"  Trade #{tid}: recorded slug={slug[:30]} outcome={'UP' if btc_up else 'DOWN'} dir={direction} won={won}")
        except Exception as e:
            print(f"  Trade #{tid}: insert failed: {e}")
            errors += 1

        time.sleep(0.3)  # rate limit

    ml_conn.close()
    trades_conn.close()

    print(f"\nDone: {added} added, {skipped} skipped, {errors} errors")

    # Show current ML store status
    conn = sqlite3.connect("data/feature_store.db")
    total = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    labeled = conn.execute("SELECT COUNT(*) FROM trades WHERE outcome IS NOT NULL").fetchone()[0]
    conn.close()
    print(f"Feature store: {total} rows, {labeled} labeled")


if __name__ == "__main__":
    main()
