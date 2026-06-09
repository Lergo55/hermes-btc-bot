#!/usr/bin/env python3
"""
backtest/train_model.py — 从历史 Binance 数据训练 XGBoost 模型.

用法:
  python3 backtest/train_model.py                     # 默认训练30天
  python3 backtest/train_model.py --days 60            # 训练60天
  python3 backtest/train_model.py --output models/xgboost_model.pkl

原理:
  1. 下载 N 天 BTC 1分钟 K 线数据
  2. 模拟 15分钟 UP/DOWN 市场 (价格涨=UP, 跌=DOWN)
  3. 为每个窗口计算25维特征向量
  4. 训练 XGBoost + 概率校准 (CalibratedClassifierCV)
  5. 保存模型到 models/xgboost_model.pkl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score

from analysis.ml_engine import FEATURE_NAMES, _rsi, _macd, _bollinger_pct_b, _vol_regime, _time_features

log = lambda msg: print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def fetch_historical_klines(days: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """
    从 Binance 获取历史 1m K 线数据.

    Returns: (close_prices, timestamps)
    """
    import urllib.request

    limit = min(days * 1440, 500)  # 500 per batch (avoid IncompleteRead)
    all_prices = []
    all_ts = []
    end_time = int(time.time() * 1000)

    log(f"正在下载 {days} 天 BTC 1m 数据...")
    batches = 0
    while len(all_prices) < days * 1200:  # 略多于需要的
        url = (f"https://api.binance.com/api/v3/klines?"
               f"symbol=BTCUSDT&interval=1m&limit={limit}&endTime={end_time}")
        req = urllib.request.Request(url, headers={"User-Agent": "bot/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                candles = json.loads(resp.read().decode())
        except Exception as e:
            log(f"  下载失败: {e}, 等待后重试...")
            time.sleep(3)
            continue

        if not candles or len(candles) < 2:
            break

        prices = [float(c[4]) for c in candles]  # close
        timestamps = [int(c[0]) for c in candles]
        all_prices = prices + all_prices
        all_ts = timestamps + all_ts
        end_time = timestamps[0] - 1
        batches += 1

        if batches % 5 == 0:
            log(f"  已下载 {len(all_prices)} 条...")

        if len(candles) < limit:
            break  # 已到最早数据

    log(f"  完成: {len(all_prices)} 条 K 线 ({batches} 批次)")
    return np.array(all_prices, dtype=np.float64), np.array(all_ts, dtype=np.int64)


def generate_samples(prices_1m: np.ndarray, timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    从 1m 价格数据生成 15分钟窗口训练样本.

    每个 15分钟窗口 (900s):
      - 输入: 窗口前 200 根 1m 价格 → 16维特征 (与实时bot一致)
      - 输出: 1 (UP) 或 0 (DOWN) — 窗口结束时价格高于开始时

    窗口步长 = 15分钟 (不重叠), 防止相邻窗口过拟合.
    """
    samples = []
    labels = []
    window_sec = 900
    lookback_candles = 200  # 与实时 bot 一致: MACD需26+, Bollinger需20+
    window_points = window_sec // 60  # 15

    # 去重+排序
    idx = np.argsort(timestamps)
    prices_1m = prices_1m[idx]
    timestamps = timestamps[idx]
    _, unique_idx = np.unique(timestamps, return_index=True)
    prices_1m = prices_1m[unique_idx]
    timestamps = timestamps[unique_idx]

    log(f"  去重后: {len(prices_1m)} 个唯一 K 线")

    # 滑动 15 分钟窗口, 步长 = window_points (不重叠)
    skipped = 0
    for start_idx in range(0, len(prices_1m) - lookback_candles, window_points):
        # 检查时间连续性 (允许最多 5 分钟间隙)
        if start_idx + lookback_candles >= len(prices_1m):
            break
        ts_range = timestamps[start_idx + lookback_candles - 1] - timestamps[start_idx]
        expected_range = (lookback_candles - 1) * 60 * 1000  # ms
        if ts_range > expected_range * 1.35:
            skipped += 1
            continue

        # 特征: 用前 200 根 K 线 (与实时 bot 一致)
        # lookback 窗口: [start_idx, start_idx+200)
        lookback_prices = prices_1m[start_idx:start_idx + lookback_candles]

        # 标签: 后续 15 分钟窗口的涨跌 (lookback 之后, 不重叠)
        pred_start = start_idx + lookback_candles
        pred_end = pred_start + window_points
        if pred_end > len(prices_1m):
            break
        # 检查预测窗口的时间连续性
        ts_pred = timestamps[pred_end - 1] - timestamps[pred_start]
        if ts_pred > (window_sec * 1.3) * 1000:
            skipped += 1
            continue

        open_price = prices_1m[pred_start]
        close_price = prices_1m[pred_end - 1]
        label = 1 if close_price > open_price else 0

        # 计算特征
        features = compute_features(lookback_prices)
        if features is not None:
            samples.append(features)
            labels.append(label)

    log(f"  生成样本: {len(samples)} 个 (跳过 {skipped} 个缺口)")
    return np.array(samples, dtype=np.float32), np.array(labels, dtype=np.int32)


def compute_features(prices: np.ndarray) -> Optional[np.ndarray]:
    """为 15分钟窗口计算特征向量 (与实时 bot build_features 一致).

    使用前 200 根 1m K 线计算技术指标.
    poly_prob 固定为 0.5 (无法知道历史 Polymarket 市场报价).
    """
    import numpy as np
    try:
        prices = np.asarray(prices, dtype=np.float64)
        returns = np.diff(prices) / prices[:-1] if len(prices) > 1 else np.array([0.0])
        tf = _time_features()

        # MACD 只算一次
        macd_vals = _macd(prices)
        features = {
            # OHLCV (9 features)
            "rsi": _rsi(prices, 14),
            "macd_line": macd_vals[0],
            "macd_signal": macd_vals[1],
            "pct_b": _bollinger_pct_b(prices),
            "ret1": float(returns[-1]) if len(returns) >= 1 else 0.0,
            "ret3": float(returns[-3:].mean()) if len(returns) >= 3 else 0.0,
            "ret5": float(returns[-5:].mean()) if len(returns) >= 5 else 0.0,
            "ret15": float(returns[-15:].mean()) if len(returns) >= 15 else 0.0,
            "vol_regime": _vol_regime(prices),

            # 衍生品/订单簿 (历史回测不可得,填0)
            "cvd_delta_norm": 0.0,
            "ob_imbalance": 0.0,
            "funding_rate": 0.0,
            "oi_change": 0.0,
            "liq_imbalance": 0.0,
            "liq_total_norm": 0.0,
            "tick_vel_60s": 0.0,
            "tick_vel_30s": 0.0,
            "poly_ob_imbalance": 0.0,

            # 背离 (2 features)
            "spot_momentum": (prices[-1] - prices[-6]) / prices[-6] if len(prices) >= 6 else 0.0,
            "poly_prob": 0.5,  # 历史数据无法知道Polymarket报价,取中性值

            # 时间特征 (5 features)
            **tf,
        }
        return np.array([features[f] for f in FEATURE_NAMES], dtype=np.float32)
    except Exception:
        return None


def train(X: np.ndarray, y: np.ndarray, model_path: str) -> bool:
    """训练 XGBoost 模型并保存."""
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    log(f"训练 XGBoost: {len(X_train)} 训练 / {len(X_test)} 测试样本")

    base = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    calibrated.fit(X_train, y_train)

    y_pred = calibrated.predict_proba(X_test)[:, 1]
    brier = brier_score_loss(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred)
    log(f"  测试集: Brier={brier:.4f} AUC={auc:.4f}")
    log(f"  基准准确率: {max(y_test.mean(), 1 - y_test.mean()):.1%} (全部猜同一边)")

    try:
        import pickle
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump(calibrated, f)
        log(f"模型已保存: {model_path}")
        return True
    except Exception as e:
        log(f"保存失败: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="从历史数据训练 XGBoost 模型")
    parser.add_argument("--days", type=int, default=30, help="训练天数 (默认30)")
    parser.add_argument("--output", default="models/xgboost_model.pkl", help="模型输出路径")
    args = parser.parse_args()

    log(f"XGBoost 训练脚本启动")
    log(f"  参数: days={args.days}, output={args.output}")

    # 1. 获取历史数据
    prices, timestamps = fetch_historical_klines(args.days)

    # 2. 生成训练样本
    X, y = generate_samples(prices, timestamps)

    if len(X) < 200:
        log(f"错误: 样本数不足 ({len(X)} < 200), 尝试扩展数据范围")
        return 1

    log(f"  特征维度: {X.shape}")
    log(f"  标签分布: UP={y.sum()} DOWN={len(y)-y.sum()} (UP占比={y.mean():.1%})")

    # 3. 训练
    train(X, y, args.output)

    log("完成!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
