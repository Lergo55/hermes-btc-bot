"""
analysis/ml_engine.py — XGBoost ML 概率预测引擎.

特征体系 (25维):
  OHLCV(9):       rsi, macd_line, macd_signal, pct_b, ret1/3/5/15, vol_regime
  CVD+订单簿(2):  cvd_delta_norm, ob_imbalance
  资金费率+OI(2): funding_rate, oi_change
  清算(2):        liq_imbalance, liq_total_norm
  Tick速度(2):    tick_vel_60s, tick_vel_30s
  Poly OB(1):     poly_ob_imbalance
  背离(2):        spot_momentum, poly_prob (=市场价格)
  时间(5):        hour_sin, hour_cos, is_ny_open, is_asia_open, is_dead_zone
输出: p_up ∈ [0, 1]

集成自: core/strategy/ml_engine.py (原项目)
"""
from __future__ import annotations

import logging
import math
import os
import pickle
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score

from config import AppSettings

log = logging.getLogger("btc-bot")

FEATURE_NAMES = [
    # OHLCV (9)
    "rsi", "macd_line", "macd_signal", "pct_b",
    "ret1", "ret3", "ret5", "ret15", "vol_regime",
    # CVD + 订单簿 (2)
    "cvd_delta_norm", "ob_imbalance",
    # 资金费率 + 持仓 (2)
    "funding_rate", "oi_change",
    # 清算 (2)
    "liq_imbalance", "liq_total_norm",
    # Tick 速度 (2)
    "tick_vel_60s", "tick_vel_30s",
    # Polymarket 订单簿 (1)
    "poly_ob_imbalance",
    # 背离 (2)
    "spot_momentum", "poly_prob",
    # 时间 (5)
    "hour_sin", "hour_cos",
    "is_ny_open", "is_asia_open", "is_dead_zone",
]
NUM_FEATURES = len(FEATURE_NAMES)


# ── 技术指标计算 ──────────────────────────────────────────────


def _rsi(prices: np.ndarray, period: int = 14) -> float:
    if len(prices) < period + 1:
        return 50.0
    diffs = np.diff(prices[-period - 1:])
    gains = np.where(diffs > 0, diffs, 0).mean()
    losses = np.where(diffs < 0, -diffs, 0).mean()
    if losses == 0:
        return 100.0
    rs = gains / losses
    return float(100.0 - 100.0 / (1.0 + rs))


def _ema(values: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1)
    result = np.zeros_like(values)
    result[0] = values[0]
    for i in range(1, len(values)):
        result[i] = alpha * values[i] + (1 - alpha) * result[i - 1]
    return result


def _macd(prices: np.ndarray) -> tuple[float, float]:
    if len(prices) < 26:
        return 0.0, 0.0
    ema12 = _ema(prices, 12)
    ema26 = _ema(prices, 26)
    macd_line = float(ema12[-1] - ema26[-1])
    # Signal line: EMA of MACD line (needs MACD history, use single value for now)
    signal = macd_line  # simplified: use MACD line as signal when no history
    return macd_line, signal


def _bollinger_pct_b(prices: np.ndarray, period: int = 20, std: float = 2.0) -> float:
    if len(prices) < period:
        return 0.5
    chunk = prices[-period:]
    mean = chunk.mean()
    sd = chunk.std(ddof=1)
    if sd == 0:
        return 0.5
    return float((prices[-1] - (mean - std * sd)) / (2 * std * sd))


def _vol_regime(prices_1m: np.ndarray, lookback: int = 60) -> float:
    """波动率状态: 0=低, 1=中, 2=高"""
    if len(prices_1m) < 10:
        return 1.0
    returns = np.diff(prices_1m) / prices_1m[:-1]
    vol = returns.std()
    # 简单的三分位: <0.1%=低, <0.3%=中, >=0.3%=高
    if vol < 0.001:
        return 0.0
    elif vol < 0.003:
        return 1.0
    return 2.0


def _time_features(dt: Optional[datetime] = None) -> dict:
    dt = dt or datetime.now(timezone.utc)
    hour = dt.hour + dt.minute / 60.0
    return {
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "is_ny_open": float(13 <= dt.hour < 16),
        "is_asia_open": float(dt.hour in {0, 1}),
        "is_dead_zone": float(6 <= dt.hour < 10),
    }


# ── ML 模型 ────────────────────────────────────────────────────


class MLModel:
    """
    XGBoost 概率预测模型.

    用法:
        model = MLModel(settings)
        p_up = model.predict(prices_binance_1m, market_price)
        model.record_decision(...)
        model.record_outcome(...)
        model.maybe_retrain()
    """

    def __init__(self, settings: AppSettings):
        self.model_path = settings.ml_model_path
        self.db_path = settings.ml_feature_store
        self.min_samples = settings.ml_min_samples
        self.retrain_days = settings.ml_retrain_days
        self.min_edge = settings.min_edge

        self._model: Any = None
        self._lock = threading.Lock()
        self._sample_count = 0

        self._ensure_db()
        self._load_model()
        self._refresh_sample_count()

        log.info(
            "ML Model: samples=%d, active=%s, path=%s",
            self._sample_count, self.is_active, self.model_path,
        )

    # ── 数据库 ──────────────────────────────────────────────

    def _ensure_db(self):
        """Create or migrate the feature store database."""
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        conn = sqlite3.connect(self.db_path)

        old_cols = {c[1] for c in conn.execute("PRAGMA table_info(trades)").fetchall()}

        if not old_cols:
            # 表不存在 → 创建
            self._create_table(conn)
        elif "chainlink_entry" in old_cols:
            # 旧 schema (有多余列或缺少列) → 迁移
            self._migrate_table(conn)
        else:
            # schema 已正确, 检查是否有缺失列 (向后兼容)
            for f in FEATURE_NAMES:
                if f not in old_cols:
                    try:
                        conn.execute(f"ALTER TABLE trades ADD COLUMN {f} REAL")
                        log.info("ML DB: added missing column %s", f)
                    except Exception:
                        pass
            conn.commit()

        conn.close()

    def _create_table(self, conn):
        cols = ", ".join(f"{f} REAL" for f in FEATURE_NAMES)
        conn.execute(f"""
            CREATE TABLE trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                market_slug TEXT,
                poly_price REAL,
                {cols},
                outcome INTEGER,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)
        conn.commit()
        log.info("ML DB created: %d feature columns", len(FEATURE_NAMES))

    def _migrate_table(self, conn):
        # 从旧 schema 迁移: 保留 OHLCV + 时间特征, 丢弃衍生品特征
        rows = conn.execute("SELECT * FROM trades").fetchall()
        old_col_names = [c[1] for c in conn.execute("PRAGMA table_info(trades)").fetchall()]

        conn.execute("DROP TABLE trades")
        self._create_table(conn)

        # 回填数据
        migrated = 0
        for row in rows:
            try:
                feat_idx = []
                for f in FEATURE_NAMES:
                    if f in old_col_names:
                        feat_idx.append(old_col_names.index(f))
                    else:
                        feat_idx.append(-1)  # 新列, 用 NULL
                feat_vals = [row[i] if i >= 0 else None for i in feat_idx]

                ts_idx = old_col_names.index("timestamp") if "timestamp" in old_col_names else 1
                slug_idx = old_col_names.index("market_slug") if "market_slug" in old_col_names else 2
                price_idx = old_col_names.index("poly_price") if "poly_price" in old_col_names else 3
                outcome_idx = old_col_names.index("outcome") if "outcome" in old_col_names else -1

                all_vals = [row[ts_idx], row[slug_idx], row[price_idx]] + feat_vals
                if outcome_idx >= 0:
                    all_vals.append(row[outcome_idx])
                else:
                    all_vals.append(None)

                cols_str = "timestamp, market_slug, poly_price, " + ", ".join(FEATURE_NAMES) + ", outcome"
                placeholders = ", ".join(["?"] * len(all_vals))
                conn.execute(
                    f"INSERT INTO trades ({cols_str}) VALUES ({placeholders})",
                    all_vals,
                )
                migrated += 1
            except Exception as e:
                log.debug("ML migrate skip row: %s", e)

        conn.commit()
        log.info("ML DB migrated: %d/%d rows kept, %d features", migrated, len(rows), len(FEATURE_NAMES))

    def _refresh_sample_count(self):
        try:
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute(
                    "SELECT COUNT(*) FROM trades WHERE outcome IS NOT NULL"
                ).fetchone()
                self._sample_count = row[0] if row else 0
        except Exception:
            self._sample_count = 0

    # ── 模型持久化 ──────────────────────────────────────────

    def _load_model(self):
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, "rb") as f:
                    self._model = pickle.load(f)
                log.info("ML Model loaded from %s", self.model_path)
            except Exception as e:
                log.warning("ML Model load failed: %s", e)

    def _save_model(self):
        if self._model is None:
            return
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(self._model, f)
        log.info("ML Model saved to %s", self.model_path)

    # ── 特征构建 ────────────────────────────────────────────

    def build_features(
        self,
        prices_1m: np.ndarray,       # Binance 1m candles close prices (200 candles)
        market_price: float,          # Polymarket 当前 UP 价格
        market_data: Optional[dict] = None,  # Binance market features (funding, OI, CVD, etc.)
    ) -> Optional[np.ndarray]:
        """
        从 Binance 1m K 线 + 衍生品市场数据构建特征向量.

        market_data 由 data_sources.binance.fetch_all_market_features() 提供,
        包含 funding_rate, oi_change, ob_imbalance, cvd_delta_norm, tick_vel_*, liq_*, spot_momentum.
        """
        now = datetime.now(timezone.utc)
        tf = _time_features(now)

        prices = np.asarray(prices_1m, dtype=np.float64)
        returns = np.diff(prices) / prices[:-1] if len(prices) > 1 else np.array([0.0])

        md = market_data or {}

        try:
            # MACD 只算一次, 避免重复计算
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

                # 衍生品/订单簿 (从 Binance REST/WebSocket 实时获取)
                "cvd_delta_norm": float(md.get("cvd_delta_norm", 0.0)),
                "ob_imbalance": float(md.get("ob_imbalance", 0.0)),
                "funding_rate": float(md.get("funding_rate", 0.0)),
                "oi_change": float(md.get("oi_change", 0.0)),
                "liq_imbalance": float(md.get("liq_imbalance", 0.0)),
                "liq_total_norm": float(md.get("liq_total_norm", 0.0)),
                "tick_vel_60s": float(md.get("tick_vel_60s", 0.0)),
                "tick_vel_30s": float(md.get("tick_vel_30s", 0.0)),
                "poly_ob_imbalance": float(md.get("poly_ob_imbalance", 0.0)),

                # 背离 (2 features)
                "spot_momentum": float(md.get("spot_momentum", 0.0)),
                "poly_prob": market_price,

                # 时间特征 (5 features)
                **tf,
            }
            return np.array([features[f] for f in FEATURE_NAMES], dtype=np.float32)
        except Exception as e:
            log.warning("Feature build failed: %s", e)
            return None

    # ── 预测 ────────────────────────────────────────────────

    @property
    def is_active(self) -> bool:
        """模型可用于推理: 有模型文件 + (有足够样本 或 已有训练好的模型)."""
        if self._model is None:
            return False
        # 如果有模型文件且已加载, 就可以用 (来自训练脚本)
        if os.path.exists(self.model_path):
            return True
        return self._sample_count >= self.min_samples

    def predict(self, feature_vector: np.ndarray) -> Optional[float]:
        """返回 p_up ∈ [0, 1]，如模型不可用返回 None."""
        if not self.is_active:
            return None
        with self._lock:
            try:
                proba = self._model.predict_proba(feature_vector.reshape(1, -1))[0]
                return float(proba[1])
            except Exception as e:
                log.warning("ML predict failed: %s", e)
                return None

    # ── 记录交易 (用于后续训练) ─────────────────────────────

    def record_decision(
        self, market_slug: str, poly_price: float, features: np.ndarray
    ) -> Optional[int]:
        """Record ML features for a window. Skips if slug already exists."""
        try:
            feat_dict = dict(zip(FEATURE_NAMES, features.tolist()))
            cols = ["timestamp", "market_slug", "poly_price"] + FEATURE_NAMES
            vals = [datetime.now(timezone.utc).isoformat(), market_slug, poly_price]
            vals += [feat_dict[f] for f in FEATURE_NAMES]

            with sqlite3.connect(self.db_path) as conn:
                # 去重: slug 已存在则跳过
                exists = conn.execute(
                    "SELECT 1 FROM trades WHERE market_slug=? LIMIT 1", (market_slug,)
                ).fetchone()
                if exists:
                    log.debug("ML record skipped: duplicate slug %s", market_slug[:30])
                    return None
                cur = conn.execute(
                    f"INSERT INTO trades ({', '.join(cols)}) VALUES ({', '.join(['?'] * len(cols))})",
                    vals,
                )
                conn.commit()
                return cur.lastrowid
        except Exception as e:
            log.error("ML record failed: %s", e)
            return None

    def record_outcome(self, trade_id: int, outcome: int, entry: float = 0.0, exit_: float = 0.0):
        try:
            with sqlite3.connect(self.db_path) as conn:
                # 防重复: 已标注过则不再更新
                existing = conn.execute(
                    "SELECT outcome FROM trades WHERE id=? AND outcome IS NOT NULL",
                    (trade_id,),
                ).fetchone()
                if existing:
                    log.debug("ML outcome skip: trade=%d already=%s", trade_id, existing[0])
                    return
                conn.execute(
                    "UPDATE trades SET outcome=? WHERE id=?",
                    (outcome, trade_id),
                )
                conn.commit()
            self._sample_count += 1
            log.info("ML outcome recorded: trade=%d, %s", trade_id, "UP" if outcome == 1 else "DOWN")
        except Exception as e:
            log.warning("ML record outcome failed: %s", e)

    # ── 训练 ────────────────────────────────────────────────

    def retrain(self) -> bool:
        # 刷新样本数 (可能被外部脚本直接写DB)
        self._refresh_sample_count()
        if self._sample_count < self.min_samples:
            log.info("ML retrain: not enough samples %d < %d", self._sample_count, self.min_samples)
            return False

        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    f"SELECT {', '.join(FEATURE_NAMES)}, outcome FROM trades "
                    "WHERE outcome IS NOT NULL ORDER BY id"
                ).fetchall()

            if len(rows) < self.min_samples:
                return False

            X = np.array([r[:-1] for r in rows], dtype=np.float32)
            y = np.array([r[-1] for r in rows], dtype=np.int32)
            split = int(len(X) * 0.8)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]

            log.info("Training XGBoost on %d samples...", len(X_train))
            base = xgb.XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                eval_metric="logloss", random_state=42, n_jobs=-1,
            )
            calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=3)
            calibrated.fit(X_train, y_train)

            y_pred = calibrated.predict_proba(X_test)[:, 1]
            brier = brier_score_loss(y_test, y_pred)
            auc = roc_auc_score(y_test, y_pred)
            log.info("ML retrain done — Brier=%.4f AUC=%.4f", brier, auc)

            with self._lock:
                self._model = calibrated
            self._save_model()
            return True
        except Exception as e:
            log.error("ML retrain failed: %s", e)
            return False

    def maybe_retrain(self):
        """每日检查是否需要重训."""
        import time
        lock_path = self.model_path + ".lock"
        if os.path.exists(lock_path) and time.time() - os.path.getmtime(lock_path) < 3600:
            return  # 防止并发重训
        try:
            with open(lock_path, "w") as f:
                f.write("")
            self.retrain()
        finally:
            if os.path.exists(lock_path):
                os.remove(lock_path)

    def stats(self) -> dict:
        return {
            "active": self.is_active,
            "samples": self._sample_count,
            "min_samples": self.min_samples,
        }
