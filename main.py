"""
main.py — BTC 15-minute Polymarket Trading Bot (Markov Chain + ML)

Entry point for the bot. Runs the infinite trading loop:
  prepare → analyze → decide → execute → settle → report

Usage:
  python3 main.py                    # dry run (paper trading, default)
  python3 main.py --live             # real trading (requires keys)
  python3 main.py --once             # single cycle (for testing)
  python3 main.py --backtest DAYS    # backtest on historical data
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime, timezone

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_settings, AppSettings
from analysis.markov import analyze_window, update_global_matrix, MarkovAnalysis
from analysis.probability import estimate_probability, kelly_fraction, compute_odds, position_size
from analysis.ml_engine import MLModel
import numpy
from strategy.decision import make_decision, TradeDecision
from risk.limits import RiskManager
from learning.journal import TradeJournal
from monitor.metrics import MetricsExporter, start_metrics, set_dashboard_balance
from data.chainlink import ChainlinkFeed, fetch_binance_price
from execution.polymarket import PolymarketAPI
from data_sources.binance import fetch_all_market_features, start_liquidation_stream
from strategy.arbitrage import check_arbitrage, execute_arbitrage
# ── Logger (立即刷盘, 防崩溃丢日志) ──
class _ImmediateFileHandler(logging.FileHandler):
    def emit(self, record):
        super().emit(record)
        self.flush()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        _ImmediateFileHandler("data/bot.log", delay=False),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("btc-bot")

# 去重: 移除重复的 FileHandler (防止某些情况下 basicConfig 被多次触发)
_root = logging.getLogger()
_seen_files = set()
for _h in list(_root.handlers):
    _fn = getattr(_h, 'baseFilename', None)
    if _fn:
        if _fn in _seen_files:
            _root.removeHandler(_h)
        else:
            _seen_files.add(_fn)


def _bjt(ts):
    """UTC 时间戳转北京时区字符串."""
    from datetime import timedelta
    bjt = datetime.fromtimestamp(ts, tz=timezone.utc) + timedelta(hours=8)
    return bjt.strftime("%H:%M:%S")


def _bjt_full(ts):
    """带日期的北京时间."""
    from datetime import timedelta
    bjt = datetime.fromtimestamp(ts, tz=timezone.utc) + timedelta(hours=8)
    return bjt.strftime("%m-%d %H:%M:%S")


class Bot:
    """Main trading bot loop."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.api = PolymarketAPI(settings)
        self.risk = RiskManager(settings)
        self.journal = TradeJournal(settings.trade_journal)
        self.chainlink = ChainlinkFeed(
            ws_url=settings.chainlink_ws_url,
            symbol=settings.btc_chainlink_symbol,
        )
        self.metrics = start_metrics(port=8000)
        self.ml_model = MLModel(settings) if settings.ml_calibration_enabled else None
        if not settings.is_dry_run:
            self.chainlink.start()

        # Trend filter state
        self._last_window_directions: list[str] = []  # "UP" or "DOWN"
        self._window_count = 0
        self._traded_windows: set[int] = set()  # 已交易的窗口close_ts
        self._recorded_ml_windows: set[str] = set()  # 已录特征的窗口slug (含未交易窗口)
        self._current_ml_id: int | None = None   # 当前窗口录到的ML库ID
        self._last_synced = {"total": 0, "wins": 0, "pnl": 0.0}

        # Global Markov transition matrix (accumulated across windows)
        self.global_markov_matrix = None
        self.current_markov: MarkovAnalysis | None = None
        # Daily reset tracking
        self._last_report_date = ""
        self._last_daily_pnl = 0.0

        # Binance market data cache (refreshed every ~30s)
        self._market_data: dict = {}
        self._market_data_ts = 0.0

        # Shared candle cache (avoid duplicate Binance calls)
        self._candle_map: dict = {}
        self._candle_map_ts = 0

        # Start liquidation WebSocket in background
        start_liquidation_stream()

        # Live-mode PnL tracking: first CLOB reading = initial balance
        self._initial_clob_balance = 0.0
        self._daily_start_balance = 0.0  # 今日起始余额

        # 套利节流
        self._last_arb_check = 0.0
        self._arb_trades: list[dict] = []  # 套利交易记录

    def run(self):
        """Main trading loop."""
        log.info("=" * 60)
        log.info("Bot starting (mode: %s)", "LIVE" if self.settings.live else "PAPER")
        log.info("Bankroll: $%.2f | Kelly fraction: %.0f%% | Min edge: %.0f%%",
                 self.settings.bankroll_usd,
                 self.settings.kelly_fraction * 100,
                 self.settings.min_edge * 100)
        log.info("=" * 60)

        log.info("Bot started, mode=%s bankroll=$%.0f",
                 "LIVE" if self.settings.live else "PAPER",
                 self.settings.bankroll_usd)
        log.info("Dashboard: http://localhost:8000")

        # Set system info
        self.metrics.set_system_info(
            mode="LIVE" if self.settings.live else "PAPER",
            bankroll=self.settings.bankroll_usd,
        )

        try:
            while True:
                try:
                    self._cycle()
                except Exception as e:
                    log.error("Cycle error: %s", e)
                    for h in log.handlers:
                        h.flush()
                    import traceback
                    log.error("Traceback:\n%s", traceback.format_exc())
                    for h in log.handlers:
                        h.flush()
                    time.sleep(10)
        except KeyboardInterrupt:
            log.info("Bot stopped by user")
        finally:
            self.journal.close()

    def _cycle(self):
        """Single trading cycle (one 15-min window)."""
        settings = self.settings
        window_sec = settings.window_seconds
        now = int(time.time())

        # Compute next window close time
        close_ts = ((now // window_sec) + 1) * window_sec
        seconds_left = close_ts - now
        window_start = close_ts - window_sec

        # 每周期清除上窗口的 ML ID，防止错误关联
        self._current_ml_id = None

        # ── 同步指标 (每轮都跑, 直接读CLOB余额) ──
        self._sync_metrics_from_db()

        # ── 结算已过期窗口 (必须在所有return之前, 否则窗口关闭后结算跑不到) ──
        self._settle_past_trades()

        # ── 自动赎回 + 收益追踪 (每2分钟检查一次) ──
        if not settings.is_dry_run and (now % 120) < 15:
            self._auto_redeem_and_track()

        # ── Daily reset ──
        if self.risk.need_daily_reset():
            self.risk.reset_daily()
            # 重置今日起始余额为当前 CLOB 余额
            if not settings.is_dry_run and self._initial_clob_balance > 0:
                self._daily_start_balance = self.risk.state.current_balance

        # ── ML periodic retrain ──
        if self.ml_model and now % 3600 < 60:
            self.ml_model.maybe_retrain()

        # ── Daily report (每天一次, 不是每小时) ──
        today_str = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")
        if today_str != self._last_report_date:
            self._last_report_date = today_str
            self._send_daily_report()

        # ── 套利检查 (每30秒一次, 不限窗口) ──
        self._check_arbitrage(now)
        wake_at = close_ts - settings.wake_before_close_seconds
        if now < wake_at:
            sleep_sec = wake_at - now
            log.info("Sleeping %.0fs until entry window (close at %s BJT / %s UTC)",
                     sleep_sec, _bjt(close_ts), datetime.fromtimestamp(close_ts, tz=timezone.utc).strftime("%H:%M:%S"))
            time.sleep(min(sleep_sec, 30))  # wake every 30s to check
            return  # next cycle will enter entry window

        # ── Entry Window ──
        if seconds_left > settings.entry_window_max_seconds:
            time.sleep(1)
            return

        if seconds_left <= 0:
            log.info("Window closed at %s BJT / %s UTC",
                     _bjt(close_ts), datetime.fromtimestamp(close_ts, tz=timezone.utc).strftime("%H:%M:%S"))
            return

        # ── 重复窗口保护: 一个窗口只交易一次 ──
        if close_ts in self._traded_windows:
            log.debug("Window %s already traded, waiting for close", _bjt(close_ts))
            time.sleep(5)
            return

        log.info("=== Entry Window: %ds left (close: %s BJT / %s UTC) ===",
                 seconds_left,
                 _bjt(close_ts),
                 datetime.fromtimestamp(close_ts, tz=timezone.utc).strftime("%H:%M:%S"))

        # ── Step 1: Fetch BTC price data ──
        # 30根做Markov分析, 200根做ML推理 (MACD/Bollinger需要更多数据)
        price_data = self._fetch_prices()
        if price_data is None:
            log.warning("No price data available, skipping")
            time.sleep(5)
            return

        prices_30m, prices_200m, current_price = price_data

        # ── Step 2: Trend Filter ──
        # 根据最近N个窗口的方向一致性,动态调整Markov阈值
        effective_threshold = settings.markov_persistence_threshold
        if settings.trend_filter_enabled and len(self._last_window_directions) >= settings.trend_filter_windows:
            recent = self._last_window_directions[-settings.trend_filter_windows:]
            if all(d == "UP" for d in recent) or all(d == "DOWN" for d in recent):
                effective_threshold -= settings.trend_filter_threshold_discount
                log.info("Trend filter: 连续%d个%s方向 → 阈值降至%.0f%%",
                         settings.trend_filter_windows, recent[0], effective_threshold * 100)

        # ── Step 3: Markov Chain Analysis (30分钟lookback) ──
        markov = analyze_window(
            price_series=prices_30m,
            threshold=effective_threshold,
        )
        if markov:
            # Update global matrix
            if self.global_markov_matrix is not None:
                self.global_markov_matrix = update_global_matrix(
                    self.global_markov_matrix, prices_30m, alpha=0.3
                )
            else:
                self.global_markov_matrix = markov.transition_matrix.copy()

            # Push Markov metrics
            self.metrics.update_markov(
                persistence=markov.persistence_prob,
                entropy=markov.entropy,
                is_tradable=markov.is_tradable,
            )

            log.info("Markov: state=%s p(persist)=%.1f%% entropy=%.3f dir=%s",
                     markov.current_state.label,
                     markov.persistence_prob * 100,
                     markov.entropy,
                     markov.predicted_direction)
            self._window_count += 1

            # 记录窗口方向用于趋势过滤
            if markov.predicted_direction in ("UP", "DOWN"):
                self._last_window_directions.append(markov.predicted_direction)
                if len(self._last_window_directions) > 10:
                    self._last_window_directions.pop(0)
        else:
            log.info("Markov: insufficient data (only %d prices)", len(prices_30m))

        # ── Step 4: Find current market ──
        market = self.api.find_current_market("btc", "up", window_sec, close_ts=close_ts)
        if not market:
            market = self.api.find_current_market("btc", "down", window_sec, close_ts=close_ts)
        if not market:
            log.warning("Could not find current market for close_ts=%d", close_ts)
            time.sleep(5)
            return

        # 验证市场窗口时间: 拒绝过期窗口
        market_close_ts = getattr(market, "close_time", 0) or getattr(market, "expire_time", 0)
        if not market_close_ts:
            # 从 slug 提取: "btc-updown-15m-{timestamp}"
            try:
                market_close_ts = int(market.slug.split("-")[-1])
            except (ValueError, AttributeError, IndexError):
                market_close_ts = 0
        if abs(market_close_ts - close_ts) > window_sec:
            log.warning("Market mismatch: bot close_ts=%d (%s) != market close_ts=%d (%s), skipping",
                        close_ts, _bjt(close_ts), market_close_ts, _bjt(market_close_ts) if market_close_ts else "?")
            time.sleep(5)
            return

        market_price_up = market.outcome_prices[0]
        log.info("Market: %s | UP=%.1f%% DOWN=%.1f%%",
                 market.slug, market_price_up * 100, (1 - market_price_up) * 100)

        # ── Step 4: ML inference (if available) ──
        ml_prob = self._ml_inference(prices_200m, market_price_up)

        # ── Step 4.5: Self-learning — 每个窗口都录特征到 ML 库 ──
        if self.ml_model and market.slug not in self._recorded_ml_windows:
            try:
                market_data = self._fetch_market_data()
                features = self.ml_model.build_features(
                    numpy.array(prices_200m, dtype=numpy.float64), market_price_up,
                    market_data=market_data,
                )
                if features is not None:
                    ml_id = self.ml_model.record_decision(market.slug, market_price_up, features)
                    if ml_id:
                        self._recorded_ml_windows.add(market.slug)
                        self._current_ml_id = ml_id
                        log.debug("ML window recorded: slug=%s ml_id=%s", market.slug[:30], ml_id)
            except Exception as e:
                log.debug("ML window record failed: %s", e)

        # ── Step 5: Make trading decision ──
        # 用风控追踪的实际余额, 如果可用则优先CLOB余额
        bankroll = self.risk.state.current_balance or self.settings.bankroll_usd
        decision = make_decision(
            settings=settings,
            markov=markov,
            market_price_up=market_price_up,
            ml_prob_up=ml_prob,
            seconds_left=seconds_left,
            bankroll=bankroll,
        )

        # ── Step 6: Risk Check ──
        risk_ok, risk_reason = self.risk.check()

        # Push decision + balance metrics
        self.metrics.update_decision(
            edge=decision.edge,
            kelly_size=decision.quantity,
            market_price=market_price_up,
            model_price=decision.model_price,
        )
        self.metrics.update_balance(
            balance=self.risk.state.current_balance,
            drawdown_pct=self.risk.state.drawdown_pct,
            consecutive_losses=self.risk.state.consecutive_losses,
        )
        self.metrics.tick()

        # ── Step 7: Execute ──
        if decision.should_trade and risk_ok:
            log.info(">>> TRADE: %s | edge=%.1f%% | size=$%.2f | reason=%s",
                     decision.direction, decision.edge * 100, decision.quantity, decision.reason)
            for h in log.handlers:
                h.flush()

            # 标记窗口已交易, 防止重复
            self._traded_windows.add(close_ts)

            # 把 slug 记入决策详情
            decision.details["slug"] = market.slug
            decision.details["close_ts"] = close_ts

            # 用市价单(FOK)立即成交, 省去撤单逻辑
            token_id = market.token_id_yes if decision.direction == "BUY_UP" else market.token_id_no
            amount_usd = decision.quantity
            result = self.api.place_market_order(token_id, "BUY", amount_usd)
            if result.success:
                log.info("Market order FILLED: $%.2f %s (id=%s)", amount_usd, decision.direction, result.order_id[:20] if result.order_id else "?")
                # 成交后才记录到数据库
                decision.details["token_id"] = token_id
                decision.details["condition_id"] = market.condition_id
                decision.details["order_id"] = result.order_id
                trade_id = self.journal.record_decision(decision, markov, ml_prob)
                # 交易已记录，等窗口结束通过 _settle_past_trades 结算盈亏
                if trade_id:
                    # 不要手动 inc — _sync_metrics_from_db 统一计数
                    log.info("Trade #%d recorded, price=%.2f", trade_id, market_price_up)
                # 关联已录的ML特征（Step 4.5 已录；若跨周期_id丢失则按slug反查）
                if trade_id:
                    link_id = self._current_ml_id
                    if not link_id and self.ml_model:
                        try:
                            import sqlite3 as _sq
                            c = _sq.connect(self.ml_model.db_path)
                            r = c.execute("SELECT id FROM trades WHERE market_slug=? LIMIT 1", (market.slug,)).fetchone()
                            c.close()
                            if r: link_id = r[0]
                        except: pass
                    if link_id:
                        self.journal._conn.execute(
                            "UPDATE trades SET details=json_set(details, '$.ml_trade_id', ?) WHERE id=?",
                            (link_id, trade_id)
                        )
                        self.journal._conn.commit()
                        log.info("ML linked: trade #%d → ml_id=%s", trade_id, link_id)
            else:
                log.error("Market order FAILED: %s", result.reason)

        elif not risk_ok:
            log.info("Risk block: %s", risk_reason)
        else:
            log.info("No trade: %s", decision.reason)

        # ── Sleep until next poll ──
        if seconds_left > 10:
            time.sleep(min(5, seconds_left - 5))
        else:
            time.sleep(1)

    def _check_arbitrage(self, now: int):
        """检查并执行套利 (每30秒节流)."""
        if self.settings.is_dry_run:
            return
        if now - self._last_arb_check < 30:
            return
        self._last_arb_check = now

        try:
            arb = check_arbitrage(self.api, min_profit_pct=0.005, min_size=2.0)
            if arb:
                log.info("ARB OPPORTUNITY: UP=%.4f DOWN=%.4f cost=%.4f profit=%.1f%%",
                         arb.ask_up, arb.ask_down, arb.total_cost, arb.profit_pct * 100)
                ok, detail = execute_arbitrage(self.api, arb, amount=5.0)
                if ok:
                    self._arb_trades.append({
                        "time": now,
                        "up": arb.ask_up, "down": arb.ask_down,
                        "cost": arb.total_cost, "profit_pct": arb.profit_pct,
                        "detail": detail,
                    })
        except Exception as e:
            log.debug("Arb check error: %s", e)

    def _fetch_prices(self) -> tuple | None:
        """
        Fetch BTC price data:
        - 30 candles (30分钟lookback) → Markov Chain分析
        - 200 candles (200分钟lookback) → ML推理 (MACD需26+, Bollinger需20+)
        """
        import urllib.request, json as j

        # Try Chainlink first (real-time)
        chainlink_tick = self.chainlink.get_latest()
        current_price = None
        if chainlink_tick and chainlink_tick.price > 0:
            current_price = chainlink_tick.price

        # Get 1m candles from Binance (取200根给ML足够lookback)
        try:
            url = ("https://api.binance.com/api/v3/klines?"
                   f"symbol=BTCUSDT&interval=1m&limit=200")
            req = urllib.request.Request(url, headers={"User-Agent": "bot/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                candles = j.loads(resp.read().decode())
            all_prices = [float(c[4]) for c in candles]
            if len(all_prices) < 30:
                return None
            # 取最近30根做Markov, 全部200根做ML
            prices_30m = all_prices[-30:]   # 最近30根 → Markov
            prices_200m = all_prices         # 全部200根 → ML
            if current_price is None:
                current_price = all_prices[-1]
            return prices_30m, prices_200m, current_price
        except Exception as e:
            log.warning("Failed to fetch prices: %s", e)
            return None

    def _fetch_market_data(self) -> dict:
        """Fetch Binance market features (cached 30s)."""
        now = time.time()
        if self._market_data and (now - self._market_data_ts) < 30:
            return self._market_data
        try:
            self._market_data = fetch_all_market_features()
            self._market_data_ts = now
            log.debug("Market data refreshed: funding=%.6f oi_chg=%.4f ob_imb=%.3f",
                      self._market_data.get("funding_rate", 0),
                      self._market_data.get("oi_change", 0),
                      self._market_data.get("ob_imbalance", 0))
        except Exception as e:
            log.warning("Failed to fetch market data: %s", e)
        return self._market_data

    def _get_candle_map(self, limit: int = 500) -> dict:
        """Fetch Binance 1m candles, cached per cycle."""
        now = int(time.time())
        if self._candle_map and (now - self._candle_map_ts) < 60:
            return self._candle_map
        import urllib.request, json as j
        try:
            url = (f"https://api.binance.com/api/v3/klines?"
                   f"symbol=BTCUSDT&interval=1m&limit={limit}")
            req = urllib.request.Request(url, headers={"User-Agent": "bot/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                candles = j.loads(resp.read().decode())
            self._candle_map = {
                int(c[0]) // 1000: {"open": float(c[1]), "close": float(c[4])}
                for c in candles
            }
            self._candle_map_ts = now
            log.info("Candle map: %d candles loaded for settlement", len(self._candle_map))
        except Exception as e:
            log.warning("Candle fetch failed for settlement: %s", e)
        return self._candle_map

    def _ml_inference(
        self, prices_200m: list, market_price_up: float
    ) -> float | None:
        """Run ML inference if model available. Returns p(UP) or None."""
        if not self.ml_model or not self.ml_model.is_active:
            return None

        market_data = self._fetch_market_data()
        features = self.ml_model.build_features(
            prices_1m=numpy.array(prices_200m, dtype=numpy.float64),
            market_price=market_price_up,
            market_data=market_data,
        )
        if features is None:
            return None

        return self.ml_model.predict(features)

    def _auto_redeem_and_track(self):
        """跟踪 CLBO 余额."""
        if self.settings.is_dry_run:
            return
        if not (hasattr(self, "api") and self.api._client):
            return
        if not self.api._client:
            self.api.init_client()
        if not self.api._client:
            return
        # 读取CLOB余额 (结算结果已由 _sync_metrics_from_db 自动处理)
        try:
            ba = self.api._client.get_balance_allowance(asset_type="COLLATERAL")
            bal = float(getattr(ba, "balance", 0)) / 1e6
            if bal > 0:
                self.metrics.balance.set(bal)
                self.risk.state.current_balance = bal
                set_dashboard_balance(bal)
        except Exception:
            pass

    def _sync_metrics_from_db(self):
        """从数据库读取已结算交易, 同步到指标和风控. 同时检查 Polymarket 结算结果."""
        import json as _j
        import urllib.request as _ur
        
        real_balance = 0.0
        # 直接从 CLOB 读取真实余额 (更准确)
        try:
            if hasattr(self, "api"):
                if not self.api._client:
                    self.api.init_client()
                if self.api._client:
                    ba = self.api._client.get_balance_allowance(asset_type="COLLATERAL")
                    real_balance = float(getattr(ba, "balance", 0)) / 1e6
                    if real_balance > 0:
                        # 首次读取到余额 → 设为初始值
                        if self._initial_clob_balance <= 0:
                            self._initial_clob_balance = max(real_balance, self.settings.bankroll_usd)
                        if self._daily_start_balance <= 0:
                            self._daily_start_balance = real_balance
                        self.metrics.balance.set(real_balance)
                        self.risk.state.current_balance = real_balance
                        set_dashboard_balance(real_balance)
        except Exception:
            pass

        # 每轮检查 pending 交易的 Polymarket 结算结果
        try:
            import sqlite3
            conn = sqlite3.connect("data/trades.db")
            rows = conn.execute(
                "SELECT id, direction, details FROM trades WHERE status='pending' AND details LIKE '%slug%'"
            ).fetchall()
            conn.close()
            for r in rows:
                det = _j.loads(r[2])  # details JSON
                slug = det.get("slug", "")
                ml_id = det.get("ml_trade_id")
                direction = r[1]  # direction from trade row, NOT from details
                if not slug:
                    continue
                # 如果 ml_trade_id 缺失, 从特征库按 slug 反查
                if not ml_id and self.ml_model:
                    try:
                        conn_f = sqlite3.connect(self.ml_model.db_path)
                        row_f = conn_f.execute(
                            "SELECT id FROM trades WHERE market_slug=? LIMIT 1", (slug,)
                        ).fetchone()
                        conn_f.close()
                        if row_f:
                            ml_id = row_f[0]
                    except Exception:
                        pass
                if not ml_id:
                    continue
                url = f"https://gamma-api.polymarket.com/events?slug={slug}"
                try:
                    with _ur.urlopen(_ur.Request(url, headers={"User-Agent": "bot/1.0"}), timeout=8) as resp:
                        events = _j.loads(resp.read().decode())
                except Exception:
                    continue
                if not events:
                    continue
                markets = events[0].get("markets", [])
                if not markets:
                    continue
                # outcomePrices: '["0","1"]' 或 '["1","0"]', 对应 ["Up","Down"]
                raw_prices = markets[0].get("outcomePrices", "")
                if isinstance(raw_prices, str):
                    try:
                        prices_str = _j.loads(raw_prices)
                    except Exception:
                        continue
                else:
                    prices_str = raw_prices
                if not prices_str or not isinstance(prices_str, (list, tuple)) or len(prices_str) < 2:
                    continue
                try:
                    up_val = float(prices_str[0])
                    down_val = float(prices_str[1])
                except (ValueError, TypeError):
                    continue
                # 还没结算
                if up_val != 1.0 and down_val != 1.0:
                    continue
                btc_up = up_val == 1.0
                won = (direction == "BUY_UP" and btc_up) or (direction == "BUY_DOWN" and not btc_up)
                log.info("Polymarket resolved: %s BTC=%s %s → %s",
                         slug, "UP" if btc_up else "DOWN", direction, "WIN" if won else "LOSS")
                # 写 outcome 到 ML 特征库
                if self.ml_model:
                    try:
                        self.ml_model.record_outcome(ml_id, 1 if btc_up else 0)
                    except Exception:
                        pass
                # 更新 trades.db，回填 PnL
                conn2 = sqlite3.connect("data/trades.db")
                # 读取交易详情用于算 PnL
                trade_row = conn2.execute("SELECT market_price, quantity, direction FROM trades WHERE id=?", (r[0],)).fetchone()
                pnl = 0.0
                if trade_row:
                    entry_price = float(trade_row[0])
                    quantity = float(trade_row[1])
                    direction = trade_row[2] or ""
                    if won:
                        buy_price = entry_price if direction == "BUY_UP" else (1.0 - entry_price)
                        if buy_price > 0:
                            pnl_gross = quantity / buy_price - quantity
                        else:
                            pnl_gross = 0.0
                    else:
                        pnl_gross = -quantity
                    fee = round(quantity * 0.004, 2)
                    pnl = round(pnl_gross - fee, 2)
                conn2.execute(
                    "UPDATE trades SET status='settled', won=?, pnl=? WHERE id=?",
                    (1 if won else 0, pnl, r[0])
                )
                conn2.commit()
                conn2.close()
                self.metrics.update_trade_result(won=won, pnl=pnl)
                log.info("Trade #%d settled: %s (PnL: $%.2f)", r[0], "WIN" if won else "LOSS", pnl)
        except Exception as e:
            log.debug("Settle check error: %s", e)

        # ── 非交易窗口的结果回填 (self-learning) ──
        # 每分钟最多查一次, 且只查已关闭 ≥60s 的窗口
        if self.ml_model and int(time.time()) % 60 < 15:
            try:
                import sqlite3 as _sql
                conn = _sql.connect(self.ml_model.db_path)
                rows = conn.execute(
                    "SELECT id, market_slug FROM trades WHERE outcome IS NULL AND market_slug IS NOT NULL"
                ).fetchall()
                conn.close()
                for row in rows:
                    ml_id, slug = row
                    url = f"https://gamma-api.polymarket.com/events?slug={slug}"
                    try:
                        with _ur.urlopen(_ur.Request(url, headers={"User-Agent": "bot/1.0"}), timeout=8) as resp:
                            events = _j.loads(resp.read().decode())
                    except Exception:
                        continue
                    if not events:
                        continue
                    markets = events[0].get("markets", [])
                    if not markets:
                        continue
                    raw_prices = markets[0].get("outcomePrices", "")
                    if isinstance(raw_prices, str):
                        try:
                            prices_str = _j.loads(raw_prices)
                        except Exception:
                            continue
                    else:
                        prices_str = raw_prices
                    if not prices_str or not isinstance(prices_str, (list, tuple)) or len(prices_str) < 2:
                        continue
                    try:
                        up_val = float(prices_str[0])
                        down_val = float(prices_str[1])
                    except (ValueError, TypeError):
                        continue
                    if up_val != 1.0 and down_val != 1.0:
                        continue
                    btc_up = up_val == 1.0
                    self.ml_model.record_outcome(ml_id, 1 if btc_up else 0)
                    log.info("ML non-trade resolved: ml_id=%s slug=%s BTC=%s",
                             ml_id, slug[:30], "UP" if btc_up else "DOWN")
            except Exception as e:
                log.debug("ML non-trade settle error: %s", e)

        stats = self.journal.get_stats(days=30)
        daily_stats = self.journal.get_stats(days=1)

        # 实盘 PnL = CLOB 余额 - 初始本金 (DB 的 pnl 来自纸交易结算, 不准确)
        clob_pnl = round(real_balance - self._initial_clob_balance, 2) if self._initial_clob_balance > 0 else 0.0

        if stats["total"] > 0:
            total = stats["total"]
            wins = stats.get("wins", 0)
            losses = total - wins
        else:
            total = 0
            wins = 0
            losses = 0

        # PnL: 实盘用 CLOB 余额差, 纸交易用 DB 统计
        if self.settings.is_dry_run:
            total_pnl = stats.get("total_pnl", 0) if stats["total"] > 0 else 0.0
            today_pnl = daily_stats.get("total_pnl", 0) or 0.0
        else:
            total_pnl = clob_pnl
            today_pnl = round(real_balance - self._daily_start_balance, 2) if self._daily_start_balance > 0 else clob_pnl

        # 启动时从 DB 同步 trades counter (Prometheus Counter 重启后归零)
        if total > 0 and self._last_synced["total"] == 0:
            for _ in range(total):
                self.metrics.trades_total.inc()
            for _ in range(wins):
                self.metrics.trades_wins.inc()
            for _ in range(losses):
                self.metrics.trades_losses.inc()

        # ── 同步 Prometheus PnL 指标 & 风险状态 (无条件执行) ──
        if total_pnl != self._last_synced["pnl"]:
            self.metrics.pnl_total.set(total_pnl)
        self.metrics.daily_pnl.set(today_pnl)
        self._last_synced = {"total": total, "wins": wins, "pnl": total_pnl}

        self.risk.state.total_trades = total
        self.risk.state.total_wins = wins
        self.risk.state.total_losses = losses
        self.risk.state.total_pnl = total_pnl
        self.risk.state.daily_pnl = today_pnl

        # 同步 DB 真实值到 Prometheus Gauge (Counter 不能减少)
        self.metrics.trades_total_db.set(total)
        self.metrics.trades_wins_db.set(wins)
        self.metrics.trades_losses_db.set(losses)

        if total > 0:
            log.info("Metrics synced: %d trades, %.1f%% win, $%.2f PnL, balance=$%.2f",
                     total, wins / total * 100, total_pnl, self.risk.state.current_balance)

    def _settle_past_trades(self):
        """
        结算已关闭窗口的待处理交易 (仅纸交易模式).

        实盘 PnL 由 CLOB 余额体现, 结算结果由 Gamma API (Polymarket Chainlink 决议) 确定.
        纸交易用 Binance K 线近似结算, 但 Binance 和 Chainlink 数据源可能不一致.
        """
        if not self.settings.is_dry_run:
            return  # 实盘不跑纸交易结算, 防止 Binance/Chainlink 数据源冲突
        import json as j
        settled = 0
        trades = self.journal.get_recent_trades(limit=50)
        if not trades:
            log.info("Settle: no trades found")
            return
        pending_trades = [t for t in trades if t.get("status") == "pending"]
        log.info("Settle: checking %d/%d pending trades", len(pending_trades), len(trades))

        # 计算需要的最早K线时间
        now = int(time.time())
        earliest_ts = now
        for t in trades:
            if t.get("status") != "pending":
                continue
            try:
                d = j.loads(t.get("details", "{}"))
                ct = d.get("close_ts", 0)
                if ct and ct < earliest_ts:
                    earliest_ts = ct
            except:
                pass

        # 使用共享的K线缓存
        candles_map = self._get_candle_map(500)
        if not candles_map:
            return

        for t in trades:
            try:
                if t.get("status") != "pending":
                    continue
            except Exception as e:
                log.warning("Settle skip bad row: %s", e)
                continue

            # 从交易记录中提取窗口时间
            # 优先从 details JSON 中读取 close_ts, 再尝试解析 slug
            details = {}
            try:
                import json as _j
                details = _j.loads(t.get("details", "{}"))
            except Exception:
                pass

            window_end = details.get("close_ts", 0)
            # 没有窗口时间信息, 跳过旧记录
            if not window_end:
                # 从 slug 提取: "btc-updown-15m-{timestamp}"
                slug = t.get("slug", "")
                if not slug:
                    continue
                try:
                    ts_str = slug.split("-")[-1]
                    window_start = int(ts_str)
                    window_end = window_start + 900
                except (ValueError, IndexError):
                    continue

            # 只结算已关闭的窗口
            now = int(time.time())
            if now < window_end + 60:  # 给 60 秒缓冲
                continue
            window_start = window_end - self.settings.window_seconds

            # 获取窗口起始和结束的 BTC 价格 (用缓存的K线, 允许±2s误差)
            def _find_candle(ts):
                for offset in [0, 1, -1, 2, -2, 3, -3]:
                    c = candles_map.get(ts + offset)
                    if c:
                        return c
                return None
            close_candle = _find_candle(window_end - 60) or _find_candle(window_end)
            open_candle = _find_candle(window_start)
            if not close_candle or not open_candle:
                log.info("Settle #%d: no candle data for ts=%d,%d", t.get("id","?"), window_start, window_end)
                continue
            close_price = close_candle["close"]
            open_price = open_candle["open"]

            # 判断涨跌
            btc_up = close_price > open_price
            direction = t.get("direction", "")
            won = (direction == "BUY_UP" and btc_up) or (direction == "BUY_DOWN" and not btc_up)
            entry_price = float(t.get("market_price", 0.5))
            quantity = float(t.get("quantity", 1.0))
            # 正确 PnL: 用实际买入价算杠杆收益
            if won:
                buy_price = entry_price if direction == "BUY_UP" else (1.0 - entry_price)
                if buy_price > 0:
                    pnl_gross = quantity / buy_price - quantity
                else:
                    pnl_gross = 0.0
            else:
                pnl_gross = -quantity
            # 手续费: Polymarket 市价单约 0.4%
            fee = round(quantity * 0.004, 2)
            pnl = round(pnl_gross - fee, 2)

            self.journal.record_result(t["id"], entry_price, pnl, won)
            self.risk.record_result(pnl, won)
            self.metrics.update_trade_result(won=won, pnl=pnl)
            settled += 1
            log.info("Settled trade #%d: %s BTC %s → %s (P&L: $%.2f)",
                     t["id"], "UP" if btc_up else "DOWN",
                     "WIN" if won else "LOSS", direction, pnl)

        if settled > 0:
            log.info("Settled %d trades, balance=%.2f, total_pnl=%.2f",
                     settled, self.risk.state.current_balance,
                     self.risk.state.total_pnl)

    def _send_daily_report(self):
        """Send daily performance report via Telegram (uses 1-day stats)."""
        stats = self.journal.get_stats(days=1)
        if stats["total"] > 0:
            log.info("Daily report: %d trades | %.0f%% win | PnL $%.2f",
                     stats["total"], stats["win_rate"] * 100, stats["total_pnl"])
        else:
            log.info("Daily report: no trades today")

    def backtest(self, days: int):
        """Run backtest on historical data."""
        log.info("Starting backtest for %d days", days)
        # TODO: Implement historical data replay
        log.info("Backtest complete")


def main():
    parser = argparse.ArgumentParser(description="BTC 15-min Polymarket Trading Bot")
    parser.add_argument("--live", action="store_true", help="Enable live trading")
    parser.add_argument("--once", action="store_true", help="Run one cycle only")
    parser.add_argument("--backtest", type=int, default=0, help="Backtest N days")
    parser.add_argument("--paper", action="store_true", default=True, help="Paper trading (default)")
    args = parser.parse_args()

    # Load settings
    os.environ.setdefault("BOT_PAPER", "true")
    if args.live:
        os.environ["BOT_PAPER"] = "false"
        os.environ["BOT_LIVE"] = "true"

    settings = load_settings()

    if not os.path.exists("data"):
        os.makedirs("data")

    bot = Bot(settings)

    if args.backtest > 0:
        bot.backtest(args.backtest)
    else:
        bot.run()


if __name__ == "__main__":
    main()
