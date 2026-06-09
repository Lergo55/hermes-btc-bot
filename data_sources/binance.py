"""
data_sources/binance.py — Binance spot + futures data for ML features.

Public REST endpoints (no auth needed):
  - Spot klines, depth, trades
  - Futures funding rate, open interest, liquidations (forceOrders)

Provides:
  - fetch_funding_rate() → float
  - fetch_open_interest() → float
  - fetch_orderbook_snapshot() → (best_bid, best_ask, ob_imbalance)
  - fetch_recent_trades() → (cvd_norm, tick_vel_60s, tick_vel_30s)
  - liquidation_stream() — background thread, updates shared state
  - get_latest_liq_features() → (liq_imbalance, liq_total_norm)
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.request
from typing import Optional

log = logging.getLogger("btc-bot")

# ── shared state for WebSocket-based features ──
_liq_lock = threading.Lock()
_liq_long: float = 0.0
_liq_short: float = 0.0
_liq_total: float = 0.0
_liq_ts: float = 0.0
_ws_thread: Optional[threading.Thread] = None
_ws_running = False

BINANCE_FUTURES_REST = "https://fapi.binance.com"
BINANCE_SPOT_REST = "https://api.binance.com"

HEADERS = {"User-Agent": "btc-bot/2.0"}


def _get(url: str, timeout: int = 10) -> Optional[dict]:
    """Simple HTTP GET returning parsed JSON or None."""
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:
        log.debug("Binance REST %s failed: %s", url[:60], e)
        return None


# ── Funding Rate ─────────────────────────────────────────────────

def fetch_funding_rate(symbol: str = "BTCUSDT") -> float:
    """Latest funding rate from Binance Futures. Returns 0.0 on failure."""
    data = _get(f"{BINANCE_FUTURES_REST}/fapi/v1/fundingRate?symbol={symbol}&limit=1")
    if data and isinstance(data, list) and len(data) > 0:
        try:
            return float(data[0]["fundingRate"])
        except (KeyError, ValueError):
            pass
    return 0.0


# ── Open Interest ────────────────────────────────────────────────

def fetch_open_interest(symbol: str = "BTCUSDT") -> float:
    """Latest open interest in USD from Binance Futures. Returns 0.0 on failure."""
    data = _get(f"{BINANCE_FUTURES_REST}/fapi/v1/openInterest?symbol={symbol}")
    if data:
        try:
            return float(data["openInterest"])
        except (KeyError, ValueError):
            pass
    return 0.0


# ── OI Change (needs previous value) ─────────────────────────────

_prev_oi: float = 0.0


def fetch_oi_change(symbol: str = "BTCUSDT") -> float:
    """OI change rate relative to last fetch. Returns 0.0 on first call."""
    global _prev_oi
    current = fetch_open_interest(symbol)
    if _prev_oi <= 0:
        _prev_oi = current
        return 0.0
    change = (current - _prev_oi) / _prev_oi
    _prev_oi = current
    return change


# ── Order Book Snapshot ──────────────────────────────────────────

def fetch_orderbook_snapshot(
    symbol: str = "BTCUSDT", limit: int = 20
) -> dict:
    """
    Fetch spot orderbook depth.
    Returns {"best_bid": float, "best_ask": float, "ob_imbalance": float}.
    """
    result = {"best_bid": 0.0, "best_ask": 0.0, "ob_imbalance": 0.0}
    data = _get(f"{BINANCE_SPOT_REST}/api/v3/depth?symbol={symbol}&limit={limit}")
    if not data:
        return result

    try:
        bids = data.get("bids", [])
        asks = data.get("asks", [])
        if not bids or not asks:
            return result

        best_bid = float(bids[0][0])
        best_ask = float(asks[0][0])

        # OB imbalance: sum bid depth / (sum bid + sum ask depth)
        bid_vol = sum(float(b[1]) for b in bids[:limit])
        ask_vol = sum(float(a[1]) for a in asks[:limit])
        total = bid_vol + ask_vol
        imbalance = (bid_vol - ask_vol) / total if total > 0 else 0.0

        result["best_bid"] = best_bid
        result["best_ask"] = best_ask
        result["ob_imbalance"] = imbalance
    except (IndexError, ValueError, KeyError) as e:
        log.debug("Orderbook parse error: %s", e)

    return result


# ── CVD (Cumulative Volume Delta) from recent trades ─────────────

def fetch_recent_trades(symbol: str = "BTCUSDT", limit: int = 100) -> dict:
    """
    Fetch recent trades from Binance spot and compute:
    - cvd_delta_norm: normalized CVD (buy - sell vol) / total vol
    - tick_vel_60s: trades in last 60s
    - tick_vel_30s: trades in last 30s
    """
    result = {"cvd_delta_norm": 0.0, "tick_vel_60s": 0.0, "tick_vel_30s": 0.0}
    data = _get(f"{BINANCE_SPOT_REST}/api/v3/aggTrades?symbol={symbol}&limit={limit}")
    if not data or not isinstance(data, list):
        return result

    try:
        now_ms = int(time.time() * 1000)
        buy_vol = 0.0
        sell_vol = 0.0
        count_30s = 0
        count_60s = 0

        for trade in data:
            ts = trade.get("T", 0)
            price = float(trade.get("p", 0))
            qty = float(trade.get("q", 0))
            is_buyer_maker = trade.get("m", False)

            vol = price * qty
            if is_buyer_maker:
                sell_vol += vol
            else:
                buy_vol += vol

            age_ms = now_ms - ts
            if age_ms <= 30_000:
                count_30s += 1
                count_60s += 1
            elif age_ms <= 60_000:
                count_60s += 1

        total_vol = buy_vol + sell_vol
        if total_vol > 0:
            result["cvd_delta_norm"] = (buy_vol - sell_vol) / total_vol

        result["tick_vel_60s"] = float(count_60s) / 60.0
        result["tick_vel_30s"] = float(count_30s) / 30.0

    except Exception as e:
        log.debug("Trades parse error: %s", e)

    return result


# ── Liquidation WebSocket (background thread) ────────────────────

def get_latest_liq_features() -> dict:
    """Return latest liquidation features from background WebSocket."""
    with _liq_lock:
        return {
            "liq_imbalance": _liq_long - _liq_short,
            "liq_total_norm": _liq_total,
        }


def _run_liquidation_ws():
    """Background thread: connect to Binance forceOrders WebSocket."""
    global _liq_long, _liq_short, _liq_total, _liq_ts, _ws_running

    import socket as _socket
    import ssl as _ssl

    url_host = "fstream.binance.com"
    url_path = "/ws/btcusdt@forceOrder"

    while _ws_running:
        try:
            sock = _socket.create_connection((url_host, 443), timeout=15)
            ctx = _ssl.create_default_context()
            ssock = ctx.wrap_socket(sock, server_hostname=url_host)
            ssock.settimeout(30)  # 30s socket timeout, prevent infinite block

            req = (
                f"GET {url_path} HTTP/1.1\r\n"
                f"Host: {url_host}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            )
            ssock.sendall(req.encode())
            ssock.recv(4096)  # read handshake

            log.info("Liquidation WS connected: %s%s", url_host, url_path)

            buf = b""
            last_ping = time.time()
            while _ws_running:
                try:
                    chunk = ssock.recv(8192)
                except _socket.timeout:
                    # 空闲超时 → 发 ping 保活, 否则服务器会断开
                    elapsed = time.time() - last_ping
                    if elapsed > 25:
                        ping_frame = bytes([0x89, 0x00])  # ping with no payload
                        try:
                            ssock.sendall(ping_frame)
                            last_ping = time.time()
                        except Exception:
                            break
                    continue
                if not chunk:
                    break
                buf += chunk
                while len(buf) >= 2:
                    # Parse WebSocket frame (simplified: assumes text payload < 125 bytes)
                    opcode = buf[0] & 0x0F
                    if opcode == 0x8:  # close
                        buf = b""
                        break
                    if opcode == 0x9:  # ping → pong
                        pong = bytes([buf[0] | 0x80, buf[1]]) + buf[2:4]
                        ssock.sendall(pong)
                        buf = buf[2:]
                        continue

                    mask = buf[1] & 0x80
                    plen = buf[1] & 0x7F
                    hdr_len = 2
                    if plen == 126:
                        if len(buf) < 4:
                            break
                        plen = int.from_bytes(buf[2:4], "big")
                        hdr_len = 4
                    elif plen == 127:
                        if len(buf) < 10:
                            break
                        plen = int.from_bytes(buf[2:10], "big")
                        hdr_len = 10

                    if mask:
                        hdr_len += 4
                    if len(buf) < hdr_len + plen:
                        break

                    payload = buf[hdr_len : hdr_len + plen]
                    if mask:
                        mkey = buf[hdr_len - 4 : hdr_len]
                        payload = bytes(p ^ mkey[i % 4] for i, p in enumerate(payload))

                    buf = buf[hdr_len + plen :]

                    try:
                        data = json.loads(payload.decode())
                        o = data.get("o", {})
                        side = str(o.get("S", "")).upper()
                        qty = float(o.get("q", 0))
                        now = time.time()

                        with _liq_lock:
                            _liq_ts = now
                            if side == "BUY":
                                _liq_long += qty
                            elif side == "SELL":
                                _liq_short += qty
                            _liq_total += qty
                            # Decay old values (1h half-life)
                            decay = 0.9998
                            _liq_long *= decay
                            _liq_short *= decay
                            _liq_total *= decay

                    except Exception:
                        pass

            ssock.close()
        except Exception as e:
            log.debug("Liquidation WS error (will retry): %s", e)

        if _ws_running:
            time.sleep(5)


def start_liquidation_stream():
    """Start background WebSocket thread for liquidation data."""
    global _ws_thread, _ws_running
    if _ws_thread and _ws_thread.is_alive():
        return
    _ws_running = True
    _ws_thread = threading.Thread(target=_run_liquidation_ws, daemon=True, name="liq-ws")
    _ws_thread.start()
    log.info("Liquidation WebSocket thread started")


def stop_liquidation_stream():
    """Stop the liquidation WebSocket thread."""
    global _ws_running
    _ws_running = False


# ── Combined fetch for all Binance features ──────────────────────

def fetch_all_market_features() -> dict:
    """
    One-shot fetch of all available Binance market features.
    Use this at decision time to populate the feature vector.
    """
    # Funding + OI (Futures REST, fast)
    funding = fetch_funding_rate()
    oi_change = fetch_oi_change()

    # Orderbook snapshot (Spot REST, fast)
    ob = fetch_orderbook_snapshot()

    # Trades → CVD + tick velocity (Spot REST, fast)
    trades = fetch_recent_trades()

    # Liquidation (background WebSocket, already accumulated)
    liq = get_latest_liq_features()

    # Spot momentum from klines
    momentum = _fetch_spot_momentum()

    return {
        "funding_rate": funding,
        "oi_change": oi_change,
        "ob_imbalance": ob["ob_imbalance"],
        "poly_ob_imbalance": ob["ob_imbalance"],  # use spot OB as proxy for Polymarket OB
        "cvd_delta_norm": trades["cvd_delta_norm"],
        "tick_vel_60s": trades["tick_vel_60s"],
        "tick_vel_30s": trades["tick_vel_30s"],
        "liq_imbalance": liq["liq_imbalance"],
        "liq_total_norm": liq["liq_total_norm"],
        "spot_momentum": momentum,
    }


def _fetch_spot_momentum(symbol: str = "BTCUSDT") -> float:
    """5-min spot momentum (ret5)."""
    data = _get(
        f"{BINANCE_SPOT_REST}/api/v3/klines?symbol={symbol}&interval=1m&limit=6"
    )
    if not data or len(data) < 6:
        return 0.0
    try:
        close_current = float(data[-1][4])
        close_5m_ago = float(data[0][4])
        return (close_current - close_5m_ago) / close_5m_ago if close_5m_ago > 0 else 0.0
    except (IndexError, ValueError):
        return 0.0
