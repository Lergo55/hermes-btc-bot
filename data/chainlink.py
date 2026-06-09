
"""
data/chainlink.py — Chainlink RTDS price feed via WebSocket.

Provides real-time BTC/USD price through Polymarket's Chainlink feed.
Falls back to Binance REST on failure.
Uses `websockets` (already installed via polymarket-client deps).
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Optional, Callable
from threading import Thread, Lock

log = logging.getLogger("btc-bot")


@dataclass
class PriceTick:
    price: float
    timestamp: float
    source: str  # "chainlink" or "binance"
    age_ms: int = 0


class ChainlinkFeed:
    """WebSocket client for Chainlink RTDS price feed.

    Connects to wss://ws-live-data.polymarket.com and subscribes
    to the BTC/USD feed. Updates in real-time.
    """

    def __init__(self, ws_url: str = "wss://ws-live-data.polymarket.com",
                 symbol: str = "btc/usd",
                 on_tick: Optional[Callable] = None):
        self.ws_url = ws_url
        self.symbol = symbol
        self.on_tick = on_tick
        self._latest: Optional[PriceTick] = None
        self._lock = Lock()
        self._running = False
        self._thread: Optional[Thread] = None

    def get_latest(self) -> Optional[PriceTick]:
        with self._lock:
            return self._latest

    @property
    def is_alive(self) -> bool:
        return self._latest is not None and (time.time() - self._latest.timestamp) < 30

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._running = True
        self._thread = Thread(target=self._run, daemon=True, name="chainlink-ws")
        self._thread.start()
        log.info("Chainlink feed started: %s", self.ws_url)

    def stop(self):
        self._running = False

    def _run(self):
        import websockets.sync.client as ws_client
        while self._running:
            try:
                with ws_client.connect(self.ws_url, close_timeout=5) as ws:
                    # Subscribe to BTC/USD price
                    sub = json.dumps({
                        "type": "subscribe",
                        "channel": "live_activity:chainlink_price",
                        "symbols": [self.symbol],
                    })
                    ws.send(sub)
                    while self._running:
                        msg = ws.recv(timeout=30)
                        if not msg:
                            continue
                        data = json.loads(msg)
                        px = float(data.get("p", 0) or data.get("price", 0))
                        if px > 0:
                            tick = PriceTick(price=px, timestamp=time.time(), source="chainlink")
                            with self._lock:
                                self._latest = tick
                            if self.on_tick:
                                self.on_tick(tick)
            except Exception as e:
                log.debug("Chainlink WS error (will retry): %s", e)
                time.sleep(5)


def fetch_binance_price(symbol: str = "BTCUSDT") -> Optional[PriceTick]:
    """Fallback: fetch BTC price from Binance REST API."""
    import urllib.request
    try:
        url = f"https://api.binance.com/api/v3/ticker/price?symbol={symbol}"
        req = urllib.request.Request(url, headers={"User-Agent": "hermes-bot/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            return PriceTick(price=float(data["price"]), timestamp=time.time(), source="binance")
    except Exception as e:
        log.warning("Binance price fetch failed: %s", e)
        return None

