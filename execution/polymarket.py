"""
execution/polymarket.py — Polymarket CLOB v2 执行层.

读行情: Gamma REST API (同步)
下单: 官方 polymarket-client py-sdk (异步)

支持: 纸交易 (DRY_RUN) / 实盘 (LIVE)
"""
from __future__ import annotations

import json
import time
import urllib.request
import urllib.parse
from dataclasses import dataclass
from typing import Optional, Any

from config import AppSettings


@dataclass
class MarketInfo:
    condition_id: str
    token_id_yes: str
    token_id_no: str
    slug: str
    question: str
    outcomes: list[str]
    outcome_prices: list[float]
    tick_size: float = 0.01
    neg_risk: bool = False
    close_time: int = 0
    volume: float = 0.0


@dataclass
class OrderResult:
    success: bool
    order_id: str = ""
    status: str = ""
    price: float = 0.0
    size: float = 0.0
    reason: str = ""


class PolymarketAPI:
    """Polymarket CLOB v2 接口 (REST 行情 + py-sdk 下单)."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.gamma = settings.gamma_api_url
        self.clob_url = settings.clob_api_url
        self._client: Any = None  # SecureClient (async)
        self._loop: asyncio.AbstractEventLoop | None = None

    # ── 同步 REST (行情读取) ──────────────────────────────────

    def _get(self, url: str, params: dict = None) -> Any:
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": "bot/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read().decode())
        except Exception as e:
            return {"error": str(e)}

    def find_market_by_slug(self, slug: str) -> Optional[MarketInfo]:
        """通过 slug 查找市场 (Gamma API)."""
        data = self._get(f"{self.gamma}/markets", {"slug": slug})
        if not data or not isinstance(data, list) or len(data) == 0:
            return None
        m = data[0]
        outcomes = json.loads(m.get("outcomes", "[]")) if isinstance(m.get("outcomes"), str) else []
        prices = json.loads(m.get("outcomePrices", "[0.5,0.5]")) if isinstance(m.get("outcomePrices"), str) else m.get("outcomePrices", [0.5, 0.5])
        token_ids = json.loads(m.get("clobTokenIds", "[]")) if isinstance(m.get("clobTokenIds"), str) else m.get("clobTokenIds", [])
        prices_f = [float(p) for p in (prices or [0.5, 0.5])]
        return MarketInfo(
            condition_id=m.get("conditionId", ""),
            token_id_yes=str(token_ids[0]) if token_ids else "",
            token_id_no=str(token_ids[1]) if len(token_ids) > 1 else "",
            slug=m.get("slug", slug),
            question=m.get("question", ""),
            outcomes=outcomes or ["Yes", "No"],
            outcome_prices=prices_f,
            tick_size=float(m.get("tickSize", "0.01") or 0.01),
            neg_risk=bool(m.get("negRisk", False)),
            close_time=int(m.get("closeTime", 0) or 0),
            volume=float(m.get("volume", 0) or 0),
        )

    def find_current_market(self, asset: str = "btc", direction: str = "up",
                             window_seconds: int = 900,
                             close_ts: Optional[int] = None) -> Optional[MarketInfo]:
        """查找指定收盘时间的 BTC 市场 (slug: btc-updown-15m-{close_ts})."""
        if close_ts is None:
            close_ts = ((int(time.time()) // window_seconds) + 1) * window_seconds
        slug = f"btc-updown-15m-{close_ts}" if window_seconds == 900 else f"btc-updown-5m-{close_ts}"
        return self.find_market_by_slug(slug)

    def get_orderbook(self, token_id: str) -> dict:
        return self._get(f"{self.clob_url}/book", {"token_id": token_id})

    def get_midpoint(self, token_id: str) -> float:
        data = self._get(f"{self.clob_url}/midpoint", {"token_id": token_id})
        return float(data.get("mid", 0.5))

    def get_price(self, token_id: str, side: str = "buy") -> float:
        data = self._get(f"{self.clob_url}/price", {"token_id": token_id, "side": side})
        return float(data.get("price", 0.5))

    def get_spread(self, token_id: str) -> float:
        data = self._get(f"{self.clob_url}/spread", {"token_id": token_id})
        return float(data.get("spread", 0.01))

    # ── py-sdk 认证 ──────────────────────────────────────────

    def _init_client(self) -> Any:
        """初始化 SecureClient (同步)."""
        if self._client:
            return self._client
        if not self.settings.private_key:
            return None

        try:
            from polymarket import SecureClient, PRODUCTION
            wallet_addr = self.settings.proxy_wallet or None
            self._client = SecureClient.create(
                environment=PRODUCTION,
                private_key=self.settings.private_key,
                wallet=wallet_addr,
            )
            # 确保 API key 凭证已设置 (交易认证需要)
            try:
                keys = self._client.fetch_api_keys()
                if not keys:
                    pass  # 无需额外操作, create()已自动派生
            except Exception:
                pass
            return self._client
        except Exception as e:
            return None

    def init_client(self) -> bool:
        """同步初始化认证客户端."""
        if self._client:
            return True
        try:
            self._client = self._init_client()
            return self._client is not None
        except Exception:
            return False

    # ── 下单 ──────────────────────────────────────────────────

    def place_market_order(self, token_id: str, side: str, amount_usd: float,
                          max_spend_pct: float = 1.03) -> OrderResult:
        """市价单 (FAK). 立即成交, 不挂单."""
        if self.settings.is_dry_run:
            return OrderResult(
                success=True, order_id="dry-run", status="simulated",
                price=0, size=amount_usd, reason="纸交易: 模拟市价单",
            )
        if not self._client and not self.init_client():
            return OrderResult(success=False, reason="客户端未初始化")
        try:
            result = self._client.place_market_order(
                token_id=token_id,
                side=side.upper(),
                amount=amount_usd,
                shares=None,
                max_spend=round(amount_usd * max_spend_pct, 2),
                order_type="FAK",
            )
            order_id = getattr(result, "order_id", "") or getattr(result, "signature", "") or str(result)
            return OrderResult(success=True, order_id=order_id, price=0, size=amount_usd)
        except Exception as e:
            return OrderResult(success=False, reason=f"市价单失败: {e}")

    def place_order(self, token_id: str, side: str, price: float,
                    size: float, tick_size: float = 0.01) -> OrderResult:
        """同步下单接口.

        纸交易模式: 返回模拟结果
        实盘模式: 通过 py-sdk 提交限价单
        """
        if self.settings.is_dry_run:
            return OrderResult(
                success=True, order_id="dry-run", status="simulated",
                price=round(price, 2), size=size, reason="纸交易: 模拟订单",
            )

        if not self._client and not self.init_client():
            return OrderResult(success=False, reason="无法初始化认证客户端")

        # 按 tick size 对齐价格
        price_rounded = round(price / tick_size) * tick_size
        price_rounded = round(price_rounded, 2)

        try:
            signed = self._client.create_limit_order(
                token_id=token_id,
                price=price_rounded,  # 对齐 tick size
                size=size,
                side="BUY" if side.upper() == "BUY" else "SELL",
                post_only=False,
            )
            return OrderResult(
                success=True,
                order_id=getattr(signed, "signature", "") or "signed",
                status="placed",
                price=price_rounded,
                size=size,
            )
        except Exception as e:
            return OrderResult(success=False, reason=f"下单失败: {e}")
