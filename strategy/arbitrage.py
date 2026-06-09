"""
strategy/arbitrage.py — 套利策略: UP + DOWN < $1.00 时买入双边, 稳赚差价.

独立于 Markov/ML 策略, 在 _cycle() 入口处运行.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger("btc-bot")


@dataclass
class ArbOpportunity:
    """套利机会."""
    token_id_up: str
    token_id_down: str
    ask_up: float       # UP token 最佳卖价
    ask_down: float     # DOWN token 最佳卖价
    total_cost: float   # ask_up + ask_down
    profit_pct: float   # (1.0 - total_cost) / total_cost
    bid_vol_up: float   # UP 卖一量
    bid_vol_down: float # DOWN 卖一量


def check_arbitrage(api, slug: str = None, min_profit_pct: float = 0.01,
                    min_size: float = 2.0, max_size: float = 10.0) -> Optional[ArbOpportunity]:
    """
    检查当前市场是否有套利机会.

    Returns:
        ArbOpportunity 如果有利可图, 否则 None.
    """
    # 找当前 BTC 市场
    now = int(time.time())
    for window_sec in [900, 300]:  # 15分钟优先, 其次5分钟
        close_ts = ((now // window_sec) + 1) * window_sec
        for direction in ["up", "down"]:
            market = api.find_current_market("btc", direction, window_sec, close_ts=close_ts)
            if market and market.token_id_yes and market.token_id_no:
                break
        if market and market.token_id_yes and market.token_id_no:
            break
    
    if not market or not market.token_id_yes or not market.token_id_no:
        return None

    token_up = market.token_id_yes
    token_down = market.token_id_no

    # 读取订单簿
    try:
        ob_up = api._get(f"{api.clob_url}/book", {"token_id": token_up})
        ob_down = api._get(f"{api.clob_url}/book", {"token_id": token_down})
    except Exception as e:
        log.debug("Arb: orderbook fetch failed: %s", e)
        return None

    if not ob_up or not ob_down:
        return None

    asks_up = ob_up.get("asks", [])
    asks_down = ob_down.get("asks", [])

    if not asks_up or not asks_down:
        return None

    # 最佳卖价 (买一价 = 我们买入的价格)
    ask_up = float(asks_up[0]["price"])
    ask_down = float(asks_down[0]["price"])
    vol_up = float(asks_up[0]["size"])
    vol_down = float(asks_down[0]["size"])

    total = ask_up + ask_down

    # 套利条件: 双边买入价之和 < 1.0
    if total >= 1.0:
        return None

    profit_pct = (1.0 - total) / total

    # 扣除手续费后利润
    fee = 0.004  # 0.4% taker fee per side
    net_profit_pct = profit_pct - 2 * fee  # 双边手续费

    if net_profit_pct < min_profit_pct:
        return None

    # 检查流动性: 两边至少够 min_size
    if vol_up < min_size or vol_down < min_size:
        return None

    return ArbOpportunity(
        token_id_up=token_up,
        token_id_down=token_down,
        ask_up=ask_up,
        ask_down=ask_down,
        total_cost=total,
        profit_pct=net_profit_pct,
        bid_vol_up=vol_up,
        bid_vol_down=vol_down,
    )


def execute_arbitrage(api, arb: ArbOpportunity,
                       amount: float = 5.0) -> tuple[bool, str]:
    """
    执行套利: 同时买入 UP 和 DOWN token.

    Args:
        amount: 每边买入金额 (总投入 ≈ 2*amount)

    Returns:
        (success, detail)
    """
    results = []

    # 买入 UP
    r_up = api.place_market_order(arb.token_id_up, "BUY", min(amount, arb.bid_vol_up))
    results.append(("UP", r_up))

    if r_up.success:
        # 买入 DOWN
        r_down = api.place_market_order(arb.token_id_down, "BUY", min(amount, arb.bid_vol_down))
        results.append(("DOWN", r_down))
    else:
        return False, f"UP买入失败: {r_up.reason}"

    if r_down.success:
        total = amount * 2
        profit = total * arb.profit_pct
        detail = (f"UP=${arb.ask_up:.3f} DOWN=${arb.ask_down:.3f} "
                  f"成本=${arb.total_cost:.3f} 利润≈${profit:.2f} ({arb.profit_pct:.1%})")
        log.info("ARB SUCCESS: %s", detail)
        return True, detail
    else:
        # DOWN 失败, UP 已成交 — 需要尽快平掉 UP 仓位
        log.warning("ARB PARTIAL: UP filled, DOWN failed: %s", r_down.reason)
        return False, f"DOWN买入失败(UP已成交!): {r_down.reason}"
