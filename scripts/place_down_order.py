#!/usr/bin/env python3
"""Place a real DOWN order on BTC 5-min market - 11:10-11:15 BJT."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Read .env
with open(".env") as f:
    for line in f:
        if line.startswith("BOT_PRIVATE_KEY="):
            pk = line.split("=", 1)[1].strip().strip("'").strip('"')
        if line.startswith("BOT_PROXY_WALLET="):
            proxy = line.split("=", 1)[1].strip().strip("'").strip('"')

from polymarket import SecureClient, PRODUCTION

client = SecureClient.create(environment=PRODUCTION, private_key=pk, wallet=proxy)

# Balance
ba = client.get_balance_allowance(asset_type="COLLATERAL")
print(f"可用余额: ${ba.balance/1e6:.2f} PUSD")

# DOWN token ID
TOKEN_ID_DOWN = "95326763003051962999114705683660376367898893602377431323373471680405303950502"

# Create limit order
signed = client.create_limit_order(
    token_id=TOKEN_ID_DOWN,
    price=0.46,
    size=5,   # 最少 5 个, 花费 5×0.46=$2.30
    side="BUY",
    post_only=False,
)
print(f"订单已签名: {str(signed.signature)[:40]}...")

# Try posting via place_limit_order
try:
    resp = client.place_limit_order(
        token_id=TOKEN_ID_DOWN,
        price=0.46,
        size=5,
        side="BUY",
        post_only=False,
    )
    print(f"✅ 订单已提交!")
    print(f"   响应: {json.dumps(json.loads(str(resp)), indent=2)[:200] if hasattr(resp, '__str__') else str(resp)[:200]}")
except Exception as e:
    print(f"❌ 下单失败: {e}")
    import traceback
    traceback.print_exc()

# Check remaining balance after order
ba2 = client.get_balance_allowance(asset_type="COLLATERAL")
print(f"\n下单后余额: ${ba2.balance/1e6:.2f} PUSD")
