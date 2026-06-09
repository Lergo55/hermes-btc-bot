#!/usr/bin/env python3
"""
scripts/check_wallet.py — Polymarket 钱包诊断工具.

排查核心问题: CLOB 交易时查不到余额.

检查项目:
  1. 私钥是否有效
  2. 代理钱包地址是否正确
  3. 签名类型是否匹配 (0=EOA, 1=Proxy)
  4. CLOB 认证是否通过
  5. CLOB 余额是否正确
  6. 链上 USDC.e 余额 (非 native USDC!)
  7. CTF Exchange 授权 (Allowance)
  8. MATIC gas 费是否充足

用法:
  python3 scripts/check_wallet.py              # 检查 .env 配置
  python3 scripts/check_wallet.py --env .env   # 指定配置文件

注意事项:
  - Polymarket 使用 USDC.e (Bridged), 不是原生 USDC!
  - 余额在 Proxy 钱包里, 不是 EOA 地址!
  - 需要先 approve CTF Exchange 合约!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── 常量 ──────────────────────────────────────────────────────
POLYGON_CHAIN_ID = 137
USDC_E = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"       # ✅ Polymarket 使用的
USDC_NATIVE = "0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359"   # ❌ 这个不行
CTF_EXCHANGE = "0xE111180000d2663C0091e4f400237545B87B996B"
NEG_RISK_EXCHANGE = "0xe2222d279d744050d28e00520010520000310F59"
POLYGON_RPCS = [
    "https://polygon-bor-rpc.publicnode.com",
    "https://polygon.drpc.org",
    "https://polygon.gateway.tenderly.co",
]

PASS = "✅"
FAIL = "❌"
WARN = "⚠️ "
INFO = "ℹ️ "


def print_header(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_step(icon: str, msg: str, detail: str = ""):
    print(f"  {icon} {msg}")
    if detail:
        print(f"     {detail}")


# ── 1. 读取配置 ─────────────────────────────────────────────


def load_env(env_path: str = "") -> dict:
    """从 .env 加载配置 (不用 dotenv 库)."""
    # 先读环境变量
    config = {
        "private_key": os.environ.get("BOT_PRIVATE_KEY", "").strip(),
        "proxy_wallet": os.environ.get("BOT_PROXY_WALLET", "").strip(),
        "signature_type": int(os.environ.get("BOT_SIGNATURE_TYPE", "1")),
        "paper": os.environ.get("BOT_PAPER", "true").lower() == "true",
        "live": os.environ.get("BOT_LIVE", "false").lower() == "true",
    }
    # 再读 .env 文件
    env_file = env_path or os.environ.get("BOT_ENV", ".env")
    if os.path.exists(env_file):
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip().upper()
                v = v.strip().strip("\"'")
                if k == "BOT_PRIVATE_KEY":
                    if not config["private_key"]:
                        config["private_key"] = v
                elif k == "BOT_PROXY_WALLET":
                    if not config["proxy_wallet"]:
                        config["proxy_wallet"] = v
                elif k == "BOT_SIGNATURE_TYPE":
                    config["signature_type"] = int(v)
                elif k == "BOT_PAPER":
                    config["paper"] = v.lower() == "true"
                elif k == "BOT_LIVE":
                    config["live"] = v.lower() == "true"
    return config


# ── 2. 私钥验证 ─────────────────────────────────────────────


def check_private_key(pk: str) -> tuple[bool, str]:
    """验证私钥并返回 EOA 地址."""
    if not pk:
        return False, "私钥为空"
    pk = pk.strip()
    if pk.startswith("0x"):
        pk = pk[2:]
    if len(pk) != 64:
        return False, f"私钥长度错误 ({len(pk)}), 应为 64 位十六进制"
    try:
        int(pk, 16)
    except ValueError:
        return False, "私钥不是有效的十六进制"
    try:
        from eth_account import Account
    except ImportError:
        return False, "缺少 eth_account 库: pip install eth-account"
    try:
        acct = Account.from_key(pk)
        return True, acct.address
    except Exception as e:
        return False, f"无法派生地址: {e}"


# ── 3. 链上余额查询 ─────────────────────────────────────────


def get_web3():
    """返回可用的 Polygon RPC 连接."""
    try:
        from web3 import Web3
    except ImportError:
        return None, "web3 未安装: pip install web3"
    for rpc in POLYGON_RPCS:
        try:
            w3 = Web3(Web3.HTTPProvider(rpc, request_kwargs={"timeout": 8}))
            if w3.eth.chain_id == POLYGON_CHAIN_ID:
                return w3, rpc
        except Exception:
            continue
    return None, "所有 RPC 均不可达"


def check_balances(w3, address: str) -> dict:
    """查询地址上各代币余额."""
    from web3 import Web3
    result = {}
    addr = Web3.to_checksum_address(address)

    # USDC.e (Polymarket 用的)
    erc20_abi = [{"constant": True, "inputs": [{"name": "_owner", "type": "address"}],
                   "name": "balanceOf", "outputs": [{"name": "balance", "type": "uint256"}],
                   "type": "function"}]
    try:
        c = w3.eth.contract(address=Web3.to_checksum_address(USDC_E), abi=erc20_abi)
        bal = c.functions.balanceOf(addr).call()
        result["usdc_e"] = bal / 1e6
    except Exception as e:
        result["usdc_e"] = f"错误: {e}"

    # Native USDC (不用于 Polymarket)
    try:
        c = w3.eth.contract(address=Web3.to_checksum_address(USDC_NATIVE), abi=erc20_abi)
        bal = c.functions.balanceOf(addr).call()
        result["usdc_native"] = bal / 1e6
    except Exception as e:
        result["usdc_native"] = f"错误: {e}"

    # MATIC (gas)
    try:
        result["matic"] = w3.eth.get_balance(addr) / 1e18
    except Exception as e:
        result["matic"] = f"错误: {e}"

    # Allowance (CTF Exchange)
    allowance_abi = [{"constant": True, "inputs": [
        {"name": "_owner", "type": "address"},
        {"name": "_spender", "type": "address"},
    ], "name": "allowance", "outputs": [{"name": "", "type": "uint256"}], "type": "function"}]
    try:
        c = w3.eth.contract(address=Web3.to_checksum_address(USDC_E), abi=allowance_abi)
        allow = c.functions.allowance(addr, Web3.to_checksum_address(CTF_EXCHANGE)).call()
        result["allowance"] = allow / 1e6
    except Exception as e:
        result["allowance"] = f"错误: {e}"

    return result


# ── 4. CLOB 认证测试 ────────────────────────────────────────


async def check_clob_auth(pk: str, funder: str = "", sig_type: int = 1) -> dict:
    """测试 CLOB 认证并查询余额 (使用新 py-sdk)."""
    result = {"auth_ok": False, "balance": None, "signature_type": sig_type, "error": ""}

    try:
        from polymarket import SecureClient, PRODUCTION
    except ImportError:
        result["error"] = "polymarket-client 未安装: pip install --pre polymarket-client"
        return result

    try:
        sig_types_to_try = [sig_type] if sig_type in [0, 1, 2] else [1, 0, 2]

        for st in sig_types_to_try:
            try:
                client = SecureClient.create(
                    environment=PRODUCTION,
                    private_key=pk,
                    wallet=funder or None,
                )
                ba = client.get_balance_allowance(asset_type="COLLATERAL")
                if ba:
                    bal = float(getattr(ba, "balance", 0) or 0) / 1e6
                    result["auth_ok"] = True
                    result["balance"] = bal
                    result["signature_type"] = st
                    result["allowance"] = float(getattr(ba, "allowance", 0) or 0) / 1e6
                    break
            except Exception as e:
                result["last_error"] = str(e)[:100]

    except Exception as e:
        result["error"] = str(e)[:100]

    return result


# ── 5. 诊断建议 ─────────────────────────────────────────────


def diagnose(config: dict, clob_result: dict, eoa_addr: str,
             bal_eoa: dict, bal_proxy: dict) -> list[str]:
    """根据检查结果给出诊断建议."""
    tips = []

    # 1. Paper mode
    if config["paper"] and not config["live"]:
        tips.append(f"{INFO} 当前是纸交易模式 (BOT_PAPER=true), 不需要钱包也能运行")
        tips.append(f"{INFO} 切换到实盘再检查: BOT_LIVE=true BOT_PAPER=false")

    # 2. Private key
    if not config["private_key"]:
        tips.append(f"{FAIL} 私钥未配置: 在 .env 中设置 BOT_PRIVATE_KEY=0x...")
        return tips

    # 3. CLOB auth
    if not clob_result.get("auth_ok"):
        tips.append(f"{FAIL} CLOB 认证失败")
        if "last_error" in clob_result:
            tips.append(f"   {clob_result['last_error']}")
        tips.append(f"{WARN} 常见原因:")
        tips.append(f"  • 这个钱包从未在 Polymarket 交易过 → 先在 polymarket.com 做一笔交易")
        tips.append(f"  • 私钥不对应这个钱包 → 检查 BOT_PRIVATE_KEY")
        tips.append(f"  • API 凭证未派生 → 运行 bot 会自动派生")
        return tips

    # 4. Balance
    bal = clob_result.get("balance", 0)
    if bal is None or bal == 0:
        tips.append(f"{FAIL} CLOB 余额为 $0 — 这是最常见的问题!")
        tips.append(f"\n  原因排查 (按优先级):")
        tips.append(f"\n  ① {FAIL} 充值了错误的 USDC 类型")
        tips.append(f"     Polymarket 使用 USDC.e (合约: {USDC_E[:20]}...{USDC_E[-6:]})")
        tips.append(f"     原生 USDC (合约: {USDC_NATIVE[:20]}...{USDC_NATIVE[-6:]}) 不可用")
        tips.append(f"     检查: 你的 EOA 钱包 USDC.e=${bal_eoa.get('usdc_e', '?')}")
        tips.append(f"              原生 USDC=${bal_eoa.get('usdc_native', '?')}")
        if isinstance(bal_eoa.get("usdc_native"), (int, float)) and bal_eoa["usdc_native"] > 0:
            tips.append(f"     → 你充了原生 USDC! 需要在 Polymarket 兑换成 USDC.e")
        if isinstance(bal_eoa.get("usdc_e"), (int, float)) and bal_eoa["usdc_e"] > 0:
            tips.append(f"\n  ② {WARN} 余额在 EOA 钱包里但没有 Deposit 到 Polymarket Exchange")
            tips.append(f"     连上 polymarket.com → Wallet → Deposit USDC.e")
            tips.append(f"     或通过合约直接 deposit: 调用 CTF Exchange 的 deposit()")
        tips.append(f"\n  ③ {WARN} CTF Exchange 授权 (Allowance) 不足")
        tips.append(f"     当前 Allowance: ${bal_eoa.get('allowance', '?')}")
        if isinstance(bal_eoa.get("allowance"), (int, float)) and bal_eoa["allowance"] < 1:
            tips.append(f"     → 需要 approve! 在 polymarket.com 上做一次 Deposit 会自动完成")
        if isinstance(bal_proxy.get("usdc_e"), (int, float)) and bal_proxy["usdc_e"] > 0:
            tips.append(f"\n  ④ {INFO} 你的 Proxy 钱包有 ${bal_proxy['usdc_e']:.2f} USDC.e")
            tips.append(f"     但余额显示为0, 说明还没从 Proxy 转入 Exchange")
            tips.append(f"     在 polymarket.com 上操作: Wallet → Deposit → 选择金额")
        tips.append(f"\n  ⑤ {INFO} MATIC (Gas)")
        matic_balance = bal_eoa.get("matic", 0)
        if isinstance(matic_balance, (int, float)) and matic_balance < 0.01:
            tips.append(f"     {FAIL} MATIC 余额不足 (${matic_balance:.4f})")
            tips.append(f"     需要 ~0.1 MATIC 用于 gas, 从交易所购买后转入")
        elif isinstance(matic_balance, (int, float)):
            tips.append(f"     {PASS} MATIC 充足 (${matic_balance:.4f})")
    else:
        tips.append(f"{PASS} CLOB 余额: ${bal:.2f}")
        tips.append(f"{WARN} 建议: 先用纸交易模式验证策略, 再切换实盘")

    return tips


# ── 主函数 ──────────────────────────────────────────────────


async def main():
    parser = argparse.ArgumentParser(description="Polymarket 钱包诊断工具")
    parser.add_argument("--env", default="", help=".env 文件路径 (默认自动查找)")
    args = parser.parse_args()

    print_header("Polymarket 钱包诊断工具")
    print(f"  本工具会检查你的钱包配置, 找出 CLOB 查不到余额的原因\n")

    # 1. 加载配置
    print_step(INFO, "读取配置...")
    config = load_config_from_env_and_args(args)

    pk = config.get("private_key", "")
    proxy = config.get("proxy_wallet", "")
    sig_type = config.get("signature_type", 1)
    paper = config.get("paper", True)

    print(f"  基础配置:")
    print(f"    BOT_PAPER={paper}, BOT_LIVE={config.get('live', False)}")
    print(f"    BOT_SIGNATURE_TYPE={sig_type}")
    print(f"    BOT_PROXY_WALLET={'已设置' if proxy else '未设置'}")

    # 2. 私钥检查
    print()
    print_header("1. 私钥验证")
    pk_clean = pk[2:] if pk.startswith("0x") else pk
    valid, eoa_or_error = check_private_key(pk_clean)
    if valid:
        eoa_addr = eoa_or_error
        print_step(PASS, f"私钥有效")
        print(f"     EOA 地址: {eoa_addr}")
        if proxy:
            print(f"     Proxy 地址: {proxy}")
    else:
        print_step(FAIL, f"私钥无效: {eoa_or_error}")
        if not pk:
            print(f"  {INFO} Dry Run 不需要钱包, 跳过后续检查")
            return 0
        return 1

    # 3. 链上余额
    print()
    print_header("2. 链上余额 (Polygon)")
    w3, rpc_msg = get_web3()
    if w3 is None:
        print_step(FAIL, f"RPC 连接失败: {rpc_msg}")
        bal_eoa = {"usdc_e": 0, "usdc_native": 0, "matic": 0, "allowance": 0}
        bal_proxy = {"usdc_e": 0, "usdc_native": 0, "matic": 0, "allowance": 0}
    else:
        print_step(PASS, f"RPC 已连接")
        print(f"     查询 EOA 余额...")
        bal_eoa = check_balances(w3, eoa_addr)
        print_balances("EOA", bal_eoa, eoa_addr)

        if proxy:
            print(f"     查询 Proxy 余额...")
            bal_proxy = check_balances(w3, proxy)
            print_balances("Proxy", bal_proxy, proxy)

            # 关键检查: USDC.e 在哪个地址
            eoa_usdc = bal_eoa.get("usdc_e", 0)
            proxy_usdc = bal_proxy.get("usdc_e", 0)
            if isinstance(eoa_usdc, (int, float)) and eoa_usdc > 0:
                print(f"\n  {INFO} USDC.e 在 EOA 钱包里, 需要 Deposit 到 Exchange")
            if isinstance(proxy_usdc, (int, float)) and proxy_usdc > 0:
                print(f"\n  {INFO} USDC.e 在 Proxy 钱包里, 需要 Deposit 到 Exchange")
            native = bal_eoa.get("usdc_native", 0)
            if isinstance(native, (int, float)) and native > 10:
                print(f"\n  {FAIL} 你充了原生 USDC! 需要兑换成 USDC.e!")
                print(f"     https://app.xy.finance/ 或 Polymarket 内置兑换")
        else:
            bal_proxy = {"usdc_e": 0, "usdc_native": 0, "matic": 0, "allowance": 0}

    # 4. CLOB 认证
    print()
    print_header("3. CLOB 认证测试")
    if paper:
        print_step(INFO, "纸交易模式, 跳过 CLOB 认证测试")
        print(f"  {WARN} 实盘时: BOT_PAPER=false BOT_LIVE=true 后再运行此检查")
    else:
        import asyncio
        clob_result = await check_clob_auth(pk_clean, proxy, sig_type)
        if clob_result.get("auth_ok"):
            print_step(PASS, f"CLOB 认证成功 (signature_type={clob_result['signature_type']})")
            print_step(PASS, f"CLOB 余额: ${clob_result.get('balance', 0):.2f}")
            print_step(INFO, f"Allowance: ${clob_result.get('allowance', 0):.2f}")
        else:
            print_step(FAIL, f"CLOB 认证失败")
            if clob_result.get("error"):
                print(f"     {clob_result['error']}")
            if clob_result.get("last_error"):
                print(f"     {clob_result['last_error']}")

    # 5. 诊断
    print()
    print_header("4. 诊断建议")
    tips = diagnose(config, clob_result if not paper else {"auth_ok": False, "balance": None},
                    eoa_addr, bal_eoa, bal_proxy)
    for tip in tips:
        print(f"  {tip}")

    print()
    print_header("5. 快速修复流程")
    print("""  步骤1: 确定钱包类型
     MetaMask → signature_type=0, 不需要 proxy_wallet
     邮箱登录 → signature_type=1, 需要从 Polymarket 导出 proxy 地址

  步骤2: 确认 USDC.e
     Polymarket 使用 Bridged USDC (USDC.e)
     合约地址: 0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174
     不是原生 USDC (0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359)!

  步骤3: Deposit
     在 polymarket.com → Wallet → Deposit → 输入金额
     这会自动完成: approve + 转入 Exchange

  步骤4: 验证
     CLOB 余额应该显示你的 USDC 金额
     如果还不行, 在 polymarket.com 手动交易一笔来 "注册" 钱包

  步骤5: 配置 .env
     BOT_PRIVATE_KEY=0x你的私钥
     BOT_PROXY_WALLET=0xProxy地址  (如果使用邮箱登录)
     BOT_SIGNATURE_TYPE=1          (邮箱登录=1, MetaMask=0)
     BOT_PAPER=false
     BOT_LIVE=true""")

    return 0


def print_balances(label: str, bals: dict, addr: str):
    """格式化打印余额信息."""
    usdc_e = bals.get("usdc_e", 0)
    usdc_n = bals.get("usdc_native", 0)
    matic = bals.get("matic", 0)
    allow = bals.get("allowance", 0)

    usdc_e_str = f"${usdc_e:.2f}" if isinstance(usdc_e, (int, float)) else str(usdc_e)
    usdc_n_str = f"${usdc_n:.2f}" if isinstance(usdc_n, (int, float)) else str(usdc_n)
    matic_str = f"${matic:.4f}" if isinstance(matic, (int, float)) else str(matic)
    allow_str = f"${allow:.2f}" if isinstance(allow, (int, float)) else str(allow)

    print(f"    {label}:")
    print(f"      {'USDC.e (✅正确)':20s}: {usdc_e_str}")
    print(f"      {'原生 USDC (❌错误)':20s}: {usdc_n_str}")
    print(f"      {'MATIC (Gas)':20s}: {matic_str}")
    print(f"      {'CTF Allowance':20s}: {allow_str}")


def load_config_from_env_and_args(args) -> dict:
    """加载配置."""
    pk = os.environ.get("BOT_PRIVATE_KEY", "")
    proxy = os.environ.get("BOT_PROXY_WALLET", "")
    sig_type = int(os.environ.get("BOT_SIGNATURE_TYPE", "1"))
    paper = os.environ.get("BOT_PAPER", "true").lower() == "true"
    live = os.environ.get("BOT_LIVE", "false").lower() == "true"

    # 尝试从 .env 文件读取
    env_paths = [args.env, ".env", os.path.expanduser("~/.env")]
    for ep in env_paths:
        if ep and os.path.exists(ep):
            try:
                with open(ep) as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        k, v = line.split("=", 1)
                        k = k.strip().upper()
                        v = v.strip().strip("\"'")
                        if k == "BOT_PRIVATE_KEY" and not pk:
                            pk = v
                        elif k == "BOT_PROXY_WALLET" and not proxy:
                            proxy = v
                        elif k == "BOT_SIGNATURE_TYPE":
                            sig_type = int(v)
                        elif k == "BOT_PAPER":
                            paper = v.lower() == "true"
                        elif k == "BOT_LIVE":
                            live = v.lower() == "true"
            except Exception:
                pass

    return {
        "private_key": pk,
        "proxy_wallet": proxy,
        "signature_type": sig_type,
        "paper": paper,
        "live": live,
    }


if __name__ == "__main__":
    import asyncio
    sys.exit(asyncio.run(main()))
