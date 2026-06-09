# BTC 15-Minute Polymarket Trading Bot

基于 XGBoost ML 的 Polymarket BTC 15 分钟涨跌预测市场自动交易机器人。

## 快速开始

```bash
# 1. 克隆
git clone <repo-url>
cd polymarket-btc-bot

# 2. 创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置
cp .env.example .env
# 编辑 .env，纸交易模式无需填钱包信息

# 5. 运行 (纸交易)
python3 main.py
```

## 运行模式

| 命令 | 说明 |
|------|------|
| `python3 main.py` | 纸交易（默认，无需钱包） |
| `python3 main.py --live` | 实盘交易（需要配置钱包） |
| `python3 main.py --once` | 单次循环（测试用） |
| `python3 supervisor.py` | 自动重启守护进程 |

## 策略架构

```
Binance K线 → 25维特征 → XGBoost 推理 → EV Gate (≥3%) → Kelly ½ 下单 → Gamma API 结算
```

- **25 维特征**：RSI、MACD、Bollinger、多时间尺度收益、CVD、订单簿不平衡、资金费率、OI、清算、tick velocity、时间特征
- **自学习**：每笔交易通过 Gamma API 验证结果，累计 ≥200 标注后自动重训

## 监控

- Prometheus 指标：`http://localhost:8000/metrics`
- 实时状态：`http://localhost:8000/status`
- 交易明细：`http://localhost:8000/trades`
- Grafana 仪表板（可选）：需自行部署

## 文件结构

```
├── main.py              # 主循环
├── config.py            # 配置 (pydantic-settings)
├── supervisor.py        # 自动重启守护进程
├── strategy/
│   ├── decision.py      # 三阶段门控决策
│   └── arbitrage.py     # 套利策略
├── analysis/
│   ├── ml_engine.py     # XGBoost 引擎
│   ├── markov.py        # Markov 链分析
│   └── probability.py   # Kelly 仓位计算
├── execution/
│   └── polymarket.py    # CLOB API 客户端
├── risk/
│   └── limits.py        # 风控限制
├── data_sources/
│   └── binance.py       # Binance 数据源
├── monitor/
│   └── metrics.py       # Prometheus 指标
├── learning/
│   └── journal.py       # SQLite 交易日志
├── backtest/
│   └── train_model.py   # 历史数据训练脚本
└── data/                # 运行时数据 (自动创建)
```

## 参数说明

关键环境变量见 `.env.example`：

| 参数 | 默认 | 说明 |
|------|------|------|
| `BOT_MIN_EDGE` | 0.03 | ML 概率与市场价最小差 |
| `BOT_KELLY_FRACTION` | 0.5 | Kelly 比例 |
| `BOT_MIN_BET_USD` | 1.10 | 最小下单金额 |
| `BOT_ML_MIN_SAMPLES` | 200 | 触发自动重训的最小标注数 |

## 免责声明

本软件仅用于教育和研究目的。加密货币和预测市场交易涉及巨大亏损风险。过往表现不代表未来结果。
