"""
monitor/metrics.py — Prometheus 指标导出器 (Grafana 兼容).

在端口 8000 暴露 /metrics 端点, 供 Prometheus 抓取 + Grafana 展示.

用法:
  from monitor.metrics import MetricsExporter
  exporter = MetricsExporter()
  exporter.start()  # 后台线程启动 HTTP 服务
  exporter.update_pnl(10.5)  # 更新指标
"""
from __future__ import annotations

import logging
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional

from prometheus_client import (
    CollectorRegistry, Gauge, Counter, Info,
    generate_latest, CONTENT_TYPE_LATEST,
)

log = logging.getLogger("btc-bot")

# ── Shared state for dashboard (written by main.py, read by status endpoint) ──
_dashboard_balance: float = 0.0


def set_dashboard_balance(bal: float):
    """Called by bot when CLOB balance updates."""
    global _dashboard_balance
    _dashboard_balance = round(bal, 2)


# ── Dashboard HTML (self-contained, no external deps) ────────────

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BTC Bot Dashboard</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0d1117;color:#c9d1d9;font:14px -apple-system,BlinkMacSystemFont,sans-serif;padding:20px}
h1{text-align:center;margin-bottom:20px;font-size:22px;color:#f0f6fc}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-bottom:20px}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px;text-align:center}
.card .label{font-size:12px;color:#8b949e;text-transform:uppercase;margin-bottom:4px}
.card .value{font-size:28px;font-weight:bold}
.win{color:#3fb950}.loss{color:#f85149}.neutral{color:#f0f6fc}.warn{color:#d2991d}
table{width:100%;border-collapse:collapse;background:#161b22;border:1px solid #30363d;border-radius:8px;overflow:hidden}
th{background:#21262d;padding:8px 10px;text-align:left;font-size:12px;color:#8b949e;text-transform:uppercase}
td{padding:6px 10px;border-top:1px solid #30363d;font-size:13px}
.refresh{text-align:center;margin-top:16px;color:#8b949e;font-size:11px}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:bold}
.badge-live{background:#3fb95022;color:#3fb950}
.badge-paper{background:#d2991d22;color:#d2991d}
.badge-pending{background:#8b949e22;color:#8b949e}
.badge-settled{background:#58a6ff22;color:#58a6ff}
.ml-bar{width:100%;height:6px;background:#21262d;border-radius:3px;margin-top:4px}
.ml-fill{height:6px;background:#3fb950;border-radius:3px;transition:width 1s}
</style>
</head>
<body>
<h1>🤖 BTC Polymarket Bot</h1>
<div class="grid" id="cards">
  <div class="card"><div class="label">余额</div><div class="value neutral">--</div></div>
  <div class="card"><div class="label">累计 PnL</div><div class="value neutral">--</div></div>
  <div class="card"><div class="label">今日 PnL</div><div class="value neutral">--</div></div>
  <div class="card"><div class="label">胜率</div><div class="value neutral">--</div></div>
  <div class="card"><div class="label">交易总数</div><div class="value neutral">--</div></div>
  <div class="card"><div class="label">模式</div><div class="value">--</div></div>
</div>
<h3 style="margin-bottom:8px;color:#f0f6fc">📊 ML 训练进度</h3>
<div class="card" style="text-align:left;margin-bottom:20px">
  <div style="display:flex;justify-content:space-between;margin-bottom:4px">
    <span class="label">特征样本</span><span id="ml_count" class="value" style="font-size:16px">0 / 200</span>
  </div>
  <div class="ml-bar"><div class="ml-fill" id="ml_bar" style="width:0%"></div></div>
  <div style="margin-top:6px;font-size:11px;color:#8b949e">非零特征: <span id="ml_features">--</span> / 25</div>
</div>
<h3 style="margin-bottom:8px;color:#f0f6fc">📋 最近交易</h3>
<div style="overflow-x:auto">
<table>
<thead><tr><th>#</th><th>时间</th><th>方向</th><th>价格</th><th>金额</th><th>PnL</th><th>状态</th></tr></thead>
<tbody id="trades_body"><tr><td colspan="7" style="text-align:center;color:#8b949e">加载中...</td></tr></tbody>
</table>
</div>
<div class="refresh" id="refresh_time">--</div>
<script>
async function fetchJSON(url) { try { let r=await fetch(url); return r.json() } catch(e) { return null } }
function el(id) { return document.getElementById(id) }
function cls(n,v) { return v>=0?'win':'loss' }
function fmt(n) { return n!=null ? n.toFixed(2) : '--' }
function badge(status) {
  let m={'pending':'badge-pending','settled':'badge-settled','archived':'badge-settled'}
  return '<span class="badge '+(m[status]||'')+'">'+status+'</span>'
}
async function refresh() {
  let [trades, status] = await Promise.all([fetchJSON('/trades'), fetchJSON('/status')]);
  let s = status || {};
  el('cards').innerHTML =
    '<div class="card"><div class="label">余额</div><div class="value neutral">$'+(s.balance||'--')+'</div></div>'+
    '<div class="card"><div class="label">累计 PnL</div><div class="value '+cls(s.total_pnl)+'">'+(s.total_pnl!=null?'$'+fmt(s.total_pnl):'--')+'</div></div>'+
    '<div class="card"><div class="label">今日 PnL</div><div class="value '+cls(s.daily_pnl)+'">'+(s.daily_pnl!=null?'$'+fmt(s.daily_pnl):'--')+'</div></div>'+
    '<div class="card"><div class="label">胜率</div><div class="value '+(s.win_rate>=0.5?'win':'loss')+'">'+(s.win_rate!=null?(s.win_rate*100).toFixed(0)+'%':'--')+'</div></div>'+
    '<div class="card"><div class="label">交易总数</div><div class="value neutral">'+(s.total_trades||0)+'</div></div>'+
    '<div class="card"><div class="label">模式</div><div class="value"><span class="badge '+(s.mode=='LIVE'?'badge-live':'badge-paper')+'">'+s.mode+'</span></div></div>';
  let ml_pct = s.ml_samples ? Math.min(100, s.ml_samples/200*100) : 0;
  el('ml_count').textContent = (s.ml_samples||0)+' / 200';
  el('ml_bar').style.width = ml_pct+'%';
  el('ml_features').textContent = (s.ml_nonzero||0)+' / 25';
  let html='';
  if (trades && Array.isArray(trades)) {
    for (let t of trades) {
      html+='<tr><td>'+t.id+'</td><td>'+t.date+'</td><td>'+t.direction+'</td><td>'+(t.market_price!=null?t.market_price:'--')+'</td><td>$'+(t.quantity||0)+'</td><td class="'+(t.pnl>=0?'win':'loss')+'">'+(t.pnl!=null?'$'+fmt(t.pnl):'--')+'</td><td>'+badge(t.status)+'</td></tr>';
    }
  }
  if (!html) html='<tr><td colspan="7" style="text-align:center;color:#8b949e">暂无交易</td></tr>';
  el('trades_body').innerHTML = html;
  el('refresh_time').textContent = '刷新于 ' + new Date().toLocaleTimeString('zh-CN') + ' · 自动每 30 秒';
}
refresh(); setInterval(refresh, 30000);
</script>
</body>
</html>"""


def _build_status_json() -> bytes:
    """Build /status JSON with ML progress and account stats."""
    import json as _j, sqlite3, os
    try:
        # ML feature store stats
        ml_samples = 0
        ml_nonzero = 0
        if os.path.exists("data/feature_store.db"):
            conn = sqlite3.connect("data/feature_store.db")
            row = conn.execute("SELECT COUNT(*) FROM trades").fetchone()
            ml_samples = row[0] if row else 0
            conn.close()

        # Trade stats
        from datetime import datetime, timezone
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        conn = sqlite3.connect("data/trades.db")
        conn.row_factory = sqlite3.Row
        s = conn.execute(
            "SELECT COUNT(*) as total, SUM(won) as wins, SUM(pnl) as pnl "
            "FROM trades WHERE status IN ('settled','archived')"
        ).fetchone()
        # 今日 PnL
        today_row = conn.execute(
            "SELECT COALESCE(SUM(pnl), 0) as pnl FROM trades "
            "WHERE status IN ('settled','archived') AND date = ?", (today_str,)
        ).fetchone()
        conn.close()

        total = s["total"] or 0
        wins = s["wins"] or 0
        total_pnl = round(s["pnl"] or 0, 2)
        daily_pnl = round(today_row["pnl"] or 0, 2)
        win_rate = (wins / total) if total > 0 else 0

        # Get current balance
        balance = _dashboard_balance

        # Get ML feature quality
        if ml_samples > 0 and os.path.exists("data/feature_store.db"):
            conn = sqlite3.connect("data/feature_store.db")
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT 1").fetchone()
            if row:
                r = dict(row)
                ml_nonzero = sum(1 for k, v in r.items()
                               if k not in ("id", "timestamp", "market_slug", "poly_price",
                                            "outcome", "created_at")
                               and isinstance(v, (int, float)) and abs(v) > 1e-6)
            conn.close()

        result = {
            "balance": balance,
            "total_trades": total,
            "wins": wins,
            "total_pnl": total_pnl,
            "daily_pnl": daily_pnl,
            "win_rate": win_rate,
            "ml_samples": ml_samples,
            "ml_nonzero": ml_nonzero,
            "mode": "LIVE",
            "active": True,
        }
    except Exception as e:
        result = {"error": str(e)}

    return _j.dumps(result, ensure_ascii=False).encode()


_TRADES_HTML = r"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BTC 交易明细</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0d1117;color:#c9d1d9;font:13px -apple-system,BlinkMacSystemFont,sans-serif;padding:16px}
h2{color:#f0f6fc;margin:16px 0 8px;font-size:16px}
table{width:100%;border-collapse:collapse;background:#161b22;border:1px solid #30363d;border-radius:6px;overflow:hidden;margin-bottom:16px}
th{background:#21262d;padding:6px 8px;text-align:left;font-size:11px;color:#8b949e}
td{padding:5px 8px;border-top:1px solid #30363d;font-size:12px}
.win{color:#3fb950}.loss{color:#f85149}.arb{color:#58a6ff}.pending{color:#8b949e}
.refresh{text-align:center;color:#8b949e;font-size:11px;margin-top:8px}
.summary{display:flex;gap:12px;margin-bottom:12px}
.card{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:10px 14px;text-align:center;flex:1}
.card .label{font-size:10px;color:#8b949e}.card .val{font-size:18px;font-weight:bold;margin-top:2px}
</style></head><body>
<div class="summary" id="cards"></div>
<h2>📋 Markov 交易</h2>
<table><thead><tr><th>#</th><th>时间</th><th>方向</th><th>价格</th><th>金额</th><th>PnL</th><th>结果</th></tr></thead>
<tbody id="trades_body"></tbody></table>
<h2>💹 套利交易</h2>
<table><thead><tr><th>#</th><th>时间</th><th>成本</th><th>利润%</th><th>状态</th></tr></thead>
<tbody id="arb_body"><tr><td colspan="5" style="text-align:center;color:#8b949e">暂无套利交易</td></tr></tbody></table>
<div class="refresh" id="refresh"></div>
<script>
async function load(){
 try{
  let r=await fetch('/trades');let trades=await r.json();
  let wins=0,losses=0,pnl=0,html='';
  for(let t of trades){
   if(t.won==1)wins++;else if(t.won==0)losses++;pnl+=t.pnl||0;
   html+=`<tr><td>${t.id}</td><td>${t.date||''}</td><td>${t.direction}</td><td>${(t.market_price||0).toFixed(2)}</td><td>$${(t.quantity||0).toFixed(2)}</td><td class="${(t.pnl||0)>=0?'win':'loss'}">$${(t.pnl||0).toFixed(2)}</td><td class="${t.won==1?'win':(t.won==0?'loss':'pending')}">${t.won==1?'WIN':(t.won==0?'LOSS':'⏳')}</td></tr>`;
  }
  document.getElementById('trades_body').innerHTML=html||'<tr><td colspan="7" style="text-align:center;color:#8b949e">暂无</td></tr>';
  document.getElementById('cards').innerHTML=
   `<div class="card"><div class="label">总交易</div><div class="val">${trades.length}</div></div>`+
   `<div class="card"><div class="label">胜率</div><div class="val win">${trades.length?(wins/trades.length*100).toFixed(0)+'%':'--'}</div></div>`+
   `<div class="card"><div class="label">PnL</div><div class="val ${pnl>=0?'win':'loss'}">$${pnl.toFixed(2)}</div></div>`;
 }catch(e){}
 try{
  let r=await fetch('/arb');let arbs=await r.json();
  let html='';
  for(let a of arbs) html+=`<tr><td>${a.id}</td><td>${a.time}</td><td class="win">$${a.cost?.toFixed(3)||'?'}</td><td class="arb">${((a.profit||0)*100).toFixed(1)}%</td><td class="win">✅</td></tr>`;
  document.getElementById('arb_body').innerHTML=html||'<tr><td colspan="5" style="text-align:center;color:#8b949e">暂无套利交易</td></tr>';
 }catch(e){}
 document.getElementById('refresh').textContent='刷新于 '+new Date().toLocaleTimeString('zh-CN')+' · 30秒';
}
load();setInterval(load,30000);
</script></body></html>"""


class _MetricsHandler(BaseHTTPRequestHandler):
    """HTTP handler that serves Prometheus /metrics."""

    def do_GET(self):
        if self.path == "/metrics":
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPE_LATEST)
            self.end_headers()
            self.wfile.write(generate_latest(MetricsExporter._registry))
        elif self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        elif self.path == "/trades":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                import sqlite3, json as _j, time as _t
                conn = sqlite3.connect("data/trades.db")
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT id, date, details, direction, market_price, edge, quantity, status, pnl, won "
                    "FROM trades ORDER BY id DESC LIMIT 50"
                ).fetchall()
                trades = []
                for r in rows:
                    t = dict(r)
                    t["market_price"] = round(t["market_price"], 3) if t["market_price"] else 0
                    t["edge"] = round(t["edge"], 3) if t["edge"] else 0
                    t["quantity"] = round(t["quantity"], 2) if t["quantity"] else 0
                    t["pnl"] = round(t.get("pnl", 0) or 0, 2)
                    # 计算窗口时间 (BJT)
                    window = ""
                    details = t.get("details", "{}")
                    if details and details != "{}":
                        try:
                            d = _j.loads(details)
                            cs = d.get("close_ts", 0)
                            if cs:
                                ws = cs - 900
                                def _fmt(ts):
                                    from datetime import datetime, timezone, timedelta
                                    bjt = datetime.fromtimestamp(ts, tz=timezone.utc) + timedelta(hours=8)
                                    return bjt.strftime("%H:%M")
                                window = f"{_fmt(ws)}-{_fmt(cs)}"
                        except:
                            pass
                    t["window"] = window
                    trades.append(t)
                self.wfile.write(_j.dumps(trades, ensure_ascii=False).encode())
                conn.close()
            except Exception as e:
                self.wfile.write(_j.dumps({"error": str(e)}).encode())
        elif self.path == "/trades.html" or self.path == "/" or self.path == "/dashboard":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(_TRADES_HTML.encode())
        elif self.path == "/arb":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b"[]")  # 从内存读取, 后续可持久化
        elif self.path == "/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(_build_status_json())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, fmt, *args):
        log.debug("metrics: %s", fmt % args)


class MetricsExporter:
    """Prometheus 指标导出器, 后台线程运行 HTTP 服务."""

    _registry = CollectorRegistry()
    _instance: Optional["MetricsExporter"] = None

    def __init__(self, port: int = 8000):
        self.port = port
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._cumulative_pnl = 0.0
        self._daily_pnl = 0.0

        # ── 注册指标 ────────────────────────────────────────
        reg = self._registry

        # 交易统计
        self.trades_total = Counter("bot_trades_total", "总交易次数", registry=reg)
        self.trades_wins = Counter("bot_trades_wins_total", "获胜次数", registry=reg)
        self.trades_losses = Counter("bot_trades_losses_total", "亏损次数", registry=reg)
        self.pnl_total = Gauge("bot_pnl_total", "累计盈亏 $", registry=reg)
        self.daily_pnl = Gauge("bot_daily_pnl", "当日盈亏 $", registry=reg)
        self.balance = Gauge("bot_balance", "当前余额 $", registry=reg)
        self.drawdown_pct = Gauge("bot_drawdown_pct", "最大回撤 %", registry=reg)
        self.consecutive_losses = Gauge("bot_consecutive_losses", "连续亏损次数", registry=reg)

        # Markov 指标
        self.markov_persistence = Gauge("markov_persistence_prob", "Markov 持续性概率 p(j*,j*)", registry=reg)
        self.markov_entropy = Gauge("markov_entropy", "Markov 熵值", registry=reg)
        self.markov_tradable = Gauge("markov_tradable", "是否可交易 (1=是, 0=否)", registry=reg)

        # 决策指标
        self.decision_edge = Gauge("decision_edge", "当前 Edge %", registry=reg)
        self.decision_kelly = Gauge("decision_kelly_size", "Kelly 仓位 $", registry=reg)
        self.decision_market_price = Gauge("decision_market_price", "市场价格", registry=reg)
        self.decision_model_price = Gauge("decision_model_price", "模型价格", registry=reg)

        # 系统信息
        self.system_info = Info("bot_info", "机器人信息")
        self.last_update = Gauge("bot_last_update_timestamp", "最后更新时间戳", registry=reg)

        # DB真实值 (Gauge, 每次sync从DB更新, 不受Counter不能减少的限制)
        self.trades_total_db = Gauge("bot_trades_total_db", "交易总数(DB实时)", registry=reg)
        self.trades_wins_db = Gauge("bot_trades_wins_db", "获胜数(DB实时)", registry=reg)
        self.trades_losses_db = Gauge("bot_trades_losses_db", "亏损数(DB实时)", registry=reg)

        self._instance = self

    def start(self):
        """在后台线程启动 HTTP 服务."""
        if self._thread and self._thread.is_alive():
            return

        self._server = HTTPServer(("0.0.0.0", self.port), _MetricsHandler)

        def serve():
            log.info("Metrics: HTTP 服务已启动, 端口 %d", self.port)
            try:
                self._server.serve_forever()
            except Exception:
                pass

        self._thread = threading.Thread(target=serve, daemon=True, name="metrics-http")
        self._thread.start()

    def stop(self):
        """停止 HTTP 服务."""
        if self._server:
            self._server.shutdown()

    # ── 指标更新方法 ─────────────────────────────────────────

    def set_system_info(self, mode: str = "PAPER", bankroll: float = 100.0):
        self.system_info.info({
            "mode": mode,
            "bankroll": f"${bankroll:.0f}",
            "strategy": "Markov+ML",
        })

    def update_trade_result(self, won: bool, pnl: float):
        self.trades_total.inc()
        if won:
            self.trades_wins.inc()
        else:
            self.trades_losses.inc()
        self._cumulative_pnl += pnl
        self._daily_pnl += pnl
        self.pnl_total.set(self._cumulative_pnl)
        self.daily_pnl.set(self._daily_pnl)

    def update_balance(self, balance: float, drawdown_pct: float = 0.0,
                       consecutive_losses: int = 0):
        self.balance.set(balance)
        self.drawdown_pct.set(drawdown_pct * 100)
        self.consecutive_losses.set(consecutive_losses)

    def update_markov(self, persistence: float, entropy: float, is_tradable: bool):
        self.markov_persistence.set(persistence)
        self.markov_entropy.set(entropy)
        self.markov_tradable.set(1 if is_tradable else 0)

    def update_decision(self, edge: float, kelly_size: float,
                        market_price: float = 0.0, model_price: float = 0.0):
        self.decision_edge.set(edge * 100)
        self.decision_kelly.set(kelly_size)
        self.decision_market_price.set(market_price)
        self.decision_model_price.set(model_price)

    def tick(self):
        """标记最后更新时间."""
        import time
        self.last_update.set(time.time())


# ── 便捷单例 ───────────────────────────────────────────────────

_default_exporter: Optional[MetricsExporter] = None


def get_metrics_exporter(port: int = 8000) -> MetricsExporter:
    """获取全局 MetricsExporter 实例."""
    global _default_exporter
    if _default_exporter is None:
        _default_exporter = MetricsExporter(port)
    return _default_exporter


def start_metrics(port: int = 8000):
    """启动默认指标导出器."""
    exporter = get_metrics_exporter(port)
    exporter.start()
    return exporter
