
"""
learning/journal.py — SQLite trade journal.

Records every trade decision and outcome for later analysis
and self-learning. Used by the nightly review loop.
"""
from __future__ import annotations

import sqlite3
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


class TradeJournal:
    """Persistent trade journal with SQLite backend."""

    def __init__(self, db_path: str = "data/trades.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

    def _init_db(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                date TEXT NOT NULL,
                slug TEXT,
                direction TEXT NOT NULL,
                market_price REAL NOT NULL,
                model_price REAL NOT NULL,
                edge REAL NOT NULL,
                markov_persistence REAL,
                markov_entropy REAL,
                markov_state TEXT,
                ml_prob REAL,
                kelly_fraction REAL,
                quantity REAL NOT NULL,
                entry_price REAL,
                status TEXT DEFAULT 'pending',
                pnl REAL DEFAULT 0.0,
                won INTEGER DEFAULT 0,
                details TEXT DEFAULT '{}',
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)
        self._conn.commit()

    def record_decision(self, decision, markov=None, ml_prob=None):
        """Record a trade decision (even SKIPs for analysis)."""
        if decision.direction == "SKIP":
            return None
        now = time.time()
        self._conn.execute("""
            INSERT INTO trades (timestamp, date, slug, direction, market_price,
                               model_price, edge, markov_persistence, markov_entropy,
                               markov_state, ml_prob, kelly_fraction, quantity, details)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            now,
            datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d"),
            decision.details.get("slug", ""),
            decision.direction,
            decision.market_price,
            decision.model_price,
            decision.edge,
            decision.details.get("markov_persistence"),
            decision.details.get("markov_entropy"),
            decision.details.get("markov_direction"),
            ml_prob,
            decision.kelly_size,
            decision.quantity,
            json.dumps(decision.details),
        ))
        self._conn.commit()
        return self._conn.execute("SELECT last_insert_rowid()").fetchone()[0]

    def record_result(self, trade_id: int, entry_price: float, pnl: float, won: bool):
        """Update a trade with its settlement result."""
        self._conn.execute(
            "UPDATE trades SET entry_price=?, pnl=?, won=?, status='settled' WHERE id=?",
            (entry_price, pnl, 1 if won else 0, trade_id),
        )
        self._conn.commit()

    def get_trades(self, days: int = 7) -> list[dict]:
        """Get trades from the last N days."""
        cutoff = time.time() - days * 86400
        rows = self._conn.execute(
            "SELECT * FROM trades WHERE timestamp >= ? ORDER BY timestamp DESC", (cutoff,)
        ).fetchall()
        cols = [d[1] for d in self._conn.execute("PRAGMA table_info(trades)").fetchall()]
        return [dict(zip(cols, r)) for r in rows]

    def get_recent_trades(self, limit: int = 20) -> list[dict]:
        """Get most recent trades."""
        rows = self._conn.execute(
            "SELECT * FROM trades ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
        cols = [d[1] for d in self._conn.execute("PRAGMA table_info(trades)").fetchall()]
        return [dict(zip(cols, r)) for r in rows]

    def get_stats(self, days: int = 7) -> dict:
        """Get trading statistics."""
        cutoff = time.time() - days * 86400
        row = self._conn.execute("""
            SELECT
                COUNT(*) as total,
                SUM(won) as wins,
                SUM(CASE WHEN won=0 THEN 1 ELSE 0 END) as losses,
                COALESCE(SUM(pnl), 0) as total_pnl,
                COALESCE(AVG(pnl), 0) as avg_pnl
            FROM trades WHERE timestamp >= ? AND (status='settled' OR status='won' OR status='redeemed' OR status='lost' OR status='archived')
        """, (cutoff,)).fetchone()
        total, wins, losses, total_pnl, avg_pnl = row
        if not total:
            return {"total": 0, "wins": 0, "losses": 0, "total_pnl": 0, "win_rate": 0}
        return {
            "total": total,
            "wins": wins or 0,
            "losses": losses or 0,
            "total_pnl": total_pnl or 0.0,
            "avg_pnl": avg_pnl or 0.0,
            "win_rate": (wins or 0) / total,
        }

    def close(self):
        self._conn.close()
