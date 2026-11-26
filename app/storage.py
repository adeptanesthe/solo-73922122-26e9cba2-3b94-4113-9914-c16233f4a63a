"""SQLite 持久化层。

被拒绝的建单不会落库（此前并不存在该单）；改锁被拒时整行保持不变，
因此旧的锁定关系与历史统计始终可查。

路径统一在调用时读取模块全局 DB_PATH（而非在默认参数里绑定），
便于测试通过 monkeypatch 切换临时库。
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "orders.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    id               TEXT PRIMARY KEY,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    payload          TEXT NOT NULL,
    locks            TEXT NOT NULL,
    feasible         INTEGER NOT NULL,
    rejection_reason TEXT,
    solution         TEXT
);
"""


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path if db_path is not None else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    with _connect(db_path) as conn:
        conn.execute(_SCHEMA)


def new_order_id() -> str:
    return "ord_" + uuid.uuid4().hex[:12]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def insert_order(
    payload: dict[str, Any],
    locks: list[dict[str, str]],
    solution: dict[str, Any],
    db_path: Path | None = None,
) -> dict[str, Any]:
    order_id = new_order_id()
    now = _now()
    record = {
        "id": order_id,
        "created_at": now,
        "updated_at": now,
        "payload": payload,
        "locks": locks,
        "feasible": True,
        "rejection_reason": None,
        "solution": solution,
    }
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO orders (id, created_at, updated_at, payload, locks, feasible,"
            " rejection_reason, solution) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                order_id,
                now,
                now,
                json.dumps(payload, ensure_ascii=False),
                json.dumps(locks, ensure_ascii=False),
                1,
                None,
                json.dumps(solution, ensure_ascii=False),
            ),
        )
    return record


def get_order(order_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
    return _row_to_dict(row) if row else None


def list_orders(db_path: Path | None = None) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM orders ORDER BY created_at").fetchall()
    return [_row_to_dict(r) for r in rows]


def replace_locks(
    order_id: str,
    locks: list[dict[str, str]],
    solution: dict[str, Any],
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """整批替换锁定并刷新统计。返回更新后的记录，单不存在返回 None。"""
    now = _now()
    with _connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE orders SET locks = ?, solution = ?, updated_at = ? WHERE id = ?",
            (
                json.dumps(locks, ensure_ascii=False),
                json.dumps(solution, ensure_ascii=False),
                now,
                order_id,
            ),
        )
        if cur.rowcount == 0:
            return None
    return get_order(order_id, db_path)


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "payload": json.loads(row["payload"]),
        "locks": json.loads(row["locks"]),
        "feasible": bool(row["feasible"]),
        "rejection_reason": row["rejection_reason"],
        "solution": json.loads(row["solution"]) if row["solution"] else None,
    }
