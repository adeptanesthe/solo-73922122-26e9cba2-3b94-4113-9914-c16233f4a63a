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

-- 样稿批次：每次整批替换生成新批次（即使内容与上一批相同）。
CREATE TABLE IF NOT EXISTS sample_batches (
    id          TEXT PRIMARY KEY,
    order_id    TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    created_at  TEXT NOT NULL,
    samples     TEXT NOT NULL,
    replaced_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_batches_order_id ON sample_batches(order_id);

-- 试算记录：绑定其生成时的批次，批次一旦被替换即失去采用资格。
CREATE TABLE IF NOT EXISTS stopword_trials (
    id         TEXT PRIMARY KEY,
    order_id   TEXT NOT NULL,
    batch_id   TEXT NOT NULL,
    created_at TEXT NOT NULL,
    feasible   INTEGER NOT NULL,
    result     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trials_order_id ON stopword_trials(order_id);

-- 当前已采用的词表：每个核定单至多一条，换批时删除。
CREATE TABLE IF NOT EXISTS adopted_wordlists (
    order_id     TEXT PRIMARY KEY,
    batch_id     TEXT NOT NULL,
    trial_id     TEXT NOT NULL,
    blocked_terms TEXT NOT NULL,
    adopted_at   TEXT NOT NULL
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
        # executescript 允许一次执行多条 DDL。
        conn.executescript(_SCHEMA)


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


# ---------------------------------------------------------------- 样稿批次

def create_batch(
    order_id: str,
    samples: list[dict[str, Any]],
    db_path: Path | None = None,
) -> dict[str, Any]:
    """整批替换样稿：作废旧批次、清空已采用词表，再写入新批次。"""
    now = _now()
    batch_id = "bat_" + uuid.uuid4().hex[:12]
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) AS m FROM sample_batches WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        seq = int(row["m"]) + 1
        # 旧批次标记为已替换（保留审计痕迹），但不再有采用资格。
        conn.execute(
            "UPDATE sample_batches SET replaced_at = ? WHERE order_id = ? AND replaced_at IS NULL",
            (now, order_id),
        )
        # 换批即让已采用的词表失效，分栏程序应回到“未就绪”。
        conn.execute("DELETE FROM adopted_wordlists WHERE order_id = ?", (order_id,))
        conn.execute(
            "INSERT INTO sample_batches (id, order_id, seq, created_at, samples)"
            " VALUES (?, ?, ?, ?, ?)",
            (batch_id, order_id, seq, now, json.dumps(samples, ensure_ascii=False)),
        )
    return {
        "id": batch_id,
        "order_id": order_id,
        "seq": seq,
        "created_at": now,
        "samples": samples,
        "replaced_at": None,
    }


def get_current_batch(order_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM sample_batches WHERE order_id = ? AND replaced_at IS NULL"
            " ORDER BY seq DESC LIMIT 1",
            (order_id,),
        ).fetchone()
    return _batch_row(row) if row else None


def get_batch(batch_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM sample_batches WHERE id = ?", (batch_id,)
        ).fetchone()
    return _batch_row(row) if row else None


def _batch_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "order_id": row["order_id"],
        "seq": row["seq"],
        "created_at": row["created_at"],
        "samples": json.loads(row["samples"]),
        "replaced_at": row["replaced_at"],
    }


# ---------------------------------------------------------------- 停用词试算

def save_trial(
    order_id: str,
    batch_id: str,
    feasible: bool,
    result: dict[str, Any],
    db_path: Path | None = None,
) -> dict[str, Any]:
    now = _now()
    trial_id = "tri_" + uuid.uuid4().hex[:12]
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO stopword_trials (id, order_id, batch_id, created_at, feasible, result)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                trial_id,
                order_id,
                batch_id,
                now,
                1 if feasible else 0,
                json.dumps(result, ensure_ascii=False),
            ),
        )
    return get_trial(trial_id, db_path)


def get_trial(trial_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM stopword_trials WHERE id = ?", (trial_id,)
        ).fetchone()
    return _trial_row(row) if row else None


def list_trials(order_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM stopword_trials WHERE order_id = ? ORDER BY created_at",
            (order_id,),
        ).fetchall()
    return [_trial_row(r) for r in rows]


def _trial_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "order_id": row["order_id"],
        "batch_id": row["batch_id"],
        "created_at": row["created_at"],
        "feasible": bool(row["feasible"]),
        "result": json.loads(row["result"]),
    }


# ---------------------------------------------------------------- 已采用词表

def adopt_trial(
    order_id: str,
    batch_id: str,
    trial_id: str,
    blocked_terms: list[str],
    db_path: Path | None = None,
) -> dict[str, Any]:
    now = _now()
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO adopted_wordlists"
            " (order_id, batch_id, trial_id, blocked_terms, adopted_at) VALUES (?, ?, ?, ?, ?)",
            (
                order_id,
                batch_id,
                trial_id,
                json.dumps(blocked_terms, ensure_ascii=False),
                now,
            ),
        )
    return get_adopted(order_id, db_path)


def get_adopted(order_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM adopted_wordlists WHERE order_id = ?", (order_id,)
        ).fetchone()
    if row is None:
        return None
    return {
        "order_id": row["order_id"],
        "batch_id": row["batch_id"],
        "trial_id": row["trial_id"],
        "blocked_terms": json.loads(row["blocked_terms"]),
        "adopted_at": row["adopted_at"],
    }
