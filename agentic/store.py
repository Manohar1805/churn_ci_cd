"""SQLite storage: customers, actions (simulated outbox), human approvals.

SQLite keeps the project dependency-free. In production this is Postgres, and the `actions` table is a
real email/CRM integration. The access pattern (small functions, parameterised SQL, no string-built
queries) stays the same.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

# the exact fields the churn API (/predict) expects
CUSTOMER_FIELDS = [
    "signup_date", "age", "gender", "city", "contract", "internet_service", "payment_method",
    "tenure_months", "monthly_charges", "total_charges", "num_support_calls", "late_payments",
    "data_usage_gb", "last_login_days", "tech_support", "referred",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
  customer_id TEXT PRIMARY KEY,
  signup_date TEXT NOT NULL, age REAL, gender TEXT NOT NULL, city TEXT NOT NULL,
  contract TEXT NOT NULL, internet_service TEXT NOT NULL, payment_method TEXT NOT NULL,
  tenure_months INTEGER NOT NULL, monthly_charges REAL NOT NULL, total_charges REAL,
  num_support_calls INTEGER NOT NULL, late_payments INTEGER NOT NULL, data_usage_gb REAL,
  last_login_days REAL NOT NULL, tech_support TEXT, referred INTEGER NOT NULL,
  notes TEXT DEFAULT ''          -- free text typed by humans: UNTRUSTED (prompt-injection surface)
);
CREATE TABLE IF NOT EXISTS actions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL CHECK (kind IN ('offer', 'escalation')),
  customer_id TEXT NOT NULL, message TEXT, discount_pct REAL, run_id TEXT,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
  id TEXT PRIMARY KEY, run_id TEXT, customer_id TEXT NOT NULL, payload TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'denied')),
  created_at TEXT NOT NULL, decided_at TEXT, decided_by TEXT, reason TEXT
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)    # FastAPI may use it from a worker thread
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


# ---- customers ----------------------------------------------------------------------------------
def insert_customer(conn, row: dict) -> None:
    cols = ["customer_id", *CUSTOMER_FIELDS, "notes"]
    vals = [row.get(c, "" if c == "notes" else None) for c in cols]
    conn.execute(f"INSERT OR REPLACE INTO customers ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)
    conn.commit()


def get_customer(conn, customer_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
    return dict(row) if row else None


# ---- actions ------------------------------------------------------------------------------------
def record_action(conn, *, kind: str, customer_id: str, message: str | None = None,
                  discount_pct: float | None = None, run_id: str | None = None,
                  created_at: str | None = None) -> int:
    cur = conn.execute(
        "INSERT INTO actions (kind, customer_id, message, discount_pct, run_id, created_at) VALUES (?,?,?,?,?,?)",
        (kind, customer_id, message, discount_pct, run_id, created_at or now_iso()))
    conn.commit()
    return cur.lastrowid


def list_actions(conn, *, customer_id: str | None = None, run_id: str | None = None) -> list[dict]:
    q, args = "SELECT * FROM actions WHERE 1=1", []
    if customer_id:
        q += " AND customer_id = ?"
        args.append(customer_id)
    if run_id:
        q += " AND run_id = ?"
        args.append(run_id)
    return [dict(r) for r in conn.execute(q + " ORDER BY id", args).fetchall()]


def last_offer_at(conn, customer_id: str) -> datetime | None:
    row = conn.execute("SELECT created_at FROM actions WHERE customer_id = ? AND kind = 'offer' "
                       "ORDER BY id DESC LIMIT 1", (customer_id,)).fetchone()
    return datetime.fromisoformat(row["created_at"]) if row else None


# ---- approvals ----------------------------------------------------------------------------------
def create_approval(conn, *, run_id: str | None, customer_id: str, payload: dict) -> str:
    approval_id = uuid.uuid4().hex[:12]
    conn.execute("INSERT INTO approvals (id, run_id, customer_id, payload, status, created_at) "
                 "VALUES (?,?,?,?, 'pending', ?)",
                 (approval_id, run_id, customer_id, json.dumps(payload), now_iso()))
    conn.commit()
    return approval_id


def _approval_row(row) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    d["payload"] = json.loads(d["payload"])
    return d


def get_approval(conn, approval_id: str) -> dict | None:
    return _approval_row(conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone())


def list_approvals(conn, status: str | None = None) -> list[dict]:
    if status:
        rows = conn.execute("SELECT * FROM approvals WHERE status = ? ORDER BY created_at", (status,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM approvals ORDER BY created_at").fetchall()
    return [_approval_row(r) for r in rows]


def decide_approval(conn, approval_id: str, *, approve: bool, by: str, reason: str | None = None) -> dict:
    """Move pending -> approved/denied exactly once. The WHERE clause makes a double decision impossible."""
    row = get_approval(conn, approval_id)
    if row is None:
        raise KeyError(approval_id)
    if row["status"] != "pending":
        raise ValueError(f"approval {approval_id} is already {row['status']}")
    conn.execute("UPDATE approvals SET status=?, decided_at=?, decided_by=?, reason=? "
                 "WHERE id=? AND status='pending'",
                 ("approved" if approve else "denied", now_iso(), by, reason, approval_id))
    conn.commit()
    return get_approval(conn, approval_id)
