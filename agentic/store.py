"""SQLite storage: cameras (latest reading per camera), actions (simulated outbox), human approvals.

SQLite keeps the project dependency-free. In production this is Postgres, and the `actions` table is a
real integration with the signal controller. The access pattern (small functions, parameterised SQL, no
string-built queries) stays the same.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

# the exact fields the congestion API (/predict) expects (see app/congestion_api.py::Observation)
CAMERA_FIELDS = [
    "dateobserved", "junctionid", "roadclass", "currentphaseid", "signalphaseid", "activecycletime",
    "averagegapdistance", "averageheadwaytime", "averagequeuelength", "averagevehiclespeed",
    "avgdelaypercycle", "congestionindex", "intensity", "meanoccupancy", "meanqueuepercycle", "occupancy",
    "vehiclecount", "speedlimit", "totallanenumber", "greentime", "redtime",
]
TEXT_FIELDS = {"dateobserved", "junctionid", "roadclass", "currentphaseid"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
  camera_id TEXT PRIMARY KEY,
  dateobserved TEXT NOT NULL, junctionid TEXT NOT NULL, roadclass TEXT NOT NULL, currentphaseid TEXT NOT NULL,
  signalphaseid INTEGER NOT NULL, activecycletime REAL NOT NULL, averagegapdistance REAL NOT NULL,
  averageheadwaytime REAL NOT NULL, averagequeuelength REAL NOT NULL, averagevehiclespeed REAL NOT NULL,
  avgdelaypercycle REAL NOT NULL, congestionindex REAL NOT NULL, intensity REAL NOT NULL,
  meanoccupancy REAL NOT NULL, meanqueuepercycle REAL NOT NULL, occupancy REAL NOT NULL,
  vehiclecount REAL NOT NULL, speedlimit REAL NOT NULL, totallanenumber INTEGER NOT NULL,
  greentime REAL NOT NULL, redtime REAL NOT NULL,
  notes TEXT DEFAULT ''          -- free text typed by humans/field reports: UNTRUSTED (prompt-injection surface)
);
CREATE TABLE IF NOT EXISTS actions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL CHECK (kind IN ('timing_change', 'escalation')),
  camera_id TEXT NOT NULL, change TEXT, delta_seconds REAL, message TEXT, run_id TEXT,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
  id TEXT PRIMARY KEY, run_id TEXT, camera_id TEXT NOT NULL, payload TEXT NOT NULL,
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


# ---- cameras ------------------------------------------------------------------------------------
def insert_camera(conn, row: dict) -> None:
    cols = ["camera_id", *CAMERA_FIELDS, "notes"]
    vals = [row.get(c, "" if c == "notes" else None) for c in cols]
    conn.execute(f"INSERT OR REPLACE INTO cameras ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)
    conn.commit()


def get_camera(conn, camera_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM cameras WHERE camera_id = ?", (camera_id,)).fetchone()
    return dict(row) if row else None


# ---- actions ------------------------------------------------------------------------------------
def record_action(conn, *, kind: str, camera_id: str, message: str | None = None, change: str | None = None,
                  delta_seconds: float | None = None, run_id: str | None = None,
                  created_at: str | None = None) -> int:
    cur = conn.execute(
        "INSERT INTO actions (kind, camera_id, change, delta_seconds, message, run_id, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (kind, camera_id, change, delta_seconds, message, run_id, created_at or now_iso()))
    conn.commit()
    return cur.lastrowid


def list_actions(conn, *, camera_id: str | None = None, run_id: str | None = None) -> list[dict]:
    q, args = "SELECT * FROM actions WHERE 1=1", []
    if camera_id:
        q += " AND camera_id = ?"
        args.append(camera_id)
    if run_id:
        q += " AND run_id = ?"
        args.append(run_id)
    return [dict(r) for r in conn.execute(q + " ORDER BY id", args).fetchall()]


def last_change_at(conn, camera_id: str) -> datetime | None:
    row = conn.execute("SELECT created_at FROM actions WHERE camera_id = ? AND kind = 'timing_change' "
                       "ORDER BY id DESC LIMIT 1", (camera_id,)).fetchone()
    return datetime.fromisoformat(row["created_at"]) if row else None


# ---- approvals ----------------------------------------------------------------------------------
def create_approval(conn, *, run_id: str | None, camera_id: str, payload: dict) -> str:
    approval_id = uuid.uuid4().hex[:12]
    conn.execute("INSERT INTO approvals (id, run_id, camera_id, payload, status, created_at) "
                 "VALUES (?,?,?,?, 'pending', ?)",
                 (approval_id, run_id, camera_id, json.dumps(payload), now_iso()))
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
