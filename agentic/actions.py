"""The side effects. Isolated in one module so there is exactly one place to look for "what can this system
actually DO to the outside world". Here they write to the `actions` table (a simulated outbox). In
production these functions call the signal-controller / traffic-management system, and nothing else changes.
"""
from __future__ import annotations

from . import guardrails, store
from .config import Settings


def execute_timing_change(conn, *, run_id, camera_id: str, change: str, delta_seconds: float, reason: str) -> dict:
    action_id = store.record_action(conn, kind="timing_change", camera_id=camera_id, change=change,
                                    delta_seconds=delta_seconds, message=reason, run_id=run_id)
    return {"status": "applied", "action_id": action_id,
            "note": "simulated: recorded in the actions table instead of calling a real signal controller"}


def execute_escalation(conn, *, run_id, camera_id: str, reason: str) -> dict:
    action_id = store.record_action(conn, kind="escalation", camera_id=camera_id, message=reason, run_id=run_id)
    return {"status": "escalated", "action_id": action_id}


def resolve_approval(conn, settings: Settings, approval_id: str, *, approve: bool, by: str,
                     reason: str | None = None) -> dict:
    """A human decided. If approved, RE-CHECK the guardrails before acting: the world may have changed
    between the request and the decision (e.g. another change was applied). Never trust an old validation."""
    row = store.decide_approval(conn, approval_id, approve=approve, by=by, reason=reason)
    if not approve:
        return {"approval_id": approval_id, "status": "denied"}
    p = row["payload"]
    camera = store.get_camera(conn, row["camera_id"])
    violations = guardrails.check_timing_change(settings, conn, camera, p["change"], p["delta_seconds"], p["reason"]) \
        if camera else ["camera no longer exists"]
    if violations:
        conn.execute("UPDATE approvals SET status='denied', reason=? WHERE id=?",
                     ("blocked at execution: " + "; ".join(violations), approval_id))
        conn.commit()
        return {"approval_id": approval_id, "status": "blocked_at_execution", "violations": violations}
    result = execute_timing_change(conn, run_id=row["run_id"], camera_id=row["camera_id"], change=p["change"],
                                   delta_seconds=p["delta_seconds"], reason=p["reason"])
    return {"approval_id": approval_id, "approved_by": by, **result}
