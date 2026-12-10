"""The side effects. Isolated in one module so there is exactly one place to look for "what can this system
actually DO to the outside world". Here they write to the `actions` table (a simulated outbox). In
production these functions call your email/SMS provider and CRM, and nothing else changes.
"""
from __future__ import annotations

from . import guardrails, store
from .config import Settings


def execute_offer(conn, *, run_id, customer_id: str, message: str, discount_pct: float) -> dict:
    action_id = store.record_action(conn, kind="offer", customer_id=customer_id, message=message,
                                    discount_pct=discount_pct, run_id=run_id)
    return {"status": "sent", "action_id": action_id,
            "note": "simulated: recorded in the actions table instead of calling a real email/CRM provider"}


def execute_escalation(conn, *, run_id, customer_id: str, reason: str) -> dict:
    action_id = store.record_action(conn, kind="escalation", customer_id=customer_id, message=reason, run_id=run_id)
    return {"status": "escalated", "action_id": action_id}


def resolve_approval(conn, settings: Settings, approval_id: str, *, approve: bool, by: str,
                     reason: str | None = None) -> dict:
    """A human decided. If approved, RE-CHECK the guardrails before acting: the world may have changed
    between the request and the decision (e.g. another offer went out). Never trust an old validation."""
    row = store.decide_approval(conn, approval_id, approve=approve, by=by, reason=reason)
    if not approve:
        return {"approval_id": approval_id, "status": "denied"}
    payload = row["payload"]
    customer = store.get_customer(conn, row["customer_id"])
    violations = guardrails.check_offer(settings, conn, customer, payload["message"], payload["discount_pct"]) \
        if customer else ["customer no longer exists"]
    if violations:
        conn.execute("UPDATE approvals SET status='denied', reason=? WHERE id=?",
                     ("blocked at execution: " + "; ".join(violations), approval_id))
        conn.commit()
        return {"approval_id": approval_id, "status": "blocked_at_execution", "violations": violations}
    result = execute_offer(conn, run_id=row["run_id"], customer_id=row["customer_id"],
                           message=payload["message"], discount_pct=payload["discount_pct"])
    return {"approval_id": approval_id, "approved_by": by, **result}
