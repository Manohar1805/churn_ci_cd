"""Human-in-the-loop approval for actions that cannot be undone (changing a signal's timing).

Three strategies behind one interface, because "who approves, and when" differs by environment:
  * AutoApprover     : tests, evals, demos (never use on real roads)
  * CLIApprover      : you at the terminal, synchronous
  * DeferredApprover : production style. Writes a PENDING row and STOPS the agent. A person decides later
                       through the API (or a UI / Slack button), and the action runs only then.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from . import store


@dataclass
class Decision:
    status: str                   # "approved" | "denied" | "pending"
    by: str | None = None
    reason: str | None = None
    approval_id: str | None = None


class Approver(Protocol):
    def request(self, *, run_id: str, camera_id: str, payload: dict) -> Decision: ...


class AutoApprover:
    def __init__(self, approve: bool = True, reason: str | None = None):
        self.approve, self.reason = approve, reason

    def request(self, *, run_id, camera_id, payload) -> Decision:
        return Decision("approved" if self.approve else "denied", by="auto", reason=self.reason)


class CLIApprover:
    def request(self, *, run_id, camera_id, payload) -> Decision:
        print("\n--- APPROVAL REQUIRED ---")
        print(f"camera : {camera_id}\nchange : {payload['change']} by {payload['delta_seconds']}s\nreason : {payload['reason']}")
        ans = input("apply this timing change? [y/N] ").strip().lower()
        return Decision("approved", by="cli") if ans == "y" else Decision("denied", by="cli", reason="declined at CLI")


class DeferredApprover:
    def __init__(self, conn):
        self.conn = conn

    def request(self, *, run_id, camera_id, payload) -> Decision:
        approval_id = store.create_approval(self.conn, run_id=run_id, camera_id=camera_id, payload=payload)
        return Decision("pending", approval_id=approval_id)
