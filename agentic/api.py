"""HTTP wrapper so other systems (n8n, a UI) can run the agent and handle human approvals.

    uvicorn agentic.api:app --port 8100

POST /agent/run                  {"camera_id": "CAM-S06"}      -> runs the agent, timing changes go to PENDING approval
GET  /approvals?status=pending                                    -> what is waiting for a human
POST /approvals/{id}/decision    {"approve": true, "by": "alice"} -> a human decides; the change is applied ONLY now

Not included (but required before real use): authentication, rate limiting, per-user audit identity.
"""
from __future__ import annotations

import os
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import actions, store
from .approval import AutoApprover, DeferredApprover
from .config import load_settings
from .llm import LLMError, make_llm
from .runner import review_camera

app = FastAPI(title="Traffic Signal Agent API", version="1.0.0")


class RunRequest(BaseModel):
    camera_id: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")
    mode: Literal["deferred", "auto"] = "deferred"      # "auto" skips the human: disabled unless AGENT_ALLOW_AUTO=1


class Decision(BaseModel):
    approve: bool
    by: str = Field(min_length=1, max_length=64)
    reason: str | None = Field(None, max_length=300)


@app.get("/health")
def health():
    s = load_settings()
    return {"status": "ok", "llm_configured": s.has_llm_key or os.getenv("AGENT_LLM") == "demo",
            "db_exists": s.db_path.exists()}


@app.post("/agent/run")
def run(req: RunRequest):
    s = load_settings()
    try:
        llm = make_llm(s)
    except LLMError as e:
        raise HTTPException(503, str(e))
    if req.mode == "auto" and os.getenv("AGENT_ALLOW_AUTO") != "1":
        raise HTTPException(403, "auto mode is disabled; timing changes must go through human approval")
    if not s.db_path.exists():
        raise HTTPException(503, "database missing; run `python -m agentic.seed`")

    conn = store.connect(s.db_path)
    try:
        approver = AutoApprover(True) if req.mode == "auto" else DeferredApprover(conn)
        with httpx.Client(timeout=s.http_timeout) as http:
            r = review_camera(req.camera_id, settings=s, llm=llm, approver=approver, conn=conn, http=http)
        return {"run_id": r.run_id, "status": r.status, "answer": r.final_text, "steps": r.steps,
                "tokens": r.total_tokens, "summary": r.summary,
                "tools": [{"tool": c["tool"], "args": c["args"], "result": c["result"]} for c in r.tool_calls],
                "pending_approvals": [a for a in store.list_approvals(conn, "pending") if a["run_id"] == r.run_id]}
    finally:
        conn.close()


@app.get("/approvals")
def list_approvals(status: Literal["pending", "approved", "denied"] | None = None):
    conn = store.connect(load_settings().db_path)
    try:
        return store.list_approvals(conn, status)
    finally:
        conn.close()


@app.post("/approvals/{approval_id}/decision")
def decide(approval_id: str, d: Decision):
    s = load_settings()
    conn = store.connect(s.db_path)
    try:
        return actions.resolve_approval(conn, s, approval_id, approve=d.approve, by=d.by, reason=d.reason)
    except KeyError:
        raise HTTPException(404, "unknown approval id")
    except ValueError as e:
        raise HTTPException(409, str(e))
    finally:
        conn.close()
