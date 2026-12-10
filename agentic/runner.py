"""Glue that builds everything one agent run needs. Shared by the CLI, the API and the evals so they
cannot drift apart."""
from __future__ import annotations

import httpx

from . import store
from .agent import AgentResult, new_run_id, run_agent
from .approval import Approver
from .config import Settings
from .rag import PolicyIndex
from .tools import ToolContext, ToolRegistry
from .tracing import Tracer

_POLICY_CACHE: dict[str, PolicyIndex] = {}


def policy_index(settings: Settings) -> PolicyIndex:
    key = str(settings.policy_dir)
    if key not in _POLICY_CACHE:
        _POLICY_CACHE[key] = PolicyIndex.from_dir(settings.policy_dir)
    return _POLICY_CACHE[key]


def review_customer(customer_id: str, *, settings: Settings, llm, approver: Approver, conn=None,
                    http: httpx.Client | None = None, echo: bool = False) -> AgentResult:
    own_conn, own_http = conn is None, http is None
    conn = conn or store.connect(settings.db_path)
    http = http or httpx.Client(timeout=settings.http_timeout)
    try:
        run_id = new_run_id()
        ctx = ToolContext(settings=settings, conn=conn, policies=policy_index(settings), approver=approver,
                          http=http, tracer=Tracer(run_id, settings.trace_dir, echo=echo), run_id=run_id)
        task = (f"Review customer {customer_id}. Decide whether a retention action is appropriate "
                f"and take it using the tools, following company policy.")
        return run_agent(task, llm=llm, registry=ToolRegistry(), ctx=ctx)
    finally:
        if own_http:
            http.close()
        if own_conn:
            conn.close()
