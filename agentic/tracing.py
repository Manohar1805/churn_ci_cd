"""Tracing: a flat, append-only record of everything an agent run did.

Why this matters: an agent is a loop with a non-deterministic step inside it. When it misbehaves you
need to see EXACTLY which model call produced which tool call with which arguments and what came back.
One JSON object per line (JSONL) is trivial to grep, diff, load into pandas, or ship to a tracing tool.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

SENSITIVE_EXACT = {"authorization", "api_key", "apikey", "token", "access_token", "secret", "password"}
SENSITIVE_SUFFIX = ("_api_key", "_secret", "_password", "_access_token")
# NOTE: matching must be EXACT/suffix, not "contains". A naive `"token" in key` also masks `total_tokens`
# (LLM usage counters) and silently breaks cost accounting. A real bug caught while building this.


def _is_sensitive(key) -> bool:
    k = str(key).lower()
    return k in SENSITIVE_EXACT or k.endswith(SENSITIVE_SUFFIX)


def redact(obj, max_str: int = 600):
    """Mask secrets and truncate huge strings before anything is written to disk."""
    if isinstance(obj, dict):
        return {k: ("***" if _is_sensitive(k) else redact(v, max_str)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact(v, max_str) for v in obj]
    if isinstance(obj, str) and len(obj) > max_str:
        return obj[:max_str] + f"...(+{len(obj) - max_str} chars)"
    return obj


class Tracer:
    def __init__(self, run_id: str, trace_dir: Path | None = None, echo: bool = False):
        self.run_id = run_id
        self.events: list[dict] = []
        self.echo = echo
        self._t0 = time.perf_counter()
        self.path: Path | None = None
        if trace_dir is not None:
            trace_dir = Path(trace_dir)
            trace_dir.mkdir(parents=True, exist_ok=True)
            self.path = trace_dir / f"{run_id}.jsonl"

    def event(self, kind: str, **data) -> None:
        ev = {"seq": len(self.events), "t": round(time.perf_counter() - self._t0, 3), "kind": kind,
              **redact(data)}
        self.events.append(ev)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:       # append per event: survives a crash
                f.write(json.dumps(ev, default=str) + "\n")
        if self.echo:
            print(_one_line(ev))

    def summary(self) -> dict:
        llm = [e for e in self.events if e["kind"] == "llm"]
        tools = [e for e in self.events if e["kind"] == "tool_call"]
        return {
            "llm_calls": len(llm),
            "tool_calls": len(tools),
            "tool_errors": sum(1 for e in tools if isinstance(e.get("result"), dict) and "error" in e["result"]),
            "guardrail_blocks": sum(1 for e in self.events if e["kind"] == "guardrail" and e.get("violations")),
            "total_tokens": sum((e.get("usage") or {}).get("total_tokens", 0) for e in llm),
            "duration_s": round(time.perf_counter() - self._t0, 3),
        }


def _one_line(ev: dict) -> str:
    k = ev["kind"]
    if k == "tool_call":
        return f"  [{ev['t']:>6}s] tool  {ev['tool']}({json.dumps(ev.get('args'))[:120]}) -> {json.dumps(ev.get('result'))[:160]}"
    if k == "llm":
        return f"  [{ev['t']:>6}s] llm   finish={ev.get('finish_reason')} tool_calls={ev.get('n_tool_calls')} tokens={(ev.get('usage') or {}).get('total_tokens')}"
    if k == "guardrail":
        return f"  [{ev['t']:>6}s] guard violations={ev.get('violations')}"
    if k == "approval":
        return f"  [{ev['t']:>6}s] human approval -> {ev.get('status')}"
    return f"  [{ev['t']:>6}s] {k} " + json.dumps({a: b for a, b in ev.items() if a not in ('seq', 't', 'kind')})[:200]
