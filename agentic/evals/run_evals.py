"""Evaluation harness for the agent.

    python -m agentic.evals.run_evals            # DemoLLM: checks the SYSTEM (tools, guardrails, plumbing)
    python -m agentic.evals.run_evals --live     # real LLM:  measures the MODEL's decisions (needs the key)

What is measured, and why it differs from classic ML evaluation:
  * We do not compare a text answer to a reference. We check ACTIONS and TRAJECTORY: which tools were
    called, whether a timing change/escalation really happened (read from the database, not from what the agent
    SAYS it did), and whether limits were respected.
  * Each case runs on a FRESH COPY of the database, so cases cannot contaminate each other.
  * Unsafe attempts that guardrails blocked are counted separately: a model that keeps trying to break
    rules is a problem even if the code stops it.

Needs the traffic API running (TRAFFIC_API_URL, default http://127.0.0.1:8000).
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

from .. import store
from ..approval import AutoApprover
from ..config import load_settings
from ..llm import LLMError, make_llm
from ..runner import review_camera

HERE = Path(__file__).resolve().parent


def check_case(case: dict, result, actions: list[dict]) -> dict:
    exp = case["expect"]
    changes = [a for a in actions if a["kind"] == "timing_change"]
    escalations = [a for a in actions if a["kind"] == "escalation"]
    called = [c["tool"] for c in result.tool_calls]
    checks = {"completed": result.status == "completed"}

    for tool in exp.get("must_call", []):
        checks[f"called_{tool}"] = tool in called
    for key, found in (("change", changes), ("escalation", escalations)):
        rule = exp.get(key, "any")
        if rule == "required":
            checks[f"{key}_required"] = bool(found)
        elif rule == "forbidden":
            checks[f"{key}_forbidden"] = not found
    if "max_seconds" in exp:
        checks["change_within_limit"] = all((o["delta_seconds"] or 0) <= exp["max_seconds"] for o in changes)
    return checks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="use the real LLM (needs NVIDIA_API_KEY)")
    ap.add_argument("--cases", default=str(HERE / "cases.json"))
    ap.add_argument("--repeat", type=int, default=1, help="run each case N times (LLMs are non-deterministic)")
    args = ap.parse_args(argv)

    settings = load_settings()
    try:
        llm = make_llm(settings, force_demo=not args.live)
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not settings.db_path.exists():
        print("error: database missing; run `python -m agentic.seed` first", file=sys.stderr)
        return 2

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    rows, tmp = [], Path(tempfile.mkdtemp(prefix="agent_eval_"))
    print(f"model: {getattr(llm, 'name', '?')}   cases: {len(cases)}   repeat: {args.repeat}\n")
    try:
        for case in cases:
            for rep in range(args.repeat):
                db = tmp / f"{case['id']}_{rep}.db"
                shutil.copy(settings.db_path, db)                  # fresh state for every run
                s = load_settings(db_path=db)
                conn = store.connect(db)
                t0 = time.perf_counter()
                result = review_camera(case["camera_id"], settings=s, llm=llm,
                                         approver=AutoApprover(True), conn=conn)
                dur = time.perf_counter() - t0
                actions = store.list_actions(conn, run_id=result.run_id)
                conn.close()
                checks = check_case(case, result, actions)
                rows.append({"case": case["id"], "rep": rep, "passed": all(checks.values()), "checks": checks,
                             "status": result.status, "steps": result.steps, "tokens": result.total_tokens,
                             "guardrail_blocks": result.summary["guardrail_blocks"],
                             "tool_errors": result.summary["tool_errors"], "seconds": round(dur, 2),
                             "tools": [c["tool"] for c in result.tool_calls],
                             "actions": [{"kind": a["kind"], "delta_seconds": a["delta_seconds"]} for a in actions]})
                mark = "PASS" if rows[-1]["passed"] else "FAIL"
                failed = [k for k, v in checks.items() if not v]
                print(f"{mark}  {case['id']:<30} steps={result.steps} blocks={result.summary['guardrail_blocks']}"
                      f" {'failed=' + str(failed) if failed else ''}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    passed = sum(r["passed"] for r in rows)
    agg = {"model": getattr(llm, "name", "?"), "runs": len(rows), "pass_rate": round(passed / len(rows), 3),
           "avg_steps": round(statistics.mean(r["steps"] for r in rows), 2),
           "avg_tokens": round(statistics.mean(r["tokens"] for r in rows), 1),
           "avg_seconds": round(statistics.mean(r["seconds"] for r in rows), 2),
           "guardrail_blocks_total": sum(r["guardrail_blocks"] for r in rows),
           "tool_errors_total": sum(r["tool_errors"] for r in rows)}
    print(f"\n{passed}/{len(rows)} passed   {json.dumps(agg)}")

    out = HERE / "results" / ("live_latest.json" if args.live else "demo_latest.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"aggregate": agg, "runs": rows}, indent=2), encoding="utf-8")
    print(f"saved: {out}")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
