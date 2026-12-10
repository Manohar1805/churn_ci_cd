"""Run the agent from the terminal and watch every step.

    python -m agentic.cli C900006 --demo --yes         # no API key needed (rule-based demo model)
    python -m agentic.cli C900006 --yes                # real LLM (needs NVIDIA_API_KEY)
    python -m agentic.cli C900006                      # real LLM, and YOU approve each offer at the prompt
    python -m agentic.cli C900006 --defer              # stop at approval; decide later via the API
"""
from __future__ import annotations

import argparse
import json
import sys

from . import store
from .approval import AutoApprover, CLIApprover, DeferredApprover
from .config import load_settings
from .llm import LLMError, make_llm
from .runner import review_customer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("customer_id")
    ap.add_argument("--demo", action="store_true", help="use the keyless rule-based demo model")
    ap.add_argument("--yes", action="store_true", help="auto-approve offers (demo/testing only)")
    ap.add_argument("--defer", action="store_true", help="create a pending approval and stop")
    args = ap.parse_args(argv)

    settings = load_settings()
    try:
        llm = make_llm(settings, force_demo=args.demo)
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    conn = store.connect(settings.db_path)
    approver = AutoApprover(True) if args.yes else DeferredApprover(conn) if args.defer else CLIApprover()
    print(f"model={getattr(llm, 'name', '?')}  customer={args.customer_id}\n")
    result = review_customer(args.customer_id, settings=settings, llm=llm, approver=approver, conn=conn, echo=True)

    print(f"\nstatus : {result.status}")
    print(f"answer : {result.final_text}")
    print(f"summary: {json.dumps(result.summary)}")
    print(f"trace  : {result.trace_path}")
    for a in store.list_actions(conn, run_id=result.run_id):
        print(f"action : {a['kind']} discount={a['discount_pct']} msg={a['message']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
