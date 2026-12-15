"""Vercel entrypoint: serves the congestion forecast API (all routes are rewritten here by vercel.json)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.congestion_api import app  # noqa: E402,F401  (Vercel looks for the `app` ASGI object)


# TEMPORARY DEBUG: unmatched GET paths echo what Vercel passed in (remove once routing is confirmed)
from fastapi import Request  # noqa: E402


@app.get("/{full_path:path}", include_in_schema=False)
def _debug_unmatched(full_path: str, request: Request):
    hdrs = {k: v for k, v in request.headers.items() if k.startswith(("x-vercel", "x-forwarded", "x-matched"))}
    return {"unmatched": True, "scope_path": request.scope.get("path"), "root_path": request.scope.get("root_path"),
            "url": str(request.url), "headers": hdrs}
