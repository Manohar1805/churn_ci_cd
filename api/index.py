"""Vercel entrypoint: serves the congestion forecast API (all routes are rewritten here by vercel.json)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.congestion_api import app  # noqa: E402,F401  (Vercel looks for the `app` ASGI object)
