"""Vercel entrypoint (zero-config FastAPI detection): serves the congestion forecast API.

The churn service stays available locally as app/main.py; this file is what Vercel deploys.
"""
from app.congestion_api import app  # noqa: F401  (Vercel looks for the `app` ASGI object)
