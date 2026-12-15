"""Guardrails: rules enforced in CODE, not in the prompt.

A prompt is a request; code is a guarantee. The system prompt and policy documents TELL the model the
rules (so it usually behaves), but this module makes the rules impossible to break, even if the model is
wrong, jailbroken, or fed a malicious field note. Signal timing affects real roads, so every check returns a
human-readable violation the model can read, fix, and retry.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

from . import store
from .config import Settings

ALLOWED_CHANGES = {"extend_green", "shorten_green"}
HARD_CAP_SEC = 15.0
MIN_GREEN, MAX_GREEN = 10.0, 60.0
EXTEND_MIN_CI, SHORTEN_MAX_CI = 0.33, 0.15          # current-congestion conditions (from the DB record)
SECONDS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec\b|secs\b|seconds?\b)", re.I)


def max_change_for(camera: dict) -> float:
    """Mirror of policies/signal_timing_policy.md 'Change limits'. Docs for the model, this for enforcement."""
    return 10.0 if camera["roadclass"] == "Arterial" else 15.0


def check_timing_change(settings: Settings, conn, camera: dict, change: str, delta_seconds: float,
                        reason: str, now: datetime | None = None) -> list[str]:
    """Return a list of violations; an empty list means the change is allowed."""
    now = now or datetime.now(timezone.utc)
    v: list[str] = []

    if not reason or not reason.strip():
        v.append("reason is empty")
        return v
    if change not in ALLOWED_CHANGES:
        v.append(f"change '{change}' is not allowed; use one of {sorted(ALLOWED_CHANGES)}")
        return v

    if delta_seconds <= 0 or delta_seconds > HARD_CAP_SEC:
        v.append(f"change of {delta_seconds:g}s is outside the allowed range 0-{HARD_CAP_SEC:g}s")
    limit = max_change_for(camera)
    if delta_seconds > limit:
        v.append(f"change of {delta_seconds:g}s exceeds the {limit:g}s limit for {camera['roadclass']} roads")

    green = camera["greentime"] + (delta_seconds if change == "extend_green" else -delta_seconds)
    if not MIN_GREEN <= green <= MAX_GREEN:
        v.append(f"resulting green time {green:g}s must stay between {MIN_GREEN:g}s and {MAX_GREEN:g}s")

    ci = camera["congestionindex"]
    if change == "extend_green" and ci < EXTEND_MIN_CI:
        v.append(f"current congestion index {ci:.2f} is below {EXTEND_MIN_CI}; extending green is not justified")
    if change == "shorten_green" and ci > SHORTEN_MAX_CI:
        v.append(f"current congestion index {ci:.2f} is above {SHORTEN_MAX_CI}; shortening green is not safe")

    words = len(reason.split())
    if words > settings.max_reason_words:
        v.append(f"reason has {words} words; the maximum is {settings.max_reason_words}")

    stated = [float(p) for p in SECONDS.findall(reason)]
    if any(abs(p - delta_seconds) > 0.01 for p in stated):
        v.append(f"reason states {stated} seconds but delta_seconds is {delta_seconds:g}; they must match exactly")

    last = store.last_change_at(conn, camera["camera_id"])
    if last is not None:
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        minutes = int((now - last).total_seconds() // 60)
        if minutes < settings.cooldown_minutes:
            v.append(f"timing was changed {minutes} minutes ago; cooldown is {settings.cooldown_minutes} minutes")
    return v
