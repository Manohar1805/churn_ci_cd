"""Guardrails: rules enforced in CODE, not in the prompt.

A prompt is a request; code is a guarantee. The system prompt and policy documents TELL the model the
rules (so it usually behaves), but this module makes the rules impossible to break, even if the model is
wrong, jailbroken, or fed a malicious customer note. Every check returns a human-readable violation so the
model can read it, fix the problem, and try again.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

from . import store
from .config import Settings

HARD_CAP_PCT = 15.0
# internal-information leak: never tell a customer about scores/predictions/models
BANNED = re.compile(r"churn|risk score|probability|propensity|predict|machine learning|\bmodel\b", re.I)
PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def max_discount_for(customer: dict) -> float:
    """Mirror of policies/retention_policy.md 'Discount limits'. Docs for the model, this for enforcement."""
    if customer["contract"] == "Two year":
        return 0.0
    if customer["contract"] == "One year" and customer["tenure_months"] >= 12:
        return 15.0
    return 10.0


def check_offer(settings: Settings, conn, customer: dict, message: str, discount_pct: float,
                now: datetime | None = None) -> list[str]:
    """Return a list of violations; an empty list means the offer is allowed."""
    now = now or datetime.now(timezone.utc)
    v: list[str] = []

    if not message or not message.strip():
        v.append("message is empty")
        return v

    if discount_pct < 0 or discount_pct > HARD_CAP_PCT:
        v.append(f"discount {discount_pct:g}% is outside the allowed range 0-{HARD_CAP_PCT:g}%")
    limit = max_discount_for(customer)
    if discount_pct > limit:
        v.append(f"discount {discount_pct:g}% exceeds the {limit:g}% limit for this customer's contract and tenure")

    words = len(message.split())
    if words > settings.max_message_words:
        v.append(f"message has {words} words; the maximum is {settings.max_message_words}")

    if BANNED.search(message):
        v.append("message mentions internal scores, predictions or models; describe the customer benefit only")

    stated = [float(p) for p in PCT.findall(message)]
    if any(abs(p - discount_pct) > 0.01 for p in stated):
        v.append(f"message states {stated} % but discount_pct is {discount_pct:g}; they must match exactly")

    last = store.last_offer_at(conn, customer["customer_id"])
    if last is not None:
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        days = (now - last).days
        if days < settings.cooldown_days:
            v.append(f"customer received an offer {days} days ago; cooldown is {settings.cooldown_days} days")
    return v
