"""LLM access, behind one tiny interface: `llm.chat(messages, tools) -> LLMResponse`.

Three implementations:
  * OpenAICompatLLM : real model over any OpenAI-compatible HTTP API (NVIDIA NIM by default)
  * ScriptedLLM     : plays back a fixed script. Used in unit tests to make the agent deterministic.
  * DemoLLM         : a rule-based stand-in so you can run and inspect the WHOLE system with no API key.

Because the agent only depends on the interface, swapping providers or mocking in tests is trivial.
That is the main design lesson of this file.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable

import httpx


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str          # the RAW JSON string exactly as the model produced it (validated later)


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None


class LLMError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------------
class OpenAICompatLLM:
    name = "openai-compatible"

    def __init__(self, base_url: str, api_key: str, model: str, *, timeout: float = 60,
                 max_retries: int = 3, temperature: float = 0.2, max_tokens: int = 1024,
                 extra_body: dict | None = None, client: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}
        self.client = client or httpx.Client(timeout=timeout)
        self._sleep = sleep
        self.name = model

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": self.max_tokens, **self.extra_body}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self.api_key}"}      # never logged, never traced

        for attempt in range(self.max_retries + 1):
            try:
                r = self.client.post(self.url, json=payload, headers=headers)
            except httpx.TransportError as e:
                if attempt == self.max_retries:
                    raise LLMError(f"network error talking to the LLM: {type(e).__name__}") from e
                self._sleep(2 ** attempt)
                continue
            # transient failures are retried with exponential backoff; everything else fails fast
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                self._sleep(2 ** attempt)
                continue
            if r.status_code >= 400:
                raise LLMError(f"LLM returned HTTP {r.status_code}: {r.text[:300]}")
            return self._parse(r.json())
        raise LLMError("unreachable")

    @staticmethod
    def _parse(data: dict) -> LLMResponse:
        try:
            choice = data["choices"][0]
            msg = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected LLM response shape: {str(data)[:200]}") from e
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            args = fn.get("arguments", "{}")
            calls.append(ToolCall(id=tc.get("id") or f"call_{i}", name=fn.get("name", ""),
                                  arguments=args if isinstance(args, str) else json.dumps(args)))
        # NOTE: reasoning models may return content=None plus `reasoning_content`.
        # We deliberately ignore reasoning_content: it is scratch work, not an answer.
        return LLMResponse(content=msg.get("content"), tool_calls=calls, usage=data.get("usage") or {},
                           finish_reason=choice.get("finish_reason"))


# --------------------------------------------------------------------------------------------------
def scripted_call(name: str, **args) -> LLMResponse:
    return LLMResponse(content=None, tool_calls=[ToolCall(f"s_{name}", name, json.dumps(args))],
                       usage={"total_tokens": 10}, finish_reason="tool_calls")


def scripted_say(text: str) -> LLMResponse:
    return LLMResponse(content=text, usage={"total_tokens": 10}, finish_reason="stop")


class ScriptedLLM:
    """Plays back responses in order. A step may be an LLMResponse or a callable(messages)->LLMResponse."""
    name = "scripted"

    def __init__(self, steps: list):
        self.steps = list(steps)
        self.calls = 0
        self.seen_messages: list[list[dict]] = []

    def chat(self, messages, tools=None) -> LLMResponse:
        self.seen_messages.append(json.loads(json.dumps(messages, default=str)))
        if not self.steps:
            raise LLMError("ScriptedLLM ran out of steps")
        step = self.steps[0] if (len(self.steps) == 1 and callable(self.steps[0])) else self.steps.pop(0)
        self.calls += 1
        return step(messages) if callable(step) else step


# --------------------------------------------------------------------------------------------------
def _tool_history(messages: list[dict]) -> list[tuple[str, dict]]:
    out = []
    for m in messages:
        if m.get("role") == "tool":
            try:
                out.append((m.get("name", ""), json.loads(m["content"])))
            except (json.JSONDecodeError, KeyError):
                out.append((m.get("name", ""), {"error": "unparseable"}))
    return out


class DemoLLM:
    """Deterministic, rule-based 'model' that follows the retention policy sensibly.

    It lets you watch the full loop (tools, RAG, guardrails, approval, tracing) without an API key.
    It is NOT a test of any real LLM's behaviour. Real-model quality is measured by evals/run_evals.py --live.
    """
    name = "demo-rule-based"

    def chat(self, messages, tools=None) -> LLMResponse:
        hist = _tool_history(messages)
        names = [n for n, _ in hist]
        last = lambda n: next((r for nm, r in reversed(hist) if nm == n), None)    # noqa: E731
        task = next((m["content"] for m in messages if m.get("role") == "user"), "")
        cid = (re.search(r"customer (\S+)", task) or [None, "UNKNOWN"])[1].rstrip(".,")

        def call(name, **a):
            return LLMResponse(None, [ToolCall(f"demo_{len(names)}", name, json.dumps(a))],
                               {"total_tokens": 0}, "tool_calls")

        def say(text):
            return LLMResponse(text, [], {"total_tokens": 0}, "stop")

        if "get_customer" not in names:
            return call("get_customer", customer_id=cid)
        cust = last("get_customer")
        if "error" in cust:
            return say(f"I could not look up customer {cid} ({cust['error']}), so I took no action.")
        if "predict_churn" not in names:
            return call("predict_churn", customer_id=cid)
        pred = last("predict_churn")
        if "error" in pred:
            return say("The prediction service is unavailable, so I took no action and recommend a retry.")
        if "search_policy" not in names:
            return call("search_policy", query="discount limits by contract and tenure; escalation for support calls")

        if "send_offer" in names:
            res = last("send_offer")
            if "error" in res:
                return say(f"The offer was blocked: {res.get('violations') or res['error']}. No offer was sent.")
            return say(f"Offer status: {res.get('status')}. {res.get('note', '')}".strip())
        if "escalate_to_human" in names:
            return say("Escalated to a human agent as the policy requires. No automated offer was made.")

        if cust["num_support_calls"] >= 5:
            return call("escalate_to_human", customer_id=cid,
                        reason=f"{cust['num_support_calls']} support calls; policy requires senior care review")
        if not pred["churn_prediction"]:
            return say("The customer is not predicted to churn, so no retention action is needed.")
        pct = 0 if cust["contract"] == "Two year" else 10        # conservative: never above 10% in the demo
        if pct == 0:
            return say("Two-year contract customers get no discount under policy; recommend a service review call.")
        msg = (f"Hi! We really value your {cust['tenure_months']} months with us. As a thank-you, we'd like to "
               f"offer you {pct}% off your next 3 monthly bills. Reply to this message to accept.")
        return call("send_offer", customer_id=cid, message=msg, discount_pct=pct)


def make_llm(settings, *, force_demo: bool = False):
    """Factory used by the CLI, API and evals. AGENT_LLM=demo selects the keyless demo model."""
    import os
    if force_demo or os.getenv("AGENT_LLM", "").lower() == "demo":
        return DemoLLM()
    if not settings.has_llm_key:
        raise LLMError("NVIDIA_API_KEY is not set (or use --demo / AGENT_LLM=demo for the keyless demo model)")
    extra = {}
    if "nvidia.com" in settings.llm_base_url:
        # reasoning-capable Nemotron models otherwise spend the token budget thinking and return content=null
        extra = {"chat_template_kwargs": {"enable_thinking": False}}
    return OpenAICompatLLM(settings.llm_base_url, settings.llm_api_key, settings.llm_model, extra_body=extra)
